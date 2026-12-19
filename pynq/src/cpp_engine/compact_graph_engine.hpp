#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <unordered_map>
#include <vector>

#ifdef __ARM_NEON
#include <arm_neon.h>
#endif

#include "tensor_protocol.hpp"

namespace fpga_tensor {

struct CompactLinearWeight {
    int in_f = 0;
    int pad_in = 0;
    int out_f = 0;
    int n_groups = 0;
    bool has_bias = false;
    std::vector<float> scales; // [out_f * n_groups]
    std::vector<int8_t> q;     // [out_f * pad_in], strictly [-127, 127]
    std::vector<float> bias;   // [out_f]
};

struct CompactLayerNorm {
    int dim = 0;
    float eps = 1e-5f;
    bool has_bias = false;
    std::vector<float> weight; // [dim]
    std::vector<float> bias;   // [dim]
};

struct CompactGraph {
    int in_f = 0;
    int out_f = 0;
    int max_dim = 0;
    bool uses_residual = false;
    std::vector<CompactOpDesc> ops;
};

static inline float f16_to_f32(uint16_t h) {
    uint32_t sign = (static_cast<uint32_t>(h) & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x03FFu;
    uint32_t out = 0;
    if (exp == 0u) {
        if (mant == 0u) {
            out = sign;
        } else {
            exp = 1u;
            while ((mant & 0x0400u) == 0u) {
                mant <<= 1;
                --exp;
            }
            mant &= 0x03FFu;
            out = sign | ((exp + 112u) << 23) | (mant << 13);
        }
    } else if (exp == 31u) {
        out = sign | 0x7F800000u | (mant << 13);
    } else {
        out = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float f = 0.0f;
    std::memcpy(&f, &out, 4);
    return f;
}

static inline float apply_act_compact(float v, uint32_t act_mode) {
    if (act_mode == ACT_LINEAR) return v;
    if (act_mode == ACT_RELU) return (v > 0.0f) ? v : 0.0f;
    if (act_mode == ACT_SILU) {
        if (v < -20.0f) return 0.0f;
        if (v > 20.0f) return v;
        return v / (1.0f + std::exp(-v));
    }
    if (act_mode == ACT_GELU) {
        constexpr float kSqrt2OverPi = 0.7978845608f;
        float inner = kSqrt2OverPi * (v + 0.044715f * v * v * v);
        if (inner > 10.0f) return v;
        if (inner < -10.0f) return 0.0f;
        return 0.5f * v * (1.0f + std::tanh(inner));
    }
    return v;
}

static inline void quantize_row_q8_g16(
    const float* src, int in_f, int pad_in, int8_t* q_dst, float* s_dst
) {
    const int n_groups = pad_in >> 4;
    for (int g = 0; g < n_groups; ++g) {
        const int base = g << 4;
        const int lim = std::min(16, in_f - base);
        float max_abs = 0.0f;
        for (int k = 0; k < lim; ++k) {
            float a = std::fabs(src[base + k]);
            if (a > max_abs) max_abs = a;
        }
        const float s = (max_abs > 0.0f) ? (max_abs / 127.0f) : 0.0f;
        const float inv = (max_abs > 0.0f) ? (127.0f / max_abs) : 0.0f;
        s_dst[g] = s;
        for (int k = 0; k < lim; ++k) {
            int qi = static_cast<int>(std::lrintf(src[base + k] * inv));
            qi = std::max(-127, std::min(127, qi));
            q_dst[base + k] = static_cast<int8_t>(qi);
        }
        for (int k = lim; k < 16; ++k) {
            q_dst[base + k] = 0;
        }
    }
}

static inline float dot_q8_g16(
    const int8_t* xq, const float* xs,
    const int8_t* wq, const float* ws,
    int n_groups
) {
    float acc = 0.0f;
#ifdef __ARM_NEON
    for (int g = 0; g < n_groups; ++g) {
        const int base = g << 4;
        int8x16_t vx = vld1q_s8(xq + base);
        int8x16_t vw = vld1q_s8(wq + base);
        int16x8_t p = vmull_s8(vget_low_s8(vx), vget_low_s8(vw));
        p = vmlal_s8(p, vget_high_s8(vx), vget_high_s8(vw));
        int32x4_t p32 = vpaddlq_s16(p);
        int64x2_t p64 = vpaddlq_s32(p32);
        int32_t d = static_cast<int32_t>(vgetq_lane_s64(p64, 0) + vgetq_lane_s64(p64, 1));
        acc += static_cast<float>(d) * (xs[g] * ws[g]);
    }
#else
    for (int g = 0; g < n_groups; ++g) {
        const int base = g << 4;
        int32_t d = 0;
        for (int k = 0; k < 16; ++k) {
            d += static_cast<int32_t>(xq[base + k]) * static_cast<int32_t>(wq[base + k]);
        }
        acc += static_cast<float>(d) * (xs[g] * ws[g]);
    }
#endif
    return acc;
}

static void compact_gemm_q8_g16(
    const CompactLinearWeight& w,
    const float* x,
    int batch,
    uint32_t act_mode,
    bool apply_bias,
    const float* res_add,
    float* y
) {
    const int in_f = w.in_f, pad_in = w.pad_in, out_f = w.out_f, ng = w.n_groups;
    const bool use_b = apply_bias && w.has_bias;
    const float* bptr = use_b ? w.bias.data() : nullptr;

    #pragma omp parallel for schedule(static) if(batch >= 8)
    for (int b = 0; b < batch; ++b) {
        int8_t q_stack[2048];
        float s_stack[128];
        std::vector<int8_t> q_heap;
        std::vector<float> s_heap;
        int8_t* xq = q_stack;
        float* xs = s_stack;
        if (pad_in > 2048) {
            q_heap.resize(static_cast<size_t>(pad_in));
            s_heap.resize(static_cast<size_t>(ng));
            xq = q_heap.data();
            xs = s_heap.data();
        }
        quantize_row_q8_g16(x + static_cast<size_t>(b) * in_f, in_f, pad_in, xq, xs);
        float* yb = y + static_cast<size_t>(b) * out_f;
        const float* rb = res_add ? (res_add + static_cast<size_t>(b) * out_f) : nullptr;

        int r = 0;
#ifdef __ARM_NEON
        for (; r + 3 < out_f; r += 4) {
            float a[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            for (int g = 0; g < ng; ++g) {
                const int base = g << 4;
                const float sg = xs[g];
                int8x16_t vx = vld1q_s8(xq + base);
                int8x8_t vxl = vget_low_s8(vx);
                int8x8_t vxh = vget_high_s8(vx);
                for (int t = 0; t < 4; ++t) {
                    const int rt = r + t;
                    int8x16_t vw = vld1q_s8(w.q.data() + static_cast<size_t>(rt) * pad_in + base);
                    int16x8_t p = vmlal_s8(vmull_s8(vxl, vget_low_s8(vw)), vxh, vget_high_s8(vw));
                    int64x2_t p64 = vpaddlq_s32(vpaddlq_s16(p));
                    int32_t d = static_cast<int32_t>(vgetq_lane_s64(p64, 0) + vgetq_lane_s64(p64, 1));
                    a[t] += static_cast<float>(d) * (sg * w.scales[static_cast<size_t>(rt) * ng + g]);
                }
            }
            for (int t = 0; t < 4; ++t) {
                const int rt = r + t;
                float v = a[t] + (use_b ? bptr[rt] : 0.0f) + (rb ? rb[rt] : 0.0f);
                yb[rt] = apply_act_compact(v, act_mode);
            }
        }
#endif
        for (; r < out_f; ++r) {
            float v = dot_q8_g16(xq, xs, w.q.data() + static_cast<size_t>(r) * pad_in,
                                 w.scales.data() + static_cast<size_t>(r) * ng, ng);
            yb[r] = apply_act_compact(v + (use_b ? bptr[r] : 0.0f) + (rb ? rb[r] : 0.0f), act_mode);
        }
    }
}

static void compact_layernorm(
    const CompactLayerNorm& ln,
    const float* x,
    int batch,
    uint32_t act_mode,
    bool apply_bias,
    const float* res_add,
    float* y
) {
    const int dim = ln.dim;
    const float inv_d = 1.0f / static_cast<float>(dim);
    const bool use_aff = apply_bias && ln.has_bias;
    const float* wptr = use_aff ? ln.weight.data() : nullptr;
    const float* bptr = use_aff ? ln.bias.data() : nullptr;

    #pragma omp parallel for schedule(static) if(batch >= 16)
    for (int b = 0; b < batch; ++b) {
        const float* xb = x + static_cast<size_t>(b) * dim;
        const float* rb = res_add ? (res_add + static_cast<size_t>(b) * dim) : nullptr;
        float* yb = y + static_cast<size_t>(b) * dim;
        float sum = 0.0f;
        for (int i = 0; i < dim; ++i) {
            float v = xb[i] + (rb ? rb[i] : 0.0f);
            yb[i] = v;
            sum += v;
        }
        const float mean = sum * inv_d;
        float sq = 0.0f;
        for (int i = 0; i < dim; ++i) {
            float d = yb[i] - mean;
            sq += d * d;
        }
        const float inv_std = 1.0f / std::sqrt(sq * inv_d + ln.eps);
        for (int i = 0; i < dim; ++i) {
            float v = (yb[i] - mean) * inv_std;
            if (use_aff) v = v * wptr[i] + bptr[i];
            yb[i] = apply_act_compact(v, act_mode);
        }
    }
}

class CompactGraphEngine {
public:
    void clear() {
        weights_.clear();
        layernorms_.clear();
        graphs_.clear();
    }

    size_t weight_count() const { return weights_.size(); }
    size_t graph_count() const { return graphs_.size(); }

    void load_weight(uint32_t id, int in_f, int out_f, bool has_bias, const uint8_t* payload) {
        CompactLinearWeight w{};
        w.in_f = in_f;
        w.pad_in = ((in_f + 15) / 16) * 16;
        w.out_f = out_f;
        w.n_groups = w.pad_in >> 4;
        w.has_bias = has_bias;
        const size_t s_cnt = static_cast<size_t>(out_f) * w.n_groups;
        const size_t q_cnt = static_cast<size_t>(out_f) * w.pad_in;
        const size_t s_bytes = s_cnt * sizeof(float);
        w.scales.resize(s_cnt);
        w.q.resize(q_cnt);
        std::memcpy(w.scales.data(), payload, s_bytes);
        std::memcpy(w.q.data(), payload + s_bytes, q_cnt);
        if (has_bias) {
            w.bias.resize(static_cast<size_t>(out_f));
            std::memcpy(w.bias.data(), payload + s_bytes + q_cnt, static_cast<size_t>(out_f) * sizeof(float));
        }
        weights_[id] = std::move(w);
    }

    void load_layernorm(uint32_t id, int dim, float eps, bool has_bias, const float* payload) {
        CompactLayerNorm ln{};
        ln.dim = dim;
        ln.eps = eps;
        ln.has_bias = has_bias;
        if (has_bias) {
            ln.weight.assign(payload, payload + dim);
            ln.bias.assign(payload + dim, payload + 2 * dim);
        }
        layernorms_[id] = std::move(ln);
    }

    uint32_t register_graph(
        uint32_t gid, int in_f, int out_f, const std::vector<CompactOpDesc>& ops
    ) {
        if (gid == 0 || in_f <= 0 || out_f <= 0 || ops.empty()) return STATUS_ERR_BAD_SHAPE;
        CompactGraph g{};
        g.in_f = in_f;
        g.out_f = out_f;
        g.max_dim = std::max(in_f, out_f);
        g.ops = ops;
        int cur_dim = in_f;
        int saved_dim = -1;
        for (const auto& op : ops) {
            if (op.flags & CFLAG_SAVE_RESIDUAL) saved_dim = cur_dim;
            if (op.op_type == COP_LINEAR) {
                auto it = weights_.find(op.handle_id);
                if (it == weights_.end()) return STATUS_ERR_BAD_HANDLE;
                if (it->second.in_f != cur_dim) return STATUS_ERR_BAD_SHAPE;
                cur_dim = it->second.out_f;
                if ((op.flags & CFLAG_ADD_SAVED_RESIDUAL) && saved_dim != cur_dim) {
                    return STATUS_ERR_BAD_SHAPE;
                }
            } else if (op.op_type == COP_LAYERNORM) {
                auto it = layernorms_.find(op.handle_id);
                if (it == layernorms_.end()) return STATUS_ERR_BAD_HANDLE;
                if (it->second.dim != cur_dim) return STATUS_ERR_BAD_SHAPE;
                if ((op.flags & CFLAG_ADD_SAVED_RESIDUAL) && saved_dim != cur_dim) {
                    return STATUS_ERR_BAD_SHAPE;
                }
            } else {
                return STATUS_ERR_BAD_SHAPE;
            }
            if (op.flags & (CFLAG_SAVE_RESIDUAL | CFLAG_ADD_SAVED_RESIDUAL)) g.uses_residual = true;
            g.max_dim = std::max(g.max_dim, cur_dim);
        }
        if (cur_dim != out_f) return STATUS_ERR_BAD_SHAPE;
        graphs_[gid] = std::move(g);
        return STATUS_OK;
    }

    const CompactGraph* get_graph(uint32_t gid) const {
        auto it = graphs_.find(gid);
        return (it == graphs_.end()) ? nullptr : &it->second;
    }

    uint32_t exec_graph(uint32_t gid, const float* x_in, int batch, float* y_out) {
        auto git = graphs_.find(gid);
        if (git == graphs_.end()) return STATUS_ERR_BAD_HANDLE;
        const auto& g = git->second;
        if (batch <= 0) return STATUS_ERR_BAD_SHAPE;
        const size_t n_ops = g.ops.size();
        const size_t buf_elems = static_cast<size_t>(batch) * g.max_dim;
        cur_buf_.resize(buf_elems);
        next_buf_.resize(buf_elems);
        if (g.uses_residual) res_buf_.resize(buf_elems);

        int cur_dim = g.in_f;
        const float* src = x_in;
        for (size_t i = 0; i < n_ops; ++i) {
            const auto& op = g.ops[i];
            if (op.flags & CFLAG_SAVE_RESIDUAL) {
                std::memcpy(res_buf_.data(), src, static_cast<size_t>(batch) * cur_dim * sizeof(float));
            }
            const bool is_last = (i + 1 == n_ops);
            float* dst = is_last ? y_out : next_buf_.data();
            const float* rptr = (op.flags & CFLAG_ADD_SAVED_RESIDUAL) ? res_buf_.data() : nullptr;
            const bool use_bias = (op.flags & CFLAG_APPLY_BIAS) != 0u;
            if (op.op_type == COP_LINEAR) {
                const auto& w = weights_.at(op.handle_id);
                compact_gemm_q8_g16(w, src, batch, op.act_mode, use_bias, rptr, dst);
                cur_dim = w.out_f;
            } else {
                const auto& ln = layernorms_.at(op.handle_id);
                compact_layernorm(ln, src, batch, op.act_mode, use_bias, rptr, dst);
            }
            if (!is_last) {
                std::swap(cur_buf_, next_buf_);
                src = cur_buf_.data();
            }
        }
        return STATUS_OK;
    }

private:
    std::unordered_map<uint32_t, CompactLinearWeight> weights_;
    std::unordered_map<uint32_t, CompactLayerNorm> layernorms_;
    std::unordered_map<uint32_t, CompactGraph> graphs_;
    std::vector<float> cur_buf_;
    std::vector<float> next_buf_;
    std::vector<float> res_buf_;
};

} // namespace fpga_tensor
