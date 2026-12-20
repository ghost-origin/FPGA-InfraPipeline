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
#ifdef USE_PYNQ_FPGA_CMA
#include "fpga_gemv_driver.hpp"
#include "gemv_backend.hpp"
#endif

namespace fpga_tensor {

struct CompactLinearWeight {
    int in_f = 0;
    int pad_in = 0;
    int out_f = 0;
    int n_groups = 0;
    bool has_bias = false;
    bool w4_mode = false;
    uint32_t pl_handle_id = 0u;
    int pad_in_32 = 0;
    int pad_out_8 = 0;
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
#ifdef __ARM_NEON
        if (lim == 16) {
            const float* xg = src + base;
            float32x4_t v0 = vld1q_f32(xg);
            float32x4_t v1 = vld1q_f32(xg + 4);
            float32x4_t v2 = vld1q_f32(xg + 8);
            float32x4_t v3 = vld1q_f32(xg + 12);
            float32x4_t vm0 = vmaxq_f32(vabsq_f32(v0), vabsq_f32(v1));
            float32x4_t vm1 = vmaxq_f32(vabsq_f32(v2), vabsq_f32(v3));
            float32x4_t vm = vmaxq_f32(vm0, vm1);
            float32x2_t m2 = vmax_f32(vget_low_f32(vm), vget_high_f32(vm));
            const float max_abs = vget_lane_f32(vpmax_f32(m2, m2), 0);
            const float s = (max_abs > 0.0f) ? (max_abs / 127.0f) : 0.0f;
            const float inv = (max_abs > 0.0f) ? (127.0f / max_abs) : 0.0f;
            s_dst[g] = s;
            float32x4_t vinv = vdupq_n_f32(inv);
            float32x4_t vhalf = vdupq_n_f32(0.5f);
            float32x4_t vnhalf = vdupq_n_f32(-0.5f);
            float32x4_t vzero = vdupq_n_f32(0.0f);
            int8x16_t vmin8 = vdupq_n_s8(-127);
            int8x16_t vmax8 = vdupq_n_s8(127);
            auto q4 = [&](float32x4_t vf) -> int16x4_t {
                float32x4_t a = vmulq_f32(vf, vinv);
                a = vaddq_f32(a, vbslq_f32(vcgeq_f32(a, vzero), vhalf, vnhalf));
                return vqmovn_s32(vcvtq_s32_f32(a));
            };
            int8x8_t b0 = vqmovn_s16(vcombine_s16(q4(v0), q4(v1)));
            int8x8_t b1 = vqmovn_s16(vcombine_s16(q4(v2), q4(v3)));
            int8x16_t b16 = vminq_s8(vmaxq_s8(vcombine_s8(b0, b1), vmin8), vmax8);
            vst1q_s8(q_dst + base, b16);
            continue;
        }
#endif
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
        int i = 0;
#ifdef __ARM_NEON
        float32x4_t vsum = vdupq_n_f32(0.0f);
        for (; i + 3 < dim; i += 4) {
            float32x4_t vv = vld1q_f32(xb + i);
            if (rb) vv = vaddq_f32(vv, vld1q_f32(rb + i));
            vst1q_f32(yb + i, vv);
            vsum = vaddq_f32(vsum, vv);
        }
        float32x2_t s2 = vadd_f32(vget_low_f32(vsum), vget_high_f32(vsum));
        sum = vget_lane_f32(vpadd_f32(s2, s2), 0);
#endif
        for (; i < dim; ++i) {
            float v = xb[i] + (rb ? rb[i] : 0.0f);
            yb[i] = v;
            sum += v;
        }
        const float mean = sum * inv_d;
        float sq = 0.0f;
        i = 0;
#ifdef __ARM_NEON
        float32x4_t vmean = vdupq_n_f32(mean);
        float32x4_t vsq = vdupq_n_f32(0.0f);
        for (; i + 3 < dim; i += 4) {
            float32x4_t vd = vsubq_f32(vld1q_f32(yb + i), vmean);
            vsq = vmlaq_f32(vsq, vd, vd);
        }
        float32x2_t q2 = vadd_f32(vget_low_f32(vsq), vget_high_f32(vsq));
        sq = vget_lane_f32(vpadd_f32(q2, q2), 0);
#endif
        for (; i < dim; ++i) {
            float d = yb[i] - mean;
            sq += d * d;
        }
        const float inv_std = 1.0f / std::sqrt(sq * inv_d + ln.eps);
        i = 0;
#ifdef __ARM_NEON
        if (act_mode == ACT_LINEAR) {
            float32x4_t vinv = vdupq_n_f32(inv_std);
            for (; i + 3 < dim; i += 4) {
                float32x4_t vn = vmulq_f32(vsubq_f32(vld1q_f32(yb + i), vmean), vinv);
                if (use_aff) vn = vmlaq_f32(vld1q_f32(bptr + i), vn, vld1q_f32(wptr + i));
                vst1q_f32(yb + i, vn);
            }
        }
#endif
        for (; i < dim; ++i) {
            float v = (yb[i] - mean) * inv_std;
            if (use_aff) v = v * wptr[i] + bptr[i];
            yb[i] = apply_act_compact(v, act_mode);
        }
    }
}

#ifdef USE_PYNQ_FPGA_CMA
static inline void untile_compact_pl(
    const float* y_hw,
    int tile_b,
    const CompactLinearWeight& w,
    uint32_t act_mode,
    bool use_b,
    bool hw_did,
    const float* res_tile,
    float* dst_row_major
) {
    const int out_f = w.out_f;
    const float* bptr = use_b ? w.bias.data() : nullptr;
    int r = 0;
#ifdef __ARM_NEON
    if (tile_b == 4 && hw_did) {
        const int vec_end = out_f & ~3;
        #pragma omp parallel for schedule(static) if(out_f >= 1024)
        for (int rr = 0; rr < vec_end; rr += 4) {
            float32x4x4_t v = vld4q_f32(y_hw + static_cast<size_t>(rr) * 4);
            for (int b = 0; b < 4; ++b) {
                float* dst = dst_row_major + static_cast<size_t>(b) * out_f + rr;
                float32x4_t vb = v.val[b];
                if (res_tile) vb = vaddq_f32(vb, vld1q_f32(res_tile + static_cast<size_t>(b) * out_f + rr));
                vst1q_f32(dst, vb);
            }
        }
        r = vec_end;
    }
#endif
    for (; r < out_f; ++r) {
        const float* src = y_hw + static_cast<size_t>(r) * tile_b;
        const float bv = (!hw_did && use_b) ? bptr[r] : 0.0f;
        for (int b = 0; b < tile_b; ++b) {
            float v = src[b];
            if (!hw_did) {
                v += bv;
                if (res_tile) v += res_tile[static_cast<size_t>(b) * out_f + r];
                v = apply_act_compact(v, act_mode);
            } else if (res_tile) {
                v += res_tile[static_cast<size_t>(b) * out_f + r];
            }
            dst_row_major[static_cast<size_t>(b) * out_f + r] = v;
        }
    }
}

struct CompactPlStage {
    const pynq_llm::PackedMatrixPhy* meta;
    const CompactLinearWeight* w;
    uint32_t act_mode;
    uint32_t hw_act;
    bool use_b;
    bool hw_use_bias;
    bool hw_did;
};

static inline CompactPlStage make_pl_stage(
    const pynq_llm::PackedMatrixPhy* meta,
    const CompactLinearWeight* w,
    uint32_t act_mode,
    bool apply_bias,
    bool has_res
) {
    const bool use_b = apply_bias && w->has_bias;
    const bool hw_use_bias = use_b && meta->has_bias && meta->phy_bias != 0u && meta->d <= 5120;
    uint32_t hw_act = act_mode;
    if ((has_res && act_mode != ACT_LINEAR) || (use_b && !hw_use_bias)) hw_act = ACT_LINEAR;
    const bool hw_did = (hw_act == act_mode) && (!use_b || hw_use_bias);
    return CompactPlStage{meta, w, act_mode, hw_act, use_b, hw_use_bias, hw_did};
}

static void compact_chain_pl(
    pynq_llm::FpgaGemvDriver& drv,
    const CompactPlStage* stages,
    size_t n_chain,
    const float* x,
    int batch,
    const float* res_add,
    float* y,
    std::vector<float>& x_pad,
    std::vector<int8_t>& q_tmp,
    std::vector<float>& s_tmp,
    std::vector<uint8_t>& x_packed
) {
    const auto& s0 = stages[0];
    const auto& sl = stages[n_chain - 1];
    const int in_f = s0.w->in_f, out_f = sl.w->out_f, pad_n = s0.meta->n;
    const bool pre_q = (batch >= 32);
    const int ng32 = pad_n >> 5;
    const size_t s_bytes = static_cast<size_t>((ng32 + 1) >> 1) * 8u;
    const size_t x_row_bytes = pynq_llm::FpgaGemvDriver::packed_row_bytes(pad_n);
    if (pre_q) {
        x_packed.resize(static_cast<size_t>(batch) * x_row_bytes);
        #pragma omp parallel
        {
            std::vector<float> xpad_t(static_cast<size_t>(pad_n), 0.0f);
            std::vector<int8_t> q_t(static_cast<size_t>(pad_n));
            std::vector<float> s_t(static_cast<size_t>(ng32));
            #pragma omp for schedule(static)
            for (int b = 0; b < batch; ++b) {
                std::memcpy(xpad_t.data(), x + static_cast<size_t>(b) * in_f, static_cast<size_t>(in_f) * sizeof(float));
                pynq_llm::quantize_vec_q8(xpad_t.data(), pad_n, q_t.data(), s_t.data());
                uint8_t* dst = x_packed.data() + static_cast<size_t>(b) * x_row_bytes;
                std::memset(dst, 0, s_bytes);
                std::memcpy(dst, s_t.data(), static_cast<size_t>(ng32) * sizeof(float));
                std::memcpy(dst + s_bytes, q_t.data(), static_cast<size_t>(pad_n));
            }
        }
    } else {
        x_pad.assign(static_cast<size_t>(pad_n), 0.0f);
        q_tmp.resize(static_cast<size_t>(pad_n));
        s_tmp.resize(static_cast<size_t>(ng32));
    }
    int prev_slot = -1, prev_b0 = 0, prev_tb = 0;
    for (int b0 = 0, ti = 0; b0 < batch; b0 += 4, ++ti) {
        const int slot = ti & 1;
        const int tb = std::min(4, batch - b0);
        if (pre_q) {
            drv.stage_raw_x_slot(slot, x_packed.data() + static_cast<size_t>(b0) * x_row_bytes,
                                 static_cast<size_t>(tb) * x_row_bytes);
        } else {
            for (int b = 0; b < tb; ++b) {
                std::memcpy(x_pad.data(), x + static_cast<size_t>(b0 + b) * in_f, static_cast<size_t>(in_f) * sizeof(float));
                pynq_llm::quantize_vec_q8(x_pad.data(), pad_n, q_tmp.data(), s_tmp.data());
                drv.stage_input_x_slot(slot, q_tmp.data(), s_tmp.data(), pad_n, b);
            }
        }
        const float* prev_y = (prev_slot >= 0) ? drv.wait_slot(prev_slot, nullptr) : nullptr;
        drv.launch_slot(slot, *s0.meta, tb, static_cast<int>(s0.hw_act), s0.hw_use_bias, n_chain > 1);
        if (prev_y != nullptr) {
            const float* rptr = res_add ? (res_add + static_cast<size_t>(prev_b0) * out_f) : nullptr;
            untile_compact_pl(prev_y, prev_tb, *sl.w, sl.act_mode, sl.use_b, sl.hw_did, rptr,
                              y + static_cast<size_t>(prev_b0) * out_f);
        }
        for (size_t k = 1; k < n_chain; ++k) {
            drv.wait_slot_u64(slot);
            drv.stage_q8_output_to_x_slot(slot, slot, stages[k - 1].meta->d, tb);
            const auto& sk = stages[k];
            drv.launch_slot(slot, *sk.meta, tb, static_cast<int>(sk.hw_act), sk.hw_use_bias, k + 1 < n_chain);
        }
        prev_slot = slot; prev_b0 = b0; prev_tb = tb;
    }
    if (prev_slot >= 0) {
        const float* prev_y = drv.wait_slot(prev_slot, nullptr);
        const float* rptr = res_add ? (res_add + static_cast<size_t>(prev_b0) * out_f) : nullptr;
        untile_compact_pl(prev_y, prev_tb, *sl.w, sl.act_mode, sl.use_b, sl.hw_did, rptr,
                          y + static_cast<size_t>(prev_b0) * out_f);
    }
}
#endif

class CompactGraphEngine {
public:
    void clear() {
        weights_.clear();
        layernorms_.clear();
        graphs_.clear();
    }

    size_t weight_count() const { return weights_.size(); }
    size_t graph_count() const { return graphs_.size(); }

#ifdef USE_PYNQ_FPGA_CMA
    void load_weight(
        uint32_t id, int in_f, int out_f, bool has_bias, const uint8_t* payload,
        pynq_llm::FpgaGemvDriver* drv = nullptr, bool w4_mode = false
    ) {
#else
    void load_weight(
        uint32_t id, int in_f, int out_f, bool has_bias, const uint8_t* payload,
        void* drv = nullptr, bool w4_mode = false
    ) {
        (void)drv;
#endif
        CompactLinearWeight w{};
        w.in_f = in_f;
        w.pad_in = ((in_f + 15) / 16) * 16;
        w.out_f = out_f;
        w.n_groups = w.pad_in >> 4;
        w.has_bias = has_bias;
        w.w4_mode = w4_mode;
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
#ifdef USE_PYNQ_FPGA_CMA
        shadow_weight_pl(id, w, drv, w4_mode);
#endif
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

#ifdef USE_PYNQ_FPGA_CMA
    uint32_t exec_graph(
        uint32_t gid, const float* x_in, int batch, float* y_out,
        uint32_t exec_mode = CEXEC_AUTO, pynq_llm::FpgaGemvDriver* drv = nullptr
    ) {
#else
    uint32_t exec_graph(
        uint32_t gid, const float* x_in, int batch, float* y_out,
        uint32_t exec_mode = CEXEC_AUTO, void* drv = nullptr
    ) {
        (void)exec_mode; (void)drv;
#endif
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
            bool is_last = (i + 1 == n_ops);
            float* dst = is_last ? y_out : next_buf_.data();
            const float* rptr = (op.flags & CFLAG_ADD_SAVED_RESIDUAL) ? res_buf_.data() : nullptr;
            const bool use_bias = (op.flags & CFLAG_APPLY_BIAS) != 0u;
            if (op.op_type == COP_LINEAR) {
                const auto& w = weights_.at(op.handle_id);
#ifdef USE_PYNQ_FPGA_CMA
                const bool want_pl = (exec_mode == CEXEC_FORCE_PL) ||
                                     (exec_mode == CEXEC_AUTO && batch >= kCompactPlMinBatch);
                const pynq_llm::PackedMatrixPhy* meta =
                    (drv && drv->ready() && w.pl_handle_id != 0u && want_pl)
                        ? drv->get_handle(w.pl_handle_id) : nullptr;
                if (meta != nullptr) {
                    CompactPlStage st_buf[16];
                    size_t n_st = 0;
                    st_buf[n_st++] = make_pl_stage(meta, &w, op.act_mode, use_bias, rptr != nullptr);
                    size_t end_i = i;
                    while (end_i + 1 < n_ops && n_st < 16) {
                        const auto& cur_st = st_buf[n_st - 1];
                        const auto& cur_op = g.ops[end_i];
                        if (!cur_st.hw_did || (cur_op.flags & CFLAG_ADD_SAVED_RESIDUAL) ||
                            cur_st.w->out_f != cur_st.meta->d || (cur_st.meta->d % 128) != 0 ||
                            cur_st.meta->d > 5120) break;
                        const auto& nx_op = g.ops[end_i + 1];
                        if (nx_op.op_type != COP_LINEAR || (nx_op.flags & CFLAG_SAVE_RESIDUAL)) break;
                        const auto& nx_w = weights_.at(nx_op.handle_id);
                        if (nx_w.in_f != cur_st.meta->d || nx_w.pl_handle_id == 0u) break;
                        const pynq_llm::PackedMatrixPhy* nx_meta = drv->get_handle(nx_w.pl_handle_id);
                        if (!nx_meta) break;
                        st_buf[n_st++] = make_pl_stage(
                            nx_meta, &nx_w, nx_op.act_mode,
                            (nx_op.flags & CFLAG_APPLY_BIAS) != 0u,
                            (nx_op.flags & CFLAG_ADD_SAVED_RESIDUAL) != 0u);
                        ++end_i;
                    }
                    i = end_i;
                    is_last = (i + 1 == n_ops);
                    dst = is_last ? y_out : next_buf_.data();
                    rptr = (g.ops[i].flags & CFLAG_ADD_SAVED_RESIDUAL) ? res_buf_.data() : nullptr;
                    compact_chain_pl(*drv, st_buf, n_st, src, batch, rptr, dst,
                                     pl_x_pad_, pl_q_tmp_, pl_s_tmp_, pl_x_packed_);
                    cur_dim = st_buf[n_st - 1].w->out_f;
                } else {
                    compact_gemm_q8_g16(w, src, batch, op.act_mode, use_bias, rptr, dst);
                    cur_dim = w.out_f;
                }
#else
                compact_gemm_q8_g16(w, src, batch, op.act_mode, use_bias, rptr, dst);
                cur_dim = w.out_f;
#endif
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
#ifdef USE_PYNQ_FPGA_CMA
    static constexpr int kCompactPlMinBatch = 4;

    static void shadow_weight_pl(
        uint32_t id, CompactLinearWeight& w, pynq_llm::FpgaGemvDriver* drv, bool w4_mode
    ) {
        if (!drv || !drv->ready()) return;
        const int pad_in_32 = ((w.in_f + 31) / 32) * 32;
        const int pad_out_8 = ((w.out_f + 7) / 8) * 8;
        if (pad_in_32 > 5120 || pad_out_8 > 5120) return;
        const int ng32 = pad_in_32 >> 5;
        const size_t s_bytes = w4_mode
            ? (static_cast<size_t>((ng32 + 3) >> 2) * 8u)
            : (static_cast<size_t>((ng32 + 1) >> 1) * 8u);
        const size_t row_bytes = w4_mode
            ? pynq_llm::FpgaGemvDriver::packed_row_bytes_w4(pad_in_32)
            : pynq_llm::FpgaGemvDriver::packed_row_bytes(pad_in_32);
        std::vector<uint8_t> packed(static_cast<size_t>(pad_out_8) * row_bytes, 0u);
        std::vector<float> row_f(static_cast<size_t>(pad_in_32), 0.0f);
        std::vector<int8_t> rq(static_cast<size_t>(pad_in_32));
        std::vector<float> rs(static_cast<size_t>(ng32));
        for (int r = 0; r < w.out_f; ++r) {
            const int8_t* wq = w.q.data() + static_cast<size_t>(r) * w.pad_in;
            const float* ws = w.scales.data() + static_cast<size_t>(r) * w.n_groups;
            for (int k = 0; k < w.in_f; ++k) row_f[k] = static_cast<float>(wq[k]) * ws[k >> 4];
            for (int k = w.in_f; k < pad_in_32; ++k) row_f[k] = 0.0f;
            uint8_t* dst = packed.data() + static_cast<size_t>(r) * row_bytes;
            if (!w4_mode) {
                pynq_llm::quantize_vec_q8(row_f.data(), pad_in_32, rq.data(), rs.data());
                std::memcpy(dst, rs.data(), static_cast<size_t>(ng32) * sizeof(float));
                std::memcpy(dst + s_bytes, rq.data(), static_cast<size_t>(pad_in_32));
            } else {
                uint16_t* sb = reinterpret_cast<uint16_t*>(dst);
                uint8_t* qn = dst + s_bytes;
                for (int g = 0; g < ng32; ++g) {
                    const float* rg = row_f.data() + (g << 5);
                    float ma = 0.0f;
                    for (int k = 0; k < 32; ++k) ma = std::max(ma, std::fabs(rg[k]));
                    float sf = (ma > 0.0f) ? (ma / 7.0f) : 0.0f;
                    uint32_t su = 0u; std::memcpy(&su, &sf, 4);
                    uint16_t bf = static_cast<uint16_t>((su + 0x7FFFu) >> 16);
                    sb[g] = bf;
                    uint32_t eu = static_cast<uint32_t>(bf) << 16;
                    float se = 0.0f; std::memcpy(&se, &eu, 4);
                    float inv = (se > 0.0f) ? (1.0f / se) : 0.0f;
                    uint8_t* qg = qn + (g << 4);
                    for (int k = 0; k < 32; k += 2) {
                        int q0 = std::max(-7, std::min(7, static_cast<int>(std::lrintf(rg[k] * inv))));
                        int q1 = std::max(-7, std::min(7, static_cast<int>(std::lrintf(rg[k + 1] * inv))));
                        qg[k >> 1] = static_cast<uint8_t>((q0 & 0x0F) | ((q1 & 0x0F) << 4));
                    }
                }
            }
        }
        std::vector<float> bpad;
        const float* bptr = nullptr;
        if (w.has_bias) {
            bpad.assign(static_cast<size_t>(pad_out_8), 0.0f);
            std::memcpy(bpad.data(), w.bias.data(), static_cast<size_t>(w.out_f) * sizeof(float));
            bptr = bpad.data();
        }
        const uint32_t pl_id = 0x80000000u | id;
        if (drv->load_packed_handle(pl_id, pad_in_32, pad_out_8, packed.data(), bptr, w4_mode)) {
            w.pl_handle_id = pl_id;
            w.pad_in_32 = pad_in_32;
            w.pad_out_8 = pad_out_8;
        }
    }
#endif
    std::unordered_map<uint32_t, CompactLinearWeight> weights_;
    std::unordered_map<uint32_t, CompactLayerNorm> layernorms_;
    std::unordered_map<uint32_t, CompactGraph> graphs_;
    std::vector<float> cur_buf_;
    std::vector<float> next_buf_;
    std::vector<float> res_buf_;
    std::vector<float> pl_x_pad_;
    std::vector<int8_t> pl_q_tmp_;
    std::vector<float> pl_s_tmp_;
    std::vector<uint8_t> pl_x_packed_;
};

} // namespace fpga_tensor
