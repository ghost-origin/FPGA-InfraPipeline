#pragma once

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

#ifdef __ARM_NEON
#include <arm_neon.h>
#endif

#include "fpga_gemv_driver.hpp"
#include "gemv_backend.hpp"
#include "tensor_protocol.hpp"

namespace fpga_tensor {

constexpr uint32_t UMD_MAGIC       = 0x554D4431u; // "UMD1"
constexpr uint32_t UMD_HANDLE_BASE = 10000u;
constexpr int UMD_D       = 768;
constexpr int UMD_FFN     = 3072;
constexpr int UMD_LAYERS  = 8;
constexpr int UMD_HEADS   = 16;
constexpr int UMD_QK_D    = 24;
constexpr int UMD_V_D     = 48;
constexpr int UMD_MAX_B   = 4;
constexpr int UMD_MAX_SRC = 128;
constexpr int UMD_MAX_T   = 512;

struct UmdLayerHandles {
    uint32_t sqkv = 0, so = 0, ckv = 0, cq = 0, co = 0, fc1 = 0, fc2 = 0;
};

struct UmdLN {
    float w[UMD_D];
    float b[UMD_D];
};

static inline void umd_layernorm(const UmdLN& ln, const float* x, float* y, int bsz) {
    constexpr float inv_d = 1.0f / static_cast<float>(UMD_D);
    for (int b = 0; b < bsz; ++b) {
        const float* xb = x + static_cast<size_t>(b) * UMD_D;
        float* yb = y + static_cast<size_t>(b) * UMD_D;
        float sum = 0.0f;
        for (int i = 0; i < UMD_D; ++i) sum += xb[i];
        const float mean = sum * inv_d;
        float sq = 0.0f;
        for (int i = 0; i < UMD_D; ++i) { float d = xb[i] - mean; sq += d * d; }
        const float inv_std = 1.0f / std::sqrt(sq * inv_d + 1e-5f);
        for (int i = 0; i < UMD_D; ++i) yb[i] = (xb[i] - mean) * inv_std * ln.w[i] + ln.b[i];
    }
}

static inline void umd_quant_vec_i8(const float* src, int n, int8_t* dst_q, float* dst_s) {
    float mx = 0.0f;
    for (int i = 0; i < n; ++i) { float a = std::fabs(src[i]); if (a > mx) mx = a; }
    float sc = (mx > 1e-12f) ? (mx / 127.0f) : 1.0f;
    float inv = 1.0f / sc;
    *dst_s = sc;
    for (int i = 0; i < n; ++i) {
        int v = static_cast<int>(std::lround(src[i] * inv));
        dst_q[i] = static_cast<int8_t>(std::max(-127, std::min(127, v)));
    }
}

static inline float umd_bf16_to_f32(uint16_t h) {
    uint32_t u = static_cast<uint32_t>(h) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, 4);
    return f;
}

static inline float umd_gelu(float x) {
    return 0.5f * x * (1.0f + std::erff(x * 0.70710678f));
}

#ifdef USE_PYNQ_FPGA_CMA
static void umd_arm_gemm_cached(
    const uint8_t* w_base, const pynq_llm::PackedMatrixPhy& meta,
    const float* x_f32, int bsz, uint32_t act_mode, float* y_out, int* argmax_out
) {
    const int n = meta.n, d = meta.d, ng = n >> 5;
    const bool w4 = (meta.weight_mode != 0);
    const size_t s_words = w4 ? ((ng + 3) >> 2) : ((ng + 1) >> 1);
    const size_t row_bytes = (s_words + (w4 ? (n >> 4) : (n >> 3))) * 8u;
    const float* bptr = meta.has_bias ? meta.bias.data() : nullptr;
    std::vector<int8_t> xq(static_cast<size_t>(bsz) * n);
    std::vector<float> xs(static_cast<size_t>(bsz) * ng), rv(static_cast<size_t>(bsz) * d);
    for (int b = 0; b < bsz; ++b) {
        pynq_llm::quantize_vec_q8(x_f32 + static_cast<size_t>(b) * n, n,
                                  xq.data() + static_cast<size_t>(b) * n, xs.data() + static_cast<size_t>(b) * ng);
    }
    #pragma omp parallel for schedule(static)
    for (int r = 0; r < d; ++r) {
        const uint8_t* rp = w_base + static_cast<size_t>(r) * row_bytes;
        const uint8_t* wp = rp + s_words * 8u;
        float acc[UMD_MAX_B] = {0, 0, 0, 0};
        for (int g = 0; g < ng; ++g) {
            float ws = 0.0f;
            if (w4) {
                uint16_t h16; std::memcpy(&h16, rp + g * 2, 2); ws = umd_bf16_to_f32(h16);
                const uint8_t* wg = wp + g * 16;
#ifdef __ARM_NEON
                int8x16_t rw = vreinterpretq_s8_u8(vld1q_u8(wg));
                int8x16_t wl = vshrq_n_s8(vshlq_n_s8(rw, 4), 4), wh = vshrq_n_s8(rw, 4);
#endif
                for (int b = 0; b < bsz; ++b) {
                    const int8_t* xg = xq.data() + static_cast<size_t>(b) * n + (g << 5);
                    int32_t dot = 0;
#ifdef __ARM_NEON
                    int8x16x2_t xv = vld2q_s8(xg);
                    int16x8_t p0 = vmlal_s8(vmull_s8(vget_low_s8(wl), vget_low_s8(xv.val[0])), vget_high_s8(wl), vget_high_s8(xv.val[0]));
                    int16x8_t p1 = vmlal_s8(vmull_s8(vget_low_s8(wh), vget_low_s8(xv.val[1])), vget_high_s8(wh), vget_high_s8(xv.val[1]));
                    int32x4_t s32 = vpadalq_s16(vpaddlq_s16(p0), p1);
                    dot = vgetq_lane_s32(s32, 0) + vgetq_lane_s32(s32, 1) + vgetq_lane_s32(s32, 2) + vgetq_lane_s32(s32, 3);
#else
                    for (int k = 0; k < 16; ++k) dot += (static_cast<int8_t>(wg[k] << 4) >> 4) * xg[2 * k] + (static_cast<int8_t>(wg[k]) >> 4) * xg[2 * k + 1];
#endif
                    acc[b] += static_cast<float>(dot) * ws * xs[static_cast<size_t>(b) * ng + g];
                }
            } else {
                std::memcpy(&ws, rp + g * 4, 4);
                const int8_t* wg = reinterpret_cast<const int8_t*>(wp + (g << 5));
#ifdef __ARM_NEON
                int8x16_t w0 = vld1q_s8(wg), w1 = vld1q_s8(wg + 16);
#endif
                for (int b = 0; b < bsz; ++b) {
                    const int8_t* xg = xq.data() + static_cast<size_t>(b) * n + (g << 5);
                    int32_t dot = 0;
#ifdef __ARM_NEON
                    int8x16_t x0 = vld1q_s8(xg), x1 = vld1q_s8(xg + 16);
                    int32x4_t s32 = vpaddlq_s16(vmull_s8(vget_low_s8(w0), vget_low_s8(x0)));
                    s32 = vpadalq_s16(s32, vmull_s8(vget_high_s8(w0), vget_high_s8(x0)));
                    s32 = vpadalq_s16(s32, vmull_s8(vget_low_s8(w1), vget_low_s8(x1)));
                    s32 = vpadalq_s16(s32, vmull_s8(vget_high_s8(w1), vget_high_s8(x1)));
                    dot = vgetq_lane_s32(s32, 0) + vgetq_lane_s32(s32, 1) + vgetq_lane_s32(s32, 2) + vgetq_lane_s32(s32, 3);
#else
                    for (int k = 0; k < 32; ++k) dot += wg[k] * xg[k];
#endif
                    acc[b] += static_cast<float>(dot) * ws * xs[static_cast<size_t>(b) * ng + g];
                }
            }
        }
        for (int b = 0; b < bsz; ++b) {
            float v = acc[b] + (bptr ? bptr[r] : 0.0f);
            if (act_mode == ACT_GELU) v = umd_gelu(v);
            else if (act_mode == ACT_RELU && v < 0.0f) v = 0.0f;
            rv[static_cast<size_t>(b) * d + r] = v;
        }
    }
    if (act_mode == ACT_ARGMAX && argmax_out) {
        for (int b = 0; b < bsz; ++b) {
            const float* vb = rv.data() + static_cast<size_t>(b) * d;
            int bi = 0; float bv = -1e30f;
            for (int r = 0; r < d; ++r) if (vb[r] > bv) { bv = vb[r]; bi = r; }
            argmax_out[b] = bi;
        }
    } else if (y_out) std::memcpy(y_out, rv.data(), static_cast<size_t>(bsz) * d * sizeof(float));
}
#endif

static inline float umd_fast_exp(float x) {
    if (x < -20.0f) return 0.0f;
    float kf = std::floor(x * 1.44269504089f + 0.5f);
    int k = static_cast<int>(kf);
    float r = x - kf * 0.69314718056f;
    float p = 1.0f + r * (1.0f + r * (0.5f + r * (0.16666667f + r * 0.04166667f)));
    uint32_t eb = static_cast<uint32_t>(k + 127) << 23;
    float p2; std::memcpy(&p2, &eb, 4);
    return p * p2;
}

static void umd_attn_int8(
    const float* q_all, const int8_t* kq_base, const float* ks_base,
    const int8_t* vq_base, const float* vs_base,
    int bsz, int seq_len, int max_seq, float* out_all, const bool* finished = nullptr
) {
    constexpr float kScale = 0.20412415f;
    #pragma omp parallel for schedule(static)
    for (int bh = 0; bh < bsz * UMD_HEADS; ++bh) {
        const int b = bh >> 4;
        if (finished && finished[b]) continue;
        const float* qh = q_all + static_cast<size_t>(bh) * UMD_QK_D;
        const size_t bh_off = static_cast<size_t>(bh) * max_seq;
        const int8_t* kh = kq_base + bh_off * UMD_QK_D;
        const float* ksh = ks_base + bh_off;
        const int8_t* vh = vq_base + bh_off * UMD_V_D;
        const float* vsh = vs_base + bh_off;
        int8_t qq[UMD_QK_D];
        float qs = 1.0f;
        umd_quant_vec_i8(qh, UMD_QK_D, qq, &qs);
        const float q_ks = qs * kScale;
#ifdef __ARM_NEON
        int8x8_t q0 = vld1_s8(qq), q1 = vld1_s8(qq + 8), q2 = vld1_s8(qq + 16);
#endif
        float scores[UMD_MAX_T];
        float mx = -1e30f;
        for (int s = 0; s < seq_len; ++s) {
            const int8_t* ks = kh + static_cast<size_t>(s) * UMD_QK_D;
            int32_t dot = 0;
#ifdef __ARM_NEON
            int32x4_t acc = vpaddlq_s16(vmull_s8(q0, vld1_s8(ks)));
            acc = vpadalq_s16(acc, vmull_s8(q1, vld1_s8(ks + 8)));
            acc = vpadalq_s16(acc, vmull_s8(q2, vld1_s8(ks + 16)));
            int32x2_t p2 = vadd_s32(vget_low_s32(acc), vget_high_s32(acc));
            dot = vget_lane_s32(vpadd_s32(p2, p2), 0);
#else
            for (int i = 0; i < UMD_QK_D; ++i) dot += static_cast<int32_t>(qq[i]) * static_cast<int32_t>(ks[i]);
#endif
            float sc = static_cast<float>(dot) * ksh[s] * q_ks;
            scores[s] = sc;
            if (sc > mx) mx = sc;
        }
        float ssum = 0.0f;
        for (int s = 0; s < seq_len; ++s) {
            float d = scores[s] - mx;
            float e = (d > -10.5f) ? umd_fast_exp(d) : 0.0f;
            scores[s] = e;
            ssum += e;
        }
        const float inv_s = (ssum > 1e-12f) ? (1.0f / ssum) : 0.0f;
        float* oh = out_all + static_cast<size_t>(bh) * UMD_V_D;
#ifdef __ARM_NEON
        float32x4_t o[12];
        for (int j = 0; j < 12; ++j) o[j] = vdupq_n_f32(0.0f);
        for (int s = 0; s < seq_len; ++s) {
            if (scores[s] == 0.0f) continue;
            float32x4_t vw = vdupq_n_f32(scores[s] * inv_s * vsh[s]);
            const int8_t* vs = vh + static_cast<size_t>(s) * UMD_V_D;
            for (int j = 0; j < 6; ++j) {
                int16x8_t v16 = vmovl_s8(vld1_s8(vs + j * 8));
                o[j * 2]     = vmlaq_f32(o[j * 2],     vw, vcvtq_f32_s32(vmovl_s16(vget_low_s16(v16))));
                o[j * 2 + 1] = vmlaq_f32(o[j * 2 + 1], vw, vcvtq_f32_s32(vmovl_s16(vget_high_s16(v16))));
            }
        }
        for (int j = 0; j < 12; ++j) vst1q_f32(oh + j * 4, o[j]);
#else
        std::memset(oh, 0, UMD_V_D * sizeof(float));
        for (int s = 0; s < seq_len; ++s) {
            if (scores[s] == 0.0f) continue;
            const float w = scores[s] * inv_s * vsh[s];
            const int8_t* vs = vh + static_cast<size_t>(s) * UMD_V_D;
            for (int i = 0; i < UMD_V_D; ++i) oh[i] += w * static_cast<float>(vs[i]);
        }
#endif
    }
}

#ifdef USE_PYNQ_FPGA_CMA
class UnimerDecoderEngine {
public:
    bool loaded = false;
    int max_pos = 1538;
    int embed_fd = -1;
    int dec_fd = -1;
    const uint8_t* dec_mmap = nullptr;
    size_t dec_mmap_sz = 0;
    std::vector<size_t> mat_off;
    std::vector<float> pos_emb;
    UmdLN ln_emb{}, ln_final{};
    UmdLN sa_ln[UMD_LAYERS], ca_ln[UMD_LAYERS], fn_ln[UMD_LAYERS];
    UmdLayerHandles lh[UMD_LAYERS];
    uint32_t lm_handle = 0;

    // Head-first INT8 KV caches: [layer][batch][head][step][head_dim] (~26.2 MB total)
    std::vector<int8_t> ck_q, cv_q, sk_q, sv_q;
    std::vector<float>  ck_s, cv_s, sk_s, sv_s;

    ~UnimerDecoderEngine() { close_embed(); }
    void close_embed() {
        if (embed_fd >= 0) { ::close(embed_fd); embed_fd = -1; }
        if (dec_mmap && dec_mmap != MAP_FAILED) { ::munmap(const_cast<uint8_t*>(dec_mmap), dec_mmap_sz); dec_mmap = nullptr; dec_mmap_sz = 0; }
        if (dec_fd >= 0) { ::close(dec_fd); dec_fd = -1; }
    }
    const uint8_t* mat_ptr(uint32_t hid) const {
        size_t idx = (hid >= UMD_HANDLE_BASE) ? (hid - UMD_HANDLE_BASE) : 0;
        return (dec_mmap && idx < mat_off.size()) ? (dec_mmap + mat_off[idx]) : nullptr;
    }

    bool load(pynq_llm::FpgaGemvDriver& drv, const std::string& model_dir, bool reset_pool) {
        close_embed();
        loaded = false;
        std::ifstream f(model_dir + "/unimer_dec_fpga.bin", std::ios::binary);
        if (!f) return false;
        uint32_t hdr[16]{};
        f.read(reinterpret_cast<char*>(hdr), sizeof(hdr));
        if (!f || hdr[0] != UMD_MAGIC || hdr[2] != UMD_D || hdr[4] != UMD_LAYERS) return false;
        max_pos = static_cast<int>(hdr[9]);
        pos_emb.resize(static_cast<size_t>(max_pos) * UMD_D);
        f.read(reinterpret_cast<char*>(pos_emb.data()), pos_emb.size() * sizeof(float));
        auto read_ln = [&](UmdLN& ln) {
            f.read(reinterpret_cast<char*>(ln.w), UMD_D * sizeof(float));
            f.read(reinterpret_cast<char*>(ln.b), UMD_D * sizeof(float));
        };
        read_ln(ln_emb); read_ln(ln_final);
        for (int l = 0; l < UMD_LAYERS; ++l) { read_ln(sa_ln[l]); read_ln(ca_ln[l]); read_ln(fn_ln[l]); }
        if (!f) return false;
        if (reset_pool) drv.reset_pool();
        uint32_t next_hid = UMD_HANDLE_BASE;
        mat_off.clear();
        std::vector<uint8_t> wbuf;
        std::vector<float> bbuf;
        auto load_mat = [&](uint32_t& out_hid) -> bool {
            uint32_t m[6]{};
            f.read(reinterpret_cast<char*>(m), sizeof(m));
            if (!f) return false;
            mat_off.push_back(static_cast<size_t>(f.tellg()));
            wbuf.resize(m[4]);
            f.read(reinterpret_cast<char*>(wbuf.data()), m[4]);
            const float* bp = nullptr;
            if (m[3] && m[5] > 0) {
                bbuf.resize(m[5] / sizeof(float));
                f.read(reinterpret_cast<char*>(bbuf.data()), m[5]);
                bp = bbuf.data();
            }
            if (!f) return false;
            out_hid = next_hid++;
            return drv.load_packed_handle(out_hid, static_cast<int>(m[0]), static_cast<int>(m[1]), wbuf.data(), bp, m[2] != 0);
        };
        for (int l = 0; l < UMD_LAYERS; ++l) {
            if (!load_mat(lh[l].sqkv) || !load_mat(lh[l].so) || !load_mat(lh[l].ckv) ||
                !load_mat(lh[l].cq)   || !load_mat(lh[l].co) || !load_mat(lh[l].fc1) || !load_mat(lh[l].fc2)) return false;
        }
        if (!load_mat(lm_handle)) return false;
        embed_fd = ::open((model_dir + "/unimer_embed_q8.bin").c_str(), O_RDONLY);
        if (embed_fd < 0) return false;
        dec_fd = ::open((model_dir + "/unimer_dec_fpga.bin").c_str(), O_RDONLY);
        if (dec_fd >= 0) {
            struct stat st{};
            if (::fstat(dec_fd, &st) == 0 && st.st_size > 0) {
                dec_mmap_sz = static_cast<size_t>(st.st_size);
                void* p = ::mmap(nullptr, dec_mmap_sz, PROT_READ, MAP_SHARED, dec_fd, 0);
                if (p != MAP_FAILED) dec_mmap = static_cast<const uint8_t*>(p);
            }
        }

        const size_t c_slots = static_cast<size_t>(UMD_LAYERS) * UMD_MAX_B * UMD_HEADS * UMD_MAX_SRC;
        const size_t s_slots = static_cast<size_t>(UMD_LAYERS) * UMD_MAX_B * UMD_HEADS * UMD_MAX_T;
        ck_q.assign(c_slots * UMD_QK_D, 0); ck_s.assign(c_slots, 1.0f);
        cv_q.assign(c_slots * UMD_V_D, 0);  cv_s.assign(c_slots, 1.0f);
        sk_q.assign(s_slots * UMD_QK_D, 0); sk_s.assign(s_slots, 1.0f);
        sv_q.assign(s_slots * UMD_V_D, 0);  sv_s.assign(s_slots, 1.0f);
        loaded = true;
        return true;
    }

    void embed_lookup_add_pos(const int* toks, int bsz, int step, float* out) const {
        uint8_t row[864];
        const float* ppos = pos_emb.data() + static_cast<size_t>(std::min(step + 2, max_pos - 1)) * UMD_D;
        for (int b = 0; b < bsz; ++b) {
            int tid = std::max(0, std::min(49999, toks[b]));
            if (::pread(embed_fd, row, sizeof(row), static_cast<off_t>(tid) * 864) != 864) std::memset(row, 0, sizeof(row));
            const float* sc = reinterpret_cast<const float*>(row);
            const int8_t* q = reinterpret_cast<const int8_t*>(row + 96);
            float* dst = out + static_cast<size_t>(b) * UMD_D;
            for (int g = 0; g < 24; ++g) {
                const float s = sc[g];
                const int base = g << 5;
                for (int i = 0; i < 32; ++i) dst[base + i] = static_cast<float>(q[base + i]) * s + ppos[base + i];
            }
        }
    }

    void run_mat(
        pynq_llm::FpgaGemvDriver& drv, uint32_t hid, const float* x_f32, int bsz,
        uint32_t act_mode, bool use_fpga, float* y_out, const float* res_add, int* argmax_out,
        uint64_t& pl_us
    ) const {
        const auto* meta = drv.get_handle(hid);
        if (!meta) return;
        if (!use_fpga) {
            const uint8_t* wp = mat_ptr(hid);
            if (!wp) return;
            umd_arm_gemm_cached(wp, *meta, x_f32, bsz, act_mode, y_out, argmax_out);
            if (y_out && res_add) {
                const size_t tot = static_cast<size_t>(bsz) * meta->d;
                for (size_t i = 0; i < tot; ++i) y_out[i] += res_add[i];
            }
            return;
        }
        int8_t xq[UMD_FFN];
        float xs[UMD_FFN / 32];
        for (int b = 0; b < bsz; ++b) {
            pynq_llm::quantize_vec_q8(x_f32 + static_cast<size_t>(b) * meta->n, meta->n, xq, xs);
            drv.stage_input_x_slot(0, xq, xs, meta->n, b);
        }
        const bool hw_b = meta->has_bias && meta->phy_bias != 0u && meta->d <= 5120;
        auto t0 = std::chrono::steady_clock::now();
        drv.launch_slot(0, *meta, bsz, static_cast<int>(act_mode), hw_b, false);
        if (act_mode == ACT_ARGMAX) {
            drv.wait_argmax_batch(argmax_out, bsz);
            pl_us += static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() - t0).count());
            return;
        }
        const float* y_hw = drv.wait_slot(0, nullptr);
        pl_us += static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() - t0).count());
        const int d = meta->d;
        for (int r = 0; r < d; ++r) {
            const float* src = y_hw + static_cast<size_t>(r) * bsz;
            for (int b = 0; b < bsz; ++b) {
                const size_t idx = static_cast<size_t>(b) * d + r;
                y_out[idx] = src[b] + (res_add ? res_add[idx] : 0.0f);
            }
        }
    }

    void run_ffn(
        pynq_llm::FpgaGemvDriver& drv, int l, const float* x_f32, int bsz,
        bool use_fpga, float* h_inout, uint64_t& pl_us
    ) const {
        const auto* m1 = drv.get_handle(lh[l].fc1);
        const auto* m2 = drv.get_handle(lh[l].fc2);
        if (!m1 || !m2) return;
        if (!use_fpga) {
            const uint8_t *w1 = mat_ptr(lh[l].fc1), *w2 = mat_ptr(lh[l].fc2);
            if (!w1 || !w2) return;
            float mid[UMD_MAX_B * UMD_FFN];
            umd_arm_gemm_cached(w1, *m1, x_f32, bsz, ACT_GELU, mid, nullptr);
            float out[UMD_MAX_B * UMD_D];
            umd_arm_gemm_cached(w2, *m2, mid, bsz, ACT_LINEAR, out, nullptr);
            for (int i = 0; i < bsz * UMD_D; ++i) h_inout[i] += out[i];
            return;
        }
        int8_t xq[UMD_D];
        float xs[UMD_D / 32];
        for (int b = 0; b < bsz; ++b) {
            pynq_llm::quantize_vec_q8(x_f32 + static_cast<size_t>(b) * UMD_D, UMD_D, xq, xs);
            drv.stage_input_x_slot(0, xq, xs, UMD_D, b);
        }
        auto t0 = std::chrono::steady_clock::now();
        drv.launch_slot(0, *m1, bsz, ACT_GELU, true, true);
        drv.wait_slot_u64(0);
        drv.stage_q8_output_to_x_slot(0, 0, UMD_FFN, bsz);
        drv.launch_slot(0, *m2, bsz, ACT_LINEAR, true, false);
        const float* y_hw = drv.wait_slot(0, nullptr);
        pl_us += static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() - t0).count());
        for (int r = 0; r < UMD_D; ++r) {
            const float* src = y_hw + static_cast<size_t>(r) * bsz;
            for (int b = 0; b < bsz; ++b) h_inout[static_cast<size_t>(b) * UMD_D + r] += src[b];
        }
    }

    bool decode_batch(
        pynq_llm::FpgaGemvDriver& drv, const float* enc_hs, int bsz, int src_len,
        int max_steps, bool use_fpga, std::vector<std::vector<int32_t>>& out_seqs,
        uint32_t& out_pl_us, uint32_t& out_ps_us, uint32_t& out_steps
    ) {
        if (!loaded || bsz < 1 || bsz > UMD_MAX_B || src_len < 1 || src_len > UMD_MAX_SRC) return false;
        if (max_steps > UMD_MAX_T) max_steps = UMD_MAX_T;
        auto t_all0 = std::chrono::steady_clock::now();
        uint64_t pl_us = 0;

        // 1. One-shot Cross-KV prefill across all 8 layers (100% PL when use_fpga=true)
        const int tot_enc = bsz * src_len;
        float ckv_tile[UMD_MAX_B * 1152];
        for (int l = 0; l < UMD_LAYERS; ++l) {
            const size_t l_off = static_cast<size_t>(l) * UMD_MAX_B * UMD_HEADS * UMD_MAX_SRC;
            for (int r0 = 0; r0 < tot_enc; r0 += UMD_MAX_B) {
                const int tb = std::min(UMD_MAX_B, tot_enc - r0);
                run_mat(drv, lh[l].ckv, enc_hs + static_cast<size_t>(r0) * UMD_D, tb,
                        ACT_LINEAR, use_fpga, ckv_tile, nullptr, nullptr, pl_us);
                for (int bi = 0; bi < tb; ++bi) {
                    const int row = r0 + bi, b = row / src_len, s = row % src_len;
                    const float* kvp = ckv_tile + static_cast<size_t>(bi) * 1152;
                    for (int h = 0; h < UMD_HEADS; ++h) {
                        const size_t slot = l_off + (static_cast<size_t>(b) * UMD_HEADS + h) * UMD_MAX_SRC + s;
                        umd_quant_vec_i8(kvp + h * UMD_QK_D, UMD_QK_D, ck_q.data() + slot * UMD_QK_D, &ck_s[slot]);
                        umd_quant_vec_i8(kvp + 384 + h * UMD_V_D, UMD_V_D, cv_q.data() + slot * UMD_V_D, &cv_s[slot]);
                    }
                }
            }
        }

        // 2. Closed-loop 8-layer autoregressive decoding (zero Ethernet round-trips)
        int cur_tok[UMD_MAX_B] = {0, 0, 0, 0};
        bool finished[UMD_MAX_B] = {false, false, false, false};
        out_seqs.assign(static_cast<size_t>(bsz), {});
        for (int b = 0; b < bsz; ++b) out_seqs[b].reserve(static_cast<size_t>(max_steps));

        float h[UMD_MAX_B * UMD_D];
        float ln_buf[UMD_MAX_B * UMD_D];
        float qkv_buf[UMD_MAX_B * 1536];
        float q_buf[UMD_MAX_B * 384];
        float attn_buf[UMD_MAX_B * UMD_D];
        uint32_t steps_done = 0;

        for (int step = 0; step < max_steps; ++step) {
            embed_lookup_add_pos(cur_tok, bsz, step, ln_buf);
            umd_layernorm(ln_emb, ln_buf, h, bsz);

            for (int l = 0; l < UMD_LAYERS; ++l) {
                umd_layernorm(sa_ln[l], h, ln_buf, bsz);
                run_mat(drv, lh[l].sqkv, ln_buf, bsz, ACT_LINEAR, use_fpga, qkv_buf, nullptr, nullptr, pl_us);
                const size_t sl_off = static_cast<size_t>(l) * UMD_MAX_B * UMD_HEADS * UMD_MAX_T;
                for (int b = 0; b < bsz; ++b) {
                    const float* r = qkv_buf + static_cast<size_t>(b) * 1536;
                    std::memcpy(q_buf + static_cast<size_t>(b) * 384, r, 384 * sizeof(float));
                    for (int hi = 0; hi < UMD_HEADS; ++hi) {
                        const size_t slot = sl_off + (static_cast<size_t>(b) * UMD_HEADS + hi) * UMD_MAX_T + step;
                        umd_quant_vec_i8(r + 384 + hi * UMD_QK_D, UMD_QK_D, sk_q.data() + slot * UMD_QK_D, &sk_s[slot]);
                        umd_quant_vec_i8(r + 768 + hi * UMD_V_D, UMD_V_D, sv_q.data() + slot * UMD_V_D, &sv_s[slot]);
                    }
                }
                umd_attn_int8(q_buf, sk_q.data() + sl_off * UMD_QK_D, sk_s.data() + sl_off,
                              sv_q.data() + sl_off * UMD_V_D, sv_s.data() + sl_off,
                              bsz, step + 1, UMD_MAX_T, attn_buf, finished);
                run_mat(drv, lh[l].so, attn_buf, bsz, ACT_LINEAR, use_fpga, ln_buf, h, nullptr, pl_us);
                std::memcpy(h, ln_buf, static_cast<size_t>(bsz) * UMD_D * sizeof(float));

                umd_layernorm(ca_ln[l], h, ln_buf, bsz);
                run_mat(drv, lh[l].cq, ln_buf, bsz, ACT_LINEAR, use_fpga, q_buf, nullptr, nullptr, pl_us);
                const size_t cl_off = static_cast<size_t>(l) * UMD_MAX_B * UMD_HEADS * UMD_MAX_SRC;
                umd_attn_int8(q_buf, ck_q.data() + cl_off * UMD_QK_D, ck_s.data() + cl_off,
                              cv_q.data() + cl_off * UMD_V_D, cv_s.data() + cl_off,
                              bsz, src_len, UMD_MAX_SRC, attn_buf, finished);
                run_mat(drv, lh[l].co, attn_buf, bsz, ACT_LINEAR, use_fpga, ln_buf, h, nullptr, pl_us);
                std::memcpy(h, ln_buf, static_cast<size_t>(bsz) * UMD_D * sizeof(float));

                umd_layernorm(fn_ln[l], h, ln_buf, bsz);
                run_ffn(drv, l, ln_buf, bsz, use_fpga, h, pl_us);
            }

            umd_layernorm(ln_final, h, ln_buf, bsz);
            int next_tok[UMD_MAX_B] = {2, 2, 2, 2};
            run_mat(drv, lm_handle, ln_buf, bsz, ACT_ARGMAX, use_fpga, nullptr, nullptr, next_tok, pl_us);
            ++steps_done;

            bool all_done = true;
            for (int b = 0; b < bsz; ++b) {
                if (!finished[b]) {
                    int nt = std::max(0, std::min(49999, next_tok[b]));
                    out_seqs[b].push_back(static_cast<int32_t>(nt));
                    if (nt == 2) {
                        finished[b] = true;
                        cur_tok[b] = 1;
                    } else {
                        cur_tok[b] = nt;
                        all_done = false;
                    }
                }
            }
            if (all_done) break;
        }

        uint64_t total_us = static_cast<uint64_t>(
            std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() - t_all0).count()
        );
        out_pl_us = static_cast<uint32_t>(pl_us);
        out_ps_us = (total_us > pl_us) ? static_cast<uint32_t>(total_us - pl_us) : 0u;
        out_steps = steps_done;
        return true;
    }
};
#endif

} // namespace fpga_tensor
