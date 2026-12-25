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
constexpr int UMD_MAX_B       = 4;
constexpr int UMD_MAX_SLOTS   = 8;
constexpr int UMD_MAX_QUEUE_N = 64;
constexpr int UMD_MAX_SRC     = 128;
constexpr int UMD_MAX_T       = 256;

struct UmdLayerHandles {
    uint32_t sqkv = 0, so = 0, ckv = 0, cq = 0, co = 0, fc1 = 0, fc2 = 0;
};

struct UmdLN {
    float w[UMD_D];
    float b[UMD_D];
};

static inline void umd_layernorm(const UmdLN& ln, const float* x, float* y, int bsz, const bool* dead = nullptr) {
    constexpr float inv_d = 1.0f / static_cast<float>(UMD_D);
    for (int b = 0; b < bsz; ++b) {
        if (dead && dead[b]) continue;
        const float* xb = x + static_cast<size_t>(b) * UMD_D;
        float* yb = y + static_cast<size_t>(b) * UMD_D;
#ifdef __ARM_NEON
        float32x4_t vs0 = vdupq_n_f32(0.0f), vs1 = vdupq_n_f32(0.0f);
        for (int i = 0; i < UMD_D; i += 8) {
            vs0 = vaddq_f32(vs0, vld1q_f32(xb + i));
            vs1 = vaddq_f32(vs1, vld1q_f32(xb + i + 4));
        }
        float32x4_t vs = vaddq_f32(vs0, vs1);
        float32x2_t sp = vadd_f32(vget_low_f32(vs), vget_high_f32(vs));
        const float mean = vget_lane_f32(vpadd_f32(sp, sp), 0) * inv_d;
        float32x4_t vm = vdupq_n_f32(mean), vq0 = vdupq_n_f32(0.0f), vq1 = vdupq_n_f32(0.0f);
        for (int i = 0; i < UMD_D; i += 8) {
            float32x4_t d0 = vsubq_f32(vld1q_f32(xb + i), vm), d1 = vsubq_f32(vld1q_f32(xb + i + 4), vm);
            vq0 = vmlaq_f32(vq0, d0, d0); vq1 = vmlaq_f32(vq1, d1, d1);
        }
        float32x4_t vq = vaddq_f32(vq0, vq1);
        float32x2_t qp = vadd_f32(vget_low_f32(vq), vget_high_f32(vq));
        float32x4_t vi = vdupq_n_f32(1.0f / std::sqrt(vget_lane_f32(vpadd_f32(qp, qp), 0) * inv_d + 1e-5f));
        for (int i = 0; i < UMD_D; i += 4) {
            float32x4_t n = vmulq_f32(vsubq_f32(vld1q_f32(xb + i), vm), vi);
            vst1q_f32(yb + i, vmlaq_f32(vld1q_f32(ln.b + i), n, vld1q_f32(ln.w + i)));
        }
#else
        float sum = 0.0f; for (int i = 0; i < UMD_D; ++i) sum += xb[i];
        const float mean = sum * inv_d;
        float sq = 0.0f; for (int i = 0; i < UMD_D; ++i) { float d = xb[i] - mean; sq += d * d; }
        const float inv_std = 1.0f / std::sqrt(sq * inv_d + 1e-5f);
        for (int i = 0; i < UMD_D; ++i) yb[i] = (xb[i] - mean) * inv_std * ln.w[i] + ln.b[i];
#endif
    }
}

static inline void umd_quant_vec_i8(const float* src, int n, int8_t* dst_q, float* dst_s) {
#ifdef __ARM_NEON
    float32x4_t vm = vdupq_n_f32(0.0f);
    for (int i = 0; i < n; i += 4) vm = vmaxq_f32(vm, vabsq_f32(vld1q_f32(src + i)));
    float32x2_t m2 = vmax_f32(vget_low_f32(vm), vget_high_f32(vm));
    float mx = vget_lane_f32(vpmax_f32(m2, m2), 0);
    float sc = (mx > 1e-12f) ? (mx / 127.0f) : 1.0f;
    *dst_s = sc;
    float32x4_t vi = vdupq_n_f32(1.0f / sc), vh = vdupq_n_f32(0.5f), vnh = vdupq_n_f32(-0.5f), vz = vdupq_n_f32(0.0f);
    for (int i = 0; i < n; i += 8) {
        float32x4_t a0 = vmulq_f32(vld1q_f32(src + i), vi), a1 = vmulq_f32(vld1q_f32(src + i + 4), vi);
        a0 = vaddq_f32(a0, vbslq_f32(vcgeq_f32(a0, vz), vh, vnh));
        a1 = vaddq_f32(a1, vbslq_f32(vcgeq_f32(a1, vz), vh, vnh));
        vst1_s8(dst_q + i, vqmovn_s16(vcombine_s16(vqmovn_s32(vcvtq_s32_f32(a0)), vqmovn_s32(vcvtq_s32_f32(a1)))));
    }
#else
    float mx = 0.0f; for (int i = 0; i < n; ++i) { float a = std::fabs(src[i]); if (a > mx) mx = a; }
    float sc = (mx > 1e-12f) ? (mx / 127.0f) : 1.0f; *dst_s = sc; float inv = 1.0f / sc;
    for (int i = 0; i < n; ++i) dst_q[i] = static_cast<int8_t>(std::max(-127, std::min(127, static_cast<int>(std::lround(src[i] * inv)))));
#endif
}

static inline void umd_untile_store(const float* y_hw, int d, int bsz, float* dst, bool add_res, const bool* dead = nullptr) {
#ifdef __ARM_NEON
    if (bsz == 4 && (!dead || (!dead[0] && !dead[1] && !dead[2] && !dead[3]))) {
        float *p0 = dst, *p1 = dst + d, *p2 = dst + 2 * d, *p3 = dst + 3 * d;
        for (int r = 0; r < d; r += 4) {
            float32x4x4_t t = vld4q_f32(y_hw + static_cast<size_t>(r) * 4);
            if (add_res) {
                vst1q_f32(p0 + r, vaddq_f32(vld1q_f32(p0 + r), t.val[0]));
                vst1q_f32(p1 + r, vaddq_f32(vld1q_f32(p1 + r), t.val[1]));
                vst1q_f32(p2 + r, vaddq_f32(vld1q_f32(p2 + r), t.val[2]));
                vst1q_f32(p3 + r, vaddq_f32(vld1q_f32(p3 + r), t.val[3]));
            } else {
                vst1q_f32(p0 + r, t.val[0]); vst1q_f32(p1 + r, t.val[1]);
                vst1q_f32(p2 + r, t.val[2]); vst1q_f32(p3 + r, t.val[3]);
            }
        }
        return;
    }
#endif
    for (int r = 0; r < d; ++r) {
        const float* src = y_hw + static_cast<size_t>(r) * bsz;
        for (int b = 0; b < bsz; ++b) {
            if (dead && dead[b]) continue;
            float& ref = dst[static_cast<size_t>(b) * d + r];
            ref = add_res ? (ref + src[b]) : src[b];
        }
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
    static std::vector<int8_t> xq;
    static std::vector<float> xs, rv;
    xq.resize(static_cast<size_t>(bsz) * n);
    xs.resize(static_cast<size_t>(bsz) * ng);
    rv.resize(static_cast<size_t>(bsz) * d);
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
    int bsz, int seq_len, int max_seq, float* out_all,
    const bool* finished = nullptr, const int* lane_lens = nullptr, int slot_base = 0
) {
    constexpr float kScale = 0.20412415f;
    #pragma omp parallel for schedule(static)
    for (int bh = 0; bh < bsz * UMD_HEADS; ++bh) {
        const int b = bh >> 4;
        if (finished && finished[b]) continue;
        const int h = bh & 15;
        const int cur_len = lane_lens ? lane_lens[b] : seq_len;
        const float* qh = q_all + static_cast<size_t>(bh) * UMD_QK_D;
        const size_t bh_off = (static_cast<size_t>(slot_base + b) * UMD_HEADS + h) * max_seq;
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
        for (int s = 0; s < cur_len; ++s) {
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
        for (int s = 0; s < cur_len; ++s) {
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
        for (int s = 0; s < cur_len; ++s) {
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
        for (int s = 0; s < cur_len; ++s) {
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
    const uint8_t* embed_mmap = nullptr;
    size_t embed_mmap_sz = 0;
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
        if (embed_mmap && embed_mmap != MAP_FAILED) { ::munmap(const_cast<uint8_t*>(embed_mmap), embed_mmap_sz); embed_mmap = nullptr; embed_mmap_sz = 0; }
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
        {
            struct stat est{};
            if (::fstat(embed_fd, &est) == 0 && est.st_size > 0) {
                embed_mmap_sz = static_cast<size_t>(est.st_size);
                void* ep = ::mmap(nullptr, embed_mmap_sz, PROT_READ, MAP_SHARED, embed_fd, 0);
                if (ep != MAP_FAILED) embed_mmap = static_cast<const uint8_t*>(ep);
            }
        }
        dec_fd = ::open((model_dir + "/unimer_dec_fpga.bin").c_str(), O_RDONLY);
        if (dec_fd >= 0) {
            struct stat st{};
            if (::fstat(dec_fd, &st) == 0 && st.st_size > 0) {
                dec_mmap_sz = static_cast<size_t>(st.st_size);
                void* p = ::mmap(nullptr, dec_mmap_sz, PROT_READ, MAP_SHARED, dec_fd, 0);
                if (p != MAP_FAILED) dec_mmap = static_cast<const uint8_t*>(p);
            }
        }

        const size_t c_slots = static_cast<size_t>(UMD_LAYERS) * UMD_MAX_SLOTS * UMD_HEADS * UMD_MAX_SRC;
        const size_t s_slots = static_cast<size_t>(UMD_LAYERS) * UMD_MAX_SLOTS * UMD_HEADS * UMD_MAX_T;
        ck_q.assign(c_slots * UMD_QK_D, 0); ck_s.assign(c_slots, 1.0f);
        cv_q.assign(c_slots * UMD_V_D, 0);  cv_s.assign(c_slots, 1.0f);
        sk_q.assign(s_slots * UMD_QK_D, 0); sk_s.assign(s_slots, 1.0f);
        sv_q.assign(s_slots * UMD_V_D, 0);  sv_s.assign(s_slots, 1.0f);
        loaded = true;
        return true;
    }

    static inline float umd_f16_to_f32(uint16_t h) {
        uint32_t s = (static_cast<uint32_t>(h) & 0x8000u) << 16;
        uint32_t e = (h >> 10) & 0x1Fu, m = h & 0x03FFu, u = 0;
        if (e == 0) {
            if (m != 0) {
                e = 127 - 14;
                while ((m & 0x0400u) == 0) { m <<= 1; --e; }
                u = s | (e << 23) | ((m & 0x03FFu) << 13);
            } else u = s;
        } else if (e == 31) u = s | 0x7F800000u | (m << 13);
        else u = s | ((e + 112u) << 23) | (m << 13);
        float f; std::memcpy(&f, &u, 4); return f;
    }

    void embed_lookup_add_pos(const int* toks, const int* steps, int bsz, float* out, const bool* dead = nullptr) const {
        uint8_t row_buf[864];
        for (int b = 0; b < bsz; ++b) {
            if (dead && dead[b]) continue;
            const float* ppos = pos_emb.data() + static_cast<size_t>(std::min(steps[b] + 2, max_pos - 1)) * UMD_D;
            int tid = std::max(0, std::min(49999, toks[b]));
            const uint8_t* row = (embed_mmap && static_cast<size_t>(tid + 1) * 864u <= embed_mmap_sz)
                ? (embed_mmap + static_cast<size_t>(tid) * 864u) : nullptr;
            if (!row) {
                if (::pread(embed_fd, row_buf, sizeof(row_buf), static_cast<off_t>(tid) * 864) != 864) std::memset(row_buf, 0, sizeof(row_buf));
                row = row_buf;
            }
            const float* sc = reinterpret_cast<const float*>(row);
            const int8_t* q = reinterpret_cast<const int8_t*>(row + 96);
            float* dst = out + static_cast<size_t>(b) * UMD_D;
            for (int g = 0; g < 24; ++g) {
                const int base = g << 5;
#ifdef __ARM_NEON
                float32x4_t vs = vdupq_n_f32(sc[g]);
                for (int i = 0; i < 32; i += 8) {
                    int16x8_t q16 = vmovl_s8(vld1_s8(q + base + i));
                    vst1q_f32(dst + base + i,     vmlaq_f32(vld1q_f32(ppos + base + i),     vs, vcvtq_f32_s32(vmovl_s16(vget_low_s16(q16)))));
                    vst1q_f32(dst + base + i + 4, vmlaq_f32(vld1q_f32(ppos + base + i + 4), vs, vcvtq_f32_s32(vmovl_s16(vget_high_s16(q16)))));
                }
#else
                const float s = sc[g];
                for (int i = 0; i < 32; ++i) dst[base + i] = static_cast<float>(q[base + i]) * s + ppos[base + i];
#endif
            }
        }
    }

    struct UmdGroup {
        int slot_id = 0, kv_base = 0, bsz = 0;
        int item_idx[4] = {-1, -1, -1, -1};
        int cur_tok[4]  = {0, 0, 0, 0};
        int step[4]     = {0, 0, 0, 0};
        bool dead[4]    = {true, true, true, true};
        float h[4 * UMD_D], ln[4 * UMD_D], qkv[4 * 1536], q[4 * 384], attn[4 * UMD_D];
        bool has_live() const { for (int i = 0; i < bsz; ++i) if (!dead[i]) return true; return false; }
        int live_count() const { int c = 0; for (int i = 0; i < bsz; ++i) if (!dead[i]) ++c; return c; }
    };

    static inline uint64_t now_us() {
        return static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::microseconds>(
            std::chrono::steady_clock::now().time_since_epoch()).count());
    }

    static inline void stage_x_slot(pynq_llm::FpgaGemvDriver& drv, int slot, const float* x, int n, int bsz, const bool* dead) {
        int8_t xq[UMD_FFN];
        float xs[UMD_FFN / 32];
        for (int b = 0; b < bsz; ++b) {
            if (dead && dead[b]) continue;
            pynq_llm::quantize_vec_q8(x + static_cast<size_t>(b) * n, n, xq, xs);
            drv.stage_input_x_slot(slot, xq, xs, n, b);
        }
    }

    static inline uint64_t launch_m(pynq_llm::FpgaGemvDriver& drv, int slot, uint32_t hid, int bsz, uint32_t act, bool out_q8) {
        const auto* meta = drv.get_handle(hid);
        const bool hw_b = meta->has_bias && meta->phy_bias != 0u && meta->d <= 5120;
        uint64_t t0 = now_us();
        drv.launch_slot(slot, *meta, bsz, static_cast<int>(act), hw_b, out_q8);
        return t0;
    }

    static inline const float* wait_m_honest(pynq_llm::FpgaGemvDriver& drv, int slot, uint64_t t0, uint64_t& ref_us, uint64_t& pl_us) {
        bool early = false;
        const float* y = drv.wait_slot(slot, nullptr, &early);
        uint64_t dt = now_us() - t0;
        if (early && ref_us > 0) pl_us += std::min(dt, ref_us); else { pl_us += dt; ref_us = dt; }
        return y;
    }

    static inline void wait_u64_honest(pynq_llm::FpgaGemvDriver& drv, int slot, uint64_t t0, uint64_t& ref_us, uint64_t& pl_us) {
        bool early = false;
        drv.wait_slot_u64(slot, &early);
        uint64_t dt = now_us() - t0;
        if (early && ref_us > 0) pl_us += std::min(dt, ref_us); else { pl_us += dt; ref_us = dt; }
    }

    static inline void wait_argmax_honest(pynq_llm::FpgaGemvDriver& drv, int* out_idx, int bsz, uint64_t t0, uint64_t& ref_us, uint64_t& pl_us) {
        bool early = false;
        drv.wait_argmax_batch(out_idx, bsz, &early);
        uint64_t dt = now_us() - t0;
        if (early && ref_us > 0) pl_us += std::min(dt, ref_us); else { pl_us += dt; ref_us = dt; }
    }

    void copy_kv_slot(int src_s, int dst_s, int src_len, int self_len) {
        for (int l = 0; l < UMD_LAYERS; ++l) {
            const size_t cl = static_cast<size_t>(l) * UMD_MAX_SLOTS * UMD_HEADS * UMD_MAX_SRC;
            const size_t sl = static_cast<size_t>(l) * UMD_MAX_SLOTS * UMD_HEADS * UMD_MAX_T;
            for (int h = 0; h < UMD_HEADS; ++h) {
                const size_t cs = cl + (static_cast<size_t>(src_s) * UMD_HEADS + h) * UMD_MAX_SRC;
                const size_t cd = cl + (static_cast<size_t>(dst_s) * UMD_HEADS + h) * UMD_MAX_SRC;
                std::memcpy(ck_q.data() + cd * UMD_QK_D, ck_q.data() + cs * UMD_QK_D, static_cast<size_t>(src_len) * UMD_QK_D);
                std::memcpy(ck_s.data() + cd, ck_s.data() + cs, static_cast<size_t>(src_len) * sizeof(float));
                std::memcpy(cv_q.data() + cd * UMD_V_D, cv_q.data() + cs * UMD_V_D, static_cast<size_t>(src_len) * UMD_V_D);
                std::memcpy(cv_s.data() + cd, cv_s.data() + cs, static_cast<size_t>(src_len) * sizeof(float));
                if (self_len > 0) {
                    const size_t ss = sl + (static_cast<size_t>(src_s) * UMD_HEADS + h) * UMD_MAX_T;
                    const size_t sd = sl + (static_cast<size_t>(dst_s) * UMD_HEADS + h) * UMD_MAX_T;
                    std::memcpy(sk_q.data() + sd * UMD_QK_D, sk_q.data() + ss * UMD_QK_D, static_cast<size_t>(self_len) * UMD_QK_D);
                    std::memcpy(sk_s.data() + sd, sk_s.data() + ss, static_cast<size_t>(self_len) * sizeof(float));
                    std::memcpy(sv_q.data() + sd * UMD_V_D, sv_q.data() + ss * UMD_V_D, static_cast<size_t>(self_len) * UMD_V_D);
                    std::memcpy(sv_s.data() + sd, sv_s.data() + ss, static_cast<size_t>(self_len) * sizeof(float));
                }
            }
        }
    }

    void ps_self_attn(UmdGroup& g, int l, uint64_t& ps_us) {
        uint64_t t0 = now_us();
        const size_t sl_off = static_cast<size_t>(l) * UMD_MAX_SLOTS * UMD_HEADS * UMD_MAX_T;
        int lens[4] = {1, 1, 1, 1};
        for (int b = 0; b < g.bsz; ++b) {
            if (g.dead[b]) continue;
            const int st = std::min(g.step[b], UMD_MAX_T - 1);
            lens[b] = st + 1;
            const float* r = g.qkv + static_cast<size_t>(b) * 1536;
            std::memcpy(g.q + static_cast<size_t>(b) * 384, r, 384 * sizeof(float));
            for (int hi = 0; hi < UMD_HEADS; ++hi) {
                const size_t slot = sl_off + (static_cast<size_t>(g.kv_base + b) * UMD_HEADS + hi) * UMD_MAX_T + st;
                umd_quant_vec_i8(r + 384 + hi * UMD_QK_D, UMD_QK_D, sk_q.data() + slot * UMD_QK_D, &sk_s[slot]);
                umd_quant_vec_i8(r + 768 + hi * UMD_V_D, UMD_V_D, sv_q.data() + slot * UMD_V_D, &sv_s[slot]);
            }
        }
        umd_attn_int8(g.q, sk_q.data() + sl_off * UMD_QK_D, sk_s.data() + sl_off,
                      sv_q.data() + sl_off * UMD_V_D, sv_s.data() + sl_off,
                      g.bsz, 0, UMD_MAX_T, g.attn, g.dead, lens, g.kv_base);
        ps_us += now_us() - t0;
    }

    void ps_cross_attn(UmdGroup& g, int l, int src_len, uint64_t& ps_us) {
        uint64_t t0 = now_us();
        const size_t cl_off = static_cast<size_t>(l) * UMD_MAX_SLOTS * UMD_HEADS * UMD_MAX_SRC;
        umd_attn_int8(g.q, ck_q.data() + cl_off * UMD_QK_D, ck_s.data() + cl_off,
                      cv_q.data() + cl_off * UMD_V_D, cv_s.data() + cl_off,
                      g.bsz, src_len, UMD_MAX_SRC, g.attn, g.dead, nullptr, g.kv_base);
        ps_us += now_us() - t0;
    }

    void scatter_ckv_tile(int l, int g_slot, const float* buf, int r_base, int tb) {
        const size_t l_off = static_cast<size_t>(l) * UMD_MAX_SLOTS * UMD_HEADS * UMD_MAX_SRC;
        for (int bi = 0; bi < tb; ++bi) {
            const float* kvp = buf + static_cast<size_t>(bi) * 1152;
            for (int h = 0; h < UMD_HEADS; ++h) {
                const size_t sl = l_off + (static_cast<size_t>(g_slot) * UMD_HEADS + h) * UMD_MAX_SRC + (r_base + bi);
                umd_quant_vec_i8(kvp + h * UMD_QK_D, UMD_QK_D, ck_q.data() + sl * UMD_QK_D, &ck_s[sl]);
                umd_quant_vec_i8(kvp + 384 + h * UMD_V_D, UMD_V_D, cv_q.data() + sl * UMD_V_D, &cv_s[sl]);
            }
        }
    }

    void prefill_one_slot(
        pynq_llm::FpgaGemvDriver& drv, const uint8_t* raw_enc, bool in_fp16, int item_idx,
        int g_slot, int src_len, bool use_fpga, uint64_t& pl_us, uint64_t& ps_us
    ) {
        static thread_local float enc_f32[UMD_MAX_SRC * UMD_D];
        uint64_t tp0 = now_us();
        const size_t n_el = static_cast<size_t>(src_len) * UMD_D;
        if (in_fp16) {
            const uint16_t* hp = reinterpret_cast<const uint16_t*>(raw_enc) + static_cast<size_t>(item_idx) * n_el;
            for (size_t i = 0; i < n_el; ++i) enc_f32[i] = umd_f16_to_f32(hp[i]);
        } else {
            std::memcpy(enc_f32, reinterpret_cast<const float*>(raw_enc) + static_cast<size_t>(item_idx) * n_el, n_el * sizeof(float));
        }
        ps_us += now_us() - tp0;
        float tile_out[4 * 1152];
        uint64_t ref_ckv = 0;
        for (int l = 0; l < UMD_LAYERS; ++l) {
            const auto* meta = drv.get_handle(lh[l].ckv);
            if (!use_fpga) {
                uint64_t a0 = now_us();
                const uint8_t* wp = mat_ptr(lh[l].ckv);
                for (int r0 = 0; r0 < src_len; r0 += 4) {
                    int tb = std::min(4, src_len - r0);
                    umd_arm_gemm_cached(wp, *meta, enc_f32 + static_cast<size_t>(r0) * UMD_D, tb, ACT_LINEAR, tile_out, nullptr);
                    scatter_ckv_tile(l, g_slot, tile_out, r0, tb);
                }
                ps_us += now_us() - a0;
                continue;
            }
            int prev_sl = -1, prev_r0 = 0, prev_tb = 0;
            uint64_t prev_t0 = 0;
            for (int r0 = 0, ti = 0; r0 < src_len; r0 += 4, ++ti) {
                int sl = ti & 1, tb = std::min(4, src_len - r0);
                uint64_t p0 = now_us();
                stage_x_slot(drv, sl, enc_f32 + static_cast<size_t>(r0) * UMD_D, UMD_D, tb, nullptr);
                ps_us += now_us() - p0;
                const float* py = (prev_sl >= 0) ? wait_m_honest(drv, prev_sl, prev_t0, ref_ckv, pl_us) : nullptr;
                uint64_t t0 = launch_m(drv, sl, lh[l].ckv, tb, ACT_LINEAR, false);
                if (py) {
                    uint64_t s0 = now_us();
                    umd_untile_store(py, 1152, prev_tb, tile_out, false, nullptr);
                    scatter_ckv_tile(l, g_slot, tile_out, prev_r0, prev_tb);
                    ps_us += now_us() - s0;
                }
                prev_sl = sl; prev_r0 = r0; prev_tb = tb; prev_t0 = t0;
            }
            if (prev_sl >= 0) {
                const float* ly = wait_m_honest(drv, prev_sl, prev_t0, ref_ckv, pl_us);
                uint64_t s0 = now_us();
                umd_untile_store(ly, 1152, prev_tb, tile_out, false, nullptr);
                scatter_ckv_tile(l, g_slot, tile_out, prev_r0, prev_tb);
                ps_us += now_us() - s0;
            }
        }
    }

    void run_one_grp(
        pynq_llm::FpgaGemvDriver& drv, UmdGroup& g, uint32_t hid, const float* x,
        float* dst, bool add_res, uint32_t act, bool use_fpga, int* argm,
        uint64_t& pl_us, uint64_t& ps_us
    ) const {
        const auto* m = drv.get_handle(hid);
        if (!use_fpga) {
            uint64_t a0 = now_us();
            float tmp[4 * UMD_D];
            umd_arm_gemm_cached(mat_ptr(hid), *m, x, g.bsz, act, add_res ? tmp : dst, argm);
            if (add_res && dst) {
                for (int b = 0; b < g.bsz; ++b)
                    if (!g.dead[b]) for (int i = 0; i < m->d; ++i) dst[static_cast<size_t>(b) * m->d + i] += tmp[static_cast<size_t>(b) * m->d + i];
            }
            ps_us += now_us() - a0;
            return;
        }
        uint64_t p0 = now_us();
        stage_x_slot(drv, g.slot_id, x, m->n, g.bsz, g.dead);
        ps_us += now_us() - p0;
        uint64_t t0 = launch_m(drv, g.slot_id, hid, g.bsz, act, false), d0 = 0;
        if (act == ACT_ARGMAX) { wait_argmax_honest(drv, argm, g.bsz, t0, d0, pl_us); return; }
        const float* y = wait_m_honest(drv, g.slot_id, t0, d0, pl_us);
        uint64_t u0 = now_us();
        umd_untile_store(y, m->d, g.bsz, dst, add_res, g.dead);
        ps_us += now_us() - u0;
    }

    void step_single_group(
        pynq_llm::FpgaGemvDriver& drv, UmdGroup& g, int src_len, bool use_fpga,
        int* next_tok, uint64_t& pl_us, uint64_t& ps_us
    ) {
        uint64_t p0 = now_us();
        embed_lookup_add_pos(g.cur_tok, g.step, g.bsz, g.ln, g.dead);
        umd_layernorm(ln_emb, g.ln, g.h, g.bsz, g.dead);
        ps_us += now_us() - p0;
        for (int l = 0; l < UMD_LAYERS; ++l) {
            p0 = now_us(); umd_layernorm(sa_ln[l], g.h, g.ln, g.bsz, g.dead); ps_us += now_us() - p0;
            run_one_grp(drv, g, lh[l].sqkv, g.ln, g.qkv, false, ACT_LINEAR, use_fpga, nullptr, pl_us, ps_us);
            ps_self_attn(g, l, ps_us);
            run_one_grp(drv, g, lh[l].so, g.attn, g.h, true, ACT_LINEAR, use_fpga, nullptr, pl_us, ps_us);
            p0 = now_us(); umd_layernorm(ca_ln[l], g.h, g.ln, g.bsz, g.dead); ps_us += now_us() - p0;
            run_one_grp(drv, g, lh[l].cq, g.ln, g.q, false, ACT_LINEAR, use_fpga, nullptr, pl_us, ps_us);
            ps_cross_attn(g, l, src_len, ps_us);
            run_one_grp(drv, g, lh[l].co, g.attn, g.h, true, ACT_LINEAR, use_fpga, nullptr, pl_us, ps_us);
            p0 = now_us(); umd_layernorm(fn_ln[l], g.h, g.ln, g.bsz, g.dead); ps_us += now_us() - p0;
            if (!use_fpga) {
                uint64_t a0 = now_us();
                float mid[4 * UMD_FFN], out[4 * UMD_D];
                umd_arm_gemm_cached(mat_ptr(lh[l].fc1), *drv.get_handle(lh[l].fc1), g.ln, g.bsz, ACT_GELU, mid, nullptr);
                umd_arm_gemm_cached(mat_ptr(lh[l].fc2), *drv.get_handle(lh[l].fc2), mid, g.bsz, ACT_LINEAR, out, nullptr);
                for (int b = 0; b < g.bsz; ++b) if (!g.dead[b]) for (int i = 0; i < UMD_D; ++i) g.h[b * UMD_D + i] += out[b * UMD_D + i];
                ps_us += now_us() - a0;
            } else {
                p0 = now_us(); stage_x_slot(drv, g.slot_id, g.ln, UMD_D, g.bsz, g.dead); ps_us += now_us() - p0;
                uint64_t t0 = launch_m(drv, g.slot_id, lh[l].fc1, g.bsz, ACT_GELU, true), d0 = 0;
                wait_u64_honest(drv, g.slot_id, t0, d0, pl_us);
                uint64_t q0 = now_us(); drv.stage_q8_output_to_x_slot(g.slot_id, g.slot_id, UMD_FFN, g.bsz); ps_us += now_us() - q0;
                t0 = launch_m(drv, g.slot_id, lh[l].fc2, g.bsz, ACT_LINEAR, false); d0 = 0;
                const float* y = wait_m_honest(drv, g.slot_id, t0, d0, pl_us);
                uint64_t u0 = now_us(); umd_untile_store(y, UMD_D, g.bsz, g.h, true, g.dead); ps_us += now_us() - u0;
            }
        }
        p0 = now_us(); umd_layernorm(ln_final, g.h, g.ln, g.bsz, g.dead); ps_us += now_us() - p0;
        run_one_grp(drv, g, lm_handle, g.ln, nullptr, false, ACT_ARGMAX, use_fpga, next_tok, pl_us, ps_us);
    }

    void step_dual_pingpong(
        pynq_llm::FpgaGemvDriver& drv, UmdGroup& g0, UmdGroup& g1, int src_len,
        int* tok0, int* tok1, uint64_t& pl_us, uint64_t& ps_us, uint64_t ref[7]
    ) {
        auto prep_emb = [&](UmdGroup& g) {
            uint64_t p0 = now_us();
            embed_lookup_add_pos(g.cur_tok, g.step, g.bsz, g.ln, g.dead);
            umd_layernorm(ln_emb, g.ln, g.h, g.bsz, g.dead);
            umd_layernorm(sa_ln[0], g.h, g.ln, g.bsz, g.dead);
            stage_x_slot(drv, g.slot_id, g.ln, UMD_D, g.bsz, g.dead);
            ps_us += now_us() - p0;
        };
        auto do_sa = [&](UmdGroup& g, const float* y, int l) {
            uint64_t p0 = now_us(); umd_untile_store(y, 1536, g.bsz, g.qkv, false, g.dead); ps_us += now_us() - p0;
            ps_self_attn(g, l, ps_us);
            p0 = now_us(); stage_x_slot(drv, g.slot_id, g.attn, UMD_D, g.bsz, g.dead); ps_us += now_us() - p0;
        };
        auto do_post_ln = [&](UmdGroup& g, const float* y, const UmdLN& ln) {
            uint64_t p0 = now_us();
            umd_untile_store(y, UMD_D, g.bsz, g.h, true, g.dead);
            umd_layernorm(ln, g.h, g.ln, g.bsz, g.dead);
            stage_x_slot(drv, g.slot_id, g.ln, UMD_D, g.bsz, g.dead);
            ps_us += now_us() - p0;
        };
        auto do_ca = [&](UmdGroup& g, const float* y, int l) {
            uint64_t p0 = now_us(); umd_untile_store(y, 384, g.bsz, g.q, false, g.dead); ps_us += now_us() - p0;
            ps_cross_attn(g, l, src_len, ps_us);
            p0 = now_us(); stage_x_slot(drv, g.slot_id, g.attn, UMD_D, g.bsz, g.dead); ps_us += now_us() - p0;
        };

        prep_emb(g0);
        uint64_t t0 = launch_m(drv, 0, lh[0].sqkv, g0.bsz, ACT_LINEAR, false), t1 = 0;
        prep_emb(g1);

        for (int l = 0; l < UMD_LAYERS; ++l) {
            const float* y0 = wait_m_honest(drv, 0, t0, ref[0], pl_us);
            t1 = launch_m(drv, 1, lh[l].sqkv, g1.bsz, ACT_LINEAR, false);
            do_sa(g0, y0, l);
            const float* y1 = wait_m_honest(drv, 1, t1, ref[0], pl_us);
            t0 = launch_m(drv, 0, lh[l].so, g0.bsz, ACT_LINEAR, false);
            do_sa(g1, y1, l);

            y0 = wait_m_honest(drv, 0, t0, ref[1], pl_us);
            t1 = launch_m(drv, 1, lh[l].so, g1.bsz, ACT_LINEAR, false);
            do_post_ln(g0, y0, ca_ln[l]);
            y1 = wait_m_honest(drv, 1, t1, ref[1], pl_us);
            t0 = launch_m(drv, 0, lh[l].cq, g0.bsz, ACT_LINEAR, false);
            do_post_ln(g1, y1, ca_ln[l]);

            y0 = wait_m_honest(drv, 0, t0, ref[2], pl_us);
            t1 = launch_m(drv, 1, lh[l].cq, g1.bsz, ACT_LINEAR, false);
            do_ca(g0, y0, l);
            y1 = wait_m_honest(drv, 1, t1, ref[2], pl_us);
            t0 = launch_m(drv, 0, lh[l].co, g0.bsz, ACT_LINEAR, false);
            do_ca(g1, y1, l);

            y0 = wait_m_honest(drv, 0, t0, ref[3], pl_us);
            t1 = launch_m(drv, 1, lh[l].co, g1.bsz, ACT_LINEAR, false);
            do_post_ln(g0, y0, fn_ln[l]);
            y1 = wait_m_honest(drv, 1, t1, ref[3], pl_us);
            t0 = launch_m(drv, 0, lh[l].fc1, g0.bsz, ACT_GELU, true);
            do_post_ln(g1, y1, fn_ln[l]);

            wait_u64_honest(drv, 0, t0, ref[4], pl_us);
            uint64_t q0 = now_us(); drv.stage_q8_output_to_x_slot(0, 0, UMD_FFN, g0.bsz); ps_us += now_us() - q0;
            t0 = launch_m(drv, 0, lh[l].fc2, g0.bsz, ACT_LINEAR, false);
            y0 = wait_m_honest(drv, 0, t0, ref[5], pl_us);
            t1 = launch_m(drv, 1, lh[l].fc1, g1.bsz, ACT_GELU, true);
            do_post_ln(g0, y0, (l + 1 < UMD_LAYERS) ? sa_ln[l + 1] : ln_final);

            wait_u64_honest(drv, 1, t1, ref[4], pl_us);
            q0 = now_us(); drv.stage_q8_output_to_x_slot(1, 1, UMD_FFN, g1.bsz); ps_us += now_us() - q0;
            t1 = launch_m(drv, 1, lh[l].fc2, g1.bsz, ACT_LINEAR, false);
            y1 = wait_m_honest(drv, 1, t1, ref[5], pl_us);
            if (l + 1 < UMD_LAYERS) t0 = launch_m(drv, 0, lh[l + 1].sqkv, g0.bsz, ACT_LINEAR, false);
            else t0 = launch_m(drv, 0, lm_handle, g0.bsz, ACT_ARGMAX, false);
            do_post_ln(g1, y1, (l + 1 < UMD_LAYERS) ? sa_ln[l + 1] : ln_final);
        }
        wait_argmax_honest(drv, tok0, g0.bsz, t0, ref[6], pl_us);
        t1 = launch_m(drv, 1, lm_handle, g1.bsz, ACT_ARGMAX, false);
        wait_argmax_honest(drv, tok1, g1.bsz, t1, ref[6], pl_us);
    }

    bool decode_queue(
        pynq_llm::FpgaGemvDriver& drv, const uint8_t* raw_enc, bool in_fp16,
        int n_items, int src_len, int max_steps, bool use_fpga,
        std::vector<std::vector<int32_t>>& out_seqs,
        uint32_t& out_pl_us, uint32_t& out_ps_us, uint32_t& out_steps
    ) {
        if (!loaded || n_items < 1 || n_items > UMD_MAX_QUEUE_N || src_len < 1 || src_len > UMD_MAX_SRC) return false;
        if (max_steps > UMD_MAX_T) max_steps = UMD_MAX_T;
        uint64_t pl_us = 0, ps_us = 0;
        uint64_t ref[7] = {0, 0, 0, 0, 0, 0, 0};
        out_seqs.assign(static_cast<size_t>(n_items), {});
        for (int i = 0; i < n_items; ++i) out_seqs[i].reserve(64);

        UmdGroup g0, g1;
        g0.slot_id = 0; g0.kv_base = 0;
        g1.slot_id = 1; g1.kv_base = 4;
        int next_q = 0;

        auto assign_lane = [&](UmdGroup& g, int b, int idx) {
            g.item_idx[b] = idx; g.cur_tok[b] = 0; g.step[b] = 0; g.dead[b] = false;
            prefill_one_slot(drv, raw_enc, in_fp16, idx, g.kv_base + b, src_len, use_fpga, pl_us, ps_us);
        };
        g0.bsz = std::min(4, n_items);
        for (int b = 0; b < g0.bsz; ++b) assign_lane(g0, b, next_q++);
        if (use_fpga && next_q < n_items) {
            g1.bsz = std::min(4, n_items - next_q);
            for (int b = 0; b < g1.bsz; ++b) assign_lane(g1, b, next_q++);
        }

        auto commit_and_refill = [&](UmdGroup& g, const int* ntok) {
            for (int b = 0; b < g.bsz; ++b) {
                if (g.dead[b]) continue;
                int nt = std::max(0, std::min(49999, ntok[b]));
                out_seqs[g.item_idx[b]].push_back(static_cast<int32_t>(nt));
                ++g.step[b];
                if (nt == 2 || g.step[b] >= max_steps) {
                    if (next_q < n_items) assign_lane(g, b, next_q++);
                    else { g.dead[b] = true; g.cur_tok[b] = 1; }
                } else {
                    g.cur_tok[b] = nt;
                }
            }
        };

        auto try_tail_merge = [&]() {
            if (next_q < n_items || !g0.has_live() || !g1.has_live()) return;
            if (g0.live_count() + g1.live_count() > 4) return;
            uint64_t m0 = now_us();
            for (int b1 = 0; b1 < g1.bsz; ++b1) {
                if (g1.dead[b1]) continue;
                int dst = -1;
                for (int b0 = 0; b0 < g0.bsz; ++b0) if (g0.dead[b0]) { dst = b0; break; }
                if (dst < 0 && g0.bsz < 4) dst = g0.bsz++;
                if (dst < 0) break;
                copy_kv_slot(g1.kv_base + b1, g0.kv_base + dst, src_len, g1.step[b1]);
                g0.item_idx[dst] = g1.item_idx[b1]; g0.cur_tok[dst] = g1.cur_tok[b1];
                g0.step[dst] = g1.step[b1]; g0.dead[dst] = false;
                g1.dead[b1] = true;
            }
            if (!g1.has_live()) g1.bsz = 0;
            ps_us += now_us() - m0;
        };

        uint32_t steps_done = 0;
        int tok0[4] = {2, 2, 2, 2}, tok1[4] = {2, 2, 2, 2};
        while (g0.has_live() || g1.has_live()) {
            try_tail_merge();
            if (use_fpga && g0.has_live() && g1.has_live()) {
                step_dual_pingpong(drv, g0, g1, src_len, tok0, tok1, pl_us, ps_us, ref);
                steps_done += 2;
                commit_and_refill(g0, tok0);
                commit_and_refill(g1, tok1);
            } else {
                UmdGroup& ag = g0.has_live() ? g0 : g1;
                step_single_group(drv, ag, src_len, use_fpga, tok0, pl_us, ps_us);
                steps_done += 1;
                commit_and_refill(ag, tok0);
            }
        }
        out_pl_us = static_cast<uint32_t>(pl_us);
        out_ps_us = static_cast<uint32_t>(ps_us);
        out_steps = steps_done;
        return true;
    }
};
#endif

} // namespace fpga_tensor
