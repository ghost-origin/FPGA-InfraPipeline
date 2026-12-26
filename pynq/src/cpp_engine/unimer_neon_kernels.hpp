#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

#ifdef __ARM_NEON
#include <arm_neon.h>
#endif

#include "fpga_gemv_driver.hpp"
#include "gemv_backend.hpp"

namespace fpga_tensor {

constexpr int UMD_K_D      = 768;
constexpr int UMD_K_HEADS  = 16;
constexpr int UMD_K_QK_D   = 24;
constexpr int UMD_K_V_D    = 48;
constexpr int UMD_K_MAX_T  = 256;

static inline float umd_f16_to_f32_scalar(uint16_t h) {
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
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

static inline void umd_f16_to_f32_buf(const uint16_t* src, float* dst, size_t n) {
    size_t i = 0;
#ifdef __ARM_NEON
    const uint32x4_t v_mask_s   = vdupq_n_u32(0x8000u);
    const uint32x4_t v_mask_abs = vdupq_n_u32(0x7FFFu);
    const uint32x4_t v_mask_e   = vdupq_n_u32(0x1Fu);
    const uint32x4_t v_mask_m   = vdupq_n_u32(0x03FFu);
    const uint32x4_t v_e31      = vdupq_n_u32(31u);
    const uint32x4_t v_e112     = vdupq_n_u32(112u);
    const uint32x4_t v_inf_e    = vdupq_n_u32(0x7F800000u);
    const uint32x4_t v_zero     = vdupq_n_u32(0u);
    for (; i + 4 <= n; i += 4) {
        uint32x4_t h = vmovl_u16(vld1_u16(src + i));
        uint32x4_t exp = vandq_u32(vshrq_n_u32(h, 10), v_mask_e);
        uint32x4_t is_zero = vceqq_u32(vandq_u32(h, v_mask_abs), v_zero);
        uint32x4_t is_sub  = vbicq_u32(vceqq_u32(exp, v_zero), is_zero);
        uint32x2_t any_sub = vorr_u32(vget_low_u32(is_sub), vget_high_u32(is_sub));
        if (vget_lane_u32(vpmax_u32(any_sub, any_sub), 0) != 0u) {
            for (size_t k = 0; k < 4; ++k) dst[i + k] = umd_f16_to_f32_scalar(src[i + k]);
            continue;
        }
        uint32x4_t sign   = vshlq_n_u32(vandq_u32(h, v_mask_s), 16);
        uint32x4_t mant   = vshlq_n_u32(vandq_u32(h, v_mask_m), 13);
        uint32x4_t is_inf = vceqq_u32(exp, v_e31);
        uint32x4_t norm_u = vorrq_u32(vshlq_n_u32(vaddq_u32(exp, v_e112), 23), mant);
        uint32x4_t inf_u  = vorrq_u32(v_inf_e, mant);
        uint32x4_t mag    = vbslq_u32(is_zero, v_zero, vbslq_u32(is_inf, inf_u, norm_u));
        vst1q_f32(dst + i, vreinterpretq_f32_u32(vorrq_u32(sign, mag)));
    }
#endif
    for (; i < n; ++i) dst[i] = umd_f16_to_f32_scalar(src[i]);
}

static inline float umd_fast_exp_scalar(float x) {
    if (x < -20.0f) return 0.0f;
    float kf = std::floor(x * 1.44269504089f + 0.5f);
    int k = static_cast<int>(kf);
    float r = x - kf * 0.69314718056f;
    float p = 1.0f + r * (1.0f + r * (0.5f + r * (0.16666667f + r * 0.04166667f)));
    uint32_t eb = static_cast<uint32_t>(k + 127) << 23;
    float p2;
    std::memcpy(&p2, &eb, 4);
    return p * p2;
}

#ifdef __ARM_NEON
static inline float32x4_t umd_fast_exp_v4(float32x4_t x) {
    const float32x4_t v_log2e = vdupq_n_f32(1.44269504089f);
    const float32x4_t v_ln2   = vdupq_n_f32(0.69314718056f);
    const float32x4_t v_half  = vdupq_n_f32(0.5f);
    const float32x4_t v_one   = vdupq_n_f32(1.0f);
    const float32x4_t v_c3    = vdupq_n_f32(0.16666667f);
    const float32x4_t v_c4    = vdupq_n_f32(0.04166667f);
    float32x4_t t = vmlaq_f32(v_half, x, v_log2e);
    int32x4_t k   = vcvtq_s32_f32(t);
    float32x4_t kf = vcvtq_f32_s32(k);
    k  = vaddq_s32(k, vreinterpretq_s32_u32(vcgtq_f32(kf, t)));
    kf = vcvtq_f32_s32(k);
    float32x4_t r = vmlsq_f32(x, kf, v_ln2);
    float32x4_t p = vmlaq_f32(v_c3, r, v_c4);
    p = vmlaq_f32(v_half, r, p);
    p = vmlaq_f32(v_one, r, p);
    p = vmlaq_f32(v_one, r, p);
    float32x4_t p2 = vreinterpretq_f32_s32(vshlq_n_s32(vaddq_s32(k, vdupq_n_s32(127)), 23));
    return vmulq_f32(p, p2);
}
#endif

static inline void umd_quant_vec_i8_k(const float* src, int n, int8_t* dst_q, float* dst_s) {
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

static inline void umd_attn_head_fast(
    const float* qh, const int8_t* kh, const float* ksh,
    const int8_t* vh, const float* vsh, int cur_len, float* oh
) {
    constexpr float kScale = 0.20412415f;
    int8_t qq[UMD_K_QK_D];
    float qs = 1.0f;
    umd_quant_vec_i8_k(qh, UMD_K_QK_D, qq, &qs);
    const float q_ks = qs * kScale;
    float scores[UMD_K_MAX_T];
    float mx = -1e30f;
    int s = 0;
#ifdef __ARM_NEON
    const int8x8_t q0 = vld1_s8(qq), q1 = vld1_s8(qq + 8), q2 = vld1_s8(qq + 16);
    const float32x4_t vq_ks = vdupq_n_f32(q_ks);
    float32x4_t vmx = vdupq_n_f32(-1e30f);
    auto dot24 = [&](const int8_t* kp) -> int32x2_t {
        int16x8_t p01 = vmlal_s8(vmull_s8(q0, vld1_s8(kp)), q1, vld1_s8(kp + 8));
        int32x4_t acc = vpadalq_s16(vpaddlq_s16(p01), vmull_s8(q2, vld1_s8(kp + 16)));
        return vadd_s32(vget_low_s32(acc), vget_high_s32(acc));
    };
    for (; s + 4 <= cur_len; s += 4) {
        const int8_t* ks = kh + static_cast<size_t>(s) * UMD_K_QK_D;
        __builtin_prefetch(ks + 192, 0, 0);
        int32x2_t d01 = vpadd_s32(dot24(ks), dot24(ks + 24));
        int32x2_t d23 = vpadd_s32(dot24(ks + 48), dot24(ks + 72));
        float32x4_t vsc = vmulq_f32(vmulq_f32(vcvtq_f32_s32(vcombine_s32(d01, d23)), vld1q_f32(ksh + s)), vq_ks);
        vmx = vmaxq_f32(vmx, vsc);
        vst1q_f32(scores + s, vsc);
    }
    float32x2_t m2 = vmax_f32(vget_low_f32(vmx), vget_high_f32(vmx));
    mx = vget_lane_f32(vpmax_f32(m2, m2), 0);
    for (; s < cur_len; ++s) {
        const int8_t* ks = kh + static_cast<size_t>(s) * UMD_K_QK_D;
        int32x2_t p2 = dot24(ks);
        float sc = static_cast<float>(vget_lane_s32(vpadd_s32(p2, p2), 0)) * ksh[s] * q_ks;
        scores[s] = sc;
        if (sc > mx) mx = sc;
    }
    const float32x4_t v_mx = vdupq_n_f32(mx), v_cut = vdupq_n_f32(-10.5f), v_zero = vdupq_n_f32(0.0f);
    int es = 0;
    for (; es + 4 <= cur_len; es += 4) {
        float32x4_t d = vsubq_f32(vld1q_f32(scores + es), v_mx);
        uint32x4_t keep = vcgtq_f32(d, v_cut);
        float32x4_t e = vbslq_f32(keep, umd_fast_exp_v4(vmaxq_f32(d, v_cut)), v_zero);
        vst1q_f32(scores + es, e);
    }
    for (; es < cur_len; ++es) {
        float d = scores[es] - mx;
        scores[es] = (d > -10.5f) ? umd_fast_exp_scalar(d) : 0.0f;
    }
#else
    for (; s < cur_len; ++s) {
        const int8_t* ks = kh + static_cast<size_t>(s) * UMD_K_QK_D;
        int32_t dot = 0;
        for (int i = 0; i < UMD_K_QK_D; ++i) dot += static_cast<int32_t>(qq[i]) * static_cast<int32_t>(ks[i]);
        float sc = static_cast<float>(dot) * ksh[s] * q_ks;
        scores[s] = sc;
        if (sc > mx) mx = sc;
    }
    for (int es = 0; es < cur_len; ++es) {
        float d = scores[es] - mx;
        scores[es] = (d > -10.5f) ? umd_fast_exp_scalar(d) : 0.0f;
    }
#endif
    int act_idx[UMD_K_MAX_T];
    float act_w[UMD_K_MAX_T];
    int n_act = 0;
    float ssum = 0.0f, wsum = 0.0f;
    for (int i = 0; i < cur_len; ++i) {
        float e = scores[i];
        if (e > 0.0f) {
            ssum += e;
            float w = e * vsh[i];
            wsum += w;
            act_idx[n_act] = i;
            act_w[n_act] = w;
            ++n_act;
        }
    }
    if (ssum <= 1e-12f || wsum <= 1e-30f || n_act == 0) {
        std::memset(oh, 0, UMD_K_V_D * sizeof(float));
        return;
    }
    const float inv_s = 1.0f / ssum;
#ifdef __ARM_NEON
    const float qscale = 32767.0f / wsum;
    const float32x4_t v_out_s = vdupq_n_f32((wsum * inv_s) * (1.0f / 32767.0f));
    int32x4_t o[12];
    for (int j = 0; j < 12; ++j) o[j] = vdupq_n_s32(0);
    for (int k = 0; k < n_act; ++k) {
        int32_t wi = static_cast<int32_t>(act_w[k] * qscale + 0.5f);
        if (wi <= 0) continue;
        if (wi > 32767) wi = 32767;
        if (k + 1 < n_act) __builtin_prefetch(vh + static_cast<size_t>(act_idx[k + 1]) * UMD_K_V_D, 0, 0);
        const int16x4_t vw = vdup_n_s16(static_cast<int16_t>(wi));
        const int8_t* vs = vh + static_cast<size_t>(act_idx[k]) * UMD_K_V_D;
        for (int j = 0; j < 6; ++j) {
            int16x8_t v16 = vmovl_s8(vld1_s8(vs + j * 8));
            o[j * 2]     = vmlal_s16(o[j * 2],     vget_low_s16(v16),  vw);
            o[j * 2 + 1] = vmlal_s16(o[j * 2 + 1], vget_high_s16(v16), vw);
        }
    }
    for (int j = 0; j < 12; ++j) vst1q_f32(oh + j * 4, vmulq_f32(vcvtq_f32_s32(o[j]), v_out_s));
#else
    std::memset(oh, 0, UMD_K_V_D * sizeof(float));
    for (int k = 0; k < n_act; ++k) {
        const float w = act_w[k] * inv_s;
        const int8_t* vs = vh + static_cast<size_t>(act_idx[k]) * UMD_K_V_D;
        for (int i = 0; i < UMD_K_V_D; ++i) oh[i] += w * static_cast<float>(vs[i]);
    }
#endif
}

static inline void umd_untile_add_res_mean(
    const float* y_hw, int bsz, float* h, const bool* dead, float means[4]
) {
    constexpr float inv_d = 1.0f / static_cast<float>(UMD_K_D);
    for (int b = 0; b < 4; ++b) means[b] = 0.0f;
#ifdef __ARM_NEON
    if (bsz == 4 && (!dead || (!dead[0] && !dead[1] && !dead[2] && !dead[3]))) {
        float *p0 = h, *p1 = h + UMD_K_D, *p2 = h + 2 * UMD_K_D, *p3 = h + 3 * UMD_K_D;
        float32x4_t s0 = vdupq_n_f32(0.0f), s1 = vdupq_n_f32(0.0f);
        float32x4_t s2 = vdupq_n_f32(0.0f), s3 = vdupq_n_f32(0.0f);
        for (int r = 0; r < UMD_K_D; r += 4) {
            float32x4x4_t t = vld4q_f32(y_hw + static_cast<size_t>(r) * 4);
            float32x4_t v0 = vaddq_f32(vld1q_f32(p0 + r), t.val[0]);
            float32x4_t v1 = vaddq_f32(vld1q_f32(p1 + r), t.val[1]);
            float32x4_t v2 = vaddq_f32(vld1q_f32(p2 + r), t.val[2]);
            float32x4_t v3 = vaddq_f32(vld1q_f32(p3 + r), t.val[3]);
            vst1q_f32(p0 + r, v0); s0 = vaddq_f32(s0, v0);
            vst1q_f32(p1 + r, v1); s1 = vaddq_f32(s1, v1);
            vst1q_f32(p2 + r, v2); s2 = vaddq_f32(s2, v2);
            vst1q_f32(p3 + r, v3); s3 = vaddq_f32(s3, v3);
        }
        auto hsum = [](float32x4_t v) -> float {
            float32x2_t p = vadd_f32(vget_low_f32(v), vget_high_f32(v));
            return vget_lane_f32(vpadd_f32(p, p), 0) * inv_d;
        };
        means[0] = hsum(s0); means[1] = hsum(s1); means[2] = hsum(s2); means[3] = hsum(s3);
        return;
    }
#endif
    for (int r = 0; r < UMD_K_D; ++r) {
        const float* src = y_hw + static_cast<size_t>(r) * bsz;
        for (int b = 0; b < bsz; ++b) {
            if (dead && dead[b]) continue;
            float v = h[static_cast<size_t>(b) * UMD_K_D + r] + src[b];
            h[static_cast<size_t>(b) * UMD_K_D + r] = v;
            means[b] += v;
        }
    }
    for (int b = 0; b < bsz; ++b) means[b] *= inv_d;
}

static inline void umd_ln_quant_768(
    const float* ln_w, const float* ln_b, const float* xb, float mean,
    int8_t* xq, float* xs
) {
    constexpr float inv_d = 1.0f / static_cast<float>(UMD_K_D);
#ifdef __ARM_NEON
    const float32x4_t vm = vdupq_n_f32(mean);
    float32x4_t vq0 = vdupq_n_f32(0.0f), vq1 = vdupq_n_f32(0.0f);
    for (int i = 0; i < UMD_K_D; i += 8) {
        float32x4_t d0 = vsubq_f32(vld1q_f32(xb + i), vm);
        float32x4_t d1 = vsubq_f32(vld1q_f32(xb + i + 4), vm);
        vq0 = vmlaq_f32(vq0, d0, d0);
        vq1 = vmlaq_f32(vq1, d1, d1);
    }
    float32x4_t vq = vaddq_f32(vq0, vq1);
    float32x2_t qp = vadd_f32(vget_low_f32(vq), vget_high_f32(vq));
    const float32x4_t vi = vdupq_n_f32(1.0f / std::sqrt(vget_lane_f32(vpadd_f32(qp, qp), 0) * inv_d + 1e-5f));
    const float32x4_t vh = vdupq_n_f32(0.5f), vnh = vdupq_n_f32(-0.5f), vz = vdupq_n_f32(0.0f);
    for (int g = 0; g < 24; ++g) {
        const int base = g << 5;
        float tmp[32];
        float32x4_t am0 = vdupq_n_f32(0.0f), am1 = vdupq_n_f32(0.0f);
        for (int i = 0; i < 32; i += 8) {
            float32x4_t y0 = vmlaq_f32(vld1q_f32(ln_b + base + i),     vmulq_f32(vsubq_f32(vld1q_f32(xb + base + i),     vm), vi), vld1q_f32(ln_w + base + i));
            float32x4_t y1 = vmlaq_f32(vld1q_f32(ln_b + base + i + 4), vmulq_f32(vsubq_f32(vld1q_f32(xb + base + i + 4), vm), vi), vld1q_f32(ln_w + base + i + 4));
            vst1q_f32(tmp + i, y0); vst1q_f32(tmp + i + 4, y1);
            am0 = vmaxq_f32(am0, vabsq_f32(y0)); am1 = vmaxq_f32(am1, vabsq_f32(y1));
        }
        float32x4_t am = vmaxq_f32(am0, am1);
        float32x2_t m2 = vmax_f32(vget_low_f32(am), vget_high_f32(am));
        float maxv = vget_lane_f32(vpmax_f32(m2, m2), 0);
        float sc = (maxv > 0.0f) ? (maxv / 127.0f) : 1.0f;
        xs[g] = sc;
        const float32x4_t vinv = vdupq_n_f32(1.0f / sc);
        for (int i = 0; i < 32; i += 8) {
            float32x4_t a0 = vmulq_f32(vld1q_f32(tmp + i), vinv), a1 = vmulq_f32(vld1q_f32(tmp + i + 4), vinv);
            a0 = vaddq_f32(a0, vbslq_f32(vcgeq_f32(a0, vz), vh, vnh));
            a1 = vaddq_f32(a1, vbslq_f32(vcgeq_f32(a1, vz), vh, vnh));
            vst1_s8(xq + base + i, vqmovn_s16(vcombine_s16(vqmovn_s32(vcvtq_s32_f32(a0)), vqmovn_s32(vcvtq_s32_f32(a1)))));
        }
    }
#else
    float sq = 0.0f;
    for (int i = 0; i < UMD_K_D; ++i) { float d = xb[i] - mean; sq += d * d; }
    float inv_std = 1.0f / std::sqrt(sq * inv_d + 1e-5f);
    float tmp[UMD_K_D];
    for (int i = 0; i < UMD_K_D; ++i) tmp[i] = (xb[i] - mean) * inv_std * ln_w[i] + ln_b[i];
    pynq_llm::quantize_vec_q8(tmp, UMD_K_D, xq, xs);
#endif
}

struct SlotSelfKV {
    int cap = 0;
    std::vector<int8_t> kq, vq;
    std::vector<float>  ks, vs;

    void reset(int init_cap = 32) {
        cap = init_cap;
        const size_t n = 8u * UMD_K_HEADS * static_cast<size_t>(cap);
        kq.resize(n * UMD_K_QK_D); ks.resize(n);
        vq.resize(n * UMD_K_V_D);  vs.resize(n);
    }

    void ensure_step(int st, int valid_len) {
        if (st < cap) return;
        int ncap = std::min(UMD_K_MAX_T, std::max(cap * 2, st + 1));
        const size_t nn = 8u * UMD_K_HEADS * static_cast<size_t>(ncap);
        std::vector<int8_t> nkq(nn * UMD_K_QK_D), nvq(nn * UMD_K_V_D);
        std::vector<float>  nks(nn), nvs(nn);
        for (int l = 0; l < 8; ++l) {
            for (int h = 0; h < UMD_K_HEADS; ++h) {
                const size_t os = (static_cast<size_t>(l) * UMD_K_HEADS + h) * static_cast<size_t>(cap);
                const size_t ns = (static_cast<size_t>(l) * UMD_K_HEADS + h) * static_cast<size_t>(ncap);
                if (valid_len > 0) {
                    std::memcpy(nkq.data() + ns * UMD_K_QK_D, kq.data() + os * UMD_K_QK_D, static_cast<size_t>(valid_len) * UMD_K_QK_D);
                    std::memcpy(nks.data() + ns, ks.data() + os, static_cast<size_t>(valid_len) * sizeof(float));
                    std::memcpy(nvq.data() + ns * UMD_K_V_D,  vq.data() + os * UMD_K_V_D,  static_cast<size_t>(valid_len) * UMD_K_V_D);
                    std::memcpy(nvs.data() + ns, vs.data() + os, static_cast<size_t>(valid_len) * sizeof(float));
                }
            }
        }
        kq.swap(nkq); ks.swap(nks); vq.swap(nvq); vs.swap(nvs);
        cap = ncap;
    }
};

static inline void umd_attn_self_pair_stage(
    const float* q_all, const SlotSelfKV* self_kv, const int* kv_slots, int layer,
    int bsz, const bool* dead, const int* lane_lens,
    int8_t* xq_out, float* xs_out, float* f32_out
) {
    #pragma omp parallel for schedule(static, 2)
    for (int bp = 0; bp < bsz * 8; ++bp) {
        const int b = bp >> 3;
        if (dead && dead[b]) continue;
        const int p = bp & 7;
        const SlotSelfKV& sk = self_kv[kv_slots[b]];
        const int cur_len = lane_lens[b];
        float pair_out[UMD_K_V_D * 2];
        for (int sub = 0; sub < 2; ++sub) {
            const int h = (p << 1) + sub;
            const size_t lh = (static_cast<size_t>(layer) * UMD_K_HEADS + h) * static_cast<size_t>(sk.cap);
            umd_attn_head_fast(
                q_all + (static_cast<size_t>(b) * UMD_K_HEADS + h) * UMD_K_QK_D,
                sk.kq.data() + lh * UMD_K_QK_D, sk.ks.data() + lh,
                sk.vq.data() + lh * UMD_K_V_D,  sk.vs.data() + lh,
                cur_len, pair_out + sub * UMD_K_V_D
            );
        }
        if (xq_out && xs_out) {
            pynq_llm::quantize_vec_q8(pair_out, 96, xq_out + static_cast<size_t>(b) * UMD_K_D + p * 96,
                                      xs_out + static_cast<size_t>(b) * 24 + p * 3);
        } else if (f32_out) {
            std::memcpy(f32_out + static_cast<size_t>(b) * UMD_K_D + p * 96, pair_out, 96 * sizeof(float));
        }
    }
}

static inline void umd_attn_cross_pair_stage(
    const float* q_all, const int8_t* ckq_l, const float* cks_l,
    const int8_t* cvq_l, const float* cvs_l, const int* kv_slots,
    int bsz, int src_len, int max_src, const bool* dead,
    int8_t* xq_out, float* xs_out, float* f32_out,
    int bp_begin = 0, int bp_end = -1
) {
    if (bp_end < 0) bp_end = bsz * 8;
    #pragma omp parallel for schedule(static, 2)
    for (int bp = bp_begin; bp < bp_end; ++bp) {
        const int b = bp >> 3;
        if (dead && dead[b]) continue;
        const int p = bp & 7;
        const int sl = kv_slots[b];
        float pair_out[UMD_K_V_D * 2];
        for (int sub = 0; sub < 2; ++sub) {
            const int h = (p << 1) + sub;
            const size_t bh_off = (static_cast<size_t>(sl) * UMD_K_HEADS + h) * static_cast<size_t>(max_src);
            umd_attn_head_fast(
                q_all + (static_cast<size_t>(b) * UMD_K_HEADS + h) * UMD_K_QK_D,
                ckq_l + bh_off * UMD_K_QK_D, cks_l + bh_off,
                cvq_l + bh_off * UMD_K_V_D,  cvs_l + bh_off,
                src_len, pair_out + sub * UMD_K_V_D
            );
        }
        if (xq_out && xs_out) {
            pynq_llm::quantize_vec_q8(pair_out, 96, xq_out + static_cast<size_t>(b) * UMD_K_D + p * 96,
                                      xs_out + static_cast<size_t>(b) * 24 + p * 3);
        } else if (f32_out) {
            std::memcpy(f32_out + static_cast<size_t>(b) * UMD_K_D + p * 96, pair_out, 96 * sizeof(float));
        }
    }
}

static inline void umd_untile_rows(const float* y_hw, int r_start, int n_rows, int bsz, const bool* dead, float* dst, int dst_stride) {
#ifdef __ARM_NEON
    if (bsz == 4 && (!dead || (!dead[0] && !dead[1] && !dead[2] && !dead[3]))) {
        float *p0 = dst, *p1 = dst + dst_stride, *p2 = dst + 2 * dst_stride, *p3 = dst + 3 * dst_stride;
        for (int r = 0; r < n_rows; r += 4) {
            float32x4x4_t t = vld4q_f32(y_hw + static_cast<size_t>(r_start + r) * 4);
            vst1q_f32(p0 + r, t.val[0]); vst1q_f32(p1 + r, t.val[1]);
            vst1q_f32(p2 + r, t.val[2]); vst1q_f32(p3 + r, t.val[3]);
        }
        return;
    }
#endif
    for (int r = 0; r < n_rows; ++r) {
        const float* src = y_hw + static_cast<size_t>(r_start + r) * bsz;
        for (int b = 0; b < bsz; ++b) {
            if (dead && dead[b]) continue;
            dst[static_cast<size_t>(b) * dst_stride + r] = src[b];
        }
    }
}

static inline void umd_untile_qkv_scatter_self(
    const float* y_hw, int bsz, const bool* dead, const int* steps, const int* kv_slots,
    int layer, SlotSelfKV* self_kv, float* q_dst
) {
    umd_untile_rows(y_hw, 0, 384, bsz, dead, q_dst, 384);
    float ktmp[4 * UMD_K_QK_D], vtmp[4 * UMD_K_V_D];
    for (int h = 0; h < UMD_K_HEADS; ++h) {
        umd_untile_rows(y_hw, 384 + h * UMD_K_QK_D, UMD_K_QK_D, bsz, dead, ktmp, UMD_K_QK_D);
        umd_untile_rows(y_hw, 768 + h * UMD_K_V_D,  UMD_K_V_D,  bsz, dead, vtmp, UMD_K_V_D);
        for (int b = 0; b < bsz; ++b) {
            if (dead && dead[b]) continue;
            const int st = std::min(steps[b], UMD_K_MAX_T - 1);
            SlotSelfKV& sk = self_kv[kv_slots[b]];
            const size_t sl = (static_cast<size_t>(layer) * UMD_K_HEADS + h) * static_cast<size_t>(sk.cap) + st;
            umd_quant_vec_i8_k(ktmp + b * UMD_K_QK_D, UMD_K_QK_D, sk.kq.data() + sl * UMD_K_QK_D, &sk.ks[sl]);
            umd_quant_vec_i8_k(vtmp + b * UMD_K_V_D,  UMD_K_V_D,  sk.vq.data() + sl * UMD_K_V_D,  &sk.vs[sl]);
        }
    }
}

static inline void umd_sa_untile_attn_pair_stage(
    const float* y_hw, SlotSelfKV* self_kv, const int* kv_slots, int layer,
    int bsz, const bool* dead, const int* steps, const int* lane_lens,
    int8_t* xq_out, float* xs_out
) {
    #pragma omp parallel for schedule(static, 2)
    for (int bp = 0; bp < bsz * 8; ++bp) {
        const int b = bp >> 3;
        if (dead && dead[b]) continue;
        const int p = bp & 7;
        const int st = std::min(steps[b], UMD_K_MAX_T - 1);
        SlotSelfKV& sk = self_kv[kv_slots[b]];
        const int cur_len = lane_lens[b];
        float pair_out[UMD_K_V_D * 2];
        for (int sub = 0; sub < 2; ++sub) {
            const int h = (p << 1) + sub;
            float qh[UMD_K_QK_D], kh[UMD_K_QK_D], vh[UMD_K_V_D];
            const int qr0 = h * UMD_K_QK_D, kr0 = 384 + qr0, vr0 = 768 + h * UMD_K_V_D;
            for (int r = 0; r < UMD_K_QK_D; ++r) {
                qh[r] = y_hw[static_cast<size_t>(qr0 + r) * bsz + b];
                kh[r] = y_hw[static_cast<size_t>(kr0 + r) * bsz + b];
            }
            for (int r = 0; r < UMD_K_V_D; ++r) {
                vh[r] = y_hw[static_cast<size_t>(vr0 + r) * bsz + b];
            }
            const size_t lh = (static_cast<size_t>(layer) * UMD_K_HEADS + h) * static_cast<size_t>(sk.cap);
            const size_t sl = lh + st;
            umd_quant_vec_i8_k(kh, UMD_K_QK_D, sk.kq.data() + sl * UMD_K_QK_D, &sk.ks[sl]);
            umd_quant_vec_i8_k(vh, UMD_K_V_D,  sk.vq.data() + sl * UMD_K_V_D,  &sk.vs[sl]);
            umd_attn_head_fast(
                qh, sk.kq.data() + lh * UMD_K_QK_D, sk.ks.data() + lh,
                sk.vq.data() + lh * UMD_K_V_D,  sk.vs.data() + lh,
                cur_len, pair_out + sub * UMD_K_V_D
            );
        }
        pynq_llm::quantize_vec_q8(pair_out, 96, xq_out + static_cast<size_t>(b) * UMD_K_D + p * 96,
                                  xs_out + static_cast<size_t>(b) * 24 + p * 3);
    }
}

static inline void umd_untile_scatter_ckv(
    const float* y_hw, int tb, size_t l_off, int g_slot, int r_base, int max_src,
    int8_t* ck_q, float* ck_s, int8_t* cv_q, float* cv_s
) {
    float ktmp[4 * UMD_K_QK_D], vtmp[4 * UMD_K_V_D];
    for (int h = 0; h < UMD_K_HEADS; ++h) {
        umd_untile_rows(y_hw, h * UMD_K_QK_D,       UMD_K_QK_D, tb, nullptr, ktmp, UMD_K_QK_D);
        umd_untile_rows(y_hw, 384 + h * UMD_K_V_D,  UMD_K_V_D,  tb, nullptr, vtmp, UMD_K_V_D);
        const size_t base = l_off + (static_cast<size_t>(g_slot) * UMD_K_HEADS + h) * static_cast<size_t>(max_src) + r_base;
        for (int bi = 0; bi < tb; ++bi) {
            const size_t sl = base + bi;
            umd_quant_vec_i8_k(ktmp + bi * UMD_K_QK_D, UMD_K_QK_D, ck_q + sl * UMD_K_QK_D, &ck_s[sl]);
            umd_quant_vec_i8_k(vtmp + bi * UMD_K_V_D,  UMD_K_V_D,  cv_q + sl * UMD_K_V_D,  &cv_s[sl]);
        }
    }
}

} // namespace fpga_tensor
