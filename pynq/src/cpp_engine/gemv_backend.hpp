#pragma once

#include <cmath>
#include <cstdint>

#ifdef __ARM_NEON
#include <arm_neon.h>
#endif

namespace pynq_llm {

constexpr int Q8_GS = 32;

inline void quantize_vec_q8(const float* x, int n, int8_t* q_out, float* s_out) {
    const int num_groups = n >> 5;
    for (int g = 0; g < num_groups; ++g) {
        const float* xg = x + (g << 5);
        float maxv = 0.0f;
#ifdef __ARM_NEON
        float32x4_t vmax0 = vdupq_n_f32(0.0f);
        float32x4_t vmax1 = vdupq_n_f32(0.0f);
        for (int i = 0; i < 32; i += 8) {
            vmax0 = vmaxq_f32(vmax0, vabsq_f32(vld1q_f32(xg + i)));
            vmax1 = vmaxq_f32(vmax1, vabsq_f32(vld1q_f32(xg + i + 4)));
        }
        vmax0 = vmaxq_f32(vmax0, vmax1);
        float32x2_t m2 = vmax_f32(vget_low_f32(vmax0), vget_high_f32(vmax0));
        maxv = vget_lane_f32(vpmax_f32(m2, m2), 0);
#else
        for (int i = 0; i < Q8_GS; ++i) {
            float av = std::fabs(xg[i]);
            if (av > maxv) maxv = av;
        }
#endif
        float scale = (maxv > 0.0f) ? (maxv / 127.0f) : 1.0f;
        float inv_scale = 1.0f / scale;
        s_out[g] = scale;
        int8_t* qg = q_out + (g << 5);
#ifdef __ARM_NEON
        float32x4_t vinv = vdupq_n_f32(inv_scale);
        float32x4_t vhalf = vdupq_n_f32(0.5f);
        float32x4_t vnhalf = vdupq_n_f32(-0.5f);
        float32x4_t vzero = vdupq_n_f32(0.0f);
        for (int i = 0; i < 32; i += 8) {
            float32x4_t a0 = vmulq_f32(vld1q_f32(xg + i), vinv);
            float32x4_t a1 = vmulq_f32(vld1q_f32(xg + i + 4), vinv);
            a0 = vaddq_f32(a0, vbslq_f32(vcgeq_f32(a0, vzero), vhalf, vnhalf));
            a1 = vaddq_f32(a1, vbslq_f32(vcgeq_f32(a1, vzero), vhalf, vnhalf));
            int16x4_t s0 = vqmovn_s32(vcvtq_s32_f32(a0));
            int16x4_t s1 = vqmovn_s32(vcvtq_s32_f32(a1));
            vst1_s8(qg + i, vqmovn_s16(vcombine_s16(s0, s1)));
        }
#else
        for (int i = 0; i < Q8_GS; ++i) {
            int v = static_cast<int>(std::lround(xg[i] * inv_scale));
            qg[i] = static_cast<int8_t>(v > 127 ? 127 : (v < -127 ? -127 : v));
        }
#endif
    }
}

} // namespace pynq_llm
