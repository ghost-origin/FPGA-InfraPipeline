#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>

#ifdef __ARM_NEON
#include <arm_neon.h>
#endif

namespace pynq_llm {

constexpr int Q8_GS = 32;

struct Q8Tensor {
    int8_t* q = nullptr;
    float* s = nullptr;
};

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
            int8x8_t b8 = vqmovn_s16(vcombine_s16(s0, s1));
            vst1_s8(qg + i, b8);
        }
#else
        for (int i = 0; i < Q8_GS; ++i) {
            int v = static_cast<int>(std::lround(xg[i] * inv_scale));
            if (v > 127) v = 127;
            if (v < -127) v = -127;
            qg[i] = static_cast<int8_t>(v);
        }
#endif
    }
}

inline void matmul_fp32_cpu(float* xout, const float* x, const float* w, int n, int d) {
    #pragma omp parallel for schedule(static)
    for (int i = 0; i < d; ++i) {
        const float* wi = w + static_cast<size_t>(i) * n;
        float val = 0.0f;
        int j = 0;
#ifdef __ARM_NEON
        float32x4_t acc = vdupq_n_f32(0.0f);
        for (; j + 3 < n; j += 4) {
            float32x4_t vx = vld1q_f32(x + j);
            float32x4_t vw = vld1q_f32(wi + j);
            acc = vmlaq_f32(acc, vx, vw);
        }
        float32x2_t sum2 = vadd_f32(vget_low_f32(acc), vget_high_f32(acc));
        val = vget_lane_f32(vpadd_f32(sum2, sum2), 0);
#endif
        for (; j < n; ++j) {
            val += wi[j] * x[j];
        }
        xout[i] = val;
    }
}

inline void matmul_q80_neon(
    float* xout,
    const int8_t* xq,
    const float* xs,
    const Q8Tensor& w,
    int n,
    int d
) {
    const int groups_per_row = n / Q8_GS;
    #pragma omp parallel for schedule(static)
    for (int i = 0; i < d; ++i) {
        const int8_t* wq_row = w.q + static_cast<size_t>(i) * n;
        const float* ws_row = w.s + static_cast<size_t>(i) * groups_per_row;
        float val = 0.0f;

        for (int g = 0; g < groups_per_row; ++g) {
            const int8_t* a = xq + g * Q8_GS;
            const int8_t* b = wq_row + g * Q8_GS;
            int32_t ival = 0;
#ifdef __ARM_NEON
            int8x16_t a0 = vld1q_s8(a);
            int8x16_t b0 = vld1q_s8(b);
            int8x16_t a1 = vld1q_s8(a + 16);
            int8x16_t b1 = vld1q_s8(b + 16);

            // Max abs product = 127*127 = 16129; sum of two fits safely in int16 (<= 32258 < 32767)
            int16x8_t p0 = vmull_s8(vget_low_s8(a0), vget_low_s8(b0));
            p0 = vmlal_s8(p0, vget_high_s8(a0), vget_high_s8(b0));
            int16x8_t p1 = vmull_s8(vget_low_s8(a1), vget_low_s8(b1));
            p1 = vmlal_s8(p1, vget_high_s8(a1), vget_high_s8(b1));

            int32x4_t acc32 = vpaddlq_s16(p0);
            acc32 = vpadalq_s16(acc32, p1);
            int32x2_t sum2 = vadd_s32(vget_low_s32(acc32), vget_high_s32(acc32));
            ival = vget_lane_s32(vpadd_s32(sum2, sum2), 0);
#else
            for (int k = 0; k < Q8_GS; ++k) {
                ival += static_cast<int32_t>(a[k]) * static_cast<int32_t>(b[k]);
            }
#endif
            val += static_cast<float>(ival) * ws_row[g] * xs[g];
        }
        xout[i] = val;
    }
}

// Hook for Phase 3 Vivado/Vitis HLS AXI-DMA INT8 GEMV IP.
// Falls back to ARM NEON until the hardware bitstream driver is registered.
using FpgaGemvFn = bool (*)(
    float* xout,
    const int8_t* xq,
    const float* xs,
    const Q8Tensor& w,
    int n,
    int d
);

inline FpgaGemvFn& fpga_gemv_hook() {
    static FpgaGemvFn fn = nullptr;
    return fn;
}

} // namespace pynq_llm
