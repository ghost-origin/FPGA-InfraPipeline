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
    const int num_groups = n / Q8_GS;
    for (int g = 0; g < num_groups; ++g) {
        const float* xg = x + g * Q8_GS;
        float maxv = 0.0f;
        for (int i = 0; i < Q8_GS; ++i) {
            float av = std::fabs(xg[i]);
            if (av > maxv) maxv = av;
        }
        float scale = (maxv > 0.0f) ? (maxv / 127.0f) : 1.0f;
        float inv_scale = 1.0f / scale;
        s_out[g] = scale;
        int8_t* qg = q_out + g * Q8_GS;
        for (int i = 0; i < Q8_GS; ++i) {
            int v = static_cast<int>(std::lround(xg[i] * inv_scale));
            if (v > 127) v = 127;
            if (v < -127) v = -127;
            qg[i] = static_cast<int8_t>(v);
        }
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
