#pragma once

#include <ap_int.h>
#include <cstdint>

// Supports up to n = 5120, d <= 5120 (TinyStories, UniMERNet-small, PP-DocLayoutV2, Qwen2.5-0.5B)
static constexpr int MAX_N = 5120;
static constexpr int Q8_GROUP_SIZE = 32;
static constexpr int MAX_GROUPS = MAX_N / Q8_GROUP_SIZE; // 160
static constexpr int MAX_W_WORDS = MAX_N / 8;            // 640 (64-bit Q8_0 words)
static constexpr int MAX_S_WORDS = (MAX_GROUPS + 1) / 2; // 80  (64-bit Q8_0 scale words)
static constexpr int MAX_BATCH = 4;                      // Weight-reuse batch factor
static constexpr int MAX_BIAS_ROWS_CH = 1280;            // Covers d <= 5120 across 4 channels

// act_mode values:
//   0 = linear
//   1 = fused ReLU
//   2 = on-chip Argmax only (skips DDR3 y writeback)
//   3 = fused GELU via 256-entry PWL LUT
//   4 = fused SiLU via 256-entry PWL LUT
//
// flags bitfield:
//   bit 0 = weight_mode (0 = Q8_0 8-bit + fp32 scale, 1 = W4A8 4-bit [-7..7] + bf16 scale)
//   bit 1 = has_bias    (1 = add on-chip bias loaded from bias_in)
//   bit 2 = out_q8      (1 = streaming group-32 Q8_0 output packing, requires rows_per_ch % 32 == 0)
extern "C" {
void q8_gemv_accel(
    const ap_uint<64>* x_in,
    const ap_uint<64>* bias_in,
    const ap_uint<64>* w0,
    const ap_uint<64>* w1,
    const ap_uint<64>* w2,
    const ap_uint<64>* w3,
    ap_uint<64>* y0,
    ap_uint<64>* y1,
    ap_uint<64>* y2,
    ap_uint<64>* y3,
    int n,
    int rows_per_ch,
    int batch_size,
    int act_mode,
    int flags,
    int* best_idx0,
    int* best_idx1,
    int* best_idx2,
    int* best_idx3
);
}
