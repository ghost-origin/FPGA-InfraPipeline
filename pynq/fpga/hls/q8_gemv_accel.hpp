#pragma once

#include <ap_int.h>
#include <cstdint>

// Supports up to n = 5120 (TinyStories, UniMERNet-small, PP-DocLayoutV2, Qwen2.5-0.5B)
static constexpr int MAX_N = 5120;
static constexpr int Q8_GROUP_SIZE = 32;
static constexpr int MAX_GROUPS = MAX_N / Q8_GROUP_SIZE; // 160
static constexpr int MAX_W_WORDS = MAX_N / 8;            // 640 (64-bit words)
static constexpr int MAX_S_WORDS = (MAX_GROUPS + 1) / 2; // 80  (64-bit words, 2 fp32 scales/word)
static constexpr int MAX_BATCH = 4;                      // v3 weight-reuse batch factor

// act_mode values:
//   0 = linear
//   1 = fused ReLU
//   2 = on-chip Argmax only (skips DDR3 y writeback)
extern "C" {
void q8_gemv_accel(
    const ap_uint<64>* x_in,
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
    int* best_idx0,
    int* best_idx1,
    int* best_idx2,
    int* best_idx3
);
}
