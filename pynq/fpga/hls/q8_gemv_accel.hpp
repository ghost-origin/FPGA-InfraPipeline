#pragma once

#include <ap_int.h>
#include <cstdint>

// Supports up to n = 5120 (TinyStories-15M 288/768, SmolLM2 576/1536, Qwen2.5-0.5B 896/4864)
static constexpr int MAX_N = 5120;
static constexpr int Q8_GROUP_SIZE = 32;
static constexpr int MAX_GROUPS = MAX_N / Q8_GROUP_SIZE; // 160
static constexpr int MAX_W_WORDS = MAX_N / 8;            // 640 (64-bit words)
static constexpr int MAX_S_WORDS = (MAX_GROUPS + 1) / 2; // 80  (64-bit words, 2 fp32 scales/word)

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
    int argmax_only,
    int* best_idx,
    float* best_val
);
}
