#pragma once

#include <cstdint>
#include <cstring>

namespace pynq_llm {

constexpr uint32_t PROTO_MAGIC = 0x50594E51u; // "PYNQ"

constexpr uint32_t CMD_DECODE_WITH_KV    = 1;
constexpr uint32_t CMD_STANDALONE_PROMPT = 2;
constexpr uint32_t CMD_PING_STATUS       = 3;
constexpr uint32_t CMD_CO_DECODE_SESSION = 4;
constexpr uint32_t CMD_STREAM_PREFILL_KV = 5;

constexpr uint32_t FLAG_KV_FP16   = 1u << 0;
constexpr uint32_t FLAG_USE_INT8  = 1u << 1;
constexpr uint32_t FLAG_USE_FPGA  = 1u << 2;
constexpr uint32_t FLAG_CO_DECODE = 1u << 3;

constexpr uint32_t BACKEND_ARM_FP32      = 0;
constexpr uint32_t BACKEND_ARM_INT8_NEON = 1;
constexpr uint32_t BACKEND_FPGA_PL_GEMV  = 2;

constexpr uint32_t TOKEN_DONE_SENTINEL = 0xFFFFFFFFu;

struct ReqHeader {
    uint32_t magic;
    uint32_t cmd;
    uint32_t prompt_len;
    uint32_t first_token;
    uint32_t max_new_tokens;
    uint32_t flags;
};

struct TokenFrame {
    uint32_t token_id;
    uint32_t step_us;
};

struct DecodeSummary {
    uint32_t n_generated;
    uint32_t kv_recv_us;
    uint32_t prefill_us;
    uint32_t decode_total_us;
    uint32_t backend_id;
    uint32_t reserved;
};

// Exact IEEE-754 half (FP16) to float32 conversion without ARMv8 FP16 intrinsics.
inline float fp16_to_fp32(uint16_t h) {
    uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    uint32_t exp  = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x03FFu;
    uint32_t bits = 0;
    if (exp == 0) {
        if (mant == 0) {
            bits = sign;
        } else {
            exp = 1;
            while ((mant & 0x0400u) == 0) {
                mant <<= 1;
                --exp;
            }
            mant &= 0x03FFu;
            bits = sign | ((exp + (127 - 15)) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp + (127 - 15)) << 23) | (mant << 13);
    }
    float out;
    std::memcpy(&out, &bits, sizeof(float));
    return out;
}

} // namespace pynq_llm
