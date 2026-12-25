#pragma once

#include <cstdint>

namespace fpga_tensor {

constexpr uint32_t TENSOR_MAGIC = 0x46504741u; // "FPGA"

constexpr uint32_t TCMD_PING           = 1u;
constexpr uint32_t TCMD_RESET_POOL     = 2u;
constexpr uint32_t TCMD_LOAD_WEIGHT    = 3u;
constexpr uint32_t TCMD_EXEC_LINEAR    = 4u;
constexpr uint32_t TCMD_EXEC_GRAPH     = 5u;
constexpr uint32_t TCMD_REGISTER_GRAPH = 6u;
constexpr uint32_t TCMD_EXEC_REG_GRAPH = 7u;
constexpr uint32_t TCMD_LOAD_COMPACT_W = 8u;
constexpr uint32_t TCMD_LOAD_LAYERNORM = 9u;
constexpr uint32_t TCMD_REGISTER_COMPACT_GRAPH = 10u;
constexpr uint32_t TCMD_EXEC_COMPACT_GRAPH = 11u;
constexpr uint32_t TCMD_QUERY_CAPS = 12u;
constexpr uint32_t TCMD_UNIMER_LOAD = 13u;
constexpr uint32_t TCMD_UNIMER_DECODE_B4 = 14u;

// arg3 flags for TCMD_UNIMER_DECODE_B4
constexpr uint32_t UFLAG_USE_FPGA  = 0x1u;
constexpr uint32_t UFLAG_IN_FP16   = 0x2u;

// v6 capability bits returned by TCMD_QUERY_CAPS
constexpr uint32_t TCAP_W4_COMPACT   = 0x1u;
constexpr uint32_t TCAP_NEON_FP16    = 0x2u;
constexpr uint32_t TCAP_OUT_Q8_CHAIN = 0x4u;
constexpr uint32_t TCAP_STREAM_RECV  = 0x8u;
constexpr uint32_t TCAP_UNIMER_CB    = 0x10u;

// arg3 flags for TCMD_LOAD_WEIGHT / TCMD_LOAD_COMPACT_W / TCMD_LOAD_LAYERNORM
constexpr uint32_t TFLAG_HAS_BIAS  = 0x1u;
constexpr uint32_t TFLAG_WEIGHT_W4 = 0x2u;

// arg3 flags for TCMD_EXEC_LINEAR / TCMD_EXEC_GRAPH / TCMD_EXEC_REG_GRAPH / TCMD_EXEC_COMPACT_GRAPH
constexpr uint32_t TFLAG_APPLY_BIAS = 0x1u;
constexpr uint32_t TFLAG_RX_FP16    = 0x2u;
constexpr uint32_t TFLAG_TX_FP16    = 0x4u;

// v5 compact subgraph op types and per-op flags
constexpr uint32_t COP_LINEAR    = 1u;
constexpr uint32_t COP_LAYERNORM = 2u;

// v5 compact execution dispatch modes (hdr.arg2 of TCMD_EXEC_COMPACT_GRAPH)
constexpr uint32_t CEXEC_AUTO     = 0u;
constexpr uint32_t CEXEC_FORCE_PS = 1u;
constexpr uint32_t CEXEC_FORCE_PL = 2u;

constexpr uint32_t CFLAG_APPLY_BIAS        = 0x1u;
constexpr uint32_t CFLAG_SAVE_RESIDUAL     = 0x2u;
constexpr uint32_t CFLAG_ADD_SAVED_RESIDUAL = 0x4u;

constexpr uint32_t ACT_LINEAR = 0u; // PL direct
constexpr uint32_t ACT_RELU   = 1u; // PL fused ReLU
constexpr uint32_t ACT_ARGMAX = 2u; // PL fused Argmax only
constexpr uint32_t ACT_GELU   = 3u; // PL v4 256-entry PWL LUT GELU
constexpr uint32_t ACT_SILU   = 4u; // PL v4 256-entry PWL LUT SiLU

constexpr uint32_t STATUS_OK = 0u;
constexpr uint32_t STATUS_ERR_BAD_MAGIC   = 1u;
constexpr uint32_t STATUS_ERR_BAD_HANDLE  = 2u;
constexpr uint32_t STATUS_ERR_OOM         = 3u;
constexpr uint32_t STATUS_ERR_BAD_SHAPE   = 4u;
constexpr uint32_t STATUS_ERR_HW_FAIL     = 5u;
constexpr uint32_t STATUS_ERR_BAD_CMD     = 6u;

struct TensorReqHeader {
    uint32_t magic;
    uint32_t cmd;
    uint32_t arg0;
    uint32_t arg1;
    uint32_t arg2;
    uint32_t arg3;
};

struct PingResp {
    uint32_t status;
    uint32_t hw_version;
    uint32_t max_batch;
    uint32_t weight_count;
    uint32_t cma_total_kb;
    uint32_t cma_used_kb;
};

struct CapsResp {
    uint32_t status;
    uint32_t hw_version;
    uint32_t max_batch;
    uint32_t cap_flags;
    uint32_t cma_free_kb;
    uint32_t bias_free_kb;
};

struct StatusResp {
    uint32_t status;
    uint32_t cma_used_kb;
    uint32_t weight_count;
    uint32_t elapsed_us;
};

struct ExecResp {
    uint32_t status;
    uint32_t elapsed_us;
    uint32_t out_bytes;
    uint32_t reserved;
};

struct GraphOpDesc {
    uint32_t handle_id;
    uint32_t act_mode;
    uint32_t apply_bias;
    uint32_t residual_add; // 0=none, 1=add initial graph input x
};

struct CompactOpDesc {
    uint32_t op_type;   // COP_LINEAR or COP_LAYERNORM
    uint32_t handle_id; // weight or layernorm handle
    uint32_t act_mode;  // ACT_LINEAR / RELU / GELU / SILU
    uint32_t flags;     // CFLAG_* bitmask
};

struct UnimerDecodeResp {
    uint32_t status;
    uint32_t pl_us;
    uint32_t ps_us;
    uint32_t total_us;
    uint32_t steps;
    uint32_t total_tokens;
};

} // namespace fpga_tensor
