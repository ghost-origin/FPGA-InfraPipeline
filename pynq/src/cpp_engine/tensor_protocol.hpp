#pragma once

#include <cstdint>

namespace fpga_tensor {

constexpr uint32_t TENSOR_MAGIC = 0x46504741u; // "FPGA"

constexpr uint32_t TCMD_PING        = 1u;
constexpr uint32_t TCMD_RESET_POOL  = 2u;
constexpr uint32_t TCMD_LOAD_WEIGHT = 3u;
constexpr uint32_t TCMD_EXEC_LINEAR = 4u;
constexpr uint32_t TCMD_EXEC_GRAPH  = 5u;

constexpr uint32_t ACT_LINEAR = 0u; // FPGA direct
constexpr uint32_t ACT_RELU   = 1u; // FPGA fused ReLU
constexpr uint32_t ACT_ARGMAX = 2u; // FPGA fused Argmax only
constexpr uint32_t ACT_GELU   = 3u; // FPGA linear + ARM NEON GELU tanh approx
constexpr uint32_t ACT_SILU   = 4u; // FPGA linear + ARM NEON SiLU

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

} // namespace fpga_tensor
