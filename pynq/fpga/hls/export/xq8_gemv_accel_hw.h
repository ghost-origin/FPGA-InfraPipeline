// ==============================================================
// Vitis HLS - High-Level Synthesis from C, C++ and OpenCL v2026.1 (64-bit)
// Tool Version Limit: 2026.06
// Copyright 1986-2022 Xilinx, Inc. All Rights Reserved.
// Copyright 2022-2026 Advanced Micro Devices, Inc. All Rights Reserved.
// 
// ==============================================================
// control
// 0x00 : Control signals
//        bit 0  - ap_start (Read/Write/COH)
//        bit 1  - ap_done (Read/COR)
//        bit 2  - ap_idle (Read)
//        bit 3  - ap_ready (Read/COR)
//        bit 7  - auto_restart (Read/Write)
//        bit 9  - interrupt (Read)
//        others - reserved
// 0x04 : Global Interrupt Enable Register
//        bit 0  - Global Interrupt Enable (Read/Write)
//        others - reserved
// 0x08 : IP Interrupt Enable Register (Read/Write)
//        bit 0 - enable ap_done interrupt (Read/Write)
//        bit 1 - enable ap_ready interrupt (Read/Write)
//        others - reserved
// 0x0c : IP Interrupt Status Register (Read/TOW)
//        bit 0 - ap_done (Read/TOW)
//        bit 1 - ap_ready (Read/TOW)
//        others - reserved
// 0x10 : Data signal of x_in
//        bit 31~0 - x_in[31:0] (Read/Write)
// 0x14 : Data signal of x_in
//        bit 31~0 - x_in[63:32] (Read/Write)
// 0x18 : reserved
// 0x1c : Data signal of bias_in
//        bit 31~0 - bias_in[31:0] (Read/Write)
// 0x20 : Data signal of bias_in
//        bit 31~0 - bias_in[63:32] (Read/Write)
// 0x24 : reserved
// 0x28 : Data signal of w0
//        bit 31~0 - w0[31:0] (Read/Write)
// 0x2c : Data signal of w0
//        bit 31~0 - w0[63:32] (Read/Write)
// 0x30 : reserved
// 0x34 : Data signal of w1
//        bit 31~0 - w1[31:0] (Read/Write)
// 0x38 : Data signal of w1
//        bit 31~0 - w1[63:32] (Read/Write)
// 0x3c : reserved
// 0x40 : Data signal of w2
//        bit 31~0 - w2[31:0] (Read/Write)
// 0x44 : Data signal of w2
//        bit 31~0 - w2[63:32] (Read/Write)
// 0x48 : reserved
// 0x4c : Data signal of w3
//        bit 31~0 - w3[31:0] (Read/Write)
// 0x50 : Data signal of w3
//        bit 31~0 - w3[63:32] (Read/Write)
// 0x54 : reserved
// 0x58 : Data signal of y0
//        bit 31~0 - y0[31:0] (Read/Write)
// 0x5c : Data signal of y0
//        bit 31~0 - y0[63:32] (Read/Write)
// 0x60 : reserved
// 0x64 : Data signal of y1
//        bit 31~0 - y1[31:0] (Read/Write)
// 0x68 : Data signal of y1
//        bit 31~0 - y1[63:32] (Read/Write)
// 0x6c : reserved
// 0x70 : Data signal of y2
//        bit 31~0 - y2[31:0] (Read/Write)
// 0x74 : Data signal of y2
//        bit 31~0 - y2[63:32] (Read/Write)
// 0x78 : reserved
// 0x7c : Data signal of y3
//        bit 31~0 - y3[31:0] (Read/Write)
// 0x80 : Data signal of y3
//        bit 31~0 - y3[63:32] (Read/Write)
// 0x84 : reserved
// 0x88 : Data signal of n
//        bit 31~0 - n[31:0] (Read/Write)
// 0x8c : reserved
// 0x90 : Data signal of rows_per_ch
//        bit 31~0 - rows_per_ch[31:0] (Read/Write)
// 0x94 : reserved
// 0x98 : Data signal of batch_size
//        bit 31~0 - batch_size[31:0] (Read/Write)
// 0x9c : reserved
// 0xa0 : Data signal of act_mode
//        bit 31~0 - act_mode[31:0] (Read/Write)
// 0xa4 : reserved
// 0xa8 : Data signal of flags
//        bit 31~0 - flags[31:0] (Read/Write)
// 0xac : reserved
// 0xb0 : Data signal of best_idx0
//        bit 31~0 - best_idx0[31:0] (Read)
// 0xb4 : Control signal of best_idx0
//        bit 0  - best_idx0_ap_vld (Read/COR)
//        others - reserved
// 0xc0 : Data signal of best_idx1
//        bit 31~0 - best_idx1[31:0] (Read)
// 0xc4 : Control signal of best_idx1
//        bit 0  - best_idx1_ap_vld (Read/COR)
//        others - reserved
// 0xd0 : Data signal of best_idx2
//        bit 31~0 - best_idx2[31:0] (Read)
// 0xd4 : Control signal of best_idx2
//        bit 0  - best_idx2_ap_vld (Read/COR)
//        others - reserved
// 0xe0 : Data signal of best_idx3
//        bit 31~0 - best_idx3[31:0] (Read)
// 0xe4 : Control signal of best_idx3
//        bit 0  - best_idx3_ap_vld (Read/COR)
//        others - reserved
// (SC = Self Clear, COR = Clear on Read, TOW = Toggle on Write, COH = Clear on Handshake)

#define XQ8_GEMV_ACCEL_CONTROL_ADDR_AP_CTRL          0x00
#define XQ8_GEMV_ACCEL_CONTROL_ADDR_GIE              0x04
#define XQ8_GEMV_ACCEL_CONTROL_ADDR_IER              0x08
#define XQ8_GEMV_ACCEL_CONTROL_ADDR_ISR              0x0c
#define XQ8_GEMV_ACCEL_CONTROL_ADDR_X_IN_DATA        0x10
#define XQ8_GEMV_ACCEL_CONTROL_BITS_X_IN_DATA        64
#define XQ8_GEMV_ACCEL_CONTROL_ADDR_BIAS_IN_DATA     0x1c
#define XQ8_GEMV_ACCEL_CONTROL_BITS_BIAS_IN_DATA     64
#define XQ8_GEMV_ACCEL_CONTROL_ADDR_W0_DATA          0x28
#define XQ8_GEMV_ACCEL_CONTROL_BITS_W0_DATA          64
#define XQ8_GEMV_ACCEL_CONTROL_ADDR_W1_DATA          0x34
#define XQ8_GEMV_ACCEL_CONTROL_BITS_W1_DATA          64
#define XQ8_GEMV_ACCEL_CONTROL_ADDR_W2_DATA          0x40
#define XQ8_GEMV_ACCEL_CONTROL_BITS_W2_DATA          64
#define XQ8_GEMV_ACCEL_CONTROL_ADDR_W3_DATA          0x4c
#define XQ8_GEMV_ACCEL_CONTROL_BITS_W3_DATA          64
#define XQ8_GEMV_ACCEL_CONTROL_ADDR_Y0_DATA          0x58
#define XQ8_GEMV_ACCEL_CONTROL_BITS_Y0_DATA          64
#define XQ8_GEMV_ACCEL_CONTROL_ADDR_Y1_DATA          0x64
#define XQ8_GEMV_ACCEL_CONTROL_BITS_Y1_DATA          64
#define XQ8_GEMV_ACCEL_CONTROL_ADDR_Y2_DATA          0x70
#define XQ8_GEMV_ACCEL_CONTROL_BITS_Y2_DATA          64
#define XQ8_GEMV_ACCEL_CONTROL_ADDR_Y3_DATA          0x7c
#define XQ8_GEMV_ACCEL_CONTROL_BITS_Y3_DATA          64
#define XQ8_GEMV_ACCEL_CONTROL_ADDR_N_DATA           0x88
#define XQ8_GEMV_ACCEL_CONTROL_BITS_N_DATA           32
#define XQ8_GEMV_ACCEL_CONTROL_ADDR_ROWS_PER_CH_DATA 0x90
#define XQ8_GEMV_ACCEL_CONTROL_BITS_ROWS_PER_CH_DATA 32
#define XQ8_GEMV_ACCEL_CONTROL_ADDR_BATCH_SIZE_DATA  0x98
#define XQ8_GEMV_ACCEL_CONTROL_BITS_BATCH_SIZE_DATA  32
#define XQ8_GEMV_ACCEL_CONTROL_ADDR_ACT_MODE_DATA    0xa0
#define XQ8_GEMV_ACCEL_CONTROL_BITS_ACT_MODE_DATA    32
#define XQ8_GEMV_ACCEL_CONTROL_ADDR_FLAGS_DATA       0xa8
#define XQ8_GEMV_ACCEL_CONTROL_BITS_FLAGS_DATA       32
#define XQ8_GEMV_ACCEL_CONTROL_ADDR_BEST_IDX0_DATA   0xb0
#define XQ8_GEMV_ACCEL_CONTROL_BITS_BEST_IDX0_DATA   32
#define XQ8_GEMV_ACCEL_CONTROL_ADDR_BEST_IDX0_CTRL   0xb4
#define XQ8_GEMV_ACCEL_CONTROL_ADDR_BEST_IDX1_DATA   0xc0
#define XQ8_GEMV_ACCEL_CONTROL_BITS_BEST_IDX1_DATA   32
#define XQ8_GEMV_ACCEL_CONTROL_ADDR_BEST_IDX1_CTRL   0xc4
#define XQ8_GEMV_ACCEL_CONTROL_ADDR_BEST_IDX2_DATA   0xd0
#define XQ8_GEMV_ACCEL_CONTROL_BITS_BEST_IDX2_DATA   32
#define XQ8_GEMV_ACCEL_CONTROL_ADDR_BEST_IDX2_CTRL   0xd4
#define XQ8_GEMV_ACCEL_CONTROL_ADDR_BEST_IDX3_DATA   0xe0
#define XQ8_GEMV_ACCEL_CONTROL_BITS_BEST_IDX3_DATA   32
#define XQ8_GEMV_ACCEL_CONTROL_ADDR_BEST_IDX3_CTRL   0xe4

