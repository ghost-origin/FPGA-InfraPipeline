#pragma once

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <unordered_map>
#include <vector>

#ifdef USE_PYNQ_FPGA_CMA
extern "C" {
#include <libxlnk_cma.h>
}
#endif

#include "gemv_backend.hpp"

namespace pynq_llm {

// Exact AXI-Lite register map from Vitis HLS q8_gemv_accel_control_s_axi.v
constexpr uint32_t FPGA_GEMV_BASE_ADDR = 0x43C00000u;
constexpr uint32_t FPGA_GEMV_MAP_SIZE  = 0x00010000u;

constexpr uint32_t REG_AP_CTRL = 0x00;
constexpr uint32_t REG_GIE     = 0x04;
constexpr uint32_t REG_IER     = 0x08;
constexpr uint32_t REG_ISR     = 0x0C;
constexpr uint32_t REG_X_IN_LO = 0x10;
constexpr uint32_t REG_X_IN_HI = 0x14;
constexpr uint32_t REG_W0_LO   = 0x1C;
constexpr uint32_t REG_W0_HI   = 0x20;
constexpr uint32_t REG_W1_LO   = 0x28;
constexpr uint32_t REG_W1_HI   = 0x2C;
constexpr uint32_t REG_W2_LO   = 0x34;
constexpr uint32_t REG_W2_HI   = 0x38;
constexpr uint32_t REG_W3_LO   = 0x40;
constexpr uint32_t REG_W3_HI   = 0x44;
constexpr uint32_t REG_Y0_LO   = 0x4C;
constexpr uint32_t REG_Y0_HI   = 0x50;
constexpr uint32_t REG_Y1_LO   = 0x58;
constexpr uint32_t REG_Y1_HI   = 0x5C;
constexpr uint32_t REG_Y2_LO   = 0x64;
constexpr uint32_t REG_Y2_HI   = 0x68;
constexpr uint32_t REG_Y3_LO   = 0x70;
constexpr uint32_t REG_Y3_HI   = 0x74;
constexpr uint32_t REG_N           = 0x7C;
constexpr uint32_t REG_ROWS_CH     = 0x84;
constexpr uint32_t REG_ARGMAX_ONLY = 0x8C;
constexpr uint32_t REG_BEST_IDX    = 0x94;
constexpr uint32_t REG_BEST_VAL    = 0xA4;

struct PackedMatrixPhy {
    uint32_t phy_w[4];
    int n;
    int d;
};

class FpgaGemvDriver {
public:
    static FpgaGemvDriver& instance() {
        static FpgaGemvDriver drv;
        return drv;
    }

    bool ready() const { return ready_; }

    static size_t packed_matrix_bytes(int n, int d) {
        int n_groups = n / 32;
        int s_words = (n_groups + 1) / 2;
        int w_words = n / 8;
        size_t row_bytes = static_cast<size_t>(s_words + w_words) * 8;
        return row_bytes * static_cast<size_t>(d);
    }

#ifdef USE_PYNQ_FPGA_CMA
    bool init(size_t total_weight_bytes, int max_d = 32768) {
        if (ready_) return true;

        unsigned long mmio_v = cma_mmap(FPGA_GEMV_BASE_ADDR, FPGA_GEMV_MAP_SIZE);
        if (mmio_v == static_cast<unsigned long>(-1) || mmio_v == 0) {
            std::fprintf(stderr, "[FPGA] cma_mmap(0x%08x) failed (need root)\n", FPGA_GEMV_BASE_ADDR);
            return false;
        }
        mmio_ = reinterpret_cast<volatile uint32_t*>(mmio_v);

        // Uncached tiny x_buf (~864B) for zero flush latency; cached y_buf for fast burst reads on 32K logits
        x_buf_ = static_cast<uint64_t*>(cma_alloc(8192, 0));
        y_buf_bytes_ = static_cast<size_t>(max_d) * sizeof(float);
        y_buf_ = static_cast<float*>(cma_alloc(static_cast<uint32_t>(y_buf_bytes_), 1));
        // Cacheable weight pool flushed ONCE after packing all model matrices
        w_pool_bytes_ = total_weight_bytes + 4096;
        w_pool_ = static_cast<uint8_t*>(cma_alloc(static_cast<uint32_t>(w_pool_bytes_), 1));

        if (!x_buf_ || !y_buf_ || !w_pool_ ||
            x_buf_ == reinterpret_cast<void*>(-1) ||
            y_buf_ == reinterpret_cast<void*>(-1) ||
            w_pool_ == reinterpret_cast<void*>(-1)) {
            std::fprintf(stderr, "[FPGA] cma_alloc failed (pool=%zu bytes, avail_pages=%u)\n",
                         w_pool_bytes_, cma_pages_available());
            return false;
        }

        x_phy_ = static_cast<uint32_t>(cma_get_phy_addr(x_buf_));
        y_phy_ = static_cast<uint32_t>(cma_get_phy_addr(y_buf_));
        w_pool_phy_ = static_cast<uint32_t>(cma_get_phy_addr(w_pool_));
        w_pool_used_ = 0;

        // Enable ap_done interrupt pulse output so board LD3 toggles on every GEMV
        write_reg(REG_GIE, 1u);
        write_reg(REG_IER, 1u);

        // Pre-write invariant 64-bit upper words & fixed x/y0 base addresses once
        write_addr64(REG_X_IN_LO, x_phy_);
        write_reg(REG_W0_HI, 0u);
        write_reg(REG_W1_HI, 0u);
        write_reg(REG_W2_HI, 0u);
        write_reg(REG_W3_HI, 0u);
        write_reg(REG_Y0_LO, y_phy_);
        write_reg(REG_Y0_HI, 0u);
        write_reg(REG_Y1_HI, 0u);
        write_reg(REG_Y2_HI, 0u);
        write_reg(REG_Y3_HI, 0u);
        last_n_ = -1;
        last_d_ = -1;
        last_argmax_ = -1;

        ready_ = true;
        std::printf("[FPGA] Initialized q8_gemv_accel MMIO=0x%08x, CMA weight pool=%.2f MB (phy=0x%08x)\n",
                    FPGA_GEMV_BASE_ADDR, w_pool_bytes_ / (1024.0 * 1024.0), w_pool_phy_);
        return true;
    }

    void register_matrix(const Q8Tensor& sub, int n, int d) {
        if (!ready_ || (d % 8 != 0) || (n % 32 != 0)) return;
        const int n_groups = n / 32;
        const int s_words  = (n_groups + 1) / 2;
        const int w_words  = n / 8;
        const int row_stride = s_words + w_words;
        const int rows_per_ch = d / 4;
        const size_t stripe_bytes = static_cast<size_t>(rows_per_ch) * row_stride * 8;

        // 64-byte align each matrix in CMA pool
        w_pool_used_ = (w_pool_used_ + 63u) & ~size_t(63u);
        PackedMatrixPhy meta{};
        meta.n = n;
        meta.d = d;

        for (int ch = 0; ch < 4; ++ch) {
            uint64_t* dst = reinterpret_cast<uint64_t*>(w_pool_ + w_pool_used_);
            meta.phy_w[ch] = w_pool_phy_ + static_cast<uint32_t>(w_pool_used_);
            for (int r = 0; r < rows_per_ch; ++r) {
                int row_idx = ch * rows_per_ch + r;
                const int8_t* wq_r = sub.q + static_cast<size_t>(row_idx) * n;
                const float*  ws_r = sub.s + static_cast<size_t>(row_idx) * n_groups;
                uint64_t* row_dst = dst + static_cast<size_t>(r) * row_stride;
                for (int sw = 0; sw < s_words; ++sw) {
                    uint32_t u0 = 0, u1 = 0;
                    std::memcpy(&u0, &ws_r[sw * 2], 4);
                    if (sw * 2 + 1 < n_groups) std::memcpy(&u1, &ws_r[sw * 2 + 1], 4);
                    row_dst[sw] = static_cast<uint64_t>(u0) | (static_cast<uint64_t>(u1) << 32);
                }
                std::memcpy(row_dst + s_words, wq_r, static_cast<size_t>(n));
            }
            w_pool_used_ += stripe_bytes;
        }
        registry_[sub.q] = meta;
    }

    void flush_weight_pool() {
        if (!ready_) return;
        cma_flush_cache(w_pool_, w_pool_phy_, static_cast<int>(w_pool_used_));
        std::printf("[FPGA] Packed & flushed %zu matrices (%.2f MB) into CMA DDR3\n",
                    registry_.size(), w_pool_used_ / (1024.0 * 1024.0));
    }

    // Pack input vector x into uncached CMA buffer once (reused across shared Q/K/V or W1/W3!)
    void stage_input_x(const int8_t* xq, const float* xs, int n) {
        if (!ready_) return;
        const int n_groups = n >> 5;
        const int s_words  = (n_groups + 1) >> 1;
        for (int sw = 0; sw < s_words; ++sw) {
            uint32_t u0 = 0, u1 = 0;
            std::memcpy(&u0, &xs[sw * 2], 4);
            if (sw * 2 + 1 < n_groups) std::memcpy(&u1, &xs[sw * 2 + 1], 4);
            x_buf_[sw] = static_cast<uint64_t>(u0) | (static_cast<uint64_t>(u1) << 32);
        }
        std::memcpy(x_buf_ + s_words, xq, static_cast<size_t>(n));
    }

    // Non-blocking launch: returns immediately so ARM CPU can overlap RoPE / MHA / SiLU!
    // Set argmax_only=true for lm_head (wcls): skips 128 KB DDR3 writeback & computes argmax on-chip!
    bool launch_async(const Q8Tensor& w, int n, int d, bool argmax_only = false) {
        if (!ready_) return false;
        auto it = registry_.find(w.q);
        if (it == registry_.end()) return false;
        const PackedMatrixPhy& meta = it->second;
        if (meta.n != n || meta.d != d) return false;

        const int rows_per_ch = d >> 2;
        const int am_int = argmax_only ? 1 : 0;

        write_reg(REG_ISR, 1u);
        write_reg(REG_W0_LO, meta.phy_w[0]);
        write_reg(REG_W1_LO, meta.phy_w[1]);
        write_reg(REG_W2_LO, meta.phy_w[2]);
        write_reg(REG_W3_LO, meta.phy_w[3]);
        if (d != last_d_) {
            const uint32_t y_stride_bytes = static_cast<uint32_t>(rows_per_ch) * sizeof(float);
            write_reg(REG_Y1_LO, y_phy_ + 1u * y_stride_bytes);
            write_reg(REG_Y2_LO, y_phy_ + 2u * y_stride_bytes);
            write_reg(REG_Y3_LO, y_phy_ + 3u * y_stride_bytes);
            write_reg(REG_ROWS_CH, static_cast<uint32_t>(rows_per_ch));
            last_d_ = d;
        }
        if (n != last_n_) {
            write_reg(REG_N, static_cast<uint32_t>(n));
            last_n_ = n;
        }
        if (am_int != last_argmax_) {
            write_reg(REG_ARGMAX_ONLY, static_cast<uint32_t>(am_int));
            last_argmax_ = am_int;
        }

        pending_d_ = d;
        write_reg(REG_AP_CTRL, 1u);
        return true;
    }

    // Wait for hardware completion in argmax_only mode and read winning token directly from AXI-Lite!
    int wait_argmax() {
        while ((read_reg(REG_AP_CTRL) & 0x2u) == 0u) {
            // Tight poll avoids OS sleep latency
        }
        return static_cast<int>(read_reg(REG_BEST_IDX));
    }

    // Wait for async hardware completion and return zero-copy pointer (or copy into xout if non-null)
    const float* wait_done(float* xout = nullptr) {
        while ((read_reg(REG_AP_CTRL) & 0x2u) == 0u) {
            // Tight poll avoids OS sleep latency
        }
        const int out_bytes = static_cast<int>(static_cast<size_t>(pending_d_) * sizeof(float));
        cma_invalidate_cache(y_buf_, y_phy_, out_bytes);
        if (xout != nullptr) {
            std::memcpy(xout, y_buf_, static_cast<size_t>(out_bytes));
        }
        return y_buf_;
    }

    bool gemv(float* xout, const int8_t* xq, const float* xs, const Q8Tensor& w, int n, int d) {
        if (!ready_) return false;
        stage_input_x(xq, xs, n);
        if (!launch_async(w, n, d)) return false;
        wait_done(xout);
        return true;
    }

    static bool static_hook(float* xout, const int8_t* xq, const float* xs, const Q8Tensor& w, int n, int d) {
        return instance().gemv(xout, xq, xs, w, n, d);
    }

private:
    inline void write_reg(uint32_t off, uint32_t val) { mmio_[off >> 2] = val; }
    inline uint32_t read_reg(uint32_t off) const { return mmio_[off >> 2]; }
    inline void write_addr64(uint32_t off_lo, uint32_t phy32) {
        write_reg(off_lo, phy32);
        write_reg(off_lo + 4, 0u);
    }

    volatile uint32_t* mmio_ = nullptr;
    uint64_t* x_buf_ = nullptr;
    float*    y_buf_ = nullptr;
    uint8_t*  w_pool_ = nullptr;
    uint32_t  x_phy_ = 0;
    uint32_t  y_phy_ = 0;
    uint32_t  w_pool_phy_ = 0;
    size_t    y_buf_bytes_ = 0;
    size_t    w_pool_bytes_ = 0;
    size_t    w_pool_used_ = 0;
    int       pending_d_ = 0;
    int       last_n_ = -1;
    int       last_d_ = -1;
    int       last_argmax_ = -1;
    std::unordered_map<const int8_t*, PackedMatrixPhy> registry_;
#endif
    bool ready_ = false;
};

} // namespace pynq_llm
