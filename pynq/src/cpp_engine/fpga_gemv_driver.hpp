#pragma once

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <unordered_map>
#include <vector>

#ifdef USE_PYNQ_FPGA_CMA
extern "C" {
#include <libxlnk_cma.h>
}
#endif

#include "gemv_backend.hpp"

namespace pynq_llm {

// Exact AXI-Lite register map from Vitis HLS v3 q8_gemv_accel_control_s_axi.v
constexpr uint32_t FPGA_GEMV_BASE_ADDR = 0x43C00000u;
constexpr uint32_t FPGA_GEMV_MAP_SIZE  = 0x00010000u;

constexpr uint32_t REG_AP_CTRL    = 0x00;
constexpr uint32_t REG_GIE        = 0x04;
constexpr uint32_t REG_IER        = 0x08;
constexpr uint32_t REG_ISR        = 0x0C;
constexpr uint32_t REG_X_IN_LO    = 0x10;
constexpr uint32_t REG_X_IN_HI    = 0x14;
constexpr uint32_t REG_W0_LO      = 0x1C;
constexpr uint32_t REG_W0_HI      = 0x20;
constexpr uint32_t REG_W1_LO      = 0x28;
constexpr uint32_t REG_W1_HI      = 0x2C;
constexpr uint32_t REG_W2_LO      = 0x34;
constexpr uint32_t REG_W2_HI      = 0x38;
constexpr uint32_t REG_W3_LO      = 0x40;
constexpr uint32_t REG_W3_HI      = 0x44;
constexpr uint32_t REG_Y0_LO      = 0x4C;
constexpr uint32_t REG_Y0_HI      = 0x50;
constexpr uint32_t REG_Y1_LO      = 0x58;
constexpr uint32_t REG_Y1_HI      = 0x5C;
constexpr uint32_t REG_Y2_LO      = 0x64;
constexpr uint32_t REG_Y2_HI      = 0x68;
constexpr uint32_t REG_Y3_LO      = 0x70;
constexpr uint32_t REG_Y3_HI      = 0x74;
constexpr uint32_t REG_N          = 0x7C;
constexpr uint32_t REG_ROWS_CH    = 0x84;
constexpr uint32_t REG_BATCH_SIZE = 0x8C;
constexpr uint32_t REG_ACT_MODE   = 0x94;
constexpr uint32_t REG_BEST_IDX0  = 0x9C;
constexpr uint32_t REG_BEST_IDX1  = 0xAC;
constexpr uint32_t REG_BEST_IDX2  = 0xBC;
constexpr uint32_t REG_BEST_IDX3  = 0xCC;

struct PackedMatrixPhy {
    uint32_t phy_w[4];
    int n;
    int d;
    size_t stripe_bytes;
    bool has_bias;
    std::vector<float> bias;
};

class FpgaGemvDriver {
public:
    static FpgaGemvDriver& instance() {
        static FpgaGemvDriver drv;
        return drv;
    }

    bool ready() const { return ready_; }

    static size_t packed_row_bytes(int n) {
        int n_groups = n / 32;
        int s_words = (n_groups + 1) / 2;
        int w_words = n / 8;
        return static_cast<size_t>(s_words + w_words) * 8;
    }

    static size_t packed_matrix_bytes(int n, int d) {
        return packed_row_bytes(n) * static_cast<size_t>(d);
    }

#ifdef USE_PYNQ_FPGA_CMA
    size_t cma_total_bytes() const { return w_pool_bytes_; }
    size_t cma_used_bytes() const { return w_pool_used_; }
    size_t handle_count() const { return handle_reg_.size(); }

    bool init(size_t total_weight_bytes, int max_d = 50008, int max_batch = 4) {
        if (ready_) return true;

        unsigned long mmio_v = cma_mmap(FPGA_GEMV_BASE_ADDR, FPGA_GEMV_MAP_SIZE);
        if (mmio_v == static_cast<unsigned long>(-1) || mmio_v == 0) {
            std::fprintf(stderr, "[FPGA] cma_mmap(0x%08x) failed (need root)\n", FPGA_GEMV_BASE_ADDR);
            return false;
        }
        mmio_ = reinterpret_cast<volatile uint32_t*>(mmio_v);

        // Uncached x_buf holds up to 4 * (80+640) * 8 = 23040 B (allocate 32 KB)
        x_buf_bytes_ = 32768;
        x_buf_ = static_cast<uint64_t*>(cma_alloc(static_cast<uint32_t>(x_buf_bytes_), 0));
        y_buf_bytes_ = static_cast<size_t>(max_d) * static_cast<size_t>(max_batch) * sizeof(float);
        y_buf_ = static_cast<float*>(cma_alloc(static_cast<uint32_t>(y_buf_bytes_), 1));
        w_pool_bytes_ = total_weight_bytes;
        // Allocate w_pool_ uncached so ARM memcpy writes straight to DDR3 (FPGA-only read, zero stale cache lines!)
        w_pool_ = static_cast<uint8_t*>(cma_alloc(static_cast<uint32_t>(w_pool_bytes_), 0));

        if (!x_buf_ || !y_buf_ || !w_pool_ ||
            x_buf_ == reinterpret_cast<void*>(-1) ||
            y_buf_ == reinterpret_cast<void*>(-1) ||
            w_pool_ == reinterpret_cast<void*>(-1)) {
            std::fprintf(stderr, "[FPGA] cma_alloc failed (pool=%zu B, y=%zu B, avail_pages=%u)\n",
                         w_pool_bytes_, y_buf_bytes_, cma_pages_available());
            return false;
        }

        x_phy_ = static_cast<uint32_t>(cma_get_phy_addr(x_buf_));
        y_phy_ = static_cast<uint32_t>(cma_get_phy_addr(y_buf_));
        w_pool_phy_ = static_cast<uint32_t>(cma_get_phy_addr(w_pool_));
        w_pool_used_ = 0;

        write_reg(REG_GIE, 1u);
        write_reg(REG_IER, 1u);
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
        last_batch_ = -1;
        last_act_ = -1;

        ready_ = true;
        std::printf("[FPGA v3] Initialized q8_gemv_accel MMIO=0x%08x, CMA pool=%.2f MB (y=%.2f MB)\n",
                    FPGA_GEMV_BASE_ADDR, w_pool_bytes_ / (1024.0 * 1024.0), y_buf_bytes_ / (1024.0 * 1024.0));
        return true;
    }

    void cleanup() {
        if (x_buf_ && x_buf_ != reinterpret_cast<void*>(-1)) { cma_free(x_buf_); x_buf_ = nullptr; }
        if (y_buf_ && y_buf_ != reinterpret_cast<void*>(-1)) { cma_free(y_buf_); y_buf_ = nullptr; }
        if (w_pool_ && w_pool_ != reinterpret_cast<void*>(-1)) { cma_free(w_pool_); w_pool_ = nullptr; }
        ready_ = false;
    }

    ~FpgaGemvDriver() { cleanup(); }

    void reset_pool() {
        w_pool_used_ = 0;
        registry_.clear();
        handle_reg_.clear();
    }

    // Store pre-packed 4-channel Q8_0 weight bytes into persistent CMA pool (overwrites if same handle_id)
    bool load_packed_handle(
        uint32_t handle_id,
        int n,
        int d,
        const uint8_t* packed_4ch,
        const float* bias_ptr
    ) {
        if (!ready_ || n <= 0 || d <= 0 || n > 5120 || (n % 32 != 0) || (d % 8 != 0)) {
            return false;
        }
        const size_t total_bytes = packed_matrix_bytes(n, d);
        const size_t stripe_bytes = total_bytes / 4;

        auto it = handle_reg_.find(handle_id);
        if (it != handle_reg_.end() && it->second.n == n && it->second.d == d) {
            // In-place overwrite for zero-leak RL weight sync (uncached w_pool_ -> direct DDR3 write + dsb)
            uint8_t* base_dst = w_pool_ + (it->second.phy_w[0] - w_pool_phy_);
            std::memcpy(base_dst, packed_4ch, total_bytes);
            asm volatile("dsb sy" ::: "memory");
            if (bias_ptr) {
                it->second.has_bias = true;
                it->second.bias.assign(bias_ptr, bias_ptr + d);
            } else {
                it->second.has_bias = false;
                it->second.bias.clear();
            }
            return true;
        }

        size_t aligned_off = (w_pool_used_ + 63u) & ~size_t(63u);
        if (aligned_off + total_bytes > w_pool_bytes_) {
            return false;
        }
        uint8_t* dst = w_pool_ + aligned_off;
        std::memcpy(dst, packed_4ch, total_bytes);
        asm volatile("dsb sy" ::: "memory");
        uint32_t base_phy = w_pool_phy_ + static_cast<uint32_t>(aligned_off);

        PackedMatrixPhy meta{};
        meta.n = n;
        meta.d = d;
        meta.stripe_bytes = stripe_bytes;
        for (int ch = 0; ch < 4; ++ch) {
            meta.phy_w[ch] = base_phy + static_cast<uint32_t>(ch * stripe_bytes);
        }
        if (bias_ptr) {
            meta.has_bias = true;
            meta.bias.assign(bias_ptr, bias_ptr + d);
        }
        handle_reg_[handle_id] = std::move(meta);
        w_pool_used_ = aligned_off + total_bytes;
        return true;
    }

    const PackedMatrixPhy* get_handle(uint32_t handle_id) const {
        auto it = handle_reg_.find(handle_id);
        return (it == handle_reg_.end()) ? nullptr : &it->second;
    }

    void register_matrix(const Q8Tensor& sub, int n, int d) {
        if (!ready_ || (d % 8 != 0) || (n % 32 != 0)) return;
        const int n_groups = n / 32;
        const int s_words  = (n_groups + 1) / 2;
        const int w_words  = n / 8;
        const int row_stride = s_words + w_words;
        const int rows_per_ch = d / 4;
        const size_t stripe_bytes = static_cast<size_t>(rows_per_ch) * row_stride * 8;

        w_pool_used_ = (w_pool_used_ + 63u) & ~size_t(63u);
        PackedMatrixPhy meta{};
        meta.n = n;
        meta.d = d;
        meta.stripe_bytes = stripe_bytes;
        meta.has_bias = false;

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
        registry_[sub.q] = std::move(meta);
    }

    void flush_weight_pool() {
        if (!ready_) return;
        asm volatile("dsb sy" ::: "memory");
        std::printf("[FPGA v3] Packed & synced %zu matrices (%.2f MB) into uncached CMA DDR3\n",
                    registry_.size(), w_pool_used_ / (1024.0 * 1024.0));
    }

    void stage_raw_x_batch(const void* data, size_t nbytes) {
        if (!ready_ || nbytes > x_buf_bytes_) return;
        std::memcpy(x_buf_, data, nbytes);
    }

    void stage_input_x(const int8_t* xq, const float* xs, int n, int batch_slot = 0) {
        if (!ready_) return;
        const int n_groups = n >> 5;
        const int s_words  = (n_groups + 1) >> 1;
        const int w_words  = n >> 3;
        uint64_t* dst = x_buf_ + static_cast<size_t>(batch_slot) * (s_words + w_words);
        for (int sw = 0; sw < s_words; ++sw) {
            uint32_t u0 = 0, u1 = 0;
            std::memcpy(&u0, &xs[sw * 2], 4);
            if (sw * 2 + 1 < n_groups) std::memcpy(&u1, &xs[sw * 2 + 1], 4);
            dst[sw] = static_cast<uint64_t>(u0) | (static_cast<uint64_t>(u1) << 32);
        }
        std::memcpy(dst + s_words, xq, static_cast<size_t>(n));
    }

    bool launch_meta(const PackedMatrixPhy& meta, int batch_size, int act_mode) {
        if (!ready_ || batch_size < 1 || batch_size > 4) return false;
        const int rows_per_ch = meta.d >> 2;

        write_reg(REG_ISR, 1u);
        write_reg(REG_W0_LO, meta.phy_w[0]);
        write_reg(REG_W1_LO, meta.phy_w[1]);
        write_reg(REG_W2_LO, meta.phy_w[2]);
        write_reg(REG_W3_LO, meta.phy_w[3]);

        if (meta.d != last_d_ || batch_size != last_batch_) {
            const uint32_t y_stride_bytes =
                static_cast<uint32_t>(rows_per_ch) * static_cast<uint32_t>(batch_size) * sizeof(float);
            write_reg(REG_Y1_LO, y_phy_ + 1u * y_stride_bytes);
            write_reg(REG_Y2_LO, y_phy_ + 2u * y_stride_bytes);
            write_reg(REG_Y3_LO, y_phy_ + 3u * y_stride_bytes);
        }
        if (meta.d != last_d_) {
            write_reg(REG_ROWS_CH, static_cast<uint32_t>(rows_per_ch));
            last_d_ = meta.d;
        }
        if (meta.n != last_n_) {
            write_reg(REG_N, static_cast<uint32_t>(meta.n));
            last_n_ = meta.n;
        }
        if (batch_size != last_batch_) {
            write_reg(REG_BATCH_SIZE, static_cast<uint32_t>(batch_size));
            last_batch_ = batch_size;
        }
        if (act_mode != last_act_) {
            write_reg(REG_ACT_MODE, static_cast<uint32_t>(act_mode));
            last_act_ = act_mode;
        }

        pending_d_ = meta.d;
        pending_b_ = batch_size;
        // Wait for ap_idle (bit 2) and flush Cortex-A9 store buffer so uncached x_buf writes reach DDR3 before ap_start
        while ((read_reg(REG_AP_CTRL) & 0x4u) == 0u) {}
        asm volatile("dsb sy" ::: "memory");
        write_reg(REG_AP_CTRL, 1u);
        asm volatile("dsb sy" ::: "memory");
        return true;
    }

    bool launch_async(const Q8Tensor& w, int n, int d, bool argmax_only = false) {
        if (!ready_) return false;
        auto it = registry_.find(w.q);
        if (it == registry_.end()) return false;
        const PackedMatrixPhy& meta = it->second;
        if (meta.n != n || meta.d != d) return false;
        return launch_meta(meta, 1, argmax_only ? 2 : 0);
    }

    int wait_argmax() {
        while ((read_reg(REG_AP_CTRL) & 0x2u) == 0u) {}
        return static_cast<int>(read_reg(REG_BEST_IDX0));
    }

    void wait_argmax_batch(int* out_idx, int batch_size) {
        while ((read_reg(REG_AP_CTRL) & 0x2u) == 0u) {}
        if (batch_size > 0) out_idx[0] = static_cast<int>(read_reg(REG_BEST_IDX0));
        if (batch_size > 1) out_idx[1] = static_cast<int>(read_reg(REG_BEST_IDX1));
        if (batch_size > 2) out_idx[2] = static_cast<int>(read_reg(REG_BEST_IDX2));
        if (batch_size > 3) out_idx[3] = static_cast<int>(read_reg(REG_BEST_IDX3));
    }

    const float* wait_done(float* xout = nullptr) {
        while ((read_reg(REG_AP_CTRL) & 0x2u) == 0u) {}
        const int out_bytes = static_cast<int>(
            static_cast<size_t>(pending_d_) * static_cast<size_t>(pending_b_) * sizeof(float)
        );
        cma_invalidate_cache(y_buf_, y_phy_, out_bytes);
        if (xout != nullptr) {
            std::memcpy(xout, y_buf_, static_cast<size_t>(out_bytes));
        }
        return y_buf_;
    }

    bool gemv(float* xout, const int8_t* xq, const float* xs, const Q8Tensor& w, int n, int d) {
        if (!ready_) return false;
        stage_input_x(xq, xs, n, 0);
        if (!launch_async(w, n, d, false)) return false;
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
    size_t    x_buf_bytes_ = 0;
    size_t    y_buf_bytes_ = 0;
    size_t    w_pool_bytes_ = 0;
    size_t    w_pool_used_ = 0;
    int       pending_d_ = 0;
    int       pending_b_ = 1;
    int       last_n_ = -1;
    int       last_d_ = -1;
    int       last_batch_ = -1;
    int       last_act_ = -1;
    std::unordered_map<const int8_t*, PackedMatrixPhy> registry_;
    std::unordered_map<uint32_t, PackedMatrixPhy> handle_reg_;
#endif
    bool ready_ = false;
};

} // namespace pynq_llm
