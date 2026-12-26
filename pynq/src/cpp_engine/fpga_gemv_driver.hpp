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

// Exact AXI-Lite register map from Vitis HLS v4 xq8_gemv_accel_hw.h
constexpr uint32_t FPGA_GEMV_BASE_ADDR = 0x43C00000u;
constexpr uint32_t FPGA_GEMV_MAP_SIZE  = 0x00010000u;

constexpr uint32_t REG_AP_CTRL    = 0x00;
constexpr uint32_t REG_GIE        = 0x04;
constexpr uint32_t REG_IER        = 0x08;
constexpr uint32_t REG_ISR        = 0x0C;
constexpr uint32_t REG_X_IN_LO    = 0x10;
constexpr uint32_t REG_X_IN_HI    = 0x14;
constexpr uint32_t REG_BIAS_IN_LO = 0x1C;
constexpr uint32_t REG_BIAS_IN_HI = 0x20;
constexpr uint32_t REG_W0_LO      = 0x28;
constexpr uint32_t REG_W0_HI      = 0x2C;
constexpr uint32_t REG_W1_LO      = 0x34;
constexpr uint32_t REG_W1_HI      = 0x38;
constexpr uint32_t REG_W2_LO      = 0x40;
constexpr uint32_t REG_W2_HI      = 0x44;
constexpr uint32_t REG_W3_LO      = 0x4C;
constexpr uint32_t REG_W3_HI      = 0x50;
constexpr uint32_t REG_Y0_LO      = 0x58;
constexpr uint32_t REG_Y0_HI      = 0x5C;
constexpr uint32_t REG_Y1_LO      = 0x64;
constexpr uint32_t REG_Y1_HI      = 0x68;
constexpr uint32_t REG_Y2_LO      = 0x70;
constexpr uint32_t REG_Y2_HI      = 0x74;
constexpr uint32_t REG_Y3_LO      = 0x7C;
constexpr uint32_t REG_Y3_HI      = 0x80;
constexpr uint32_t REG_N          = 0x88;
constexpr uint32_t REG_ROWS_CH    = 0x90;
constexpr uint32_t REG_BATCH_SIZE = 0x98;
constexpr uint32_t REG_ACT_MODE   = 0xA0;
constexpr uint32_t REG_FLAGS      = 0xA8;
constexpr uint32_t REG_BEST_IDX0  = 0xB0;
constexpr uint32_t REG_BEST_IDX1  = 0xC0;
constexpr uint32_t REG_BEST_IDX2  = 0xD0;
constexpr uint32_t REG_BEST_IDX3  = 0xE0;

struct PackedMatrixPhy {
    uint32_t phy_w[4];
    uint32_t phy_bias = 0;
    int n = 0;
    int d = 0;
    size_t stripe_bytes = 0;
    uint8_t weight_mode = 0; // 0=Q8_0, 1=W4A8
    bool has_bias = false;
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

    static size_t packed_row_bytes_w4(int n) {
        int n_groups = n / 32;
        int s_words = (n_groups + 3) / 4;
        int w_words = n / 16;
        return static_cast<size_t>(s_words + w_words) * 8;
    }

    static size_t packed_matrix_bytes(int n, int d) {
        return packed_row_bytes(n) * static_cast<size_t>(d);
    }

    static size_t packed_matrix_bytes_w4(int n, int d) {
        return packed_row_bytes_w4(n) * static_cast<size_t>(d);
    }

    static size_t packed_matrix_bytes_mode(int n, int d, bool w4) {
        return w4 ? packed_matrix_bytes_w4(n, d) : packed_matrix_bytes(n, d);
    }

#ifdef USE_PYNQ_FPGA_CMA
    size_t cma_total_bytes() const { return w_pool_bytes_; }
    size_t cma_used_bytes() const { return w_pool_used_; }
    size_t bias_pool_free_bytes() const {
        return (bias_pool_bytes_ > bias_pool_used_) ? (bias_pool_bytes_ - bias_pool_used_) : 0u;
    }
    size_t handle_count() const { return handle_reg_.size(); }

    bool init(size_t total_weight_bytes, int max_d = 50008, int max_batch = 4) {
        if (ready_) return true;

        unsigned long mmio_v = cma_mmap(FPGA_GEMV_BASE_ADDR, FPGA_GEMV_MAP_SIZE);
        if (mmio_v == static_cast<unsigned long>(-1) || mmio_v == 0) {
            std::fprintf(stderr, "[FPGA] cma_mmap(0x%08x) failed (need root)\n", FPGA_GEMV_BASE_ADDR);
            return false;
        }
        mmio_ = reinterpret_cast<volatile uint32_t*>(mmio_v);

        // Dual-slot uncached x_buf: 2 * 32 KB (ping-pong)
        x_buf_bytes_ = 65536;
        x_buf_ = static_cast<uint64_t*>(cma_alloc(static_cast<uint32_t>(x_buf_bytes_), 0));
        // Dual-slot cached y_buf[0/1]: separate page-aligned allocations so cma_invalidate_cache matches base phy!
        y_slot_elems_ = static_cast<size_t>(max_d) * static_cast<size_t>(max_batch);
        y_slot_bytes_ = (y_slot_elems_ * sizeof(float) + 4095u) & ~size_t(4095u);
        y_buf_bytes_ = 2u * y_slot_bytes_;
        y_buf_[0] = static_cast<float*>(cma_alloc(static_cast<uint32_t>(y_slot_bytes_), 1));
        y_buf_[1] = static_cast<float*>(cma_alloc(static_cast<uint32_t>(y_slot_bytes_), 1));
        // Uncached bias_pool_: 2 MB for on-chip bias_in DMA
        bias_pool_bytes_ = 2u * 1024u * 1024u;
        bias_pool_ = static_cast<float*>(cma_alloc(static_cast<uint32_t>(bias_pool_bytes_), 0));
        w_pool_bytes_ = total_weight_bytes;
        w_pool_ = static_cast<uint8_t*>(cma_alloc(static_cast<uint32_t>(w_pool_bytes_), 0));

        if (!x_buf_ || !y_buf_[0] || !y_buf_[1] || !bias_pool_ || !w_pool_ ||
            x_buf_ == reinterpret_cast<void*>(-1) ||
            y_buf_[0] == reinterpret_cast<void*>(-1) ||
            y_buf_[1] == reinterpret_cast<void*>(-1) ||
            bias_pool_ == reinterpret_cast<void*>(-1) ||
            w_pool_ == reinterpret_cast<void*>(-1)) {
            std::fprintf(stderr, "[FPGA] cma_alloc failed (pool=%zu B, y=%zu B, avail_pages=%u)\n",
                         w_pool_bytes_, y_buf_bytes_, cma_pages_available());
            return false;
        }

        x_phy_ = static_cast<uint32_t>(cma_get_phy_addr(x_buf_));
        y_phy_[0] = static_cast<uint32_t>(cma_get_phy_addr(y_buf_[0]));
        y_phy_[1] = static_cast<uint32_t>(cma_get_phy_addr(y_buf_[1]));
        bias_pool_phy_ = static_cast<uint32_t>(cma_get_phy_addr(bias_pool_));
        w_pool_phy_ = static_cast<uint32_t>(cma_get_phy_addr(w_pool_));
        bias_pool_used_ = 0;
        w_pool_used_ = 0;

        uint32_t ap_init = read_reg(REG_AP_CTRL);
        if ((ap_init & 0x7Fu) != 0x04u) {
            std::fprintf(
                stderr,
                "[FPGA ERROR] Unexpected AP_CTRL=0x%08x at 0x%08x (expect 0x04 for q8_gemv_4hp.bit; "
                "refusing to run on default base.bin). Flash q8_gemv_4hp.bit first!\n",
                ap_init, FPGA_GEMV_BASE_ADDR
            );
            cleanup();
            return false;
        }
        write_reg(REG_GIE, 1u);
        write_reg(REG_IER, 1u);
        write_addr64(REG_X_IN_LO, x_phy_);
        write_addr64(REG_BIAS_IN_LO, bias_pool_phy_);
        write_reg(REG_W0_HI, 0u);
        write_reg(REG_W1_HI, 0u);
        write_reg(REG_W2_HI, 0u);
        write_reg(REG_W3_HI, 0u);
        write_reg(REG_Y0_LO, y_phy_[0]);
        write_reg(REG_Y0_HI, 0u);
        write_reg(REG_Y1_HI, 0u);
        write_reg(REG_Y2_HI, 0u);
        write_reg(REG_Y3_HI, 0u);
        last_n_ = -1;
        last_d_ = -1;
        last_batch_ = -1;
        last_act_ = -1;
        last_flags_ = -1;
        last_x_slot_ = -1;
        last_bias_phy_ = 0u;
        pending_out_bytes_[0] = 0;
        pending_out_bytes_[1] = 0;

        ready_ = true;
        std::printf("[FPGA v4] Initialized q8_gemv_accel MMIO=0x%08x, CMA w=%.2f MB, bias=%.2f MB, y=%.2f MB\n",
                    FPGA_GEMV_BASE_ADDR, w_pool_bytes_ / (1024.0 * 1024.0),
                    bias_pool_bytes_ / (1024.0 * 1024.0), y_buf_bytes_ / (1024.0 * 1024.0));
        return true;
    }

    void cleanup() {
        if (x_buf_ && x_buf_ != reinterpret_cast<void*>(-1)) { cma_free(x_buf_); x_buf_ = nullptr; }
        if (y_buf_[0] && y_buf_[0] != reinterpret_cast<void*>(-1)) { cma_free(y_buf_[0]); y_buf_[0] = nullptr; }
        if (y_buf_[1] && y_buf_[1] != reinterpret_cast<void*>(-1)) { cma_free(y_buf_[1]); y_buf_[1] = nullptr; }
        if (bias_pool_ && bias_pool_ != reinterpret_cast<void*>(-1)) { cma_free(bias_pool_); bias_pool_ = nullptr; }
        if (w_pool_ && w_pool_ != reinterpret_cast<void*>(-1)) { cma_free(w_pool_); w_pool_ = nullptr; }
        ready_ = false;
    }

    ~FpgaGemvDriver() { cleanup(); }

    void reset_pool() {
        w_pool_used_ = 0;
        bias_pool_used_ = 0;
        last_bias_phy_ = 0u;
        registry_.clear();
        handle_reg_.clear();
    }

    // Store pre-packed 4-channel Q8_0 or W4A8 weight bytes into persistent CMA pool
    bool load_packed_handle(
        uint32_t handle_id,
        int n,
        int d,
        const uint8_t* packed_4ch,
        const float* bias_ptr,
        bool w4_mode = false
    ) {
        if (!ready_ || n <= 0 || d <= 0 || n > 5120 || (n % 32 != 0) || (d % 8 != 0)) {
            return false;
        }
        const size_t total_bytes = packed_matrix_bytes_mode(n, d, w4_mode);
        const size_t stripe_bytes = total_bytes / 4;
        const uint8_t mode_u8 = w4_mode ? 1u : 0u;
        const size_t bias_bytes = static_cast<size_t>(d) * sizeof(float);

        auto it = handle_reg_.find(handle_id);
        if (it != handle_reg_.end() && it->second.n == n && it->second.d == d &&
            it->second.weight_mode == mode_u8) {
            uint8_t* base_dst = w_pool_ + (it->second.phy_w[0] - w_pool_phy_);
            std::memcpy(base_dst, packed_4ch, total_bytes);
            if (bias_ptr) {
                it->second.has_bias = true;
                it->second.bias.assign(bias_ptr, bias_ptr + d);
                if (d <= 5120) {
                    if (it->second.phy_bias == 0u) {
                        size_t boff = (bias_pool_used_ + 63u) & ~size_t(63u);
                        if (boff + bias_bytes > bias_pool_bytes_) return false;
                        it->second.phy_bias = bias_pool_phy_ + static_cast<uint32_t>(boff);
                        bias_pool_used_ = boff + bias_bytes;
                    }
                    uint8_t* bdst = reinterpret_cast<uint8_t*>(bias_pool_) +
                                    (it->second.phy_bias - bias_pool_phy_);
                    std::memcpy(bdst, bias_ptr, bias_bytes);
                }
            } else {
                it->second.has_bias = false;
                it->second.bias.clear();
            }
            asm volatile("dsb sy" ::: "memory");
            return true;
        }

        size_t aligned_off = (w_pool_used_ + 63u) & ~size_t(63u);
        if (aligned_off + total_bytes > w_pool_bytes_) {
            return false;
        }
        uint32_t phy_bias = 0u;
        if (bias_ptr && d <= 5120) {
            size_t boff = (bias_pool_used_ + 63u) & ~size_t(63u);
            if (boff + bias_bytes > bias_pool_bytes_) return false;
            std::memcpy(reinterpret_cast<uint8_t*>(bias_pool_) + boff, bias_ptr, bias_bytes);
            phy_bias = bias_pool_phy_ + static_cast<uint32_t>(boff);
            bias_pool_used_ = boff + bias_bytes;
        }
        std::memcpy(w_pool_ + aligned_off, packed_4ch, total_bytes);
        asm volatile("dsb sy" ::: "memory");
        uint32_t base_phy = w_pool_phy_ + static_cast<uint32_t>(aligned_off);

        PackedMatrixPhy meta{};
        meta.n = n;
        meta.d = d;
        meta.weight_mode = mode_u8;
        meta.phy_bias = phy_bias;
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

    const uint8_t* weight_virt_ptr(uint32_t phy_addr) const {
        return (ready_ && phy_addr >= w_pool_phy_) ? (w_pool_ + (phy_addr - w_pool_phy_)) : nullptr;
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

    void stage_raw_x_slot(int slot, const void* data, size_t nbytes) {
        if (!ready_ || nbytes > 32768u) return;
        std::memcpy(x_slot_ptr(slot), data, nbytes);
    }

    void read_raw_x_slot(int slot, void* dst, size_t nbytes) const {
        if (!ready_ || nbytes > 32768u) return;
        std::memcpy(dst, x_slot_ptr(slot), nbytes);
    }

    void stage_raw_x_batch(const void* data, size_t nbytes) {
        stage_raw_x_slot(0, data, nbytes);
    }

    void stage_input_x_slot(int slot, const int8_t* xq, const float* xs, int n, int batch_slot = 0) {
        if (!ready_) return;
        const int n_groups = n >> 5;
        const int s_words  = (n_groups + 1) >> 1;
        const int w_words  = n >> 3;
        uint64_t* dst = x_slot_ptr(slot) + static_cast<size_t>(batch_slot) * (s_words + w_words);
        for (int sw = 0; sw < s_words; ++sw) {
            uint32_t u0 = 0, u1 = 0;
            std::memcpy(&u0, &xs[sw * 2], 4);
            if (sw * 2 + 1 < n_groups) std::memcpy(&u1, &xs[sw * 2 + 1], 4);
            dst[sw] = static_cast<uint64_t>(u0) | (static_cast<uint64_t>(u1) << 32);
        }
        std::memcpy(dst + s_words, xq, static_cast<size_t>(n));
    }

    void stage_input_x(const int8_t* xq, const float* xs, int n, int batch_slot = 0) {
        stage_input_x_slot(0, xq, xs, n, batch_slot);
    }

    void stage_q8_output_to_x_slot(int y_slot, int x_slot, int d, int batch_size) {
        if (!ready_ || d <= 0 || (d % 128) != 0) return;
        const int num_grps_ch = d >> 7;
        const int n_groups = d >> 5;
        const int s_words = n_groups >> 1;
        const int w_words = d >> 3;
        const int x_stride = s_words + w_words;
        const size_t y_ch_words = static_cast<size_t>(num_grps_ch) * static_cast<size_t>(batch_size) * 5u;
        const uint64_t* y_base = reinterpret_cast<const uint64_t*>(y_slot_ptr(y_slot));
        uint64_t* x_base = x_slot_ptr(x_slot);
        // Sequential 64-bit stores per batch row to maximize uncached CMA write-combining.
        for (int b = 0; b < batch_size; ++b) {
            uint64_t* xrow = x_base + static_cast<size_t>(b) * x_stride;
            uint32_t s_lo = 0u;
            int gg = 0;
            for (int ch = 0; ch < 4; ++ch) {
                const uint64_t* yc = y_base + static_cast<size_t>(ch) * y_ch_words;
                for (int grp = 0; grp < num_grps_ch; ++grp, ++gg) {
                    const uint64_t* src = yc + (static_cast<size_t>(grp) * batch_size + b) * 5u;
                    const uint32_t s = static_cast<uint32_t>(src[0]);
                    if ((gg & 1) == 0) {
                        s_lo = s;
                    } else {
                        xrow[gg >> 1] = static_cast<uint64_t>(s_lo) | (static_cast<uint64_t>(s) << 32);
                    }
                }
            }
            uint64_t* qdst = xrow + s_words;
            for (int ch = 0; ch < 4; ++ch) {
                const uint64_t* yc = y_base + static_cast<size_t>(ch) * y_ch_words;
                for (int grp = 0; grp < num_grps_ch; ++grp) {
                    const uint64_t* src = yc + (static_cast<size_t>(grp) * batch_size + b) * 5u;
                    qdst[0] = src[1];
                    qdst[1] = src[2];
                    qdst[2] = src[3];
                    qdst[3] = src[4];
                    qdst += 4;
                }
            }
        }
    }

    bool launch_slot(
        int slot,
        const PackedMatrixPhy& meta,
        int batch_size,
        int act_mode,
        bool use_bias,
        bool out_q8
    ) {
        if (!ready_ || batch_size < 1 || batch_size > 4 || (slot != 0 && slot != 1)) return false;
        const int rows_per_ch = meta.d >> 2;
        const uint32_t bias_phy = (use_bias && meta.phy_bias != 0u) ? meta.phy_bias : bias_pool_phy_;
        const uint32_t hw_flags = (meta.weight_mode ? 1u : 0u) |
                                  (use_bias ? 2u : 0u) |
                                  (out_q8 ? 4u : 0u);
        const uint32_t y_base_phy = y_slot_phy(slot);
        const uint32_t y_ch_stride = out_q8
            ? (static_cast<uint32_t>(rows_per_ch >> 5) * static_cast<uint32_t>(batch_size) * 40u)
            : (static_cast<uint32_t>(rows_per_ch) * static_cast<uint32_t>(batch_size) * sizeof(float));

        while ((read_reg(REG_AP_CTRL) & 0x4u) == 0u) {}
        write_reg(REG_ISR, 1u);
        if (slot != last_x_slot_) {
            write_reg(REG_X_IN_LO, x_slot_phy(slot));
            last_x_slot_ = slot;
        }
        if (bias_phy != last_bias_phy_) {
            write_reg(REG_BIAS_IN_LO, bias_phy);
            last_bias_phy_ = bias_phy;
        }
        write_reg(REG_W0_LO, meta.phy_w[0]);
        write_reg(REG_W1_LO, meta.phy_w[1]);
        write_reg(REG_W2_LO, meta.phy_w[2]);
        write_reg(REG_W3_LO, meta.phy_w[3]);
        write_reg(REG_Y0_LO, y_base_phy);
        write_reg(REG_Y1_LO, y_base_phy + 1u * y_ch_stride);
        write_reg(REG_Y2_LO, y_base_phy + 2u * y_ch_stride);
        write_reg(REG_Y3_LO, y_base_phy + 3u * y_ch_stride);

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
        if (static_cast<int>(hw_flags) != last_flags_) {
            write_reg(REG_FLAGS, hw_flags);
            last_flags_ = static_cast<int>(hw_flags);
        }

        pending_out_bytes_[slot] = static_cast<int>(4u * y_ch_stride);
        asm volatile("dsb sy" ::: "memory");
        write_reg(REG_AP_CTRL, 1u);
        asm volatile("dsb sy" ::: "memory");
        return true;
    }

    bool launch_meta(const PackedMatrixPhy& meta, int batch_size, int act_mode) {
        return launch_slot(0, meta, batch_size, act_mode, false, false);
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

    void wait_argmax_batch(int* out_idx, int batch_size, bool* out_early = nullptr) {
        uint32_t ctrl = read_reg(REG_AP_CTRL);
        if (out_early) *out_early = (ctrl & 0x2u) != 0u;
        while ((ctrl & 0x2u) == 0u) ctrl = read_reg(REG_AP_CTRL);
        if (batch_size > 0) out_idx[0] = static_cast<int>(read_reg(REG_BEST_IDX0));
        if (batch_size > 1) out_idx[1] = static_cast<int>(read_reg(REG_BEST_IDX1));
        if (batch_size > 2) out_idx[2] = static_cast<int>(read_reg(REG_BEST_IDX2));
        if (batch_size > 3) out_idx[3] = static_cast<int>(read_reg(REG_BEST_IDX3));
    }

    const float* wait_slot(int slot, float* xout = nullptr, bool* out_early = nullptr) {
        uint32_t ctrl = read_reg(REG_AP_CTRL);
        if (out_early) *out_early = (ctrl & 0x2u) != 0u;
        while ((ctrl & 0x2u) == 0u) ctrl = read_reg(REG_AP_CTRL);
        const int out_bytes = pending_out_bytes_[slot];
        float* yp = y_slot_ptr(slot);
        cma_invalidate_cache(yp, y_slot_phy(slot), out_bytes);
        if (xout != nullptr) {
            std::memcpy(xout, yp, static_cast<size_t>(out_bytes));
        }
        return yp;
    }

    const uint64_t* wait_slot_u64(int slot, bool* out_early = nullptr) {
        uint32_t ctrl = read_reg(REG_AP_CTRL);
        if (out_early) *out_early = (ctrl & 0x2u) != 0u;
        while ((ctrl & 0x2u) == 0u) ctrl = read_reg(REG_AP_CTRL);
        const int out_bytes = pending_out_bytes_[slot];
        float* yp = y_slot_ptr(slot);
        cma_invalidate_cache(yp, y_slot_phy(slot), out_bytes);
        return reinterpret_cast<const uint64_t*>(yp);
    }

    const float* wait_done(float* xout = nullptr) {
        return wait_slot(0, xout);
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
    inline uint64_t* x_slot_ptr(int s) const { return x_buf_ + static_cast<size_t>(s) * 4096u; }
    inline uint32_t  x_slot_phy(int s) const { return x_phy_ + static_cast<uint32_t>(s) * 32768u; }
    inline float*    y_slot_ptr(int s) const { return y_buf_[s]; }
    inline uint32_t  y_slot_phy(int s) const { return y_phy_[s]; }
    inline void write_reg(uint32_t off, uint32_t val) { mmio_[off >> 2] = val; }
    inline uint32_t read_reg(uint32_t off) const { return mmio_[off >> 2]; }
    inline void write_addr64(uint32_t off_lo, uint32_t phy32) {
        write_reg(off_lo, phy32);
        write_reg(off_lo + 4, 0u);
    }

    volatile uint32_t* mmio_ = nullptr;
    uint64_t* x_buf_ = nullptr;
    float*    y_buf_[2] = {nullptr, nullptr};
    float*    bias_pool_ = nullptr;
    uint8_t*  w_pool_ = nullptr;
    uint32_t  x_phy_ = 0;
    uint32_t  y_phy_[2] = {0, 0};
    uint32_t  bias_pool_phy_ = 0;
    uint32_t  w_pool_phy_ = 0;
    size_t    x_buf_bytes_ = 0;
    size_t    y_slot_elems_ = 0;
    size_t    y_slot_bytes_ = 0;
    size_t    y_buf_bytes_ = 0;
    size_t    bias_pool_bytes_ = 0;
    size_t    bias_pool_used_ = 0;
    size_t    w_pool_bytes_ = 0;
    size_t    w_pool_used_ = 0;
    int       pending_out_bytes_[2] = {0, 0};
    int       last_n_ = -1;
    int       last_d_ = -1;
    int       last_batch_ = -1;
    int       last_act_ = -1;
    int       last_flags_ = -1;
    int       last_x_slot_ = -1;
    uint32_t  last_bias_phy_ = 0u;
    std::unordered_map<const int8_t*, PackedMatrixPhy> registry_;
    std::unordered_map<uint32_t, PackedMatrixPhy> handle_reg_;
#endif
    bool ready_ = false;
};

} // namespace pynq_llm
