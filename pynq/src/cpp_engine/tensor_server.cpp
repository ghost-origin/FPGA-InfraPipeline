#include <arpa/inet.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <sys/socket.h>
#include <sys/uio.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#ifdef __ARM_NEON
#include <arm_neon.h>
#endif

#include "compact_graph_engine.hpp"
#include "fpga_gemv_driver.hpp"
#include "gemv_backend.hpp"
#include "tensor_protocol.hpp"
#include "unimer_decoder_engine.hpp"

using namespace fpga_tensor;
using namespace pynq_llm;
using Clock = std::chrono::steady_clock;

#ifdef USE_PYNQ_FPGA_CMA
static UnimerDecoderEngine g_unimer;
#endif

static volatile bool g_running = true;
static int g_listen_fd = -1;
static void handle_sig(int) {
    g_running = false;
    if (g_listen_fd >= 0) ::close(g_listen_fd);
}

static bool recv_exact(int fd, void* buf, size_t n) {
    uint8_t* p = static_cast<uint8_t*>(buf);
    size_t got = 0;
    while (got < n) {
        ssize_t r = ::recv(fd, p + got, n - got, 0);
        if (r <= 0) return false;
        got += static_cast<size_t>(r);
    }
    return true;
}

static bool send_exact(int fd, const void* buf, size_t n) {
    const uint8_t* p = static_cast<const uint8_t*>(buf);
    size_t sent = 0;
    while (sent < n) {
        ssize_t s = ::send(fd, p + sent, n - sent, MSG_NOSIGNAL);
        if (s <= 0) return false;
        sent += static_cast<size_t>(s);
    }
    return true;
}

static bool send_exact_2(int fd, const void* a, size_t na, const void* b, size_t nb) {
    const uint8_t* pa = static_cast<const uint8_t*>(a);
    const uint8_t* pb = static_cast<const uint8_t*>(b);
    size_t ra = na, rb = nb;
    while (ra + rb > 0) {
        struct iovec iov[2];
        int cnt = 0;
        if (ra > 0) { iov[cnt].iov_base = const_cast<uint8_t*>(pa); iov[cnt].iov_len = ra; ++cnt; }
        if (rb > 0) { iov[cnt].iov_base = const_cast<uint8_t*>(pb); iov[cnt].iov_len = rb; ++cnt; }
        struct msghdr msg{};
        msg.msg_iov = iov;
        msg.msg_iovlen = static_cast<size_t>(cnt);
        ssize_t s = ::sendmsg(fd, &msg, MSG_NOSIGNAL);
        if (s <= 0) return false;
        size_t adv = static_cast<size_t>(s);
        if (adv >= ra) {
            adv -= ra; pa += ra; ra = 0;
            pb += adv; rb -= adv;
        } else {
            pa += adv; ra -= adv;
        }
    }
    return true;
}

static uint32_t us_since(Clock::time_point t0) {
    return static_cast<uint32_t>(
        std::chrono::duration_cast<std::chrono::microseconds>(Clock::now() - t0).count()
    );
}

struct RegisteredGraph {
    int in_f = 0;
    bool need_res = false;
    int max_dim = 0;
    int final_out_f = 0;
    std::vector<GraphOpDesc> ops;
};

static inline uint16_t f32_to_f16(float f) {
    uint32_t x;
    std::memcpy(&x, &f, 4);
    uint32_t sign = (x >> 16) & 0x8000u;
    int32_t exp = static_cast<int32_t>((x >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = x & 0x007FFFFFu;
    if (exp >= 31) {
        return static_cast<uint16_t>(sign | 0x7C00u | (mant ? 0x0200u : 0u));
    }
    if (exp <= 0) {
        if (exp < -10) return static_cast<uint16_t>(sign);
        mant = (mant | 0x00800000u) >> (1 - exp);
        return static_cast<uint16_t>(sign | ((mant + 0x00001000u) >> 13));
    }
    uint32_t half = (sign | (static_cast<uint32_t>(exp) << 10)) + ((mant + 0x00001000u) >> 13);
    if ((half & 0x7C00u) == 0x7C00u) return static_cast<uint16_t>(sign | 0x7BFFu);
    return static_cast<uint16_t>(half);
}

#ifdef __ARM_NEON
static inline uint16x4_t f32x4_to_f16x4(float32x4_t vf) {
    uint32x4_t x = vreinterpretq_u32_f32(vf);
    uint32x4_t sign = vshrq_n_u32(vandq_u32(x, vdupq_n_u32(0x80000000u)), 16);
    uint32x4_t absx = vandq_u32(x, vdupq_n_u32(0x7FFFFFFFu));
    uint32x4_t norm = vshrq_n_u32(
        vaddq_u32(vsubq_u32(absx, vdupq_n_u32(0x38000000u)), vdupq_n_u32(0x00001000u)),
        13
    );
    uint32x4_t lt_min = vcltq_u32(absx, vdupq_n_u32(0x38800000u));
    uint32x4_t ge_max = vcgeq_u32(absx, vdupq_n_u32(0x477FE000u));
    uint32x4_t is_nan = vcgtq_u32(absx, vdupq_n_u32(0x7F800000u));
    uint32x4_t mag = vbslq_u32(lt_min, vdupq_n_u32(0u), norm);
    mag = vbslq_u32(ge_max, vdupq_n_u32(0x7BFFu), mag);
    mag = vbslq_u32(is_nan, vdupq_n_u32(0x7E00u), mag);
    return vmovn_u32(vorrq_u32(sign, mag));
}
#endif

static void convert_f32_to_f16_fast(const float* src, uint16_t* dst, size_t n) {
#ifdef __ARM_NEON
    const size_t n4 = n & ~size_t(3);
    #pragma omp parallel for schedule(static) if(n >= 4096)
    for (size_t k = 0; k < n4; k += 4) {
        vst1_u16(dst + k, f32x4_to_f16x4(vld1q_f32(src + k)));
    }
    for (size_t k = n4; k < n; ++k) dst[k] = f32_to_f16(src[k]);
#else
    for (size_t k = 0; k < n; ++k) dst[k] = f32_to_f16(src[k]);
#endif
}

static inline float fast_expf_t(float x) {
    if (x < -20.0f) return 0.0f;
    if (x > 20.0f) return std::exp(x);
    float kf = std::floor(x * 1.44269504089f + 0.5f);
    int k = static_cast<int>(kf);
    float r = x - kf * 0.69314718056f;
    float poly = 1.0f + r * (1.0f + r * (0.5f + r * (0.16666667f + r * 0.04166667f)));
    uint32_t eb = static_cast<uint32_t>(k + 127) << 23;
    float p2;
    std::memcpy(&p2, &eb, 4);
    return poly * p2;
}

static inline float fast_gelu(float x) {
    constexpr float kSqrt2OverPi = 0.7978845608f;
    float inner = kSqrt2OverPi * (x + 0.044715f * x * x * x);
    float e2 = fast_expf_t(2.0f * inner);
    float th = (inner > 10.0f) ? 1.0f : ((inner < -10.0f) ? -1.0f : (e2 - 1.0f) / (e2 + 1.0f));
    return 0.5f * x * (1.0f + th);
}

static inline float fast_silu(float x) {
    return x / (1.0f + fast_expf_t(-x));
}

static void dequant_x_batch(const uint8_t* raw, int tile_b, int in_f, float* dst) {
    const int n_groups = in_f >> 5;
    const int s_words = (n_groups + 1) >> 1;
    const int w_words = in_f >> 3;
    const size_t stride_bytes = static_cast<size_t>(s_words + w_words) * 8;
    for (int b = 0; b < tile_b; ++b) {
        const uint8_t* row = raw + static_cast<size_t>(b) * stride_bytes;
        const float* sc = reinterpret_cast<const float*>(row);
        const int8_t* q = reinterpret_cast<const int8_t*>(row + static_cast<size_t>(s_words) * 8);
        float* out = dst + static_cast<size_t>(b) * in_f;
        for (int g = 0; g < n_groups; ++g) {
#ifdef __ARM_NEON
            float32x4_t vs = vdupq_n_f32(sc[g]);
            const int8_t* qg = q + (g << 5);
            float* og = out + (g << 5);
            for (int k = 0; k < 32; k += 8) {
                int16x8_t q16 = vmovl_s8(vld1_s8(qg + k));
                vst1q_f32(og + k, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(q16))), vs));
                vst1q_f32(og + k + 4, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(q16))), vs));
            }
#else
            float s = sc[g];
            for (int k = 0; k < 32; ++k) out[g * 32 + k] = q[g * 32 + k] * s;
#endif
        }
    }
}

static void untile_and_postprocess(
    const float* y_hw,
    int tile_b,
    const PackedMatrixPhy& meta,
    uint32_t act_mode,
    bool apply_bias,
    bool hw_did_bias_act,
    const float* residual_tile,
    float* dst_row_major
) {
    const int out_f = meta.d;
    if (hw_did_bias_act) {
        if (tile_b == 1) {
            if (!residual_tile) {
                std::memcpy(dst_row_major, y_hw, static_cast<size_t>(out_f) * sizeof(float));
            } else {
                for (int r = 0; r < out_f; ++r) dst_row_major[r] = y_hw[r] + residual_tile[r];
            }
            return;
        }
#ifdef __ARM_NEON
        if (tile_b == 4) {
            const int vec_end = out_f & ~3;
            #pragma omp parallel for schedule(static) if(out_f >= 2048)
            for (int r = 0; r < vec_end; r += 4) {
                float32x4x4_t v = vld4q_f32(y_hw + static_cast<size_t>(r) * 4);
                for (int b = 0; b < 4; ++b) {
                    float* dst = dst_row_major + static_cast<size_t>(b) * out_f + r;
                    float32x4_t vb = v.val[b];
                    if (residual_tile) {
                        vb = vaddq_f32(vb, vld1q_f32(residual_tile + static_cast<size_t>(b) * out_f + r));
                    }
                    vst1q_f32(dst, vb);
                }
            }
            for (int r = vec_end; r < out_f; ++r) {
                const float* src = y_hw + static_cast<size_t>(r) * 4;
                for (int b = 0; b < 4; ++b) {
                    float val = src[b];
                    if (residual_tile) val += residual_tile[static_cast<size_t>(b) * out_f + r];
                    dst_row_major[static_cast<size_t>(b) * out_f + r] = val;
                }
            }
            return;
        }
#endif
        #pragma omp parallel for schedule(static) if(out_f >= 2048)
        for (int r = 0; r < out_f; ++r) {
            const float* src = y_hw + static_cast<size_t>(r) * tile_b;
            for (int b = 0; b < tile_b; ++b) {
                float val = src[b];
                if (residual_tile) val += residual_tile[static_cast<size_t>(b) * out_f + r];
                dst_row_major[static_cast<size_t>(b) * out_f + r] = val;
            }
        }
        return;
    }

    const bool use_b = apply_bias && meta.has_bias;
    const float* bptr = use_b ? meta.bias.data() : nullptr;
    if (tile_b == 1) {
        #pragma omp parallel for schedule(static) if(out_f >= 1024)
        for (int r = 0; r < out_f; ++r) {
            float v = y_hw[r] + (use_b ? bptr[r] : 0.0f);
            if (act_mode == ACT_RELU && v < 0.0f) v = 0.0f;
            else if (act_mode == ACT_GELU) v = fast_gelu(v);
            else if (act_mode == ACT_SILU) v = fast_silu(v);
            if (residual_tile) v += residual_tile[r];
            dst_row_major[r] = v;
        }
        return;
    }
    #pragma omp parallel for schedule(static) if(out_f >= 1024)
    for (int r = 0; r < out_f; ++r) {
        const float bv = use_b ? bptr[r] : 0.0f;
        const float* src = y_hw + static_cast<size_t>(r) * tile_b;
        for (int b = 0; b < tile_b; ++b) {
            float v = src[b] + bv;
            if (act_mode == ACT_RELU && v < 0.0f) v = 0.0f;
            else if (act_mode == ACT_GELU) v = fast_gelu(v);
            else if (act_mode == ACT_SILU) v = fast_silu(v);
            if (residual_tile) v += residual_tile[static_cast<size_t>(b) * out_f + r];
            dst_row_major[static_cast<size_t>(b) * out_f + r] = v;
        }
    }
}

static void untile_and_postprocess_f16(
    const float* y_hw,
    int tile_b,
    const PackedMatrixPhy& meta,
    uint32_t act_mode,
    bool apply_bias,
    bool hw_did_bias_act,
    const float* residual_tile,
    uint16_t* dst_row_major
) {
    const int out_f = meta.d;
    if (hw_did_bias_act) {
        if (tile_b == 1) {
#ifdef __ARM_NEON
            const int vec_end = out_f & ~3;
            #pragma omp parallel for schedule(static) if(out_f >= 2048)
            for (int r = 0; r < vec_end; r += 4) {
                float32x4_t v = vld1q_f32(y_hw + r);
                if (residual_tile) v = vaddq_f32(v, vld1q_f32(residual_tile + r));
                vst1_u16(dst_row_major + r, f32x4_to_f16x4(v));
            }
            for (int r = vec_end; r < out_f; ++r) {
                dst_row_major[r] = f32_to_f16(y_hw[r] + (residual_tile ? residual_tile[r] : 0.0f));
            }
            return;
#endif
        }
#ifdef __ARM_NEON
        if (tile_b == 4) {
            const int vec_end = out_f & ~3;
            #pragma omp parallel for schedule(static) if(out_f >= 2048)
            for (int r = 0; r < vec_end; r += 4) {
                float32x4x4_t v = vld4q_f32(y_hw + static_cast<size_t>(r) * 4);
                for (int b = 0; b < 4; ++b) {
                    float32x4_t vb = v.val[b];
                    if (residual_tile) {
                        vb = vaddq_f32(vb, vld1q_f32(residual_tile + static_cast<size_t>(b) * out_f + r));
                    }
                    vst1_u16(dst_row_major + static_cast<size_t>(b) * out_f + r, f32x4_to_f16x4(vb));
                }
            }
            for (int r = vec_end; r < out_f; ++r) {
                const float* src = y_hw + static_cast<size_t>(r) * 4;
                for (int b = 0; b < 4; ++b) {
                    float val = src[b] + (residual_tile ? residual_tile[static_cast<size_t>(b) * out_f + r] : 0.0f);
                    dst_row_major[static_cast<size_t>(b) * out_f + r] = f32_to_f16(val);
                }
            }
            return;
        }
#endif
        for (int r = 0; r < out_f; ++r) {
            const float* src = y_hw + static_cast<size_t>(r) * tile_b;
            for (int b = 0; b < tile_b; ++b) {
                float val = src[b] + (residual_tile ? residual_tile[static_cast<size_t>(b) * out_f + r] : 0.0f);
                dst_row_major[static_cast<size_t>(b) * out_f + r] = f32_to_f16(val);
            }
        }
        return;
    }
    const bool use_b = apply_bias && meta.has_bias;
    const float* bptr = use_b ? meta.bias.data() : nullptr;
    for (int r = 0; r < out_f; ++r) {
        const float bv = use_b ? bptr[r] : 0.0f;
        const float* src = y_hw + static_cast<size_t>(r) * tile_b;
        for (int b = 0; b < tile_b; ++b) {
            float v = src[b] + bv;
            if (act_mode == ACT_RELU && v < 0.0f) v = 0.0f;
            else if (act_mode == ACT_GELU) v = fast_gelu(v);
            else if (act_mode == ACT_SILU) v = fast_silu(v);
            if (residual_tile) v += residual_tile[static_cast<size_t>(b) * out_f + r];
            dst_row_major[static_cast<size_t>(b) * out_f + r] = f32_to_f16(v);
        }
    }
}

#ifdef USE_PYNQ_FPGA_CMA
static bool send_exec_output(
    int cfd,
    Clock::time_point t0,
    bool rx_fp16,
    std::vector<uint8_t>& out_buf,
    std::vector<uint16_t>& fp16_buf,
    uint32_t req_id = 0u,
    bool already_fp16 = false
) {
    if (rx_fp16) {
        if (!already_fp16) {
            const size_t n_elems = out_buf.size() / sizeof(float);
            const float* src_f = reinterpret_cast<const float*>(out_buf.data());
            fp16_buf.resize(n_elems);
            convert_f32_to_f16_fast(src_f, fp16_buf.data(), n_elems);
        }
        const uint32_t send_bytes = static_cast<uint32_t>(fp16_buf.size() * sizeof(uint16_t));
        ExecResp resp{STATUS_OK, us_since(t0), send_bytes, req_id};
        return send_exact_2(cfd, &resp, sizeof(resp), fp16_buf.data(), send_bytes);
    }
    ExecResp resp{STATUS_OK, us_since(t0), static_cast<uint32_t>(out_buf.size()), req_id};
    return send_exact_2(cfd, &resp, sizeof(resp), out_buf.data(), out_buf.size());
}

class StreamTileReceiver {
public:
    StreamTileReceiver() : th_(&StreamTileReceiver::loop, this) {}
    ~StreamTileReceiver() {
        { std::lock_guard<std::mutex> lk(mu_); stop_ = true; }
        cv_.notify_all();
        if (th_.joinable()) th_.join();
    }

    void start(int fd, uint8_t* buf, size_t row_bytes, int start_row, int total_rows) {
        ready_rows_.store(start_row, std::memory_order_release);
        {
            std::lock_guard<std::mutex> lk(mu_);
            fd_ = fd; buf_ = buf; row_bytes_ = row_bytes;
            start_row_ = start_row; total_rows_ = total_rows;
            ok_ = true; active_ = true;
        }
        cv_.notify_all();
    }

    bool wait_rows(int needed) {
        if (ready_rows_.load(std::memory_order_acquire) >= needed) return true;
        std::unique_lock<std::mutex> lk(mu_);
        cv_.wait(lk, [&]() {
            return ready_rows_.load(std::memory_order_acquire) >= needed || !active_;
        });
        return ok_ && (ready_rows_.load(std::memory_order_acquire) >= needed);
    }

    bool finish() {
        std::unique_lock<std::mutex> lk(mu_);
        cv_.wait(lk, [&]() { return !active_; });
        return ok_;
    }

private:
    void loop() {
        while (true) {
            int fd = -1, start_r = 0, total_r = 0;
            uint8_t* buf = nullptr;
            size_t rb = 0;
            {
                std::unique_lock<std::mutex> lk(mu_);
                cv_.wait(lk, [&]() { return active_ || stop_; });
                if (stop_) return;
                fd = fd_; buf = buf_; rb = row_bytes_;
                start_r = start_row_;
                total_r = total_rows_;
            }
            bool ok = true;
            for (int r = start_r; r < total_r; r += 4) {
                int tb = std::min(4, total_r - r);
                if (!recv_exact(fd, buf + static_cast<size_t>(r) * rb, static_cast<size_t>(tb) * rb)) {
                    ok = false; break;
                }
                ready_rows_.store(r + tb, std::memory_order_release);
                std::lock_guard<std::mutex> lk(mu_);
                cv_.notify_all();
            }
            { std::lock_guard<std::mutex> lk(mu_); ok_ = ok; active_ = false; }
            cv_.notify_all();
        }
    }

    std::mutex mu_;
    std::condition_variable cv_;
    std::thread th_;
    bool stop_ = false;
    bool active_ = false;
    bool ok_ = true;
    int fd_ = -1;
    uint8_t* buf_ = nullptr;
    size_t row_bytes_ = 0;
    int start_row_ = 0;
    int total_rows_ = 0;
    std::atomic<int> ready_rows_{0};
};

static bool run_graph_tiles(
    FpgaGemvDriver& drv,
    const std::vector<GraphOpDesc>& ops,
    int in_f,
    int final_out_f,
    bool need_res,
    int max_dim,
    const uint8_t* x_all,
    int batch_size,
    float* final_dst,
    uint16_t* final_dst_f16,
    StreamTileReceiver* rx_stream,
    std::vector<float>& cur_f32,
    std::vector<float>& next_f32,
    std::vector<float> res_f32[2],
    std::vector<int8_t>& q_tmp,
    std::vector<float>& s_tmp
) {
    const size_t num_ops = ops.size();
    const size_t x_row_bytes = FpgaGemvDriver::packed_row_bytes(in_f);
    cur_f32.resize(static_cast<size_t>(4) * max_dim);
    next_f32.resize(static_cast<size_t>(4) * max_dim);
    if (need_res) {
        res_f32[0].resize(static_cast<size_t>(4) * in_f);
        res_f32[1].resize(static_cast<size_t>(4) * in_f);
    }
    q_tmp.resize(max_dim);
    s_tmp.resize(max_dim / 32);
    int prev_slot = -1, prev_b0 = 0, prev_tb = 0;
    const PackedMatrixPhy* prev_meta = nullptr;
    bool prev_did = false, prev_apply_b = false, prev_res = false;
    uint32_t prev_act = 0;
    for (int b0 = 0, ti = 0; b0 < batch_size; b0 += 4, ++ti) {
        const int slot = ti & 1;
        const int tb = std::min(4, batch_size - b0);
        if (rx_stream && !rx_stream->wait_rows(b0 + tb)) {
            if (prev_slot >= 0) drv.wait_slot(prev_slot, nullptr);
            return false;
        }
        const uint8_t* x_tile = x_all + static_cast<size_t>(b0) * x_row_bytes;
        bool prev_out_q8 = false;
        for (size_t i = 0; i < num_ops; ++i) {
            const auto& op = ops[i];
            const PackedMatrixPhy* m = drv.get_handle(op.handle_id);
            const bool apply_b = (op.apply_bias != 0);
            const bool hw_use_bias = apply_b && m->has_bias && m->phy_bias != 0u && m->d <= 5120;
            const uint32_t hw_act = (op.act_mode == ACT_ARGMAX)
                ? ACT_ARGMAX
                : ((apply_b && m->has_bias && !hw_use_bias) ? ACT_LINEAR : op.act_mode);
            const bool hw_did = (hw_act == op.act_mode) && (!apply_b || !m->has_bias || hw_use_bias);
            const PackedMatrixPhy* m_next = (i + 1 < num_ops) ? drv.get_handle(ops[i + 1].handle_id) : nullptr;
            const bool use_out_q8 = (i + 1 < num_ops) && hw_did && (op.residual_add == 0) &&
                                    (op.act_mode != ACT_ARGMAX) && (m->d <= 5120) &&
                                    ((m->d % 128) == 0) && (m_next->n == m->d);
            if (i == 0) {
                drv.stage_raw_x_slot(slot, x_tile, static_cast<size_t>(tb) * x_row_bytes);
                const float* prev_y = (prev_slot >= 0) ? drv.wait_slot(prev_slot, nullptr) : nullptr;
                drv.launch_slot(slot, *m, tb, static_cast<int>(hw_act), hw_use_bias, use_out_q8);
                if (prev_y != nullptr) {
                    const float* rptr = prev_res ? res_f32[prev_slot].data() : nullptr;
                    if (final_dst_f16) {
                        untile_and_postprocess_f16(prev_y, prev_tb, *prev_meta, prev_act, prev_apply_b,
                                                   prev_did, rptr, final_dst_f16 + static_cast<size_t>(prev_b0) * final_out_f);
                    } else {
                        untile_and_postprocess(prev_y, prev_tb, *prev_meta, prev_act, prev_apply_b,
                                               prev_did, rptr, final_dst + static_cast<size_t>(prev_b0) * final_out_f);
                    }
                }
                if (need_res) dequant_x_batch(x_tile, tb, in_f, res_f32[slot].data());
            } else {
                if (!prev_out_q8) {
                    for (int b = 0; b < tb; ++b) {
                        quantize_vec_q8(cur_f32.data() + static_cast<size_t>(b) * m->n,
                                        m->n, q_tmp.data(), s_tmp.data());
                        drv.stage_input_x_slot(slot, q_tmp.data(), s_tmp.data(), m->n, b);
                    }
                }
                drv.launch_slot(slot, *m, tb, static_cast<int>(hw_act), hw_use_bias, use_out_q8);
            }
            if (i + 1 < num_ops) {
                if (use_out_q8) {
                    drv.wait_slot_u64(slot);
                    drv.stage_q8_output_to_x_slot(slot, slot, m->d, tb);
                    prev_out_q8 = true;
                } else {
                    const float* y_hw = drv.wait_slot(slot, nullptr);
                    const float* rptr = (op.residual_add == 1 && m->d == in_f) ? res_f32[slot].data() : nullptr;
                    untile_and_postprocess(y_hw, tb, *m, op.act_mode, apply_b, hw_did, rptr, next_f32.data());
                    std::swap(cur_f32, next_f32);
                    prev_out_q8 = false;
                }
            } else {
                prev_slot = slot; prev_b0 = b0; prev_tb = tb; prev_meta = m;
                prev_did = hw_did; prev_apply_b = apply_b; prev_act = op.act_mode;
                prev_res = (op.residual_add == 1 && m->d == in_f);
            }
        }
    }
    if (prev_slot >= 0) {
        const float* prev_y = drv.wait_slot(prev_slot, nullptr);
        const float* rptr = prev_res ? res_f32[prev_slot].data() : nullptr;
        if (final_dst_f16) {
            untile_and_postprocess_f16(prev_y, prev_tb, *prev_meta, prev_act, prev_apply_b,
                                       prev_did, rptr, final_dst_f16 + static_cast<size_t>(prev_b0) * final_out_f);
        } else {
            untile_and_postprocess(prev_y, prev_tb, *prev_meta, prev_act, prev_apply_b,
                                   prev_did, rptr, final_dst + static_cast<size_t>(prev_b0) * final_out_f);
        }
    }
    return true;
}
#endif

static void handle_client(int cfd) {
    int one = 1;
    setsockopt(cfd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));

#ifdef USE_PYNQ_FPGA_CMA
    auto& drv = FpgaGemvDriver::instance();
#endif
    std::vector<uint8_t> rx_buf;
    std::vector<uint8_t> out_buf;
    std::vector<uint16_t> fp16_buf;
    std::vector<float> cur_f32;
    std::vector<float> next_f32;
    std::vector<float> res_f32[2];
    std::vector<int8_t> q_tmp;
    std::vector<float> s_tmp;
    std::vector<GraphOpDesc> ops_buf;
    std::vector<CompactOpDesc> cops_buf;
    std::vector<float> x_f32_tmp;
    std::unordered_map<uint32_t, RegisteredGraph> graph_reg_;
    CompactGraphEngine compact_eng;
#ifdef USE_PYNQ_FPGA_CMA
    StreamTileReceiver stream_rx;
#endif

    while (g_running) {
        TensorReqHeader hdr{};
        if (!recv_exact(cfd, &hdr, sizeof(hdr))) return;
        if (hdr.magic != TENSOR_MAGIC) {
            StatusResp resp{STATUS_ERR_BAD_MAGIC, 0, 0, 0};
            send_exact(cfd, &resp, sizeof(resp));
            return;
        }

#ifdef USE_PYNQ_FPGA_CMA
        if (hdr.cmd == TCMD_PING) {
            PingResp resp{
                STATUS_OK,
                6u,
                4u,
                static_cast<uint32_t>(drv.handle_count()),
                static_cast<uint32_t>(drv.cma_total_bytes() / 1024),
                static_cast<uint32_t>(drv.cma_used_bytes() / 1024)
            };
            if (!send_exact(cfd, &resp, sizeof(resp))) return;
            continue;
        }

        if (hdr.cmd == TCMD_QUERY_CAPS) {
            const size_t cma_free = (drv.cma_total_bytes() > drv.cma_used_bytes())
                ? (drv.cma_total_bytes() - drv.cma_used_bytes()) : 0u;
            CapsResp resp{
                STATUS_OK,
                6u,
                4u,
                TCAP_W4_COMPACT | TCAP_NEON_FP16 | TCAP_OUT_Q8_CHAIN | TCAP_STREAM_RECV,
                static_cast<uint32_t>(cma_free / 1024),
                static_cast<uint32_t>(drv.bias_pool_free_bytes() / 1024)
            };
            if (!send_exact(cfd, &resp, sizeof(resp))) return;
            continue;
        }

        if (hdr.cmd == TCMD_RESET_POOL) {
            auto t0 = Clock::now();
            drv.reset_pool();
            g_unimer.loaded = false;
            graph_reg_.clear();
            compact_eng.clear();
            StatusResp resp{
                STATUS_OK,
                static_cast<uint32_t>(drv.cma_used_bytes() / 1024),
                static_cast<uint32_t>(drv.handle_count()),
                us_since(t0)
            };
            if (!send_exact(cfd, &resp, sizeof(resp))) return;
            continue;
        }

        if (hdr.cmd == TCMD_LOAD_WEIGHT) {
            auto t0 = Clock::now();
            uint32_t handle_id = hdr.arg0;
            int in_f = static_cast<int>(hdr.arg1);
            int out_f = static_cast<int>(hdr.arg2);
            bool has_bias = (hdr.arg3 & TFLAG_HAS_BIAS) != 0;
            bool w4_mode = (hdr.arg3 & TFLAG_WEIGHT_W4) != 0;
            if (in_f <= 0 || out_f <= 0 || in_f > 5120 || (in_f % 32 != 0) || (out_f % 8 != 0)) {
                StatusResp resp{STATUS_ERR_BAD_SHAPE, 0, 0, 0};
                send_exact(cfd, &resp, sizeof(resp));
                return;
            }
            size_t w_bytes = FpgaGemvDriver::packed_matrix_bytes_mode(in_f, out_f, w4_mode);
            size_t b_bytes = has_bias ? static_cast<size_t>(out_f) * sizeof(float) : 0;
            rx_buf.resize(w_bytes + b_bytes);
            if (!recv_exact(cfd, rx_buf.data(), w_bytes + b_bytes)) return;
            const float* bias_ptr = has_bias ? reinterpret_cast<const float*>(rx_buf.data() + w_bytes) : nullptr;
            bool ok = drv.load_packed_handle(handle_id, in_f, out_f, rx_buf.data(), bias_ptr, w4_mode);
            StatusResp resp{
                ok ? STATUS_OK : STATUS_ERR_OOM,
                static_cast<uint32_t>(drv.cma_used_bytes() / 1024),
                static_cast<uint32_t>(drv.handle_count()),
                us_since(t0)
            };
            if (!send_exact(cfd, &resp, sizeof(resp))) return;
            continue;
        }

        if (hdr.cmd == TCMD_EXEC_LINEAR) {
            uint32_t handle_id = hdr.arg0;
            int batch_size = static_cast<int>(hdr.arg1);
            uint32_t act_mode = hdr.arg2;
            bool apply_bias = (hdr.arg3 & 1u) != 0;
            bool rx_fp16 = (hdr.arg3 & TFLAG_RX_FP16) != 0;
            uint32_t req_id = hdr.arg3 >> 16;
            const PackedMatrixPhy* meta = drv.get_handle(handle_id);
            if (!meta) {
                ExecResp resp{STATUS_ERR_BAD_HANDLE, 0, 0, req_id};
                send_exact(cfd, &resp, sizeof(resp));
                return;
            }
            size_t x_row_bytes = FpgaGemvDriver::packed_row_bytes(meta->n);
            size_t x_total_bytes = static_cast<size_t>(batch_size) * x_row_bytes;
            rx_buf.resize(x_total_bytes);
            const bool use_stream = (batch_size > 4 && x_total_bytes >= 16384u && act_mode != ACT_ARGMAX);
            if (use_stream) {
                if (!recv_exact(cfd, rx_buf.data(), 4u * x_row_bytes)) return;
                stream_rx.start(cfd, rx_buf.data(), x_row_bytes, 4, batch_size);
            } else {
                if (!recv_exact(cfd, rx_buf.data(), x_total_bytes)) return;
            }

            auto t0 = Clock::now();
            const bool hw_use_bias = apply_bias && meta->has_bias && meta->phy_bias != 0u && meta->d <= 5120;
            const uint32_t hw_act = (act_mode == ACT_ARGMAX)
                ? ACT_ARGMAX
                : ((apply_bias && meta->has_bias && !hw_use_bias) ? ACT_LINEAR : act_mode);
            const bool hw_did = (hw_act == act_mode) && (!apply_bias || !meta->has_bias || hw_use_bias);
            bool direct_f16 = false;
            if (act_mode == ACT_ARGMAX) {
                out_buf.resize(static_cast<size_t>(batch_size) * sizeof(int32_t));
                int32_t* idx_out = reinterpret_cast<int32_t*>(out_buf.data());
                for (int b0 = 0; b0 < batch_size; b0 += 4) {
                    int tb = std::min(4, batch_size - b0);
                    drv.stage_raw_x_slot(0, rx_buf.data() + static_cast<size_t>(b0) * x_row_bytes,
                                         static_cast<size_t>(tb) * x_row_bytes);
                    drv.launch_slot(0, *meta, tb, ACT_ARGMAX, hw_use_bias, false);
                    drv.wait_argmax_batch(idx_out + b0, tb);
                }
            } else {
                direct_f16 = rx_fp16;
                float* f_out = nullptr;
                uint16_t* h_out = nullptr;
                if (direct_f16) {
                    fp16_buf.resize(static_cast<size_t>(batch_size) * meta->d);
                    h_out = fp16_buf.data();
                } else {
                    out_buf.resize(static_cast<size_t>(batch_size) * meta->d * sizeof(float));
                    f_out = reinterpret_cast<float*>(out_buf.data());
                }
                int prev_slot = -1, prev_b0 = 0, prev_tb = 0;
                for (int b0 = 0, ti = 0; b0 < batch_size; b0 += 4, ++ti) {
                    int slot = ti & 1;
                    int tb = std::min(4, batch_size - b0);
                    if (use_stream && !stream_rx.wait_rows(b0 + tb)) {
                        if (prev_slot >= 0) drv.wait_slot(prev_slot, nullptr);
                        stream_rx.finish();
                        return;
                    }
                    drv.stage_raw_x_slot(slot, rx_buf.data() + static_cast<size_t>(b0) * x_row_bytes,
                                         static_cast<size_t>(tb) * x_row_bytes);
                    const float* prev_y = (prev_slot >= 0) ? drv.wait_slot(prev_slot, nullptr) : nullptr;
                    drv.launch_slot(slot, *meta, tb, static_cast<int>(hw_act), hw_use_bias, false);
                    if (prev_y != nullptr) {
                        if (direct_f16) {
                            untile_and_postprocess_f16(prev_y, prev_tb, *meta, act_mode, apply_bias, hw_did,
                                                       nullptr, h_out + static_cast<size_t>(prev_b0) * meta->d);
                        } else {
                            untile_and_postprocess(prev_y, prev_tb, *meta, act_mode, apply_bias, hw_did,
                                                   nullptr, f_out + static_cast<size_t>(prev_b0) * meta->d);
                        }
                    }
                    prev_slot = slot; prev_b0 = b0; prev_tb = tb;
                }
                if (prev_slot >= 0) {
                    const float* prev_y = drv.wait_slot(prev_slot, nullptr);
                    if (direct_f16) {
                        untile_and_postprocess_f16(prev_y, prev_tb, *meta, act_mode, apply_bias, hw_did,
                                                   nullptr, h_out + static_cast<size_t>(prev_b0) * meta->d);
                    } else {
                        untile_and_postprocess(prev_y, prev_tb, *meta, act_mode, apply_bias, hw_did,
                                               nullptr, f_out + static_cast<size_t>(prev_b0) * meta->d);
                    }
                }
                if (use_stream && !stream_rx.finish()) return;
            }
            if (!send_exec_output(cfd, t0, rx_fp16 && act_mode != ACT_ARGMAX, out_buf, fp16_buf, req_id, direct_f16)) return;
            continue;
        }

        if (hdr.cmd == TCMD_EXEC_GRAPH) {
            int batch_size = static_cast<int>(hdr.arg0);
            uint32_t num_ops = hdr.arg1;
            int in_f = static_cast<int>(hdr.arg2);
            bool rx_fp16 = (hdr.arg3 & TFLAG_RX_FP16) != 0;
            uint32_t req_id = hdr.arg3 >> 16;
            if (batch_size <= 0 || num_ops == 0 || in_f <= 0 || (in_f % 32 != 0)) {
                ExecResp resp{STATUS_ERR_BAD_SHAPE, 0, 0, req_id};
                send_exact(cfd, &resp, sizeof(resp));
                return;
            }
            ops_buf.resize(num_ops);
            if (!recv_exact(cfd, ops_buf.data(), static_cast<size_t>(num_ops) * sizeof(GraphOpDesc))) return;
            size_t x_row_bytes = FpgaGemvDriver::packed_row_bytes(in_f);
            size_t x_total_bytes = static_cast<size_t>(batch_size) * x_row_bytes;
            rx_buf.resize(x_total_bytes);
            bool need_res = false;
            int max_dim = in_f, final_out_f = 0;
            for (uint32_t i = 0; i < num_ops; ++i) {
                const PackedMatrixPhy* m = drv.get_handle(ops_buf[i].handle_id);
                if (!m) {
                    ExecResp resp{STATUS_ERR_BAD_HANDLE, 0, 0, req_id};
                    send_exact(cfd, &resp, sizeof(resp));
                    return;
                }
                if (ops_buf[i].residual_add == 1) need_res = true;
                max_dim = std::max(max_dim, std::max(m->n, m->d));
                if (i + 1 == num_ops) final_out_f = m->d;
            }
            const bool use_stream = (batch_size > 4 && x_total_bytes >= 16384u);
            if (use_stream) {
                if (!recv_exact(cfd, rx_buf.data(), 4u * x_row_bytes)) return;
                stream_rx.start(cfd, rx_buf.data(), x_row_bytes, 4, batch_size);
            } else {
                if (!recv_exact(cfd, rx_buf.data(), x_total_bytes)) return;
            }
            auto t0 = Clock::now();
            float* f_dst = nullptr;
            uint16_t* h_dst = nullptr;
            if (rx_fp16) {
                fp16_buf.resize(static_cast<size_t>(batch_size) * final_out_f);
                h_dst = fp16_buf.data();
            } else {
                out_buf.resize(static_cast<size_t>(batch_size) * final_out_f * sizeof(float));
                f_dst = reinterpret_cast<float*>(out_buf.data());
            }
            bool ok = run_graph_tiles(drv, ops_buf, in_f, final_out_f, need_res, max_dim, rx_buf.data(),
                                      batch_size, f_dst, h_dst, use_stream ? &stream_rx : nullptr,
                                      cur_f32, next_f32, res_f32, q_tmp, s_tmp);
            if (use_stream && !stream_rx.finish()) return;
            if (!ok) return;
            if (!send_exec_output(cfd, t0, rx_fp16, out_buf, fp16_buf, req_id, rx_fp16)) return;
            continue;
        }
        if (hdr.cmd == TCMD_REGISTER_GRAPH) {
            auto t0 = Clock::now();
            uint32_t gid = hdr.arg0, num_ops = hdr.arg1;
            int in_f = static_cast<int>(hdr.arg2);
            if (gid == 0 || num_ops == 0 || in_f <= 0 || (in_f % 32 != 0)) {
                StatusResp resp{STATUS_ERR_BAD_SHAPE, 0, 0, 0};
                send_exact(cfd, &resp, sizeof(resp));
                return;
            }
            RegisteredGraph rg{};
            rg.in_f = in_f;
            rg.max_dim = in_f;
            rg.ops.resize(num_ops);
            if (!recv_exact(cfd, rg.ops.data(), static_cast<size_t>(num_ops) * sizeof(GraphOpDesc))) return;
            for (uint32_t i = 0; i < num_ops; ++i) {
                const PackedMatrixPhy* m = drv.get_handle(rg.ops[i].handle_id);
                if (!m) {
                    StatusResp resp{STATUS_ERR_BAD_HANDLE, 0, 0, 0};
                    send_exact(cfd, &resp, sizeof(resp));
                    return;
                }
                if (rg.ops[i].residual_add == 1) rg.need_res = true;
                rg.max_dim = std::max(rg.max_dim, std::max(m->n, m->d));
                if (i + 1 == num_ops) rg.final_out_f = m->d;
            }
            graph_reg_[gid] = std::move(rg);
            StatusResp resp{STATUS_OK, static_cast<uint32_t>(drv.cma_used_bytes() / 1024),
                            static_cast<uint32_t>(drv.handle_count()), us_since(t0)};
            if (!send_exact(cfd, &resp, sizeof(resp))) return;
            continue;
        }

        if (hdr.cmd == TCMD_EXEC_REG_GRAPH) {
            uint32_t gid = hdr.arg0;
            int batch_size = static_cast<int>(hdr.arg1);
            bool rx_fp16 = (hdr.arg3 & TFLAG_RX_FP16) != 0;
            uint32_t req_id = hdr.arg3 >> 16;
            auto it = graph_reg_.find(gid);
            if (it == graph_reg_.end() || batch_size <= 0) {
                ExecResp resp{STATUS_ERR_BAD_HANDLE, 0, 0, req_id};
                send_exact(cfd, &resp, sizeof(resp));
                return;
            }
            const RegisteredGraph& rg = it->second;
            size_t x_row_bytes = FpgaGemvDriver::packed_row_bytes(rg.in_f);
            size_t x_total_bytes = static_cast<size_t>(batch_size) * x_row_bytes;
            rx_buf.resize(x_total_bytes);
            const bool use_stream = (batch_size > 4 && x_total_bytes >= 16384u);
            if (use_stream) {
                if (!recv_exact(cfd, rx_buf.data(), 4u * x_row_bytes)) return;
                stream_rx.start(cfd, rx_buf.data(), x_row_bytes, 4, batch_size);
            } else {
                if (!recv_exact(cfd, rx_buf.data(), x_total_bytes)) return;
            }
            auto t0 = Clock::now();
            float* f_dst = nullptr;
            uint16_t* h_dst = nullptr;
            if (rx_fp16) {
                fp16_buf.resize(static_cast<size_t>(batch_size) * rg.final_out_f);
                h_dst = fp16_buf.data();
            } else {
                out_buf.resize(static_cast<size_t>(batch_size) * rg.final_out_f * sizeof(float));
                f_dst = reinterpret_cast<float*>(out_buf.data());
            }
            bool ok = run_graph_tiles(drv, rg.ops, rg.in_f, rg.final_out_f, rg.need_res, rg.max_dim,
                                      rx_buf.data(), batch_size, f_dst, h_dst,
                                      use_stream ? &stream_rx : nullptr,
                                      cur_f32, next_f32, res_f32, q_tmp, s_tmp);
            if (use_stream && !stream_rx.finish()) return;
            if (!ok) return;
            if (!send_exec_output(cfd, t0, rx_fp16, out_buf, fp16_buf, req_id, rx_fp16)) return;
            continue;
        }

        if (hdr.cmd == TCMD_LOAD_COMPACT_W) {
            auto t0 = Clock::now();
            uint32_t handle_id = hdr.arg0;
            int in_f = static_cast<int>(hdr.arg1);
            int out_f = static_cast<int>(hdr.arg2);
            bool has_bias = (hdr.arg3 & TFLAG_HAS_BIAS) != 0;
            bool w4_mode = (hdr.arg3 & TFLAG_WEIGHT_W4) != 0;
            if (handle_id == 0 || in_f <= 0 || out_f <= 0 || in_f > 4096 || out_f > 4096) {
                StatusResp resp{STATUS_ERR_BAD_SHAPE, 0, 0, 0};
                send_exact(cfd, &resp, sizeof(resp));
                return;
            }
            const int pad_in = ((in_f + 15) / 16) * 16;
            const size_t n_groups = static_cast<size_t>(pad_in >> 4);
            const size_t s_bytes = static_cast<size_t>(out_f) * n_groups * sizeof(float);
            const size_t q_bytes = static_cast<size_t>(out_f) * static_cast<size_t>(pad_in);
            const size_t b_bytes = has_bias ? static_cast<size_t>(out_f) * sizeof(float) : 0;
            rx_buf.resize(s_bytes + q_bytes + b_bytes);
            if (!recv_exact(cfd, rx_buf.data(), rx_buf.size())) return;
            compact_eng.load_weight(handle_id, in_f, out_f, has_bias, rx_buf.data(), &drv, w4_mode);
            StatusResp resp{STATUS_OK, static_cast<uint32_t>(drv.cma_used_bytes() / 1024),
                            static_cast<uint32_t>(compact_eng.weight_count()), us_since(t0)};
            if (!send_exact(cfd, &resp, sizeof(resp))) return;
            continue;
        }

        if (hdr.cmd == TCMD_LOAD_LAYERNORM) {
            auto t0 = Clock::now();
            uint32_t handle_id = hdr.arg0;
            int dim = static_cast<int>(hdr.arg1);
            float eps = 1e-5f;
            std::memcpy(&eps, &hdr.arg2, sizeof(float));
            bool has_bias = (hdr.arg3 & TFLAG_HAS_BIAS) != 0;
            if (handle_id == 0 || dim <= 0 || dim > 4096) {
                StatusResp resp{STATUS_ERR_BAD_SHAPE, 0, 0, 0};
                send_exact(cfd, &resp, sizeof(resp));
                return;
            }
            const size_t p_bytes = has_bias ? static_cast<size_t>(dim) * 2u * sizeof(float) : 0;
            if (p_bytes > 0) {
                rx_buf.resize(p_bytes);
                if (!recv_exact(cfd, rx_buf.data(), p_bytes)) return;
            }
            const float* p = (p_bytes > 0) ? reinterpret_cast<const float*>(rx_buf.data()) : nullptr;
            compact_eng.load_layernorm(handle_id, dim, eps, has_bias, p);
            StatusResp resp{STATUS_OK, static_cast<uint32_t>(drv.cma_used_bytes() / 1024),
                            static_cast<uint32_t>(compact_eng.weight_count()), us_since(t0)};
            if (!send_exact(cfd, &resp, sizeof(resp))) return;
            continue;
        }

        if (hdr.cmd == TCMD_REGISTER_COMPACT_GRAPH) {
            auto t0 = Clock::now();
            uint32_t gid = hdr.arg0, num_ops = hdr.arg1;
            int in_f = static_cast<int>(hdr.arg2), out_f = static_cast<int>(hdr.arg3);
            if (gid == 0 || num_ops == 0 || num_ops > 128 || in_f <= 0 || out_f <= 0) {
                StatusResp resp{STATUS_ERR_BAD_SHAPE, 0, 0, 0};
                send_exact(cfd, &resp, sizeof(resp));
                return;
            }
            cops_buf.resize(num_ops);
            if (!recv_exact(cfd, cops_buf.data(), static_cast<size_t>(num_ops) * sizeof(CompactOpDesc))) return;
            uint32_t st = compact_eng.register_graph(gid, in_f, out_f, cops_buf);
            StatusResp resp{st, static_cast<uint32_t>(drv.cma_used_bytes() / 1024),
                            static_cast<uint32_t>(compact_eng.graph_count()), us_since(t0)};
            if (!send_exact(cfd, &resp, sizeof(resp))) return;
            continue;
        }

        if (hdr.cmd == TCMD_EXEC_COMPACT_GRAPH) {
            uint32_t gid = hdr.arg0;
            int batch_size = static_cast<int>(hdr.arg1);
            uint32_t exec_mode = (hdr.arg2 <= CEXEC_FORCE_PL) ? hdr.arg2 : CEXEC_AUTO;
            bool rx_fp16 = (hdr.arg3 & TFLAG_RX_FP16) != 0;
            bool tx_fp16 = (hdr.arg3 & TFLAG_TX_FP16) != 0;
            uint32_t req_id = hdr.arg3 >> 16;
            const CompactGraph* cg = compact_eng.get_graph(gid);
            if (!cg || batch_size <= 0) {
                ExecResp resp{STATUS_ERR_BAD_HANDLE, 0, 0, 0};
                send_exact(cfd, &resp, sizeof(resp));
                return;
            }
            const size_t n_in = static_cast<size_t>(batch_size) * cg->in_f;
            const size_t rx_bytes = n_in * (tx_fp16 ? sizeof(uint16_t) : sizeof(float));
            rx_buf.resize(rx_bytes);
            if (!recv_exact(cfd, rx_buf.data(), rx_bytes)) return;
            auto t0 = Clock::now();
            const float* x_ptr = nullptr;
            if (tx_fp16) {
                x_f32_tmp.resize(n_in);
                const uint16_t* hptr = reinterpret_cast<const uint16_t*>(rx_buf.data());
                for (size_t i = 0; i < n_in; ++i) x_f32_tmp[i] = f16_to_f32(hptr[i]);
                x_ptr = x_f32_tmp.data();
            } else {
                x_ptr = reinterpret_cast<const float*>(rx_buf.data());
            }
            out_buf.resize(static_cast<size_t>(batch_size) * cg->out_f * sizeof(float));
            uint32_t st = compact_eng.exec_graph(
                gid, x_ptr, batch_size, reinterpret_cast<float*>(out_buf.data()), exec_mode, &drv
            );
            if (st != STATUS_OK) {
                ExecResp resp{st, 0, 0, req_id};
                send_exact(cfd, &resp, sizeof(resp));
                return;
            }
            if (!send_exec_output(cfd, t0, rx_fp16, out_buf, fp16_buf, req_id, false)) return;
            continue;
        }

        if (hdr.cmd == TCMD_UNIMER_LOAD) {
            auto t0 = Clock::now();
            bool reset_p = (hdr.arg0 != 0);
            size_t plen = hdr.arg1;
            if (plen == 0 || plen > 1024) {
                StatusResp resp{STATUS_ERR_BAD_SHAPE, 0, 0, 0};
                send_exact(cfd, &resp, sizeof(resp));
                return;
            }
            std::string mdir(plen, '\0');
            if (!recv_exact(cfd, mdir.data(), plen)) return;
            if (reset_p) { graph_reg_.clear(); compact_eng.clear(); }
            bool ok = g_unimer.load(drv, mdir, reset_p);
            StatusResp resp{ok ? STATUS_OK : STATUS_ERR_OOM,
                            static_cast<uint32_t>(drv.cma_used_bytes() / 1024),
                            static_cast<uint32_t>(drv.handle_count()), us_since(t0)};
            if (!send_exact(cfd, &resp, sizeof(resp))) return;
            continue;
        }

        if (hdr.cmd == TCMD_UNIMER_DECODE_B4) {
            int bsz = static_cast<int>(hdr.arg0), src_len = static_cast<int>(hdr.arg1), max_steps = static_cast<int>(hdr.arg2);
            bool use_fpga = (hdr.arg3 & UFLAG_USE_FPGA) != 0, in_fp16 = (hdr.arg3 & UFLAG_IN_FP16) != 0;
            if (!g_unimer.loaded || bsz < 1 || bsz > UMD_MAX_B || src_len < 1 || src_len > UMD_MAX_SRC) {
                UnimerDecodeResp resp{STATUS_ERR_BAD_SHAPE, 0, 0, 0, 0, 0};
                send_exact(cfd, &resp, sizeof(resp));
                return;
            }
            const size_t n_in = static_cast<size_t>(bsz) * src_len * UMD_D;
            const size_t rx_bytes = n_in * (in_fp16 ? sizeof(uint16_t) : sizeof(float));
            rx_buf.resize(rx_bytes);
            if (!recv_exact(cfd, rx_buf.data(), rx_bytes)) return;
            auto t0 = Clock::now();
            const float* x_ptr = nullptr;
            if (in_fp16) {
                x_f32_tmp.resize(n_in);
                const uint16_t* hp = reinterpret_cast<const uint16_t*>(rx_buf.data());
                for (size_t i = 0; i < n_in; ++i) x_f32_tmp[i] = f16_to_f32(hp[i]);
                x_ptr = x_f32_tmp.data();
            } else {
                x_ptr = reinterpret_cast<const float*>(rx_buf.data());
            }
            std::vector<std::vector<int32_t>> seqs;
            uint32_t pl_us = 0, ps_us = 0, steps = 0;
            if (!g_unimer.decode_batch(drv, x_ptr, bsz, src_len, max_steps, use_fpga, seqs, pl_us, ps_us, steps)) {
                UnimerDecodeResp resp{STATUS_ERR_BAD_SHAPE, 0, 0, us_since(t0), 0, 0};
                send_exact(cfd, &resp, sizeof(resp));
                return;
            }
            uint32_t tot_tok = 0;
            for (int b = 0; b < bsz; ++b) tot_tok += static_cast<uint32_t>(seqs[b].size());
            out_buf.resize((static_cast<size_t>(bsz) + tot_tok) * sizeof(uint32_t));
            uint32_t* lp = reinterpret_cast<uint32_t*>(out_buf.data());
            int32_t* tp = reinterpret_cast<int32_t*>(out_buf.data() + static_cast<size_t>(bsz) * sizeof(uint32_t));
            for (int b = 0; b < bsz; ++b) {
                lp[b] = static_cast<uint32_t>(seqs[b].size());
                if (!seqs[b].empty()) {
                    std::memcpy(tp, seqs[b].data(), seqs[b].size() * sizeof(int32_t));
                    tp += seqs[b].size();
                }
            }
            UnimerDecodeResp resp{STATUS_OK, pl_us, ps_us, us_since(t0), steps, tot_tok};
            if (!send_exact_2(cfd, &resp, sizeof(resp), out_buf.data(), out_buf.size())) return;
            continue;
        }
#endif
        StatusResp resp{STATUS_ERR_BAD_CMD, 0, 0, 0};
        send_exact(cfd, &resp, sizeof(resp));
        return;
    }
}

int main(int argc, char** argv) {
    int port = 5001;
    size_t cma_mb = 100;
    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--port" && i + 1 < argc) port = std::atoi(argv[++i]);
        else if (arg == "--cma-mb" && i + 1 < argc) cma_mb = static_cast<size_t>(std::atoi(argv[++i]));
    }

#ifdef USE_PYNQ_FPGA_CMA
    auto& drv = FpgaGemvDriver::instance();
    if (!drv.init(cma_mb * 1024u * 1024u, 50008, 4)) {
        std::fprintf(stderr, "[ERROR] Failed to initialize FPGA v4 CMA arena (%zu MB)\n", cma_mb);
        return 1;
    }
#else
    (void)cma_mb;
    std::fprintf(stderr, "[ERROR] tensor_server requires USE_PYNQ_FPGA_CMA on PYNQ-Z2\n");
    return 1;
#endif

    struct sigaction sa{};
    sa.sa_handler = handle_sig;
    sigemptyset(&sa.sa_mask);
    sa.sa_flags = 0;
    sigaction(SIGINT, &sa, nullptr);
    sigaction(SIGTERM, &sa, nullptr);
    std::signal(SIGPIPE, SIG_IGN);

    int sfd = ::socket(AF_INET, SOCK_STREAM, 0);
    int opt = 1;
    setsockopt(sfd, SOL_SOCKET, SO_REUSEADDR, &opt, sizeof(opt));
    int buf_sz = 1 << 20;
    setsockopt(sfd, SOL_SOCKET, SO_RCVBUF, &buf_sz, sizeof(buf_sz));
    setsockopt(sfd, SOL_SOCKET, SO_SNDBUF, &buf_sz, sizeof(buf_sz));

    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_addr.s_addr = INADDR_ANY;
    addr.sin_port = htons(static_cast<uint16_t>(port));
    if (::bind(sfd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) < 0) {
        std::perror("bind");
        return 1;
    }
    if (::listen(sfd, 16) < 0) {
        std::perror("listen");
        return 1;
    }
    g_listen_fd = sfd;
    std::printf("[LISTEN] PYNQ-Z2 Tensor Server v7 listening on 0.0.0.0:%d (arena=%zu MB)\n", port, cma_mb);
    std::fflush(stdout);

    while (g_running) {
        int cfd = ::accept(sfd, nullptr, nullptr);
        if (cfd < 0) { if (!g_running) break; continue; }
        handle_client(cfd);
        ::close(cfd);
    }
    if (g_listen_fd >= 0) ::close(g_listen_fd);
#ifdef USE_PYNQ_FPGA_CMA
    drv.cleanup();
#endif
    return 0;
}
