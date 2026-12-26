#pragma once

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

#ifdef __ARM_NEON
#include <arm_neon.h>
#endif

#include "fpga_gemv_driver.hpp"
#include "gemv_backend.hpp"
#include "tensor_protocol.hpp"
#include "unimer_neon_kernels.hpp"

namespace fpga_tensor {

constexpr uint32_t UMD_MAGIC       = 0x554D4431u; // "UMD1"
constexpr uint32_t UMD_HANDLE_BASE = 10000u;
constexpr int UMD_D       = 768;
constexpr int UMD_FFN     = 3072;
constexpr int UMD_LAYERS  = 8;
constexpr int UMD_HEADS   = 16;
constexpr int UMD_QK_D    = 24;
constexpr int UMD_V_D     = 48;
constexpr int UMD_MAX_B       = 4;
constexpr int UMD_MAX_SLOTS   = 8;
constexpr int UMD_MAX_QUEUE_N = 64;
constexpr int UMD_MAX_SRC     = 128;
constexpr int UMD_MAX_T       = 256;

struct UmdLayerHandles {
    uint32_t sqkv = 0, so = 0, ckv = 0, cq = 0, co = 0, fc1 = 0, fc2 = 0;
};

struct UmdLN {
    float w[UMD_D];
    float b[UMD_D];
};

static inline void umd_layernorm(const UmdLN& ln, const float* x, float* y, int bsz, const bool* dead = nullptr) {
    constexpr float inv_d = 1.0f / static_cast<float>(UMD_D);
    for (int b = 0; b < bsz; ++b) {
        if (dead && dead[b]) continue;
        const float* xb = x + static_cast<size_t>(b) * UMD_D;
        float* yb = y + static_cast<size_t>(b) * UMD_D;
#ifdef __ARM_NEON
        float32x4_t vs0 = vdupq_n_f32(0.0f), vs1 = vdupq_n_f32(0.0f);
        for (int i = 0; i < UMD_D; i += 8) {
            vs0 = vaddq_f32(vs0, vld1q_f32(xb + i));
            vs1 = vaddq_f32(vs1, vld1q_f32(xb + i + 4));
        }
        float32x4_t vs = vaddq_f32(vs0, vs1);
        float32x2_t sp = vadd_f32(vget_low_f32(vs), vget_high_f32(vs));
        const float mean = vget_lane_f32(vpadd_f32(sp, sp), 0) * inv_d;
        float32x4_t vm = vdupq_n_f32(mean), vq0 = vdupq_n_f32(0.0f), vq1 = vdupq_n_f32(0.0f);
        for (int i = 0; i < UMD_D; i += 8) {
            float32x4_t d0 = vsubq_f32(vld1q_f32(xb + i), vm), d1 = vsubq_f32(vld1q_f32(xb + i + 4), vm);
            vq0 = vmlaq_f32(vq0, d0, d0); vq1 = vmlaq_f32(vq1, d1, d1);
        }
        float32x4_t vq = vaddq_f32(vq0, vq1);
        float32x2_t qp = vadd_f32(vget_low_f32(vq), vget_high_f32(vq));
        float32x4_t vi = vdupq_n_f32(1.0f / std::sqrt(vget_lane_f32(vpadd_f32(qp, qp), 0) * inv_d + 1e-5f));
        for (int i = 0; i < UMD_D; i += 4) {
            float32x4_t n = vmulq_f32(vsubq_f32(vld1q_f32(xb + i), vm), vi);
            vst1q_f32(yb + i, vmlaq_f32(vld1q_f32(ln.b + i), n, vld1q_f32(ln.w + i)));
        }
#else
        float sum = 0.0f; for (int i = 0; i < UMD_D; ++i) sum += xb[i];
        const float mean = sum * inv_d;
        float sq = 0.0f; for (int i = 0; i < UMD_D; ++i) { float d = xb[i] - mean; sq += d * d; }
        const float inv_std = 1.0f / std::sqrt(sq * inv_d + 1e-5f);
        for (int i = 0; i < UMD_D; ++i) yb[i] = (xb[i] - mean) * inv_std * ln.w[i] + ln.b[i];
#endif
    }
}

static inline void umd_quant_vec_i8(const float* src, int n, int8_t* dst_q, float* dst_s) {
#ifdef __ARM_NEON
    float32x4_t vm = vdupq_n_f32(0.0f);
    for (int i = 0; i < n; i += 4) vm = vmaxq_f32(vm, vabsq_f32(vld1q_f32(src + i)));
    float32x2_t m2 = vmax_f32(vget_low_f32(vm), vget_high_f32(vm));
    float mx = vget_lane_f32(vpmax_f32(m2, m2), 0);
    float sc = (mx > 1e-12f) ? (mx / 127.0f) : 1.0f;
    *dst_s = sc;
    float32x4_t vi = vdupq_n_f32(1.0f / sc), vh = vdupq_n_f32(0.5f), vnh = vdupq_n_f32(-0.5f), vz = vdupq_n_f32(0.0f);
    for (int i = 0; i < n; i += 8) {
        float32x4_t a0 = vmulq_f32(vld1q_f32(src + i), vi), a1 = vmulq_f32(vld1q_f32(src + i + 4), vi);
        a0 = vaddq_f32(a0, vbslq_f32(vcgeq_f32(a0, vz), vh, vnh));
        a1 = vaddq_f32(a1, vbslq_f32(vcgeq_f32(a1, vz), vh, vnh));
        vst1_s8(dst_q + i, vqmovn_s16(vcombine_s16(vqmovn_s32(vcvtq_s32_f32(a0)), vqmovn_s32(vcvtq_s32_f32(a1)))));
    }
#else
    float mx = 0.0f; for (int i = 0; i < n; ++i) { float a = std::fabs(src[i]); if (a > mx) mx = a; }
    float sc = (mx > 1e-12f) ? (mx / 127.0f) : 1.0f; *dst_s = sc; float inv = 1.0f / sc;
    for (int i = 0; i < n; ++i) dst_q[i] = static_cast<int8_t>(std::max(-127, std::min(127, static_cast<int>(std::lround(src[i] * inv)))));
#endif
}

static inline void umd_untile_store(const float* y_hw, int d, int bsz, float* dst, bool add_res, const bool* dead = nullptr) {
#ifdef __ARM_NEON
    if (bsz == 4 && (!dead || (!dead[0] && !dead[1] && !dead[2] && !dead[3]))) {
        float *p0 = dst, *p1 = dst + d, *p2 = dst + 2 * d, *p3 = dst + 3 * d;
        for (int r = 0; r < d; r += 4) {
            float32x4x4_t t = vld4q_f32(y_hw + static_cast<size_t>(r) * 4);
            if (add_res) {
                vst1q_f32(p0 + r, vaddq_f32(vld1q_f32(p0 + r), t.val[0]));
                vst1q_f32(p1 + r, vaddq_f32(vld1q_f32(p1 + r), t.val[1]));
                vst1q_f32(p2 + r, vaddq_f32(vld1q_f32(p2 + r), t.val[2]));
                vst1q_f32(p3 + r, vaddq_f32(vld1q_f32(p3 + r), t.val[3]));
            } else {
                vst1q_f32(p0 + r, t.val[0]); vst1q_f32(p1 + r, t.val[1]);
                vst1q_f32(p2 + r, t.val[2]); vst1q_f32(p3 + r, t.val[3]);
            }
        }
        return;
    }
#endif
    for (int r = 0; r < d; ++r) {
        const float* src = y_hw + static_cast<size_t>(r) * bsz;
        for (int b = 0; b < bsz; ++b) {
            if (dead && dead[b]) continue;
            float& ref = dst[static_cast<size_t>(b) * d + r];
            ref = add_res ? (ref + src[b]) : src[b];
        }
    }
}

static inline float umd_bf16_to_f32(uint16_t h) {
    uint32_t u = static_cast<uint32_t>(h) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, 4);
    return f;
}

static inline float umd_gelu(float x) {
    return 0.5f * x * (1.0f + std::erff(x * 0.70710678f));
}

#ifdef USE_PYNQ_FPGA_CMA
static void umd_arm_gemm_cached(
    const uint8_t* w_base, const pynq_llm::PackedMatrixPhy& meta,
    const float* x_f32, int bsz, uint32_t act_mode, float* y_out, int* argmax_out
) {
    const int n = meta.n, d = meta.d, ng = n >> 5;
    const bool w4 = (meta.weight_mode != 0);
    const size_t s_words = w4 ? ((ng + 3) >> 2) : ((ng + 1) >> 1);
    const size_t row_bytes = (s_words + (w4 ? (n >> 4) : (n >> 3))) * 8u;
    const float* bptr = meta.has_bias ? meta.bias.data() : nullptr;
    static std::vector<int8_t> xq;
    static std::vector<float> xs, rv;
    xq.resize(static_cast<size_t>(bsz) * n);
    xs.resize(static_cast<size_t>(bsz) * ng);
    rv.resize(static_cast<size_t>(bsz) * d);
    for (int b = 0; b < bsz; ++b) {
        pynq_llm::quantize_vec_q8(x_f32 + static_cast<size_t>(b) * n, n,
                                  xq.data() + static_cast<size_t>(b) * n, xs.data() + static_cast<size_t>(b) * ng);
    }
    #pragma omp parallel for schedule(static)
    for (int r = 0; r < d; ++r) {
        const uint8_t* rp = w_base + static_cast<size_t>(r) * row_bytes;
        const uint8_t* wp = rp + s_words * 8u;
        float acc[UMD_MAX_B] = {0, 0, 0, 0};
        for (int g = 0; g < ng; ++g) {
            float ws = 0.0f;
            if (w4) {
                uint16_t h16; std::memcpy(&h16, rp + g * 2, 2); ws = umd_bf16_to_f32(h16);
                const uint8_t* wg = wp + g * 16;
#ifdef __ARM_NEON
                int8x16_t rw = vreinterpretq_s8_u8(vld1q_u8(wg));
                int8x16_t wl = vshrq_n_s8(vshlq_n_s8(rw, 4), 4), wh = vshrq_n_s8(rw, 4);
#endif
                for (int b = 0; b < bsz; ++b) {
                    const int8_t* xg = xq.data() + static_cast<size_t>(b) * n + (g << 5);
                    int32_t dot = 0;
#ifdef __ARM_NEON
                    int8x16x2_t xv = vld2q_s8(xg);
                    int16x8_t p0 = vmlal_s8(vmull_s8(vget_low_s8(wl), vget_low_s8(xv.val[0])), vget_high_s8(wl), vget_high_s8(xv.val[0]));
                    int16x8_t p1 = vmlal_s8(vmull_s8(vget_low_s8(wh), vget_low_s8(xv.val[1])), vget_high_s8(wh), vget_high_s8(xv.val[1]));
                    int32x4_t s32 = vpadalq_s16(vpaddlq_s16(p0), p1);
                    dot = vgetq_lane_s32(s32, 0) + vgetq_lane_s32(s32, 1) + vgetq_lane_s32(s32, 2) + vgetq_lane_s32(s32, 3);
#else
                    for (int k = 0; k < 16; ++k) dot += (static_cast<int8_t>(wg[k] << 4) >> 4) * xg[2 * k] + (static_cast<int8_t>(wg[k]) >> 4) * xg[2 * k + 1];
#endif
                    acc[b] += static_cast<float>(dot) * ws * xs[static_cast<size_t>(b) * ng + g];
                }
            } else {
                std::memcpy(&ws, rp + g * 4, 4);
                const int8_t* wg = reinterpret_cast<const int8_t*>(wp + (g << 5));
#ifdef __ARM_NEON
                int8x16_t w0 = vld1q_s8(wg), w1 = vld1q_s8(wg + 16);
#endif
                for (int b = 0; b < bsz; ++b) {
                    const int8_t* xg = xq.data() + static_cast<size_t>(b) * n + (g << 5);
                    int32_t dot = 0;
#ifdef __ARM_NEON
                    int8x16_t x0 = vld1q_s8(xg), x1 = vld1q_s8(xg + 16);
                    int32x4_t s32 = vpaddlq_s16(vmull_s8(vget_low_s8(w0), vget_low_s8(x0)));
                    s32 = vpadalq_s16(s32, vmull_s8(vget_high_s8(w0), vget_high_s8(x0)));
                    s32 = vpadalq_s16(s32, vmull_s8(vget_low_s8(w1), vget_low_s8(x1)));
                    s32 = vpadalq_s16(s32, vmull_s8(vget_high_s8(w1), vget_high_s8(x1)));
                    dot = vgetq_lane_s32(s32, 0) + vgetq_lane_s32(s32, 1) + vgetq_lane_s32(s32, 2) + vgetq_lane_s32(s32, 3);
#else
                    for (int k = 0; k < 32; ++k) dot += wg[k] * xg[k];
#endif
                    acc[b] += static_cast<float>(dot) * ws * xs[static_cast<size_t>(b) * ng + g];
                }
            }
        }
        for (int b = 0; b < bsz; ++b) {
            float v = acc[b] + (bptr ? bptr[r] : 0.0f);
            if (act_mode == ACT_GELU) v = umd_gelu(v);
            else if (act_mode == ACT_RELU && v < 0.0f) v = 0.0f;
            rv[static_cast<size_t>(b) * d + r] = v;
        }
    }
    if (act_mode == ACT_ARGMAX && argmax_out) {
        for (int b = 0; b < bsz; ++b) {
            const float* vb = rv.data() + static_cast<size_t>(b) * d;
            int bi = 0; float bv = -1e30f;
            for (int r = 0; r < d; ++r) if (vb[r] > bv) { bv = vb[r]; bi = r; }
            argmax_out[b] = bi;
        }
    } else if (y_out) std::memcpy(y_out, rv.data(), static_cast<size_t>(bsz) * d * sizeof(float));
}
#endif

// Fast NEON attention and fused KV kernels live in unimer_neon_kernels.hpp.

#ifdef USE_PYNQ_FPGA_CMA
class UnimerDecoderEngine {
public:
    bool loaded = false;
    int max_pos = 1538;
    int embed_fd = -1;
    const uint8_t* embed_mmap = nullptr;
    size_t embed_mmap_sz = 0;
    int dec_fd = -1;
    const uint8_t* dec_mmap = nullptr;
    size_t dec_mmap_sz = 0;
    std::vector<size_t> mat_off;
    std::vector<float> pos_emb;
    UmdLN ln_emb{}, ln_final{};
    UmdLN sa_ln[UMD_LAYERS], ca_ln[UMD_LAYERS], fn_ln[UMD_LAYERS];
    UmdLayerHandles lh[UMD_LAYERS];
    uint32_t lm_handle = 0;

    // Cross-KV: [layer][slot][head][src_len]; Self-KV: compact per-slot dynamic cap (32->64->128->256)
    std::vector<int8_t> ck_q, cv_q;
    std::vector<float>  ck_s, cv_s;
    SlotSelfKV self_kv[UMD_MAX_SLOTS];

    ~UnimerDecoderEngine() { close_embed(); }
    void close_embed() {
        if (embed_mmap && embed_mmap != MAP_FAILED) { ::munmap(const_cast<uint8_t*>(embed_mmap), embed_mmap_sz); embed_mmap = nullptr; embed_mmap_sz = 0; }
        if (embed_fd >= 0) { ::close(embed_fd); embed_fd = -1; }
        if (dec_mmap && dec_mmap != MAP_FAILED) { ::munmap(const_cast<uint8_t*>(dec_mmap), dec_mmap_sz); dec_mmap = nullptr; dec_mmap_sz = 0; }
        if (dec_fd >= 0) { ::close(dec_fd); dec_fd = -1; }
    }
    const uint8_t* mat_ptr(uint32_t hid) const {
        size_t idx = (hid >= UMD_HANDLE_BASE) ? (hid - UMD_HANDLE_BASE) : 0;
        return (dec_mmap && idx < mat_off.size()) ? (dec_mmap + mat_off[idx]) : nullptr;
    }

    bool load(pynq_llm::FpgaGemvDriver& drv, const std::string& model_dir, bool reset_pool) {
        close_embed();
        loaded = false;
        std::ifstream f(model_dir + "/unimer_dec_fpga.bin", std::ios::binary);
        if (!f) return false;
        uint32_t hdr[16]{};
        f.read(reinterpret_cast<char*>(hdr), sizeof(hdr));
        if (!f || hdr[0] != UMD_MAGIC || hdr[2] != UMD_D || hdr[4] != UMD_LAYERS) return false;
        max_pos = static_cast<int>(hdr[9]);
        pos_emb.resize(static_cast<size_t>(max_pos) * UMD_D);
        f.read(reinterpret_cast<char*>(pos_emb.data()), pos_emb.size() * sizeof(float));
        auto read_ln = [&](UmdLN& ln) {
            f.read(reinterpret_cast<char*>(ln.w), UMD_D * sizeof(float));
            f.read(reinterpret_cast<char*>(ln.b), UMD_D * sizeof(float));
        };
        read_ln(ln_emb); read_ln(ln_final);
        for (int l = 0; l < UMD_LAYERS; ++l) { read_ln(sa_ln[l]); read_ln(ca_ln[l]); read_ln(fn_ln[l]); }
        if (!f) return false;
        if (reset_pool) drv.reset_pool();
        uint32_t next_hid = UMD_HANDLE_BASE;
        mat_off.clear();
        std::vector<uint8_t> wbuf;
        std::vector<float> bbuf;
        auto load_mat = [&](uint32_t& out_hid) -> bool {
            uint32_t m[6]{};
            f.read(reinterpret_cast<char*>(m), sizeof(m));
            if (!f) return false;
            mat_off.push_back(static_cast<size_t>(f.tellg()));
            wbuf.resize(m[4]);
            f.read(reinterpret_cast<char*>(wbuf.data()), m[4]);
            const float* bp = nullptr;
            if (m[3] && m[5] > 0) {
                bbuf.resize(m[5] / sizeof(float));
                f.read(reinterpret_cast<char*>(bbuf.data()), m[5]);
                bp = bbuf.data();
            }
            if (!f) return false;
            out_hid = next_hid++;
            return drv.load_packed_handle(out_hid, static_cast<int>(m[0]), static_cast<int>(m[1]), wbuf.data(), bp, m[2] != 0);
        };
        for (int l = 0; l < UMD_LAYERS; ++l) {
            if (!load_mat(lh[l].sqkv) || !load_mat(lh[l].so) || !load_mat(lh[l].ckv) ||
                !load_mat(lh[l].cq)   || !load_mat(lh[l].co) || !load_mat(lh[l].fc1) || !load_mat(lh[l].fc2)) return false;
        }
        if (!load_mat(lm_handle)) return false;
        embed_fd = ::open((model_dir + "/unimer_embed_q8.bin").c_str(), O_RDONLY);
        if (embed_fd < 0) return false;
        {
            struct stat est{};
            if (::fstat(embed_fd, &est) == 0 && est.st_size > 0) {
                embed_mmap_sz = static_cast<size_t>(est.st_size);
                void* ep = ::mmap(nullptr, embed_mmap_sz, PROT_READ, MAP_SHARED, embed_fd, 0);
                if (ep != MAP_FAILED) embed_mmap = static_cast<const uint8_t*>(ep);
            }
        }
        dec_fd = ::open((model_dir + "/unimer_dec_fpga.bin").c_str(), O_RDONLY);
        if (dec_fd >= 0) {
            struct stat st{};
            if (::fstat(dec_fd, &st) == 0 && st.st_size > 0) {
                dec_mmap_sz = static_cast<size_t>(st.st_size);
                void* p = ::mmap(nullptr, dec_mmap_sz, PROT_READ, MAP_SHARED, dec_fd, 0);
                if (p != MAP_FAILED) dec_mmap = static_cast<const uint8_t*>(p);
            }
        }

        const size_t c_slots = static_cast<size_t>(UMD_LAYERS) * UMD_MAX_SLOTS * UMD_HEADS * UMD_MAX_SRC;
        ck_q.assign(c_slots * UMD_QK_D, 0); ck_s.assign(c_slots, 1.0f);
        cv_q.assign(c_slots * UMD_V_D, 0);  cv_s.assign(c_slots, 1.0f);
        for (int s = 0; s < UMD_MAX_SLOTS; ++s) self_kv[s].reset(32);
        loaded = true;
        return true;
    }

    static inline float umd_f16_to_f32(uint16_t h) { return umd_f16_to_f32_scalar(h); }

    void embed_lookup_add_pos(const int* toks, const int* steps, int bsz, float* out, const bool* dead = nullptr) const {
        uint8_t row_buf[864];
        for (int b = 0; b < bsz; ++b) {
            if (dead && dead[b]) continue;
            const float* ppos = pos_emb.data() + static_cast<size_t>(std::min(steps[b] + 2, max_pos - 1)) * UMD_D;
            int tid = std::max(0, std::min(49999, toks[b]));
            const uint8_t* row = (embed_mmap && static_cast<size_t>(tid + 1) * 864u <= embed_mmap_sz)
                ? (embed_mmap + static_cast<size_t>(tid) * 864u) : nullptr;
            if (!row) {
                if (::pread(embed_fd, row_buf, sizeof(row_buf), static_cast<off_t>(tid) * 864) != 864) std::memset(row_buf, 0, sizeof(row_buf));
                row = row_buf;
            }
            const float* sc = reinterpret_cast<const float*>(row);
            const int8_t* q = reinterpret_cast<const int8_t*>(row + 96);
            float* dst = out + static_cast<size_t>(b) * UMD_D;
            for (int g = 0; g < 24; ++g) {
                const int base = g << 5;
#ifdef __ARM_NEON
                float32x4_t vs = vdupq_n_f32(sc[g]);
                for (int i = 0; i < 32; i += 8) {
                    int16x8_t q16 = vmovl_s8(vld1_s8(q + base + i));
                    vst1q_f32(dst + base + i,     vmlaq_f32(vld1q_f32(ppos + base + i),     vs, vcvtq_f32_s32(vmovl_s16(vget_low_s16(q16)))));
                    vst1q_f32(dst + base + i + 4, vmlaq_f32(vld1q_f32(ppos + base + i + 4), vs, vcvtq_f32_s32(vmovl_s16(vget_high_s16(q16)))));
                }
#else
                const float s = sc[g];
                for (int i = 0; i < 32; ++i) dst[base + i] = static_cast<float>(q[base + i]) * s + ppos[base + i];
#endif
            }
        }
    }

    struct UmdGroup {
        int slot_id = 0, bsz = 0;
        int kv_slot[4]  = {0, 1, 2, 3};
        int item_idx[4] = {-1, -1, -1, -1};
        int cur_tok[4]  = {0, 0, 0, 0};
        int step[4]     = {0, 0, 0, 0};
        bool dead[4]    = {true, true, true, true};
        float h[4 * UMD_D], ln[4 * UMD_D], q[4 * 384], attn[4 * UMD_D];
        int8_t attn_xq[4 * UMD_D];
        float  attn_xs[4 * 24];
        bool has_live() const { for (int i = 0; i < bsz; ++i) if (!dead[i]) return true; return false; }
        int live_count() const { int c = 0; for (int i = 0; i < bsz; ++i) if (!dead[i]) ++c; return c; }
    };

    static inline uint64_t now_us() {
        return static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::microseconds>(
            std::chrono::steady_clock::now().time_since_epoch()).count());
    }

    static inline void stage_x_slot(pynq_llm::FpgaGemvDriver& drv, int slot, const float* x, int n, int bsz, const bool* dead) {
        int8_t xq[UMD_FFN];
        float xs[UMD_FFN / 32];
        for (int b = 0; b < bsz; ++b) {
            if (dead && dead[b]) continue;
            pynq_llm::quantize_vec_q8(x + static_cast<size_t>(b) * n, n, xq, xs);
            drv.stage_input_x_slot(slot, xq, xs, n, b);
        }
    }

    static inline uint64_t launch_m(pynq_llm::FpgaGemvDriver& drv, int slot, uint32_t hid, int bsz, uint32_t act, bool out_q8) {
        const auto* meta = drv.get_handle(hid);
        const bool hw_b = meta->has_bias && meta->phy_bias != 0u && meta->d <= 5120;
        uint64_t t0 = now_us();
        drv.launch_slot(slot, *meta, bsz, static_cast<int>(act), hw_b, out_q8);
        return t0;
    }

    static inline const float* wait_m_honest(pynq_llm::FpgaGemvDriver& drv, int slot, uint64_t t0, uint64_t& ref_us, uint64_t& pl_us) {
        bool early = false;
        const float* y = drv.wait_slot(slot, nullptr, &early);
        uint64_t dt = now_us() - t0;
        if (early) { pl_us += (ref_us > 0) ? std::min(dt, ref_us) : dt; } else { pl_us += dt; ref_us = dt; }
        return y;
    }

    static inline void wait_u64_honest(pynq_llm::FpgaGemvDriver& drv, int slot, uint64_t t0, uint64_t& ref_us, uint64_t& pl_us) {
        bool early = false;
        drv.wait_slot_u64(slot, &early);
        uint64_t dt = now_us() - t0;
        if (early) { pl_us += (ref_us > 0) ? std::min(dt, ref_us) : dt; } else { pl_us += dt; ref_us = dt; }
    }

    static inline void wait_argmax_honest(pynq_llm::FpgaGemvDriver& drv, int* out_idx, int bsz, uint64_t t0, uint64_t& ref_us, uint64_t& pl_us) {
        bool early = false;
        drv.wait_argmax_batch(out_idx, bsz, &early);
        uint64_t dt = now_us() - t0;
        if (early) { pl_us += (ref_us > 0) ? std::min(dt, ref_us) : dt; } else { pl_us += dt; ref_us = dt; }
    }

    static inline void stage_prequant_x_slot(pynq_llm::FpgaGemvDriver& drv, int slot, const int8_t* xq, const float* xs, int bsz, const bool* dead) {
        for (int b = 0; b < bsz; ++b) {
            if (dead && dead[b]) continue;
            drv.stage_input_x_slot(slot, xq + static_cast<size_t>(b) * UMD_D, xs + static_cast<size_t>(b) * 24, UMD_D, b);
        }
    }

    void prep_emb_stage(pynq_llm::FpgaGemvDriver& drv, UmdGroup& g, uint64_t& ps_us) const {
        uint64_t p0 = now_us();
        embed_lookup_add_pos(g.cur_tok, g.step, g.bsz, g.ln, g.dead);
        umd_layernorm(ln_emb, g.ln, g.h, g.bsz, g.dead);
        umd_layernorm(sa_ln[0], g.h, g.ln, g.bsz, g.dead);
        stage_x_slot(drv, g.slot_id, g.ln, UMD_D, g.bsz, g.dead);
        ps_us += now_us() - p0;
    }

    void do_sa_fused(pynq_llm::FpgaGemvDriver& drv, UmdGroup& g, const float* y_hw, int l, uint64_t& ps_us) {
        uint64_t t0 = now_us();
        int lens[4] = {1, 1, 1, 1};
        for (int b = 0; b < g.bsz; ++b) {
            if (g.dead[b]) continue;
            const int st = std::min(g.step[b], UMD_MAX_T - 1);
            lens[b] = st + 1;
            if (l == 0) self_kv[g.kv_slot[b]].ensure_step(st, st);
        }
        umd_sa_untile_attn_pair_stage(y_hw, self_kv, g.kv_slot, l, g.bsz, g.dead, g.step, lens, g.attn_xq, g.attn_xs);
        stage_prequant_x_slot(drv, g.slot_id, g.attn_xq, g.attn_xs, g.bsz, g.dead);
        ps_us += now_us() - t0;
    }

    void do_ca_fused(pynq_llm::FpgaGemvDriver& drv, UmdGroup& g, const float* y_hw, int l, int src_len, uint64_t& ps_us) const {
        uint64_t t0 = now_us();
        umd_untile_rows(y_hw, 0, 384, g.bsz, g.dead, g.q, 384);
        const size_t cl_off = static_cast<size_t>(l) * UMD_MAX_SLOTS * UMD_HEADS * UMD_MAX_SRC;
        umd_attn_cross_pair_stage(g.q, ck_q.data() + cl_off * UMD_QK_D, ck_s.data() + cl_off,
                                  cv_q.data() + cl_off * UMD_V_D, cv_s.data() + cl_off,
                                  g.kv_slot, g.bsz, src_len, UMD_MAX_SRC, g.dead, g.attn_xq, g.attn_xs, nullptr);
        stage_prequant_x_slot(drv, g.slot_id, g.attn_xq, g.attn_xs, g.bsz, g.dead);
        ps_us += now_us() - t0;
    }

    void do_ca_half(pynq_llm::FpgaGemvDriver& drv, UmdGroup& g, const float* y_hw, int l, int src_len, int half, uint64_t& ps_us) const {
        uint64_t t0 = now_us();
        const int mid = g.bsz * 4;
        if (half == 0) umd_untile_rows(y_hw, 0, 384, g.bsz, g.dead, g.q, 384);
        const size_t cl_off = static_cast<size_t>(l) * UMD_MAX_SLOTS * UMD_HEADS * UMD_MAX_SRC;
        umd_attn_cross_pair_stage(g.q, ck_q.data() + cl_off * UMD_QK_D, ck_s.data() + cl_off,
                                  cv_q.data() + cl_off * UMD_V_D, cv_s.data() + cl_off,
                                  g.kv_slot, g.bsz, src_len, UMD_MAX_SRC, g.dead, g.attn_xq, g.attn_xs, nullptr,
                                  half == 0 ? 0 : mid, half == 0 ? mid : g.bsz * 8);
        if (half != 0) stage_prequant_x_slot(drv, g.slot_id, g.attn_xq, g.attn_xs, g.bsz, g.dead);
        ps_us += now_us() - t0;
    }

    void do_post_ln_fused(pynq_llm::FpgaGemvDriver& drv, UmdGroup& g, const float* y_hw, const UmdLN& ln, uint64_t& ps_us) const {
        uint64_t t0 = now_us();
        float means[4];
        umd_untile_add_res_mean(y_hw, g.bsz, g.h, g.dead, means);
        int8_t xq[UMD_D];
        float xs[24];
        for (int b = 0; b < g.bsz; ++b) {
            if (g.dead[b]) continue;
            umd_ln_quant_768(ln.w, ln.b, g.h + static_cast<size_t>(b) * UMD_D, means[b], xq, xs);
            drv.stage_input_x_slot(g.slot_id, xq, xs, UMD_D, b);
        }
        ps_us += now_us() - t0;
    }

    void scatter_ckv_tile(int l, int g_slot, const float* buf, int r_base, int tb) {
        const size_t l_off = static_cast<size_t>(l) * UMD_MAX_SLOTS * UMD_HEADS * UMD_MAX_SRC;
        for (int bi = 0; bi < tb; ++bi) {
            const float* kvp = buf + static_cast<size_t>(bi) * 1152;
            for (int h = 0; h < UMD_HEADS; ++h) {
                const size_t sl = l_off + (static_cast<size_t>(g_slot) * UMD_HEADS + h) * UMD_MAX_SRC + (r_base + bi);
                umd_quant_vec_i8_k(kvp + h * UMD_QK_D, UMD_QK_D, ck_q.data() + sl * UMD_QK_D, &ck_s[sl]);
                umd_quant_vec_i8_k(kvp + 384 + h * UMD_V_D, UMD_V_D, cv_q.data() + sl * UMD_V_D, &cv_s[sl]);
            }
        }
    }

    void prefill_one_slot(
        pynq_llm::FpgaGemvDriver& drv, const uint8_t* raw_enc, bool in_fp16, int item_idx,
        int g_slot, int src_len, bool use_fpga, uint64_t& pl_us, uint64_t& ps_us,
        const float* pre_f32 = nullptr
    ) {
        static thread_local float enc_f32[UMD_MAX_SRC * UMD_D];
        const float* enc_ptr = pre_f32;
        if (!enc_ptr) {
            uint64_t tp0 = now_us();
            const size_t n_el = static_cast<size_t>(src_len) * UMD_D;
            if (in_fp16) {
                const uint16_t* hp = reinterpret_cast<const uint16_t*>(raw_enc) + static_cast<size_t>(item_idx) * n_el;
                umd_f16_to_f32_buf(hp, enc_f32, n_el);
            } else {
                std::memcpy(enc_f32, reinterpret_cast<const float*>(raw_enc) + static_cast<size_t>(item_idx) * n_el, n_el * sizeof(float));
            }
            ps_us += now_us() - tp0;
            enc_ptr = enc_f32;
        }
        if (!use_fpga) {
            float tile_out[4 * 1152];
            for (int l = 0; l < UMD_LAYERS; ++l) {
                uint64_t a0 = now_us();
                const auto* meta = drv.get_handle(lh[l].ckv);
                const uint8_t* wp = mat_ptr(lh[l].ckv);
                for (int r0 = 0; r0 < src_len; r0 += 4) {
                    int tb = std::min(4, src_len - r0);
                    umd_arm_gemm_cached(wp, *meta, enc_ptr + static_cast<size_t>(r0) * UMD_D, tb, ACT_LINEAR, tile_out, nullptr);
                    scatter_ckv_tile(l, g_slot, tile_out, r0, tb);
                }
                ps_us += now_us() - a0;
            }
            return;
        }
        int prev_sl = -1, prev_l = 0, prev_r0 = 0, prev_tb = 0, ti = 0;
        uint64_t prev_t0 = 0, ref_ckv = 0;
        for (int l = 0; l < UMD_LAYERS; ++l) {
            for (int r0 = 0; r0 < src_len; r0 += 4, ++ti) {
                const int sl = ti & 1, tb = std::min(4, src_len - r0);
                uint64_t p0 = now_us();
                stage_x_slot(drv, sl, enc_ptr + static_cast<size_t>(r0) * UMD_D, UMD_D, tb, nullptr);
                ps_us += now_us() - p0;
                const float* py = (prev_sl >= 0) ? wait_m_honest(drv, prev_sl, prev_t0, ref_ckv, pl_us) : nullptr;
                uint64_t t0 = launch_m(drv, sl, lh[l].ckv, tb, ACT_LINEAR, false);
                if (py) {
                    uint64_t s0 = now_us();
                    const size_t l_off = static_cast<size_t>(prev_l) * UMD_MAX_SLOTS * UMD_HEADS * UMD_MAX_SRC;
                    umd_untile_scatter_ckv(py, prev_tb, l_off, g_slot, prev_r0, UMD_MAX_SRC,
                                           ck_q.data(), ck_s.data(), cv_q.data(), cv_s.data());
                    ps_us += now_us() - s0;
                }
                prev_sl = sl; prev_l = l; prev_r0 = r0; prev_tb = tb; prev_t0 = t0;
            }
        }
        if (prev_sl >= 0) {
            const float* ly = wait_m_honest(drv, prev_sl, prev_t0, ref_ckv, pl_us);
            uint64_t s0 = now_us();
            const size_t l_off = static_cast<size_t>(prev_l) * UMD_MAX_SLOTS * UMD_HEADS * UMD_MAX_SRC;
            umd_untile_scatter_ckv(ly, prev_tb, l_off, g_slot, prev_r0, UMD_MAX_SRC,
                                   ck_q.data(), ck_s.data(), cv_q.data(), cv_s.data());
            ps_us += now_us() - s0;
        }
    }

    void run_one_grp(
        pynq_llm::FpgaGemvDriver& drv, UmdGroup& g, uint32_t hid, const float* x,
        float* dst, bool add_res, uint32_t act, bool use_fpga, int* argm,
        uint64_t& pl_us, uint64_t& ps_us
    ) const {
        const auto* m = drv.get_handle(hid);
        if (!use_fpga) {
            uint64_t a0 = now_us();
            float tmp[4 * UMD_D];
            umd_arm_gemm_cached(mat_ptr(hid), *m, x, g.bsz, act, add_res ? tmp : dst, argm);
            if (add_res && dst) {
                for (int b = 0; b < g.bsz; ++b)
                    if (!g.dead[b]) for (int i = 0; i < m->d; ++i) dst[static_cast<size_t>(b) * m->d + i] += tmp[static_cast<size_t>(b) * m->d + i];
            }
            ps_us += now_us() - a0;
            return;
        }
        uint64_t p0 = now_us();
        stage_x_slot(drv, g.slot_id, x, m->n, g.bsz, g.dead);
        ps_us += now_us() - p0;
        uint64_t t0 = launch_m(drv, g.slot_id, hid, g.bsz, act, false), d0 = 0;
        if (act == ACT_ARGMAX) { wait_argmax_honest(drv, argm, g.bsz, t0, d0, pl_us); return; }
        const float* y = wait_m_honest(drv, g.slot_id, t0, d0, pl_us);
        uint64_t u0 = now_us();
        umd_untile_store(y, m->d, g.bsz, dst, add_res, g.dead);
        ps_us += now_us() - u0;
    }

    void step_single_group_arm(
        pynq_llm::FpgaGemvDriver& drv, UmdGroup& g, int src_len,
        int* next_tok, uint64_t& pl_us, uint64_t& ps_us
    ) {
        uint64_t p0 = now_us();
        embed_lookup_add_pos(g.cur_tok, g.step, g.bsz, g.ln, g.dead);
        umd_layernorm(ln_emb, g.ln, g.h, g.bsz, g.dead);
        ps_us += now_us() - p0;
        float qkv_tmp[4 * 1536];
        for (int l = 0; l < UMD_LAYERS; ++l) {
            p0 = now_us(); umd_layernorm(sa_ln[l], g.h, g.ln, g.bsz, g.dead); ps_us += now_us() - p0;
            run_one_grp(drv, g, lh[l].sqkv, g.ln, qkv_tmp, false, ACT_LINEAR, false, nullptr, pl_us, ps_us);
            p0 = now_us();
            int lens[4] = {1, 1, 1, 1};
            for (int b = 0; b < g.bsz; ++b) {
                if (g.dead[b]) continue;
                const int st = std::min(g.step[b], UMD_MAX_T - 1);
                lens[b] = st + 1;
                if (l == 0) self_kv[g.kv_slot[b]].ensure_step(st, st);
                const float* r = qkv_tmp + static_cast<size_t>(b) * 1536;
                std::memcpy(g.q + static_cast<size_t>(b) * 384, r, 384 * sizeof(float));
                SlotSelfKV& sk = self_kv[g.kv_slot[b]];
                for (int hi = 0; hi < UMD_HEADS; ++hi) {
                    const size_t sl = (static_cast<size_t>(l) * UMD_HEADS + hi) * static_cast<size_t>(sk.cap) + st;
                    umd_quant_vec_i8_k(r + 384 + hi * UMD_QK_D, UMD_QK_D, sk.kq.data() + sl * UMD_QK_D, &sk.ks[sl]);
                    umd_quant_vec_i8_k(r + 768 + hi * UMD_V_D,  UMD_V_D,  sk.vq.data() + sl * UMD_V_D,  &sk.vs[sl]);
                }
            }
            umd_attn_self_pair_stage(g.q, self_kv, g.kv_slot, l, g.bsz, g.dead, lens, nullptr, nullptr, g.attn);
            ps_us += now_us() - p0;
            run_one_grp(drv, g, lh[l].so, g.attn, g.h, true, ACT_LINEAR, false, nullptr, pl_us, ps_us);
            p0 = now_us(); umd_layernorm(ca_ln[l], g.h, g.ln, g.bsz, g.dead); ps_us += now_us() - p0;
            run_one_grp(drv, g, lh[l].cq, g.ln, g.q, false, ACT_LINEAR, false, nullptr, pl_us, ps_us);
            p0 = now_us();
            const size_t cl_off = static_cast<size_t>(l) * UMD_MAX_SLOTS * UMD_HEADS * UMD_MAX_SRC;
            umd_attn_cross_pair_stage(g.q, ck_q.data() + cl_off * UMD_QK_D, ck_s.data() + cl_off,
                                      cv_q.data() + cl_off * UMD_V_D, cv_s.data() + cl_off,
                                      g.kv_slot, g.bsz, src_len, UMD_MAX_SRC, g.dead, nullptr, nullptr, g.attn);
            ps_us += now_us() - p0;
            run_one_grp(drv, g, lh[l].co, g.attn, g.h, true, ACT_LINEAR, false, nullptr, pl_us, ps_us);
            p0 = now_us(); umd_layernorm(fn_ln[l], g.h, g.ln, g.bsz, g.dead); ps_us += now_us() - p0;
            uint64_t a0 = now_us();
            float mid[4 * UMD_FFN], out[4 * UMD_D];
            umd_arm_gemm_cached(mat_ptr(lh[l].fc1), *drv.get_handle(lh[l].fc1), g.ln, g.bsz, ACT_GELU, mid, nullptr);
            umd_arm_gemm_cached(mat_ptr(lh[l].fc2), *drv.get_handle(lh[l].fc2), mid, g.bsz, ACT_LINEAR, out, nullptr);
            for (int b = 0; b < g.bsz; ++b) if (!g.dead[b]) for (int i = 0; i < UMD_D; ++i) g.h[b * UMD_D + i] += out[b * UMD_D + i];
            ps_us += now_us() - a0;
        }
        p0 = now_us(); umd_layernorm(ln_final, g.h, g.ln, g.bsz, g.dead); ps_us += now_us() - p0;
        run_one_grp(drv, g, lm_handle, g.ln, nullptr, false, ACT_ARGMAX, false, next_tok, pl_us, ps_us);
    }

    inline uint64_t launch_stage(pynq_llm::FpgaGemvDriver& drv, const UmdGroup& g, int stg) const {
        if (stg == 48) return launch_m(drv, g.slot_id, lm_handle, g.bsz, ACT_ARGMAX, false);
        const int l = stg / 6, op = stg % 6;
        switch (op) {
            case 0: return launch_m(drv, g.slot_id, lh[l].sqkv, g.bsz, ACT_LINEAR, false);
            case 1: return launch_m(drv, g.slot_id, lh[l].so,   g.bsz, ACT_LINEAR, false);
            case 2: return launch_m(drv, g.slot_id, lh[l].cq,   g.bsz, ACT_LINEAR, false);
            case 3: return launch_m(drv, g.slot_id, lh[l].co,   g.bsz, ACT_LINEAR, false);
            case 4: return launch_m(drv, g.slot_id, lh[l].fc1,  g.bsz, ACT_GELU,   true);
            default: return launch_m(drv, g.slot_id, lh[l].fc2, g.bsz, ACT_LINEAR, false);
        }
    }

    inline const float* wait_stage(
        pynq_llm::FpgaGemvDriver& drv, const UmdGroup& g, int stg, uint64_t t0,
        uint64_t ref[5][7], uint64_t& pl_us, int* tok_out
    ) const {
        if (stg == 48) {
            wait_argmax_honest(drv, tok_out, g.bsz, t0, ref[g.bsz][6], pl_us);
            return nullptr;
        }
        const int op = stg % 6;
        if (op == 4) {
            wait_u64_honest(drv, g.slot_id, t0, ref[g.bsz][4], pl_us);
            return nullptr;
        }
        return wait_m_honest(drv, g.slot_id, t0, ref[g.bsz][op], pl_us);
    }

    inline void run_ps_stage(
        pynq_llm::FpgaGemvDriver& drv, UmdGroup& g, int stg, const float* y,
        int src_len, uint64_t& ps_us
    ) {
        const int l = stg / 6, op = stg % 6;
        switch (op) {
            case 0: do_sa_fused(drv, g, y, l, ps_us); break;
            case 1: do_post_ln_fused(drv, g, y, ca_ln[l], ps_us); break;
            case 2: do_ca_fused(drv, g, y, l, src_len, ps_us); break;
            case 3: do_post_ln_fused(drv, g, y, fn_ln[l], ps_us); break;
            case 4: {
                uint64_t q0 = now_us();
                drv.stage_q8_output_to_x_slot(g.slot_id, g.slot_id, UMD_FFN, g.bsz);
                ps_us += now_us() - q0;
                break;
            }
            default: do_post_ln_fused(drv, g, y, (l + 1 < UMD_LAYERS) ? sa_ln[l + 1] : ln_final, ps_us); break;
        }
    }

    void finish_single_fpga(
        pynq_llm::FpgaGemvDriver& drv, UmdGroup& g, int start_stg, int src_len,
        int* next_tok, uint64_t& pl_us, uint64_t& ps_us, uint64_t ref[5][7]
    ) {
        if (start_stg == 0) prep_emb_stage(drv, g, ps_us);
        for (int stg = start_stg; stg <= 48; ++stg) {
            uint64_t t0 = launch_stage(drv, g, stg);
            const float* y = wait_stage(drv, g, stg, t0, ref, pl_us, next_tok);
            if (stg < 48) run_ps_stage(drv, g, stg, y, src_len, ps_us);
        }
    }

    void run_dual_ring(
        pynq_llm::FpgaGemvDriver& drv, const uint8_t* raw_enc, bool in_fp16,
        int n_items, int src_len, int max_steps, UmdGroup& g0, UmdGroup& g1,
        int& next_q, std::vector<std::vector<int32_t>>& out_seqs,
        uint64_t& pl_us, uint64_t& ps_us, uint64_t ref[5][7],
        uint32_t& steps_done, int tok0[4], int tok1[4]
    ) {
        auto commit_collect = [&](UmdGroup& g, const int* ntok, int* rb, int* ridx) -> int {
            int nr = 0;
            for (int b = 0; b < g.bsz; ++b) {
                if (g.dead[b]) continue;
                int nt = std::max(0, std::min(49999, ntok[b]));
                out_seqs[g.item_idx[b]].push_back(static_cast<int32_t>(nt));
                ++g.step[b];
                if (nt == 2 || g.step[b] >= max_steps) {
                    if (next_q < n_items) { rb[nr] = b; ridx[nr] = next_q++; ++nr; }
                    else { g.dead[b] = true; g.cur_tok[b] = 1; }
                } else g.cur_tok[b] = nt;
            }
            return nr;
        };
        auto run_to_cq = [&](UmdGroup& g, int l) {
            uint64_t t = launch_stage(drv, g, l * 6 + 0);
            const float* y = wait_stage(drv, g, l * 6 + 0, t, ref, pl_us, tok0);
            do_sa_fused(drv, g, y, l, ps_us);
            t = launch_stage(drv, g, l * 6 + 1);
            y = wait_stage(drv, g, l * 6 + 1, t, ref, pl_us, tok0);
            do_post_ln_fused(drv, g, y, ca_ln[l], ps_us);
        };
        prep_emb_stage(drv, g0, ps_us);
        uint64_t tw = launch_stage(drv, g0, 0);
        prep_emb_stage(drv, g1, ps_us);
        const float* yw = wait_stage(drv, g0, 0, tw, ref, pl_us, tok0);
        run_ps_stage(drv, g0, 0, yw, src_len, ps_us);
        for (int s = 1; s <= 3; ++s) {
            tw = launch_stage(drv, g0, s);
            yw = wait_stage(drv, g0, s, tw, ref, pl_us, tok0);
            run_ps_stage(drv, g0, s, yw, src_len, ps_us);
        }
        run_to_cq(g1, 0);

        int a_id = 0, l0 = 0, l1 = 0;
        while (true) {
            UmdGroup& A = (a_id == 0) ? g0 : g1;
            UmdGroup& B = (a_id == 0) ? g1 : g0;
            int& lA = (a_id == 0) ? l0 : l1;
            int& lB = (a_id == 0) ? l1 : l0;
            int* tokA = (a_id == 0) ? tok0 : tok1;
            int* tokB = (a_id == 0) ? tok1 : tok0;

            uint64_t tB = launch_stage(drv, B, lB * 6 + 2);
            const float* yB_cq = wait_stage(drv, B, lB * 6 + 2, tB, ref, pl_us, tokB);
            uint64_t tA = launch_stage(drv, A, lA * 6 + 4);
            if (ref[A.bsz][4] == 0) {
                wait_stage(drv, A, lA * 6 + 4, tA, ref, pl_us, tokA);
                do_ca_half(drv, B, yB_cq, lB, src_len, 0, ps_us);
            } else {
                do_ca_half(drv, B, yB_cq, lB, src_len, 0, ps_us);
                wait_stage(drv, A, lA * 6 + 4, tA, ref, pl_us, tokA);
            }
            { uint64_t q0 = now_us(); drv.stage_q8_output_to_x_slot(A.slot_id, A.slot_id, UMD_FFN, A.bsz); ps_us += now_us() - q0; }
            tA = launch_stage(drv, A, lA * 6 + 5);
            const float* yA_fc2 = nullptr;
            if (ref[A.bsz][5] == 0) {
                yA_fc2 = wait_stage(drv, A, lA * 6 + 5, tA, ref, pl_us, tokA);
                do_ca_half(drv, B, yB_cq, lB, src_len, 1, ps_us);
            } else {
                do_ca_half(drv, B, yB_cq, lB, src_len, 1, ps_us);
                yA_fc2 = wait_stage(drv, A, lA * 6 + 5, tA, ref, pl_us, tokA);
            }
            tB = launch_stage(drv, B, lB * 6 + 3);
            do_post_ln_fused(drv, A, yA_fc2, (lA + 1 < UMD_LAYERS) ? sa_ln[lA + 1] : ln_final, ps_us);
            const float* yB_co = wait_stage(drv, B, lB * 6 + 3, tB, ref, pl_us, tokB);
            if (lA + 1 < UMD_LAYERS) {
                ++lA;
                tA = launch_stage(drv, A, lA * 6 + 0);
                do_post_ln_fused(drv, B, yB_co, fn_ln[lB], ps_us);
                const float* yA = wait_stage(drv, A, lA * 6 + 0, tA, ref, pl_us, tokA);
                do_sa_fused(drv, A, yA, lA, ps_us);
                tA = launch_stage(drv, A, lA * 6 + 1);
                yA = wait_stage(drv, A, lA * 6 + 1, tA, ref, pl_us, tokA);
                do_post_ln_fused(drv, A, yA, ca_ln[lA], ps_us);
                a_id ^= 1;
                continue;
            }
            tA = launch_stage(drv, A, 48);
            do_post_ln_fused(drv, B, yB_co, fn_ln[lB], ps_us);
            wait_stage(drv, A, 48, tA, ref, pl_us, tokA);
            ++steps_done;
            int rb[4], ridx[4];
            int nr = commit_collect(A, tokA, rb, ridx);
            bool want_merge = (next_q >= n_items) && (A.live_count() + B.live_count() <= 4);
            if (nr == 0 && (!A.has_live() || want_merge)) {
                finish_single_fpga(drv, B, lB * 6 + 4, src_len, tokB, pl_us, ps_us, ref);
                ++steps_done;
                int rb2[4], ridx2[4];
                commit_collect(B, tokB, rb2, ridx2);
                break;
            }
            if (nr > 0) {
                uint8_t x_bak[3456];
                uint64_t b0 = now_us(); drv.read_raw_x_slot(B.slot_id, x_bak, sizeof(x_bak)); ps_us += now_us() - b0;
                for (int k = 0; k < nr; ++k) {
                    int b = rb[k];
                    A.item_idx[b] = ridx[k]; A.cur_tok[b] = 0; A.step[b] = 0; A.dead[b] = false;
                    self_kv[A.kv_slot[b]].reset(32);
                    prefill_one_slot(drv, raw_enc, in_fp16, ridx[k], A.kv_slot[b], src_len, true, pl_us, ps_us);
                }
                b0 = now_us(); drv.stage_raw_x_slot(B.slot_id, x_bak, sizeof(x_bak)); ps_us += now_us() - b0;
            }
            lA = 0;
            prep_emb_stage(drv, A, ps_us);
            run_to_cq(A, 0);
            a_id ^= 1;
        }
    }

    bool decode_queue(
        pynq_llm::FpgaGemvDriver& drv, const uint8_t* raw_enc, bool in_fp16,
        int n_items, int src_len, int max_steps, bool use_fpga,
        std::vector<std::vector<int32_t>>& out_seqs,
        uint32_t& out_pl_us, uint32_t& out_ps_us, uint32_t& out_steps
    ) {
        if (!loaded || n_items < 1 || n_items > UMD_MAX_QUEUE_N || src_len < 1 || src_len > UMD_MAX_SRC) return false;
        if (max_steps > UMD_MAX_T) max_steps = UMD_MAX_T;
        uint64_t pl_us = 0, ps_us = 0;
        uint64_t ref[5][7]{};
        out_seqs.assign(static_cast<size_t>(n_items), {});
        for (int i = 0; i < n_items; ++i) out_seqs[i].reserve(64);

        UmdGroup g0, g1;
        g0.slot_id = 0; for (int b = 0; b < 4; ++b) g0.kv_slot[b] = b;
        g1.slot_id = 1; for (int b = 0; b < 4; ++b) g1.kv_slot[b] = 4 + b;
        int next_q = 0;

        auto assign_lane = [&](UmdGroup& g, int b, int idx, const float* pre_f32 = nullptr) {
            g.item_idx[b] = idx; g.cur_tok[b] = 0; g.step[b] = 0; g.dead[b] = false;
            self_kv[g.kv_slot[b]].reset(32);
            prefill_one_slot(drv, raw_enc, in_fp16, idx, g.kv_slot[b], src_len, use_fpga, pl_us, ps_us, pre_f32);
        };
        g0.bsz = std::min(4, n_items);
        for (int b = 0; b < g0.bsz; ++b) assign_lane(g0, b, next_q++);
        if (use_fpga && next_q < n_items) {
            g1.bsz = std::min(4, n_items - next_q);
            for (int b = 0; b < g1.bsz; ++b) assign_lane(g1, b, next_q++);
        }

        auto commit_and_refill = [&](UmdGroup& g, const int* ntok) {
            for (int b = 0; b < g.bsz; ++b) {
                if (g.dead[b]) continue;
                int nt = std::max(0, std::min(49999, ntok[b]));
                out_seqs[g.item_idx[b]].push_back(static_cast<int32_t>(nt));
                ++g.step[b];
                if (nt == 2 || g.step[b] >= max_steps) {
                    if (next_q < n_items) assign_lane(g, b, next_q++);
                    else { g.dead[b] = true; g.cur_tok[b] = 1; }
                } else {
                    g.cur_tok[b] = nt;
                }
            }
        };

        auto try_tail_merge = [&]() {
            if (next_q < n_items || !g0.has_live() || !g1.has_live()) return;
            if (g0.live_count() + g1.live_count() > 4) return;
            uint64_t m0 = now_us();
            for (int b1 = 0; b1 < g1.bsz; ++b1) {
                if (g1.dead[b1]) continue;
                int dst = -1;
                for (int b0 = 0; b0 < g0.bsz; ++b0) if (g0.dead[b0]) { dst = b0; break; }
                if (dst < 0 && g0.bsz < 4) dst = g0.bsz++;
                if (dst < 0) break;
                std::swap(g0.kv_slot[dst], g1.kv_slot[b1]);
                g0.item_idx[dst] = g1.item_idx[b1]; g0.cur_tok[dst] = g1.cur_tok[b1];
                g0.step[dst] = g1.step[b1]; g0.dead[dst] = false;
                g1.dead[b1] = true;
            }
            if (!g1.has_live()) g1.bsz = 0;
            ps_us += now_us() - m0;
        };

        uint32_t steps_done = 0;
        int tok0[4] = {2, 2, 2, 2}, tok1[4] = {2, 2, 2, 2};
        while (g0.has_live() || g1.has_live()) {
            try_tail_merge();
            if (use_fpga && g0.has_live() && g1.has_live()) {
                run_dual_ring(drv, raw_enc, in_fp16, n_items, src_len, max_steps,
                              g0, g1, next_q, out_seqs, pl_us, ps_us, ref, steps_done, tok0, tok1);
            } else {
                UmdGroup& ag = g0.has_live() ? g0 : g1;
                if (use_fpga) finish_single_fpga(drv, ag, 0, src_len, tok0, pl_us, ps_us, ref);
                else step_single_group_arm(drv, ag, src_len, tok0, pl_us, ps_us);
                steps_done += 1;
                commit_and_refill(ag, tok0);
            }
        }
        out_pl_us = static_cast<uint32_t>(pl_us);
        out_ps_us = static_cast<uint32_t>(ps_us);
        out_steps = steps_done;
        return true;
    }
};
#endif

} // namespace fpga_tensor
