#pragma once

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "fpga_gemv_driver.hpp"
#include "gemv_backend.hpp"
#include "protocol.hpp"

namespace pynq_llm {

constexpr uint32_t MAGIC_Q8 = 0x38514E50u;

struct ModelConfig {
    int dim = 0;
    int hidden_dim = 0;
    int n_layers = 0;
    int n_heads = 0;
    int n_kv_heads = 0;
    int vocab_size = 0;
    int seq_len = 0;
    bool shared_weights = true;
    int head_size() const { return dim / n_heads; }
    int kv_dim() const { return (dim * n_kv_heads) / n_heads; }
};

struct Q8Weights {
    std::vector<uint8_t> raw;
    float* rms_att = nullptr;
    float* rms_ffn = nullptr;
    float* rms_final = nullptr;
    Q8Tensor token_emb;
    Q8Tensor wq, wk, wv, wo;
    Q8Tensor w1, w2, w3;
    Q8Tensor wcls;
    bool loaded = false;
};

struct Fp32Weights {
    std::vector<float> raw;
    float* token_emb = nullptr;
    float* rms_att = nullptr;
    float* wq = nullptr;
    float* wk = nullptr;
    float* wv = nullptr;
    float* wo = nullptr;
    float* rms_ffn = nullptr;
    float* w1 = nullptr;
    float* w2 = nullptr;
    float* w3 = nullptr;
    float* rms_final = nullptr;
    float* wcls = nullptr;
    bool loaded = false;
};

class LlamaDecodeEngine {
public:
    ModelConfig cfg;
    Fp32Weights fp32;
    Q8Weights q8;

    void load_fp32(const std::string& path) {
        std::ifstream f(path, std::ios::binary | std::ios::ate);
        if (!f) throw std::runtime_error("Cannot open FP32 model: " + path);
        size_t sz = static_cast<size_t>(f.tellg());
        f.seekg(0);
        int hdr[7];
        f.read(reinterpret_cast<char*>(hdr), sizeof(hdr));
        ModelConfig c;
        c.dim = hdr[0];
        c.hidden_dim = hdr[1];
        c.n_layers = hdr[2];
        c.n_heads = hdr[3];
        c.n_kv_heads = hdr[4];
        c.shared_weights = hdr[5] > 0;
        c.vocab_size = std::abs(hdr[5]);
        c.seq_len = hdr[6];
        cfg = c;

        size_t nfloats = (sz - sizeof(hdr)) / sizeof(float);
        fp32.raw.resize(nfloats);
        f.read(reinterpret_cast<char*>(fp32.raw.data()), nfloats * sizeof(float));

        float* p = fp32.raw.data();
        int kv_dim = c.kv_dim();
        int head_size = c.head_size();
        fp32.token_emb = p; p += static_cast<size_t>(c.vocab_size) * c.dim;
        fp32.rms_att   = p; p += static_cast<size_t>(c.n_layers) * c.dim;
        fp32.wq        = p; p += static_cast<size_t>(c.n_layers) * c.dim * c.dim;
        fp32.wk        = p; p += static_cast<size_t>(c.n_layers) * kv_dim * c.dim;
        fp32.wv        = p; p += static_cast<size_t>(c.n_layers) * kv_dim * c.dim;
        fp32.wo        = p; p += static_cast<size_t>(c.n_layers) * c.dim * c.dim;
        fp32.rms_ffn   = p; p += static_cast<size_t>(c.n_layers) * c.dim;
        fp32.w1        = p; p += static_cast<size_t>(c.n_layers) * c.hidden_dim * c.dim;
        fp32.w2        = p; p += static_cast<size_t>(c.n_layers) * c.dim * c.hidden_dim;
        fp32.w3        = p; p += static_cast<size_t>(c.n_layers) * c.hidden_dim * c.dim;
        fp32.rms_final = p; p += c.dim;
        p += static_cast<size_t>(c.seq_len) * (head_size / 2) * 2;
        fp32.wcls = c.shared_weights ? fp32.token_emb : p;
        fp32.loaded = true;
        init_state();
    }

    void load_q8(const std::string& path) {
        std::ifstream f(path, std::ios::binary | std::ios::ate);
        if (!f) throw std::runtime_error("Cannot open Q8 model: " + path);
        size_t sz = static_cast<size_t>(f.tellg());
        f.seekg(0);
        int hdr[10];
        f.read(reinterpret_cast<char*>(hdr), sizeof(hdr));
        if (static_cast<uint32_t>(hdr[0]) != MAGIC_Q8) {
            throw std::runtime_error("Invalid Q8 magic in " + path);
        }
        ModelConfig c;
        c.dim = hdr[2];
        c.hidden_dim = hdr[3];
        c.n_layers = hdr[4];
        c.n_heads = hdr[5];
        c.n_kv_heads = hdr[6];
        c.shared_weights = hdr[7] > 0;
        c.vocab_size = std::abs(hdr[7]);
        c.seq_len = hdr[8];
        if (hdr[9] != Q8_GS) throw std::runtime_error("Unsupported Q8 group size");
        cfg = c;

        q8.raw.resize(sz - sizeof(hdr));
        f.read(reinterpret_cast<char*>(q8.raw.data()), q8.raw.size());

        uint8_t* ptr = q8.raw.data();
        auto take_f32 = [&](size_t n) -> float* {
            float* res = reinterpret_cast<float*>(ptr);
            ptr += n * sizeof(float);
            return res;
        };
        auto take_qt = [&](size_t n) -> Q8Tensor {
            Q8Tensor t;
            t.q = reinterpret_cast<int8_t*>(ptr);
            ptr += n;
            t.s = reinterpret_cast<float*>(ptr);
            ptr += (n / Q8_GS) * sizeof(float);
            return t;
        };

        int kv_dim = c.kv_dim();
        q8.rms_att   = take_f32(static_cast<size_t>(c.n_layers) * c.dim);
        q8.rms_ffn   = take_f32(static_cast<size_t>(c.n_layers) * c.dim);
        q8.rms_final = take_f32(c.dim);
        q8.token_emb = take_qt(static_cast<size_t>(c.vocab_size) * c.dim);
        q8.wq        = take_qt(static_cast<size_t>(c.n_layers) * c.dim * c.dim);
        q8.wk        = take_qt(static_cast<size_t>(c.n_layers) * kv_dim * c.dim);
        q8.wv        = take_qt(static_cast<size_t>(c.n_layers) * kv_dim * c.dim);
        q8.wo        = take_qt(static_cast<size_t>(c.n_layers) * c.dim * c.dim);
        q8.w1        = take_qt(static_cast<size_t>(c.n_layers) * c.hidden_dim * c.dim);
        q8.w2        = take_qt(static_cast<size_t>(c.n_layers) * c.dim * c.hidden_dim);
        q8.w3        = take_qt(static_cast<size_t>(c.n_layers) * c.hidden_dim * c.dim);
        q8.wcls      = c.shared_weights ? q8.token_emb : take_qt(static_cast<size_t>(c.vocab_size) * c.dim);
        q8.loaded = true;
        init_state();
    }

    void load_kv_layer_from_buffer(int layer, const uint8_t* buf, int prompt_len, bool is_fp16) {
        const int kv_dim = cfg.kv_dim();
        const size_t layer_elems = static_cast<size_t>(prompt_len) * kv_dim;
        float* k_dst = key_cache_.data() + static_cast<size_t>(layer) * cfg.seq_len * kv_dim;
        float* v_dst = val_cache_.data() + static_cast<size_t>(layer) * cfg.seq_len * kv_dim;
        if (is_fp16) {
            const uint16_t* src = reinterpret_cast<const uint16_t*>(buf);
            for (size_t i = 0; i < layer_elems; ++i) k_dst[i] = fp16_to_fp32(*src++);
            for (size_t i = 0; i < layer_elems; ++i) v_dst[i] = fp16_to_fp32(*src++);
        } else {
            const float* src = reinterpret_cast<const float*>(buf);
            std::memcpy(k_dst, src, layer_elems * sizeof(float));
            std::memcpy(v_dst, src + layer_elems, layer_elems * sizeof(float));
        }
    }

    void load_kv_from_buffer(const uint8_t* buf, int prompt_len, bool is_fp16) {
        const int kv_dim = cfg.kv_dim();
        const size_t layer_elems = static_cast<size_t>(prompt_len) * kv_dim;
        if (is_fp16) {
            const uint16_t* src = reinterpret_cast<const uint16_t*>(buf);
            for (int l = 0; l < cfg.n_layers; ++l) {
                float* k_dst = key_cache_.data() + static_cast<size_t>(l) * cfg.seq_len * kv_dim;
                float* v_dst = val_cache_.data() + static_cast<size_t>(l) * cfg.seq_len * kv_dim;
                for (size_t i = 0; i < layer_elems; ++i) k_dst[i] = fp16_to_fp32(*src++);
                for (size_t i = 0; i < layer_elems; ++i) v_dst[i] = fp16_to_fp32(*src++);
            }
        } else {
            const float* src = reinterpret_cast<const float*>(buf);
            for (int l = 0; l < cfg.n_layers; ++l) {
                float* k_dst = key_cache_.data() + static_cast<size_t>(l) * cfg.seq_len * kv_dim;
                float* v_dst = val_cache_.data() + static_cast<size_t>(l) * cfg.seq_len * kv_dim;
                std::memcpy(k_dst, src, layer_elems * sizeof(float));
                src += layer_elems;
                std::memcpy(v_dst, src, layer_elems * sizeof(float));
                src += layer_elems;
            }
        }
    }

    const float* forward_layers_only(int token, int pos, bool use_int8, bool use_fpga, uint32_t& backend_used) {
        const bool run_q8 = use_int8 && q8.loaded;
        const bool run_fpga = run_q8 && use_fpga && (fpga_gemv_hook() != nullptr);
        backend_used = run_fpga ? BACKEND_FPGA_PL_GEMV
                                : (run_q8 ? BACKEND_ARM_INT8_NEON : BACKEND_ARM_FP32);

        const int dim = cfg.dim;
        const int kv_dim = cfg.kv_dim();
        const int kv_mul = cfg.n_heads / cfg.n_kv_heads;
        const int head_size = cfg.head_size();
        const int half_hs = head_size >> 1;
        const int hd = cfg.hidden_dim;
        const float* cos_row = rope_cos_.data() + static_cast<size_t>(pos) * half_hs;
        const float* sin_row = rope_sin_.data() + static_cast<size_t>(pos) * half_hs;
        const float inv_sqrt_hs = 1.0f / std::sqrt(static_cast<float>(head_size));

        if (run_q8) {
            const int g_per_row = dim >> 5;
            const int8_t* eq = q8.token_emb.q + static_cast<size_t>(token) * dim;
            const float* es = q8.token_emb.s + static_cast<size_t>(token) * g_per_row;
            for (int g = 0; g < g_per_row; ++g) {
                float sc = es[g];
                for (int k = 0; k < Q8_GS; ++k) x_[g * Q8_GS + k] = eq[g * Q8_GS + k] * sc;
            }
        } else {
            std::memcpy(x_.data(), fp32.token_emb + static_cast<size_t>(token) * dim, dim * sizeof(float));
        }

        auto apply_rope_vec = [&](float* vec, int len) {
            for (int i = 0; i < len; i += 2) {
                int p = (i % head_size) >> 1;
                float fcr = cos_row[p];
                float fci = sin_row[p];
                float v0 = vec[i];
                float v1 = vec[i + 1];
                vec[i]     = v0 * fcr - v1 * fci;
                vec[i + 1] = v0 * fci + v1 * fcr;
            }
        };

        auto compute_qk_softmax_av_prefix = [&](size_t loff, int t_av_end) {
            #pragma omp parallel for schedule(static) if(pos >= 8)
            for (int h = 0; h < cfg.n_heads; ++h) {
                const float* qh = q_.data() + h * head_size;
                float* att = att_.data() + h * cfg.seq_len;
                const int kv_h = h / kv_mul;
                const float* k_base = key_cache_.data() + loff + kv_h * head_size;
                const float* v_base = val_cache_.data() + loff + kv_h * head_size;
                for (int t = 0; t <= pos; ++t) {
                    const float* kt = k_base + static_cast<size_t>(t) * kv_dim;
                    att[t] = dot_f32_neon(qh, kt, head_size) * inv_sqrt_hs;
                }
                softmax(att, pos + 1);
                float* out_h = xb_.data() + h * head_size;
                std::memset(out_h, 0, head_size * sizeof(float));
                for (int t = 0; t < t_av_end; ++t) {
                    axpy_f32_neon(out_h, v_base + static_cast<size_t>(t) * kv_dim, att[t], head_size);
                }
            }
        };

        auto finish_av_last_pos = [&](const float* v_cur) {
            for (int h = 0; h < cfg.n_heads; ++h) {
                const float w_last = att_[static_cast<size_t>(h) * cfg.seq_len + pos];
                const int kv_h = h / kv_mul;
                axpy_f32_neon(xb_.data() + h * head_size, v_cur + kv_h * head_size, w_last, head_size);
            }
        };

        const float* rms_att_base = run_q8 ? q8.rms_att : fp32.rms_att;
        const float* rms_ffn_base = run_q8 ? q8.rms_ffn : fp32.rms_ffn;
        const float* rms_fin_base = run_q8 ? q8.rms_final : fp32.rms_final;

        for (int l = 0; l < cfg.n_layers; ++l) {
            rmsnorm(xb_.data(), x_.data(), rms_att_base + static_cast<size_t>(l) * dim, dim);

            const size_t loff = static_cast<size_t>(l) * cfg.seq_len * kv_dim;
            float* k_ptr = key_cache_.data() + loff + static_cast<size_t>(pos) * kv_dim;
            float* v_ptr = val_cache_.data() + loff + static_cast<size_t>(pos) * kv_dim;

#ifdef USE_PYNQ_FPGA_CMA
            if (run_fpga) {
                auto& drv = FpgaGemvDriver::instance();
                auto sub = [](const Q8Tensor& t, size_t off) {
                    return Q8Tensor{t.q + off, t.s + off / Q8_GS};
                };

                // Stage xb ONCE for Wq, Wk, Wv
                quantize_vec_q8(xb_.data(), dim, xq_.data(), xs_.data());
                drv.stage_input_x(xq_.data(), xs_.data(), dim);

                // 1. Wq on FPGA
                drv.launch_async(sub(q8.wq, static_cast<size_t>(l) * dim * dim), dim, dim);
                drv.wait_done(q_.data());

                // 2. Wk on FPGA || RoPE(q) on ARM (100% overlapped!)
                drv.launch_async(sub(q8.wk, static_cast<size_t>(l) * kv_dim * dim), dim, kv_dim);
                apply_rope_vec(q_.data(), dim);
                drv.wait_done(k_ptr);

                // 3. Wv on FPGA || RoPE(k) + 2-Core Fused (Q*K^T + Softmax + A*V[0..pos-1]) on ARM!
                drv.launch_async(sub(q8.wv, static_cast<size_t>(l) * kv_dim * dim), dim, kv_dim);
                apply_rope_vec(k_ptr, kv_dim);
                compute_qk_softmax_av_prefix(loff, pos);
                drv.wait_done(v_ptr);

                // 4. Add only final t=pos V term (<2 us) -> Wo on FPGA
                finish_av_last_pos(v_ptr);
                quantize_vec_q8(xb_.data(), dim, xq_.data(), xs_.data());
                drv.stage_input_x(xq_.data(), xs_.data(), dim);
                drv.launch_async(sub(q8.wo, static_cast<size_t>(l) * dim * dim), dim, dim);
                const float* wo_ptr = drv.wait_done(nullptr);
                add_f32_neon(x_.data(), wo_ptr, dim);

                // 5. FFN: RMSNorm + stage xb ONCE -> W1 on FPGA
                rmsnorm(xb_.data(), x_.data(), rms_ffn_base + static_cast<size_t>(l) * dim, dim);
                quantize_vec_q8(xb_.data(), dim, xq_.data(), xs_.data());
                drv.stage_input_x(xq_.data(), xs_.data(), dim);
                drv.launch_async(sub(q8.w1, static_cast<size_t>(l) * hd * dim), dim, hd);
                drv.wait_done(hb_.data());

                // 6. W3 on FPGA || SiLU(hb) on ARM (100% overlapped!)
                drv.launch_async(sub(q8.w3, static_cast<size_t>(l) * hd * dim), dim, hd);
                for (int i = 0; i < hd; ++i) {
                    float v = hb_[i];
                    hb_[i] = v / (1.0f + fast_expf(-v));
                }
                const float* w3_ptr = drv.wait_done(nullptr);
                mul_f32_neon(hb_.data(), w3_ptr, hd);

                // 7. W2 on FPGA
                quantize_vec_q8(hb_.data(), hd, xq_.data(), xs_.data());
                drv.stage_input_x(xq_.data(), xs_.data(), hd);
                drv.launch_async(sub(q8.w2, static_cast<size_t>(l) * dim * hd), hd, dim);
                const float* w2_ptr = drv.wait_done(nullptr);
                add_f32_neon(x_.data(), w2_ptr, dim);
                continue;
            }
#endif
            // CPU Software path (ARM INT8 NEON or ARM FP32)
            if (run_q8) {
                auto sub = [](const Q8Tensor& t, size_t off) {
                    return Q8Tensor{t.q + off, t.s + off / Q8_GS};
                };
                quantize_vec_q8(xb_.data(), dim, xq_.data(), xs_.data());
                matmul_q80_neon(q_.data(), xq_.data(), xs_.data(), sub(q8.wq, static_cast<size_t>(l) * dim * dim), dim, dim);
                matmul_q80_neon(k_ptr,     xq_.data(), xs_.data(), sub(q8.wk, static_cast<size_t>(l) * kv_dim * dim), dim, kv_dim);
                matmul_q80_neon(v_ptr,     xq_.data(), xs_.data(), sub(q8.wv, static_cast<size_t>(l) * kv_dim * dim), dim, kv_dim);
                apply_rope_vec(q_.data(), dim);
                apply_rope_vec(k_ptr, kv_dim);
                compute_qk_softmax_av_prefix(loff, pos + 1);
                quantize_vec_q8(xb_.data(), dim, xq_.data(), xs_.data());
                matmul_q80_neon(xb2_.data(), xq_.data(), xs_.data(), sub(q8.wo, static_cast<size_t>(l) * dim * dim), dim, dim);
                add_f32_neon(x_.data(), xb2_.data(), dim);

                rmsnorm(xb_.data(), x_.data(), rms_ffn_base + static_cast<size_t>(l) * dim, dim);
                quantize_vec_q8(xb_.data(), dim, xq_.data(), xs_.data());
                matmul_q80_neon(hb_.data(),  xq_.data(), xs_.data(), sub(q8.w1, static_cast<size_t>(l) * hd * dim), dim, hd);
                matmul_q80_neon(hb2_.data(), xq_.data(), xs_.data(), sub(q8.w3, static_cast<size_t>(l) * hd * dim), dim, hd);
                for (int i = 0; i < hd; ++i) {
                    float v = hb_[i];
                    hb_[i] = (v / (1.0f + fast_expf(-v))) * hb2_[i];
                }
                quantize_vec_q8(hb_.data(), hd, xq_.data(), xs_.data());
                matmul_q80_neon(xb_.data(), xq_.data(), xs_.data(), sub(q8.w2, static_cast<size_t>(l) * dim * hd), hd, dim);
                add_f32_neon(x_.data(), xb_.data(), dim);
            } else {
                matmul_fp32_cpu(q_.data(), xb_.data(), fp32.wq + static_cast<size_t>(l) * dim * dim, dim, dim);
                matmul_fp32_cpu(k_ptr,     xb_.data(), fp32.wk + static_cast<size_t>(l) * kv_dim * dim, dim, kv_dim);
                matmul_fp32_cpu(v_ptr,     xb_.data(), fp32.wv + static_cast<size_t>(l) * kv_dim * dim, dim, kv_dim);
                apply_rope_vec(q_.data(), dim);
                apply_rope_vec(k_ptr, kv_dim);
                compute_qk_softmax_av_prefix(loff, pos + 1);
                matmul_fp32_cpu(xb2_.data(), xb_.data(), fp32.wo + static_cast<size_t>(l) * dim * dim, dim, dim);
                add_f32_neon(x_.data(), xb2_.data(), dim);

                rmsnorm(xb_.data(), x_.data(), rms_ffn_base + static_cast<size_t>(l) * dim, dim);
                matmul_fp32_cpu(hb_.data(),  xb_.data(), fp32.w1 + static_cast<size_t>(l) * hd * dim, dim, hd);
                matmul_fp32_cpu(hb2_.data(), xb_.data(), fp32.w3 + static_cast<size_t>(l) * hd * dim, dim, hd);
                for (int i = 0; i < hd; ++i) {
                    float v = hb_[i];
                    hb_[i] = (v / (1.0f + std::exp(-v))) * hb2_[i];
                }
                matmul_fp32_cpu(xb_.data(), hb_.data(), fp32.w2 + static_cast<size_t>(l) * dim * hd, hd, dim);
                add_f32_neon(x_.data(), xb_.data(), dim);
            }
        }

        rmsnorm(x_.data(), x_.data(), rms_fin_base, dim);
        return x_.data();
    }

    int forward_step(int token, int pos, bool use_int8, bool use_fpga, uint32_t& backend_used) {
        const float* hidden = forward_layers_only(token, pos, use_int8, use_fpga, backend_used);
        const bool run_q8 = use_int8 && q8.loaded;
        const bool run_fpga = run_q8 && use_fpga && (fpga_gemv_hook() != nullptr);
        const float* logits_ptr = logits_.data();
        if (run_q8) {
            quantize_vec_q8(hidden, cfg.dim, xq_.data(), xs_.data());
#ifdef USE_PYNQ_FPGA_CMA
            if (run_fpga) {
                auto& drv = FpgaGemvDriver::instance();
                drv.stage_input_x(xq_.data(), xs_.data(), cfg.dim);
                if (drv.launch_async(q8.wcls, cfg.dim, cfg.vocab_size, true)) {
                    return drv.wait_argmax(); // Zero DDR3 writeback, zero cache invalidate, zero ARM scan!
                }
            }
#endif
            matmul_q80_neon(logits_.data(), xq_.data(), xs_.data(), q8.wcls, cfg.dim, cfg.vocab_size);
        } else {
            matmul_fp32_cpu(logits_.data(), hidden, fp32.wcls, cfg.dim, cfg.vocab_size);
        }

        int best = 0;
        float best_v = logits_ptr[0];
        for (int i = 1; i < cfg.vocab_size; ++i) {
            if (logits_ptr[i] > best_v) {
                best_v = logits_ptr[i];
                best = i;
            }
        }
        return best;
    }

private:
    std::vector<float> x_, xb_, xb2_, hb_, hb2_, q_, att_, logits_;
    std::vector<float> key_cache_, val_cache_;
    std::vector<float> rope_cos_, rope_sin_;
    std::vector<int8_t> xq_;
    std::vector<float> xs_;

    void init_state() {
        int max_in = std::max(cfg.dim, cfg.hidden_dim);
        x_.assign(cfg.dim, 0.0f);
        xb_.assign(cfg.dim, 0.0f);
        xb2_.assign(cfg.dim, 0.0f);
        hb_.assign(cfg.hidden_dim, 0.0f);
        hb2_.assign(cfg.hidden_dim, 0.0f);
        q_.assign(cfg.dim, 0.0f);
        att_.assign(static_cast<size_t>(cfg.n_heads) * cfg.seq_len, 0.0f);
        logits_.assign(cfg.vocab_size, 0.0f);
        key_cache_.assign(static_cast<size_t>(cfg.n_layers) * cfg.seq_len * cfg.kv_dim(), 0.0f);
        val_cache_.assign(static_cast<size_t>(cfg.n_layers) * cfg.seq_len * cfg.kv_dim(), 0.0f);
        xq_.assign(max_in, 0);
        xs_.assign(max_in / Q8_GS, 1.0f);

        // Precompute RoPE cos/sin tables ONCE at startup (eliminates 864 pow/cos/sin calls per token!)
        const int hs = cfg.head_size();
        const int half_hs = hs >> 1;
        rope_cos_.resize(static_cast<size_t>(cfg.seq_len) * half_hs);
        rope_sin_.resize(static_cast<size_t>(cfg.seq_len) * half_hs);
        for (int p = 0; p < cfg.seq_len; ++p) {
            for (int k = 0; k < half_hs; ++k) {
                float freq = 1.0f / std::pow(10000.0f, (2 * k) / static_cast<float>(hs));
                float angle = p * freq;
                rope_cos_[static_cast<size_t>(p) * half_hs + k] = std::cos(angle);
                rope_sin_[static_cast<size_t>(p) * half_hs + k] = std::sin(angle);
            }
        }
    }

    static inline float fast_expf(float x) {
        // Range-reduced degree-4 minimax approximation, relative error < 1e-4 on [-12, 12]
        if (x < -20.0f) return 0.0f;
        if (x > 20.0f) return std::exp(x);
        const float ln2_inv = 1.44269504089f;
        const float ln2 = 0.69314718056f;
        float kf = std::floor(x * ln2_inv + 0.5f);
        int k = static_cast<int>(kf);
        float r = x - kf * ln2;
        float poly = 1.0f + r * (1.0f + r * (0.5f + r * (0.16666667f + r * 0.04166667f)));
        uint32_t exp_bits = static_cast<uint32_t>(k + 127) << 23;
        float pow2k;
        std::memcpy(&pow2k, &exp_bits, 4);
        return poly * pow2k;
    }

    static inline float dot_f32_neon(const float* a, const float* b, int n) {
        int i = 0;
        float sum = 0.0f;
#ifdef __ARM_NEON
        float32x4_t acc = vdupq_n_f32(0.0f);
        for (; i + 3 < n; i += 4) {
            acc = vmlaq_f32(acc, vld1q_f32(a + i), vld1q_f32(b + i));
        }
        float32x2_t s2 = vadd_f32(vget_low_f32(acc), vget_high_f32(acc));
        sum = vget_lane_f32(vpadd_f32(s2, s2), 0);
#endif
        for (; i < n; ++i) sum += a[i] * b[i];
        return sum;
    }

    static inline void axpy_f32_neon(float* y, const float* x, float a, int n) {
        int i = 0;
#ifdef __ARM_NEON
        float32x4_t va = vdupq_n_f32(a);
        for (; i + 3 < n; i += 4) {
            vst1q_f32(y + i, vmlaq_f32(vld1q_f32(y + i), vld1q_f32(x + i), va));
        }
#endif
        for (; i < n; ++i) y[i] += a * x[i];
    }

    static inline void add_f32_neon(float* dst, const float* src, int n) {
        int i = 0;
#ifdef __ARM_NEON
        for (; i + 3 < n; i += 4) {
            vst1q_f32(dst + i, vaddq_f32(vld1q_f32(dst + i), vld1q_f32(src + i)));
        }
#endif
        for (; i < n; ++i) dst[i] += src[i];
    }

    static inline void mul_f32_neon(float* dst, const float* src, int n) {
        int i = 0;
#ifdef __ARM_NEON
        for (; i + 3 < n; i += 4) {
            vst1q_f32(dst + i, vmulq_f32(vld1q_f32(dst + i), vld1q_f32(src + i)));
        }
#endif
        for (; i < n; ++i) dst[i] *= src[i];
    }

    static void rmsnorm(float* o, const float* x, const float* w, int n) {
        float ss = dot_f32_neon(x, x, n);
        ss = 1.0f / std::sqrt(ss / n + 1e-5f);
        int i = 0;
#ifdef __ARM_NEON
        float32x4_t vss = vdupq_n_f32(ss);
        for (; i + 3 < n; i += 4) {
            vst1q_f32(o + i, vmulq_f32(vld1q_f32(w + i), vmulq_f32(vld1q_f32(x + i), vss)));
        }
#endif
        for (; i < n; ++i) o[i] = w[i] * (ss * x[i]);
    }

    static void softmax(float* x, int n) {
        float maxv = x[0];
        for (int i = 1; i < n; ++i) if (x[i] > maxv) maxv = x[i];
        float sum = 0.0f;
        for (int i = 0; i < n; ++i) {
            x[i] = fast_expf(x[i] - maxv);
            sum += x[i];
        }
        float inv = 1.0f / sum;
        for (int i = 0; i < n; ++i) x[i] *= inv;
    }
};

} // namespace pynq_llm
