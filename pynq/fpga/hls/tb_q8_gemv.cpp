#include "q8_gemv_accel.hpp"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

static uint32_t f2u(float f) { uint32_t u; std::memcpy(&u, &f, 4); return u; }
static uint16_t f2bf16(float f) { return static_cast<uint16_t>((f2u(f) + 0x7FFFu) >> 16); }
static float bf162f(uint16_t h) { uint32_t u = static_cast<uint32_t>(h) << 16; float f; std::memcpy(&f, &u, 4); return f; }

static float ref_gelu(float x) {
    return 0.5f * x * (1.0f + std::erf(x * 0.7071067811865475f));
}
static float ref_silu(float x) {
    return x / (1.0f + std::exp(-x));
}

static void quant_q8(const float* src, int n, std::vector<int8_t>& q, std::vector<float>& s) {
    int ng = n / 32;
    q.assign(n, 0);
    s.assign(ng, 0.0f);
    for (int g = 0; g < ng; ++g) {
        float m = 0.0f;
        for (int k = 0; k < 32; ++k) m = std::max(m, std::fabs(src[g * 32 + k]));
        float sc = (m > 0.0f) ? (m / 127.0f) : 0.0f;
        float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
        s[g] = sc;
        for (int k = 0; k < 32; ++k) {
            int v = static_cast<int>(std::lround(src[g * 32 + k] * inv));
            q[g * 32 + k] = static_cast<int8_t>(std::max(-127, std::min(127, v)));
        }
    }
}

static void quant_w4(const float* src, int n, std::vector<int8_t>& q, std::vector<uint16_t>& s_bf16) {
    int ng = n / 32;
    q.assign(n, 0);
    s_bf16.assign(ng, 0);
    for (int g = 0; g < ng; ++g) {
        float m = 0.0f;
        for (int k = 0; k < 32; ++k) m = std::max(m, std::fabs(src[g * 32 + k]));
        float sc_f = (m > 0.0f) ? (m / 7.0f) : 0.0f;
        uint16_t sb = f2bf16(sc_f);
        float sc = bf162f(sb);
        float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
        s_bf16[g] = sb;
        for (int k = 0; k < 32; ++k) {
            int v = static_cast<int>(std::lround(src[g * 32 + k] * inv));
            q[g * 32 + k] = static_cast<int8_t>(std::max(-7, std::min(7, v)));
        }
    }
}

static std::vector<ap_uint<64>> pack_x_q8(const std::vector<float>& x, int b_sz, int n) {
    int ng = n / 32, sw = (ng + 1) / 2, ww = n / 8;
    std::vector<ap_uint<64>> out(b_sz * (sw + ww), 0);
    for (int b = 0; b < b_sz; ++b) {
        std::vector<int8_t> q; std::vector<float> s;
        quant_q8(x.data() + b * n, n, q, s);
        int base = b * (sw + ww);
        for (int i = 0; i < sw; ++i) {
            ap_uint<64> w = f2u(s[i * 2]);
            if (i * 2 + 1 < ng) w |= (ap_uint<64>(f2u(s[i * 2 + 1])) << 32);
            out[base + i] = w;
        }
        for (int i = 0; i < ww; ++i) {
            ap_uint<64> w = 0;
            for (int k = 0; k < 8; ++k) w.range(8 * k + 7, 8 * k) = static_cast<uint8_t>(q[i * 8 + k]);
            out[base + sw + i] = w;
        }
    }
    return out;
}

static void pack_w_ch(
    const std::vector<float>& wf, int n, int d, bool w4,
    std::vector<ap_uint<64>> w_ch[4]
) {
    int rpc = d / 4, ng = n / 32;
    int sw = w4 ? ((ng + 3) / 4) : ((ng + 1) / 2);
    int ww = w4 ? (n / 16) : (n / 8);
    int rs = sw + ww;
    for (int ch = 0; ch < 4; ++ch) {
        w_ch[ch].assign(rpc * rs, 0);
        for (int r = 0; r < rpc; ++r) {
            const float* row = wf.data() + (ch * rpc + r) * n;
            int base = r * rs;
            if (w4) {
                std::vector<int8_t> q; std::vector<uint16_t> sb;
                quant_w4(row, n, q, sb);
                for (int i = 0; i < sw; ++i) {
                    ap_uint<64> w = 0;
                    for (int k = 0; k < 4; ++k)
                        if (i * 4 + k < ng) w.range(16 * k + 15, 16 * k) = sb[i * 4 + k];
                    w_ch[ch][base + i] = w;
                }
                for (int i = 0; i < ww; ++i) {
                    ap_uint<64> w = 0;
                    for (int k = 0; k < 16; ++k)
                        w.range(4 * k + 3, 4 * k) = static_cast<ap_uint<4>>(ap_int<4>(q[i * 16 + k]));
                    w_ch[ch][base + sw + i] = w;
                }
            } else {
                std::vector<int8_t> q; std::vector<float> s;
                quant_q8(row, n, q, s);
                for (int i = 0; i < sw; ++i) {
                    ap_uint<64> w = f2u(s[i * 2]);
                    if (i * 2 + 1 < ng) w |= (ap_uint<64>(f2u(s[i * 2 + 1])) << 32);
                    w_ch[ch][base + i] = w;
                }
                for (int i = 0; i < ww; ++i) {
                    ap_uint<64> w = 0;
                    for (int k = 0; k < 8; ++k) w.range(8 * k + 7, 8 * k) = static_cast<uint8_t>(q[i * 8 + k]);
                    w_ch[ch][base + sw + i] = w;
                }
            }
        }
    }
}

static std::vector<ap_uint<64>> pack_bias(const std::vector<float>& b) {
    std::vector<ap_uint<64>> out(b.size() / 2, 0);
    for (size_t i = 0; i < out.size(); ++i)
        out[i] = ap_uint<64>(f2u(b[i * 2])) | (ap_uint<64>(f2u(b[i * 2 + 1])) << 32);
    return out;
}

static std::vector<float> unpack_y_fp32(std::vector<ap_uint<64>> y_ch[4], int b_sz, int d) {
    int rpc = d / 4;
    std::vector<float> out(b_sz * d, 0.0f);
    for (int ch = 0; ch < 4; ++ch) {
        for (int r = 0; r < rpc; ++r) {
            for (int b = 0; b < b_sz; ++b) {
                int idx = r * b_sz + b;
                uint32_t bits = static_cast<uint32_t>((idx & 1) == 0 ? y_ch[ch][idx >> 1].range(31, 0)
                                                                     : y_ch[ch][idx >> 1].range(63, 32));
                float v; std::memcpy(&v, &bits, 4);
                out[b * d + ch * rpc + r] = v;
            }
        }
    }
    return out;
}

static std::vector<ap_uint<64>> stitch_q8_y_to_x(std::vector<ap_uint<64>> y_ch[4], int b_sz, int d) {
    int rpc = d / 4, grps_ch = rpc / 32, ng = d / 32;
    int sw = (ng + 1) / 2, ww = d / 8;
    std::vector<ap_uint<64>> x_out(b_sz * (sw + ww), 0);
    for (int ch = 0; ch < 4; ++ch) {
        for (int gc = 0; gc < grps_ch; ++gc) {
            int g_dst = ch * grps_ch + gc;
            for (int b = 0; b < b_sz; ++b) {
                int src_base = (gc * b_sz + b) * 5;
                int dst_base = b * (sw + ww);
                uint32_t sb = static_cast<uint32_t>(y_ch[ch][src_base].range(31, 0));
                if ((g_dst & 1) == 0) x_out[dst_base + (g_dst >> 1)].range(31, 0) = sb;
                else                  x_out[dst_base + (g_dst >> 1)].range(63, 32) = sb;
                for (int wk = 0; wk < 4; ++wk)
                    x_out[dst_base + sw + g_dst * 4 + wk] = y_ch[ch][src_base + 1 + wk];
            }
        }
    }
    return x_out;
}

static double cosine(const std::vector<float>& a, const std::vector<float>& b) {
    double dot = 0, na = 0, nb = 0;
    for (size_t i = 0; i < a.size(); ++i) { dot += a[i] * b[i]; na += a[i] * a[i]; nb += b[i] * b[i]; }
    return dot / (std::sqrt(na) * std::sqrt(nb) + 1e-12);
}

static std::vector<float> ref_linear(const std::vector<float>& x, const std::vector<float>& w, const std::vector<float>* bias, int b_sz, int n, int d, int act) {
    std::vector<float> y(b_sz * d, 0.0f);
    for (int b = 0; b < b_sz; ++b) {
        for (int r = 0; r < d; ++r) {
            double acc = bias ? (*bias)[r] : 0.0;
            for (int k = 0; k < n; ++k) acc += static_cast<double>(x[b * n + k]) * w[r * n + k];
            float v = static_cast<float>(acc);
            if (act == 1 && v < 0.0f) v = 0.0f;
            else if (act == 3) v = ref_gelu(v);
            else if (act == 4) v = ref_silu(v);
            y[b * d + r] = v;
        }
    }
    return y;
}

static bool run_single(const char* name, int n, int d, int b_sz, int act, bool w4, bool has_b, double min_cos) {
    std::mt19937 rng(123 + n + d + b_sz + act + (w4 ? 77 : 0));
    std::normal_distribution<float> nd(0.0f, 1.0f / std::sqrt(static_cast<float>(n)));
    std::normal_distribution<float> xd(0.0f, 1.0f);
    std::vector<float> x(b_sz * n), w(d * n), bias(d);
    for (auto& v : x) v = xd(rng);
    for (auto& v : w) v = nd(rng);
    for (auto& v : bias) v = xd(rng) * 0.1f;

    auto x_p = pack_x_q8(x, b_sz, n);
    auto b_p = pack_bias(bias);
    std::vector<ap_uint<64>> w_ch[4], y_ch[4];
    pack_w_ch(w, n, d, w4, w_ch);
    for (int c = 0; c < 4; ++c) y_ch[c].assign((d / 4) * b_sz / 2 + 16, 0);

    int bi0=0, bi1=0, bi2=0, bi3=0;
    int flags = (w4 ? 1 : 0) | (has_b ? 2 : 0);
    q8_gemv_accel(x_p.data(), b_p.data(),
                  w_ch[0].data(), w_ch[1].data(), w_ch[2].data(), w_ch[3].data(),
                  y_ch[0].data(), y_ch[1].data(), y_ch[2].data(), y_ch[3].data(),
                  n, d / 4, b_sz, act, flags, &bi0, &bi1, &bi2, &bi3);

    auto ref = ref_linear(x, w, has_b ? &bias : nullptr, b_sz, n, d, act == 2 ? 0 : act);
    if (act == 2) {
        int bis[4] = {bi0, bi1, bi2, bi3};
        bool ok = true;
        for (int b = 0; b < b_sz; ++b) {
            int rbest = 0;
            for (int r = 1; r < d; ++r) if (ref[b * d + r] > ref[b * d + rbest]) rbest = r;
            if (bis[b] != rbest) ok = false;
        }
        std::printf("[TEST] %-28s argmax=[%d,%d,%d,%d] %s\n", name, bi0, bi1, bi2, bi3, ok ? "PASS" : "FAIL");
        return ok;
    }
    auto got = unpack_y_fp32(y_ch, b_sz, d);
    double c = cosine(ref, got);
    bool ok = (c >= min_cos);
    std::printf("[TEST] %-28s cos=%.6f (min=%.4f) %s\n", name, c, min_cos, ok ? "PASS" : "FAIL");
    return ok;
}

static bool run_fused_ffn(const char* name, int n, int h, int b_sz, bool w4, double min_cos) {
    std::mt19937 rng(w4 ? 999 : 555);
    std::normal_distribution<float> xd(0.0f, 1.0f);
    std::normal_distribution<float> wd1(0.0f, 1.0f / std::sqrt(static_cast<float>(n)));
    std::normal_distribution<float> wd2(0.0f, 1.0f / std::sqrt(static_cast<float>(h)));
    std::vector<float> x(b_sz * n), w1(h * n), b1(h), w2(n * h), b2(n);
    for (auto& v : x) v = xd(rng);
    for (auto& v : w1) v = wd1(rng);
    for (auto& v : b1) v = xd(rng) * 0.05f;
    for (auto& v : w2) v = wd2(rng);
    for (auto& v : b2) v = xd(rng) * 0.05f;

    auto x_p = pack_x_q8(x, b_sz, n);
    auto b1_p = pack_bias(b1), b2_p = pack_bias(b2);
    std::vector<ap_uint<64>> w1_ch[4], w2_ch[4], y1_ch[4], y2_ch[4];
    pack_w_ch(w1, n, h, w4, w1_ch);
    pack_w_ch(w2, h, n, w4, w2_ch);
    for (int c = 0; c < 4; ++c) {
        y1_ch[c].assign(((h / 4) / 32) * b_sz * 5 + 16, 0);
        y2_ch[c].assign((n / 4) * b_sz / 2 + 16, 0);
    }

    int bi0, bi1, bi2, bi3;
    int f1 = (w4 ? 1 : 0) | 2 | 4; // bias + out_q8
    q8_gemv_accel(x_p.data(), b1_p.data(),
                  w1_ch[0].data(), w1_ch[1].data(), w1_ch[2].data(), w1_ch[3].data(),
                  y1_ch[0].data(), y1_ch[1].data(), y1_ch[2].data(), y1_ch[3].data(),
                  n, h / 4, b_sz, 3, f1, &bi0, &bi1, &bi2, &bi3);
    auto x2_p = stitch_q8_y_to_x(y1_ch, b_sz, h);
    int f2 = (w4 ? 1 : 0) | 2;     // bias + fp32 out
    q8_gemv_accel(x2_p.data(), b2_p.data(),
                  w2_ch[0].data(), w2_ch[1].data(), w2_ch[2].data(), w2_ch[3].data(),
                  y2_ch[0].data(), y2_ch[1].data(), y2_ch[2].data(), y2_ch[3].data(),
                  h, n / 4, b_sz, 0, f2, &bi0, &bi1, &bi2, &bi3);

    auto mid = ref_linear(x, w1, &b1, b_sz, n, h, 3);
    auto ref = ref_linear(mid, w2, &b2, b_sz, h, n, 0);
    auto got = unpack_y_fp32(y2_ch, b_sz, n);
    double c = cosine(ref, got);
    bool ok = (c >= min_cos);
    std::printf("[TEST] %-28s cos=%.6f (min=%.4f) %s\n", name, c, min_cos, ok ? "PASS" : "FAIL");
    return ok;
}

int main() {
    bool all_ok = true;
    all_ok &= run_single("Q8_288x288_B1_lin",      288,  288, 1, 0, false, false, 0.9995);
    all_ok &= run_single("Q8_768x3072_B4_b_gelu",  768, 3072, 4, 3, false, true,  0.9995);
    all_ok &= run_single("Q8_512x256_B3_b_relu",   512,  256, 3, 1, false, true,  0.9995);
    all_ok &= run_single("Q8_512x256_B3_b_silu",   512,  256, 3, 4, false, true,  0.9995);
    all_ok &= run_single("Q8_768x4096_B4_argmax",  768, 4096, 4, 2, false, false, 1.0);
    all_ok &= run_fused_ffn("Q8_FFN_768_3072_outq8", 768, 3072, 4, false, 0.9990);
    all_ok &= run_fused_ffn("W4_FFN_768_3072_outq8", 768, 3072, 4, true,  0.9850);
    std::printf("=== HLS v4 CSIM: %s ===\n", all_ok ? "ALL 7 TESTS PASSED" : "FAILED");
    return all_ok ? 0 : 1;
}
