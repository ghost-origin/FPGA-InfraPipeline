#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

#include "q8_gemv_accel.hpp"

static ap_uint<64> pack_2f(float a, float b) {
    uint32_t ua, ub;
    std::memcpy(&ua, &a, 4);
    std::memcpy(&ub, &b, 4);
    ap_uint<64> w = 0;
    w.range(31, 0)  = ua;
    w.range(63, 32) = ub;
    return w;
}

static ap_uint<64> pack_8i8(const int8_t* p) {
    ap_uint<64> w = 0;
    for (int k = 0; k < 8; ++k) {
        w.range(k * 8 + 7, k * 8) = static_cast<uint8_t>(p[k]);
    }
    return w;
}

static void unpack_2f(ap_uint<64> w, float& a, float& b) {
    uint32_t ua = static_cast<uint32_t>(w.range(31, 0));
    uint32_t ub = static_cast<uint32_t>(w.range(63, 32));
    std::memcpy(&a, &ua, 4);
    std::memcpy(&b, &ub, 4);
}

static bool test_case(int n, int d) {
    const int n_groups = n / 32;
    const int s_words  = (n_groups + 1) / 2;
    const int w_words  = n / 8;
    const int row_stride = s_words + w_words;
    const int rows_per_ch = d / 4;

    std::mt19937 rng(42 + n + d);
    std::uniform_int_distribution<int> dist_q(-127, 127);
    std::uniform_real_distribution<float> dist_s(0.001f, 0.05f);

    std::vector<int8_t> xq(n);
    std::vector<float> xs(n_groups);
    for (int i = 0; i < n; ++i) xq[i] = static_cast<int8_t>(dist_q(rng));
    for (int g = 0; g < n_groups; ++g) xs[g] = dist_s(rng);

    std::vector<ap_uint<64>> x_in(row_stride, 0);
    for (int sw = 0; sw < s_words; ++sw) {
        float s0 = xs[sw * 2];
        float s1 = (sw * 2 + 1 < n_groups) ? xs[sw * 2 + 1] : 0.0f;
        x_in[sw] = pack_2f(s0, s1);
    }
    for (int ww = 0; ww < w_words; ++ww) {
        x_in[s_words + ww] = pack_8i8(&xq[ww * 8]);
    }

    std::vector<int8_t> wq(static_cast<size_t>(d) * n);
    std::vector<float> ws(static_cast<size_t>(d) * n_groups);
    for (auto& v : wq) v = static_cast<int8_t>(dist_q(rng));
    for (auto& v : ws) v = dist_s(rng);

    std::vector<ap_uint<64>> w_ch[4];
    std::vector<ap_uint<64>> y_ch[4];
    for (int ch = 0; ch < 4; ++ch) {
        w_ch[ch].assign(static_cast<size_t>(rows_per_ch) * row_stride, 0);
        y_ch[ch].assign(rows_per_ch / 2, 0);
        for (int r = 0; r < rows_per_ch; ++r) {
            int row_idx = ch * rows_per_ch + r;
            const int8_t* wq_r = &wq[static_cast<size_t>(row_idx) * n];
            const float*  ws_r = &ws[static_cast<size_t>(row_idx) * n_groups];
            size_t base = static_cast<size_t>(r) * row_stride;
            for (int sw = 0; sw < s_words; ++sw) {
                float s0 = ws_r[sw * 2];
                float s1 = (sw * 2 + 1 < n_groups) ? ws_r[sw * 2 + 1] : 0.0f;
                w_ch[ch][base + sw] = pack_2f(s0, s1);
            }
            for (int ww = 0; ww < w_words; ++ww) {
                w_ch[ch][base + s_words + ww] = pack_8i8(&wq_r[ww * 8]);
            }
        }
    }

    q8_gemv_accel(
        x_in.data(),
        w_ch[0].data(), w_ch[1].data(), w_ch[2].data(), w_ch[3].data(),
        y_ch[0].data(), y_ch[1].data(), y_ch[2].data(), y_ch[3].data(),
        n, rows_per_ch
    );

    float max_err = 0.0f;
    for (int ch = 0; ch < 4; ++ch) {
        for (int r = 0; r < rows_per_ch; r += 2) {
            float got0, got1;
            unpack_2f(y_ch[ch][r / 2], got0, got1);
            float got[2] = {got0, got1};
            for (int k = 0; k < 2; ++k) {
                int row_idx = ch * rows_per_ch + r + k;
                float ref = 0.0f;
                for (int g = 0; g < n_groups; ++g) {
                    int32_t dot = 0;
                    for (int i = 0; i < 32; ++i) {
                        dot += static_cast<int32_t>(wq[static_cast<size_t>(row_idx) * n + g * 32 + i])
                             * static_cast<int32_t>(xq[g * 32 + i]);
                    }
                    ref += static_cast<float>(dot) * ws[static_cast<size_t>(row_idx) * n_groups + g] * xs[g];
                }
                float err = std::fabs(got[k] - ref);
                if (err > max_err) max_err = err;
            }
        }
    }

    std::printf("[CSIM] n=%d, d=%d -> max_abs_err=%.7f %s\n", n, d, max_err, (max_err < 1e-4f) ? "PASS" : "FAIL");
    return max_err < 1e-4f;
}

int main() {
    bool ok = true;
    ok &= test_case(288, 288);   // TinyStories-15M QKV / WO (odd group count G=9!)
    ok &= test_case(288, 768);   // TinyStories-15M FFN W1 / W3
    ok &= test_case(768, 288);   // TinyStories-15M FFN W2 (even group count G=24!)
    ok &= test_case(896, 256);   // Qwen2.5-0.5B hidden dim compatibility check
    return ok ? 0 : 1;
}
