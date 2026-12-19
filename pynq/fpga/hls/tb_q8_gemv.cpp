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

static float unpack_f(ap_uint<64> w, int half) {
    uint32_t u = half ? static_cast<uint32_t>(w.range(63, 32)) : static_cast<uint32_t>(w.range(31, 0));
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

static bool test_case(int n, int d, int batch_size, int act_mode) {
    const int n_groups = n / 32;
    const int s_words  = (n_groups + 1) / 2;
    const int w_words  = n / 8;
    const int row_stride = s_words + w_words;
    const int rows_per_ch = d / 4;

    std::mt19937 rng(100 + n + d * 3 + batch_size * 17 + act_mode * 31);
    std::uniform_int_distribution<int> dist_q(-127, 127);
    std::uniform_real_distribution<float> dist_s(0.001f, 0.04f);

    std::vector<int8_t> xq(static_cast<size_t>(batch_size) * n);
    std::vector<float>  xs(static_cast<size_t>(batch_size) * n_groups);
    for (auto& v : xq) v = static_cast<int8_t>(dist_q(rng));
    for (auto& v : xs) v = dist_s(rng);

    std::vector<ap_uint<64>> x_in(static_cast<size_t>(batch_size) * row_stride, 0);
    for (int b = 0; b < batch_size; ++b) {
        size_t off = static_cast<size_t>(b) * row_stride;
        for (int sw = 0; sw < s_words; ++sw) {
            float s0 = xs[static_cast<size_t>(b) * n_groups + sw * 2];
            float s1 = (sw * 2 + 1 < n_groups) ? xs[static_cast<size_t>(b) * n_groups + sw * 2 + 1] : 0.0f;
            x_in[off + sw] = pack_2f(s0, s1);
        }
        for (int ww = 0; ww < w_words; ++ww) {
            x_in[off + s_words + ww] = pack_8i8(&xq[static_cast<size_t>(b) * n + ww * 8]);
        }
    }

    std::vector<int8_t> wq(static_cast<size_t>(d) * n);
    std::vector<float>  ws(static_cast<size_t>(d) * n_groups);
    for (auto& v : wq) v = static_cast<int8_t>(dist_q(rng));
    for (auto& v : ws) v = dist_s(rng);

    std::vector<ap_uint<64>> w_ch[4];
    std::vector<ap_uint<64>> y_ch[4];
    const int y_words_per_ch = (rows_per_ch * batch_size) / 2;
    for (int ch = 0; ch < 4; ++ch) {
        w_ch[ch].assign(static_cast<size_t>(rows_per_ch) * row_stride, 0);
        y_ch[ch].assign(y_words_per_ch, 0);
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

    int hw_best[4] = {-1, -1, -1, -1};
    q8_gemv_accel(
        x_in.data(),
        w_ch[0].data(), w_ch[1].data(), w_ch[2].data(), w_ch[3].data(),
        y_ch[0].data(), y_ch[1].data(), y_ch[2].data(), y_ch[3].data(),
        n, rows_per_ch, batch_size, act_mode,
        &hw_best[0], &hw_best[1], &hw_best[2], &hw_best[3]
    );

    float max_err = 0.0f;
    int ref_best[4] = {0, 0, 0, 0};
    float ref_best_v[4] = {-1e30f, -1e30f, -1e30f, -1e30f};

    for (int ch = 0; ch < 4; ++ch) {
        for (int r = 0; r < rows_per_ch; ++r) {
            int row_idx = ch * rows_per_ch + r;
            for (int b = 0; b < batch_size; ++b) {
                float ref = 0.0f;
                for (int g = 0; g < n_groups; ++g) {
                    int32_t dot = 0;
                    for (int i = 0; i < 32; ++i) {
                        dot += static_cast<int32_t>(wq[static_cast<size_t>(row_idx) * n + g * 32 + i])
                             * static_cast<int32_t>(xq[static_cast<size_t>(b) * n + g * 32 + i]);
                    }
                    ref += static_cast<float>(dot)
                         * ws[static_cast<size_t>(row_idx) * n_groups + g]
                         * xs[static_cast<size_t>(b) * n_groups + g];
                }
                if (act_mode == 1 && ref < 0.0f) ref = 0.0f;
                if (ref > ref_best_v[b]) {
                    ref_best_v[b] = ref;
                    ref_best[b] = row_idx;
                }
                if (act_mode != 2) {
                    int idx = r * batch_size + b;
                    float got = unpack_f(y_ch[ch][idx >> 1], idx & 1);
                    float err = std::fabs(got - ref);
                    if (err > max_err) max_err = err;
                }
            }
        }
    }

    bool idx_ok = true;
    for (int b = 0; b < batch_size; ++b) {
        if (hw_best[b] != ref_best[b]) idx_ok = false;
    }
    bool pass = idx_ok && (act_mode == 2 || max_err < 1e-4f);
    std::printf(
        "[CSIM v3] n=%d d=%d B=%d act=%d -> max_err=%.7f best=[%d,%d,%d,%d] ref=[%d,%d,%d,%d] %s\n",
        n, d, batch_size, act_mode, max_err,
        hw_best[0], hw_best[1], hw_best[2], hw_best[3],
        ref_best[0], ref_best[1], ref_best[2], ref_best[3],
        pass ? "PASS" : "FAIL"
    );
    return pass;
}

int main() {
    bool ok = true;
    ok &= test_case(288, 288, 1, 0);   // B=1 linear (backward compatible)
    ok &= test_case(768, 3072, 4, 0);  // B=4 linear (UniMERNet FFN shape!)
    ok &= test_case(512, 256, 3, 1);   // B=3 fused ReLU (RL MLP shape)
    ok &= test_case(768, 4096, 4, 2);  // B=4 on-chip Argmax (zero DDR3 writeback)
    return ok ? 0 : 1;
}
