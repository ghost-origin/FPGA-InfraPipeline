#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

#include "fpga_gemv_driver.hpp"
#include "llama_engine.hpp"

using namespace pynq_llm;
using Clock = std::chrono::steady_clock;

static double us_diff(Clock::time_point a, Clock::time_point b) {
    return std::chrono::duration<double, std::micro>(b - a).count();
}

int main() {
    LlamaDecodeEngine eng;
    eng.load_q8("/home/xilinx/llm_infra/models/tinystories15m/stories15M_q80.bin");
    const auto& c = eng.cfg;
    const int kv_dim = c.kv_dim();

    size_t total_b = static_cast<size_t>(c.n_layers) * (
        FpgaGemvDriver::packed_matrix_bytes(c.dim, c.dim) * 2 +
        FpgaGemvDriver::packed_matrix_bytes(c.dim, kv_dim) * 2 +
        FpgaGemvDriver::packed_matrix_bytes(c.dim, c.hidden_dim) * 2 +
        FpgaGemvDriver::packed_matrix_bytes(c.hidden_dim, c.dim) + 512
    ) + FpgaGemvDriver::packed_matrix_bytes(c.dim, c.vocab_size) + 512;

    auto& drv = FpgaGemvDriver::instance();
    if (!drv.init(total_b, std::max(c.vocab_size, c.hidden_dim))) {
        std::fprintf(stderr, "FPGA init failed\n");
        return 1;
    }
    auto reg_sub = [&](const Q8Tensor& base, size_t off, int n, int d) {
        Q8Tensor sub{base.q + off, base.s + off / Q8_GS};
        drv.register_matrix(sub, n, d);
    };
    for (int l = 0; l < c.n_layers; ++l) {
        reg_sub(eng.q8.wq, static_cast<size_t>(l) * c.dim * c.dim, c.dim, c.dim);
        reg_sub(eng.q8.wk, static_cast<size_t>(l) * kv_dim * c.dim, c.dim, kv_dim);
        reg_sub(eng.q8.wv, static_cast<size_t>(l) * kv_dim * c.dim, c.dim, kv_dim);
        reg_sub(eng.q8.wo, static_cast<size_t>(l) * c.dim * c.dim, c.dim, c.dim);
        reg_sub(eng.q8.w1, static_cast<size_t>(l) * c.hidden_dim * c.dim, c.dim, c.hidden_dim);
        reg_sub(eng.q8.w2, static_cast<size_t>(l) * c.dim * c.hidden_dim, c.hidden_dim, c.dim);
        reg_sub(eng.q8.w3, static_cast<size_t>(l) * c.hidden_dim * c.dim, c.dim, c.hidden_dim);
    }
    drv.register_matrix(eng.q8.wcls, c.dim, c.vocab_size);
    drv.flush_weight_pool();

    // Benchmark each GEMV kernel shape individually (average over 20 runs)
    std::vector<float> xin(c.hidden_dim, 0.1f), yout(c.vocab_size, 0.0f);
    std::vector<int8_t> xq(c.hidden_dim, 10);
    std::vector<float> xs(c.hidden_dim / Q8_GS, 0.01f);

    auto bench_gemv = [&](const char* name, const Q8Tensor& w, int n, int d, int iters) {
        drv.gemv(yout.data(), xq.data(), xs.data(), w, n, d); // warmup
        auto t0 = Clock::now();
        for (int i = 0; i < iters; ++i) drv.gemv(yout.data(), xq.data(), xs.data(), w, n, d);
        double avg_us = us_diff(t0, Clock::now()) / iters;
        double mb = static_cast<double>(FpgaGemvDriver::packed_matrix_bytes(n, d)) / (1024.0 * 1024.0);
        double gbps = (mb / 1024.0) / (avg_us / 1e6);
        std::printf("[GEMV %-8s %5dx%-4d] %8.1f us  (eff BW=%.3f GB/s)\n", name, d, n, avg_us, gbps);
        return avg_us;
    };

    std::printf("\n=== PER-OPERATOR FPGA HARDWARE MICROSECOND BREAKDOWN ===\n");
    double u_wq   = bench_gemv("wq",   eng.q8.wq,   c.dim, c.dim, 50);
    double u_w1   = bench_gemv("w1",   eng.q8.w1,   c.dim, c.hidden_dim, 50);
    double u_w2   = bench_gemv("w2",   eng.q8.w2,   c.hidden_dim, c.dim, 50);
    double u_wcls = bench_gemv("wcls", eng.q8.wcls, c.dim, c.vocab_size, 20);

    // Measure wcls with on-chip hardware Argmax (argmax_only=1, zero 128 KB DDR3 writeback!)
    drv.stage_input_x(xq.data(), xs.data(), c.dim);
    drv.launch_async(eng.q8.wcls, c.dim, c.vocab_size, true);
    drv.wait_argmax();
    auto tw0 = Clock::now();
    volatile int best_tok_hw = 0;
    for (int i = 0; i < 20; ++i) {
        drv.stage_input_x(xq.data(), xs.data(), c.dim);
        drv.launch_async(eng.q8.wcls, c.dim, c.vocab_size, true);
        best_tok_hw = drv.wait_argmax();
    }
    double u_wcls_hw_arg = us_diff(tw0, Clock::now()) / 20.0;
    double mb_wcls = static_cast<double>(FpgaGemvDriver::packed_matrix_bytes(c.dim, c.vocab_size)) / (1024.0 * 1024.0);
    std::printf("[GEMV wcls_hw  32000x288 ] %8.1f us  (eff BW=%.3f GB/s, on-chip argmax=%d)\n",
                u_wcls_hw_arg, (mb_wcls / 1024.0) / (u_wcls_hw_arg / 1e6), static_cast<int>(best_tok_hw));

    // Measure ARM CPU non-GEMV ops at pos=64
    auto bench_quant = [&](int n) {
        auto t0 = Clock::now();
        for (int i = 0; i < 200; ++i) quantize_vec_q8(xin.data(), n, xq.data(), xs.data());
        return us_diff(t0, Clock::now()) / 200.0;
    };
    double u_q288 = bench_quant(288);
    double u_q768 = bench_quant(768);

    // Measure RoPE (with pow/cos/sin) vs precomputed
    std::vector<float> qv(288, 0.5f), kv(288, 0.5f);
    auto t_r0 = Clock::now();
    for (int it = 0; it < 200; ++it) {
        int pos = 64;
        for (int i = 0; i < 288; i += 2) {
            int hd = i % 48;
            float freq = 1.0f / std::pow(10000.0f, hd / 48.0f);
            float val = pos * freq;
            float fcr = std::cos(val), fci = std::sin(val);
            float q0 = qv[i], q1 = qv[i + 1];
            qv[i] = q0 * fcr - q1 * fci; qv[i + 1] = q0 * fci + q1 * fcr;
            float k0 = kv[i], k1 = kv[i + 1];
            kv[i] = k0 * fcr - k1 * fci; kv[i + 1] = k0 * fci + k1 * fcr;
        }
    }
    double u_rope = us_diff(t_r0, Clock::now()) / 200.0;

    // Measure SiLU(768)
    std::vector<float> hb(768, 0.3f), hb2(768, 0.4f);
    auto t_s0 = Clock::now();
    for (int it = 0; it < 200; ++it) {
        for (int i = 0; i < 768; ++i) {
            float v = hb[i];
            hb[i] = (v / (1.0f + std::exp(-v))) * hb2[i];
        }
    }
    double u_silu = us_diff(t_s0, Clock::now()) / 200.0;

    // Measure argmax(32000)
    auto t_a0 = Clock::now();
    volatile int best = 0;
    for (int it = 0; it < 50; ++it) {
        int b = 0; float bv = yout[0];
        for (int i = 1; i < 32000; ++i) if (yout[i] > bv) { bv = yout[i]; b = i; }
        best = b;
    }
    double u_argmax = us_diff(t_a0, Clock::now()) / 50.0;
    (void)best;

    // Full end-to-end 1-token wall time on pos=64
    fpga_gemv_hook() = &FpgaGemvDriver::static_hook;
    uint32_t bid = 0;
    for (int p = 0; p < 64; ++p) eng.forward_step(1, p, true, true, bid);
    auto t_e0 = Clock::now();
    for (int it = 0; it < 20; ++it) eng.forward_step(10 + it, 64, true, true, bid);
    double u_full_tok = us_diff(t_e0, Clock::now()) / 20.0;

    auto t_l0 = Clock::now();
    for (int it = 0; it < 20; ++it) eng.forward_layers_only(10 + it, 64, true, true, bid);
    double u_layers_tok = us_diff(t_l0, Clock::now()) / 20.0;

    double sum_6l_fpga = 6.0 * (4.0 * u_wq + 2.0 * u_w1 + u_w2);
    double sum_quant = 19.0 * u_q288 + 6.0 * u_q768;
    double sum_rope = 6.0 * u_rope;
    double sum_silu = 6.0 * u_silu;
    double other_6l = u_layers_tok - (sum_6l_fpga + sum_quant + sum_rope + sum_silu);

    std::printf("\n=== CRITICAL PATH SUMMARY (1 TOKEN AT POS=64) ===\n");
    std::printf("  6x Layers FPGA GEMV (24*wq + 12*w1 + 6*w2): %8.1f us (%5.1f%%)\n", sum_6l_fpga, sum_6l_fpga * 100.0 / u_full_tok);
    std::printf("  wcls FPGA GEMV (32000x288):                 %8.1f us (%5.1f%%)\n", u_wcls, u_wcls * 100.0 / u_full_tok);
    std::printf("  ARM quantize_vec_q8 (19*288 + 6*768):       %8.1f us (%5.1f%%)\n", sum_quant, sum_quant * 100.0 / u_full_tok);
    std::printf("  ARM RoPE (6x pow+cos+sin):                  %8.1f us (%5.1f%%)\n", sum_rope, sum_rope * 100.0 / u_full_tok);
    std::printf("  ARM SiLU (6x 768 expf):                     %8.1f us (%5.1f%%)\n", sum_silu, sum_silu * 100.0 / u_full_tok);
    std::printf("  ARM MHA + RMSNorm + Residual + Emb:         %8.1f us (%5.1f%%)\n", other_6l, other_6l * 100.0 / u_full_tok);
    std::printf("  ARM argmax(32000):                          %8.1f us (%5.1f%%)\n", u_argmax, u_argmax * 100.0 / u_full_tok);
    std::printf("  -----------------------------------------------------------\n");
    std::printf("  Measured 6-Layers-Only (Split Co-Decode):   %8.1f us (%.2f tok/s)\n", u_layers_tok, 1e6 / u_layers_tok);
    std::printf("  Measured Full Token (6L + wcls + argmax):   %8.1f us (%.2f tok/s)\n", u_full_tok, 1e6 / u_full_tok);
    return 0;
}
