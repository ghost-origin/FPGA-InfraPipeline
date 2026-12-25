#include <arpa/inet.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <sys/socket.h>
#include <unistd.h>

#include <chrono>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <iostream>
#include <string>
#include <vector>

#include "fpga_gemv_driver.hpp"
#include "llama_engine.hpp"
#include "protocol.hpp"

using namespace pynq_llm;
using Clock = std::chrono::steady_clock;

static volatile sig_atomic_t g_running = 1;
static volatile int g_listen_fd = -1;
static void handle_sig(int) {
    g_running = 0;
    int fd = g_listen_fd;
    if (fd >= 0) {
        g_listen_fd = -1;
        ::shutdown(fd, SHUT_RDWR);
        ::close(fd);
    }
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

static uint32_t us_since(Clock::time_point t0) {
    return static_cast<uint32_t>(
        std::chrono::duration_cast<std::chrono::microseconds>(Clock::now() - t0).count()
    );
}

static void handle_client(int cfd, LlamaDecodeEngine& engine) {
    int one = 1;
    setsockopt(cfd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));

    ReqHeader hdr{};
    if (!recv_exact(cfd, &hdr, sizeof(hdr))) return;
    if (hdr.magic != PROTO_MAGIC) {
        std::fprintf(stderr, "[WARN] Invalid magic: 0x%08x\n", hdr.magic);
        return;
    }

    const bool kv_is_fp16 = (hdr.flags & FLAG_KV_FP16) != 0;
    const bool use_int8   = (hdr.flags & FLAG_USE_INT8) != 0;
    const bool use_fpga   = (hdr.flags & FLAG_USE_FPGA) != 0;

    if (hdr.cmd == CMD_PING_STATUS) {
        DecodeSummary sum{};
        sum.backend_id = (fpga_gemv_hook() != nullptr) ? BACKEND_FPGA_PL_GEMV
                         : (engine.q8.loaded ? BACKEND_ARM_INT8_NEON : BACKEND_ARM_FP32);
        sum.reserved = static_cast<uint32_t>(engine.cfg.seq_len);
        send_exact(cfd, &sum, sizeof(sum));
        return;
    }

    uint32_t kv_recv_us = 0;
    uint32_t prefill_us = 0;
    uint32_t backend_used = BACKEND_ARM_FP32;
    int pos = 0;
    int cur_token = 1;

    if (hdr.cmd == CMD_STREAM_PREFILL_KV) {
        const int prompt_len = static_cast<int>(hdr.prompt_len);
        const bool is_co_decode = (hdr.flags & FLAG_CO_DECODE) != 0;
        const size_t elem_bytes = kv_is_fp16 ? 2 : 4;
        const size_t per_layer_bytes = static_cast<size_t>(2) * prompt_len * engine.cfg.kv_dim() * elem_bytes;
        std::vector<uint8_t> layer_buf(per_layer_bytes);

        auto t_kv0 = Clock::now();
        for (int l = 0; l < engine.cfg.n_layers; ++l) {
            if (!recv_exact(cfd, layer_buf.data(), per_layer_bytes)) return;
            engine.load_kv_layer_from_buffer(l, layer_buf.data(), prompt_len, kv_is_fp16);
        }
        uint32_t streamed_first_tok = 1;
        if (!recv_exact(cfd, &streamed_first_tok, sizeof(streamed_first_tok))) return;
        kv_recv_us = us_since(t_kv0);

        pos = prompt_len;
        cur_token = static_cast<int>(streamed_first_tok);
        int max_steps = static_cast<int>(hdr.max_new_tokens);
        int limit = engine.cfg.seq_len - 1 - pos;
        if (max_steps > limit) max_steps = limit;
        if (max_steps < 0) max_steps = 0;

        uint32_t n_generated = 0;
        auto t_dec0 = Clock::now();
        if (is_co_decode) {
            for (int s = 0; s < max_steps; ++s) {
                auto ts0 = Clock::now();
                const float* hidden = engine.forward_layers_only(cur_token, pos, use_int8, use_fpga, backend_used);
                uint32_t step_us = us_since(ts0);
                if (!send_exact(cfd, &step_us, sizeof(step_us))) return;
                if (!send_exact(cfd, hidden, static_cast<size_t>(engine.cfg.dim) * sizeof(float))) return;
                uint32_t next_tok = 2;
                if (!recv_exact(cfd, &next_tok, sizeof(next_tok))) return;
                ++n_generated;
                ++pos;
                cur_token = static_cast<int>(next_tok);
                if (next_tok == 2 || next_tok == TOKEN_DONE_SENTINEL) break;
            }
            uint32_t decode_total_us = us_since(t_dec0);
            DecodeSummary sum{n_generated, kv_recv_us, 0, decode_total_us, backend_used, 0};
            send_exact(cfd, &sum, sizeof(sum));
        } else {
            for (int s = 0; s < max_steps; ++s) {
                auto ts0 = Clock::now();
                int next_tok = engine.forward_step(cur_token, pos, use_int8, use_fpga, backend_used);
                uint32_t step_us = us_since(ts0);
                TokenFrame frame{static_cast<uint32_t>(next_tok), step_us};
                if (!send_exact(cfd, &frame, sizeof(frame))) return;
                ++n_generated;
                ++pos;
                cur_token = next_tok;
                if (next_tok == 2) break;
            }
            uint32_t decode_total_us = us_since(t_dec0);
            TokenFrame done_f{TOKEN_DONE_SENTINEL, 0};
            DecodeSummary sum{n_generated, kv_recv_us, 0, decode_total_us, backend_used, 0};
            send_exact(cfd, &done_f, sizeof(done_f));
            send_exact(cfd, &sum, sizeof(sum));
        }
        std::printf(
            "[STREAM-PD] co=%d prompt=%u gen=%u pipe_kv_ms=%.2f dec_ms=%.2f tps=%.2f backend=%u\n",
            is_co_decode ? 1 : 0, hdr.prompt_len, n_generated, kv_recv_us / 1000.0,
            us_since(t_dec0) / 1000.0,
            (us_since(t_dec0) > 0) ? (n_generated * 1e6 / us_since(t_dec0)) : 0.0,
            backend_used
        );
        std::fflush(stdout);
        return;
    }

    if (hdr.cmd == CMD_CO_DECODE_SESSION) {
        const int prompt_len = static_cast<int>(hdr.prompt_len);
        const size_t elem_bytes = kv_is_fp16 ? 2 : 4;
        const size_t kv_bytes = static_cast<size_t>(engine.cfg.n_layers) * 2
                                * prompt_len * engine.cfg.kv_dim() * elem_bytes;
        std::vector<uint8_t> kv_buf(kv_bytes);

        auto t_kv0 = Clock::now();
        if (!recv_exact(cfd, kv_buf.data(), kv_bytes)) return;
        engine.load_kv_from_buffer(kv_buf.data(), prompt_len, kv_is_fp16);
        kv_recv_us = us_since(t_kv0);

        pos = prompt_len;
        cur_token = static_cast<int>(hdr.first_token);
        int max_steps = static_cast<int>(hdr.max_new_tokens);
        int limit = engine.cfg.seq_len - 1 - pos;
        if (max_steps > limit) max_steps = limit;
        if (max_steps < 0) max_steps = 0;

        uint32_t n_generated = 0;
        auto t_dec0 = Clock::now();
        for (int s = 0; s < max_steps; ++s) {
            auto ts0 = Clock::now();
            const float* hidden = engine.forward_layers_only(cur_token, pos, use_int8, use_fpga, backend_used);
            uint32_t step_us = us_since(ts0);

            if (!send_exact(cfd, &step_us, sizeof(step_us))) return;
            if (!send_exact(cfd, hidden, static_cast<size_t>(engine.cfg.dim) * sizeof(float))) return;

            uint32_t next_tok = 2;
            if (!recv_exact(cfd, &next_tok, sizeof(next_tok))) return;
            ++n_generated;
            ++pos;
            cur_token = static_cast<int>(next_tok);
            if (next_tok == 2 || next_tok == TOKEN_DONE_SENTINEL) break;
        }
        uint32_t decode_total_us = us_since(t_dec0);
        DecodeSummary sum{n_generated, kv_recv_us, 0, decode_total_us, backend_used, 0};
        send_exact(cfd, &sum, sizeof(sum));
        std::printf(
            "[CO-DEC] prompt=%u gen=%u kv_ms=%.2f total_ms=%.2f tps=%.2f backend=%u\n",
            hdr.prompt_len, n_generated, kv_recv_us / 1000.0, decode_total_us / 1000.0,
            (decode_total_us > 0) ? (n_generated * 1e6 / decode_total_us) : 0.0,
            backend_used
        );
        std::fflush(stdout);
        return;
    }

    if (hdr.cmd == CMD_DECODE_WITH_KV) {
        const int prompt_len = static_cast<int>(hdr.prompt_len);
        const size_t elem_bytes = kv_is_fp16 ? 2 : 4;
        const size_t kv_bytes = static_cast<size_t>(engine.cfg.n_layers) * 2
                                * prompt_len * engine.cfg.kv_dim() * elem_bytes;
        std::vector<uint8_t> kv_buf(kv_bytes);

        auto t_kv0 = Clock::now();
        if (!recv_exact(cfd, kv_buf.data(), kv_bytes)) return;
        engine.load_kv_from_buffer(kv_buf.data(), prompt_len, kv_is_fp16);
        kv_recv_us = us_since(t_kv0);

        pos = prompt_len;
        cur_token = static_cast<int>(hdr.first_token);
    } else if (hdr.cmd == CMD_STANDALONE_PROMPT) {
        const int prompt_len = static_cast<int>(hdr.prompt_len);
        std::vector<int32_t> prompt_tokens(prompt_len);
        if (!recv_exact(cfd, prompt_tokens.data(), prompt_len * sizeof(int32_t))) return;

        auto t_pf0 = Clock::now();
        int next_tok = 1;
        for (int p = 0; p < prompt_len - 1; ++p) {
            engine.forward_layers_only(prompt_tokens[p], p, use_int8, use_fpga, backend_used);
        }
        if (prompt_len > 0) {
            next_tok = engine.forward_step(prompt_tokens[prompt_len - 1], prompt_len - 1, use_int8, use_fpga, backend_used);
        }
        prefill_us = us_since(t_pf0);

        // Emit first token generated right after standalone prefill
        TokenFrame first_f{static_cast<uint32_t>(next_tok), prefill_us};
        if (!send_exact(cfd, &first_f, sizeof(first_f))) return;

        pos = prompt_len;
        cur_token = next_tok;
    } else {
        return;
    }

    int max_steps = static_cast<int>(hdr.max_new_tokens);
    int limit = engine.cfg.seq_len - 1 - pos;
    if (max_steps > limit) max_steps = limit;
    if (max_steps < 0) max_steps = 0;

    uint32_t n_generated = 0;
    auto t_dec0 = Clock::now();
    for (int s = 0; s < max_steps; ++s) {
        auto ts0 = Clock::now();
        int next_tok = engine.forward_step(cur_token, pos, use_int8, use_fpga, backend_used);
        uint32_t step_us = us_since(ts0);

        TokenFrame frame{static_cast<uint32_t>(next_tok), step_us};
        if (!send_exact(cfd, &frame, sizeof(frame))) return;

        ++n_generated;
        ++pos;
        cur_token = next_tok;
        if (next_tok == 2) break; // EOS
    }
    uint32_t decode_total_us = us_since(t_dec0);

    TokenFrame done_f{TOKEN_DONE_SENTINEL, 0};
    DecodeSummary sum{n_generated, kv_recv_us, prefill_us, decode_total_us, backend_used, 0};
    send_exact(cfd, &done_f, sizeof(done_f));
    send_exact(cfd, &sum, sizeof(sum));

    std::printf(
        "[REQ] cmd=%u prompt=%u gen=%u kv_ms=%.2f prefill_ms=%.2f decode_ms=%.2f tps=%.2f backend=%u\n",
        hdr.cmd, hdr.prompt_len, n_generated,
        kv_recv_us / 1000.0, prefill_us / 1000.0, decode_total_us / 1000.0,
        (decode_total_us > 0) ? (n_generated * 1e6 / decode_total_us) : 0.0,
        backend_used
    );
    std::fflush(stdout);
}

int main(int argc, char** argv) {
    std::string fp32_path;
    std::string q8_path;
    int port = 5000;
    bool enable_fpga = false;

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--fp32" && i + 1 < argc) fp32_path = argv[++i];
        else if (arg == "--q8" && i + 1 < argc) q8_path = argv[++i];
        else if (arg == "--port" && i + 1 < argc) port = std::atoi(argv[++i]);
        else if (arg == "--fpga") enable_fpga = true;
    }
    if (fp32_path.empty() && q8_path.empty()) {
        std::fprintf(stderr, "Usage: %s [--fp32 stories15M.bin] [--q8 stories15M_q80.bin] [--port 5000] [--fpga]\n", argv[0]);
        return 1;
    }

    LlamaDecodeEngine engine;
    if (!fp32_path.empty()) {
        std::printf("[INIT] Loading FP32 weights: %s\n", fp32_path.c_str());
        engine.load_fp32(fp32_path);
    }
    if (!q8_path.empty()) {
        std::printf("[INIT] Loading Q8_0 weights: %s\n", q8_path.c_str());
        engine.load_q8(q8_path);
    }

#ifdef USE_PYNQ_FPGA_CMA
    if (enable_fpga && engine.q8.loaded) {
        const auto& c = engine.cfg;
        const int kv_dim = c.kv_dim();
        size_t total_b = 0;
        total_b += static_cast<size_t>(c.n_layers) * (
            FpgaGemvDriver::packed_matrix_bytes(c.dim, c.dim) * 2 +
            FpgaGemvDriver::packed_matrix_bytes(c.dim, kv_dim) * 2 +
            FpgaGemvDriver::packed_matrix_bytes(c.dim, c.hidden_dim) * 2 +
            FpgaGemvDriver::packed_matrix_bytes(c.hidden_dim, c.dim) + 512
        );
        total_b += FpgaGemvDriver::packed_matrix_bytes(c.dim, c.vocab_size) + 512;

        auto& drv = FpgaGemvDriver::instance();
        if (drv.init(total_b, std::max(c.vocab_size, c.hidden_dim))) {
            auto reg_sub = [&](const Q8Tensor& base, size_t elem_off, int n, int d) {
                Q8Tensor sub{base.q + elem_off, base.s + elem_off / Q8_GS};
                drv.register_matrix(sub, n, d);
            };
            for (int l = 0; l < c.n_layers; ++l) {
                reg_sub(engine.q8.wq, static_cast<size_t>(l) * c.dim * c.dim, c.dim, c.dim);
                reg_sub(engine.q8.wk, static_cast<size_t>(l) * kv_dim * c.dim, c.dim, kv_dim);
                reg_sub(engine.q8.wv, static_cast<size_t>(l) * kv_dim * c.dim, c.dim, kv_dim);
                reg_sub(engine.q8.wo, static_cast<size_t>(l) * c.dim * c.dim, c.dim, c.dim);
                reg_sub(engine.q8.w1, static_cast<size_t>(l) * c.hidden_dim * c.dim, c.dim, c.hidden_dim);
                reg_sub(engine.q8.w2, static_cast<size_t>(l) * c.dim * c.hidden_dim, c.hidden_dim, c.dim);
                reg_sub(engine.q8.w3, static_cast<size_t>(l) * c.hidden_dim * c.dim, c.dim, c.hidden_dim);
            }
            drv.register_matrix(engine.q8.wcls, c.dim, c.vocab_size);
            drv.flush_weight_pool();
            fpga_gemv_hook() = &FpgaGemvDriver::static_hook;
            std::printf("[FPGA] Hardware Q8_0 GEMV hook ARMED!\n");
        } else {
            std::fprintf(stderr, "[FPGA] Falling back to ARM NEON CPU backend.\n");
        }
    }
#else
    (void)enable_fpga;
#endif
    std::printf(
        "[READY] dim=%d hidden=%d layers=%d heads=%d kv_heads=%d vocab=%d seq=%d (fp32=%d q8=%d)\n",
        engine.cfg.dim, engine.cfg.hidden_dim, engine.cfg.n_layers, engine.cfg.n_heads,
        engine.cfg.n_kv_heads, engine.cfg.vocab_size, engine.cfg.seq_len,
        engine.fp32.loaded ? 1 : 0, engine.q8.loaded ? 1 : 0
    );
    std::fflush(stdout);

    std::signal(SIGPIPE, SIG_IGN);
    struct sigaction sa{};
    sa.sa_handler = handle_sig;
    sigemptyset(&sa.sa_mask);
    sa.sa_flags = 0; // No SA_RESTART so SIGTERM immediately unblocks accept()
    sigaction(SIGINT, &sa, nullptr);
    sigaction(SIGTERM, &sa, nullptr);

    int sfd = ::socket(AF_INET, SOCK_STREAM, 0);
    int opt = 1;
    setsockopt(sfd, SOL_SOCKET, SO_REUSEADDR, &opt, sizeof(opt));

    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_addr.s_addr = INADDR_ANY;
    addr.sin_port = htons(static_cast<uint16_t>(port));

    if (::bind(sfd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) < 0) {
        std::perror("bind");
        ::close(sfd);
        return 1;
    }
    if (::listen(sfd, 16) < 0) {
        std::perror("listen");
        ::close(sfd);
        return 1;
    }
    g_listen_fd = sfd;
    std::printf("[LISTEN] PYNQ-Z2 Decode Server listening on 0.0.0.0:%d\n", port);
    std::fflush(stdout);

    while (g_running) {
        int cfd = ::accept(sfd, nullptr, nullptr);
        if (cfd < 0) {
            if (!g_running) break;
            continue;
        }
        handle_client(cfd, engine);
        ::close(cfd);
    }
    if (g_listen_fd >= 0) {
        ::close(g_listen_fd);
        g_listen_fd = -1;
    }
#ifdef USE_PYNQ_FPGA_CMA
    FpgaGemvDriver::instance().cleanup();
#endif
    std::printf("[EXIT] decode_server cleaned up CMA cleanly.\n");
    std::fflush(stdout);
    return 0;
}
