"""GPU-free end-to-end critical-path & pipeline benchmark (uses device='cpu' on Host
so ongoing RTX 4060 training jobs experience 0% interference)."""
import json
import pathlib
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.gateway.gpu_engine import GPULlama2Engine
from src.gateway.pynq_client import PynqDecodeClient
from src.gateway.tokenizer import Llama2Tokenizer

SHORT_PROMPT = "Once upon a time, there was a little robot who lived on a green board."
LONG_PROMPT = (
    "Once upon a time, in a quiet little town near the green mountains, "
    "there lived a curious girl named Lily and her tiny silver robot named Pip. "
    "Every morning after breakfast, Lily and Pip walked down the sunny road to the old workshop "
    "where her grandfather built clocks and glowing music boxes."
)


def main() -> None:
    model_dir = ROOT / "models" / "tinystories15m"
    tok = Llama2Tokenizer(model_dir / "tokenizer.bin")
    # Strictly CPU on Host to guarantee ZERO GPU memory/compute touch during GPU training!
    host_eng = GPULlama2Engine(model_dir / "stories15M.bin", device="cpu")
    client = PynqDecodeClient("192.168.2.99", 5000)

    ping = client.ping()
    print(f"[PING PYNQ1] backend={ping.backend_name}, seq_len={ping.reserved} (Host device={host_eng.device})")

    short_ids = tok.encode(SHORT_PROMPT)
    long_ids = tok.encode(LONG_PROMPT)
    max_new = 64

    # Warmup
    host_eng.prefill(short_ids, kv_fp16=True)

    # 1. Decode backend comparison + exact alignment (ARM FP32 vs ARM NEON vs FPGA v2 Full vs Split Co-Decode)
    pf_s = host_eng.prefill(short_ids, kv_fp16=True)
    arm_fp32 = client.decode_with_kv(pf_s.prompt_len, pf_s.first_token, pf_s.kv_cache, max_new, use_int8=False, use_fpga=False)
    arm_q8   = client.decode_with_kv(pf_s.prompt_len, pf_s.first_token, pf_s.kv_cache, max_new, use_int8=True, use_fpga=False)
    fpga_v2  = client.decode_with_kv(pf_s.prompt_len, pf_s.first_token, pf_s.kv_cache, max_new, use_int8=True, use_fpga=True)

    co_toks = [pf_s.first_token]
    co_sum = None
    for ev in client.stream_co_decode_with_kv(
        pf_s.prompt_len, pf_s.first_token, pf_s.kv_cache, host_eng.cfg.dim,
        host_eng.lm_head_argmax, max_new_tokens=max_new, use_int8=True, use_fpga=True
    ):
        if ev[0] == "token":
            co_toks.append(ev[1])
        else:
            co_sum = ev[2]

    n_cmp = min(len(arm_q8.tokens), len(fpga_v2.tokens))
    fpga_match = sum(a == b for a, b in zip(arm_q8.tokens[:n_cmp], fpga_v2.tokens[:n_cmp]))
    n_co = min(len(arm_q8.tokens), len(co_toks))
    co_match = sum(a == b for a, b in zip(arm_q8.tokens[:n_co], co_toks[:n_co]))

    print("\n=== [1] DECODE CRITICAL PATH (FPGA v2 FLATTENED DATAFLOW + ON-CHIP ARGMAX) ===")
    print(f"ARM FP32 Full Decode:          {arm_fp32.summary.decode_tps:6.2f} tok/s")
    print(f"ARM INT8 NEON Full Decode:     {arm_q8.summary.decode_tps:6.2f} tok/s")
    print(
        f"FPGA v2 Full + HW Argmax:      {fpga_v2.summary.decode_tps:6.2f} tok/s "
        f"({fpga_v2.summary.decode_tps/arm_q8.summary.decode_tps:.2f}x vs NEON, "
        f"{fpga_v2.summary.decode_tps/arm_fp32.summary.decode_tps:.2f}x vs FP32)"
    )
    print(
        f"Split Co-Decode (FPGA 6L+CPU): {co_sum.decode_tps:6.2f} tok/s "
        f"({co_sum.decode_tps/fpga_v2.summary.decode_tps:.2f}x vs FPGA Full, "
        f"{co_sum.decode_tps/arm_q8.summary.decode_tps:.2f}x vs ARM NEON)"
    )
    print(f"Exact match FPGA_v2 vs ARM_Q8: {fpga_match}/{n_cmp}, Co-Decode vs ARM_Q8: {co_match}/{n_co}")

    # 2. Prefill-to-Decode Pipeline Comparison (Serial PD vs Layer-Streaming Pipelined PD)
    # Measure honest apples-to-apples wall-clock time from request start -> board emits Decode Token 0,
    # subtracting board Decode Step 0 duration to expose the EXACT handoff latency (Host Prefill + KV Bubble).
    serial_handoff_ms, stream_handoff_ms = [], []
    serial_bubble_ms, stream_bubble_ms = [], []
    serial_host_pf_ms, stream_host_pf_ms = [], []
    sa_res = client.run_standalone(long_ids, max_new_tokens=max_new, use_int8=True, use_fpga=True)
    sa_ttft_ms = sa_res.summary.prefill_us / 1000.0

    for _ in range(3):
        # (a) Serial PD: Host Prefill -> pack full KV -> TCP send -> board recv+cvt -> Decode Step 0
        t0 = time.perf_counter()
        pf_l = host_eng.prefill(long_ids, kv_fp16=True)
        ser_first_tok_wall_ms = 0.0
        ser_step0_ms = 0.0
        for ev in client.stream_decode_with_kv(
            pf_l.prompt_len, pf_l.first_token, pf_l.kv_cache, max_new_tokens=8, use_int8=True, use_fpga=True
        ):
            if ev[0] == "token" and ser_first_tok_wall_ms == 0.0:
                ser_first_tok_wall_ms = (time.perf_counter() - t0) * 1000.0
                ser_step0_ms = ev[2] / 1000.0
        ser_ready_ms = ser_first_tok_wall_ms - ser_step0_ms
        serial_handoff_ms.append(ser_ready_ms)
        serial_host_pf_ms.append(pf_l.prefill_ms)
        serial_bubble_ms.append(max(ser_ready_ms - pf_l.prefill_ms, 0.0))

        # (b) Layer-Streaming Pipelined PD: yield Layer l KV immediately after wk/wv, overlap with FFN + Layer l+1!
        t1 = time.perf_counter()
        st_first_tok_wall_ms = 0.0
        st_step0_ms = 0.0
        host_pf_ms = 0.0
        for ev in client.stream_pipelined_pd(
            long_ids, host_eng.prefill_streaming(long_ids, kv_fp16=True), host_eng.cfg.dim,
            max_new_tokens=8, kv_fp16=True, use_int8=True, use_fpga=True, co_decode=False
        ):
            if ev[0] == "first":
                host_pf_ms = ev[3]
            elif ev[0] == "token" and st_first_tok_wall_ms == 0.0:
                st_first_tok_wall_ms = (time.perf_counter() - t1) * 1000.0
                st_step0_ms = ev[2] / 1000.0
        st_ready_ms = st_first_tok_wall_ms - st_step0_ms
        stream_handoff_ms.append(st_ready_ms)
        stream_host_pf_ms.append(host_pf_ms)
        stream_bubble_ms.append(max(st_ready_ms - host_pf_ms, 0.0))

    serial_ttft_med = sorted(serial_handoff_ms)[1]
    stream_ttft_med = sorted(stream_handoff_ms)[1]
    serial_bub_med = sorted(serial_bubble_ms)[1]
    stream_bub_med = sorted(stream_bubble_ms)[1]
    bubble_saved_pct = (serial_bub_med - stream_bub_med) / max(serial_bub_med, 1e-6) * 100.0
    ttft_saved_pct = (serial_ttft_med - stream_ttft_med) / max(serial_ttft_med, 1e-6) * 100.0

    print("\n=== [2] PREFILL-TO-DECODE PIPELINE BUBBLE COMPARISON (LONG PROMPT, HOST CPU -> FPGA) ===")
    print(f"PYNQ FPGA v2 Standalone:             TTFT={sa_ttft_ms:7.2f} ms, Decode={sa_res.summary.decode_tps:.2f} tok/s")
    print(
        f"Serial PD (Prefill -> Full KV -> D): Ready={serial_ttft_med:6.2f} ms "
        f"(Host Prefill={sorted(serial_host_pf_ms)[1]:.2f} ms + Exposed KV Bubble={serial_bub_med:.2f} ms)"
    )
    print(
        f"Layer-Streaming Pipelined PD:        Ready={stream_ttft_med:6.2f} ms "
        f"(Host Prefill={sorted(stream_host_pf_ms)[1]:.2f} ms + Exposed KV Bubble={stream_bub_med:.2f} ms, "
        f"KV bubble reduced by {bubble_saved_pct:.1f}%, Ready TTFT reduced by {ttft_saved_pct:.1f}%)"
    )

    report = {
        "host_device": str(host_eng.device),
        "board_backend": ping.backend_name,
        "decode_tps": {
            "arm_fp32": round(arm_fp32.summary.decode_tps, 2),
            "arm_int8_neon": round(arm_q8.summary.decode_tps, 2),
            "fpga_v2_full_hw_argmax": round(fpga_v2.summary.decode_tps, 2),
            "split_co_decode_fpga_v2_cpu_head": round(co_sum.decode_tps, 2),
        },
        "speedups": {
            "fpga_v2_vs_arm_neon": round(fpga_v2.summary.decode_tps / max(arm_q8.summary.decode_tps, 1e-6), 2),
            "fpga_v2_vs_arm_fp32": round(fpga_v2.summary.decode_tps / max(arm_fp32.summary.decode_tps, 1e-6), 2),
            "split_v2_vs_fpga_v2_full": round(co_sum.decode_tps / max(fpga_v2.summary.decode_tps, 1e-6), 2),
        },
        "alignment": {
            "fpga_v2_vs_arm_q8": f"{fpga_match}/{n_cmp}",
            "co_decode_vs_arm_q8": f"{co_match}/{n_co}",
        },
        "prefill_pipeline_long_prompt": {
            "standalone_fpga_v2_ttft_ms": round(sa_ttft_ms, 2),
            "standalone_fpga_v2_decode_tps": round(sa_res.summary.decode_tps, 2),
            "serial_pd_ready_ms": round(serial_ttft_med, 2),
            "serial_pd_exposed_kv_bubble_ms": round(serial_bub_med, 2),
            "streaming_pd_ready_ms": round(stream_ttft_med, 2),
            "streaming_pd_exposed_kv_bubble_ms": round(stream_bub_med, 2),
            "kv_bubble_reduction_pct": round(bubble_saved_pct, 2),
            "ready_ttft_reduction_pct": round(ttft_saved_pct, 2),
        },
    }
    out_path = ROOT / "docs" / "bench_phase3_critical_path_v2.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\n[SAVED] Phase 3 Critical-Path Benchmark -> {out_path}")


if __name__ == "__main__":
    main()
