import json
import pathlib
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor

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


def run_co_decode(eng: GPULlama2Engine, client: PynqDecodeClient, pf, max_new: int, use_fpga: bool):
    tokens = [pf.first_token]
    kv_send_ms = 0.0
    summary = None
    for ev in client.stream_co_decode_with_kv(
        pf.prompt_len, pf.first_token, pf.kv_cache, eng.cfg.dim,
        eng.lm_head_argmax, max_new_tokens=max_new, use_int8=True, use_fpga=use_fpga
    ):
        if ev[0] == "token":
            tokens.append(ev[1])
        else:
            kv_send_ms, summary = ev[1], ev[2]
    return tokens, kv_send_ms, summary


def main() -> None:
    model_dir = ROOT / "models" / "tinystories15m"
    tok = Llama2Tokenizer(model_dir / "tokenizer.bin")
    eng = GPULlama2Engine(model_dir / "stories15M.bin")
    client = PynqDecodeClient("192.168.2.99", 5000)

    ping = client.ping()
    print(f"[PING PYNQ1] backend={ping.backend_name}, seq_len={ping.reserved}")

    short_ids = tok.encode(SHORT_PROMPT)
    long_ids = tok.encode(LONG_PROMPT)
    max_new = 64

    # Warmup GPU
    eng.prefill(short_ids, kv_fp16=True)

    # 1. Exact hardware vs software alignment + speedup on short prompt
    gpu_ref = eng.generate_full(short_ids, max_new_tokens=max_new)
    pf_s = eng.prefill(short_ids, kv_fp16=True)

    arm_fp32 = client.decode_with_kv(pf_s.prompt_len, pf_s.first_token, pf_s.kv_cache, max_new, use_int8=False, use_fpga=False)
    arm_q8   = client.decode_with_kv(pf_s.prompt_len, pf_s.first_token, pf_s.kv_cache, max_new, use_int8=True, use_fpga=False)
    fpga_q8  = client.decode_with_kv(pf_s.prompt_len, pf_s.first_token, pf_s.kv_cache, max_new, use_int8=True, use_fpga=True)

    co_arm_toks, _, co_arm_sum = run_co_decode(eng, client, pf_s, max_new, use_fpga=False)
    co_fpga_toks, co_kv_ms, co_fpga_sum = run_co_decode(eng, client, pf_s, max_new, use_fpga=True)

    n_cmp = min(len(arm_q8.tokens), len(fpga_q8.tokens))
    fpga_vs_arm_match = sum(a == b for a, b in zip(arm_q8.tokens[:n_cmp], fpga_q8.tokens[:n_cmp]))
    n_gpu = min(len(gpu_ref["tokens"]), len(fpga_q8.tokens))
    fpga_vs_gpu_match = sum(a == b for a, b in zip(gpu_ref["tokens"][:n_gpu], fpga_q8.tokens[:n_gpu]))

    print("\n=== [1] PYNQ-Z2 HARDWARE ACCELERATION & SPLIT CO-DECODE ===")
    print(f"ARM FP32 Full Decode:         {arm_fp32.summary.decode_tps:6.2f} tok/s  (backend={arm_fp32.summary.backend_name})")
    print(f"ARM INT8 NEON Full Decode:    {arm_q8.summary.decode_tps:6.2f} tok/s  (backend={arm_q8.summary.backend_name})")
    print(
        f"FPGA PL 4-HP Full Decode:     {fpga_q8.summary.decode_tps:6.2f} tok/s  "
        f"(backend={fpga_q8.summary.backend_name}, {fpga_q8.summary.decode_tps/arm_q8.summary.decode_tps:.2f}x vs NEON, "
        f"{fpga_q8.summary.decode_tps/arm_fp32.summary.decode_tps:.2f}x vs FP32)"
    )
    print(f"Split Co-Decode (ARM NEON):   {co_arm_sum.decode_tps:6.2f} tok/s")
    print(
        f"Split Co-Decode (FPGA PL):    {co_fpga_sum.decode_tps:6.2f} tok/s  "
        f"({co_fpga_sum.decode_tps/fpga_q8.summary.decode_tps:.2f}x vs FPGA Full, "
        f"{co_fpga_sum.decode_tps/arm_q8.summary.decode_tps:.2f}x vs ARM Full!)"
    )
    print(f"RTX 4060 GPU Full Reference:  {gpu_ref['decode_tps']:6.2f} tok/s")
    print(f"Exact match FPGA vs ARM_Q8:   {fpga_vs_arm_match}/{n_cmp}, FPGA vs GPU: {fpga_vs_gpu_match}/{n_gpu}")

    # 2. Long prompt PD Disaggregation TTFT comparison
    pf_l = eng.prefill(long_ids, kv_fp16=True)
    sa_fpga = client.run_standalone(long_ids, max_new_tokens=max_new, use_int8=True, use_fpga=True)
    pd_fpga = client.decode_with_kv(pf_l.prompt_len, pf_l.first_token, pf_l.kv_cache, max_new, use_int8=True, use_fpga=True)
    sa_ttft_ms = sa_fpga.summary.prefill_us / 1000.0
    pd_ttft_ms = pf_l.prefill_ms + pf_l.kv_pack_ms + pd_fpga.kv_send_ms

    print("\n=== [2] LONG PROMPT PD DISAGGREGATION (FPGA PL) ===")
    print(f"PYNQ FPGA Standalone:         TTFT={sa_ttft_ms:.2f} ms, Decode={sa_fpga.summary.decode_tps:.2f} tok/s")
    print(
        f"GPU Prefill + PYNQ FPGA:      TTFT={pd_ttft_ms:.2f} ms ({sa_ttft_ms/max(pd_ttft_ms,0.01):.1f}x TTFT speedup), "
        f"Decode={pd_fpga.summary.decode_tps:.2f} tok/s"
    )

    # 3. Steady-State Concurrent Aggregate TPS (RTX 4060 Only vs RTX 4060 + PYNQ-Z2 FPGA PL)
    warmup_s, measure_s = 1.0, 6.0
    gpu_lock = threading.Lock()

    gpu_only_ts: list[float] = []
    t0 = time.perf_counter()
    ws0, we0 = t0 + warmup_s, t0 + warmup_s + measure_s
    while time.perf_counter() < we0:
        eng.generate_full(long_ids, max_new_tokens=96, on_token_ts=gpu_only_ts.append)
    gpu_only_tps = sum(1 for ts in gpu_only_ts if ws0 <= ts <= we0) / measure_s

    gpu_lane_ts: list[float] = []
    fpga_lane_ts: list[float] = []
    t1 = time.perf_counter()
    ws1, we1 = t1 + warmup_s, t1 + warmup_s + measure_s

    def gpu_worker():
        while time.perf_counter() < we1:
            eng.generate_full(long_ids, max_new_tokens=96, step_lock=gpu_lock, on_token_ts=gpu_lane_ts.append)

    def fpga_worker():
        while time.perf_counter() < we1:
            with gpu_lock:
                pf = eng.prefill(long_ids, kv_fp16=True)
            fpga_lane_ts.append(time.perf_counter())
            client.decode_with_kv(
                pf.prompt_len, pf.first_token, pf.kv_cache,
                max_new_tokens=64, use_int8=True, use_fpga=True,
                on_token=lambda _tok, _us: fpga_lane_ts.append(time.perf_counter()),
            )

    with ThreadPoolExecutor(max_workers=2) as pool:
        fg = pool.submit(gpu_worker)
        ff = pool.submit(fpga_worker)
        fg.result()
        ff.result()

    gpu_lane_tps = sum(1 for ts in gpu_lane_ts if ws1 <= ts <= we1) / measure_s
    fpga_lane_tps = sum(1 for ts in fpga_lane_ts if ws1 <= ts <= we1) / measure_s
    hetero_total_tps = gpu_lane_tps + fpga_lane_tps
    gain_pct = (hetero_total_tps - gpu_only_tps) / max(gpu_only_tps, 1e-6) * 100.0

    print("\n=== [3] STEADY-STATE CONCURRENT AGGREGATE TPS (RTX 4060 vs RTX 4060 + FPGA PL) ===")
    print(f"Baseline (RTX 4060 Only):       {gpu_only_tps:.2f} tok/s")
    print(
        f"Hetero (RTX 4060 + PYNQ FPGA):  {hetero_total_tps:.2f} tok/s "
        f"[GPU lane={gpu_lane_tps:.2f} + FPGA lane={fpga_lane_tps:.2f} tok/s, net={gain_pct:+.2f}%]"
    )

    out = {
        "board_backend": ping.backend_name,
        "decode_tps": {
            "arm_fp32": round(arm_fp32.summary.decode_tps, 2),
            "arm_int8_neon": round(arm_q8.summary.decode_tps, 2),
            "fpga_pl_full": round(fpga_q8.summary.decode_tps, 2),
            "split_co_decode_arm": round(co_arm_sum.decode_tps, 2),
            "split_co_decode_fpga": round(co_fpga_sum.decode_tps, 2),
            "rtx4060_full": round(gpu_ref["decode_tps"], 2),
        },
        "speedups": {
            "fpga_vs_arm_neon": round(fpga_q8.summary.decode_tps / max(arm_q8.summary.decode_tps, 1e-6), 2),
            "fpga_vs_arm_fp32": round(fpga_q8.summary.decode_tps / max(arm_fp32.summary.decode_tps, 1e-6), 2),
            "split_fpga_vs_fpga_full": round(co_fpga_sum.decode_tps / max(fpga_q8.summary.decode_tps, 1e-6), 2),
            "split_fpga_vs_arm_full": round(co_fpga_sum.decode_tps / max(arm_q8.summary.decode_tps, 1e-6), 2),
        },
        "alignment": {
            "fpga_vs_arm_q8": f"{fpga_vs_arm_match}/{n_cmp}",
            "fpga_vs_gpu": f"{fpga_vs_gpu_match}/{n_gpu}",
        },
        "pd_long_prompt": {
            "standalone_fpga_ttft_ms": round(sa_ttft_ms, 2),
            "disagg_fpga_ttft_ms": round(pd_ttft_ms, 2),
            "ttft_speedup": round(sa_ttft_ms / max(pd_ttft_ms, 0.01), 2),
        },
        "concurrent_tps": {
            "gpu_only_tps": round(gpu_only_tps, 2),
            "hetero_gpu_lane_tps": round(gpu_lane_tps, 2),
            "hetero_fpga_lane_tps": round(fpga_lane_tps, 2),
            "hetero_total_tps": round(hetero_total_tps, 2),
            "net_tps_gain_pct": round(gain_pct, 2),
        },
    }
    out_path = ROOT / "docs" / "bench_phase2_fpga_accel.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\n[SAVED] FPGA Benchmark JSON -> {out_path}")


if __name__ == "__main__":
    main()
