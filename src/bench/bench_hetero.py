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


LONG_PROMPT = (
    "Once upon a time, in a quiet little town near the green mountains, "
    "there lived a curious girl named Lily and her tiny silver robot named Pip. "
    "Every morning after breakfast, Lily and Pip walked down the sunny road to the old workshop "
    "where her grandfather built clocks and glowing music boxes."
)


def run_alignment_test(eng: GPULlama2Engine, tok: Llama2Tokenizer, client: PynqDecodeClient) -> dict:
    prompt = "Once upon a time, there was a little robot who lived on a green board."
    ids = tok.encode(prompt)
    max_new = 64

    gpu_res = eng.generate_full(ids, max_new_tokens=max_new)
    pf_fp32 = eng.prefill(ids, kv_fp16=False)
    pynq_fp32 = client.decode_with_kv(
        pf_fp32.prompt_len, pf_fp32.first_token, pf_fp32.kv_cache,
        max_new_tokens=max_new, use_int8=False, use_fpga=False,
    )

    pf_fp16 = eng.prefill(ids, kv_fp16=True)
    pynq_q8 = client.decode_with_kv(
        pf_fp16.prompt_len, pf_fp16.first_token, pf_fp16.kv_cache,
        max_new_tokens=max_new, use_int8=True, use_fpga=False,
    )

    n_cmp = min(len(gpu_res["tokens"]), len(pynq_fp32.tokens))
    exact_match_fp32 = sum(a == b for a, b in zip(gpu_res["tokens"][:n_cmp], pynq_fp32.tokens[:n_cmp]))
    n_cmp_q8 = min(len(gpu_res["tokens"]), len(pynq_q8.tokens))
    match_q8 = sum(a == b for a, b in zip(gpu_res["tokens"][:n_cmp_q8], pynq_q8.tokens[:n_cmp_q8]))

    print("\n=== [1] CROSS-DEVICE ALIGNMENT TEST ===")
    print(f"Prompt tokens: {len(ids)}, generated: {n_cmp}")
    print(f"GPU vs GPU-Prefill+PYNQ-FP32 token match: {exact_match_fp32}/{n_cmp}")
    print(f"GPU vs GPU-Prefill+PYNQ-Q8_0 token match: {match_q8}/{n_cmp_q8}")
    print(f"PYNQ FP32 decode: {pynq_fp32.summary.decode_tps:.2f} tok/s (KV recv {pynq_fp32.summary.kv_recv_us/1000:.2f} ms)")
    print(f"PYNQ Q8_0 decode: {pynq_q8.summary.decode_tps:.2f} tok/s (KV recv {pynq_q8.summary.kv_recv_us/1000:.2f} ms)")
    print(f"[GPU TEXT]  {tok.decode(ids + gpu_res['tokens'][:40])}")
    print(f"[PYNQ FP32] {tok.decode(ids + pynq_fp32.tokens[:40])}")
    print(f"[PYNQ Q8_0] {tok.decode(ids + pynq_q8.tokens[:40])}")

    return {
        "prompt_tokens": len(ids),
        "fp32_exact_match": f"{exact_match_fp32}/{n_cmp}",
        "q8_match": f"{match_q8}/{n_cmp_q8}",
        "pynq_fp32_tps": round(pynq_fp32.summary.decode_tps, 2),
        "pynq_q8_tps": round(pynq_q8.summary.decode_tps, 2),
        "kv_fp32_bytes": int(pf_fp32.kv_cache.nbytes),
        "kv_fp16_bytes": int(pf_fp16.kv_cache.nbytes),
        "kv_fp32_recv_ms": round(pynq_fp32.summary.kv_recv_us / 1000.0, 2),
        "kv_fp16_recv_ms": round(pynq_q8.summary.kv_recv_us / 1000.0, 2),
    }


def run_pd_disagg_test(eng: GPULlama2Engine, tok: Llama2Tokenizer, client: PynqDecodeClient) -> dict:
    ids = tok.encode(LONG_PROMPT)
    max_new = 64

    standalone = client.run_standalone(ids, max_new_tokens=max_new, use_int8=True, use_fpga=False)
    standalone_ttft_ms = standalone.summary.prefill_us / 1000.0

    pf = eng.prefill(ids, kv_fp16=True)
    disagg = client.decode_with_kv(
        pf.prompt_len, pf.first_token, pf.kv_cache,
        max_new_tokens=max_new, use_int8=True, use_fpga=False,
    )
    disagg_ttft_ms = pf.prefill_ms + pf.kv_pack_ms + disagg.kv_send_ms
    ttft_speedup = standalone_ttft_ms / max(disagg_ttft_ms, 0.01)

    print("\n=== [2] PD DISAGGREGATION TTFT & BREAKDOWN (LONG PROMPT) ===")
    print(f"Prompt tokens: {len(ids)}, KV FP16 size: {pf.kv_cache.nbytes / 1024:.1f} KB")
    print(f"PYNQ Standalone (Q8_0): TTFT={standalone_ttft_ms:.2f} ms, Decode={standalone.summary.decode_tps:.2f} tok/s")
    print(
        f"GPU Prefill + PYNQ Decode (Q8_0): GPU_Prefill={pf.prefill_ms:.2f} ms, "
        f"KV_Send={disagg.kv_send_ms:.2f} ms, Board_KV_Load={disagg.summary.kv_recv_us/1000:.2f} ms, "
        f"TTFT={disagg_ttft_ms:.2f} ms ({ttft_speedup:.1f}x TTFT speedup!), "
        f"Decode={disagg.summary.decode_tps:.2f} tok/s"
    )

    return {
        "prompt_tokens": len(ids),
        "kv_fp16_kb": round(pf.kv_cache.nbytes / 1024.0, 1),
        "standalone_ttft_ms": round(standalone_ttft_ms, 2),
        "standalone_decode_tps": round(standalone.summary.decode_tps, 2),
        "gpu_prefill_ms": round(pf.prefill_ms, 2),
        "eth_kv_send_ms": round(disagg.kv_send_ms, 2),
        "board_kv_load_ms": round(disagg.summary.kv_recv_us / 1000.0, 2),
        "disagg_ttft_ms": round(disagg_ttft_ms, 2),
        "ttft_speedup": round(ttft_speedup, 2),
        "disagg_decode_tps": round(disagg.summary.decode_tps, 2),
    }


def run_concurrent_tps_test(eng: GPULlama2Engine, tok: Llama2Tokenizer, client: PynqDecodeClient) -> dict:
    ids = tok.encode(LONG_PROMPT)
    warmup_s = 1.0
    measure_s = 6.0
    total_s = warmup_s + measure_s
    gpu_lock = threading.Lock()

    # Baseline: RTX 4060 Only (steady-state token timestamps inside [t0+warmup_s, t0+total_s])
    gpu_only_ts: list[float] = []
    t0 = time.perf_counter()
    win_start_0 = t0 + warmup_s
    win_end_0 = t0 + total_s
    while time.perf_counter() < win_end_0:
        eng.generate_full(ids, max_new_tokens=96, on_token_ts=gpu_only_ts.append)
    gpu_only_count = sum(1 for ts in gpu_only_ts if win_start_0 <= ts <= win_end_0)
    gpu_only_tps = gpu_only_count / measure_s

    # Heterogeneous Mode: RTX 4060 serves GPU lane + fine-grained Prefill for PYNQ-Z2 Decode lane
    gpu_lane_ts: list[float] = []
    pynq_lane_ts: list[float] = []
    t1 = time.perf_counter()
    win_start_1 = t1 + warmup_s
    win_end_1 = t1 + total_s

    def gpu_worker() -> None:
        while time.perf_counter() < win_end_1:
            eng.generate_full(ids, max_new_tokens=96, step_lock=gpu_lock, on_token_ts=gpu_lane_ts.append)

    def pynq_worker() -> None:
        while time.perf_counter() < win_end_1:
            with gpu_lock:
                pf = eng.prefill(ids, kv_fp16=True)
            pynq_lane_ts.append(time.perf_counter())
            client.decode_with_kv(
                pf.prompt_len, pf.first_token, pf.kv_cache,
                max_new_tokens=64, use_int8=True, use_fpga=False,
                on_token=lambda _tok, _us: pynq_lane_ts.append(time.perf_counter()),
            )

    with ThreadPoolExecutor(max_workers=2) as pool:
        f_gpu = pool.submit(gpu_worker)
        f_pynq = pool.submit(pynq_worker)
        f_gpu.result()
        f_pynq.result()

    gpu_lane_count = sum(1 for ts in gpu_lane_ts if win_start_1 <= ts <= win_end_1)
    pynq_lane_count = sum(1 for ts in pynq_lane_ts if win_start_1 <= ts <= win_end_1)
    gpu_lane_tps = gpu_lane_count / measure_s
    pynq_lane_tps = pynq_lane_count / measure_s
    hetero_total_tps = gpu_lane_tps + pynq_lane_tps
    tps_gain_pct = (hetero_total_tps - gpu_only_tps) / max(gpu_only_tps, 1e-6) * 100.0

    print("\n=== [3] STEADY-STATE CONCURRENT AGGREGATE TPS (6.0s WINDOW) ===")
    print(f"Baseline (RTX 4060 Only):       {gpu_only_tps:.2f} tok/s ({gpu_only_count} toks / {measure_s:.1f}s)")
    print(
        f"Hetero (RTX 4060 + PYNQ-Z2 #1): {hetero_total_tps:.2f} tok/s "
        f"[GPU lane={gpu_lane_tps:.2f} + PYNQ lane={pynq_lane_tps:.2f} tok/s, net={tps_gain_pct:+.2f}%]"
    )

    return {
        "window_s": measure_s,
        "gpu_only_tps": round(gpu_only_tps, 2),
        "hetero_gpu_lane_tps": round(gpu_lane_tps, 2),
        "hetero_pynq_lane_tps": round(pynq_lane_tps, 2),
        "hetero_total_tps": round(hetero_total_tps, 2),
        "net_tps_gain_pct": round(tps_gain_pct, 2),
    }


def main() -> None:
    model_dir = ROOT / "models" / "tinystories15m"
    tok = Llama2Tokenizer(model_dir / "tokenizer.bin")
    eng = GPULlama2Engine(model_dir / "stories15M.bin")
    client = PynqDecodeClient("192.168.2.99", 5000)

    status = client.ping()
    print(f"[PING PYNQ1] Connected! backend={status.backend_name}, seq_len={status.reserved}")

    # Warmup GPU
    eng.prefill(tok.encode("Hello"), kv_fp16=True)

    report = {
        "board_ping": {"backend": status.backend_name, "seq_len": status.reserved},
        "alignment": run_alignment_test(eng, tok, client),
        "pd_disaggregation": run_pd_disagg_test(eng, tok, client),
        "concurrent_tps": run_concurrent_tps_test(eng, tok, client),
    }
    out_path = ROOT / "docs" / "bench_phase1_tinystories15m.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\n[SAVED] Benchmark JSON -> {out_path}")


if __name__ == "__main__":
    main()
