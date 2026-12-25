"""Zero-recompile Dual-Deque Heterogeneous Work-Stealing Benchmark (RTX 4060 Head || PYNQ-Z2 v4 Tail).

Three strictly fair B=1 single-stream arms on identical N=64 deterministic chunks:
1. ws_gpu_only : Lock-free pure RTX 4060 PyTorch Eager FP32 single-stream baseline.
2. ws_gpu_arm  : Identical dual-deque framework with PYNQ-Z2 ARM NEON INT8 tail stealing (use_fpga=False).
3. ws_gpu_fpga : Identical dual-deque framework with PYNQ-Z2 v4 PL hardware tail stealing (use_fpga=True, ACT_ARGMAX).
"""

from __future__ import annotations

import argparse
import collections
import json
import os
import pathlib
import sys
import threading
import time

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.gateway.gpu_engine import GPULlama2Engine  # noqa: E402
from src.gateway.pynq_client import PynqDecodeClient  # noqa: E402
from src.gateway.tokenizer import Llama2Tokenizer  # noqa: E402

BOARD_CMA_MB = 16.48  # Measured 43 packed Q8_0 matrices in PYNQ-Z2 CMA

ACTORS = ["Lily", "Tom", "Mia", "Ben", "Anna", "Sam", "Nora", "Leo"]
PLACES = [
    "in a quiet sunny garden near the green hills",
    "inside an old wooden workshop by the clear river",
    "along a winding forest path under tall pine trees",
    "beside a calm blue lake behind the village school",
    "near a bright stone bridge over the silver stream",
    "at the edge of a cozy meadow full of wildflowers",
    "on top of a windy grassy hill facing the ocean",
    "inside a warm little library filled with picture books",
]
OPENERS = [
    "Once upon a time, {a} walked {p} and found a tiny glowing music box.",
    "One bright morning, {a} sat {p} and began painting a cheerful wooden boat.",
    "Every afternoon after school, {a} visited {p} to watch a clever little bird.",
    "On a gentle spring day, {a} discovered a shiny silver key {p} and smiled.",
]


def build_prompts(n_chunks: int) -> list[str]:
    out: list[str] = []
    for i in range(n_chunks):
        a = ACTORS[i % len(ACTORS)]
        p = PLACES[(i // len(ACTORS)) % len(PLACES)]
        tpl = OPENERS[(i // 4) % len(OPENERS)]
        out.append(tpl.format(a=a, p=p))
    return out


def resolve_model_dir() -> pathlib.Path:
    for cand in (
        ROOT / "models" / "tinystories15m",
        ROOT.parent / "exp_final" / "models" / "tinystories15m",
    ):
        if (cand / "stories15M.bin").exists() and (cand / "tokenizer.bin").exists():
            return cand
    raise FileNotFoundError("Cannot locate stories15M.bin & tokenizer.bin")


class _WsHud:
    """Atomic HUD writer publishing dual-deque head/tail convergence to live_demo_dashboard."""

    def __init__(self, mode: str, total_chunks: int, use_fpga: bool) -> None:
        os.environ.setdefault("MINERU_LIVE_HUD_JSON", str(ROOT / "tmp" / "live_demo_hud.json"))
        raw = os.environ.get("MINERU_LIVE_HUD_JSON", "").strip()
        self.path = pathlib.Path(raw) if raw else None
        self.lock = threading.Lock()
        self.t0 = time.perf_counter()
        self.state: dict = {
            "active": True, "kind": "worksteal", "mode": mode, "phase": "running",
            "total_pages": total_chunks, "vlm_done_pages": 0, "done_pages": 0,
            "total_chunks": total_chunks, "gpu_done_chunks": 0, "board_done_chunks": 0,
            "current_stage": f"启动 {mode} ({total_chunks} 分块双端工作窃取)",
            "docs": [], "chunks": [],
            "fpga": {"enabled": use_fpga, "hw_version": 4, "cma_used_mb": BOARD_CMA_MB if use_fpga else 0.0,
                     "total_ops": 0, "total_board_ms": 0.0},
            "elapsed_s": 0.0, "exec_s": 0.0, "updated_ts": time.time(),
        }
        self._flush()

    def step(self, gpu_ch: int, board_ch: int, stage: str, board_ms: float = 0.0, board_ops: int = 0) -> None:
        if self.path is None:
            return
        with self.lock:
            el = round(time.perf_counter() - self.t0, 2)
            self.state.update({
                "gpu_done_chunks": gpu_ch, "board_done_chunks": board_ch,
                "vlm_done_pages": gpu_ch, "done_pages": gpu_ch + board_ch,
                "current_stage": stage, "elapsed_s": el, "exec_s": el, "updated_ts": time.time(),
            })
            self.state["fpga"]["total_board_ms"] = round(board_ms, 1)
            self.state["fpga"]["total_ops"] = board_ops
            self._flush_locked()

    def finish(self, summary: dict) -> None:
        if self.path is None:
            return
        with self.lock:
            self.state.update({
                "active": False, "phase": "done", "current_stage": f"完成 {summary['mode']}",
                "elapsed_s": summary["wall_s"], "exec_s": summary["wall_s"],
                "summary": summary, "updated_ts": time.time(),
            })
            self._flush_locked()

    def _flush(self) -> None:
        if self.path is None:
            return
        with self.lock:
            self._flush_locked()

    def _flush_locked(self) -> None:
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.path.with_suffix(".tmp")
            tmp.write_text(json.dumps(self.state, ensure_ascii=False), encoding="utf-8")
            os.replace(tmp, self.path)
        except Exception:
            pass


def run_gpu_only(
    eng: GPULlama2Engine,
    chunks: list[tuple[int, list[int]]],
    max_new: int,
    tok: Llama2Tokenizer | None = None,
) -> tuple[dict, dict[int, list[int]]]:
    hud = _WsHud("ws_gpu_only", len(chunks), use_fpga=False)
    ref_tokens: dict[int, list[int]] = {}
    tot_toks = 0
    chunk_times: list[float] = []
    t0 = time.perf_counter()
    for done, (cid, pids) in enumerate(chunks, 1):
        tc0 = time.perf_counter()
        r = eng.generate_full(pids, max_new_tokens=max_new, step_lock=None)
        dt = time.perf_counter() - tc0
        chunk_times.append(dt)
        ref_tokens[cid] = r["tokens"]
        tot_toks += len(r["tokens"]) - 1
        hud.step(done, 0, f"纯 GPU 完成分块 {done}/{len(chunks)}")
        if tok is not None:
            snip = tok.decode(r["tokens"]).replace("\n", " ").strip()[:86]
            print(f"[GPU  头 #{cid:02d} | {dt:.2f}s] {snip}", flush=True)
    wall = time.perf_counter() - t0
    summary = {
        "mode": "ws_gpu_only", "total_chunks": len(chunks), "max_new_tokens": max_new,
        "wall_s": round(wall, 3), "exec_s": round(wall, 3), "total_wall_s": round(wall, 3),
        "gpu_chunks": len(chunks), "board_chunks": 0, "total_tokens": tot_toks,
        "aggregate_tps": round(tot_toks / max(wall, 1e-6), 2),
        "gpu_end_s": round(wall, 3), "board_end_s": 0.0, "board_busy_s": 0.0,
        "board_duty_pct": 0.0, "mean_gpu_chunk_s": round(sum(chunk_times) / max(len(chunk_times), 1), 3),
        "fpga_stats": {"enabled": False},
    }
    hud.finish(summary)
    return summary, ref_tokens


def run_worksteal(
    eng: GPULlama2Engine,
    chunks: list[tuple[int, list[int]]],
    max_new: int,
    use_fpga: bool,
    host: str,
    port: int,
    watermark_k: float = 1.05,
    tok: Llama2Tokenizer | None = None,
) -> tuple[dict, dict[int, tuple[str, list[int]]]]:
    mode = "ws_gpu_fpga" if use_fpga else "ws_gpu_arm"
    hud = _WsHud(mode, len(chunks), use_fpga=use_fpga)
    dq = collections.deque(chunks)
    dq_lock = threading.Lock()
    gpu_lock = threading.Lock()
    results: dict[int, tuple[str, list[int]]] = {}
    st: dict = {
        "gpu_ch": 0, "board_ch": 0, "gpu_toks": 0, "board_toks": 0,
        "board_busy_s": 0.0, "board_dec_ms": 0.0, "board_ops": 0,
        "gpu_end_s": 0.0, "board_end_s": 0.0, "stopped_by_watermark": False,
        "t_gpu_ema": None, "t_board_ema": None, "gpu_cur_t0": None,
    }
    t0 = time.perf_counter()

    def gpu_worker() -> None:
        while True:
            with dq_lock:
                if not dq:
                    st["gpu_cur_t0"] = None
                    break
                cid, pids = dq.popleft()
                st["gpu_cur_t0"] = time.perf_counter()
            tc0 = time.perf_counter()
            r = eng.generate_full(pids, max_new_tokens=max_new, step_lock=gpu_lock)
            dt = time.perf_counter() - tc0
            results[cid] = ("gpu", r["tokens"])
            with dq_lock:
                st["gpu_ch"] += 1
                st["gpu_toks"] += len(r["tokens"]) - 1
                st["t_gpu_ema"] = dt if st["t_gpu_ema"] is None else (0.65 * st["t_gpu_ema"] + 0.35 * dt)
                g_c, b_c, b_ms, b_op = st["gpu_ch"], st["board_ch"], st["board_dec_ms"], st["board_ops"]
            hud.step(g_c, b_c, f"GPU 头部 #{cid} 完成 | 已合拢 {g_c}+{b_c}/{len(chunks)}", b_ms, b_op)
            if tok is not None:
                snip = tok.decode(r["tokens"]).replace("\n", " ").strip()[:82]
                print(f"[GPU  头 #{cid:02d} | {dt:.2f}s] {snip}", flush=True)
        st["gpu_end_s"] = time.perf_counter() - t0

    def board_worker() -> None:
        cli = PynqDecodeClient(host, port)
        while True:
            with dq_lock:
                rem = len(dq)
                if rem == 0:
                    break
                if st["board_ch"] > 0 and st["t_gpu_ema"] is not None and st["t_board_ema"] is not None:
                    r_gpu = 0.0
                    if st["gpu_cur_t0"] is not None:
                        r_gpu = max(0.0, st["t_gpu_ema"] - (time.perf_counter() - st["gpu_cur_t0"]))
                    rem_after = rem - 1
                    if r_gpu + rem_after * st["t_gpu_ema"] < watermark_k * st["t_board_ema"]:
                        st["stopped_by_watermark"] = True
                        break
                cid, pids = dq.pop()
            tb0 = time.perf_counter()
            with gpu_lock:
                pf = eng.prefill(pids, kv_fp16=True)
            res = cli.decode_with_kv(
                pf.prompt_len, pf.first_token, pf.kv_cache,
                max_new_tokens=max_new, use_int8=True, use_fpga=use_fpga,
            )
            dt = time.perf_counter() - tb0
            n_gen = len(res.tokens) - 1
            results[cid] = ("board", res.tokens)
            with dq_lock:
                st["board_ch"] += 1
                st["board_toks"] += n_gen
                st["board_busy_s"] += dt
                st["board_dec_ms"] += res.summary.decode_total_us / 1000.0
                st["board_ops"] += n_gen * 43  # 43 GEMV matrix ops/token on 6L TinyStories-15M
                st["t_board_ema"] = dt if st["t_board_ema"] is None else (0.65 * st["t_board_ema"] + 0.35 * dt)
                g_c, b_c, b_ms, b_op = st["gpu_ch"], st["board_ch"], st["board_dec_ms"], st["board_ops"]
            tag = "FPGA" if use_fpga else "ARM"
            hud.step(g_c, b_c, f"{tag} 尾部窃取 #{cid} | 已合拢 {g_c}+{b_c}/{len(chunks)}", b_ms, b_op)
            if tok is not None:
                snip = tok.decode(res.tokens).replace("\n", " ").strip()[:82]
                tps_c = n_gen / max(dt, 1e-6)
                print(f"[{tag:4s} 尾 #{cid:02d} | {dt:.2f}s | {tps_c:.1f} tok/s] {snip}", flush=True)
        st["board_end_s"] = time.perf_counter() - t0

    tg = threading.Thread(target=gpu_worker, name="ws_gpu")
    tb = threading.Thread(target=board_worker, name="ws_board")
    tg.start(); tb.start()
    tg.join(); tb.join()
    wall = time.perf_counter() - t0
    tot_toks = st["gpu_toks"] + st["board_toks"]
    duty = st["board_busy_s"] / max(wall, 1e-6) * 100.0
    board_wall_tps = st["board_toks"] / max(st["board_busy_s"], 1e-6)
    board_internal_tps = st["board_toks"] / max(st["board_dec_ms"] / 1000.0, 1e-6)
    summary = {
        "mode": mode, "total_chunks": len(chunks), "max_new_tokens": max_new,
        "wall_s": round(wall, 3), "exec_s": round(wall, 3), "total_wall_s": round(wall, 3),
        "gpu_chunks": st["gpu_ch"], "board_chunks": st["board_ch"], "total_tokens": tot_toks,
        "aggregate_tps": round(tot_toks / max(wall, 1e-6), 2),
        "gpu_end_s": round(st["gpu_end_s"], 3), "board_end_s": round(st["board_end_s"], 3),
        "board_busy_s": round(st["board_busy_s"], 3), "board_duty_pct": round(duty, 1),
        "board_wall_tps": round(board_wall_tps, 2), "board_internal_tps": round(board_internal_tps, 2),
        "stopped_by_watermark": st["stopped_by_watermark"], "watermark_k": watermark_k,
        "fpga_stats": {
            "enabled": use_fpga, "hw_version": 4, "cma_used_mb": BOARD_CMA_MB if use_fpga else 0.0,
            "total_ops": st["board_ops"], "total_board_ms": round(st["board_dec_ms"], 1),
            "board_wall_tps": round(board_wall_tps, 2), "board_internal_tps": round(board_internal_tps, 2),
        },
    }
    hud.finish(summary)
    return summary, results


def verify_stolen_vs_arm_q8(
    eng: GPULlama2Engine,
    chunks_map: dict[int, list[int]],
    fpga_results: dict[int, tuple[str, list[int]]],
    ref_fp32: dict[int, list[int]],
    max_new: int,
    host: str,
    port: int,
) -> dict:
    """Non-timed post-run 100%-coverage ARM Q8 alignment audit on ALL FPGA-stolen chunks."""
    cli = PynqDecodeClient(host, port)
    stolen_ids = sorted(cid for cid, (who, _) in fpga_results.items() if who == "board")
    m_arm, tot_arm, m_fp32, tot_fp32 = 0, 0, 0, 0
    for cid in stolen_ids:
        pids = chunks_map[cid]
        fpga_toks = fpga_results[cid][1]
        pf = eng.prefill(pids, kv_fp16=True)
        arm_res = cli.decode_with_kv(
            pf.prompt_len, pf.first_token, pf.kv_cache,
            max_new_tokens=max_new, use_int8=True, use_fpga=False,
        )
        arm_toks = arm_res.tokens
        k = min(len(fpga_toks), len(arm_toks))
        m_arm += sum(a == b for a, b in zip(fpga_toks[:k], arm_toks[:k]))
        tot_arm += k
        if cid in ref_fp32:
            r32 = ref_fp32[cid]
            k2 = min(len(fpga_toks), len(r32))
            m_fp32 += sum(a == b for a, b in zip(fpga_toks[:k2], r32[:k2]))
            tot_fp32 += k2
    return {
        "stolen_chunks_verified": len(stolen_ids),
        "fpga_vs_arm_q8_matched": m_arm, "fpga_vs_arm_q8_total": tot_arm,
        "fpga_vs_arm_q8_pct": round(m_arm / max(tot_arm, 1) * 100.0, 3),
        "fpga_vs_gpu_fp32_matched": m_fp32, "fpga_vs_gpu_fp32_total": tot_fp32,
        "fpga_vs_gpu_fp32_pct": round(m_fp32 / max(tot_fp32, 1) * 100.0, 2),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--chunks", type=int, default=64)
    ap.add_argument("--max-new", type=int, default=96)
    ap.add_argument("--modes", default="ws_gpu_only,ws_gpu_arm,ws_gpu_fpga")
    ap.add_argument("--single-mode", default="")
    ap.add_argument("--host", default="192.168.2.99")
    ap.add_argument("--port", type=int, default=5000)
    ap.add_argument("--watermark-k", type=float, default=1.05)
    ap.add_argument("--skip-align", action="store_true")
    ap.add_argument("--out", default=str(ROOT / "docs" / "bench_dual_deque_workstealing.json"))
    args = ap.parse_args()

    mdir = resolve_model_dir()
    tok = Llama2Tokenizer(mdir / "tokenizer.bin")
    eng = GPULlama2Engine(mdir / "stories15M.bin")
    chunks = [(i, tok.encode(p)) for i, p in enumerate(build_prompts(args.chunks))]
    chunks_map = dict(chunks)
    modes = [args.single_mode] if args.single_mode else [m.strip() for m in args.modes.split(",") if m.strip()]

    _ = eng.generate_full(chunks[0][1], max_new_tokens=16)
    board_backend = "none"
    if any(m != "ws_gpu_only" for m in modes):
        cli = PynqDecodeClient(args.host, args.port)
        board_backend = cli.ping().backend_name
        pf0 = eng.prefill(chunks[0][1], kv_fp16=True)
        _ = cli.decode_with_kv(pf0.prompt_len, pf0.first_token, pf0.kv_cache, 16, use_int8=True, use_fpga=True)

    arms, ref_fp32, fpga_res = {}, {}, {}
    for m in modes:
        if m == "ws_gpu_only":
            arms[m], ref_fp32 = run_gpu_only(eng, chunks, args.max_new, tok=tok)
        elif m == "ws_gpu_arm":
            arms[m], _ = run_worksteal(eng, chunks, args.max_new, False, args.host, args.port, args.watermark_k, tok=tok)
        elif m == "ws_gpu_fpga":
            arms[m], fpga_res = run_worksteal(eng, chunks, args.max_new, True, args.host, args.port, args.watermark_k, tok=tok)
        else:
            raise ValueError(f"Unsupported mode: {m}")
        s = arms[m]
        print(f"[{m.upper()}] wall={s['wall_s']:.3f}s | gpu={s['gpu_chunks']}ch board={s['board_chunks']}ch | duty={s['board_duty_pct']:.1f}% | toks={s['total_tokens']} ({s['aggregate_tps']:.2f} tok/s)")
        if not args.single_mode:
            time.sleep(1.2)  # Out-of-timer boundary so live dashboard flushes separate per-arm trace files

    alignment = {}
    if "ws_gpu_fpga" in arms and not args.skip_align and not args.single_mode:
        alignment = verify_stolen_vs_arm_q8(eng, chunks_map, fpga_res, ref_fp32, args.max_new, args.host, args.port)
        print(f"[ALIGN] FPGA_Q8 vs ARM_Q8 = {alignment['fpga_vs_arm_q8_matched']}/{alignment['fpga_vs_arm_q8_total']} ({alignment['fpga_vs_arm_q8_pct']:.3f}%) | vs FP32 = {alignment['fpga_vs_gpu_fp32_pct']:.2f}%")

    cmp: dict = {}
    if "ws_gpu_only" in arms and "ws_gpu_fpga" in arms:
        g, f = arms["ws_gpu_only"], arms["ws_gpu_fpga"]
        cmp["fpga_vs_gpu_only"] = {
            "speedup_x": round(g["wall_s"] / max(f["wall_s"], 1e-6), 3),
            "time_saved_s": round(g["wall_s"] - f["wall_s"], 3),
            "time_saved_pct": round((g["wall_s"] - f["wall_s"]) / max(g["wall_s"], 1e-6) * 100.0, 2),
        }
    if "ws_gpu_arm" in arms and "ws_gpu_fpga" in arms:
        a, f = arms["ws_gpu_arm"], arms["ws_gpu_fpga"]
        cmp["fpga_vs_gpu_arm"] = {
            "speedup_x": round(a["wall_s"] / max(f["wall_s"], 1e-6), 3),
            "time_saved_s": round(a["wall_s"] - f["wall_s"], 3),
            "time_saved_pct": round((a["wall_s"] - f["wall_s"]) / max(a["wall_s"], 1e-6) * 100.0, 2),
        }
    if not args.single_mode:
        out_p = pathlib.Path(args.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps({
            "chunks": args.chunks, "max_new_tokens": args.max_new, "watermark_k": args.watermark_k,
            "board_backend": board_backend, "board_cma_mb": BOARD_CMA_MB,
            "fairness_scope": "B=1 single-stream PyTorch Eager FP32 GPU vs zero-host-CPU external PYNQ-Z2 v4 Q8_0 PL",
            "arms": arms, "alignment": alignment, "comparison": cmp,
        }, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"[SAVED] {out_p}")


if __name__ == "__main__":
    main()
