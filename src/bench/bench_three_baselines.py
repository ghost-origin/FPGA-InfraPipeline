"""Clean subprocess-isolated 3-baseline benchmark:
1. b1_serial       : Original MinerU serial GPU baseline.
2. b2_cpu_cpm      : Pure CPU-sidecar CPM parallel pipeline (0 FPGA).
3. b3_fpga_cpm     : PYNQ-Z2 v6 W4A8 FPGA CPM parallel pipeline (slack profile).
4. b3_fpga_maxvram : Optional PYNQ-Z2 v6 W4A8 max-VRAM offload (0 sidecar VRAM).
"""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import subprocess
import sys
from dataclasses import asdict

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

CORE_DOCS = ["01_control_stability_23p.pdf", "02_hamiltonian_nn_16p.pdf"]
ALL_DOCS = [
    "01_control_stability_23p.pdf",
    "02_hamiltonian_nn_16p.pdf",
    "03_gear_design_29p.pdf",
    "04_eda_lab2_22p.pdf",
]


def _stage_sums(rep: dict) -> dict[str, float]:
    chunks = rep.get("chunks", [])
    keys = ("s0_ms", "s1_vlm_ms", "s2_layout_ms", "s3_mfr_ms", "s4_ocr_ms", "s5_middle_ms")
    return {k: round(sum(float(c.get(k, 0.0)) for c in chunks) / 1000.0, 3) for k in keys}


def _run_one(
    mode: str,
    docs_group: str,
    chunk_size: int,
    out_json: pathlib.Path,
    max_ffn_blocks: int,
    vlm_cache_ratio: float,
    rx_fp16: bool,
    rtdetr_precision: str = "w4",
    swin_ffn_blocks: int = 4,
) -> None:
    from src.mdtrans_pipe import run_baseline, run_cpm_cpu, run_cpm_fpga

    names = CORE_DOCS if docs_group == "core" else ALL_DOCS
    pdf_paths = [ROOT / "samples" / n for n in names]
    out_root = ROOT / "output" / f"three_baselines_{docs_group}" / mode
    os.environ.setdefault("MINERU_LIVE_HUD_JSON", str(ROOT / "tmp" / "live_demo_hud.json"))

    if mode == "b1_serial":
        rep = run_baseline(pdf_paths, out_root, chunk_size=chunk_size)
    elif mode == "b2_cpu_cpm":
        rep = run_cpm_cpu(pdf_paths, out_root, chunk_size=chunk_size, vlm_cache_ratio=0.50)
    elif mode == "b3_fpga_cpm":
        rep = run_cpm_fpga(
            pdf_paths, out_root, chunk_size=chunk_size, vlm_cache_ratio=vlm_cache_ratio,
            offload_profile="slack", precision="w4", max_ffn_blocks=max_ffn_blocks,
            rx_fp16=rx_fp16, fpga_max_batch=4,
        )
    elif mode == "b3_fpga_native":
        rep = run_cpm_fpga(
            pdf_paths, out_root, chunk_size=chunk_size, vlm_cache_ratio=vlm_cache_ratio,
            offload_profile="native_tier1", precision="w4", max_ffn_blocks=8,
            rx_fp16=True, fpga_max_batch=None,
            rtdetr_precision=rtdetr_precision, swin_ffn_blocks=swin_ffn_blocks,
            first_chunk_pages=4, cpu_num_threads=6,
        )
    elif mode == "b2_cpu_fixed":
        rep = run_cpm_fpga(
            pdf_paths, out_root, chunk_size=chunk_size, vlm_cache_ratio=vlm_cache_ratio,
            offload_profile="cpu_fixed", first_chunk_pages=4, cpu_num_threads=6,
        )
    elif mode == "b3_fpga_maxvram":
        rep = run_cpm_fpga(
            pdf_paths, out_root, chunk_size=chunk_size, vlm_cache_ratio=0.50,
            offload_profile="max_vram", precision="w4", max_ffn_blocks=8,
            rx_fp16=rx_fp16, fpga_max_batch=4,
        )
    else:
        raise ValueError(f"Unsupported mode: {mode}")

    data = asdict(rep)
    data["stage_totals_s"] = _stage_sums(data)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    st = data["stage_totals_s"]
    print(
        f"\n[{mode.upper()}] docs={docs_group} pages={rep.total_pages} | "
        f"init={rep.init_s:.2f}s exec={rep.exec_s:.2f}s total={rep.total_wall_s:.2f}s | "
        f"VLM_duty={rep.vlm_duty_pct:.1f}% | VRAM={rep.peak_vram_mb:.1f}MB | "
        f"RAM={rep.peak_host_ram_mb:.1f}MB | CPU={rep.avg_cpu_pct:.1f}%"
    )
    print(f"  stages(s): {st}")
    fs = rep.fpga_stats
    if fs.get("enabled"):
        print(
            f"  FPGA v{fs.get('hw_version', 0)}: ops={fs.get('total_ops', 0)} "
            f"CMA={fs.get('cma_used_mb', 0)}MB board={fs.get('total_board_ms', 0):.1f}ms "
            f"wall={fs.get('total_wall_ms', 0):.1f}ms "
            f"board_duty={fs.get('board_duty_pct', 0):.1f}% wall_duty={fs.get('wall_duty_pct', 0):.1f}% "
            f"eff={fs.get('board_wall_eff_pct', 0):.1f}% equiv_Q8_BW={fs.get('equiv_q8_reuse_bw_gbps', 0):.2f}GB/s"
        )


def _build_comparison(results: dict[str, dict]) -> dict:
    cmp: dict = {}
    b1 = results.get("b1_serial")
    b2 = results.get("b2_cpu_cpm")
    b3 = results.get("b3_fpga_cpm")
    b3m = results.get("b3_fpga_maxvram")
    if b1 and b3:
        cmp["fpga_vs_serial"] = {
            "exec_speedup_x": round(b1["exec_s"] / max(b3["exec_s"], 1e-6), 3),
            "exec_time_saved_s": round(b1["exec_s"] - b3["exec_s"], 3),
            "total_time_saved_s": round(b1["total_wall_s"] - b3["total_wall_s"], 3),
            "vlm_duty_delta_pct": round(b3["vlm_duty_pct"] - b1["vlm_duty_pct"], 1),
            "vram_delta_mb": round(b3["peak_vram_mb"] - b1["peak_vram_mb"], 1),
            "host_ram_delta_mb": round(b3.get("peak_host_ram_mb", 0.0) - b1.get("peak_host_ram_mb", 0.0), 1),
        }
    if b2 and b3:
        cmp["fpga_vs_cpu_cpm"] = {
            "exec_speedup_x": round(b2["exec_s"] / max(b3["exec_s"], 1e-6), 3),
            "exec_time_saved_s": round(b2["exec_s"] - b3["exec_s"], 3),
            "total_speedup_x": round(b2["total_wall_s"] / max(b3["total_wall_s"], 1e-6), 3),
            "vlm_duty_delta_pct": round(b3["vlm_duty_pct"] - b2["vlm_duty_pct"], 1),
            "host_ram_saved_mb": round(b2.get("peak_host_ram_mb", 0.0) - b3.get("peak_host_ram_mb", 0.0), 1),
        }
    if b2 and b3m:
        cmp["fpga_maxvram_vs_cpu_cpm"] = {
            "exec_speedup_x": round(b2["exec_s"] / max(b3m["exec_s"], 1e-6), 3),
            "exec_time_saved_s": round(b2["exec_s"] - b3m["exec_s"], 3),
            "vram_delta_mb": round(b3m["peak_vram_mb"] - b2["peak_vram_mb"], 1),
            "host_ram_saved_mb": round(b2.get("peak_host_ram_mb", 0.0) - b3m.get("peak_host_ram_mb", 0.0), 1),
        }
    if b1 and b2:
        cmp["cpu_cpm_vs_serial"] = {
            "exec_speedup_x": round(b1["exec_s"] / max(b2["exec_s"], 1e-6), 3),
            "vram_saved_mb": round(b1["peak_vram_mb"] - b2["peak_vram_mb"], 1),
            "vlm_duty_delta_pct": round(b2["vlm_duty_pct"] - b1["vlm_duty_pct"], 1),
        }
    return cmp


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--docs", choices=["core", "all"], default="all")
    ap.add_argument("--modes", type=str, default="b1_serial,b3_fpga_cpm,b2_cpu_cpm")
    ap.add_argument("--single-mode", type=str, default="")
    ap.add_argument("--single-out", type=str, default="")
    ap.add_argument("--chunk-size", type=int, default=12)
    ap.add_argument("--max-ffn-blocks", type=int, default=2)
    ap.add_argument("--vlm-cache-ratio", type=float, default=0.20)
    ap.add_argument("--rtdetr-precision", choices=["w4", "q8"], default="w4")
    ap.add_argument("--swin-ffn-blocks", type=int, default=4)
    ap.add_argument("--rx-fp16", action="store_true")
    ap.add_argument("--out-summary", type=str, default="")
    ap.add_argument("--reuse", action="store_true")
    args = ap.parse_args()

    if args.single_mode:
        out_p = pathlib.Path(args.single_out) if args.single_out else (ROOT / "tmp" / f"{args.single_mode}_{args.docs}.json")
        _run_one(
            args.single_mode, args.docs, args.chunk_size, out_p,
            args.max_ffn_blocks, args.vlm_cache_ratio, args.rx_fp16,
            args.rtdetr_precision, args.swin_ffn_blocks,
        )
        return

    modes = [m.strip() for m in args.modes.split(",") if m.strip()]
    tmp_dir = ROOT / "tmp" / f"three_baselines_{args.docs}"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    results: dict[str, dict] = {}
    for m in modes:
        jp = tmp_dir / f"{m}.json"
        if args.reuse and jp.exists():
            print(f"[REUSE] {jp}")
        else:
            cmd = [
                sys.executable, __file__,
                "--docs", args.docs, "--single-mode", m, "--single-out", str(jp),
                "--chunk-size", str(args.chunk_size),
                "--max-ffn-blocks", str(args.max_ffn_blocks),
                "--vlm-cache-ratio", str(args.vlm_cache_ratio),
            ]
            if args.rx_fp16:
                cmd.append("--rx-fp16")
            proc = subprocess.run(cmd)
            if proc.returncode != 0:
                sys.exit(proc.returncode)
        results[m] = json.loads(jp.read_text(encoding="utf-8"))

    summary = {
        "docs_group": args.docs,
        "chunk_size": args.chunk_size,
        "max_ffn_blocks": args.max_ffn_blocks,
        "vlm_cache_ratio": args.vlm_cache_ratio,
        "rx_fp16": args.rx_fp16,
        "baselines": results,
        "comparison": _build_comparison(results),
    }
    out_final = ROOT / "docs" / f"bench_three_baselines_{args.docs}.json"
    out_final.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n=== THREE-BASELINE SUMMARY ({args.docs}) ===")
    print(json.dumps(summary["comparison"], indent=2))
    print(f"[SAVED] -> {out_final}")


if __name__ == "__main__":
    main()
