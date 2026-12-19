"""Clean subprocess-isolated benchmark comparing Baseline vs CPM 3-Tier + FPGA_torch."""

from __future__ import annotations

import argparse
import json
import pathlib
import subprocess
import sys
from dataclasses import asdict

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

CORE_DOCS = [
    "01_control_stability_23p.pdf",
    "02_hamiltonian_nn_16p.pdf",
]
ALL_DOCS = [
    "01_control_stability_23p.pdf",
    "02_hamiltonian_nn_16p.pdf",
    "03_gear_design_29p.pdf",
    "04_eda_lab2_22p.pdf",
]


def _run_single_mode(
    mode: str,
    docs_group: str,
    chunk_size: int,
    out_json: pathlib.Path,
    precision: str = "q8",
    max_ffn_blocks: int = 1,
    vlm_cache_ratio: float = 0.25,
) -> None:
    from src.mdtrans_pipe import run_baseline, run_cpm_fpga

    names = CORE_DOCS if docs_group == "core" else ALL_DOCS
    pdf_paths = [ROOT / "samples" / n for n in names]
    out_root = ROOT / "output" / f"{mode}_{docs_group}"
    if mode == "baseline":
        rep = run_baseline(pdf_paths, out_root, chunk_size=chunk_size)
    elif mode == "cpm_slack":
        rep = run_cpm_fpga(
            pdf_paths, out_root, chunk_size=chunk_size, vlm_cache_ratio=vlm_cache_ratio,
            offload_profile="slack", precision=precision, max_ffn_blocks=max_ffn_blocks,
        )
    elif mode == "cpm_gpulock":
        rep = run_cpm_fpga(
            pdf_paths, out_root, chunk_size=chunk_size, vlm_cache_ratio=vlm_cache_ratio,
            offload_profile="gpulock", precision=precision, max_ffn_blocks=max_ffn_blocks,
        )
    else:
        rep = run_cpm_fpga(
            pdf_paths, out_root, chunk_size=chunk_size, vlm_cache_ratio=0.50,
            offload_profile="max_vram", precision=precision, max_ffn_blocks=max_ffn_blocks,
        )

    out_json.write_text(json.dumps(asdict(rep), ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[{mode.upper()}] docs={docs_group} pages={rep.total_pages}")
    print(
        f"  init={rep.init_s:.2f}s exec={rep.exec_s:.2f}s total={rep.total_wall_s:.2f}s "
        f"({rep.sec_per_page_exec:.2f} s/page exec, VLM duty={rep.vlm_duty_pct:.1f}%, peak VRAM={rep.peak_vram_mb:.0f} MB)"
    )
    for c in rep.chunks:
        print(
            f"  chunk {c['doc']}[{c['chunk_idx']}] ({c['pages']}p): "
            f"S0={c['s0_ms']:.0f}ms S1={c['s1_vlm_ms']:.0f}ms "
            f"S2={c['s2_layout_ms']:.0f}ms S3={c['s3_mfr_ms']:.0f}ms "
            f"S4={c['s4_ocr_ms']:.0f}ms S5={c['s5_middle_ms']:.0f}ms"
        )
    if rep.fpga_stats.get("enabled"):
        fs = rep.fpga_stats
        ro_ffn = fs.get("reading_order_fused_ffn", 0)
        uni_ffn = fs.get("unimernet_fused_ffn", 0)
        print(
            f"  FPGA: offloaded={fs['reading_order_linears']+fs['unimernet_decoder_linears']}L "
            f"(RO={ro_ffn} FusedFFN, Uni={uni_ffn} FusedFFN), CMA={fs['cma_used_mb']}MB, "
            f"ops={fs['total_ops']} (graph={fs['total_graph_ops']}), "
            f"phys_BW={fs['eff_weight_bw_gbps']:.2f}GB/s, board_ms={fs['total_board_ms']:.0f}ms, "
            f"wall_ms={fs['total_wall_ms']:.0f}ms, tx={fs['total_tx_mb']:.2f}MB, rx={fs['total_rx_mb']:.2f}MB"
        )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["baseline", "cpm_slack", "cpm_gpulock", "cpm_max_vram", "both"], default="both")
    ap.add_argument("--docs", choices=["core", "all"], default="core")
    ap.add_argument("--chunk-size", type=int, default=12)
    ap.add_argument("--precision", choices=["q8", "w4"], default="q8")
    ap.add_argument("--max-ffn-blocks", type=int, default=1)
    ap.add_argument("--vlm-cache-ratio", type=float, default=0.25)
    ap.add_argument("--single-out", type=str, default="")
    args = ap.parse_args()

    if args.mode in ("baseline", "cpm_slack", "cpm_gpulock", "cpm_max_vram"):
        out_p = pathlib.Path(args.single_out) if args.single_out else (ROOT / "docs" / f"bench_mdtrans_{args.mode}_{args.docs}.json")
        _run_single_mode(args.mode, args.docs, args.chunk_size, out_p, args.precision, args.max_ffn_blocks, args.vlm_cache_ratio)
        return

    # Run baseline and cpm_slack in fresh isolated subprocesses for honest pynvml peak VRAM!
    base_json = ROOT / "tmp" / f"bench_baseline_{args.docs}.json"
    cpm_json = ROOT / "tmp" / f"bench_cpm_slack_{args.docs}.json"
    base_json.parent.mkdir(parents=True, exist_ok=True)
    for m, jp in (("baseline", base_json), ("cpm_slack", cpm_json)):
        cmd = [sys.executable, __file__, "--mode", m, "--docs", args.docs, "--chunk-size", str(args.chunk_size), "--single-out", str(jp)]
        proc = subprocess.run(cmd)
        if proc.returncode != 0:
            sys.exit(proc.returncode)

    b_rep = json.loads(base_json.read_text(encoding="utf-8"))
    c_rep = json.loads(cpm_json.read_text(encoding="utf-8"))
    summary = {
        "docs_group": args.docs,
        "chunk_size": args.chunk_size,
        "baseline": b_rep,
        "cpm_slack": c_rep,
        "comparison": {
            "exec_speedup_x": round(b_rep["exec_s"] / max(c_rep["exec_s"], 1e-6), 3),
            "exec_time_reduction_pct": round((b_rep["exec_s"] - c_rep["exec_s"]) / max(b_rep["exec_s"], 1e-6) * 100.0, 2),
            "total_time_reduction_pct": round((b_rep["total_wall_s"] - c_rep["total_wall_s"]) / max(b_rep["total_wall_s"], 1e-6) * 100.0, 2),
            "vram_saved_mb": round(b_rep["peak_vram_mb"] - c_rep["peak_vram_mb"], 1),
            "vlm_duty_delta_pct": round(c_rep["vlm_duty_pct"] - b_rep["vlm_duty_pct"], 1),
        },
    }
    out_final = ROOT / "docs" / f"bench_phase4_mdtrans_{args.docs}.json"
    out_final.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n=== FINAL COMPARISON ({args.docs}) ===")
    print(json.dumps(summary["comparison"], indent=2))
    print(f"[SAVED] -> {out_final}")


if __name__ == "__main__":
    main()
