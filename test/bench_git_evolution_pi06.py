"""Unified 4-version Git evolution bare-metal benchmark on pi0.6_origin.pdf.

Runs 3 historical core commits (816f2c1, 62e2e17, 1fb3ce0) via isolated git worktrees
plus current HEAD, recording per-0.5s telemetry CSV (<version>_<timestamp>.csv),
JSON summary, formula garble audit, and unified comparison summary CSV.
"""

from __future__ import annotations

import argparse
import csv
import datetime
import json
import os
import pathlib
import subprocess
import sys
import threading
import time

import psutil

ROOT = pathlib.Path(__file__).resolve().parents[1]
MINERU_PY = pathlib.Path("E:/anaconda/envs/mineru/python.exe")
OUT_ROOT = ROOT / "docs" / "git_evolution_pi06"
WT_ROOT = ROOT / "tmp" / "evo_wt"
PI06_PDF = ROOT / "tmp" / "uploads" / "pi0.6_origin.pdf"


def _git_head_short() -> str:
    return subprocess.check_output(
        ["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"], text=True
    ).strip()


def _ssh(cmd: str, check: bool = True) -> subprocess.CompletedProcess:
    return subprocess.run(
        ["ssh", "pynq1", "tr -d '\\r' | bash -s"],
        input=cmd, text=True, capture_output=True, check=check,
    )


def _switch_board_server(bin_name: str, cma_mb: int = 100) -> None:
    """Cleanly stop tensor_server, reset CMA, and launch the requested board binary."""
    script = f"""
echo xilinx | sudo -S killall -15 tensor_server tensor_server_62e2e17 2>/dev/null || true
sleep 0.6
echo xilinx | sudo -S killall -9 tensor_server tensor_server_62e2e17 2>/dev/null || true
sleep 0.3
echo xilinx | sudo -S bash -c 'sync; echo 3 > /proc/sys/vm/drop_caches'
echo xilinx | sudo -S python3 -c 'from pynq import Xlnk; Xlnk().xlnk_reset()'
for mb in {cma_mb} 96 92 88; do
    echo xilinx | sudo -S bash -c "OMP_NUM_THREADS=2 nohup /home/xilinx/llm_infra/bin/{bin_name} --port 5001 --cma-mb ${{mb}} > /home/xilinx/llm_infra/tensor_server.log 2>&1 < /dev/null &"
    sleep 1.4
    ss -tln | grep -q ':5001 ' && break
done
cat /home/xilinx/llm_infra/tensor_server.log
ss -tln | grep ':5001 '
"""
    r = _ssh(script, check=True)
    print(f"[BOARD -> {bin_name}] {r.stdout.strip()}", flush=True)


def _ensure_62e2e17_board_binary(wt_dir: pathlib.Path) -> None:
    """Build exact historical 62e2e17 tensor_server once on pynq1 if absent."""
    chk = _ssh("test -x /home/xilinx/llm_infra/bin/tensor_server_62e2e17 && echo OK", check=False)
    if "OK" in chk.stdout:
        print("[BOARD] tensor_server_62e2e17 already built on pynq1.", flush=True)
        return
    print("[BOARD] Building exact historical tensor_server_62e2e17 on pynq1...", flush=True)
    _ssh("mkdir -p ~/llm_infra/src_62e2e17", check=True)
    cpp_dir = wt_dir / "pynq" / "src" / "cpp_engine"
    files = [str(cpp_dir / f) for f in (
        "Makefile", "protocol.hpp", "tensor_protocol.hpp", "gemv_backend.hpp",
        "fpga_gemv_driver.hpp", "compact_graph_engine.hpp", "unimer_decoder_engine.hpp",
        "llama_engine.hpp", "tensor_server.cpp",
    )]
    subprocess.run(["scp", *files, "pynq1:~/llm_infra/src_62e2e17/"], check=True)
    build_cmd = """
sed -i 's/\\r$//' ~/llm_infra/src_62e2e17/*
cd ~/llm_infra/src_62e2e17 && make -j2 tensor_server && install -m 755 tensor_server ~/llm_infra/bin/tensor_server_62e2e17
ls -lh ~/llm_infra/bin/tensor_server_62e2e17
"""
    r = _ssh(build_cmd, check=True)
    print(r.stdout.strip(), flush=True)


class _TraceSampler:
    """2 Hz telemetry sampler writing <version>_<timestamp>.csv during one version run."""

    COLS = [
        "t_s", "exec_s", "phase", "fpga_board_ms", "fpga_inst_pct", "fpga_cum_pct",
        "cpu_pct", "ram_used_gb", "vram_used_mb", "gpu_util",
        "s2_done_pages", "s3_done_pages", "total_pages", "fpga_ops",
    ]

    def __init__(self, hud_path: pathlib.Path, csv_path: pathlib.Path) -> None:
        self.hud_path = hud_path
        self.csv_path = csv_path
        self._stop = threading.Event()
        self.rows: list[dict] = []
        self._nvml = None
        self._handle = None
        try:
            import pynvml
            pynvml.nvmlInit()
            self._nvml = pynvml
            self._handle = pynvml.nvmlDeviceGetHandleByIndex(0)
        except Exception:
            self._nvml = None
        psutil.cpu_percent(interval=None)
        self._th = threading.Thread(target=self._loop, daemon=True)

    def start(self) -> None:
        self._t0 = time.perf_counter()
        self._th.start()

    def stop_and_save(self) -> int:
        self._stop.set()
        self._th.join(timeout=3.0)
        self.csv_path.parent.mkdir(parents=True, exist_ok=True)
        with self.csv_path.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=self.COLS)
            w.writeheader()
            w.writerows(self.rows)
        return len(self.rows)

    def _loop(self) -> None:
        prev_b, prev_t = 0.0, 0.0
        while not self._stop.is_set():
            now = time.perf_counter()
            t_s = round(now - self._t0, 2)
            cpu = round(float(psutil.cpu_percent(interval=None)), 1)
            ram = round(psutil.virtual_memory().used / (1024 ** 3), 2)
            vram, gutil = 0.0, 0.0
            if self._nvml is not None:
                try:
                    vram = round(self._nvml.nvmlDeviceGetMemoryInfo(self._handle).used / (1024 ** 2), 1)
                    gutil = float(self._nvml.nvmlDeviceGetUtilizationRates(self._handle).gpu)
                except Exception:
                    pass
            hud = {}
            try:
                if self.hud_path.is_file():
                    hud = json.loads(self.hud_path.read_text(encoding="utf-8"))
            except Exception:
                pass
            fp = hud.get("fpga") or {}
            b_ms = float(fp.get("total_board_ms", 0.0) or 0.0)
            ex_s = float(hud.get("exec_s", 0.0) or 0.0)
            phase = str(hud.get("phase", "init"))
            cum = round(min(100.0, (b_ms / 1000.0) / ex_s * 100.0), 1) if (phase == "running" and ex_s > 0.2) else 0.0
            inst = 0.0
            if phase == "running" and prev_t > 0 and now > prev_t and b_ms >= prev_b:
                inst = round(min(100.0, max(0.0, ((b_ms - prev_b) / 1000.0) / (now - prev_t) * 100.0)), 1)
            if phase == "running":
                prev_b, prev_t = b_ms, now
            self.rows.append({
                "t_s": t_s, "exec_s": round(ex_s, 2), "phase": phase,
                "fpga_board_ms": round(b_ms, 1), "fpga_inst_pct": inst, "fpga_cum_pct": cum,
                "cpu_pct": cpu, "ram_used_gb": ram, "vram_used_mb": vram, "gpu_util": gutil,
                "s2_done_pages": int(hud.get("vlm_done_pages", 0) or 0),
                "s3_done_pages": int(hud.get("done_pages", 0) or 0),
                "total_pages": int(hud.get("total_pages", 18) or 18),
                "fpga_ops": int(fp.get("total_ops", 0) or 0),
            })
            self._stop.wait(0.5)


def _audit_formulas(rep: dict) -> tuple[int, int, int]:
    total = empty = garble = 0
    for p in rep.get("pages", []):
        for f in p.get("formulas", []):
            total += 1
            ltx = str(f.get("latex", "")).strip()
            if not ltx:
                empty += 1
            if "ylethanolamine" in ltx or "\ufffd" in ltx:
                garble += 1
    return total, empty, garble


def _run_version(spec: dict, pdf_path: pathlib.Path, out_root: pathlib.Path) -> dict:
    ver, commit = spec["ver"], spec["commit"]
    ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    csv_p = out_root / f"{ver}_{ts}.csv"
    json_p = out_root / f"{ver}_{ts}.json"
    hud_p = ROOT / "tmp" / f"evo_hud_{ver}.json"
    if hud_p.exists():
        hud_p.unlink()
    wt_dir = ROOT if commit == "HEAD" else (WT_ROOT / ver)
    out_dir = wt_dir / "output" / "evo_run"
    if commit != "HEAD":
        if wt_dir.exists():
            subprocess.run(["git", "-C", str(ROOT), "worktree", "remove", "--force", str(wt_dir)], check=False)
        WT_ROOT.mkdir(parents=True, exist_ok=True)
        subprocess.run(["git", "-C", str(ROOT), "worktree", "add", "--detach", str(wt_dir), commit], check=True)
    if spec["board_bin"] == "tensor_server_62e2e17":
        _ensure_62e2e17_board_binary(wt_dir)
    _switch_board_server(spec["board_bin"], cma_mb=100)

    demo_py = wt_dir / "src" / "pipeline" / "fpga_pure_demo.py"
    if not demo_py.is_file():
        demo_py = wt_dir / "src" / "bench" / "fpga_pure_demo.py"
    cmd = [
        str(MINERU_PY), str(demo_py),
        "--pdf", str(pdf_path), "--out-dir", str(out_dir), "--out-json", str(json_p),
        *spec["extra_args"],
    ]
    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    env["MINERU_LIVE_HUD_JSON"] = str(hud_p)
    print(f"\n=== [{ver}] commit={commit} board={spec['board_bin']} ===\n$ {' '.join(cmd)}", flush=True)
    sampler = _TraceSampler(hud_p, csv_p)
    sampler.start()
    try:
        rc = subprocess.run(cmd, cwd=str(wt_dir), env=env, timeout=int(spec.get("timeout_s", 1100))).returncode
    finally:
        n_pts = sampler.stop_and_save()
        if commit != "HEAD":
            subprocess.run(["git", "-C", str(ROOT), "worktree", "remove", "--force", str(wt_dir)], check=False)
    if rc != 0 or not json_p.is_file():
        raise RuntimeError(f"{ver} failed rc={rc}")
    rep = json.loads(json_p.read_text(encoding="utf-8"))
    fs = rep["fpga_stats"]
    tot_f, emp_f, garb_f = _audit_formulas(rep)
    row = {
        "version": ver, "label": spec["label"], "commit": _git_head_short() if commit == "HEAD" else commit,
        "timestamp": ts, "csv_file": csv_p.name, "json_file": json_p.name, "trace_points": n_pts,
        "pages": rep["total_pages"], "init_s": rep["init_s"], "exec_s": rep["exec_s"],
        "total_wall_s": rep["total_wall_s"], "board_s": round(fs["total_board_ms"] / 1000.0, 2),
        "wall_rpc_s": round(fs["total_wall_ms"] / 1000.0, 2),
        "board_duty_pct": fs["board_duty_pct"], "wall_duty_pct": fs["wall_duty_pct"],
        "pc_unhidden_pct": fs.get("pc_unhidden_pct", round(100.0 - fs["wall_duty_pct"], 1)),
        "board_wall_eff_pct": fs["board_wall_eff_pct"],
        "pl_wall_duty_pct": fs.get("pl_wall_duty_pct", fs.get("pl_share_pct", 100.0)),
        "overlap_s": round(fs.get("total_overlap_ms", 0.0) / 1000.0, 2),
        "cma_used_mb": fs["cma_used_mb"], "params_m": fs["params_offloaded_m"],
        "total_ops": fs["total_ops"], "unimer_batches": fs.get("unimer_batches", fs["total_ops"]),
        "unimer_steps": fs.get("unimer_steps", 0),
        "ffn_fpga_calls": fs.get("ffn_fpga_calls", 0),
        "conv2d_fpga_calls": fs.get("conv2d_fpga_calls", 0),
        "s2_host_fallback_calls": fs.get("s2_host_fallback_calls", 0),
        "net_tx_mb": fs["total_tx_mb"], "net_rx_mb": fs["total_rx_mb"],
        "net_total_mb": round(fs["total_tx_mb"] + fs["total_rx_mb"], 2),
        "boxes": rep["total_layout_boxes"], "formulas": tot_f, "empty_formulas": emp_f, "garble_formulas": garb_f,
        "peak_vram_mb": rep["peak_vram_mb"],
    }
    print(f"[DONE {ver}] exec={row['exec_s']}s duty={row['board_duty_pct']}% eff={row['board_wall_eff_pct']}% net={row['net_total_mb']}MB garble={garb_f}/{tot_f}", flush=True)
    if ver in ("v4_1_cold_ignite_lpt64", "v4_2_board_microarch"):
        if row["s2_host_fallback_calls"] != 0:
            raise RuntimeError(f"Anti-cheat FAIL: s2_host_fallback_calls={row['s2_host_fallback_calls']} != 0")
        if row["peak_vram_mb"] != 0.0:
            raise RuntimeError(f"Anti-cheat FAIL: peak_vram_mb={row['peak_vram_mb']} != 0.0")
        if row["empty_formulas"] != 0 or row["garble_formulas"] != 0:
            raise RuntimeError(f"Quality FAIL: empty={row['empty_formulas']} garble={row['garble_formulas']}")
        if pdf_path.name == "pi0.6_origin.pdf":
            checks = [
                ("conv2d_fpga_calls", row["conv2d_fpga_calls"] == 10, f"got {row['conv2d_fpga_calls']} != 10"),
                ("ffn_fpga_calls", row["ffn_fpga_calls"] == 30, f"got {row['ffn_fpga_calls']} != 30"),
                ("net_tx_mb", abs(row["net_tx_mb"] - 101.85) <= 0.5, f"got {row['net_tx_mb']} vs ~101.85"),
                ("net_rx_mb", abs(row["net_rx_mb"] - 81.78) <= 0.5, f"got {row['net_rx_mb']} vs ~81.78"),
                ("boxes", row["boxes"] == 518, f"got {row['boxes']} != 518"),
                ("formulas", row["formulas"] == 219, f"got {row['formulas']} != 219"),
            ]
            bad = [f"{k}({msg})" for k, ok, msg in checks if not ok]
            if bad:
                raise RuntimeError("Workload-equivalence assertion FAIL: " + ", ".join(bad))
            print(f"[ASSERT PASS] {ver} anti-cheat & workload-equivalence 100% verified!", flush=True)
    return row


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pdf", default=str(PI06_PDF))
    ap.add_argument("--out-dir", default=str(OUT_ROOT))
    ap.add_argument("--versions", default="v1_legacy_rpc,v2_closed_loop_b4,v3_cb_pingpong,v4_1_cold_ignite_lpt64")
    args = ap.parse_args()

    pdf_p = pathlib.Path(args.pdf)
    out_root = pathlib.Path(args.out_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    wanted = [v.strip() for v in args.versions.split(",") if v.strip()]

    specs = [
        {
            "ver": "v1_legacy_rpc", "label": "V1 逐层RPC (816f2c1)", "commit": "816f2c1",
            "board_bin": "tensor_server",
            "extra_args": ["--chunk-pages", "2", "--rtdetr-precision", "w4", "--swin-ffn-blocks", "6", "--cpu-threads", "6"],
        },
        {
            "ver": "v2_closed_loop_b4", "label": "V2 闭环B=4 (62e2e17)", "commit": "62e2e17",
            "board_bin": "tensor_server_62e2e17",
            "extra_args": ["--chunk-pages", "2", "--rtdetr-precision", "w4", "--cpu-threads", "6"],
        },
        {
            "ver": "v3_cb_pingpong", "label": "V3 连续批+乒乓 (1fb3ce0)", "commit": "1fb3ce0",
            "board_bin": "tensor_server",
            "extra_args": ["--chunk-pages", "4", "--rtdetr-precision", "w4", "--cpu-threads", "6"],
        },
        {
            "ver": "v4_1_cold_ignite_lpt64", "label": "V4.1 冷启点火+64大池 (2d48ea1)", "commit": "2d48ea1",
            "board_bin": "tensor_server_v41",
            "extra_args": ["--chunk-pages", "4", "--rtdetr-precision", "w4", "--cpu-threads", "6"],
        },
        {
            "ver": "v4_2_board_microarch", "label": "V4.2 板端微架构+全局池 (HEAD)", "commit": "HEAD",
            "board_bin": "tensor_server",
            "extra_args": ["--chunk-pages", "4", "--rtdetr-precision", "w4", "--cpu-threads", "6"],
        },
    ]

    rows: list[dict] = []
    for sp in specs:
        if sp["ver"] in wanted:
            rows.append(_run_version(sp, pdf_p, out_root))

    # Restore latest tensor_server cleanly on exit
    _switch_board_server("tensor_server", cma_mb=100)
    run_ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    sum_csv = out_root / f"summary_4versions_{run_ts}.csv"
    sum_json = out_root / f"summary_4versions_{run_ts}.json"
    if rows:
        with sum_csv.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
        sum_json.write_text(json.dumps({"pdf": str(pdf_p), "timestamp": run_ts, "versions": rows}, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\n[ALL 4 VERSIONS SAVED] {sum_csv} & {sum_json}", flush=True)


if __name__ == "__main__":
    main()
