"""Non-overwriting per-run trace recorder (type + timestamp) for MATLAB plotting."""

from __future__ import annotations

import csv
import datetime
import json
import pathlib
import threading
import time

ROOT = pathlib.Path(__file__).resolve().parents[2]
TRACE_DIR = ROOT / "docs" / "live_traces"

CSV_FIELDS = [
    "t_s", "vram_used_mb", "vram_total_mb", "vram_pct", "gpu_util", "gpu_temp_c",
    "gpu_power_w", "cpu_pct", "cpu_cores_eq", "ram_used_gb", "ram_pct",
    "vlm_done_pages", "done_pages", "total_pages", "fpga_ops", "fpga_board_ms", "phase",
    "gpu_done_chunks", "board_done_chunks", "total_chunks",
]


class RunTraceRecorder:
    """Records 0.5 s telemetry from Start until process auto-exit; saves <type>_<timestamp>.csv/.json."""

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.recording: bool = False
        self.external: bool = False
        self.run_type: str = ""
        self.t0: float = 0.0
        self.timestamp: str = ""
        self.samples: list[dict] = []
        self.last_csv: str = ""
        self.last_json: str = ""
        self.last_count: int = 0

    def start(self, mode: str, docs: str, external: bool = False) -> None:
        with self.lock:
            self.recording = True
            self.external = external
            self.run_type = f"{mode}_{docs}" if mode != "bench_v6" else "bench_v6"
            self.t0 = time.perf_counter()
            self.timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
            self.samples = []

    def append(self, snap: dict, hud: dict) -> None:
        with self.lock:
            if not self.recording:
                return
            fp = hud.get("fpga") or {}
            vtot = max(float(snap.get("vram_total_mb", 8188.0)), 1.0)
            vused = float(snap.get("vram_used_mb", 0.0))
            self.samples.append({
                "t_s": round(time.perf_counter() - self.t0, 2),
                "vram_used_mb": round(vused, 1),
                "vram_total_mb": round(vtot, 1),
                "vram_pct": round(vused / vtot * 100.0, 2),
                "gpu_util": round(float(snap.get("gpu_util", 0.0)), 1),
                "gpu_temp_c": int(snap.get("gpu_temp_c", 0)),
                "gpu_power_w": round(float(snap.get("gpu_power_w", 0.0)), 1),
                "cpu_pct": round(float(snap.get("cpu_pct", 0.0)), 1),
                "cpu_cores_eq": round(float(snap.get("cpu_cores_eq", 0.0)), 2),
                "ram_used_gb": round(float(snap.get("ram_used_gb", 0.0)), 2),
                "ram_pct": round(float(snap.get("ram_pct", 0.0)), 1),
                "vlm_done_pages": int(hud.get("vlm_done_pages", 0) or 0),
                "done_pages": int(hud.get("done_pages", 0) or 0),
                "total_pages": int(hud.get("total_pages", 0) or 0),
                "fpga_ops": int(fp.get("total_ops", 0) or 0),
                "fpga_board_ms": round(float(fp.get("total_board_ms", 0.0) or 0.0), 1),
                "phase": str(hud.get("phase", "")),
                "gpu_done_chunks": int(hud.get("gpu_done_chunks", 0) or 0),
                "board_done_chunks": int(hud.get("board_done_chunks", 0) or 0),
                "total_chunks": int(hud.get("total_chunks", 0) or 0),
            })

    def finish_and_save(self, exit_code: int, hud: dict) -> tuple[str, str, int]:
        with self.lock:
            if not self.recording:
                return "", "", 0
            self.recording = False
            run_type, ts = self.run_type, self.timestamp
            samples = list(self.samples)
            duration_s = round(time.perf_counter() - self.t0, 2)
        TRACE_DIR.mkdir(parents=True, exist_ok=True)
        base = f"{run_type}_{ts}"
        csv_p, json_p = TRACE_DIR / f"{base}.csv", TRACE_DIR / f"{base}.json"
        seq = 1
        while csv_p.exists() or json_p.exists():
            csv_p, json_p = TRACE_DIR / f"{base}_{seq}.csv", TRACE_DIR / f"{base}_{seq}.json"
            seq += 1
        with csv_p.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=CSV_FIELDS)
            w.writeheader()
            w.writerows(samples)
        payload = {
            "type": run_type, "timestamp": ts, "duration_s": duration_s,
            "exit_code": exit_code, "sample_count": len(samples),
            "summary": hud.get("summary") or {}, "chunks": hud.get("chunks") or [],
            "docs_detail": hud.get("docs") or [], "samples": samples,
        }
        json_p.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        rel_csv = str(csv_p.relative_to(ROOT)).replace("\\", "/")
        rel_json = str(json_p.relative_to(ROOT)).replace("\\", "/")
        with self.lock:
            self.last_csv, self.last_json, self.last_count = rel_csv, rel_json, len(samples)
        return rel_csv, rel_json, len(samples)

    def status_dict(self) -> dict:
        with self.lock:
            return {
                "recording": self.recording, "run_type": self.run_type,
                "live_count": len(self.samples),
                "last_csv": self.last_csv, "last_json": self.last_json, "last_count": self.last_count,
            }
