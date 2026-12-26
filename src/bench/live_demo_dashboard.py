"""Real-time System Telemetry & Pure-FPGA Document Pipeline Dashboard.

Launch:
  E:/anaconda/envs/mineru/python.exe src/bench/live_demo_dashboard.py --port 8765
Open in browser:
  http://127.0.0.1:8765
"""

from __future__ import annotations

import argparse
import collections
import json
import os
import pathlib
import socket
import subprocess
import sys
import threading
import time
import urllib.parse
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from live_trace_recorder import RunTraceRecorder  # noqa: E402

HUD_PATH = ROOT / "tmp" / "live_demo_hud.json"
UI_PATH = pathlib.Path(__file__).with_name("live_demo_ui.html")
MINERU_PY = pathlib.Path("E:/anaconda/envs/mineru/python.exe")
TRACE_RECORDER = RunTraceRecorder()


def read_live_hud() -> dict:
    try:
        if HUD_PATH.exists():
            return json.loads(HUD_PATH.read_text(encoding="utf-8"))
    except Exception:
        pass
    return {"active": False, "phase": "idle", "current_stage": "就绪，等待启动纯 FPGA 解析", "docs": [], "chunks": []}


class TelemetrySampler:
    """Samples Host GPU/CPU/RAM and PYNQ-Z2 port-5001 FPGA load at 2 Hz."""

    def __init__(self, fpga_host: str = "192.168.2.99", fpga_port: int = 5001) -> None:
        self.fpga_host, self.fpga_port = fpga_host, fpga_port
        self.lock = threading.Lock()
        self.history: collections.deque = collections.deque(maxlen=180)
        self.latest: dict = {
            "gpu_name": "RTX 4060 Laptop", "gpu_util": 0.0, "vram_used_mb": 0.0,
            "vram_total_mb": 8188.0, "gpu_temp_c": 0, "gpu_power_w": 0.0,
            "cpu_pct": 0.0, "cpu_cores_eq": 0.0, "cpu_count": os.cpu_count() or 1,
            "ram_used_gb": 0.0, "ram_total_gb": 16.0, "ram_pct": 0.0,
            "fpga_online": False, "fpga_host": f"{fpga_host}:{fpga_port} (tensor_server)",
        }
        self._stop = threading.Event()
        self._nvml = self._handle = self._psutil = None
        self._last_fpga_probe = self._prev_b_ms = self._prev_b_ts = 0.0
        self._was_active = False
        self._inst_buf: collections.deque = collections.deque(maxlen=3)
        self._init_backends()

    def reset_run_window(self) -> None:
        with self.lock:
            self.history.clear()
        self._prev_b_ms = self._prev_b_ts = 0.0
        self._inst_buf.clear()

    def _init_backends(self) -> None:
        try:
            import pynvml
            pynvml.nvmlInit()
            self._nvml = pynvml
            self._handle = pynvml.nvmlDeviceGetHandleByIndex(0)
            name = pynvml.nvmlDeviceGetName(self._handle)
            self.latest["gpu_name"] = name.decode() if isinstance(name, bytes) else str(name)
        except Exception:
            self._nvml = None
        try:
            import psutil
            self._psutil = psutil
            psutil.cpu_percent(interval=None)
        except Exception:
            self._psutil = None

    def start(self) -> None:
        threading.Thread(target=self._loop, daemon=True, name="hud_sampler").start()

    def stop(self) -> None:
        self._stop.set()

    def probe_fpga(self) -> bool:
        try:
            with socket.create_connection((self.fpga_host, self.fpga_port), timeout=0.30):
                return True
        except OSError:
            return False

    def _sample_host(self, snap: dict) -> None:
        if self._nvml is not None:
            try:
                mem = self._nvml.nvmlDeviceGetMemoryInfo(self._handle)
                util = self._nvml.nvmlDeviceGetUtilizationRates(self._handle)
                snap["vram_used_mb"] = round(mem.used / (1024 ** 2), 1)
                snap["vram_total_mb"] = round(mem.total / (1024 ** 2), 1)
                snap["gpu_util"] = float(util.gpu)
                snap["gpu_temp_c"] = int(self._nvml.nvmlDeviceGetTemperature(self._handle, 0))
                snap["gpu_power_w"] = round(self._nvml.nvmlDeviceGetPowerUsage(self._handle) / 1000.0, 1)
            except Exception:
                pass
        if self._psutil is not None:
            try:
                pct = float(self._psutil.cpu_percent(interval=None))
                vm = self._psutil.virtual_memory()
                snap["cpu_pct"] = round(pct, 1)
                snap["cpu_cores_eq"] = round(pct / 100.0 * snap["cpu_count"], 2)
                snap["ram_used_gb"] = round(vm.used / (1024 ** 3), 2)
                snap["ram_total_gb"] = round(vm.total / (1024 ** 3), 2)
                snap["ram_pct"] = round(vm.percent, 1)
            except Exception:
                pass

    def _loop(self) -> None:
        while not self._stop.is_set():
            snap = dict(self.latest)
            self._sample_host(snap)
            now = time.time()
            hud = read_live_hud()
            ext_fresh = bool(hud.get("active")) and (abs(now - float(hud.get("updated_ts", 0) or 0)) < 15.0)
            if DEMO_RUNNER.is_running() or ext_fresh:
                snap["fpga_online"] = True
            elif now - self._last_fpga_probe >= 4.0:
                self._last_fpga_probe = now
                snap["fpga_online"] = self.probe_fpga()

            fp_h = hud.get("fpga") or {}
            b_ms = float(fp_h.get("total_board_ms", 0.0) or 0.0)
            phase = str(hud.get("phase", "idle"))
            el_s = float(hud.get("exec_s", 0.0) or 0.0)
            hud_active = bool(hud.get("active")) and phase != "done" and (DEMO_RUNNER.is_running() or ext_fresh)
            if hud_active and (not self._was_active or b_ms < self._prev_b_ms):
                self.reset_run_window()
            self._was_active = hud_active

            running_exec = hud_active and phase == "running" and el_s > 0.2 and bool(fp_h.get("enabled"))
            fpga_duty = round(min(100.0, (b_ms / 1000.0) / el_s * 100.0), 1) if (el_s > 0.2 and fp_h.get("enabled")) else 0.0
            fpga_live = fpga_duty if running_exec else 0.0
            if running_exec:
                if self._prev_b_ts > 0 and now > self._prev_b_ts and b_ms >= self._prev_b_ms:
                    inst = min(100.0, max(0.0, ((b_ms - self._prev_b_ms) / 1000.0) / (now - self._prev_b_ts) * 100.0))
                    self._inst_buf.append(inst)
                self._prev_b_ms, self._prev_b_ts = b_ms, now
                fpga_inst = round(sum(self._inst_buf) / len(self._inst_buf), 1) if self._inst_buf else fpga_live
            else:
                self._prev_b_ms = self._prev_b_ts = 0.0
                self._inst_buf.clear()
                fpga_inst = 0.0

            snap.update(fpga_active=bool(hud_active and fp_h.get("enabled")), fpga_live_pct=fpga_live, fpga_inst_pct=fpga_inst, fpga_duty_pct=fpga_duty)
            pt = {
                "t": round(now, 1),
                "vram_pct": round(snap["vram_used_mb"] / max(snap["vram_total_mb"], 1.0) * 100.0, 1),
                "gpu_util": snap["gpu_util"], "cpu_pct": snap["cpu_pct"],
                "fpga_pct": fpga_inst, "fpga_cum_pct": fpga_live,
            }
            with self.lock:
                self.latest = snap
                self.history.append(pt)
            if not DEMO_RUNNER.is_running():
                if ext_fresh and not TRACE_RECORDER.recording:
                    TRACE_RECORDER.start(str(hud.get("mode", "cli")), str(hud.get("current_doc", "cli")), external=True)
                elif TRACE_RECORDER.recording and TRACE_RECORDER.external and not ext_fresh:
                    TRACE_RECORDER.append(snap, hud)
                    TRACE_RECORDER.finish_and_save(0, hud)
            if TRACE_RECORDER.recording:
                TRACE_RECORDER.append(snap, hud)
            self._stop.wait(0.5)


class DemoRunner:
    """Manages one-click pure-FPGA demo and operator benchmark subprocesses."""

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.proc: subprocess.Popen | None = None
        self._launching = False
        self.active_mode = ""
        self.active_docs = "core"
        self.logs: collections.deque = collections.deque(maxlen=120)
        self.saved_results: dict[str, dict] = {}
        self.last_exit_code: int | None = None
        self.ref_baselines: dict = {}
        for key, fn in (
            ("fpga_pure_demo", "bench_fpga_pure_demo.json"),
            ("fpga_route_a", "bench_fpga_route_a.json"),
            ("same_chip_pl_vs_arm", "bench_unimer_pl_vs_arm.json"),
        ):
            fp = ROOT / "docs" / fn
            if fp.exists():
                self.ref_baselines[key] = json.loads(fp.read_text(encoding="utf-8"))

    def is_running(self) -> bool:
        with self.lock:
            return self._launching or (self.proc is not None and self.proc.poll() is None)

    def _ensure_board_ready(self) -> bool:
        if SAMPLER.probe_fpga():
            return True
        cmd = [
            "powershell", "-ExecutionPolicy", "Bypass", "-File",
            str(ROOT / "pynq" / "src" / "scripts" / "deploy_pynq1.ps1"),
            "-SkipBuild", "-FlashBitstream", "-StartTensorServer",
        ]
        with self.lock:
            self.logs.append("[BOARD] 自动烧录并拉起 PYNQ-Z2 tensor_server:5001...")
        proc = subprocess.Popen(cmd, cwd=str(ROOT), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace")
        assert proc.stdout is not None
        for ln in proc.stdout:
            if ln.strip():
                with self.lock:
                    self.logs.append(ln.rstrip())
        return proc.wait() == 0

    def start_job(self, mode: str, pdf_name: str = "02_hamiltonian_nn_16p.pdf") -> tuple[bool, str]:
        with self.lock:
            if self._launching or (self.proc is not None and self.proc.poll() is None):
                return False, f"任务 {self.active_mode} 正在运行，请先停止"
            py = str(MINERU_PY) if MINERU_PY.exists() else sys.executable
            env = {**os.environ, "PYTHONUNBUFFERED": "1", "MINERU_LIVE_HUD_JSON": str(HUD_PATH)}
            if mode == "bench_v6":
                docs = "v6_ops"
                cmd = [py, str(ROOT / "src" / "bench" / "bench_v6_features.py")]
            elif mode == "fpga_pure_demo":
                raw_rel = str(pdf_name).replace("\\", "/").lstrip("/")
                cand_a = (ROOT / "tmp" / "uploads" / pathlib.Path(raw_rel).name).resolve()
                cand_b = (ROOT / "samples" / pathlib.Path(raw_rel).name).resolve()
                pdf_p = cand_a if (raw_rel.startswith("tmp/uploads/") and cand_a.is_file()) else (cand_b if cand_b.is_file() else cand_a)
                if not pdf_p.is_file():
                    return False, f"未找到 PDF 文件: {pdf_name}"
                docs = pdf_p.stem
                cmd = [py, str(ROOT / "src" / "bench" / "fpga_pure_demo.py"), "--pdf", str(pdf_p), "--chunk-pages", "4", "--rtdetr-precision", "w4", "--cpu-threads", "6"]
            else:
                return False, f"未知模式: {mode}"

            HUD_PATH.parent.mkdir(parents=True, exist_ok=True)
            init_hud = {
                "active": True, "kind": "fpga_demo", "mode": mode, "phase": "init",
                "total_pages": 16, "vlm_done_pages": 0, "done_pages": 0,
                "current_doc": docs, "current_stage": f"正在启动 {mode} 并装载 FPGA 权重",
                "docs": [], "chunks": [], "demo_pages": [],
                "fpga": {"enabled": mode == "fpga_pure_demo"},
                "elapsed_s": 0.0, "exec_s": 0.0, "updated_ts": time.time(),
            }
            HUD_PATH.write_text(json.dumps(init_hud, ensure_ascii=False), encoding="utf-8")
            self.logs.clear()
            SAMPLER.reset_run_window()
            self.active_mode, self.active_docs, self.last_exit_code = mode, docs, None
            self._launching = True
            threading.Thread(target=self._launch_and_drain, args=(cmd, env, mode, docs, init_hud), daemon=True).start()
            return True, f"已启动 {mode} ({docs})"

    def _launch_and_drain(self, cmd: list[str], env: dict, mode: str, docs: str, init_hud: dict) -> None:
        if not self._ensure_board_ready():
            with self.lock:
                self._launching = False
                self.logs.append("[ERROR] 板端服务启动失败，任务中止")
            return
        with self.lock:
            self.logs.append(f"$ {' '.join(cmd)}")
            proc = subprocess.Popen(cmd, cwd=str(ROOT), env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace")
            self.proc = proc
            self._launching = False
        TRACE_RECORDER.start(mode, docs, external=False)
        with SAMPLER.lock:
            TRACE_RECORDER.append(dict(SAMPLER.latest), init_hud)
        assert proc.stdout is not None
        for line in proc.stdout:
            if line.strip():
                with self.lock:
                    self.logs.append(line.rstrip())
        rc = proc.wait()
        hud = read_live_hud()
        if hud.get("active"):
            hud["active"] = False
            hud["phase"] = "done" if rc == 0 else "stopped"
            HUD_PATH.write_text(json.dumps(hud, ensure_ascii=False), encoding="utf-8")
        with SAMPLER.lock:
            TRACE_RECORDER.append(dict(SAMPLER.latest), hud)
        rel_csv, rel_json, cnt = TRACE_RECORDER.finish_and_save(rc, hud)
        with self.lock:
            self.last_exit_code = rc
            self.logs.append(f"[EXIT] {mode} exited with code {rc}")
            if rel_csv:
                self.logs.append(f"[TRACE SAVED] {rel_csv} & {rel_json} ({cnt} 点)")
            if rc == 0 and hud.get("summary"):
                self.saved_results[f"{mode}:{docs}"] = hud["summary"]
                self.saved_results[mode] = hud["summary"]

    def stop_job(self) -> tuple[bool, str]:
        with self.lock:
            if self.proc is None or self.proc.poll() is not None:
                return False, "当前无运行中任务"
            self.proc.terminate()
            self.logs.append("[STOP] 已发送终止信号")
            return True, "已停止当前任务"


DEMO_RUNNER = DemoRunner()
SAMPLER = TelemetrySampler()


class DashboardHandler(BaseHTTPRequestHandler):
    def log_message(self, _fmt: str, *_args) -> None:
        pass

    def _send_bytes(self, data: bytes, ctype: str, status: int = 200, no_cache: bool = False) -> None:
        self.send_response(status)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        if no_cache:
            self.send_header("Cache-Control", "no-cache")
        self.end_headers()
        self.wfile.write(data)

    def _send_json(self, obj: dict, status: int = 200) -> None:
        self._send_bytes(json.dumps(obj, ensure_ascii=False).encode("utf-8"), "application/json; charset=utf-8", status)

    def do_GET(self) -> None:
        if self.path in ("/", "/index.html"):
            self._send_bytes(UI_PATH.read_bytes(), "text/html; charset=utf-8")
            return
        if self.path.startswith("/api/demo_file"):
            rel = (urllib.parse.parse_qs(urllib.parse.urlparse(self.path).query).get("path") or [""])[0].strip()
            allowed = ((ROOT / "output").resolve(), (ROOT / "samples").resolve(), (ROOT / "tmp" / "uploads").resolve())
            target = (ROOT / rel).resolve()
            if not (target.is_file() and any(target.is_relative_to(r) for r in allowed)):
                self.send_error(404)
                return
            ctype = {".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".png": "image/png", ".pdf": "application/pdf", ".md": "text/plain; charset=utf-8"}.get(target.suffix.lower(), "application/octet-stream")
            self._send_bytes(target.read_bytes(), ctype, no_cache=True)
            return
        if self.path.startswith("/api/status"):
            with SAMPLER.lock:
                sys_snap, hist = dict(SAMPLER.latest), list(SAMPLER.history)
            with DEMO_RUNNER.lock:
                running = DEMO_RUNNER._launching or (DEMO_RUNNER.proc is not None and DEMO_RUNNER.proc.poll() is None)
                payload = {
                    "system": sys_snap, "history": hist, "hud": read_live_hud(),
                    "logs": list(DEMO_RUNNER.logs), "running": running,
                    "active_mode": DEMO_RUNNER.active_mode if running else "", "active_docs": DEMO_RUNNER.active_docs,
                    "saved_results": dict(DEMO_RUNNER.saved_results), "ref_baselines": DEMO_RUNNER.ref_baselines,
                    "trace": TRACE_RECORDER.status_dict(), "demo_pdfs": sorted(p.name for p in (ROOT / "samples").glob("*.pdf")),
                }
            self._send_json(payload)
            return
        self.send_error(404)

    def do_POST(self) -> None:
        length = int(self.headers.get("Content-Length", "0"))
        if self.path.startswith("/api/upload_pdf"):
            if not (0 < length <= 80 * 1024 * 1024):
                self._send_json({"ok": False, "message": "PDF 文件体积需在 1 B 至 80 MB 之间"}, 400)
                return
            qs = urllib.parse.parse_qs(urllib.parse.urlparse(self.path).query)
            raw_name = urllib.parse.unquote((qs.get("name") or [self.headers.get("X-Filename", "upload.pdf")])[0])
            safe_name = "".join(c if (c.isalnum() or c in "._- ") else "_" for c in pathlib.Path(raw_name).name).strip() or "upload"
            if not safe_name.lower().endswith(".pdf"):
                safe_name += ".pdf"
            data = self.rfile.read(length)
            if not data.startswith(b"%PDF"):
                self._send_json({"ok": False, "message": "请拖入合法的 PDF 文档"}, 400)
                return
            up_dir = ROOT / "tmp" / "uploads"
            up_dir.mkdir(parents=True, exist_ok=True)
            (up_dir / safe_name).write_bytes(data)
            rel = f"tmp/uploads/{safe_name}"
            self._send_json({"ok": True, "pdf_name": safe_name, "pdf_rel": rel, "pdf_url": f"/api/demo_file?path={urllib.parse.quote(rel)}"})
            return
        payload = json.loads(self.rfile.read(length).decode("utf-8")) if length > 0 else {}
        if self.path == "/api/run":
            ok, msg = DEMO_RUNNER.start_job(str(payload.get("mode", "")), pdf_name=str(payload.get("pdf", "02_hamiltonian_nn_16p.pdf")))
            self._send_json({"ok": ok, "message": msg}, 200 if ok else 409)
            return
        if self.path == "/api/stop":
            ok, msg = DEMO_RUNNER.stop_job()
            self._send_json({"ok": ok, "message": msg})
            return
        self.send_error(404)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--no-browser", action="store_true")
    args = ap.parse_args()
    SAMPLER.start()
    srv = ThreadingHTTPServer((args.host, args.port), DashboardHandler)
    url = f"http://{args.host}:{args.port}"
    print(f"[LIVE DEMO DASHBOARD] Serving at {url}  (Ctrl+C to stop)")
    if not args.no_browser:
        threading.Timer(0.6, lambda: webbrowser.open(url)).start()
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        SAMPLER.stop()
        srv.server_close()


if __name__ == "__main__":
    main()
