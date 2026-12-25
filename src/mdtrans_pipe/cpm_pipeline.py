"""Isolated pure PDF-to-Markdown pipeline comparing Serial Baseline vs CPM 3-Tier + FPGA_torch.

Strictly NO AI summary, NO auto-classification, NO dsh/Agent calls, and NO desktop writes.
Outputs pure <stem>.md, images/, and json/ strictly under the caller-provided out_root.
"""

from __future__ import annotations

import gc
import importlib.util
import json
import os
import queue
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "max_split_size_mb:64,garbage_collection_threshold:0.6")

import numpy as np
import pypdfium2 as pdfium
import torch

from mineru.backend.hybrid.hybrid_analyze import (
    LAYOUT_BASE_BATCH_SIZE,
    MFR_BASE_BATCH_SIZE,
    _build_inline_formula_inputs,
    _close_images,
    _formula_item_to_pixel_bbox,
    _merge_page_sidecar_items,
    _normalize_bbox,
    _process_ocr_and_formulas,
    _should_enable_vlm_ocr,
    get_batch_ratio,
    mask_image_regions,
    not_extract_list,
    ocr_classify,
    ocr_det,
)
from mineru.backend.hybrid.hybrid_model_output_to_middle_json import (
    append_page_model_list_to_middle_json,
    finalize_middle_json,
    init_middle_json,
)
from mineru.backend.pipeline.model_init import HybridModelSingleton, MineruHybridModel
from mineru.backend.vlm.vlm_analyze import ModelSingleton, predictor_execution_guard
from mineru.backend.vlm.vlm_middle_json_mkcontent import union_make as vlm_union_make
from mineru.cli.common import read_fn
from mineru.data.data_reader_writer import FileBasedDataWriter
from mineru.utils.config_reader import get_device
from mineru.utils.enum_class import ImageType, MakeMode
from mineru.utils.model_utils import clean_memory
from mineru.utils.ocr_utils import OcrConfidence
from mineru.utils.pdf_image_tools import load_images_from_pdf_doc
from mineru.utils.pdfium_guard import (
    close_pdfium_document,
    get_pdfium_document_page_count,
    open_pdfium_document,
)

_LAYOUT_MOD = None


def _load_local_layout_module():
    global _LAYOUT_MOD
    if _LAYOUT_MOD is not None:
        return _LAYOUT_MOD
    path = Path(__file__).resolve().parent / "_apply_layout.py"
    spec = importlib.util.spec_from_file_location("_local_apply_layout", str(path))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load local layout renderer: {path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    _LAYOUT_MOD = mod
    return mod


def _configure_tf32() -> None:
    try:
        if torch.cuda.is_available():
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
    except Exception:
        pass


class VramMonitor:
    """Background sampler tracking whole-card GPU VRAM peak (MiB), process RSS peak (MiB), and CPU load."""

    def __init__(self, interval_s: float = 0.25) -> None:
        self.interval_s = interval_s
        self.peak_mb = 0.0
        self.peak_host_ram_mb = 0.0
        self.samples_mb: list[float] = []
        self._cpu_samples: list[float] = []
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._handle = None
        self._nvml = None
        self._proc = None

    @property
    def avg_cpu_pct(self) -> float:
        if not self._cpu_samples:
            return 0.0
        return round(sum(self._cpu_samples) / len(self._cpu_samples), 1)

    def start(self) -> None:
        try:
            import pynvml

            pynvml.nvmlInit()
            self._nvml = pynvml
            self._handle = pynvml.nvmlDeviceGetHandleByIndex(0)
        except Exception:
            self._nvml = None
        try:
            import psutil

            self._proc = psutil.Process(os.getpid())
            self._proc.cpu_percent(interval=None)
        except Exception:
            self._proc = None
        if self._nvml is None and self._proc is None:
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def _loop(self) -> None:
        while not self._stop.is_set():
            if self._nvml is not None:
                try:
                    used = self._nvml.nvmlDeviceGetMemoryInfo(self._handle).used / (1024 ** 2)
                    self.samples_mb.append(used)
                    if used > self.peak_mb:
                        self.peak_mb = used
                except Exception:
                    pass
            if self._proc is not None:
                try:
                    rss_mb = self._proc.memory_info().rss / (1024 ** 2)
                    if rss_mb > self.peak_host_ram_mb:
                        self.peak_host_ram_mb = rss_mb
                    self._cpu_samples.append(float(self._proc.cpu_percent(interval=None)))
                except Exception:
                    pass
            self._stop.wait(self.interval_s)

    def stop(self) -> float:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
        self.peak_host_ram_mb = round(self.peak_host_ram_mb, 1)
        return round(self.peak_mb, 1)


class _LiveHudEmitter:
    """Optional atomic JSON progress emitter gated by MINERU_LIVE_HUD_JSON (zero overhead when unset)."""

    def __init__(self, mode: str, chunk_size: int) -> None:
        raw = os.environ.get("MINERU_LIVE_HUD_JSON", "").strip()
        self.path = Path(raw) if raw else None
        self._lock = threading.Lock()
        self._t0 = time.perf_counter()
        self._t_exec0: float | None = None
        self._hb_stop = threading.Event()
        self._hb_thread: threading.Thread | None = None
        self._state: dict = {
            "active": True, "mode": mode, "phase": "init", "chunk_size": chunk_size,
            "total_pages": 0, "vlm_done_pages": 0, "done_pages": 0,
            "current_doc": "", "current_stage": "加载模型与初始化",
            "docs": [], "chunks": [], "fpga": {"enabled": False},
            "elapsed_s": 0.0, "exec_s": 0.0, "init_s": 0.0, "updated_ts": time.time(),
        }
        self._flush()

    def update(self, **kw) -> None:
        if self.path is None:
            return
        with self._lock:
            now = time.perf_counter()
            self._state.update(kw)
            self._state["elapsed_s"] = round(now - self._t0, 2)
            if self._t_exec0 is not None and "exec_s" not in kw:
                self._state["exec_s"] = round(now - self._t_exec0, 2)
            self._state["updated_ts"] = time.time()
            self._flush_locked()

    def mark_exec_start(self, specs: list[dict], init_s: float, fpga_info: dict) -> None:
        if self.path is None:
            return
        with self._lock:
            self._t_exec0 = time.perf_counter()
            self._state["phase"] = "running"
            self._state["init_s"] = round(init_s, 2)
            self._state["total_pages"] = sum(s["pages"] for s in specs)
            self._state["docs"] = [
                {"doc": s["stem"], "pages": s["pages"], "status": "pending",
                 "inline_formulas": 0, "display_formulas": 0, "md_chars": 0}
                for s in specs
            ]
            self._state["fpga"] = dict(fpga_info)
            self._state["current_stage"] = "开始转写"
            self._flush_locked()

    def start_fpga_heartbeat(self, fpga_dev, interval_s: float = 0.5) -> None:
        if self.path is None:
            return
        self._hb_stop.clear()

        def _beat() -> None:
            while not self._hb_stop.wait(interval_s):
                with self._lock:
                    if not self._state.get("active"):
                        break
                    now = time.perf_counter()
                    self._state["elapsed_s"] = round(now - self._t0, 2)
                    if self._t_exec0 is not None:
                        self._state["exec_s"] = round(now - self._t_exec0, 2)
                    if fpga_dev is not None:
                        tel = fpga_dev.telemetry
                        self._state["fpga"].update({
                            "enabled": True,
                            "hw_version": fpga_dev.hw_version,
                            "total_ops": tel.total_ops,
                            "total_graph_ops": tel.total_graph_ops,
                            "total_board_ms": round(tel.total_board_us / 1000.0, 1),
                            "total_wall_ms": round(tel.total_wall_ms, 1),
                            "equiv_q8_bw": round(tel.equiv_q8_reuse_bw_gbps, 2),
                        })
                    self._state["updated_ts"] = time.time()
                    self._flush_locked()

        self._hb_thread = threading.Thread(target=_beat, daemon=True, name="hud_fpga_hb")
        self._hb_thread.start()

    def stop_heartbeat(self) -> None:
        self._hb_stop.set()
        if self._hb_thread is not None:
            self._hb_thread.join(timeout=1.5)
            self._hb_thread = None

    def on_vlm_done(self, doc: str, chunk_idx: int, pages: int, s1_ms: float) -> None:
        if self.path is None:
            return
        with self._lock:
            self._state["vlm_done_pages"] += pages
            self._state["current_doc"] = doc
            self._state["current_stage"] = f"S1 GPU VLM 完成 {doc} 分块 {chunk_idx + 1}"
            for d in self._state["docs"]:
                if d["doc"] == doc and d["status"] == "pending":
                    d["status"] = "running"
            self._flush_locked()

    def on_chunk_done(self, ct: ChunkTiming, fpga_dev=None) -> None:
        if self.path is None:
            return
        with self._lock:
            self._state["done_pages"] += ct.pages
            self._state["current_doc"] = ct.doc
            self._state["current_stage"] = f"S5 分块落盘 {ct.doc} 分块 {ct.chunk_idx + 1}"
            self._state["chunks"].append({
                "doc": ct.doc, "chunk_idx": ct.chunk_idx, "pages": ct.pages,
                "s0_s": round(ct.s0_ms / 1000.0, 2), "s1_s": round(ct.s1_vlm_ms / 1000.0, 2),
                "s2_s": round(ct.s2_layout_ms / 1000.0, 2), "s3_s": round(ct.s3_mfr_ms / 1000.0, 2),
                "s4_s": round(ct.s4_ocr_ms / 1000.0, 2), "s5_s": round(ct.s5_middle_ms / 1000.0, 2),
            })
            if fpga_dev is not None:
                tel = fpga_dev.telemetry
                self._state["fpga"].update({
                    "enabled": True, "hw_version": fpga_dev.hw_version,
                    "total_ops": tel.total_ops, "total_graph_ops": tel.total_graph_ops,
                    "total_board_ms": round(tel.total_board_us / 1000.0, 1),
                    "equiv_q8_bw": round(tel.equiv_q8_reuse_bw_gbps, 2),
                })
            self._flush_locked()

    def on_doc_done(self, ds: DocSummary) -> None:
        if self.path is None:
            return
        with self._lock:
            for d in self._state["docs"]:
                if d["doc"] == ds.doc:
                    d["status"] = "done"
                    d["inline_formulas"] = ds.inline_formulas
                    d["display_formulas"] = ds.display_formulas
                    d["md_chars"] = ds.md_chars
            self._state["current_stage"] = f"S6 Markdown 完成 {ds.doc}"
            self._flush_locked()

    def finish(self, report: PipelineRunReport) -> None:
        self.stop_heartbeat()
        if self.path is None:
            return
        with self._lock:
            self._state.update({
                "active": False, "phase": "done", "current_stage": "全部文档转写完成",
                "elapsed_s": report.total_wall_s, "exec_s": report.exec_s,
                "init_s": report.init_s, "vlm_duty_pct": report.vlm_duty_pct,
                "peak_vram_mb": report.peak_vram_mb, "peak_host_ram_mb": report.peak_host_ram_mb,
                "avg_cpu_pct": report.avg_cpu_pct, "fpga": report.fpga_stats,
                "summary": {
                    "mode": report.mode, "total_pages": report.total_pages,
                    "total_wall_s": report.total_wall_s, "exec_s": report.exec_s,
                    "vlm_duty_pct": report.vlm_duty_pct, "peak_vram_mb": report.peak_vram_mb,
                    "peak_host_ram_mb": report.peak_host_ram_mb, "avg_cpu_pct": report.avg_cpu_pct,
                    "fpga_stats": report.fpga_stats,
                },
            })
            self._flush_locked()

    def _flush(self) -> None:
        if self.path is None:
            return
        with self._lock:
            self._flush_locked()

    def _flush_locked(self) -> None:
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.path.with_suffix(".tmp")
            tmp.write_text(json.dumps(self._state, ensure_ascii=False), encoding="utf-8")
            os.replace(tmp, self.path)
        except Exception:
            pass


@dataclass
class ChunkTiming:
    doc: str
    chunk_idx: int
    pages: int
    s0_ms: float = 0.0
    s1_vlm_ms: float = 0.0
    s2_layout_ms: float = 0.0
    s3_mfr_ms: float = 0.0
    s4_ocr_ms: float = 0.0
    s5_middle_ms: float = 0.0
    t_s1_start: float = 0.0
    t_s1_end: float = 0.0


@dataclass
class DocSummary:
    doc: str
    pages: int
    md_path: str
    md_chars: int
    inline_formulas: int
    display_formulas: int
    s6_render_ms: float


@dataclass
class PipelineRunReport:
    mode: str
    chunk_size: int
    total_pages: int
    total_wall_s: float
    init_s: float
    exec_s: float
    sec_per_page_total: float
    sec_per_page_exec: float
    peak_vram_mb: float
    vlm_busy_s: float
    vlm_duty_pct: float
    vlm_cache_ratio: float
    sidecar_device: str
    fpga_stats: dict = field(default_factory=dict)
    chunks: list[dict] = field(default_factory=list)
    docs: list[dict] = field(default_factory=list)
    peak_host_ram_mb: float = 0.0
    avg_cpu_pct: float = 0.0


def _render_pure_markdown(middle_json: dict, doc_out_dir: Path, pdf_stem: str) -> DocSummary:
    """Write json/<stem>_content_list_v2.json and render pure <stem>.md via local _apply_layout.py."""
    t0 = time.perf_counter()
    json_dir = doc_out_dir / "json"
    json_dir.mkdir(parents=True, exist_ok=True)
    pdf_info = middle_json["pdf_info"]
    content_list_v2 = vlm_union_make(pdf_info, MakeMode.CONTENT_LIST_V2, "images")
    json_path = json_dir / f"{pdf_stem}_content_list_v2.json"
    json_path.write_text(json.dumps(content_list_v2, ensure_ascii=False, indent=2), encoding="utf-8")

    layout = _load_local_layout_module()
    layout.extract_image_data(content_list_v2)
    rendered_pages = []
    for p_idx, page in enumerate(content_list_v2):
        rendered = layout.render_page(page, page_index=p_idx)
        rendered_pages.append(layout.add_page_marker(rendered, p_idx + 1))
    md_text = "\n\n---\n\n".join(rendered_pages)
    md_text = re.sub(r"\n{3,}", "\n\n", md_text)
    md_path = doc_out_dir / f"{pdf_stem}.md"
    md_path.write_text(md_text, encoding="utf-8")
    render_ms = (time.perf_counter() - t0) * 1000.0

    display_cnt = len(re.findall(r"\$\$[\s\S]*?\$\$", md_text))
    stripped = re.sub(r"\$\$[\s\S]*?\$\$", "", md_text)
    inline_cnt = len(re.findall(r"\$[^$\n]+?\$", stripped))
    return DocSummary(
        doc=pdf_stem,
        pages=len(content_list_v2),
        md_path=str(md_path),
        md_chars=len(md_text),
        inline_formulas=inline_cnt,
        display_formulas=display_cnt,
        s6_render_ms=round(render_ms, 1),
    )


def _init_cpu_hybrid_models(
    lang: str = "ch",
    inline_formula_enable: bool = True,
    fpga_device=None,
    precision: str = "q8",
    fpga_max_batch: int | None = None,
):
    """Initialize all sidecar models on CPU (0 MB GPU VRAM) using already-cached weights,
    then optionally offload ReadingOrder + UniMERNet 8L Decoder to PYNQ-Z2 via fpga_torch."""
    import mineru.model.ocr.pytorch_paddle as pp_mod

    orig_device_mode = os.environ.get("MINERU_DEVICE_MODE")
    orig_get_params = pp_mod.get_model_params

    def _patched_get_params(req_lang, cfg):
        if req_lang == "ch_lite":
            # Map to already-downloaded local ch weights on CPU (no network download!)
            return (
                "ch_PP-OCRv5_det_infer.pth",
                "ch_PP-OCRv4_rec_server_doc_infer.pth",
                "ppocrv4_doc_dict.txt",
            )
        return orig_get_params(req_lang, cfg)

    os.environ["MINERU_DEVICE_MODE"] = "cpu"
    pp_mod.get_model_params = _patched_get_params
    try:
        hybrid_model = MineruHybridModel(device="cpu", lang=lang, formula_enable=inline_formula_enable)
    finally:
        pp_mod.get_model_params = orig_get_params
        if orig_device_mode is None:
            os.environ.pop("MINERU_DEVICE_MODE", None)
        else:
            os.environ["MINERU_DEVICE_MODE"] = orig_device_mode

    fpga_report = {"enabled": False}
    if fpga_device is not None:
        from src.fpga_torch import offload_module

        fpga_device.reset_pool()
        fpga_device.reset_telemetry()
        ro_rep = offload_module(
            hybrid_model.layout_model.model.reading_order,
            fpga_device,
            min_params=65536,
            fuse_ffn=True,
            max_cma_mb=98.0,
            precision=precision,
            fpga_max_batch=fpga_max_batch,
        )
        dec_core = hybrid_model.mfr_model.model.decoder.model.decoder
        dec_core.eval()
        dec_rep = offload_module(
            dec_core,
            fpga_device,
            min_params=65536,
            fuse_ffn=True,
            max_cma_mb=98.0,
            precision=precision,
            fpga_max_batch=fpga_max_batch,
        )
        fpga_report = {
            "enabled": True,
            "profile": "max_vram",
            "precision": precision,
            "fpga_max_batch": fpga_max_batch,
            "reading_order_linears": ro_rep.offloaded_linear,
            "unimernet_decoder_linears": dec_rep.offloaded_linear,
            "unimernet_fused_ffn": dec_rep.fused_ffn_pairs,
            "params_offloaded_m": round((ro_rep.params_offloaded + dec_rep.params_offloaded) / 1e6, 2),
            "cma_used_mb": round(dec_rep.cma_used_mb, 2),
            "skipped_cma_budget": ro_rep.skipped_cma_budget + dec_rep.skipped_cma_budget,
        }
    return hybrid_model, fpga_report


class _ZeroReadingOrder(torch.nn.Module):
    """Bypass dead ReadingOrder BERT head in hybrid mode (hybrid_analyze discards order_logits)."""

    def forward(self, boxes: torch.Tensor, labels=None, mask=None, **_kw) -> torch.Tensor:
        return boxes.new_zeros((int(boxes.shape[0]), int(boxes.shape[1]), int(boxes.shape[1])))


def _offload_native_tier1_to_fpga(
    hybrid_model,
    fpga_device,
    rtdetr_precision: str,
    swin_ffn_blocks: int,
    skip_reading_order: bool,
    ocr_rec_cuda: bool,
) -> dict:
    from src.fpga_torch import offload_module

    fpga_device.reset_pool()
    fpga_device.reset_telemetry()
    rt_dec = hybrid_model.layout_model.model.model.decoder
    rt_dec.eval()
    rt_rep = offload_module(
        rt_dec, fpga_device, min_params=65536, fuse_ffn=True, only_fused_ffn=True,
        max_cma_mb=98.0, precision=rtdetr_precision, fpga_max_batch=None,
        keep_originals=False, fallback_device="cpu",
    )
    dec_core = hybrid_model.mfr_model.model.decoder.model.decoder
    dec_core.eval()
    dec_rep = offload_module(
        dec_core, fpga_device, min_params=65536, fuse_ffn=True, only_fused_ffn=True,
        max_ffn_blocks=8, max_cma_mb=98.0, precision="w4", fpga_max_batch=None,
        keep_originals=False, fallback_device="cpu",
    )
    sw_pairs, sw_lin, sw_params, sw_layers, sw_skip = 0, 0, 0, [], 0
    final_cma = dec_rep.cma_used_mb
    if swin_ffn_blocks > 0:
        swin3 = hybrid_model.mfr_model.model.encoder.encoder.layers[3]
        swin3.eval()
        start_blk = max(0, 6 - int(swin_ffn_blocks))
        blk_sufs = tuple(f"blocks.{idx}" for idx in range(start_blk, 6))
        sw_rep = offload_module(
            swin3, fpga_device, min_params=65536, fuse_ffn=True, only_fused_ffn=True,
            max_ffn_blocks=int(swin_ffn_blocks), max_cma_mb=98.0, precision="w4",
            module_filter=lambda p, _m: p.endswith(blk_sufs), fpga_max_batch=None,
            keep_originals=False, fallback_device="cpu",
        )
        sw_pairs, sw_lin, sw_params = sw_rep.fused_ffn_pairs, sw_rep.offloaded_linear, sw_rep.params_offloaded
        sw_layers, sw_skip, final_cma = sw_rep.layer_names, sw_rep.skipped_cma_budget, sw_rep.cma_used_mb
    return {
        "enabled": True, "profile": "native_tier1",
        "precision": f"w4+{rtdetr_precision}", "rtdetr_precision": rtdetr_precision,
        "swin_ffn_blocks": int(swin_ffn_blocks), "skip_reading_order": skip_reading_order,
        "ocr_rec_cuda": ocr_rec_cuda, "fpga_max_batch": None,
        "rtdetr_fused_ffn": rt_rep.fused_ffn_pairs, "unimernet_fused_ffn": dec_rep.fused_ffn_pairs,
        "swin_fused_ffn": sw_pairs,
        "offloaded_linears": rt_rep.offloaded_linear + dec_rep.offloaded_linear + sw_lin,
        "params_offloaded_m": round((rt_rep.params_offloaded + dec_rep.params_offloaded + sw_params) / 1e6, 2),
        "cma_used_mb": round(final_cma, 2),
        "skipped_cma_budget": rt_rep.skipped_cma_budget + dec_rep.skipped_cma_budget + sw_skip,
        "layers": rt_rep.layer_names + dec_rep.layer_names + sw_layers,
    }


def _init_native_tier1_hybrid_models(
    lang: str = "ch",
    inline_formula_enable: bool = True,
    fpga_device=None,
    rtdetr_precision: str = "w4",
    swin_ffn_blocks: int = 4,
    skip_reading_order: bool = True,
    ocr_rec_cuda: bool = True,
):
    """Pure-native MinerU Tier 1: CPU sidecar + selective GPU ocr_rec + 3-domain FPGA FusedFFN."""
    hybrid_model, _ = _init_cpu_hybrid_models(
        lang=lang, inline_formula_enable=inline_formula_enable, fpga_device=None
    )
    if skip_reading_order and hasattr(hybrid_model.layout_model.model, "reading_order"):
        hybrid_model.layout_model.model.reading_order = _ZeroReadingOrder()
    if ocr_rec_cuda and torch.cuda.is_available():
        rec = hybrid_model.ocr_model.text_recognizer
        rec.device = torch.device("cuda")
        rec.net.to(rec.device)
        rec.net.eval()

    fpga_report = {
        "enabled": False, "profile": "cpu_fixed",
        "skip_reading_order": skip_reading_order, "ocr_rec_cuda": ocr_rec_cuda,
    }
    if fpga_device is not None:
        fpga_report = _offload_native_tier1_to_fpga(
            hybrid_model, fpga_device, rtdetr_precision, swin_ffn_blocks,
            skip_reading_order, ocr_rec_cuda,
        )
    return hybrid_model, fpga_report


def _init_slack_hybrid_models(
    lang: str = "ch",
    inline_formula_enable: bool = True,
    fpga_device=None,
    fpga_max_batch: int | None = None,
    profile_name: str = "slack",
    precision: str = "q8",
    max_ffn_blocks: int = 1,
):
    """Initialize HybridModel on CUDA (batch_ratio=1, keeping ocr_rec on GPU for fast crop rec)
    and offload slack-budgeted fused Transformer FFN blocks to PYNQ-Z2 v4."""
    from src.fpga_torch import offload_module

    os.environ["MINERU_HYBRID_BATCH_RATIO"] = "1"
    hybrid_model = MineruHybridModel(device="cuda", lang=lang, formula_enable=inline_formula_enable)

    # Keep PaddleOCR text_recognizer on CUDA: 90-page stress test showed CPU ocr_rec is ~690x slower
    # (255s vs 0.37s for 93 figure/table crops in 03_gear_design_29p).
    ocr_rec_cpu = False

    fpga_report = {"enabled": False, "ocr_rec_cpu": ocr_rec_cpu}
    if fpga_device is not None:
        fpga_device.reset_pool()
        fpga_device.reset_telemetry()
        start_layer = max(0, 8 - max_ffn_blocks)
        suffixes = tuple(f"layers.{idx}" for idx in range(start_layer, 8))

        dec_core = hybrid_model.mfr_model.model.decoder.model.decoder
        dec_core.eval()
        dec_rep = offload_module(
            dec_core,
            fpga_device,
            min_params=65536,
            fuse_ffn=True,
            only_fused_ffn=True,
            max_ffn_blocks=max_ffn_blocks,
            max_cma_mb=98.0,
            module_filter=lambda p, _m: p.endswith(suffixes),
            fpga_max_batch=fpga_max_batch,
            precision=precision,
        )
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        fpga_report = {
            "enabled": True,
            "profile": profile_name,
            "precision": precision,
            "ocr_rec_cpu": ocr_rec_cpu,
            "fpga_max_batch": fpga_max_batch,
            "reading_order_linears": 0,
            "reading_order_fused_ffn": 0,
            "unimernet_decoder_linears": dec_rep.offloaded_linear,
            "unimernet_fused_ffn": dec_rep.fused_ffn_pairs,
            "offloaded_linears": dec_rep.offloaded_linear,
            "params_offloaded_m": round(dec_rep.params_offloaded / 1e6, 2),
            "cma_used_mb": round(dec_rep.cma_used_mb, 2),
            "skipped_cma_budget": dec_rep.skipped_cma_budget,
            "layers": dec_rep.layer_names,
        }
    return hybrid_model, fpga_report


def _run_ocr_stage(hybrid_model, np_images, vlm_model_list, mfd_res_boxes, ocr_enable: bool, batch_ratio: int):
    """Run S4 OCR det (+ optional rec) using only layout-derived formula bboxes (decoupled from S3!)."""
    ocr_res_list = ocr_det(
        hybrid_model,
        np_images,
        vlm_model_list,
        mfd_res_boxes,
        ocr_enable,
        batch_ratio=batch_ratio,
    )
    if ocr_enable:
        need_ocr_list = []
        img_crop_list = []
        for page_ocr_res_list in ocr_res_list:
            for ocr_res in page_ocr_res_list:
                if "np_img" in ocr_res:
                    need_ocr_list.append((page_ocr_res_list, ocr_res))
                    img_crop_list.append(ocr_res.pop("np_img"))
        if img_crop_list:
            ocr_result_list = hybrid_model.ocr_model.ocr(img_crop_list, det=False, tqdm_enable=False)[0]
            items_to_remove = []
            for idx, (page_ocr_res_list, need_ocr_res) in enumerate(need_ocr_list):
                ocr_text, ocr_score = ocr_result_list[idx]
                need_ocr_res["text"] = ocr_text
                need_ocr_res["score"] = float(f"{ocr_score:.3f}")
                if ocr_score < OcrConfidence.min_confidence:
                    items_to_remove.append((page_ocr_res_list, need_ocr_res))
            for page_ocr_res_list, need_ocr_res in items_to_remove:
                if need_ocr_res in page_ocr_res_list:
                    page_ocr_res_list.remove(need_ocr_res)
    return ocr_res_list


def _run_s2_layout(
    hybrid_model,
    images_pil_list,
    vlm_model_list,
    inline_formula_enable: bool,
    batch_ratio: int,
    timing: ChunkTiming,
    cuda_stream: torch.cuda.Stream | None = None,
):
    """Run S2 layout/inline-formula bbox detection only (enables pipelining S2 || S3/S4)."""
    np_images = [np.asarray(pil_img).copy() for pil_img in images_pil_list]
    t_s2 = time.perf_counter()
    if inline_formula_enable:
        np_images = mask_image_regions(np_images, vlm_model_list)
        with torch.inference_mode(), (torch.cuda.stream(cuda_stream) if cuda_stream is not None else _NullCtx()):
            images_layout_res = hybrid_model.layout_model.batch_predict(
                np_images,
                batch_size=min(8, max(1, batch_ratio * LAYOUT_BASE_BATCH_SIZE)),
            )
            if cuda_stream is not None:
                cuda_stream.synchronize()
        images_mfd_res = _build_inline_formula_inputs(images_layout_res)
    else:
        images_mfd_res = [[] for _ in range(len(images_pil_list))]

    mfd_res_boxes = []
    for page_items in images_mfd_res:
        page_boxes = []
        for item in page_items:
            bbox = _formula_item_to_pixel_bbox(item)
            if bbox is not None:
                page_boxes.append({"bbox": bbox})
        mfd_res_boxes.append(page_boxes)
    timing.s2_layout_ms = (time.perf_counter() - t_s2) * 1000.0
    return np_images, images_mfd_res, mfd_res_boxes


def _run_sidecars_split(
    hybrid_model,
    images_pil_list,
    vlm_model_list,
    inline_formula_enable: bool,
    ocr_enable: bool,
    batch_ratio: int,
    parallel_s3_s4: bool,
    sidecar_pool: ThreadPoolExecutor | None,
    timing: ChunkTiming,
    cuda_stream: torch.cuda.Stream | None = None,
    precomputed_s2: tuple | None = None,
):
    """Run S2 -> (S3 || S4 when parallel_s3_s4=True) and merge sidecar items."""
    def _enter_ctx():
        if cuda_stream is not None:
            return torch.cuda.stream(cuda_stream)
        return _NullCtx()

    if precomputed_s2 is not None:
        np_images, images_mfd_res, mfd_res_boxes = precomputed_s2
    else:
        np_images, images_mfd_res, mfd_res_boxes = _run_s2_layout(
            hybrid_model, images_pil_list, vlm_model_list, inline_formula_enable,
            batch_ratio, timing, cuda_stream=cuda_stream,
        )

    def _do_s3():
        t0 = time.perf_counter()
        if inline_formula_enable:
            with torch.inference_mode(), _enter_ctx():
                res = hybrid_model.mfr_model.batch_predict(
                    images_mfd_res,
                    np_images,
                    batch_size=max(4, batch_ratio * MFR_BASE_BATCH_SIZE),
                    interline_enable=True,
                )
                if cuda_stream is not None:
                    cuda_stream.synchronize()
        else:
            res = [[] for _ in range(len(images_pil_list))]
        timing.s3_mfr_ms = (time.perf_counter() - t0) * 1000.0
        return res

    def _do_s4():
        t0 = time.perf_counter()
        with torch.inference_mode(), _enter_ctx():
            res = _run_ocr_stage(hybrid_model, np_images, vlm_model_list, mfd_res_boxes, ocr_enable, batch_ratio)
            if cuda_stream is not None:
                cuda_stream.synchronize()
        timing.s4_ocr_ms = (time.perf_counter() - t0) * 1000.0
        return res

    if parallel_s3_s4 and sidecar_pool is not None:
        fut_s3 = sidecar_pool.submit(_do_s3)
        fut_s4 = sidecar_pool.submit(_do_s4)
        inline_formula_list = fut_s3.result()
        ocr_res_list = fut_s4.result()
    else:
        inline_formula_list = _do_s3()
        ocr_res_list = _do_s4()

    _normalize_bbox(inline_formula_list, ocr_res_list, images_pil_list)
    return _merge_page_sidecar_items(vlm_model_list, inline_formula_list, ocr_res_list)


class _NullCtx:
    def __enter__(self):
        return self

    def __exit__(self, *_exc):
        return False


def _plan_doc_specs(pdf_paths: list[Path], out_root: Path, chunk_size: int) -> list[dict]:
    specs = []
    for p in pdf_paths:
        pdf_bytes = read_fn(str(p))
        doc = open_pdfium_document(pdfium.PdfDocument, pdf_bytes)
        try:
            page_count = get_pdfium_document_page_count(doc)
        finally:
            close_pdfium_document(doc)
        ocr_enable = ocr_classify(pdf_bytes, parse_method="auto")
        vlm_ocr_enable = _should_enable_vlm_ocr(ocr_enable, "ch", True)
        chunks = [
            (start, min(page_count - 1, start + chunk_size - 1))
            for start in range(0, page_count, chunk_size)
        ]
        doc_dir = out_root / p.stem
        img_dir = doc_dir / "images"
        img_dir.mkdir(parents=True, exist_ok=True)
        specs.append(
            {
                "path": p,
                "stem": p.stem,
                "bytes": pdf_bytes,
                "pages": page_count,
                "chunks": chunks,
                "ocr_enable": ocr_enable,
                "vlm_ocr_enable": vlm_ocr_enable,
                "doc_dir": doc_dir,
                "img_writer": FileBasedDataWriter(str(img_dir)),
                "middle_json": init_middle_json(ocr_enable, vlm_ocr_enable),
            }
        )
    return specs


def run_baseline(pdf_paths: list[Path], out_root: Path, chunk_size: int = 12) -> PipelineRunReport:
    """Production-matched serial chunk baseline (all models on RTX 4060, cache=0.35, batch_ratio=2)."""
    _configure_tf32()
    os.environ["MINERU_HYBRID_BATCH_RATIO"] = "2"
    os.environ["MINERU_LMDEPLOY_CACHE_MAX_ENTRY_COUNT"] = "0.35"
    out_root.mkdir(parents=True, exist_ok=True)

    vram_mon = VramMonitor(0.25)
    vram_mon.start()
    t_total0 = time.perf_counter()

    predictor = ModelSingleton().get_model(
        "lmdeploy-engine", model_path=None, server_url=None, cache_max_entry_count=0.35
    )
    hybrid_model = HybridModelSingleton().get_model(lang="ch", formula_enable=True)
    init_s = time.perf_counter() - t_total0

    specs = _plan_doc_specs(pdf_paths, out_root, chunk_size)
    total_pages = sum(s["pages"] for s in specs)
    hud = _LiveHudEmitter("b1_serial", chunk_size)
    hud.mark_exec_start(specs, init_s, {"enabled": False})
    chunk_timings: list[ChunkTiming] = []
    doc_summaries: list[DocSummary] = []
    t_exec0 = time.perf_counter()

    for spec in specs:
        pdf_doc = open_pdfium_document(pdfium.PdfDocument, spec["bytes"])
        try:
            for ci, (ws, we) in enumerate(spec["chunks"]):
                ct = ChunkTiming(doc=spec["stem"], chunk_idx=ci, pages=we - ws + 1)
                ts0 = time.perf_counter()
                images_list = load_images_from_pdf_doc(
                    pdf_doc, start_page_id=ws, end_page_id=we,
                    image_type=ImageType.PIL, pdf_bytes=spec["bytes"],
                )
                ct.s0_ms = (time.perf_counter() - ts0) * 1000.0
                try:
                    pils = [d["img_pil"] for d in images_list]
                    ct.t_s1_start = time.perf_counter() - t_exec0
                    with predictor_execution_guard(predictor):
                        if spec["vlm_ocr_enable"]:
                            vlm_out = predictor.batch_two_step_extract(images=pils)
                        else:
                            vlm_out = predictor.batch_two_step_extract(images=pils, not_extract_list=not_extract_list)
                    ct.t_s1_end = time.perf_counter() - t_exec0
                    ct.s1_vlm_ms = (ct.t_s1_end - ct.t_s1_start) * 1000.0
                    hud.on_vlm_done(spec["stem"], ci, ct.pages, ct.s1_vlm_ms)

                    if not spec["vlm_ocr_enable"]:
                        merged = _run_sidecars_split(
                            hybrid_model, pils, vlm_out, True, spec["ocr_enable"],
                            batch_ratio=2, parallel_s3_s4=False, sidecar_pool=None, timing=ct,
                        )
                    else:
                        merged = vlm_out

                    ts5 = time.perf_counter()
                    append_page_model_list_to_middle_json(
                        spec["middle_json"], merged, images_list, pdf_doc, spec["img_writer"],
                        page_start_index=ws, _ocr_enable=spec["ocr_enable"],
                        _vlm_ocr_enable=spec["vlm_ocr_enable"], progress_bar=None,
                    )
                    ct.s5_middle_ms = (time.perf_counter() - ts5) * 1000.0
                    chunk_timings.append(ct)
                    hud.on_chunk_done(ct, None)
                finally:
                    _close_images(images_list)

            finalize_middle_json(
                spec["middle_json"]["pdf_info"], hybrid_model, spec["ocr_enable"], spec["vlm_ocr_enable"]
            )
            ds = _render_pure_markdown(spec["middle_json"], spec["doc_dir"], spec["stem"])
            doc_summaries.append(ds)
            hud.on_doc_done(ds)
        finally:
            close_pdfium_document(pdf_doc)

    exec_s = time.perf_counter() - t_exec0
    total_wall_s = time.perf_counter() - t_total0
    peak_mb = vram_mon.stop()
    clean_memory(get_device())

    vlm_busy_s = sum(c.s1_vlm_ms for c in chunk_timings) / 1000.0
    duty_pct = (vlm_busy_s / exec_s * 100.0) if exec_s > 0 else 0.0
    rep = PipelineRunReport(
        mode="baseline_serial_gpu",
        chunk_size=chunk_size,
        total_pages=total_pages,
        total_wall_s=round(total_wall_s, 3),
        init_s=round(init_s, 3),
        exec_s=round(exec_s, 3),
        sec_per_page_total=round(total_wall_s / max(total_pages, 1), 3),
        sec_per_page_exec=round(exec_s / max(total_pages, 1), 3),
        peak_vram_mb=peak_mb,
        vlm_busy_s=round(vlm_busy_s, 3),
        vlm_duty_pct=round(duty_pct, 1),
        vlm_cache_ratio=0.35,
        sidecar_device="cuda",
        fpga_stats={"enabled": False},
        chunks=[asdict(c) for c in chunk_timings],
        docs=[asdict(d) for d in doc_summaries],
        peak_host_ram_mb=vram_mon.peak_host_ram_mb,
        avg_cpu_pct=vram_mon.avg_cpu_pct,
    )
    hud.finish(rep)
    return rep


def run_cpm_fpga(
    pdf_paths: list[Path],
    out_root: Path,
    chunk_size: int = 12,
    fpga_host: str = "192.168.2.99",
    fpga_port: int = 5001,
    vlm_cache_ratio: float | None = None,
    offload_profile: str = "slack",
    johnson_schedule: bool = True,
    precision: str = "q8",
    max_ffn_blocks: int = 1,
    rx_fp16: bool = False,
    fpga_max_batch: int | None = 4,
    rtdetr_precision: str = "w4",
    swin_ffn_blocks: int = 4,
    first_chunk_pages: int | None = None,
    cpu_num_threads: int | None = None,
) -> PipelineRunReport:
    """CPM 3-tier heterogeneous pipeline supporting 'cpu_parallel', 'cpu_fixed', 'slack', 'gpulock', 'max_vram', 'native_tier1'."""
    if offload_profile not in ("cpu_parallel", "cpu_fixed", "slack", "gpulock", "max_vram", "native_tier1"):
        raise ValueError(f"Unsupported offload_profile={offload_profile!r}")
    is_cpu_only = offload_profile in ("cpu_parallel", "cpu_fixed")
    is_native_tier1 = offload_profile in ("native_tier1", "cpu_fixed")
    is_gpulock = offload_profile == "gpulock"
    is_cuda_sidecar = offload_profile in ("slack", "gpulock")
    if vlm_cache_ratio is None:
        vlm_cache_ratio = 0.25 if is_cuda_sidecar else (0.45 if is_native_tier1 else 0.50)
    if is_native_tier1 and first_chunk_pages is None:
        first_chunk_pages = 4
    if is_native_tier1 and cpu_num_threads is None:
        cpu_num_threads = 6
    orig_num_threads = torch.get_num_threads()
    if cpu_num_threads is not None:
        torch.set_num_threads(int(cpu_num_threads))

    _configure_tf32()
    os.environ["MINERU_HYBRID_BATCH_RATIO"] = "1"
    os.environ["MINERU_LMDEPLOY_CACHE_MAX_ENTRY_COUNT"] = str(vlm_cache_ratio)
    out_root.mkdir(parents=True, exist_ok=True)

    vram_mon = VramMonitor(0.25)
    vram_mon.start()
    t_total0 = time.perf_counter()

    fpga_dev = None
    if not is_cpu_only:
        from src.fpga_torch import FpgaDevice

        fpga_dev = FpgaDevice(fpga_host, fpga_port, rx_fp16=rx_fp16)
        fpga_dev.ping()

    # Load HybridModel FIRST + empty_cache() so TurboMind reserves KV cache from lower free pool (-844 MB+!)
    if is_native_tier1:
        hybrid_model, fpga_offload_rep = _init_native_tier1_hybrid_models(
            lang="ch", inline_formula_enable=True, fpga_device=fpga_dev,
            rtdetr_precision=rtdetr_precision, swin_ffn_blocks=swin_ffn_blocks,
        )
    elif is_cuda_sidecar:
        hybrid_model, fpga_offload_rep = _init_slack_hybrid_models(
            lang="ch",
            inline_formula_enable=True,
            fpga_device=fpga_dev,
            fpga_max_batch=fpga_max_batch,
            profile_name=offload_profile,
            precision=precision,
            max_ffn_blocks=max_ffn_blocks,
        )
    else:
        hybrid_model, fpga_offload_rep = _init_cpu_hybrid_models(
            lang="ch",
            inline_formula_enable=True,
            fpga_device=fpga_dev,
            precision=precision,
            fpga_max_batch=fpga_max_batch,
        )
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    predictor = ModelSingleton().get_model(
        "lmdeploy-engine", model_path=None, server_url=None, cache_max_entry_count=vlm_cache_ratio
    )
    init_s = time.perf_counter() - t_total0

    specs = _plan_doc_specs(pdf_paths, out_root, chunk_size)
    use_johnson = bool(johnson_schedule and len(specs) > 1)
    if use_johnson:
        if is_native_tier1:
            # Standard Johnson U-set SPT ascending order: 02(16p)->04(22p)->03(29p)->01(23p VLM-only tail)
            specs.sort(key=lambda s: (1 if s["vlm_ocr_enable"] else 0, s["pages"]))
        else:
            specs.sort(key=lambda s: (1 if s["vlm_ocr_enable"] else 0, -s["pages"]))
    if first_chunk_pages and first_chunk_pages < chunk_size:
        for s in specs:
            if not s["vlm_ocr_enable"] and s["pages"] > first_chunk_pages:
                p0 = first_chunk_pages
                s["chunks"] = [(0, p0 - 1)] + [
                    (st, min(s["pages"] - 1, st + chunk_size - 1))
                    for st in range(p0, s["pages"], chunk_size)
                ]
                break
    total_pages = sum(s["pages"] for s in specs)
    hud_mode = (
        "b2_cpu_fixed" if offload_profile == "cpu_fixed"
        else ("b3_fpga_native" if offload_profile == "native_tier1"
              else ("b2_cpu_cpm" if is_cpu_only else "b3_fpga_cpm"))
    )
    hud = _LiveHudEmitter(hud_mode, chunk_size)
    hud.mark_exec_start(specs, init_s, fpga_offload_rep)
    hud.start_fpga_heartbeat(fpga_dev, 0.5)
    q0: queue.Queue = queue.Queue(maxsize=2)
    q1: queue.Queue = queue.Queue(maxsize=12 if is_native_tier1 else 8)
    q2: queue.Queue | None = queue.Queue(maxsize=12) if is_native_tier1 else None
    worker_errors: list[BaseException] = []
    timings_map: dict[tuple[int, int], ChunkTiming] = {}
    timings_lock = threading.Lock()
    doc_summaries: list[DocSummary] = []

    t_exec0 = time.perf_counter()

    def _s0_prefetch_worker():
        try:
            for di, spec in enumerate(specs):
                pdf_doc_s0 = open_pdfium_document(pdfium.PdfDocument, spec["bytes"])
                try:
                    for ci, (ws, we) in enumerate(spec["chunks"]):
                        ts0 = time.perf_counter()
                        imgs = load_images_from_pdf_doc(
                            pdf_doc_s0, start_page_id=ws, end_page_id=we,
                            image_type=ImageType.PIL, pdf_bytes=spec["bytes"],
                        )
                        s0_ms = (time.perf_counter() - ts0) * 1000.0
                        q0.put((di, ci, ws, we, imgs, s0_ms))
                finally:
                    close_pdfium_document(pdf_doc_s0)
        except BaseException as exc:
            worker_errors.append(exc)
        finally:
            q0.put(None)

    gpu_lock = threading.Lock() if is_gpulock else _NullCtx()

    def _s2_layout_worker():
        assert q2 is not None
        try:
            while True:
                item = q1.get()
                if item is None:
                    break
                di, ci, ws, we, imgs, vlm_out = item
                spec = specs[di]
                with timings_lock:
                    ct = timings_map[(di, ci)]
                pre_s2 = None
                if not spec["vlm_ocr_enable"]:
                    pils = [d["img_pil"] for d in imgs]
                    pre_s2 = _run_s2_layout(hybrid_model, pils, vlm_out, True, batch_ratio=1, timing=ct)
                q2.put((di, ci, ws, we, imgs, vlm_out, pre_s2))
        except BaseException as exc:
            worker_errors.append(exc)
        finally:
            q2.put(None)

    def _sidecar_worker():
        s5_docs: dict[int, object] = {}
        # Keep default CUDA stream on Windows WDDM: non-default PyTorch stream deadlocks/aborts
        # with concurrent TurboMind C++ engine inside UniMERNet MFR Predict.
        sidecar_stream = None
        src_q = q2 if q2 is not None else q1
        try:
            with ThreadPoolExecutor(max_workers=2, thread_name_prefix="s3_s4") as pool:
                while True:
                    item = src_q.get()
                    if item is None:
                        break
                    if q2 is not None:
                        di, ci, ws, we, imgs, vlm_out, pre_s2 = item
                    else:
                        di, ci, ws, we, imgs, vlm_out = item
                        pre_s2 = None
                    spec = specs[di]
                    with timings_lock:
                        ct = timings_map[(di, ci)]
                    try:
                        pils = [d["img_pil"] for d in imgs]
                        if not spec["vlm_ocr_enable"]:
                            with gpu_lock:
                                merged = _run_sidecars_split(
                                    hybrid_model, pils, vlm_out, True, spec["ocr_enable"],
                                    batch_ratio=1, parallel_s3_s4=is_native_tier1, sidecar_pool=pool,
                                    timing=ct, cuda_stream=sidecar_stream, precomputed_s2=pre_s2,
                                )
                        else:
                            merged = vlm_out

                        if di not in s5_docs:
                            s5_docs[di] = open_pdfium_document(pdfium.PdfDocument, spec["bytes"])
                        ts5 = time.perf_counter()
                        append_page_model_list_to_middle_json(
                            spec["middle_json"], merged, imgs, s5_docs[di], spec["img_writer"],
                            page_start_index=ws, _ocr_enable=spec["ocr_enable"],
                            _vlm_ocr_enable=spec["vlm_ocr_enable"], progress_bar=None,
                        )
                        ct.s5_middle_ms = (time.perf_counter() - ts5) * 1000.0
                        hud.on_chunk_done(ct, fpga_dev)
                    finally:
                        _close_images(imgs)

                    # Finalize & render pure Markdown immediately when this document's last chunk completes!
                    if ci + 1 == len(spec["chunks"]):
                        close_pdfium_document(s5_docs.pop(di))
                        with gpu_lock, torch.inference_mode(), (
                            torch.cuda.stream(sidecar_stream) if sidecar_stream is not None else _NullCtx()
                        ):
                            finalize_middle_json(
                                spec["middle_json"]["pdf_info"], hybrid_model,
                                spec["ocr_enable"], spec["vlm_ocr_enable"],
                            )
                            if sidecar_stream is not None:
                                sidecar_stream.synchronize()
                        ds = _render_pure_markdown(spec["middle_json"], spec["doc_dir"], spec["stem"])
                        doc_summaries.append(ds)
                        hud.on_doc_done(ds)
                        if (
                            is_cuda_sidecar
                            and torch.cuda.is_available()
                            and torch.cuda.memory_reserved() > int(1.5 * (1024 ** 3))
                        ):
                            torch.cuda.empty_cache()
        except BaseException as exc:
            worker_errors.append(exc)
        finally:
            for d in s5_docs.values():
                try:
                    close_pdfium_document(d)
                except Exception:
                    pass

    t_s0 = threading.Thread(target=_s0_prefetch_worker, daemon=True, name="s0_prefetch")
    t_s2 = threading.Thread(target=_s2_layout_worker, daemon=True, name="s2_layout") if q2 is not None else None
    t_sc = threading.Thread(target=_sidecar_worker, daemon=True, name="sidecar_s2_s6")
    t_s0.start()
    if t_s2 is not None:
        t_s2.start()
    t_sc.start()

    # Main thread: dedicated GPU TurboMind VLM loop with ZERO wait for sidecars!
    while True:
        item = q0.get()
        if item is None:
            break
        di, ci, ws, we, imgs, s0_ms = item
        spec = specs[di]
        ct = ChunkTiming(doc=spec["stem"], chunk_idx=ci, pages=we - ws + 1, s0_ms=s0_ms)
        with timings_lock:
            timings_map[(di, ci)] = ct
        pils = [d["img_pil"] for d in imgs]
        with gpu_lock, predictor_execution_guard(predictor):
            ct.t_s1_start = time.perf_counter() - t_exec0
            if spec["vlm_ocr_enable"]:
                vlm_out = predictor.batch_two_step_extract(images=pils)
            else:
                vlm_out = predictor.batch_two_step_extract(images=pils, not_extract_list=not_extract_list)
            ct.t_s1_end = time.perf_counter() - t_exec0
        ct.s1_vlm_ms = (ct.t_s1_end - ct.t_s1_start) * 1000.0
        hud.on_vlm_done(spec["stem"], ci, ct.pages, ct.s1_vlm_ms)
        q1.put((di, ci, ws, we, imgs, vlm_out))

    q1.put(None)
    t_s0.join()
    if t_s2 is not None:
        t_s2.join()
    t_sc.join()
    hud.stop_heartbeat()
    if cpu_num_threads is not None:
        torch.set_num_threads(orig_num_threads)

    if worker_errors:
        if fpga_dev is not None:
            fpga_dev.close()
        vram_mon.stop()
        raise worker_errors[0]

    exec_s = time.perf_counter() - t_exec0
    total_wall_s = time.perf_counter() - t_total0
    peak_mb = vram_mon.stop()
    clean_memory(get_device())

    if fpga_dev is not None:
        tel = fpga_dev.telemetry
        ffn_fpga_calls = 0
        ffn_host_calls = 0
        from src.fpga_torch import FusedFFN
        for root_mod in (
            hybrid_model.layout_model.model,
            hybrid_model.mfr_model.model.encoder,
            hybrid_model.mfr_model.model.decoder,
        ):
            for mod in root_mod.modules():
                if isinstance(mod, FusedFFN):
                    ffn_fpga_calls += mod.fpga_calls
                    ffn_host_calls += mod.host_calls
        b_ms = tel.total_board_us / 1000.0
        w_ms = tel.total_wall_ms
        fpga_stats = {
            **fpga_offload_rep,
            "hw_version": fpga_dev.hw_version,
            "rx_fp16": rx_fp16,
            "johnson_schedule": use_johnson,
            "gpu_lock": is_gpulock,
            "ffn_fpga_calls": ffn_fpga_calls,
            "ffn_host_calls": ffn_host_calls,
            "total_ops": tel.total_ops,
            "total_graph_ops": tel.total_graph_ops,
            "total_batch_items": tel.total_batch_items,
            "total_board_ms": round(b_ms, 2),
            "total_wall_ms": round(w_ms, 2),
            "board_duty_pct": round(b_ms / max(exec_s * 1000.0, 1e-6) * 100.0, 1),
            "wall_duty_pct": round(w_ms / max(exec_s * 1000.0, 1e-6) * 100.0, 1),
            "board_wall_eff_pct": round(b_ms / max(w_ms, 1e-6) * 100.0, 1),
            "eff_weight_bw_gbps": round(tel.eff_weight_bw_gbps, 3),
            "eff_reuse_bw_gbps": round(tel.eff_reuse_bw_gbps, 3),
            "equiv_q8_reuse_bw_gbps": round(tel.equiv_q8_reuse_bw_gbps, 3),
            "total_tx_mb": round(tel.total_bytes_tx / (1024 ** 2), 3),
            "total_rx_mb": round(tel.total_bytes_rx / (1024 ** 2), 3),
        }
        fpga_dev.close()
    else:
        fpga_stats = {"enabled": False, "profile": offload_profile, "johnson_schedule": use_johnson}

    ordered_chunks = [timings_map[k] for k in sorted(timings_map)]
    doc_summaries.sort(key=lambda d: d.doc)
    vlm_busy_s = sum(c.s1_vlm_ms for c in ordered_chunks) / 1000.0
    duty_pct = (vlm_busy_s / exec_s * 100.0) if exec_s > 0 else 0.0
    mode_name = (
        "cpm_cpu_fixed" if offload_profile == "cpu_fixed"
        else ("cpm_native_tier1_fpga" if offload_profile == "native_tier1"
              else ("cpm_cpu_parallel" if is_cpu_only
                    else ("cpm_gpulock_roofline_fpga" if is_gpulock
                          else ("cpm_slack_fpga" if is_cuda_sidecar else "cpm_max_vram_fpga"))))
    )
    sidecar_dev = (
        "cpu+cuda_ocrrec" if offload_profile == "cpu_fixed"
        else ("cpu+cuda_ocrrec+pynq1_v6_tier1" if offload_profile == "native_tier1"
              else ("cpu_only_parallel" if is_cpu_only
                    else ("gpulock_cuda+pynq1_v6" if is_gpulock
                          else ("cuda_stream+pynq1_v6" if is_cuda_sidecar else "cpu+pynq1_v6"))))
    )
    rep = PipelineRunReport(
        mode=mode_name,
        chunk_size=chunk_size,
        total_pages=total_pages,
        total_wall_s=round(total_wall_s, 3),
        init_s=round(init_s, 3),
        exec_s=round(exec_s, 3),
        sec_per_page_total=round(total_wall_s / max(total_pages, 1), 3),
        sec_per_page_exec=round(exec_s / max(total_pages, 1), 3),
        peak_vram_mb=peak_mb,
        vlm_busy_s=round(vlm_busy_s, 3),
        vlm_duty_pct=round(duty_pct, 1),
        vlm_cache_ratio=vlm_cache_ratio,
        sidecar_device=sidecar_dev,
        fpga_stats=fpga_stats,
        chunks=[asdict(c) for c in ordered_chunks],
        docs=[asdict(d) for d in doc_summaries],
        peak_host_ram_mb=vram_mon.peak_host_ram_mb,
        avg_cpu_pct=vram_mon.avg_cpu_pct,
    )
    hud.finish(rep)
    return rep


def run_cpm_cpu(
    pdf_paths: list[Path],
    out_root: Path,
    chunk_size: int = 12,
    vlm_cache_ratio: float = 0.50,
    johnson_schedule: bool = True,
) -> PipelineRunReport:
    """Pure CPU-sidecar CPM parallel pipeline baseline (0 FPGA, 0 sidecar GPU VRAM)."""
    return run_cpm_fpga(
        pdf_paths=pdf_paths,
        out_root=out_root,
        chunk_size=chunk_size,
        vlm_cache_ratio=vlm_cache_ratio,
        offload_profile="cpu_parallel",
        johnson_schedule=johnson_schedule,
    )
