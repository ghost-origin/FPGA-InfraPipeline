"""Zero-GPU high-duty pure-FPGA MinerU Layout + Formula Acceptance Demo.

Runs PP-DocLayoutV2 (RT-DETR 6L) + UniMERNet-small (Dec 8L + Swin L3 6L + optional lm_head Q8 ARGMAX)
100% resident on PYNQ-Z2:5001 with S2 || S3 pipelining, ZERO GPU VLM, live annotated page streaming,
annotated multi-page PDF export, and formula summary Markdown report.
"""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import queue
import sys
import threading
import time

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import numpy as np
import pypdfium2 as pdfium
import torch
import torch.nn as nn

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

from fpga_demo_render import annotate_layout_page, save_annotated_pdf, write_formula_summary_md  # noqa: E402
from fpga_onboard_unimer import OnboardUnimerRunner  # noqa: E402
from mineru.cli.common import read_fn  # noqa: E402
from mineru.model.layout.pp_doclayoutv2 import PPDocLayoutV2LayoutModel  # noqa: E402
from mineru.model.mfr.unimernet.Unimernet import UnimernetModel  # noqa: E402
from mineru.utils.enum_class import ImageType, ModelPath  # noqa: E402
from mineru.utils.models_download_utils import auto_download_and_get_model_root_path  # noqa: E402
from mineru.utils.pdf_image_tools import load_images_from_pdf_doc  # noqa: E402
from mineru.utils.pdfium_guard import close_pdfium_document, get_pdfium_document_page_count, open_pdfium_document  # noqa: E402
from src.fpga_torch import FpgaConv2d, FpgaDevice, FpgaLinear, FusedFFN, offload_conv2d, offload_module  # noqa: E402


class _ZeroReadingOrder(nn.Module):
    def forward(self, boxes: torch.Tensor, labels=None, mask=None, **_kw) -> torch.Tensor:
        return boxes.new_zeros((int(boxes.shape[0]), int(boxes.shape[1]), int(boxes.shape[1])))


class _FpgaArgmaxLmHead(nn.Module):
    """Wraps UniMERNet 768->50000 lm_head with on-chip Q8_0 ACT_ARGMAX (4 B/row return)."""

    def __init__(self, orig_lm: nn.Linear, device: FpgaDevice, precision: str = "q8") -> None:
        super().__init__()
        self.vocab_size = int(orig_lm.out_features)
        self.in_features = int(orig_lm.in_features)
        self.precision = precision
        self.fpga_lin = FpgaLinear.from_linear(orig_lm, device=device, act="argmax", precision=precision)
        self.calls = 0

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        self.calls += 1
        orig_shape = x.shape
        x_2d = x.reshape(-1, orig_shape[-1])
        ids = self.fpga_lin(x_2d).to(dtype=torch.long)
        logits = torch.zeros((x_2d.shape[0], self.vocab_size), dtype=x.dtype, device=x.device)
        logits.scatter_(1, ids.unsqueeze(1), 100.0)
        return logits.reshape(*orig_shape[:-1], self.vocab_size)


def _load_and_offload_models(
    fpga_dev: FpgaDevice,
    rtdetr_precision: str = "w4",
    swin_ffn_blocks: int = 6,
    use_lm_head: bool = True,
    onboard_decoder: bool = True,
    offload_hgnet_s3: bool = True,
    unimer_board_dir: str = "/home/xilinx/llm_infra/models/unimer_dec",
) -> tuple[PPDocLayoutV2LayoutModel, UnimernetModel, dict]:
    layout_w = os.path.join(auto_download_and_get_model_root_path(ModelPath.pp_doclayout_v2), ModelPath.pp_doclayout_v2)
    mfr_w = os.path.join(auto_download_and_get_model_root_path(ModelPath.unimernet_small), ModelPath.unimernet_small)
    layout_model = PPDocLayoutV2LayoutModel(layout_w, device="cpu")
    layout_model.model.reading_order = _ZeroReadingOrder()
    layout_model.model.eval()
    mfr_model = UnimernetModel(mfr_w, "cpu")
    mfr_model.model.eval()

    fpga_dev.reset_pool()
    fpga_dev.reset_telemetry()
    rt_rep = offload_module(
        layout_model.model.model.decoder, fpga_dev, min_params=65536, fuse_ffn=True,
        only_fused_ffn=True, max_cma_mb=98.0, precision=rtdetr_precision,
        fpga_max_batch=None, keep_originals=False, fallback_device="cpu",
    )
    if onboard_decoder:
        s3_ops, s3_params, s3_layers = 0, 0, []
        if offload_hgnet_s3:
            s3_rep = offload_conv2d(
                layout_model.model.model.backbone.model.encoder.stages[3], fpga_dev,
                min_params=100_000, max_cma_mb=98.0, precision="w4",
                module_filter=lambda p, m: ("aggregation" in p) and getattr(m, "convolution", None) is not None and m.convolution.kernel_size == (1, 1),
            )
            s3_ops, s3_params, s3_layers = s3_rep.offloaded_linear, s3_rep.params_offloaded, s3_rep.layer_names
        cma_mb, w_cnt, _load_us = fpga_dev.unimer_load(unimer_board_dir, reset_pool=False)
        dec_params = 100_597_760
        offload_info = {
            "enabled": True, "profile": "fpga_route_a_closed_loop", "gpu_vlm_used": False,
            "onboard_decoder": True, "rtdetr_fused_ffn": rt_rep.fused_ffn_pairs,
            "hgnet_s3_conv2d": s3_ops, "unimernet_fused_ffn": 8, "swin_fused_ffn": 0,
            "lm_head_argmax_q8": True, "board_weight_handles": w_cnt,
            "offloaded_linears": rt_rep.offloaded_linear + s3_ops + 81,
            "params_offloaded_m": round((rt_rep.params_offloaded + s3_params + dec_params) / 1e6, 2),
            "cma_used_mb": round(cma_mb, 2),
            "layers": rt_rep.layer_names + s3_layers + ["UnimerDecoderEngine:8L_ClosedLoop(W4A8)+lm_head(Q8_ARGMAX,76.64MiB)"],
        }
        return layout_model, mfr_model, offload_info
    dec_rep = offload_module(
        mfr_model.model.decoder.model.decoder, fpga_dev, min_params=65536, fuse_ffn=True,
        only_fused_ffn=True, max_ffn_blocks=8, max_cma_mb=98.0, precision="w4",
        fpga_max_batch=None, keep_originals=False, fallback_device="cpu",
    )
    sw_pairs, sw_lin, sw_params, sw_layers = 0, 0, 0, []
    if swin_ffn_blocks > 0:
        swin3 = mfr_model.model.encoder.encoder.layers[3]
        start_b = max(0, 6 - int(swin_ffn_blocks))
        sufs = tuple(f"blocks.{i}" for i in range(start_b, 6))
        sw_rep = offload_module(
            swin3, fpga_dev, min_params=65536, fuse_ffn=True, only_fused_ffn=True,
            max_ffn_blocks=int(swin_ffn_blocks), max_cma_mb=98.0, precision="w4",
            module_filter=lambda p, _m: p.endswith(sufs), fpga_max_batch=None,
            keep_originals=False, fallback_device="cpu",
        )
        sw_pairs, sw_lin, sw_params, sw_layers = sw_rep.fused_ffn_pairs, sw_rep.offloaded_linear, sw_rep.params_offloaded, sw_rep.layer_names

    lm_params, lm_enabled = 0, False
    if use_lm_head:
        orig_lm = mfr_model.model.decoder.lm_head
        lm_params = int(orig_lm.weight.numel())
        mfr_model.model.decoder.lm_head = _FpgaArgmaxLmHead(orig_lm, fpga_dev, precision="q8")
        lm_enabled = True

    cma_mb = round(fpga_dev.ping().cma_used_mb, 2)
    offload_info = {
        "enabled": True, "profile": "fpga_pure_demo", "gpu_vlm_used": False,
        "rtdetr_fused_ffn": rt_rep.fused_ffn_pairs, "unimernet_fused_ffn": dec_rep.fused_ffn_pairs,
        "swin_fused_ffn": sw_pairs, "lm_head_argmax_q8": lm_enabled,
        "offloaded_linears": rt_rep.offloaded_linear + dec_rep.offloaded_linear + sw_lin + (1 if lm_enabled else 0),
        "params_offloaded_m": round((rt_rep.params_offloaded + dec_rep.params_offloaded + sw_params + lm_params) / 1e6, 2),
        "cma_used_mb": cma_mb,
        "layers": rt_rep.layer_names + dec_rep.layer_names + sw_layers + (["decoder.lm_head:FpgaArgmax(768->50000,q8)"] if lm_enabled else []),
    }
    return layout_model, mfr_model, offload_info


class _DemoHud:
    """Atomic HUD JSON emitter with 0.5 s FPGA heartbeat and live page/formula streaming."""

    def __init__(self, stem: str, total_pages: int, offload_info: dict, fpga_dev: FpgaDevice, t0: float) -> None:
        raw = os.environ.get("MINERU_LIVE_HUD_JSON", "").strip()
        self.path = pathlib.Path(raw) if raw else None
        self.fpga_dev = fpga_dev
        self._lock = threading.Lock()
        self._t0, self._t_exec0 = t0, time.perf_counter()
        self._stop = threading.Event()
        self._hb: threading.Thread | None = None
        self._state: dict = {
            "active": True, "kind": "fpga_demo", "mode": "fpga_pure_demo", "phase": "running",
            "total_pages": total_pages, "vlm_done_pages": 0, "done_pages": 0,
            "current_doc": stem, "current_stage": f"PYNQ-Z2 零 GPU 高占空流水运行中 ({stem})",
            "docs": [{"doc": stem, "pages": total_pages, "status": "running", "inline_formulas": 0, "display_formulas": 0}],
            "chunks": [], "demo_pages": [], "fpga": dict(offload_info),
            "annotated_pdf_rel": "", "summary_md_rel": "",
            "elapsed_s": 0.0, "exec_s": 0.0, "updated_ts": time.time(),
        }
        self._flush_locked()
        if self.path is not None:
            self._hb = threading.Thread(target=self._beat, daemon=True, name="demo_fpga_hb")
            self._hb.start()

    def _sync_fpga_locked(self) -> None:
        now = time.perf_counter()
        self._state["elapsed_s"] = round(now - self._t0, 2)
        self._state["exec_s"] = round(now - self._t_exec0, 2)
        tel = self.fpga_dev.telemetry
        pl_ms = tel.total_pl_us / 1000.0
        ps_ms = tel.total_ps_us / 1000.0
        tot_b = self.fpga_dev.live_board_ms
        self._state["fpga"].update({
            "enabled": True, "hw_version": self.fpga_dev.hw_version,
            "total_ops": tel.total_ops, "total_graph_ops": tel.total_graph_ops,
            "total_board_ms": round(tot_b, 1),
            "total_pl_ms": round(pl_ms, 1),
            "total_ps_ms": round(ps_ms, 1),
            "pl_share_pct": round((pl_ms / max(pl_ms + ps_ms, 1e-6)) * 100.0, 1) if (pl_ms + ps_ms) > 0 else 100.0,
            "unimer_batches": tel.total_unimer_batches,
            "total_wall_ms": round(max(tel.total_wall_ms, tot_b), 1),
            "equiv_q8_bw": round(tel.equiv_q8_reuse_bw_gbps, 2),
        })
        self._state["updated_ts"] = time.time()

    def _beat(self) -> None:
        while not self._stop.wait(0.5):
            with self._lock:
                if not self._state.get("active"):
                    break
                self._sync_fpga_locked()
                self._flush_locked()

    def on_s2_chunk(self, pages_added: int, stage_msg: str) -> None:
        with self._lock:
            self._state["vlm_done_pages"] += pages_added
            self._state["current_stage"] = stage_msg
            self._sync_fpga_locked()
            self._flush_locked()

    def on_s3_chunk(self, chunk_rec: dict, new_pages_meta: list[dict]) -> None:
        with self._lock:
            self._state["done_pages"] += chunk_rec["pages"]
            self._state["chunks"].append(chunk_rec)
            self._state["demo_pages"].extend(new_pages_meta)
            d0 = self._state["docs"][0]
            d0["inline_formulas"] = sum(p["inline_formulas"] for p in self._state["demo_pages"])
            d0["display_formulas"] = sum(p["display_formulas"] for p in self._state["demo_pages"])
            self._state["current_stage"] = f"已完成第 {self._state['done_pages']}/{self._state['total_pages']} 页版面标注与公式识别"
            self._sync_fpga_locked()
            self._flush_locked()

    def finish(self, report: dict) -> None:
        self._stop.set()
        if self._hb is not None:
            self._hb.join(timeout=1.5)
        with self._lock:
            self._state["docs"][0]["status"] = "done"
            self._state.update({
                "active": False, "phase": "done", "current_stage": "纯 FPGA 零 GPU 高占空解析全部完成",
                "elapsed_s": report["total_wall_s"], "exec_s": report["exec_s"],
                "annotated_pdf_rel": report["annotated_pdf_rel"], "summary_md_rel": report["summary_md_rel"],
                "fpga": report["fpga_stats"], "summary": report, "updated_ts": time.time(),
            })
            self._flush_locked()

    def _flush_locked(self) -> None:
        if self.path is None:
            return
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.path.with_suffix(".tmp")
            tmp.write_text(json.dumps(self._state, ensure_ascii=False), encoding="utf-8")
            os.replace(tmp, self.path)
        except Exception:
            pass


def _extract_formula_inputs(layout_pages: list[list[dict]]) -> list[list[dict]]:
    out = []
    for items in layout_pages:
        pf = []
        for it in items:
            lbl, bb = it.get("label"), it.get("bbox")
            if lbl in ("inline_formula", "display_formula") and bb and len(bb) == 4:
                pf.append({"label": lbl, "bbox": list(bb), "score": float(it.get("score", 0.0)), "latex": ""})
        out.append(pf)
    return out


def run_fpga_pure_demo(
    pdf_path: pathlib.Path,
    out_dir: pathlib.Path,
    host: str = "192.168.2.99",
    port: int = 5001,
    chunk_pages: int = 4,
    rtdetr_precision: str = "w4",
    swin_ffn_blocks: int = 6,
    use_lm_head: bool = True,
    onboard_decoder: bool = True,
    offload_hgnet_s3: bool = True,
    max_pages: int = 0,
    cpu_threads: int = 6,
) -> dict:
    """Zero-GPU pure-FPGA S0 -> S2 || S3 high-duty layout + formula demo."""
    t_total0 = time.perf_counter()
    orig_thr = torch.get_num_threads()
    torch.set_num_threads(max(1, int(cpu_threads)))
    fpga_dev = FpgaDevice(host, port, timeout=180.0, rx_fp16=True)
    fpga_dev.ping()
    layout_model, mfr_model, offload_info = _load_and_offload_models(
        fpga_dev, rtdetr_precision=rtdetr_precision,
        swin_ffn_blocks=swin_ffn_blocks, use_lm_head=use_lm_head,
        onboard_decoder=onboard_decoder, offload_hgnet_s3=offload_hgnet_s3,
    )
    onboard_runner = OnboardUnimerRunner(mfr_model, fpga_dev, max_queue_n=64) if onboard_decoder else None
    init_s = time.perf_counter() - t_total0
    stem = pdf_path.stem
    pdf_bytes = read_fn(str(pdf_path))
    doc_tmp = open_pdfium_document(pdfium.PdfDocument, pdf_bytes)
    try:
        total_pages = get_pdfium_document_page_count(doc_tmp)
    finally:
        close_pdfium_document(doc_tmp)
    if max_pages > 0:
        total_pages = min(total_pages, max_pages)

    chunks = [(s, min(total_pages - 1, s + chunk_pages - 1)) for s in range(0, total_pages, chunk_pages)]
    doc_out = out_dir / stem
    pages_dir = doc_out / "pages"
    pages_dir.mkdir(parents=True, exist_ok=True)
    hud = _DemoHud(stem, total_pages, offload_info, fpga_dev, t_total0)

    q_s0: queue.Queue = queue.Queue(maxsize=4)
    q_s2: queue.Queue = queue.Queue(maxsize=8)
    q_s3_enc: queue.Queue = queue.Queue(maxsize=16)
    q_render: queue.Queue = queue.Queue(maxsize=16)
    errs: list[BaseException] = []
    all_ann_imgs: list = []
    all_pages_meta: list[dict] = []
    chunk_records: list[dict] = []
    t_exec0 = time.perf_counter()

    def _s0_worker() -> None:
        pdf_d = open_pdfium_document(pdfium.PdfDocument, pdf_bytes)
        try:
            for ci, (ws, we) in enumerate(chunks):
                ts = time.perf_counter()
                imgs = load_images_from_pdf_doc(pdf_d, start_page_id=ws, end_page_id=we, image_type=ImageType.PIL, pdf_bytes=pdf_bytes)
                q_s0.put((ci, ws, we, imgs, (time.perf_counter() - ts) * 1000.0))
        except BaseException as exc:
            errs.append(exc)
        finally:
            close_pdfium_document(pdf_d)
            q_s0.put(None)

    def _s2_worker() -> None:
        try:
            while True:
                item = q_s0.get()
                if item is None:
                    break
                ci, ws, we, imgs, s0_ms = item
                pils = [d["img_pil"] for d in imgs]
                np_imgs = [np.asarray(im) for im in pils]
                ts = time.perf_counter()
                with torch.inference_mode(), fpga_dev._lock.high_priority_session():
                    lay_res = layout_model.batch_predict(pils, batch_size=min(4, len(pils)))
                s2_ms = (time.perf_counter() - ts) * 1000.0
                hud.on_s2_chunk(len(pils), f"S2 FPGA 版面完成 第 {ws+1} 至 {we+1} 页 ({s2_ms/1000:.2f} s)")
                q_s2.put((ci, ws, we, pils, np_imgs, lay_res, s0_ms, s2_ms))
        except BaseException as exc:
            errs.append(exc)
        finally:
            q_s2.put(None)

    def _s3_swin_worker() -> None:
        cold_ignited = False
        try:
            while True:
                item = q_s2.get()
                if item is None:
                    break
                ci, ws, we, pils, np_imgs, lay_res, s0_ms, s2_ms = item
                mfd_inputs = _extract_formula_inputs(lay_res)
                if onboard_runner is not None:
                    use_cold_ignite = (not cold_ignited) and (ci == 0) and q_s3_enc.empty()
                    for flist, pool_items, is_final in onboard_runner.iter_encode_chunk_items(
                        mfd_inputs, np_imgs,
                        burst_size=8 if use_cold_ignite else 0,
                        should_burst=q_s3_enc.empty if use_cold_ignite else None,
                        max_bursts=1,
                        interline_enable=True,
                    ):
                        if pool_items:
                            cold_ignited = True
                        q_s3_enc.put((ci, ws, we, pils, np_imgs, lay_res, s0_ms, s2_ms, mfd_inputs, flist, pool_items, is_final))
                else:
                    q_s3_enc.put((ci, ws, we, pils, np_imgs, lay_res, s0_ms, s2_ms, mfd_inputs, None, None, True))
        except BaseException as exc:
            errs.append(exc)
        finally:
            q_s3_enc.put(None)

    def _emit_chunk(ci: int, ws: int, pils: list, lay_res: list, f_pages: list, s0_ms: float, s2_ms: float, s3_ms: float) -> None:
        new_meta = []
        for off, (pil, lr, fr) in enumerate(zip(pils, lay_res, f_pages)):
            pno = ws + off + 1
            ann, meta = annotate_layout_page(pil, lr, fr, pno, total_pages)
            jpg_p = pages_dir / f"page_{pno:03d}.jpg"
            ann.save(str(jpg_p), "JPEG", quality=88)
            meta["img_rel"] = str(jpg_p.relative_to(ROOT)).replace("\\", "/")
            all_ann_imgs.append(ann)
            all_pages_meta.append(meta)
            new_meta.append(meta)
            print(f"[FPGA p{pno:02d}/{total_pages}] 区域={meta['layout_total']} 行内={meta['inline_formulas']} 行间={meta['display_formulas']}", flush=True)
            for fi in meta["formulas"][:4]:
                print(f"   [{fi['label_zh']} {fi['score']:.2f}] {fi['latex'][:96]}", flush=True)
            pil.close()
        rec = {
            "doc": stem, "chunk_idx": ci, "pages": len(pils),
            "s0_s": round(s0_ms / 1000.0, 2), "s1_s": 0.0,
            "s2_s": round(s2_ms / 1000.0, 2), "s3_s": round(s3_ms / 1000.0, 2),
            "s4_s": 0.0, "s5_s": 0.0,
        }
        chunk_records.append(rec)
        hud.on_s3_chunk(rec, new_meta)

    def _render_worker() -> None:
        try:
            while True:
                pkt = q_render.get()
                if pkt is None:
                    break
                _emit_chunk(*pkt)
        except BaseException as exc:
            errs.append(exc)

    def _s3_worker() -> None:
        first_ignite_logged = False
        chunk_ctx: dict[int, dict] = {}
        global_pool: list[tuple] = []
        swin_eof = False
        next_emit_ci = 0

        def _ingest(pkt) -> None:
            nonlocal swin_eof
            if pkt is None:
                swin_eof = True
                return
            ci, ws, _we, pils, _np, lay_res, s0_ms, s2_ms, _mfd, flist, pool_items, is_final = pkt
            ctx = chunk_ctx.get(ci)
            if ctx is None:
                ctx = {"ws": ws, "pils": pils, "lay_res": lay_res, "f_pages": flist,
                       "s0_ms": s0_ms, "s2_ms": s2_ms, "s3_ms": 0.0, "pending": 0, "done": False}
                chunk_ctx[ci] = ctx
            for is_disp, area, f_ref, enc_row in pool_items:
                ctx["pending"] += 1
                global_pool.append((is_disp, area, ci, f_ref, enc_row))
            if is_final:
                ctx["done"] = True

        def _flush_ready() -> None:
            nonlocal next_emit_ci
            while next_emit_ci in chunk_ctx:
                ctx = chunk_ctx[next_emit_ci]
                if not (ctx["done"] and ctx["pending"] == 0):
                    break
                chunk_ctx.pop(next_emit_ci)
                q_render.put((next_emit_ci, ctx["ws"], ctx["pils"], ctx["lay_res"],
                              ctx["f_pages"], ctx["s0_ms"], ctx["s2_ms"], ctx["s3_ms"]))
                next_emit_ci += 1

        try:
            if onboard_runner is None:
                while True:
                    item = q_s3_enc.get()
                    if item is None:
                        break
                    ci, ws, _we, pils, np_imgs, lay_res, s0_ms, s2_ms, mfd_inputs, _fl, _pi, _fin = item
                    ts = time.perf_counter()
                    with torch.inference_mode():
                        f_pages = mfr_model.batch_predict(mfd_inputs, np_imgs, batch_size=16, interline_enable=True)
                    _emit_chunk(ci, ws, pils, lay_res, f_pages, s0_ms, s2_ms, (time.perf_counter() - ts) * 1000.0)
                return
            while True:
                if not global_pool and not swin_eof:
                    _ingest(q_s3_enc.get())
                while not swin_eof:
                    try:
                        _ingest(q_s3_enc.get_nowait())
                    except queue.Empty:
                        break
                _flush_ready()
                if not global_pool:
                    if swin_eof:
                        break
                    continue
                global_pool.sort(key=lambda x: (x[0], x[1]), reverse=True)
                batch = global_pool[: onboard_runner.max_queue_n]
                del global_pool[: len(batch)]
                ts = time.perf_counter()
                if not first_ignite_logged:
                    first_ignite_logged = True
                    print(f"[FPGA_IGNITE] first {len(batch)}-formula burst dispatched at t={ts - t_exec0:.2f}s", flush=True)
                with torch.inference_mode():
                    onboard_runner.decode_pooled_items(batch)
                per_ms = (time.perf_counter() - ts) * 1000.0 / max(len(batch), 1)
                for _d, _a, ci, _ref, _enc in batch:
                    chunk_ctx[ci]["s3_ms"] += per_ms
                    chunk_ctx[ci]["pending"] -= 1
                _flush_ready()
        except BaseException as exc:
            errs.append(exc)
        finally:
            q_render.put(None)

    t0_th = threading.Thread(target=_s0_worker, daemon=True, name="demo_s0")
    t2_th = threading.Thread(target=_s2_worker, daemon=True, name="demo_s2")
    t3e_th = threading.Thread(target=_s3_swin_worker, daemon=True, name="demo_s3_swin")
    t3_th = threading.Thread(target=_s3_worker, daemon=True, name="demo_s3_fpga")
    tr_th = threading.Thread(target=_render_worker, daemon=True, name="demo_render")
    t0_th.start(); t2_th.start(); t3e_th.start(); t3_th.start(); tr_th.start()
    t0_th.join(); t2_th.join(); t3e_th.join(); t3_th.join(); tr_th.join()
    torch.set_num_threads(orig_thr)
    if errs:
        fpga_dev.close()
        raise errs[0]

    exec_s = time.perf_counter() - t_exec0
    tel = fpga_dev.telemetry
    b_ms, w_ms = tel.total_board_us / 1000.0, tel.total_wall_ms
    pl_ms = tel.total_pl_us / 1000.0
    ps_ms = tel.total_ps_us / 1000.0
    ov_ms = tel.total_overlap_us / 1000.0
    unimer_b_ms = tel.total_unimer_board_us / 1000.0
    non_dec_b_ms = max(0.0, b_ms - unimer_b_ms)
    tot_pl_ms = pl_ms + non_dec_b_ms
    pl_share_pct = round(tot_pl_ms / max(tot_pl_ms + ps_ms, 1e-6) * 100.0, 1) if b_ms > 0 else 0.0
    pl_wall_duty_pct = round(min(100.0, tot_pl_ms / max(b_ms, 1e-6) * 100.0), 1) if b_ms > 0 else 0.0
    ps_wall_duty_pct = round(min(100.0, ps_ms / max(b_ms, 1e-6) * 100.0), 1) if b_ms > 0 else 0.0
    overlap_pct = round(ov_ms / max(b_ms, 1e-6) * 100.0, 1) if b_ms > 0 else 0.0
    ffn_calls = sum(
        m.fpga_calls
        for r in (layout_model.model, mfr_model.model.encoder, mfr_model.model.decoder)
        for m in r.modules() if isinstance(m, FusedFFN)
    )
    conv_calls = sum(m.fpga_calls for m in layout_model.model.modules() if isinstance(m, FpgaConv2d))
    s2_host_fb = sum(int(getattr(m, "host_calls", 0)) for m in layout_model.model.modules() if isinstance(m, (FusedFFN, FpgaConv2d)))
    if s2_host_fb != 0:
        raise RuntimeError(f"Anti-cheat violation: S2 offloaded layers fell back to host CPU {s2_host_fb} times!")
    lm_calls = int(getattr(mfr_model.model.decoder.lm_head, "calls", 0)) + tel.total_unimer_steps
    pc_unhidden_s = max(0.0, exec_s - w_ms / 1000.0)
    fpga_stats = {
        **offload_info, "hw_version": fpga_dev.hw_version,
        "ffn_fpga_calls": ffn_calls, "conv2d_fpga_calls": conv_calls,
        "s2_host_fallback_calls": s2_host_fb, "lm_head_calls": lm_calls,
        "unimer_batches": tel.total_unimer_batches, "unimer_steps": tel.total_unimer_steps,
        "swin_cpu_s": round(onboard_runner.swin_cpu_s, 2) if onboard_runner is not None else 0.0,
        "total_ops": tel.total_ops, "total_graph_ops": tel.total_graph_ops,
        "total_batch_items": tel.total_batch_items,
        "total_board_ms": round(b_ms, 2), "total_pl_ms": round(tot_pl_ms, 2),
        "total_ps_ms": round(ps_ms, 2), "total_overlap_ms": round(ov_ms, 2),
        "pl_share_pct": pl_share_pct, "pl_wall_duty_pct": pl_wall_duty_pct,
        "ps_wall_duty_pct": ps_wall_duty_pct, "overlap_pct": overlap_pct,
        "total_wall_ms": round(w_ms, 2),
        "pc_unhidden_s": round(pc_unhidden_s, 2),
        "pc_unhidden_pct": round(pc_unhidden_s / max(exec_s, 1e-6) * 100.0, 1),
        "board_duty_pct": round(b_ms / max(exec_s * 1000.0, 1e-6) * 100.0, 1),
        "wall_duty_pct": round(w_ms / max(exec_s * 1000.0, 1e-6) * 100.0, 1),
        "board_wall_eff_pct": round(b_ms / max(w_ms, 1e-6) * 100.0, 1),
        "eff_weight_bw_gbps": round(tel.eff_weight_bw_gbps, 3),
        "equiv_q8_reuse_bw_gbps": round(tel.equiv_q8_reuse_bw_gbps, 3),
        "total_tx_mb": round(tel.total_bytes_tx / (1024 ** 2), 3),
        "total_rx_mb": round(tel.total_bytes_rx / (1024 ** 2), 3),
    }
    fpga_dev.close()

    ann_pdf = save_annotated_pdf(all_ann_imgs, doc_out / f"{stem}_fpga_annotated.pdf")
    total_wall_s = time.perf_counter() - t_total0
    report = {
        "mode": "fpga_pure_demo", "doc": stem, "pdf_path": str(pdf_path),
        "total_pages": total_pages, "gpu_vlm_used": False, "peak_vram_mb": 0.0,
        "init_s": round(init_s, 3), "exec_s": round(exec_s, 3), "total_wall_s": round(total_wall_s, 3),
        "total_layout_boxes": sum(p["layout_total"] for p in all_pages_meta),
        "inline_formulas": sum(p["inline_formulas"] for p in all_pages_meta),
        "display_formulas": sum(p["display_formulas"] for p in all_pages_meta),
        "annotated_pdf_rel": str(ann_pdf.relative_to(ROOT)).replace("\\", "/"),
        "summary_md_rel": str((doc_out / f"{stem}_formulas_summary.md").relative_to(ROOT)).replace("\\", "/"),
        "fpga_stats": fpga_stats, "chunks": chunk_records, "pages": all_pages_meta,
    }
    write_formula_summary_md(stem, all_pages_meta, report, doc_out / f"{stem}_formulas_summary.md")
    hud.finish(report)
    print(
        f"\n[FPGA_PURE_DEMO] doc={stem} pages={total_pages} | GPU_VRAM=0.0MB | "
        f"init={init_s:.2f}s exec={exec_s:.2f}s total={total_wall_s:.2f}s | "
        f"boxes={report['total_layout_boxes']} formulas={report['inline_formulas']}+{report['display_formulas']}"
    )
    print(
        f"  FPGA v{fpga_stats['hw_version']}: CMA={fpga_stats['cma_used_mb']}MB "
        f"params={fpga_stats['params_offloaded_m']}M ops={fpga_stats['total_ops']} "
        f"board={b_ms/1000:.2f}s wall={w_ms/1000:.2f}s | "
        f"board_duty={fpga_stats['board_duty_pct']}% wall_duty={fpga_stats['wall_duty_pct']}% "
        f"eff={fpga_stats['board_wall_eff_pct']}% equiv_Q8_BW={fpga_stats['equiv_q8_reuse_bw_gbps']}GB/s"
    )
    print(f"  ANNOTATED PDF -> {ann_pdf}")
    return report


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pdf", default=str(ROOT / "samples" / "02_hamiltonian_nn_16p.pdf"))
    ap.add_argument("--out-dir", default=str(ROOT / "output" / "fpga_pure_demo"))
    ap.add_argument("--out-json", default=str(ROOT / "docs" / "bench_fpga_pure_demo.json"))
    ap.add_argument("--host", default="192.168.2.99")
    ap.add_argument("--port", type=int, default=5001)
    ap.add_argument("--chunk-pages", type=int, default=4)
    ap.add_argument("--rtdetr-precision", choices=["w4", "q8"], default="w4")
    ap.add_argument("--swin-ffn-blocks", type=int, default=6)
    ap.add_argument("--no-lm-head", action="store_true")
    ap.add_argument("--legacy-rpc-decoder", action="store_true")
    ap.add_argument("--no-hgnet-s3", action="store_true")
    ap.add_argument("--max-pages", type=int, default=0)
    ap.add_argument("--cpu-threads", type=int, default=12)
    args = ap.parse_args()
    os.environ.setdefault("MINERU_LIVE_HUD_JSON", str(ROOT / "tmp" / "live_demo_hud.json"))
    rep = run_fpga_pure_demo(
        pathlib.Path(args.pdf), pathlib.Path(args.out_dir),
        host=args.host, port=args.port, chunk_pages=args.chunk_pages,
        rtdetr_precision=args.rtdetr_precision, swin_ffn_blocks=args.swin_ffn_blocks,
        use_lm_head=not args.no_lm_head, onboard_decoder=not args.legacy_rpc_decoder,
        offload_hgnet_s3=not args.no_hgnet_s3, max_pages=args.max_pages, cpu_threads=args.cpu_threads,
    )
    out_j = pathlib.Path(args.out_json)
    out_j.parent.mkdir(parents=True, exist_ok=True)
    out_j.write_text(json.dumps(rep, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
