"""Gate 2 on-board UniMERNet decoder alignment + Same-Chip Zynq-7020 PL vs ARM NEON benchmark."""

from __future__ import annotations

import json
import os
import pathlib
import sys
import time

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import numpy as np
import pypdfium2 as pdfium
import torch

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from mineru.cli.common import read_fn  # noqa: E402
from mineru.model.layout.pp_doclayoutv2 import PPDocLayoutV2LayoutModel  # noqa: E402
from mineru.model.mfr.unimernet.Unimernet import UnimernetModel  # noqa: E402
from mineru.model.mfr.unimernet.unimernet_hf.modeling_unimernet import latex_rm_whitespace  # noqa: E402
from mineru.utils.enum_class import ImageType, ModelPath  # noqa: E402
from mineru.utils.models_download_utils import auto_download_and_get_model_root_path  # noqa: E402
from mineru.utils.pdf_image_tools import load_images_from_pdf_doc  # noqa: E402
from mineru.utils.pdfium_guard import close_pdfium_document, open_pdfium_document  # noqa: E402
from src.fpga_torch import FpgaDevice  # noqa: E402


def _decode_seqs(model, seqs: list[list[int]]) -> list[str]:
    out = []
    for s in seqs:
        arr = np.asarray([s], dtype=np.int64)
        out.append(latex_rm_whitespace(model.tokenizer.token2str(arr)[0]))
    return out


def _collect_crops(pdf_path: pathlib.Path, n_disp: int = 4, n_inl: int = 4) -> list[np.ndarray]:
    layout_w = os.path.join(auto_download_and_get_model_root_path(ModelPath.pp_doclayout_v2), ModelPath.pp_doclayout_v2)
    lay = PPDocLayoutV2LayoutModel(layout_w, device="cpu")
    pdf_bytes = read_fn(str(pdf_path))
    doc = open_pdfium_document(pdfium.PdfDocument, pdf_bytes)
    try:
        imgs = load_images_from_pdf_doc(doc, start_page_id=0, end_page_id=5, image_type=ImageType.PIL, pdf_bytes=pdf_bytes)
    finally:
        close_pdfium_document(doc)
    np_imgs = [np.asarray(d["img_pil"]).copy() for d in imgs]
    with torch.inference_mode():
        res = lay.batch_predict(np_imgs, batch_size=4)
    disp, inl = [], []
    for im, items in zip(np_imgs, res):
        h, w = im.shape[:2]
        for it in items:
            lbl, bb = it.get("label"), it.get("bbox")
            if not bb or lbl not in ("display_formula", "inline_formula"):
                continue
            x0, y0, x1, y1 = max(0, int(bb[0])), max(0, int(bb[1])), min(w, int(bb[2])), min(h, int(bb[3]))
            if x1 <= x0 or y1 <= y0:
                continue
            if lbl == "display_formula" and len(disp) < n_disp:
                disp.append(im[y0:y1, x0:x1])
            elif lbl == "inline_formula" and len(inl) < n_inl:
                inl.append(im[y0:y1, x0:x1])
    return disp + inl


def main() -> None:
    torch.set_num_threads(6)
    crops = _collect_crops(ROOT / "samples" / "02_hamiltonian_nn_16p.pdf", n_disp=4, n_inl=4)
    mw = os.path.join(auto_download_and_get_model_root_path(ModelPath.unimernet_small), ModelPath.unimernet_small)
    mfr = UnimernetModel(mw, "cpu")
    m = mfr.model
    imgs = torch.stack([m.transform(c) for c in crops], dim=0)
    if imgs.shape[1] == 1:
        imgs = imgs.repeat(1, 3, 1, 1)

    with torch.inference_mode():
        t0 = time.perf_counter()
        enc_hs = m.encoder(pixel_values=imgs).last_hidden_state
        swin_ms = (time.perf_counter() - t0) * 1000.0
        ref_str = m.generate({"image": imgs}, batch_size=len(crops))["fixed_str"]

    dev = FpgaDevice("192.168.2.99", 5001, timeout=300.0, rx_fp16=True)
    cma_mb, w_cnt, load_us = dev.unimer_load("/home/xilinx/llm_infra/models/unimer_dec", reset_pool=True)
    print(f"[LOAD] CMA={cma_mb:.2f} MiB weights={w_cnt} load={load_us/1000:.1f} ms")

    fpga_str, fpga_batches = [], []
    for b0 in range(0, len(crops), 4):
        seqs, st = dev.unimer_decode_b4(enc_hs[b0 : b0 + 4], max_steps=256, use_fpga=True, in_fp16=True)
        fpga_str.extend(_decode_seqs(m, seqs))
        fpga_batches.append(st)
        ps_sh = st["pl_us"] / max(st["total_us"], 1) * 100.0
        print(f"  [PL batch {b0//4}] total={st['total_us']/1000:.1f}ms pl={st['pl_us']/1000:.1f}ms ({ps_sh:.1f}%) ps={st['ps_us']/1000:.1f}ms steps={st['steps']} tx={st['tx_bytes']/1024:.1f}KB rx={st['rx_bytes']}B", flush=True)

    exact = 0
    for i, (r, p) in enumerate(zip(ref_str, fpga_str)):
        eq = r == p
        exact += int(eq)
        print(f"  [{i}] {'EXACT' if eq else 'DIFF '} REF={r[:85]} | FPGA={p[:85]}", flush=True)

    # Also test 8-formula Continuous Batching + Dual-Slot 2x4 Ping-Pong in ONE head+tail call!
    cb_seqs, cb_st = dev.unimer_decode_b4(enc_hs[0:8], max_steps=256, use_fpga=True, in_fp16=True)
    cb_str = _decode_seqs(m, cb_seqs)
    cb_exact = sum(1 for r, p in zip(ref_str, cb_str) if r == p)
    cb_match_b4 = sum(1 for a, b in zip(fpga_str, cb_str) if a == b)
    print(
        f"  [CB-PINGPONG 8-in-1] total={cb_st['total_us']/1000:.1f}ms pl={cb_st['pl_us']/1000:.1f}ms "
        f"ps={cb_st['ps_us']/1000:.1f}ms overlap={cb_st['overlap_us']/1000:.1f}ms steps={cb_st['steps']} "
        f"exact_ref={cb_exact}/8 bit_match_b4={cb_match_b4}/8",
        flush=True,
    )

    pl_fix_seqs, pl_fix_st = dev.unimer_decode_b4(enc_hs[0:4], max_steps=20, use_fpga=True, in_fp16=True)
    arm_fix_seqs, arm_fix_st = dev.unimer_decode_b4(enc_hs[0:4], max_steps=20, use_fpga=False, in_fp16=True)
    arm_inl_seqs, arm_inl_st = dev.unimer_decode_b4(enc_hs[4:8], max_steps=64, use_fpga=False, in_fp16=True)
    speedup_disp = arm_fix_st["total_us"] / max(pl_fix_st["total_us"], 1)
    speedup_inl = arm_inl_st["total_us"] / max(fpga_batches[1]["total_us"], 1)
    pl_share = cb_st["pl_us"] / max(cb_st["pl_us"] + cb_st["ps_us"], 1) * 100.0
    pl_wall_duty = min(100.0, cb_st["pl_us"] / max(cb_st["total_us"], 1) * 100.0)
    print(
        f"\n[SAME-CHIP B=4 DISP 20-step] PL={pl_fix_st['total_us']/1000:.1f} ms vs ARM_NEON_CACHED={arm_fix_st['total_us']/1000:.1f} ms -> SPEEDUP={speedup_disp:.2f}x\n"
        f"[SAME-CHIP B=4 INL  full   ] PL={fpga_batches[1]['total_us']/1000:.1f} ms vs ARM_NEON_CACHED={arm_inl_st['total_us']/1000:.1f} ms -> SPEEDUP={speedup_inl:.2f}x"
    )
    rep = {
        "cma_used_mb": round(cma_mb, 2), "weight_count": w_cnt, "load_ms": round(load_us / 1000.0, 2),
        "swin_cpu_ms_8crops": round(swin_ms, 2), "exact_match": exact, "cb_exact_match": cb_exact,
        "cb_bit_match_b4": cb_match_b4, "total_formulas": len(crops),
        "pl_batches": fpga_batches, "pl_cb_8in1": cb_st, "pl_disp_20step": pl_fix_st,
        "arm_cached_neon_disp_20step": arm_fix_st, "arm_cached_neon_inl_full": arm_inl_st,
        "same_chip_speedup_disp20": round(speedup_disp, 2), "same_chip_speedup_inl": round(speedup_inl, 2),
        "pl_time_share_pct": round(pl_share, 2), "pl_wall_duty_pct": round(pl_wall_duty, 2),
        "samples": [{"ref": r, "fpga": p, "cb": c, "exact": r == p} for r, p, c in zip(ref_str, fpga_str, cb_str)],
        "arm_inl_matches_fpga": [_decode_seqs(m, arm_inl_seqs)[i] == fpga_str[4 + i] for i in range(4)],
    }
    out_p = ROOT / "docs" / "bench_unimer_pl_vs_arm.json"
    out_p.write_text(json.dumps(rep, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[SAVED] {out_p}")
    dev.close()


if __name__ == "__main__":
    main()
