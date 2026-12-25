"""Overlapped CPU-Swin -> PYNQ-Z2 closed-loop 8L UnimerMBartDecoder B=4 pipeline."""

from __future__ import annotations

import queue
import threading
import time

import numpy as np
import torch

from mineru.model.mfr.unimernet.Unimernet import UnimernetModel
from mineru.model.mfr.unimernet.unimernet_hf.modeling_unimernet import latex_rm_whitespace
from src.fpga_torch import FpgaDevice


class OnboardUnimerRunner:
    """Runs Swin encoder on PC CPU overlapped with closed-loop 8L PL decoding on PYNQ-Z2."""

    def __init__(self, mfr_model: UnimernetModel, fpga_dev: FpgaDevice, max_steps: int = 256) -> None:
        self.mfr_model = mfr_model
        self.model = mfr_model.model
        self.fpga_dev = fpga_dev
        self.max_steps = int(max_steps)
        self.swin_cpu_s = 0.0
        self.decode_wall_s = 0.0
        self.batches_run = 0

    def _decode_tokens(self, seqs: list[list[int]]) -> list[str]:
        out: list[str] = []
        for s in seqs:
            arr = np.asarray([s], dtype=np.int64)
            out.append(latex_rm_whitespace(self.model.tokenizer.token2str(arr)[0]))
        return out

    def batch_predict(self, images_mfd_res: list, images: list, interline_enable: bool = True) -> list:
        images_formula_list, backfill_list, image_info = [], [], []
        for mfd_res, image in zip(images_mfd_res, images):
            formula_list, crop_targets = self.mfr_model._build_formula_items(
                mfd_res, image, interline_enable=interline_enable
            )
            for formula_item, (xmin, ymin, xmax, ymax) in crop_targets:
                crop = image[ymin:ymax, xmin:xmax]
                image_info.append(((xmax - xmin) * (ymax - ymin), len(backfill_list), crop))
                backfill_list.append(formula_item)
            images_formula_list.append(formula_list)
        if not image_info:
            return images_formula_list
        image_info.sort(key=lambda x: x[0])
        sorted_idx = [x[1] for x in image_info]
        sorted_crops = [x[2] for x in image_info]
        n_total = len(sorted_crops)
        q_enc: queue.Queue = queue.Queue(maxsize=3)
        errs: list[BaseException] = []

        def _swin_worker() -> None:
            try:
                for b0 in range(0, n_total, 4):
                    batch_crops = sorted_crops[b0 : b0 + 4]
                    ts = time.perf_counter()
                    imgs = torch.stack([self.model.transform(c) for c in batch_crops], dim=0)
                    if imgs.shape[1] == 1:
                        imgs = imgs.repeat(1, 3, 1, 1)
                    with torch.inference_mode():
                        enc_hs = self.model.encoder(pixel_values=imgs).last_hidden_state
                    self.swin_cpu_s += time.perf_counter() - ts
                    q_enc.put((b0, enc_hs))
            except BaseException as exc:
                errs.append(exc)
            finally:
                q_enc.put(None)

        th = threading.Thread(target=_swin_worker, daemon=True, name="swin_enc_prefill")
        th.start()
        sorted_latex = [""] * n_total
        while True:
            item = q_enc.get()
            if item is None:
                break
            b0, enc_hs = item
            td = time.perf_counter()
            seqs, _st = self.fpga_dev.unimer_decode_b4(
                enc_hs, max_steps=self.max_steps, use_fpga=True, in_fp16=True
            )
            self.decode_wall_s += time.perf_counter() - td
            self.batches_run += 1
            for off, txt in enumerate(self._decode_tokens(seqs)):
                sorted_latex[b0 + off] = txt
        th.join()
        if errs:
            raise errs[0]
        for new_i, txt in enumerate(sorted_latex):
            backfill_list[sorted_idx[new_i]]["latex"] = txt
        return images_formula_list
