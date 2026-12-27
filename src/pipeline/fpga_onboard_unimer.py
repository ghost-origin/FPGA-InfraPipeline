"""Decoupled CPU-Swin -> PYNQ-Z2 Continuous-Batching 8L UnimerMBartDecoder pipeline."""

from __future__ import annotations

import time

import numpy as np
import torch

from mineru.model.mfr.unimernet.Unimernet import UnimernetModel
from mineru.model.mfr.unimernet.unimernet_hf.modeling_unimernet import latex_rm_whitespace
from src.fpga_torch import FpgaDevice


class OnboardUnimerRunner:
    """Graham LPT Continuous-Batching runner with decoupled Swin encode & FPGA decode."""

    def __init__(
        self,
        mfr_model: UnimernetModel,
        fpga_dev: FpgaDevice,
        max_steps: int = 256,
        max_queue_n: int = 64,
    ) -> None:
        self.mfr_model = mfr_model
        self.model = mfr_model.model
        self.fpga_dev = fpga_dev
        self.max_steps = int(max_steps)
        self.max_queue_n = max(4, min(64, int(max_queue_n)))
        self.swin_cpu_s = 0.0
        self.decode_wall_s = 0.0
        self.batches_run = 0

    def _decode_tokens(self, seqs: list[list[int]]) -> list[str]:
        out: list[str] = []
        for s in seqs:
            arr = np.asarray([s], dtype=np.int64)
            out.append(latex_rm_whitespace(self.model.tokenizer.token2str(arr)[0]))
        return out

    def _encode_crops(self, crops: list) -> torch.Tensor:
        enc_parts: list[torch.Tensor] = []
        ts = time.perf_counter()
        with torch.inference_mode():
            for b0 in range(0, len(crops), 8):
                imgs = torch.stack([self.model.transform(c) for c in crops[b0 : b0 + 8]], dim=0)
                if imgs.shape[1] == 1:
                    imgs = imgs.repeat(1, 3, 1, 1)
                enc_parts.append(self.model.encoder(pixel_values=imgs).last_hidden_state.to(torch.float16))
        self.swin_cpu_s += time.perf_counter() - ts
        return torch.cat(enc_parts, dim=0)

    def iter_encode_chunk_swin(
        self,
        images_mfd_res: list,
        images: list,
        burst_size: int = 8,
        should_burst=None,
        max_bursts: int = 1,
        interline_enable: bool = True,
    ):
        """Graham LPT descending sort; emit at most max_bursts cold-start slices, then full steady pool."""
        images_formula_list, backfill_list, image_info = [], [], []
        for mfd_res, image in zip(images_mfd_res, images):
            formula_list, crop_targets = self.mfr_model._build_formula_items(
                mfd_res, image, interline_enable=interline_enable
            )
            for formula_item, (xmin, ymin, xmax, ymax) in crop_targets:
                crop = image[ymin:ymax, xmin:xmax]
                is_disp = 1 if formula_item.get("label") == "display_formula" else 0
                image_info.append((is_disp, (xmax - xmin) * (ymax - ymin), len(backfill_list), crop))
                backfill_list.append(formula_item)
            images_formula_list.append(formula_list)
        if not image_info:
            yield images_formula_list, backfill_list, [], None, True
            return

        image_info.sort(key=lambda x: (x[0], x[1]), reverse=True)
        sorted_idx = [x[2] for x in image_info]
        sorted_crops = [x[3] for x in image_info]
        pos, total, bursts_emitted = 0, len(sorted_crops), 0
        while pos < total:
            rem = total - pos
            need_burst = (
                (burst_size > 0)
                and (bursts_emitted < max_bursts)
                and (rem > burst_size)
                and (should_burst is not None and should_burst())
            )
            take = burst_size if need_burst else rem
            if need_burst:
                bursts_emitted += 1
            enc_sub = self._encode_crops(sorted_crops[pos : pos + take])
            nxt = pos + take
            yield images_formula_list, backfill_list, sorted_idx[pos:nxt], enc_sub, (nxt >= total)
            pos = nxt

    def encode_chunk_swin(
        self, images_mfd_res: list, images: list, interline_enable: bool = True
    ) -> tuple[list, list, list[int], torch.Tensor | None]:
        flist, bf, sidx, enc, _ = next(self.iter_encode_chunk_swin(images_mfd_res, images, 0, None, interline_enable))
        return flist, bf, sidx, enc

    def decode_chunk_fpga(
        self, images_formula_list: list, backfill_list: list, sorted_idx: list[int], enc_hs: torch.Tensor | None
    ) -> list:
        """Send up to max_queue_n LPT-sorted visual encodings per continuous-batching FPGA call."""
        if enc_hs is None or not sorted_idx:
            return images_formula_list
        n_total = len(sorted_idx)
        for s0 in range(0, n_total, self.max_queue_n):
            td = time.perf_counter()
            seqs, _st = self.fpga_dev.unimer_decode_b4(
                enc_hs[s0 : s0 + self.max_queue_n], max_steps=self.max_steps, use_fpga=True, in_fp16=True
            )
            self.decode_wall_s += time.perf_counter() - td
            self.batches_run += 1
            for off, txt in enumerate(self._decode_tokens(seqs)):
                backfill_list[sorted_idx[s0 + off]]["latex"] = txt
        return images_formula_list

    def iter_encode_chunk_items(
        self,
        images_mfd_res: list,
        images: list,
        burst_size: int = 8,
        should_burst=None,
        max_bursts: int = 1,
        interline_enable: bool = True,
    ):
        """Yield LPT-sorted (is_disp, area, formula_item, enc_row) items for global cross-chunk pooling."""
        images_formula_list, image_info = [], []
        for mfd_res, image in zip(images_mfd_res, images):
            formula_list, crop_targets = self.mfr_model._build_formula_items(
                mfd_res, image, interline_enable=interline_enable
            )
            for formula_item, (xmin, ymin, xmax, ymax) in crop_targets:
                crop = image[ymin:ymax, xmin:xmax]
                is_disp = 1 if formula_item.get("label") == "display_formula" else 0
                image_info.append((is_disp, (xmax - xmin) * (ymax - ymin), formula_item, crop))
            images_formula_list.append(formula_list)
        if not image_info:
            yield images_formula_list, [], True
            return

        image_info.sort(key=lambda x: (x[0], x[1]), reverse=True)
        bursts_emitted = 0
        if (
            (burst_size > 0)
            and (max_bursts > 0)
            and (len(image_info) > burst_size)
            and (should_burst is not None and should_burst())
        ):
            # Pick longest-area formulas for cold-start ignition so Batch 1 keeps FPGA busy across Chunk 0 remaining Swin encoding with zero idle gap.
            sub_info = image_info[:burst_size]
            del image_info[:burst_size]
            bursts_emitted += 1
            enc_sub = self._encode_crops([x[3] for x in sub_info])
            pool_items = [(x[0], x[1], x[2], enc_sub[i]) for i, x in enumerate(sub_info)]
            yield images_formula_list, pool_items, False
        if image_info:
            enc_rem = self._encode_crops([x[3] for x in image_info])
            pool_rem = [(x[0], x[1], x[2], enc_rem[i]) for i, x in enumerate(image_info)]
            yield images_formula_list, pool_rem, True

    def decode_pooled_items(self, items: list) -> None:
        """Decode up to max_queue_n globally LPT-sorted formulas in one FPGA continuous-batch call."""
        if not items:
            return
        enc_batch = torch.stack([it[4] for it in items], dim=0).contiguous()
        td = time.perf_counter()
        seqs, _st = self.fpga_dev.unimer_decode_b4(
            enc_batch, max_steps=self.max_steps, use_fpga=True, in_fp16=True
        )
        self.decode_wall_s += time.perf_counter() - td
        self.batches_run += 1
        for it, txt in zip(items, self._decode_tokens(seqs)):
            it[3]["latex"] = txt

    def batch_predict(self, images_mfd_res: list, images: list, interline_enable: bool = True) -> list:
        flist, bf, sidx, enc = self.encode_chunk_swin(images_mfd_res, images, interline_enable=interline_enable)
        return self.decode_chunk_fpga(flist, bf, sidx, enc)
