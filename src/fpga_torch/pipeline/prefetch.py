"""Double-buffered pinned-memory host-to-device stream prefetcher."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import math

import numpy as np
import torch


def _select_into_stage(
    src: torch.Tensor,
    stage: torch.Tensor,
    idx_t: torch.Tensor,
    bsz: int,
    t_max: int | None,
) -> torch.Tensor:
    """Gather rows into a contiguous slice of the pinned staging buffer."""
    if t_max is not None and src.ndim >= 2:
        t_lim = min(t_max, int(src.shape[1]))
        trail = tuple(src.shape[2:])
        numel = bsz * t_lim * math.prod(trail)
        dst = stage.reshape(-1)[:numel].view(bsz, t_lim, *trail)
        torch.index_select(src[:, :t_lim], 0, idx_t, out=dst)
        return dst
    dst = stage[:bsz]
    torch.index_select(src, 0, idx_t, out=dst)
    return dst


class DualStreamPinnedPrefetcher:
    """Double-buffered pinned staging + CUDA H2D stream prefetcher.

    Memory accounting distinguishes two host regions:
    host_source_mib() reports pageable CPU source tensors in regular RAM,
    while host_pinned_mib() reports the 2 * max_batch page-locked staging
    buffers allocated only when device.type == "cuda".
    """

    def __init__(
        self,
        obs_cpu: Mapping[str, torch.Tensor],
        tgt_cpu: Mapping[str, torch.Tensor] | None = None,
        lengths: np.ndarray | Sequence[int] | None = None,
        device: torch.device | str = "cpu",
        max_batch: int = 48,
    ) -> None:
        max_batch = int(max_batch)
        if max_batch <= 0:
            raise ValueError(f"max_batch must be > 0, got {max_batch}")
        if not obs_cpu:
            raise ValueError("obs_cpu mapping must not be empty")
        self.device = torch.device(device)
        self.obs_cpu: dict[str, torch.Tensor] = dict(obs_cpu)
        self.tgt_cpu: dict[str, torch.Tensor] = {} if tgt_cpu is None else dict(tgt_cpu)
        self.n_items = self._validate_sources()
        if lengths is not None:
            lens = np.asarray(lengths, dtype=np.int64)
            if lens.ndim != 1 or len(lens) != self.n_items:
                raise ValueError(f"lengths must have shape ({self.n_items},), got {lens.shape}")
            self.lengths: np.ndarray | None = lens
        else:
            self.lengths = None
        self.max_batch = max_batch
        self.pin = self.device.type == "cuda"
        self.stream = torch.cuda.Stream(device=self.device) if self.pin else None
        self._stage_obs: list[dict[str, torch.Tensor]] = []
        self._stage_tgt: list[dict[str, torch.Tensor]] = []
        self._events: list[torch.cuda.Event] = []
        if self.pin:
            for _ in range(2):
                self._stage_obs.append({
                    k: torch.empty((max_batch, *v.shape[1:]), dtype=v.dtype, pin_memory=True)
                    for k, v in self.obs_cpu.items()
                })
                self._stage_tgt.append({
                    k: torch.empty((max_batch, *v.shape[1:]), dtype=v.dtype, pin_memory=True)
                    for k, v in self.tgt_cpu.items()
                })
                self._events.append(torch.cuda.Event())

    def _validate_sources(self) -> int:
        n_items: int | None = None
        for group_name, group in (("obs_cpu", self.obs_cpu), ("tgt_cpu", self.tgt_cpu)):
            for k, t in group.items():
                if t.device.type != "cpu":
                    raise ValueError(f"{group_name}['{k}'] must be on CPU, got {t.device}")
                if n_items is None:
                    n_items = int(t.shape[0])
                elif int(t.shape[0]) != n_items:
                    raise ValueError(f"{group_name}['{k}'] first dim {t.shape[0]} != {n_items}")
        assert n_items is not None
        return n_items

    def host_pinned_mib(self) -> float:
        """Size in MiB of double-buffered page-locked host staging buffers."""
        tot = 0
        for d in (*self._stage_obs, *self._stage_tgt):
            for t in d.values():
                tot += int(t.numel()) * int(t.element_size())
        return float(tot) / (1024.0 * 1024.0)

    def host_source_mib(self) -> float:
        """Size in MiB of pageable CPU source tensors held in regular RAM."""
        tot = 0
        for d in (self.obs_cpu, self.tgt_cpu):
            for t in d.values():
                tot += int(t.numel()) * int(t.element_size())
        return float(tot) / (1024.0 * 1024.0)

    def _stage_batch(
        self, idx_np: np.ndarray | Sequence[int], slot: int
    ) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
        idx_arr = np.asarray(idx_np, dtype=np.int64)
        bsz = len(idx_arr)
        if bsz == 0:
            raise ValueError("Batch indices must not be empty")
        if bsz > self.max_batch:
            raise ValueError(f"Batch size {bsz} exceeds max_batch={self.max_batch}")
        t_max: int | None = None
        if self.lengths is not None:
            t_max = int(self.lengths[idx_arr].max())
            if t_max <= 0:
                raise ValueError(f"Batch max length must be > 0, got {t_max}")
        idx_t = torch.as_tensor(idx_arr, dtype=torch.long)
        if self.stream is not None:
            self._events[slot].synchronize()
            so, st = self._stage_obs[slot], self._stage_tgt[slot]
            obs_staged = {k: _select_into_stage(v, so[k], idx_t, bsz, t_max) for k, v in self.obs_cpu.items()}
            tgt_staged = {k: _select_into_stage(v, st[k], idx_t, bsz, t_max) for k, v in self.tgt_cpu.items()}
            with torch.cuda.stream(self.stream):
                obs_b = {k: t.to(self.device, non_blocking=True) for k, t in obs_staged.items()}
                tgt_b = {k: t.to(self.device, non_blocking=True) for k, t in tgt_staged.items()}
                self._events[slot].record(self.stream)
            return obs_b, tgt_b

        def _slice_cpu(v: torch.Tensor) -> torch.Tensor:
            sel = v.index_select(0, idx_t)
            if t_max is not None and sel.ndim >= 2:
                sel = sel[:, : min(t_max, int(sel.shape[1]))]
            return sel.to(self.device)

        return (
            {k: _slice_cpu(v) for k, v in self.obs_cpu.items()},
            {k: _slice_cpu(v) for k, v in self.tgt_cpu.items()},
        )

    def iter_batches(self, perm: np.ndarray | Sequence[int], batch_size: int):
        batch_size = int(batch_size)
        if batch_size <= 0:
            raise ValueError(f"batch_size must be > 0, got {batch_size}")
        if batch_size > self.max_batch:
            raise ValueError(f"batch_size={batch_size} exceeds max_batch={self.max_batch}")
        perm_arr = np.asarray(perm, dtype=np.int64)
        batches = [perm_arr[st : st + batch_size] for st in range(0, len(perm_arr), batch_size)]
        if not batches:
            return
        cur = self._stage_batch(batches[0], 0)
        try:
            for i in range(len(batches)):
                if self.stream is not None:
                    cs = torch.cuda.current_stream(self.device)
                    cs.wait_stream(self.stream)
                    for d in cur:
                        for t in d.values():
                            t.record_stream(cs)
                nxt = self._stage_batch(batches[i + 1], (i + 1) & 1) if i + 1 < len(batches) else None
                yield cur
                cur = nxt
        finally:
            if self.stream is not None:
                torch.cuda.current_stream(self.device).wait_stream(self.stream)

    def close(self) -> None:
        if self.stream is not None:
            torch.cuda.current_stream(self.device).wait_stream(self.stream)
            self.stream = None
        self._stage_obs.clear()
        self._stage_tgt.clear()
        self._events.clear()

    def __enter__(self) -> "DualStreamPinnedPrefetcher":
        return self

    def __exit__(self, _exc_type, _exc_val, _exc_tb) -> None:
        self.close()


DoubleBufferedPinnedPrefetcher = DualStreamPinnedPrefetcher
