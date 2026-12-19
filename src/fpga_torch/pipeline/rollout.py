"""Domain-agnostic rollout buffer and chunk-packing utilities."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import torch


def pack_tw_array(
    arr: np.ndarray,
    chunk_len: int,
    device: torch.device | str = "cpu",
    dtype: torch.dtype | None = None,
    *,
    pin_memory: bool = True,
    non_blocking: bool = True,
) -> torch.Tensor:
    """Convert [T, W, ...] numpy array into [W * n_cpw, chunk_len, ...] tensor."""
    arr_np = np.asarray(arr)
    if arr_np.ndim < 2:
        raise ValueError(f"Expected ndim >= 2 ([T, W, ...]), got {arr_np.shape}")
    chunk_len = int(chunk_len)
    if chunk_len <= 0:
        raise ValueError(f"chunk_len must be > 0, got {chunk_len}")
    t_roll, num_workers = int(arr_np.shape[0]), int(arr_np.shape[1])
    if t_roll % chunk_len != 0:
        raise ValueError(f"t_roll={t_roll} not divisible by chunk_len={chunk_len}")
    n_tot = num_workers * (t_roll // chunk_len)
    flat = np.ascontiguousarray(np.swapaxes(arr_np, 0, 1)).reshape(
        (n_tot, chunk_len, *arr_np.shape[2:])
    )
    t = torch.from_numpy(flat)
    dev = torch.device(device)
    if dev.type == "cuda":
        if pin_memory:
            t = t.pin_memory()
        if dtype is None:
            return t.to(dev, non_blocking=non_blocking)
        return t.to(dev, non_blocking=non_blocking, dtype=dtype)
    if dtype is None:
        return t.to(dev)
    return t.to(dev, dtype=dtype)


class FlatRolloutBuffer:
    """Pre-allocated contiguous [T, W, ...] buffer with O(1) step writes."""

    def __init__(self, t_roll: int, num_workers: int) -> None:
        t_roll = int(t_roll)
        num_workers = int(num_workers)
        if t_roll <= 0 or num_workers <= 0:
            raise ValueError(f"t_roll and num_workers must be > 0, got {t_roll}, {num_workers}")
        self.t_roll = t_roll
        self.num_workers = num_workers
        self.data: dict[str, np.ndarray] = {}

    def ensure_keys(self, sample: Mapping[str, Any]) -> None:
        if self.data:
            return
        if not sample:
            raise ValueError("sample mapping must not be empty")
        for k, v in sample.items():
            arr = np.asarray(v)
            self.data[k] = np.empty(
                (self.t_roll, self.num_workers, *arr.shape), dtype=arr.dtype
            )

    def write_step(self, t: int, w: int, step_dict: Mapping[str, Any]) -> None:
        if not (0 <= t < self.t_roll) or not (0 <= w < self.num_workers):
            raise IndexError(f"({t}, {w}) out of range for ({self.t_roll}, {self.num_workers})")
        if not self.data:
            self.ensure_keys(step_dict)
        for k, v in step_dict.items():
            self.data[k][t, w] = v

    def write_batch_step(self, t: int, step_dicts: Sequence[Mapping[str, Any]]) -> None:
        if len(step_dicts) != self.num_workers:
            raise ValueError(f"Expected {self.num_workers} step dicts, got {len(step_dicts)}")
        for w, sd in enumerate(step_dicts):
            self.write_step(t, w, sd)

    def to_chunk_tensors(
        self,
        chunk_len: int,
        device: torch.device | str = "cpu",
        *,
        pin_memory: bool = True,
        non_blocking: bool = True,
    ) -> dict[str, torch.Tensor]:
        if not self.data:
            raise RuntimeError("FlatRolloutBuffer is empty")
        return {
            k: pack_tw_array(arr, chunk_len, device, pin_memory=pin_memory, non_blocking=non_blocking)
            for k, arr in self.data.items()
        }

    def nbytes(self) -> int:
        return sum(int(arr.nbytes) for arr in self.data.values())

    def memory_mib(self) -> float:
        return float(self.nbytes()) / (1024.0 * 1024.0)

    def clear(self) -> None:
        self.data.clear()
