"""Async RL anchor/target execution helpers with circuit-breaker host FP32 fallback."""

from __future__ import annotations

from collections import deque
from collections.abc import Mapping, Sequence
from typing import Any, Callable
import warnings

import numpy as np
import torch
import torch.nn as nn

from .client import FpgaDevice, FutureTensor
from .exceptions import FpgaError
from .pipeline.rollout import pack_tw_array


class AsyncAnchorRunner:
    """Submits frozen anchor/target calls asynchronously via FpgaDevice thread pool.

    If an FPGA transport or handle error occurs and a host FP32 fallback model or
    callable is provided, trips the circuit breaker and completes transparently on host.
    """

    def __init__(
        self,
        anchor_model: nn.Module,
        device: FpgaDevice,
        fallback_model: nn.Module | None = None,
    ) -> None:
        self.anchor_model = anchor_model.eval()
        self.device = device
        self.fallback_model = fallback_model.eval() if fallback_model is not None else None
        self.tripped = False
        self.fallback_count = 0
        self.last_error: str | None = None
        self._pending: deque[FutureTensor] = deque()

    def _resolve_fallback(
        self, fn: Callable[..., Any], fallback_fn: Callable[..., Any] | None
    ) -> Callable[..., Any] | None:
        if fallback_fn is not None:
            return fallback_fn
        if self.fallback_model is None:
            return None
        if fn is self.anchor_model:
            return self.fallback_model
        fn_name = getattr(fn, "__name__", None)
        if fn_name and hasattr(self.fallback_model, fn_name):
            return getattr(self.fallback_model, fn_name)
        return None

    def submit(
        self,
        fn: Callable[..., Any],
        *args: Any,
        fallback_fn: Callable[..., Any] | None = None,
        **kwargs: Any,
    ) -> FutureTensor:
        fb = self._resolve_fallback(fn, fallback_fn)

        def _run() -> Any:
            with torch.no_grad():
                if self.tripped and fb is not None:
                    self.fallback_count += 1
                    return fb(*args, **kwargs)
                try:
                    return fn(*args, **kwargs)
                except (FpgaError, OSError) as exc:
                    if fb is not None:
                        self.tripped = True
                        self.fallback_count += 1
                        self.last_error = str(exc)
                        warnings.warn(
                            f"AsyncAnchorRunner tripped circuit breaker ({exc}); "
                            "switching to host FP32 fallback",
                            RuntimeWarning,
                            stacklevel=2,
                        )
                        return fb(*args, **kwargs)
                    raise

        fut = self.device.submit_async(_run)
        self._pending.append(fut)
        return fut

    def submit_forward(self, *args: Any, **kwargs: Any) -> FutureTensor:
        return self.submit(self.anchor_model, *args, **kwargs)

    def wait_next(self) -> Any:
        if not self._pending:
            return None
        return self._pending.popleft().wait()

    def wait_all(self) -> list[Any]:
        out: list[Any] = []
        while self._pending:
            out.append(self._pending.popleft().wait())
        return out


def extract_tensor_dict(
    out_dict: Mapping[str, torch.Tensor], keys: Sequence[str]
) -> dict[str, np.ndarray]:
    """Detach and copy selected tensor keys to float32 CPU numpy arrays."""
    if not keys:
        raise ValueError("keys must be a non-empty sequence of tensor key names")
    return {k: out_dict[k].detach().float().cpu().numpy() for k in keys}


class FrozenAnchorCache:
    """Domain-agnostic cache for frozen anchor outputs across learner epochs.

    Callers must explicitly pass the tensor keys to cache; no domain-specific
    defaults are embedded in this library.
    """

    def __init__(self, t_roll: int, num_workers: int, keys: Sequence[str]) -> None:
        t_roll = int(t_roll)
        num_workers = int(num_workers)
        if t_roll <= 0 or num_workers <= 0:
            raise ValueError(f"t_roll and num_workers must be > 0, got {t_roll}, {num_workers}")
        key_tuple = tuple(keys)
        if not key_tuple:
            raise ValueError("keys must be a non-empty sequence of unique strings")
        if any(not isinstance(k, str) or not k for k in key_tuple):
            raise ValueError("All cache keys must be non-empty strings")
        if len(set(key_tuple)) != len(key_tuple):
            raise ValueError(f"Duplicate cache keys provided: {key_tuple}")
        self.t_roll = t_roll
        self.num_workers = num_workers
        self.keys: tuple[str, ...] = key_tuple
        self.buf: dict[str, np.ndarray] = {}
        self._filled = np.zeros((self.t_roll, self.num_workers), dtype=bool)

    @property
    def is_complete(self) -> bool:
        return bool(self.buf) and bool(self._filled.all())

    def reset(self) -> None:
        self._filled.fill(False)

    def clear(self) -> None:
        self.buf.clear()
        self._filled.fill(False)

    def _ensure_buf(self, vals: Mapping[str, np.ndarray]) -> None:
        if self.buf:
            return
        for k, v in vals.items():
            self.buf[k] = np.empty((self.t_roll, self.num_workers, *v.shape[1:]), dtype=np.float32)

    def write_batch_step(self, t: int, out_dict: Mapping[str, torch.Tensor]) -> None:
        if not (0 <= t < self.t_roll):
            raise IndexError(f"t={t} out of range for t_roll={self.t_roll}")
        vals = extract_tensor_dict(out_dict, self.keys)
        for k, v in vals.items():
            if v.shape[0] != self.num_workers:
                raise ValueError(f"Key '{k}' batch dim {v.shape[0]} != {self.num_workers}")
        self._ensure_buf(vals)
        for k, v in vals.items():
            self.buf[k][t] = v
        self._filled[t, :] = True

    def write_worker_step(
        self, t: int, w: int, out_dict: Mapping[str, torch.Tensor], bi: int = 0
    ) -> None:
        if not (0 <= t < self.t_roll) or not (0 <= w < self.num_workers):
            raise IndexError(f"({t}, {w}) out of range for ({self.t_roll}, {self.num_workers})")
        vals = extract_tensor_dict(out_dict, self.keys)
        self._ensure_buf(vals)
        for k, v in vals.items():
            self.buf[k][t, w] = v[bi]
        self._filled[t, w] = True

    def to_chunk_tensors(
        self,
        chunk_len: int,
        device: torch.device | str = "cpu",
        *,
        pin_memory: bool = True,
        non_blocking: bool = True,
        require_complete: bool = False,
    ) -> dict[str, torch.Tensor]:
        if not self.buf:
            raise RuntimeError("FrozenAnchorCache is empty")
        if require_complete and not self.is_complete:
            raise RuntimeError("FrozenAnchorCache is incomplete")
        return {
            k: pack_tw_array(arr, chunk_len, device, pin_memory=pin_memory, non_blocking=non_blocking)
            for k, arr in self.buf.items()
        }

    def memory_mib(self) -> float:
        return float(sum(int(arr.nbytes) for arr in self.buf.values())) / (1024.0 * 1024.0)
