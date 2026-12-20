"""Async RL anchor/target execution helpers with circuit-breaker host FP32 fallback."""

from __future__ import annotations

from collections import deque
from typing import Any, Callable
import warnings

import torch
import torch.nn as nn

from .client import FpgaDevice, FutureTensor
from .exceptions import FpgaError
from .pipeline.anchor import (
    VALID_ANCHOR_MODES,
    FrozenAnchorCache,
    FrozenAnchorReuse,
    extract_tensor_dict,
)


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


__all__ = [
    "AsyncAnchorRunner",
    "FrozenAnchorCache",
    "FrozenAnchorReuse",
    "VALID_ANCHOR_MODES",
    "extract_tensor_dict",
]
