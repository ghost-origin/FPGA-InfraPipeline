"""Async RL anchor/target execution helpers for overlapping FPGA RPC with CPU/GPU."""

from __future__ import annotations

from collections import deque
from typing import Any, Callable

import torch
import torch.nn as nn

from .client import FpgaDevice, FutureTensor


class AsyncAnchorRunner:
    """Submits frozen anchor/target calls asynchronously via FpgaDevice thread pool.

    Enables pipelining PYNQ-Z2 anchor forward passes directly behind CPU MuJoCo
    stepping or RTX 4060 policy forward/backward passes.
    """

    def __init__(self, anchor_model: nn.Module, device: FpgaDevice) -> None:
        self.anchor_model = anchor_model.eval()
        self.device = device
        self._pending: deque[FutureTensor] = deque()

    def submit(self, fn: Callable[..., Any], *args: Any, **kwargs: Any) -> FutureTensor:
        def _run() -> Any:
            with torch.no_grad():
                return fn(*args, **kwargs)

        fut = self.device.submit_async(_run)
        self._pending.append(fut)
        return fut

    def submit_forward(self, *args: Any, **kwargs: Any) -> FutureTensor:
        return self.submit(self.anchor_model, *args, **kwargs)

    def wait_next(self) -> Any:
        if not self._pending:
            return None
        fut = self._pending.popleft()
        return fut.wait()

    def wait_all(self) -> list[Any]:
        out: list[Any] = []
        while self._pending:
            out.append(self._pending.popleft().wait())
        return out
