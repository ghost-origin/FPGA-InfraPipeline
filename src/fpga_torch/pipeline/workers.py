"""Thread-safe, zero-global-state concurrent slot updater."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import torch


class ThreadedSlotUpdater:
    """Per-instance threaded wrapper for exclusive per-slot updates.

    Holds no module-level executors, locks, or mutable global state.
    Single-item batches (for example deterministic CPU B=1 evaluation)
    bypass the executor inline for strict bit-exact determinism.
    """

    def __init__(
        self,
        max_workers: int = 4,
        *,
        min_parallel_items: int = 2,
        enforce_single_thread_torch: bool = True,
        thread_name_prefix: str = "fpga_slot_upd",
    ) -> None:
        mw = int(max_workers)
        mp = int(min_parallel_items)
        if mw < 1:
            raise ValueError(f"max_workers must be >= 1, got {mw}")
        if mp < 1:
            raise ValueError(f"min_parallel_items must be >= 1, got {mp}")
        if enforce_single_thread_torch and torch.get_num_threads() > 1:
            torch.set_num_threads(1)
        self._max_workers = mw
        self.min_parallel_items = mp
        self._closed = False
        self.inline_batches = 0
        self.parallel_batches = 0
        self.total_items = 0
        self._executor: ThreadPoolExecutor | None = (
            ThreadPoolExecutor(max_workers=mw, thread_name_prefix=thread_name_prefix)
            if mw > 1
            else None
        )

    @property
    def max_workers(self) -> int:
        return self._max_workers

    @property
    def closed(self) -> bool:
        return self._closed

    def map_slots(
        self,
        worker_ids: Sequence[int],
        fn: Callable[[int, Any], Any],
        payloads: Sequence[Any],
    ) -> list[Any]:
        if self._closed:
            raise RuntimeError("ThreadedSlotUpdater is closed")
        if len(worker_ids) != len(payloads):
            raise ValueError(
                f"Length mismatch: worker_ids={len(worker_ids)}, payloads={len(payloads)}"
            )
        if not worker_ids:
            return []
        wids = [int(w) for w in worker_ids]
        if len(set(wids)) != len(wids):
            raise ValueError(f"Duplicate worker_id in concurrent slot batch: {wids}")
        self.total_items += len(wids)
        if self._executor is None or len(wids) < self.min_parallel_items:
            self.inline_batches += 1
            return [fn(w, p) for w, p in zip(wids, payloads)]
        self.parallel_batches += 1
        return list(self._executor.map(fn, wids, payloads))

    def update_slots(
        self,
        slots: Sequence[Any],
        worker_ids: Sequence[int],
        payloads: Sequence[Any],
        fn: Callable[[Any, Any], Any] | None = None,
    ) -> list[Any]:
        if len(worker_ids) != len(payloads):
            raise ValueError(
                f"Length mismatch: worker_ids={len(worker_ids)}, payloads={len(payloads)}"
            )
        n_slots = len(slots)
        wids = [int(w) for w in worker_ids]
        for w in wids:
            if not (0 <= w < n_slots):
                raise IndexError(f"worker_id={w} out of range for {n_slots} slots")
        updater = (lambda slot, payload: slot.update(payload)) if fn is None else fn
        return self.map_slots(wids, lambda w, p: updater(slots[w], p), payloads)

    def close(self, wait: bool = True) -> None:
        if self._closed:
            return
        self._closed = True
        if self._executor is not None:
            self._executor.shutdown(wait=wait)
            self._executor = None

    def __enter__(self) -> "ThreadedSlotUpdater":
        return self

    def __exit__(self, _exc_type, _exc_val, _exc_tb) -> None:
        self.close(wait=True)
