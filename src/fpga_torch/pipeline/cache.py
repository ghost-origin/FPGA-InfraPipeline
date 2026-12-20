"""Domain-agnostic fast scalar probability and episode-keyed static slot cache."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import torch


def compute_p_blocked_fast(
    calibration: Any,
    log_evidence: torch.Tensor | Sequence[torch.Tensor],
    wall_evidence: torch.Tensor | Sequence[torch.Tensor],
) -> torch.Tensor:
    """Compute sigmoid(calibration.logit_blocked(log_ev, wall_ev)) directly."""
    if isinstance(log_evidence, torch.Tensor):
        log_ev = log_evidence
    else:
        log_seq = list(log_evidence)
        if not log_seq:
            raise ValueError("log_evidence sequence must not be empty")
        log_ev = torch.stack([t.reshape(()) for t in log_seq], dim=0)
    if isinstance(wall_evidence, torch.Tensor):
        wall_ev = wall_evidence
    else:
        wall_seq = list(wall_evidence)
        if not wall_seq:
            raise ValueError("wall_evidence sequence must not be empty")
        wall_ev = torch.stack([t.reshape(()) for t in wall_seq], dim=0)
    if log_ev.shape != wall_ev.shape:
        raise ValueError(
            f"Shape mismatch: log_evidence={tuple(log_ev.shape)}, wall_evidence={tuple(wall_ev.shape)}"
        )
    return calibration.logit_blocked(log_ev, wall_ev).sigmoid()


class Stage1StaticL1Cache:
    """Per-slot static cache requiring an explicit non-negative integer episode_id."""

    def __init__(self, num_workers: int, *, copy_arrays: bool = True) -> None:
        nw = int(num_workers)
        if nw <= 0:
            raise ValueError(f"num_workers must be > 0, got {nw}")
        self.num_workers = nw
        self.copy_arrays = bool(copy_arrays)
        self._entries: list[tuple[tuple[Any, ...], dict[str, Any]] | None] = [None] * nw
        self._episode_ids: list[int] = list(range(nw))
        self._next_episode_id: int = nw
        self.hits = 0
        self.misses = 0
        self.invalidations = 0

    @staticmethod
    def _validate_episode_id(episode_id: int) -> int:
        if (
            episode_id is None
            or isinstance(episode_id, bool)
            or not isinstance(episode_id, (int, np.integer))
        ):
            raise TypeError(
                f"episode_id must be a non-negative integer (None/bool forbidden), got {episode_id!r}"
            )
        eid = int(episode_id)
        if eid < 0:
            raise ValueError(f"episode_id must be >= 0, got {eid}")
        return eid

    @classmethod
    def make_key(cls, episode_id: int, state_key: Sequence[Any]) -> tuple[Any, ...]:
        eid = cls._validate_episode_id(episode_id)
        return (eid, *state_key)

    def _check_worker(self, worker_idx: int) -> int:
        w = int(worker_idx)
        if not (0 <= w < self.num_workers):
            raise IndexError(f"worker_idx={w} out of range for num_workers={self.num_workers}")
        return w

    def _snapshot(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        if not self.copy_arrays:
            return dict(payload)
        return {k: v.copy() if isinstance(v, np.ndarray) else v for k, v in payload.items()}

    def episode_id(self, worker_idx: int) -> int:
        return self._episode_ids[self._check_worker(worker_idx)]

    def invalidate(self, worker_idx: int) -> int:
        w = self._check_worker(worker_idx)
        self._entries[w] = None
        new_id = self._next_episode_id
        self._next_episode_id += 1
        self._episode_ids[w] = new_id
        self.invalidations += 1
        return new_id

    def invalidate_all(self) -> list[int]:
        return [self.invalidate(w) for w in range(self.num_workers)]

    def clear(self, worker_idx: int | None = None) -> None:
        if worker_idx is None:
            for w in range(self.num_workers):
                self._entries[w] = None
            return
        self._entries[self._check_worker(worker_idx)] = None

    def get(
        self, worker_idx: int, episode_id: int, state_key: Sequence[Any]
    ) -> dict[str, Any] | None:
        w = self._check_worker(worker_idx)
        full_key = self.make_key(episode_id, state_key)
        entry = self._entries[w]
        if entry is not None and entry[0] == full_key:
            self.hits += 1
            return self._snapshot(entry[1])
        self.misses += 1
        return None

    def put(
        self,
        worker_idx: int,
        episode_id: int,
        state_key: Sequence[Any],
        payload: Mapping[str, Any],
    ) -> None:
        w = self._check_worker(worker_idx)
        full_key = self.make_key(episode_id, state_key)
        self._entries[w] = (full_key, self._snapshot(payload))

    @property
    def hit_rate(self) -> float:
        return float(self.hits) / float(max(self.hits + self.misses, 1))


EpisodeKeyedSlotCache = Stage1StaticL1Cache
