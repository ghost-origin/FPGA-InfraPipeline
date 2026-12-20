"""Domain-agnostic FP32 frozen anchor caching and 0x/1x/recompute reuse."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence

import numpy as np
import torch

from .rollout import pack_tw_array

VALID_ANCHOR_MODES: tuple[str, ...] = ("0x", "1x", "recompute")


def _validate_key_groups(
    keys: Sequence[str], optional_keys: Sequence[str]
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    req = tuple(keys)
    opt = tuple(optional_keys)
    if not req:
        raise ValueError("keys must be a non-empty sequence of unique strings")
    if any(not isinstance(k, str) or not k for k in req):
        raise ValueError("All keys must be non-empty strings")
    if len(set(req)) != len(req):
        raise ValueError(f"Duplicate cache keys provided: {req}")
    if any(not isinstance(k, str) or not k for k in opt):
        raise ValueError("All optional_keys must be non-empty strings")
    if len(set(opt)) != len(opt):
        raise ValueError(f"Duplicate optional_keys provided: {opt}")
    overlap = set(req) & set(opt)
    if overlap:
        raise ValueError(f"optional_keys overlap with keys: {sorted(overlap)}")
    return req, opt


def extract_tensor_dict(
    out_dict: Mapping[str, torch.Tensor],
    keys: Sequence[str],
    *,
    optional_keys: Sequence[str] = (),
) -> dict[str, np.ndarray]:
    """Detach and copy selected tensor keys to float32 CPU numpy arrays."""
    if not keys:
        raise ValueError("keys must be a non-empty sequence of tensor key names")
    out: dict[str, np.ndarray] = {
        k: out_dict[k].detach().float().cpu().numpy() for k in keys
    }
    for ok in optional_keys:
        val = out_dict.get(ok)
        if val is not None:
            out[ok] = val.detach().float().cpu().numpy()
    return out


class FrozenAnchorCache:
    """Domain-agnostic cache for frozen anchor outputs across learner epochs.

    Callers explicitly pass keys (and optional_keys for backwards-compatible
    model outputs). Contains no KL or domain-specific loss logic.
    """

    def __init__(
        self,
        t_roll: int,
        num_workers: int,
        keys: Sequence[str],
        *,
        optional_keys: Sequence[str] = (),
    ) -> None:
        t_roll = int(t_roll)
        num_workers = int(num_workers)
        if t_roll <= 0 or num_workers <= 0:
            raise ValueError(f"t_roll and num_workers must be > 0, got {t_roll}, {num_workers}")
        req, opt = _validate_key_groups(keys, optional_keys)
        self.t_roll = t_roll
        self.num_workers = num_workers
        self.keys: tuple[str, ...] = req
        self.optional_keys: tuple[str, ...] = opt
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
        vals = extract_tensor_dict(out_dict, self.keys, optional_keys=self.optional_keys)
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
        vals = extract_tensor_dict(out_dict, self.keys, optional_keys=self.optional_keys)
        self._ensure_buf(vals)
        for k, v in vals.items():
            self.buf[k][t, w] = v[bi]
        self._filled[t, w] = True

    @staticmethod
    def precompute_chunks(
        forward_fn: Callable[[], Mapping[str, torch.Tensor]],
        keys: Sequence[str],
        *,
        optional_keys: Sequence[str] = (),
        device: torch.device | str | None = None,
    ) -> dict[str, torch.Tensor]:
        req, opt = _validate_key_groups(keys, optional_keys)
        dev = torch.device(device) if device is not None else None
        with torch.no_grad():
            out_dict = forward_fn()
        res: dict[str, torch.Tensor] = {}
        for k in req:
            t = out_dict[k].detach().float()
            res[k] = t.to(dev) if dev is not None else t
        for ok in opt:
            val = out_dict.get(ok)
            if val is not None:
                t = val.detach().float()
                res[ok] = t.to(dev) if dev is not None else t
        return res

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


class FrozenAnchorReuse:
    """Configurable 0x/1x/recompute FP32 frozen anchor output reuse controller."""

    def __init__(
        self,
        mode: str,
        t_roll: int,
        num_workers: int,
        keys: Sequence[str],
        *,
        optional_keys: Sequence[str] = (),
    ) -> None:
        if mode not in VALID_ANCHOR_MODES:
            raise ValueError(f"mode must be one of {VALID_ANCHOR_MODES}, got {mode!r}")
        req, opt = _validate_key_groups(keys, optional_keys)
        self.mode = mode
        self.keys: tuple[str, ...] = req
        self.optional_keys: tuple[str, ...] = opt
        self.cache: FrozenAnchorCache | None = (
            FrozenAnchorCache(t_roll, num_workers, req, optional_keys=opt)
            if mode == "0x"
            else None
        )
        self._chunk_tensors: dict[str, torch.Tensor] | None = None
        self.precompute_calls = 0
        self.recompute_calls = 0

    def record_batch_step(self, t: int, out_dict: Mapping[str, torch.Tensor]) -> None:
        if self.cache is not None:
            self.cache.write_batch_step(t, out_dict)

    def record_worker_step(
        self, t: int, w: int, out_dict: Mapping[str, torch.Tensor], bi: int = 0
    ) -> None:
        if self.cache is not None:
            self.cache.write_worker_step(t, w, out_dict, bi=bi)

    def prepare_update_chunks(
        self,
        chunk_len: int,
        device: torch.device | str = "cpu",
        *,
        precompute_fn: Callable[[], Mapping[str, torch.Tensor]] | None = None,
        require_complete: bool = True,
        pin_memory: bool = True,
        non_blocking: bool = True,
    ) -> dict[str, torch.Tensor] | None:
        if self.mode == "0x":
            assert self.cache is not None
            self._chunk_tensors = self.cache.to_chunk_tensors(
                chunk_len,
                device,
                pin_memory=pin_memory,
                non_blocking=non_blocking,
                require_complete=require_complete,
            )
            return self._chunk_tensors
        if self.mode == "1x":
            if precompute_fn is None:
                raise ValueError("precompute_fn is required when mode='1x'")
            self._chunk_tensors = FrozenAnchorCache.precompute_chunks(
                precompute_fn,
                self.keys,
                optional_keys=self.optional_keys,
                device=device,
            )
            self.precompute_calls += 1
            return self._chunk_tensors
        self._chunk_tensors = None
        return None

    def slice_minibatch(
        self,
        idx: torch.Tensor,
        *,
        fallback_fn: Callable[[], Mapping[str, torch.Tensor]] | None = None,
    ) -> dict[str, torch.Tensor]:
        if self._chunk_tensors is not None:
            return {k: v[idx] for k, v in self._chunk_tensors.items()}
        if fallback_fn is None:
            raise RuntimeError(
                f"No cached chunks for mode={self.mode!r}; pass fallback_fn"
            )
        with torch.no_grad():
            out = fallback_fn()
        self.recompute_calls += 1
        return dict(out)

    def reset(self) -> None:
        if self.cache is not None:
            self.cache.reset()
        self._chunk_tensors = None
