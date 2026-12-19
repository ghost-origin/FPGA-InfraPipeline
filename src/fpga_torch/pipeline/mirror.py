"""Shadow CPU policy mirror with one-shot parameter and buffer sync."""

from __future__ import annotations

import copy
import time

import torch
import torch.nn as nn


class CpuMirrorPolicySync:
    """Shadow CPU rollout mirror synchronized in one shot from a learner model."""

    def __init__(self, cpu_model: nn.Module) -> None:
        self.cpu_model = cpu_model.eval()
        for name, p in self.cpu_model.named_parameters():
            if p.device.type != "cpu":
                raise ValueError(f"Mirror parameter '{name}' must be on CPU, got {p.device}")
            p.requires_grad_(False)
        for name, b in self.cpu_model.named_buffers():
            if b.device.type != "cpu":
                raise ValueError(f"Mirror buffer '{name}' must be on CPU, got {b.device}")
        self.sync_count = 0
        self.last_sync_ms = 0.0

    @classmethod
    def from_model(cls, learner_model: nn.Module) -> "CpuMirrorPolicySync":
        """Create a CPU shadow mirror by deep-copying learner_model onto CPU."""
        mirror_model = copy.deepcopy(learner_model).to(torch.device("cpu"))
        return cls(mirror_model)

    @torch.no_grad()
    def sync_from(self, src_model: nn.Module) -> float:
        """Copy all parameters and buffers from src_model into the CPU mirror."""
        dst_params = list(self.cpu_model.parameters())
        src_params = list(src_model.parameters())
        if len(dst_params) != len(src_params):
            raise ValueError(
                f"Parameter count mismatch: mirror={len(dst_params)}, src={len(src_params)}"
            )
        dst_bufs = list(self.cpu_model.buffers())
        src_bufs = list(src_model.buffers())
        if len(dst_bufs) != len(src_bufs):
            raise ValueError(
                f"Buffer count mismatch: mirror={len(dst_bufs)}, src={len(src_bufs)}"
            )
        t0 = time.perf_counter()
        for p_dst, p_src in zip(dst_params, src_params):
            p_dst.copy_(p_src, non_blocking=False)
        for b_dst, b_src in zip(dst_bufs, src_bufs):
            b_dst.copy_(b_src, non_blocking=False)
        self.last_sync_ms = (time.perf_counter() - t0) * 1e3
        self.sync_count += 1
        return self.last_sync_ms
