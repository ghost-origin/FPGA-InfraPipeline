"""Reusable, domain-agnostic host RL and inference pipeline primitives."""

from .anchor import (
    VALID_ANCHOR_MODES,
    FrozenAnchorCache,
    FrozenAnchorReuse,
    extract_tensor_dict,
)
from .cache import EpisodeKeyedSlotCache, Stage1StaticL1Cache, compute_p_blocked_fast
from .mirror import CpuMirrorPolicySync
from .prefetch import DoubleBufferedPinnedPrefetcher, DualStreamPinnedPrefetcher
from .rollout import FlatRolloutBuffer, pack_tw_array
from .scheduler import DeferredResetScheduler, sample_pool_rss_mib
from .workers import ThreadedSlotUpdater

__all__ = [
    "CpuMirrorPolicySync",
    "DeferredResetScheduler",
    "DoubleBufferedPinnedPrefetcher",
    "DualStreamPinnedPrefetcher",
    "EpisodeKeyedSlotCache",
    "FlatRolloutBuffer",
    "FrozenAnchorCache",
    "FrozenAnchorReuse",
    "Stage1StaticL1Cache",
    "ThreadedSlotUpdater",
    "VALID_ANCHOR_MODES",
    "compute_p_blocked_fast",
    "extract_tensor_dict",
    "pack_tw_array",
    "sample_pool_rss_mib",
]
