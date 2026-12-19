"""Lightweight single-core CPU tests for fpga_torch 0.7.0 and fpga_torch.pipeline."""

from __future__ import annotations

import importlib.metadata as importlib_metadata
import os
from pathlib import Path
from typing import Any

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import numpy as np
import torch
import torch.nn as nn

torch.set_num_threads(1)

import fpga_torch
from fpga_torch import (
    AsyncAnchorRunner,
    FpgaConnectionError,
    FrozenAnchorCache,
    extract_tensor_dict,
    pipeline as fp_pipe,
)
from fpga_torch.pipeline import (
    CpuMirrorPolicySync,
    DeferredResetScheduler,
    DualStreamPinnedPrefetcher,
    FlatRolloutBuffer,
    pack_tw_array,
    sample_pool_rss_mib,
)


def _expect(exc_type: type[BaseException], fn, label: str) -> None:
    try:
        fn()
    except exc_type:
        return
    raise AssertionError(f"Expected {exc_type.__name__} for {label}")


def test_version_exports_and_domain_clean() -> None:
    assert fpga_torch.__version__ == "0.7.0"
    assert importlib_metadata.version("fpga-torch") == "0.7.0"
    for name in ("pipeline", "FrozenAnchorCache", "extract_tensor_dict"):
        assert hasattr(fpga_torch, name), f"Missing fpga_torch.{name}"
    for name in (
        "CpuMirrorPolicySync",
        "DeferredResetScheduler",
        "DualStreamPinnedPrefetcher",
        "FlatRolloutBuffer",
        "pack_tw_array",
        "sample_pool_rss_mib",
    ):
        assert hasattr(fp_pipe, name), f"Missing pipeline.{name}"
    pkg_dir = Path(fpga_torch.__file__).resolve().parent
    targets = list((pkg_dir / "pipeline").glob("*.py")) + [pkg_dir / "rl.py"]
    forbidden = ("maze_logits", "screw_logits", "ANCHOR_SCALAR_KEYS", "workv5_b1", "v5_screw_maze_lab")
    for path in targets:
        text = path.read_text(encoding="utf-8")
        for token in forbidden:
            assert token not in text, f"Forbidden domain token '{token}' in {path}"
    print("  [1] PASS: version 0.7.0, exports, domain-agnostic scan")


def test_frozen_anchor_cache() -> None:
    _expect(TypeError, lambda: FrozenAnchorCache(4, 3), "missing keys")  # type: ignore[call-arg]
    _expect(ValueError, lambda: FrozenAnchorCache(4, 3, keys=()), "empty keys")
    _expect(ValueError, lambda: FrozenAnchorCache(4, 3, keys=("a", "a")), "duplicate keys")
    cache = FrozenAnchorCache(4, 3, keys=("logits", "value"))
    assert not cache.is_complete
    logits_all = torch.randn(4, 3, 5)
    value_all = torch.randn(4, 3)
    for t in range(4):
        if t < 2:
            cache.write_batch_step(t, {"logits": logits_all[t], "value": value_all[t]})
        else:
            for w in range(3):
                cache.write_worker_step(t, w, {"logits": logits_all[t, w : w + 1], "value": value_all[t, w : w + 1]})
    assert cache.is_complete and cache.memory_mib() > 0.0
    ex = extract_tensor_dict({"logits": logits_all[0]}, ("logits",))
    assert ex["logits"].dtype == np.float32
    chunks = cache.to_chunk_tensors(2, "cpu", require_complete=True)
    ref_l = logits_all.permute(1, 0, 2).reshape(6, 2, 5)
    ref_v = value_all.permute(1, 0).reshape(6, 2)
    assert float((chunks["logits"] - ref_l).abs().max().item()) == 0.0
    assert float((chunks["value"] - ref_v).abs().max().item()) == 0.0
    _expect(ValueError, lambda: cache.to_chunk_tensors(3, "cpu"), "non-divisible chunk_len")
    cache.reset()
    assert not cache.is_complete
    _expect(RuntimeError, lambda: cache.to_chunk_tensors(2, "cpu", require_complete=True), "incomplete cache")
    print("  [2] PASS: FrozenAnchorCache explicit keys, bit-exact chunks, guards")


def test_flat_rollout_buffer() -> None:
    buf = FlatRolloutBuffer(6, 2)
    ref_s, ref_v, ref_m, ref_f = [], [], [], []
    for t in range(6):
        sdicts = []
        for w in range(2):
            sd = {
                "scalar": np.float32(t * 10 + w),
                "vec": np.arange(4, dtype=np.float32) + t + w * 0.5,
                "mat": np.full((3, 2), t - w, dtype=np.float32),
                "idx": np.int64(t * 2 + w),
                "flag": np.bool_((t + w) % 2 == 0),
            }
            sdicts.append(sd)
        buf.write_batch_step(t, sdicts)
        ref_s.append([d["scalar"] for d in sdicts])
        ref_v.append([d["vec"] for d in sdicts])
        ref_m.append([d["mat"] for d in sdicts])
        ref_f.append([d["flag"] for d in sdicts])
    assert buf.memory_mib() > 0.0
    chunks = buf.to_chunk_tensors(3, "cpu")
    assert chunks["idx"].dtype == torch.int64 and chunks["flag"].dtype == torch.bool
    assert torch.equal(chunks["scalar"], pack_tw_array(np.asarray(ref_s), 3, "cpu"))
    assert float((chunks["vec"] - pack_tw_array(np.asarray(ref_v), 3, "cpu")).abs().max().item()) == 0.0
    assert float((chunks["mat"] - pack_tw_array(np.asarray(ref_m), 3, "cpu")).abs().max().item()) == 0.0
    assert torch.equal(chunks["flag"], pack_tw_array(np.asarray(ref_f), 3, "cpu"))
    _expect(IndexError, lambda: buf.write_step(6, 0, {"scalar": np.float32(0.0)}), "t OOB")
    _expect(ValueError, lambda: buf.to_chunk_tensors(4, "cpu"), "non-divisible chunk_len")
    print("  [3] PASS: FlatRolloutBuffer multi-dtype/rank 0.0 diff + guards")


def test_cpu_mirror_policy_sync() -> None:
    learner = nn.Sequential(nn.Linear(6, 8), nn.BatchNorm1d(8), nn.ReLU(), nn.Linear(8, 3))
    mirror = CpuMirrorPolicySync.from_model(learner)
    assert all(not p.requires_grad for p in mirror.cpu_model.parameters())
    assert mirror.sync_count == 0
    learner.train()
    opt = torch.optim.SGD(learner.parameters(), lr=0.1)
    for _ in range(3):
        opt.zero_grad()
        loss = learner(torch.randn(5, 6)).pow(2).mean()
        loss.backward()
        opt.step()
    ms = mirror.sync_from(learner)
    assert ms >= 0.0 and mirror.sync_count == 1
    for p1, p2 in zip(mirror.cpu_model.parameters(), learner.parameters()):
        assert float((p1 - p2).abs().max().item()) == 0.0
    for b1, b2 in zip(mirror.cpu_model.buffers(), learner.buffers()):
        assert float((b1 - b2).abs().max().item()) == 0.0
    _expect(ValueError, lambda: mirror.sync_from(nn.Linear(6, 3)), "mismatched model")
    print("  [4] PASS: CpuMirrorPolicySync params+buffers 0.0 diff + mismatch guard")


class _MockAsyncPool:
    def __init__(self, num_workers: int) -> None:
        self.num_workers = num_workers
        self._pending: dict[int, tuple[Any, Any]] = {}

    def send_reset(self, wid: int, cfg: Any, mode: str | None = None, swap_stream: Any = None) -> None:
        self._pending[wid] = ({"wid": wid, "cfg": cfg, "mode": mode}, {"swap": swap_stream})

    def wait_ready(self, active: list[int], timeout: float | None = None) -> list[tuple[int, Any]]:
        _ = timeout
        # Return out-of-order partial chunks of 1-2 workers to exercise loop
        rev = list(reversed([w for w in active if w in self._pending]))
        chunk = rev[: min(2, len(rev))]
        return [(w, self._pending.pop(w)) for w in chunk]

    def worker_pids(self) -> list[int]:
        return []


def test_deferred_reset_scheduler() -> None:
    assert sample_pool_rss_mib([]) > 0.0
    pool = _MockAsyncPool(5)
    sched = DeferredResetScheduler(pool)
    prev_obs = [{"sentinel": i} for i in range(5)]
    _expect(
        RuntimeError,
        lambda: sched.schedule_next_wave(list(range(5)), worker_states=["idle", "step", "idle", "idle", "idle"]),
        "busy worker",
    )
    sched.schedule_next_wave(
        [100 + i for i in range(5)],
        worker_states=["idle"] * 5,
        modes=["full"] * 5,
    )
    _expect(RuntimeError, lambda: sched.schedule_next_wave(list(range(5))), "double schedule")
    obs, info = sched.collect_resets()
    assert not sched.has_pending and sched.dispatched_waves == 1 and sched.collected_waves == 1
    assert [o["wid"] for o in obs] == [0, 1, 2, 3, 4]
    assert [o["cfg"] for o in obs] == [100, 101, 102, 103, 104]
    assert [o["mode"] for o in obs] == ["full"] * 5
    assert all(p["sentinel"] == i for i, p in enumerate(prev_obs))
    obs2, _ = sched.reset_sync([200 + i for i in range(5)])
    assert [o["cfg"] for o in obs2] == [200, 201, 202, 203, 204]
    assert sched.check_rss() > 0.0 and sched.peak_rss_mib > 0.0
    capped = DeferredResetScheduler(pool, rss_cap_mib=0.001)
    _expect(MemoryError, lambda: capped.check_rss(raise_on_exceed=True), "rss cap exceeded")
    print("  [5] PASS: DeferredResetScheduler partial-ready, idle guard, RSS cap")


def test_dual_stream_prefetcher() -> None:
    n_items, max_t = 10, 8
    lens = np.array([3, 5, 2, 7, 4, 8, 1, 6, 3, 2], dtype=np.int64)
    obs = {
        "seq": torch.randn(n_items, max_t, 5),
        "meta": torch.arange(n_items, dtype=torch.int64),
    }
    tgt = {"y": torch.randn(n_items, max_t, 2)}
    pref = DualStreamPinnedPrefetcher(obs, tgt, lens, device="cpu", max_batch=4)
    assert pref.host_source_mib() > 0.0 and pref.host_pinned_mib() == 0.0
    perm = np.array([9, 2, 0, 5, 1, 7, 4, 3, 8, 6], dtype=np.int64)
    sizes = []
    for idx_b_np, (ob, tb) in zip((perm[0:4], perm[4:8], perm[8:10]), pref.iter_batches(perm, batch_size=4)):
        t_max = int(lens[idx_b_np].max())
        sizes.append(len(idx_b_np))
        assert ob["seq"].shape == (len(idx_b_np), t_max, 5)
        assert float((ob["seq"] - obs["seq"][idx_b_np, :t_max]).abs().max().item()) == 0.0
        assert torch.equal(ob["meta"], obs["meta"][idx_b_np])
        assert float((tb["y"] - tgt["y"][idx_b_np, :t_max]).abs().max().item()) == 0.0
    assert sizes == [4, 4, 2]
    _expect(ValueError, lambda: list(pref.iter_batches(perm, batch_size=5)), "batch_size > max_batch")
    _expect(ValueError, lambda: pref._stage_batch(np.arange(5), 0), "_stage_batch > max_batch")
    inf_pref = DualStreamPinnedPrefetcher(obs, tgt_cpu=None, lengths=None, device="cpu", max_batch=4)
    got_inf = list(inf_pref.iter_batches(perm[:4], batch_size=4))
    assert len(got_inf) == 1 and got_inf[0][1] == {} and got_inf[0][0]["seq"].shape == (4, max_t, 5)
    print("  [6] PASS: DualStreamPinnedPrefetcher CPU path, guards, memory accounting")


class _SyncFut:
    def __init__(self, val: Any) -> None:
        self._val = val

    def wait(self) -> Any:
        return self._val


class _OfflineMockDevice:
    def submit_async(self, fn):
        return _SyncFut(fn())


def test_async_anchor_runner_offline_fallback() -> None:
    torch.manual_seed(0)
    mod = nn.Linear(4, 3).eval()
    x = torch.randn(2, 4)
    with torch.no_grad():
        ref = mod(x)
    runner = AsyncAnchorRunner(mod, _OfflineMockDevice(), fallback_model=mod)  # type: ignore[arg-type]

    def _boom(_t: torch.Tensor) -> torch.Tensor:
        raise FpgaConnectionError("simulated offline board")

    got = runner.submit(_boom, x, fallback_fn=mod).wait()
    assert runner.tripped and runner.fallback_count == 1
    assert float((got - ref).abs().max().item()) == 0.0
    print("  [7] PASS: AsyncAnchorRunner offline circuit-breaker fallback 0.0 diff")


def main() -> None:
    print("=== fpga_torch 0.7.0 Lightweight Single-Core CPU Tests ===")
    test_version_exports_and_domain_clean()
    test_frozen_anchor_cache()
    test_flat_rollout_buffer()
    test_cpu_mirror_policy_sync()
    test_deferred_reset_scheduler()
    test_dual_stream_prefetcher()
    test_async_anchor_runner_offline_fallback()
    print("[ALL fpga_torch 0.7.0 PIPELINE TESTS PASSED]")


if __name__ == "__main__":
    main()
