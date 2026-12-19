"""Phase 2 benchmark: Zero-Torch hybrid MuJoCo shared-MjModel pool RSS/throughput & FlatRolloutBuffer."""
from __future__ import annotations

import json
from multiprocessing.connection import Listener
import os
import pathlib
import secrets
import subprocess
import sys
import time
from typing import Any

import numpy as np
import psutil

V5_PATHS = [
    "C:/Users/77665/Desktop/v5_screw_maze_lab/experiment/V5/B/1218_WorkV5_B1_BlindMazeScrewAssembly/src",
    "C:/Users/77665/Desktop/v5_screw_maze_lab",
    "C:/Users/77665/Desktop/v5_screw_maze_lab/src",
]
os.environ["PYTHONPATH"] = os.pathsep.join(V5_PATHS)
for _p in reversed(V5_PATHS):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from workv5_b1.env.parallel_env_pool import ZeroTorchParallelEnvPool
from workv5_b1.learning.privileged_teacher import ALL_MATERIALS, ALL_MAZE_FAMILIES, TRAIN_HEADS, TRAIN_SIZES
from workv5_b1.models.maze_screw_scene import MazeScrewFixtureConfig

ROOT = pathlib.Path(__file__).resolve().parents[2]
WORKER_SCRIPT = str(pathlib.Path(__file__).resolve().parent / "hybrid_mujoco_worker.py")


class HybridZeroTorchPool:
    """Manages P zero-torch subprocesses each running T MuJoCo envs with shared MjModel LRU."""

    def __init__(self, num_procs: int, threads_per_proc: int, use_cache: bool, max_models: int = 24) -> None:
        self.num_procs = num_procs
        self.threads_per_proc = threads_per_proc
        self.num_workers = num_procs * threads_per_proc
        authkey = secrets.token_bytes(16)
        self._listener = Listener(family="AF_PIPE", authkey=authkey)
        address = str(self._listener.address)
        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = ""
        env["OMP_NUM_THREADS"] = "1"
        env["MKL_NUM_THREADS"] = "1"
        env["OPENBLAS_NUM_THREADS"] = "1"
        self._procs: list[subprocess.Popen[Any]] = []
        self._conns: list[Any] = [None] * num_procs
        for pid in range(num_procs):
            cmd = [
                sys.executable, WORKER_SCRIPT, str(pid), address, authkey.hex(),
                str(threads_per_proc), "1" if use_cache else "0", str(max_models), "90", "56",
            ]
            self._procs.append(subprocess.Popen(cmd, env=env))
        for _ in range(num_procs):
            c = self._listener.accept()
            tag, info = c.recv()
            assert tag == "hello" and not info["torch_loaded"]
            self._conns[int(info["proc_id"])] = c

    def _sum_rss_mb(self) -> float:
        tot = 0.0
        for p in self._procs:
            try:
                tot += psutil.Process(p.pid).memory_info().rss / (1024.0 * 1024.0)
            except psutil.Error:
                pass
        return tot

    def ping_stats(self) -> dict[str, Any]:
        for c in self._conns:
            c.send(("ping", None))
        items = [c.recv()[1] for c in self._conns]
        return {
            "zero_torch_ok": all(not x["torch_loaded"] for x in items),
            "rss_mb": sum(x["rss_mb"] for x in items),
            "cache_hits": sum(x["cache_hits"] for x in items),
            "cache_misses": sum(x["cache_misses"] for x in items),
        }

    def reset_batch(self, cfgs: list[Any]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        t = self.threads_per_proc
        for i, c in enumerate(self._conns):
            c.send(("reset_group", (cfgs[i * t : (i + 1) * t], None)))
        ol_all, il_all = [], []
        for c in self._conns:
            st, (ol, il) = c.recv()
            assert st == "ok"
            ol_all.extend(ol)
            il_all.extend(il)
        return ol_all, il_all

    def step_batch(self, actions: list[dict[str, Any]]):
        t = self.threads_per_proc
        for i, c in enumerate(self._conns):
            c.send(("step_group", actions[i * t : (i + 1) * t]))
        ol, rl, dl, il = [], [], [], []
        for c in self._conns:
            st, (o, r, d, inf) = c.recv()
            assert st == "ok"
            ol.extend(o)
            rl.extend(r)
            dl.extend(d)
            il.extend(inf)
        return ol, rl, dl, il

    def close(self) -> None:
        for c in self._conns:
            if c is not None:
                try:
                    c.send(("close", None))
                    c.recv()
                except Exception:
                    pass
                c.close()
        for p in self._procs:
            try:
                p.wait(timeout=5.0)
            except Exception:
                p.kill()
        self._listener.close()


def _build_specs(num_envs: int) -> tuple[list[MazeScrewFixtureConfig], list[MazeScrewFixtureConfig]]:
    faults = ("nominal", "cross_thread", "stripped")
    s1 = [
        MazeScrewFixtureConfig(
            seed=i,
            thread_size=TRAIN_SIZES[i % len(TRAIN_SIZES)],
            head_type=TRAIN_HEADS[i % len(TRAIN_HEADS)],
            material_name=ALL_MATERIALS[i % len(ALL_MATERIALS)],
            maze_family=ALL_MAZE_FAMILIES[i % len(ALL_MAZE_FAMILIES)],
            fault_mode=faults[i % len(faults)],
            sensor_noise_mode="ati_v3",
            noise_scale=1.0,
        )
        for i in range(num_envs)
    ]
    return s1, s1[1:] + s1[:1]


def _make_actions(num_envs: int, step_idx: int) -> list[dict[str, Any]]:
    return [{"discrete_action": (i + step_idx) % 6, "continuous_params": [1.0, 1.0]} for i in range(num_envs)]


def _max_obs_diff(a_list: list[dict[str, Any]], b_list: list[dict[str, Any]]) -> float:
    mx = 0.0
    for oa, ob in zip(a_list, b_list):
        for k, va in oa.items():
            vb = ob[k]
            if isinstance(va, np.ndarray) and np.issubdtype(va.dtype, np.number):
                d = float(np.max(np.abs(va.astype(np.float64) - vb.astype(np.float64))))
                if d > mx:
                    mx = d
    return mx


def _rss_baseline(pool: ZeroTorchParallelEnvPool) -> float:
    tot = 0.0
    for p in pool._procs:
        try:
            tot += psutil.Process(p.pid).memory_info().rss / (1024.0 * 1024.0)
        except psutil.Error:
            pass
    return tot


def _run_pool_cfg(name: str, pool, s1, s2, n_steps1: int = 12, n_steps2: int = 5):
    is_base = isinstance(pool, ZeroTorchParallelEnvPool)
    rss_fn = (lambda: _rss_baseline(pool)) if is_base else pool._sum_rss_mb
    rss_start = rss_fn()
    t0 = time.perf_counter()
    o1, _ = pool.reset_batch(s1)
    reset1_s = time.perf_counter() - t0
    rss_r1 = rss_fn()

    t1 = time.perf_counter()
    last_o1, last_r1, last_d1 = o1, [0.0] * len(s1), [False] * len(s1)
    for st in range(n_steps1):
        last_o1, last_r1, last_d1, _ = pool.step_batch(_make_actions(len(s1), st))
    step1_s = time.perf_counter() - t1
    rss_s1 = rss_fn()

    t2 = time.perf_counter()
    o2, _ = pool.reset_batch(s2)
    reset2_s = time.perf_counter() - t2
    rss_r2 = rss_fn()

    t3 = time.perf_counter()
    last_o2, last_r2, last_d2 = o2, [0.0] * len(s2), [False] * len(s2)
    for st in range(n_steps2):
        last_o2, last_r2, last_d2, _ = pool.step_batch(_make_actions(len(s2), st + 3))
    step2_s = time.perf_counter() - t3
    rss_s2 = rss_fn()

    if is_base:
        z_ok = all(not x["torch_loaded"] for x in pool.verify_workers_zero_torch())
        hits, misses = 0, len(s1) + len(s2)
    else:
        ps = pool.ping_stats()
        z_ok, hits, misses = ps["zero_torch_ok"], ps["cache_hits"], ps["cache_misses"]
    peak_rss = max(rss_start, rss_r1, rss_s1, rss_r2, rss_s2)
    tot_steps = (n_steps1 + n_steps2) * len(s1)
    stats = {
        "name": name,
        "zero_torch_ok": z_ok,
        "startup_rss_mb": round(rss_start, 2),
        "post_reset1_rss_mb": round(rss_r1, 2),
        "peak_rss_mb": round(peak_rss, 2),
        "reset1_ms": round(reset1_s * 1000.0, 1),
        "reset2_ms": round(reset2_s * 1000.0, 1),
        "steps_per_s": round(tot_steps / max(step1_s + step2_s, 1e-6), 2),
        "step_wall_ms": round((step1_s + step2_s) * 1000.0, 1),
        "cache_hits": hits,
        "cache_misses": misses,
    }
    return stats, (last_o1, last_r1, last_d1, last_o2, last_r2, last_d2)


def _bench_flat_rollout(sample_obs: dict[str, Any], t_len: int = 64, nw: int = 12) -> dict[str, Any]:
    keys = [k for k, v in sample_obs.items() if isinstance(v, np.ndarray)]
    # 1. Baseline nested list[list[dict]] + np.empty assembly
    t0 = time.perf_counter()
    roll = [[{k: sample_obs[k].copy() for k in keys} for _ in range(nw)] for _ in range(t_len)]
    assembled = {}
    for k in keys:
        arr = np.empty((nw, t_len, *sample_obs[k].shape), dtype=sample_obs[k].dtype)
        for wi in range(nw):
            for ti in range(t_len):
                arr[wi, ti] = roll[ti][wi][k]
        assembled[k] = arr
    nested_ms = (time.perf_counter() - t0) * 1000.0
    nested_mb = sum(a.nbytes for a in assembled.values()) / (1024.0 * 1024.0)

    # 2. Pre-allocated flat contiguous buffer (+ FP16 affinity_bias option)
    flat_f32 = {k: np.empty((nw, t_len, *sample_obs[k].shape), dtype=sample_obs[k].dtype) for k in keys}
    flat_f16 = {
        k: np.empty((nw, t_len, *sample_obs[k].shape), dtype=(np.float16 if k == "affinity_bias" else sample_obs[k].dtype))
        for k in keys
    }
    t1 = time.perf_counter()
    for ti in range(t_len):
        for wi in range(nw):
            for k in keys:
                flat_f32[k][wi, ti] = sample_obs[k]
    flat_ms = (time.perf_counter() - t1) * 1000.0
    t2 = time.perf_counter()
    for ti in range(t_len):
        for wi in range(nw):
            for k in keys:
                flat_f16[k][wi, ti] = sample_obs[k]
    flat16_ms = (time.perf_counter() - t2) * 1000.0
    mb_f32 = sum(a.nbytes for a in flat_f32.values()) / (1024.0 * 1024.0)
    mb_f16 = sum(a.nbytes for a in flat_f16.values()) / (1024.0 * 1024.0)
    aff_err = 0.0
    if "affinity_bias" in sample_obs:
        aff = sample_obs["affinity_bias"]
        aff_err = float(np.max(np.abs(aff.astype(np.float32) - aff.astype(np.float16).astype(np.float32))))
    return {
        "nested_mb": round(nested_mb, 3),
        "flat_f32_mb": round(mb_f32, 3),
        "flat_f16_aff_mb": round(mb_f16, 3),
        "nested_ms": round(nested_ms, 2),
        "flat_f32_ms": round(flat_ms, 2),
        "flat_f16_aff_ms": round(flat16_ms, 2),
        "aff_fp16_max_err": round(aff_err, 6),
        "aff_saved_pct": round((1.0 - mb_f16 / max(mb_f32, 1e-9)) * 100.0, 2),
    }


def main() -> None:
    num_envs = 12
    s1, s2 = _build_specs(num_envs)
    results: list[dict[str, Any]] = []

    print("=== [1] BASELINE 12x1 ZeroTorchParallelEnvPool ===")
    base_pool = ZeroTorchParallelEnvPool(num_workers=num_envs, max_maze_steps=90, max_screw_steps=56)
    try:
        base_stats, base_ref = _run_pool_cfg("baseline_12x1", base_pool, s1, s2)
    finally:
        base_pool.close()
    print(base_stats)
    results.append(base_stats)
    flat_stats = _bench_flat_rollout(base_ref[0][0], t_len=64, nw=num_envs)
    print("\n=== [2] FLAT ROLLOUT BUFFER (T=64, W=12) ===")
    print(flat_stats)

    cfgs = [
        ("hybrid_1x12_nocache", 1, 12, False),
        ("hybrid_1x12_cache", 1, 12, True),
        ("hybrid_2x6_cache", 2, 6, True),
        ("hybrid_4x3_cache", 4, 3, True),
    ]
    print("\n=== [3] HYBRID SHARED-MJMODEL ZERO-TORCH POOLS ===")
    for name, np_cnt, tp_cnt, use_cache in cfgs:
        pool = HybridZeroTorchPool(np_cnt, tp_cnt, use_cache=use_cache, max_models=24)
        try:
            st, outs = _run_pool_cfg(name, pool, s1, s2)
        finally:
            pool.close()
        d_o1 = _max_obs_diff(base_ref[0], outs[0])
        d_o2 = _max_obs_diff(base_ref[3], outs[3])
        d_r = max(
            max(abs(a - b) for a, b in zip(base_ref[1], outs[1])),
            max(abs(a - b) for a, b in zip(base_ref[4], outs[4])),
        )
        dm = (base_ref[2] == outs[2]) and (base_ref[5] == outs[5])
        st["max_obs_diff"] = round(max(d_o1, d_o2), 9)
        st["max_rew_diff"] = round(d_r, 9)
        st["done_match"] = dm
        st["rss_saved_pct"] = round((1.0 - st["peak_rss_mb"] / base_stats["peak_rss_mb"]) * 100.0, 2)
        print(st)
        assert st["zero_torch_ok"], f"torch leaked in {name}"
        assert st["max_obs_diff"] < 1e-6 and st["max_rew_diff"] < 1e-6 and dm, f"Parity failed in {name}: {st}"
        results.append(st)

    out = {"pools": results, "flat_rollout": flat_stats}
    out_path = ROOT / "docs" / "bench_phase2_mujoco_pool.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\n[ALL PHASE 2 MUJOCO POOL BENCHMARKS PASSED] Saved -> {out_path}")


if __name__ == "__main__":
    main()
