"""Phase 2 stress benchmark: dev_30_39 120-ep + wrist_swap bounded-LRU pool and 4.5 GiB RSS guard."""
from __future__ import annotations

import json
from multiprocessing.connection import Listener
import os
import pathlib
import pickle
import secrets
import subprocess
import sys
import time
from typing import Any

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"

import numpy as np
import psutil
import torch

torch.set_num_threads(1)
torch.set_num_interop_threads(1)

V5_PATHS = [
    "C:/Users/77665/Desktop/v5_screw_maze_lab/experiment/V5/B/1218_WorkV5_B1_BlindMazeScrewAssembly/src",
    "C:/Users/77665/Desktop/v5_screw_maze_lab",
    "C:/Users/77665/Desktop/v5_screw_maze_lab/src",
]
os.environ["PYTHONPATH"] = os.pathsep.join(V5_PATHS)
for _p in reversed(V5_PATHS):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from workv5_b1.learning.belief_bridge import UnifiedCCPNBeliefSlot
from workv5_b1.learning.eval_v3_suite import (
    build_eval_episode_specs,
    load_l1_frozen_belief_prior,
    load_v3_checkpoint,
)
from workv5_b1.models.maze_screw_scene import MazeScrewFixtureConfig

ROOT = pathlib.Path(__file__).resolve().parents[2]
WORKER_SCRIPT = str(pathlib.Path(__file__).resolve().parent / "hybrid_mujoco_worker.py")
CKPT_PATH = pathlib.Path("G:/v1_ghost_lab_archive/workv5_b1_v3_ccpn_assembly/fpga_stage1_readonly_demo/bc_ccpn_full_s29_readonly.pt")
TEL_PATH = pathlib.Path("G:/v1_ghost_lab_archive/workv5_b1_v3_ccpn_assembly/v32_pilot_host_telemetry.json")
HARD_RSS_MIB = 4608.0
SOFT_RSS_MIB = 3840.0


class StressZeroTorchPool:
    def __init__(self, num_procs: int, threads_per_proc: int, use_cache: bool, max_models: int = 8) -> None:
        self.num_procs = num_procs
        self.threads_per_proc = threads_per_proc
        self.num_workers = num_procs * threads_per_proc
        self.use_cache = use_cache
        self.max_models = max_models
        self.rss_guard_triggers = 0
        self.peak_total_rss_mib = 0.0
        self._main_proc = psutil.Process(os.getpid())
        authkey = secrets.token_bytes(16)
        self._listener = Listener(family="AF_PIPE", authkey=authkey)
        address = str(self._listener.address)
        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = ""
        env["OMP_NUM_THREADS"] = "1"
        env["MKL_NUM_THREADS"] = "1"
        env["OPENBLAS_NUM_THREADS"] = "1"
        self._procs = [
            subprocess.Popen(
                [sys.executable, WORKER_SCRIPT, str(pid), address, authkey.hex(),
                 str(threads_per_proc), "1" if use_cache else "0", str(max_models), "90", "56"],
                env=env,
            )
            for pid in range(num_procs)
        ]
        self._conns: list[Any] = [None] * num_procs
        for _ in range(num_procs):
            c = self._listener.accept()
            tag, info = c.recv()
            assert tag == "hello" and not info["torch_loaded"]
            self._conns[int(info["proc_id"])] = c

    def total_python_rss_mib(self) -> float:
        tot = self._main_proc.memory_info().rss
        for p in self._procs:
            try:
                tot += psutil.Process(p.pid).memory_info().rss
            except psutil.Error:
                pass
        mib = tot / (1024.0 * 1024.0)
        if mib > self.peak_total_rss_mib:
            self.peak_total_rss_mib = mib
        return mib

    def enforce_rss_guard(self) -> float:
        mib = self.total_python_rss_mib()
        if self.use_cache and mib >= SOFT_RSS_MIB:
            target = 0 if mib >= 4250.0 else 1
            for c in self._conns:
                c.send(("trim_cache", target))
            for c in self._conns:
                st, _ = c.recv()
                assert st == "trimmed"
            self.rss_guard_triggers += 1
            mib = self.total_python_rss_mib()
        return mib

    def ping_stats(self) -> dict[str, Any]:
        for c in self._conns:
            c.send(("ping", None))
        items = [c.recv()[1] for c in self._conns]
        return {
            "zero_torch_ok": all(not x["torch_loaded"] for x in items),
            "cache_hits": sum(int(x["cache_hits"]) for x in items),
            "cache_misses": sum(int(x["cache_misses"]) for x in items),
            "evictions": sum(int(x["evictions"]) for x in items),
            "cache_size_total": sum(int(x["cache_size"]) for x in items),
        }

    def reset_batch(self, cfgs: list[Any], modes: list[str] | None = None):
        t = self.threads_per_proc
        for i, c in enumerate(self._conns):
            m_sl = None if modes is None else modes[i * t : (i + 1) * t]
            c.send(("reset_group", (cfgs[i * t : (i + 1) * t], m_sl)))
        ol_all, il_all = [], []
        for c in self._conns:
            st, (ol, il) = c.recv()
            assert st == "ok", f"reset failed: {st}"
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
            assert st == "ok", f"step failed: {st}"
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


def _bench_flat_rollout_fp32(sample_step_dict: dict[str, np.ndarray], horizon: int = 64, n_env: int = 12) -> dict[str, Any]:
    keys = list(sample_step_dict.keys())
    step_list = [sample_step_dict for _ in range(n_env)]
    t0 = time.perf_counter()
    for _ in range(4):
        nested = [{k: v for k, v in sd.items()} for _ in range(horizon) for sd in step_list]
        stacked_nested = {k: np.stack([nested[t * n_env + w][k] for t in range(horizon) for w in range(n_env)], axis=0) for k in keys}
    nested_ms = (time.perf_counter() - t0) * 1000.0 / 4.0

    buf = {k: np.empty((horizon, n_env, *sample_step_dict[k].shape), dtype=sample_step_dict[k].dtype) for k in keys}
    t1 = time.perf_counter()
    for _ in range(4):
        for t in range(horizon):
            for w in range(n_env):
                sd = step_list[w]
                for k in keys:
                    buf[k][t, w] = sd[k]
    flat_ms = (time.perf_counter() - t1) * 1000.0 / 4.0
    total_bytes = sum(arr.nbytes for arr in buf.values())
    assert tuple(buf["affinity_bias"].shape) == (horizon, n_env, 40, 44)
    assert buf["affinity_bias"].dtype == np.float32
    _ = stacked_nested
    return {
        "horizon": horizon,
        "num_workers": n_env,
        "nested_ms": round(nested_ms, 3),
        "flat_f32_ms": round(flat_ms, 3),
        "speedup": round(nested_ms / max(flat_ms, 1e-6), 2),
        "buffer_mib": round(total_bytes / (1024.0 * 1024.0), 3),
        "affinity_bias_shape": list(buf["affinity_bias"].shape),
    }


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


def _make_actions(n_env: int, step_idx: int) -> list[dict[str, Any]]:
    return [{"discrete_action": (i + step_idx) % 6, "continuous_params": [1.0, 1.0]} for i in range(n_env)]


def _run_cfg(name: str, pool: StressZeroTorchPool, cfgs: list[MazeScrewFixtureConfig], steps_per_wave: int = 6):
    n_env = pool.num_workers
    full_waves = [cfgs[i * n_env : (i + 1) * n_env] for i in range(10)]
    revisit_waves = full_waves[:4]
    ws_waves = full_waves[:4]
    pool.total_python_rss_mib()
    max_pkl, aff_absent, wf_ok = 0, True, True
    snaps: dict[str, Any] = {}
    t_full0, full_steps = time.perf_counter(), 0
    for wi, wcfgs in enumerate(full_waves + revisit_waves):
        obs, _ = pool.reset_batch(wcfgs, modes=["full"] * n_env)
        pool.enforce_rss_guard()
        if wi == 0:
            for o in obs:
                aff_absent = aff_absent and ("affinity_bias" not in o)
                wf_ok = wf_ok and (tuple(o["waveform_50hz"].shape) == (80, 24))
                max_pkl = max(max_pkl, len(pickle.dumps(o, protocol=pickle.HIGHEST_PROTOCOL)))
        for st in range(steps_per_wave):
            obs, rew, done, _ = pool.step_batch(_make_actions(n_env, st + wi))
            full_steps += n_env
        pool.enforce_rss_guard()
        if wi in (0, 13):
            snaps[f"full_w{wi}"] = (obs, rew, done)
    full_sec = time.perf_counter() - t_full0
    t_ws0, ws_steps = time.perf_counter(), 0
    for wi, wcfgs in enumerate(ws_waves):
        pool.reset_batch(wcfgs, modes=["wrist_swap"] * n_env)
        pool.enforce_rss_guard()
        for st in range(steps_per_wave):
            obs, rew, done, _ = pool.step_batch(_make_actions(n_env, st + 50 + wi))
            ws_steps += n_env
        pool.enforce_rss_guard()
        if wi == 0:
            snaps["ws_w0"] = (obs, rew, done)
    ws_sec = time.perf_counter() - t_ws0
    pstat = pool.ping_stats()
    assert pstat["zero_torch_ok"], f"{name} loaded torch in worker!"
    assert aff_absent and wf_ok and max_pkl <= 16384, f"{name} IPC contract failed: pkl={max_pkl}"
    total_sec, total_steps = full_sec + ws_sec, full_steps + ws_steps
    res = {
        "name": name,
        "num_procs": pool.num_procs,
        "threads_per_proc": pool.threads_per_proc,
        "use_cache": pool.use_cache,
        "max_models": pool.max_models,
        "zero_torch_ok": pstat["zero_torch_ok"],
        "peak_total_rss_mib": round(pool.peak_total_rss_mib, 2),
        "under_hard_4608_mib": bool(pool.peak_total_rss_mib <= HARD_RSS_MIB),
        "rss_guard_triggers": pool.rss_guard_triggers,
        "cache_hits": pstat["cache_hits"],
        "cache_misses": pstat["cache_misses"],
        "evictions": pstat["evictions"],
        "cache_size_total": pstat["cache_size_total"],
        "full_steps_per_s": round(full_steps / max(full_sec, 1e-6), 2),
        "ws_steps_per_s": round(ws_steps / max(ws_sec, 1e-6), 2),
        "overall_steps_per_s": round(total_steps / max(total_sec, 1e-6), 2),
        "full_sec": round(full_sec, 3),
        "ws_sec": round(ws_sec, 3),
        "max_worker_obs_pickle_bytes": max_pkl,
        "affinity_bias_absent_in_worker": aff_absent,
        "waveform_50hz_shape_ok": wf_ok,
    }
    return res, snaps


def main() -> None:
    specs = build_eval_episode_specs("dev_30_39")
    assert len(specs) == 120, f"Expected 120 dev_30_39 specs, got {len(specs)}"
    assert all(not (468 <= int(s["seed"]) <= 483) for s in specs), "Blind test domain forbidden!"
    cfgs = [MazeScrewFixtureConfig(**s) for s in specs]
    tel = json.loads(TEL_PATH.read_text(encoding="utf-8"))
    peer_peak_rss = float(tel["peak_total_python_rss_mib"])
    _, normalizer, _, _ = load_v3_checkpoint(CKPT_PATH, torch.device("cpu"))
    prior = load_l1_frozen_belief_prior("cpu")
    slot = UnifiedCCPNBeliefSlot(prior)
    configs = [
        ("baseline_12x1_nocache", 12, 1, False, 0),
        ("mp_12x1_lru2", 12, 1, True, 2),
        ("mp_12x1_lru8", 12, 1, True, 8),
        ("mp_6x2_lru16", 6, 2, True, 16),
    ]
    results: list[dict[str, Any]] = []
    base_snaps: dict[str, Any] | None = None
    base_sps = 0.0
    sample_step_dict: dict[str, np.ndarray] | None = None
    for name, np_cnt, nt_cnt, use_cache, max_m in configs:
        pool = StressZeroTorchPool(np_cnt, nt_cnt, use_cache=use_cache, max_models=max_m)
        try:
            res, snaps = _run_cfg(name, pool, cfgs, steps_per_wave=6)
        finally:
            pool.close()
        if sample_step_dict is None:
            raw_o0 = snaps["full_w0"][0][0]
            slot.reset(raw_o0)
            sample_step_dict = slot.build_step_dict(raw_o0, normalizer)
            assert tuple(sample_step_dict["affinity_bias"].shape) == (40, 44)
        if base_snaps is None:
            base_snaps, base_sps = snaps, res["overall_steps_per_s"]
            res["throughput_ratio_vs_baseline"] = 1.0
            res["parity"] = {"full_w0_obs": 0.0, "full_w13_obs": 0.0, "ws_w0_obs": 0.0, "max_rew_diff": 0.0, "done_match": True}
        else:
            d0 = _max_obs_diff(base_snaps["full_w0"][0], snaps["full_w0"][0])
            d13 = _max_obs_diff(base_snaps["full_w13"][0], snaps["full_w13"][0])
            dw = _max_obs_diff(base_snaps["ws_w0"][0], snaps["ws_w0"][0])
            mr = max(max(abs(a - b) for a, b in zip(base_snaps[k][1], snaps[k][1])) for k in ("full_w0", "full_w13", "ws_w0"))
            dm = all(base_snaps[k][2] == snaps[k][2] for k in ("full_w0", "full_w13", "ws_w0"))
            res["throughput_ratio_vs_baseline"] = round(res["overall_steps_per_s"] / max(base_sps, 1e-6), 3)
            res["parity"] = {"full_w0_obs": d0, "full_w13_obs": d13, "ws_w0_obs": dw, "max_rew_diff": mr, "done_match": dm}
            assert d0 == 0.0 and d13 == 0.0 and dw == 0.0 and mr == 0.0 and dm, f"{name} parity mismatch: {res['parity']}"
        res["rss_delta_vs_pilot_mib"] = round(res["peak_total_rss_mib"] - peer_peak_rss, 2)
        results.append(res)
        print(f"  {name:22s}: rss={res['peak_total_rss_mib']:.1f}MiB sps={res['overall_steps_per_s']:.2f} ({res['throughput_ratio_vs_baseline']:.2f}x) hits={res['cache_hits']} miss={res['cache_misses']} evict={res['evictions']} guard={res['rss_guard_triggers']}")
    assert sample_step_dict is not None
    flat_rep = _bench_flat_rollout_fp32(sample_step_dict, horizon=64, n_env=12)
    out = {
        "dev_30_39_episodes": len(cfgs),
        "hard_rss_ceiling_mib": HARD_RSS_MIB,
        "soft_rss_trigger_mib": SOFT_RSS_MIB,
        "peer_v32_pilot_peak_rss_mib": peer_peak_rss,
        "empirical_mjmodel_rss_mib_formula": "3187 + 31.3 * (num_procs * live_models_per_proc)",
        "main_process_affinity_bias_shape": list(sample_step_dict["affinity_bias"].shape),
        "flat_rollout_fp32": flat_rep,
        "configs": results,
        "all_lru_under_hard_limit": all(r["under_hard_4608_mib"] for r in results if r["use_cache"]),
    }
    out_path = ROOT / "docs" / "bench_phase2_dev30_39_stress.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"[DONE] Saved -> {out_path}")
    assert out["all_lru_under_hard_limit"], "LRU config exceeded 4608 MiB hard RSS ceiling!"


if __name__ == "__main__":
    main()
