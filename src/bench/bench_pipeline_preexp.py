"""Six concrete pre-experiments for modular fpga_torch.pipeline + WorkV5 acceleration."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import copy
import json
import os
from pathlib import Path
import sys
import time
from typing import Any

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"

import numpy as np
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src" / "bench"))

V5_PATHS = [
    "C:/Users/77665/Desktop/v5_screw_maze_lab/experiment/V5/B/1218_WorkV5_B1_BlindMazeScrewAssembly/src",
    "C:/Users/77665/Desktop/v5_screw_maze_lab",
    "C:/Users/77665/Desktop/v5_screw_maze_lab/src",
]
os.environ["PYTHONPATH"] = os.pathsep.join(V5_PATHS)
for _p in reversed(V5_PATHS):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from fpga_torch import AsyncAnchorRunner, CompactSubgraph, FpgaDevice, offload_ccpn_anchor, offload_module, sync_model_weights
from preexp_fast_ops import (
    ANCHOR_SCALAR_KEYS,
    CpuMirrorPolicySync,
    DualStreamPinnedPrefetcher,
    FlatRolloutBuffer,
    FrozenAnchorCache,
    fast_build_step_dict_batched,
    ppo_update_chunks_fast,
    sample_pool_rss_mib,
)
from workv5_b1.env.parallel_env_pool import ZeroTorchParallelEnvPool
from workv5_b1.learning.belief_bridge import UnifiedCCPNBeliefSlot
from workv5_b1.learning.eval_v3_suite import (
    build_eval_episode_specs,
    load_l1_frozen_belief_prior,
    load_v3_checkpoint,
)
from workv5_b1.learning.policy_ops import advance_belief_with_model, compute_aux_targets, sample_policy_action, stack_step_dicts
from workv5_b1.learning.train_v3_bc import _bc_batch_loss, _prepack_episodes, _slice_prepacked
from workv5_b1.learning.train_v3_ppo import _compute_gae, _ppo_update_chunks

ARCHIVE_DIR = Path("G:/v1_ghost_lab_archive/workv5_b1_v3_ccpn_assembly")
CKPT = ARCHIVE_DIR / "fpga_stage1_readonly_demo/bc_ccpn_full_s29_readonly.pt"
OUT_JSON = ROOT / "docs/bench_pipeline_preexp.json"
PYNQ_HOST, PYNQ_PORT = "192.168.2.99", 5001
RSS_HARD_CAP_MIB = 4608.0


def _safe_dev_cfgs(n: int = 24) -> list[Any]:
    from workv5_b1.models.maze_screw_scene import MazeScrewFixtureConfig

    valid_f = set(MazeScrewFixtureConfig.__dataclass_fields__.keys())
    specs = build_eval_episode_specs("dev_30_39")
    cfgs = []
    for sp in specs[:n]:
        cfg = MazeScrewFixtureConfig(**{k: v for k, v in sp.items() if k in valid_f}) if isinstance(sp, dict) else sp
        assert int(cfg.seed) < 40, f"Blind test guard triggered: seed={cfg.seed}"
        cfgs.append(cfg)
    return cfgs


def _new_ppo_buf(t_roll: int, nw: int) -> dict[str, np.ndarray]:
    return {
        "disc": np.zeros((t_roll, nw), dtype=np.int64),
        "sub": np.zeros((t_roll, nw), dtype=np.int64),
        "cont": np.zeros((t_roll, nw, 4), dtype=np.float32),
        "old_lp": np.zeros((t_roll, nw), dtype=np.float32),
        "val_r": np.zeros((t_roll, nw), dtype=np.float32),
        "val_cs": np.zeros((t_roll, nw), dtype=np.float32),
        "val_cf": np.zeros((t_roll, nw), dtype=np.float32),
        "rew": np.zeros((t_roll, nw), dtype=np.float32),
        "cs": np.zeros((t_roll, nw), dtype=np.float32),
        "cf": np.zeros((t_roll, nw), dtype=np.float32),
        "done": np.zeros((t_roll, nw), dtype=np.float32),
        "ep_start": np.zeros((t_roll, nw), dtype=bool),
        "cmode": np.zeros((t_roll, nw), dtype=np.int64),
        "y_comp": np.zeros((t_roll, nw), dtype=np.float32),
        "y_fault": np.zeros((t_roll, nw), dtype=np.float32),
        "wc_prev": np.ones((t_roll, nw), dtype=np.float32),
        "tc_prev": np.ones((t_roll, nw), dtype=np.float32),
        "wf_prev": np.ones((t_roll, nw), dtype=np.float32),
        "tf_prev": np.ones((t_roll, nw), dtype=np.float32),
    }


def _max_dict_diff(ref: dict[str, np.ndarray], cand: dict[str, np.ndarray]) -> tuple[float, str, bool]:
    worst, worst_k, has_nan = 0.0, "", False
    assert set(ref.keys()) == set(cand.keys()), f"Key mismatch: {set(ref.keys()) ^ set(cand.keys())}"
    for k in ref:
        a = np.asarray(ref[k], dtype=np.float64)
        b = np.asarray(cand[k], dtype=np.float64)
        if np.isnan(b).any() or np.isinf(b).any():
            has_nan = True
        d = float(np.max(np.abs(a - b))) if a.size else 0.0
        if d > worst:
            worst, worst_k = d, k
    return worst, worst_k, has_nan


def _cosine(a: torch.Tensor, b: torch.Tensor) -> float:
    x, y = a.detach().float().reshape(-1), b.detach().float().reshape(-1)
    return float(torch.nn.functional.cosine_similarity(x.unsqueeze(0), y.unsqueeze(0)).item())


def _run_preexp1_belief_ops(prior: Any, normalizer: Any, cfgs: list[Any]) -> dict[str, Any]:
    from workv5_b1.env.atomic_maze_screw_env import BlindMazeScrewAtomicEnv

    print("[Pre-Exp 1] Belief & feature ops...", flush=True)
    env = BlindMazeScrewAtomicEnv()
    obs_list, slots = [], []
    for i in range(12):
        o, _ = env.reset(cfgs[i])
        sl = UnifiedCCPNBeliefSlot(prior)
        sl.reset(o)
        obs_list.append(o)
        slots.append(sl)
    # Also prepare Stage 1 synthetic check using same slot state with stage=1
    obs_s1 = copy.deepcopy(obs_list[0])
    obs_s1["stage"] = 1
    obs_s1["screw_steps"] = 2
    ref_s0 = [slots[i].build_step_dict(obs_list[i], normalizer) for i in range(12)]
    caches: list[Any] = [None] * 12
    cand_s0 = fast_build_step_dict_batched(slots, obs_list, normalizer, caches)
    d0, k0, nan0 = max((_max_dict_diff(ref_s0[i], cand_s0[i]) for i in range(12)), key=lambda x: x[0])
    ref_s1 = slots[0].build_step_dict(obs_s1, normalizer)
    c1_a = fast_build_step_dict_batched([slots[0]], [obs_s1], normalizer, caches)[0]
    c1_b = fast_build_step_dict_batched([slots[0]], [obs_s1], normalizer, caches)[0]
    d1a, k1a, nan1a = _max_dict_diff(ref_s1, c1_a)
    d1b, k1b, nan1b = _max_dict_diff(ref_s1, c1_b)
    # Latency: 12x baseline vs 12x batched Stage 0 vs 12x cached Stage 1
    t0 = time.perf_counter()
    for _ in range(10):
        _ = [slots[i].build_step_dict(obs_list[i], normalizer) for i in range(12)]
    base_ms = (time.perf_counter() - t0) * 1e3 / 10.0
    t0 = time.perf_counter()
    for _ in range(10):
        _ = fast_build_step_dict_batched(slots, obs_list, normalizer, None)
    batched_s0_ms = (time.perf_counter() - t0) * 1e3 / 10.0
    s1_obs12 = [copy.deepcopy(obs_s1) for _ in range(12)]
    caches12: list[Any] = [None] * 12
    _ = fast_build_step_dict_batched(slots, s1_obs12, normalizer, caches12)
    t0 = time.perf_counter()
    for _ in range(10):
        _ = fast_build_step_dict_batched(slots, s1_obs12, normalizer, caches12)
    cached_s1_ms = (time.perf_counter() - t0) * 1e3 / 10.0
    # 12x slot.update(stage0): 1t vs ThreadPoolExecutor(2/4)
    step_obs = []
    for i in range(12):
        env.reset(cfgs[i])
        no, _, _, _ = env.step({"discrete_action": 0, "continuous_params": [1.0, 1.0]})
        step_obs.append(no)
    upd_lat = {}
    for nt in (1, 2, 4):
        sl_cp = [UnifiedCCPNBeliefSlot(prior) for _ in range(12)]
        for i in range(12):
            sl_cp[i].reset(obs_list[i])
        t0 = time.perf_counter()
        if nt == 1:
            for i in range(12):
                sl_cp[i].update(step_obs[i])
        else:
            with ThreadPoolExecutor(max_workers=nt) as ex:
                list(ex.map(lambda i: sl_cp[i].update(step_obs[i]), range(12)))
        upd_lat[f"threads_{nt}"] = round((time.perf_counter() - t0) * 1e3, 3)
    # Profile ContinuousBeliefModel.conditioner.event_encoder & CrossAttention.ff CPU vs GPU vs FPGA
    cond = prior.conditioner
    x_ev = torch.randn(12, 19)
    ev_cpu = copy.deepcopy(cond.event_encoder).cpu().eval()
    ev_gpu = copy.deepcopy(cond.event_encoder).cuda().eval()
    with torch.no_grad():
        ref_ev = ev_cpu(x_ev)
        ev_gpu(x_ev.cuda()); torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(30):
            ev_cpu(x_ev)
        ev_cpu_ms = (time.perf_counter() - t0) * 1e3 / 30.0
        t0 = time.perf_counter()
        for _ in range(30):
            _ = ev_gpu(x_ev.cuda()).cpu()
            torch.cuda.synchronize()
        ev_gpu_ms = (time.perf_counter() - t0) * 1e3 / 30.0
    ev_fpga_ms, ev_fpga_cos = None, None
    try:
        with FpgaDevice(PYNQ_HOST, PYNQ_PORT, timeout=5.0) as dev:
            ev_fpga = CompactSubgraph.from_sequential(copy.deepcopy(ev_cpu), dev, fallback_on_error=True)
            with torch.no_grad():
                _ = ev_fpga(x_ev)
                t0 = time.perf_counter()
                for _ in range(10):
                    y_f = ev_fpga(x_ev)
                ev_fpga_ms = round((time.perf_counter() - t0) * 1e3 / 10.0, 3)
                ev_fpga_cos = round(_cosine(ref_ev, y_f), 6)
    except Exception as exc:
        ev_fpga_ms = f"err:{exc}"
    return {
        "max_abs_diff_s0": d0, "worst_key_s0": k0, "has_nan_s0": nan0,
        "max_abs_diff_s1_first": d1a, "worst_key_s1_first": k1a, "has_nan_s1_first": nan1a,
        "max_abs_diff_s1_cached": d1b, "worst_key_s1_cached": k1b, "has_nan_s1_cached": nan1b,
        "build_12_baseline_ms": round(base_ms, 3),
        "build_12_batched_s0_ms": round(batched_s0_ms, 3),
        "build_12_cached_s1_ms": round(cached_s1_ms, 3),
        "speedup_s0_x": round(base_ms / max(batched_s0_ms, 1e-6), 2),
        "speedup_s1_x": round(base_ms / max(cached_s1_ms, 1e-6), 2),
        "slot_update_12_ms": upd_lat,
        "l1_event_enc_b12_cpu_ms": round(ev_cpu_ms, 3),
        "l1_event_enc_b12_gpu_ms": round(ev_gpu_ms, 3),
        "l1_event_enc_b12_fpga_ms": ev_fpga_ms,
        "l1_event_enc_b12_fpga_cos": ev_fpga_cos,
    }


def _run_preexp2_routing_matrix(model_cpu: nn.Module, prior: Any, normalizer: Any, cfgs: list[Any]) -> dict[str, Any]:
    from workv5_b1.env.atomic_maze_screw_env import BlindMazeScrewAtomicEnv

    print("[Pre-Exp 2] Inference routing matrix...", flush=True)
    env = BlindMazeScrewAtomicEnv()
    obs, _ = env.reset(cfgs[0])
    sl = UnifiedCCPNBeliefSlot(prior)
    sl.reset(obs)
    sd = sl.build_step_dict(obs, normalizer)
    cuda = torch.device("cuda")
    cpu = torch.device("cpu")
    model_gpu = copy.deepcopy(model_cpu).to(cuda).eval()
    mirror = CpuMirrorPolicySync(copy.deepcopy(model_cpu).to(cpu))
    # Measure GPU -> CPU mirror sync cost (213,784 params)
    mirror.sync_from(model_gpu)
    t0 = time.perf_counter()
    for _ in range(20):
        mirror.sync_from(model_gpu)
    sync_ms = (time.perf_counter() - t0) * 1e3 / 20.0
    rows = []
    ping_ms = None
    with FpgaDevice(PYNQ_HOST, PYNQ_PORT, timeout=5.0) as dev:
        dev.ping()
        t0 = time.perf_counter()
        for _ in range(20):
            dev.ping()
        ping_ms = round((time.perf_counter() - t0) * 1e3 / 20.0, 3)
        model_fpga = copy.deepcopy(model_cpu).to(cpu).eval()
        rep = offload_ccpn_anchor(model_fpga, dev, fpga_max_rows=1024, keep_originals=True, fallback_on_error=True)
        for bsz in (1, 2, 4, 8, 12):
            sdicts = [sd] * bsz
            bc = stack_step_dicts(sdicts, cpu)
            hc = model_cpu.zero_hidden(bsz, cpu)
            hg = model_gpu.zero_hidden(bsz, cuda)
            with torch.no_grad():
                _ = model_cpu.forward_structured(bc, hc, use_wealth_barrier=True, use_bf16=False)
                t0 = time.perf_counter()
                for _ in range(10):
                    _ = model_cpu.forward_structured(bc, hc, use_wealth_barrier=True, use_bf16=False)
                t_cpu = (time.perf_counter() - t0) * 1e3 / 10.0
                bg0 = stack_step_dicts(sdicts, cuda)
                _ = model_gpu.forward_structured(bg0, hg, use_wealth_barrier=True, use_bf16=False)
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                for _ in range(10):
                    bg = stack_step_dicts(sdicts, cuda)
                    og, _, _ = model_gpu.forward_structured(bg, hg, use_wealth_barrier=True, use_bf16=False)
                    _ = og["maze_logits"].cpu()
                    torch.cuda.synchronize()
                t_gpu = (time.perf_counter() - t0) * 1e3 / 10.0
                _ = model_fpga.forward_structured(bc, hc, use_wealth_barrier=False, use_bf16=False)
                t0 = time.perf_counter()
                for _ in range(5):
                    _ = model_fpga.forward_structured(bc, hc, use_wealth_barrier=False, use_bf16=False)
                t_fpga = (time.perf_counter() - t0) * 1e3 / 5.0
            rows.append({
                "batch": bsz,
                "cpu_1t_ms": round(t_cpu, 3), "cpu_per_env_ms": round(t_cpu / bsz, 3),
                "gpu_e2e_ms": round(t_gpu, 3), "gpu_per_env_ms": round(t_gpu / bsz, 3),
                "fpga_compact_ms": round(t_fpga, 3), "fpga_per_env_ms": round(t_fpga / bsz, 3),
            })
    return {
        "ping_rtt_ms": ping_ms,
        "cpu_mirror_sync_ms": round(sync_ms, 3),
        "n_offloaded_subgraphs": len(getattr(rep, "replaced_layers", [])),
        "routing_matrix": rows,
    }


def _wait_ready_coalesced(pool: ZeroTorchParallelEnvPool, busy: list[int], tau_ms: float) -> list[tuple[int, Any]]:
    from multiprocessing.connection import wait as conn_wait

    if not busy:
        return []
    ready = pool.wait_ready(busy)
    if tau_ms <= 0.0 or len(ready) >= len(busy):
        return ready
    deadline = time.perf_counter() + tau_ms * 1e-3
    got = {wi for wi, _ in ready}
    while len(got) < len(busy):
        rem = deadline - time.perf_counter()
        if rem <= 0.0:
            break
        left = [wi for wi in busy if wi not in got]
        conns = {pool._conns[wi]: wi for wi in left}
        hit = conn_wait(list(conns.keys()), timeout=rem)
        if not hit:
            break
        for c in hit:
            wi = conns[c]
            st, data = c.recv()
            if st == "error":
                raise RuntimeError(f"Worker {wi} error: {data}")
            ready.append((wi, data))
            got.add(wi)
    return ready


def _run_pool_coalescing(pool: ZeroTorchParallelEnvPool, cfgs: list[Any], n_steps: int, tau_ms: float) -> dict[str, Any]:
    nw = pool.num_workers
    pool.reset_batch(cfgs[:nw], modes=["full"] * nw)
    act = {"discrete_action": 0, "continuous_params": [1.0, 1.0]}
    t_sent, lats, bszs = [0.0] * nw, [], []
    peak_rss = sample_pool_rss_mib(pool.worker_pids())
    t0 = time.perf_counter()
    if tau_ms < 0.0:
        done_steps = 0
        while done_steps < n_steps:
            ts = time.perf_counter()
            _, _, dones, _ = pool.step_batch([act] * nw)
            lats.extend([(time.perf_counter() - ts) * 1e3] * nw)
            bszs.append(nw)
            done_steps += nw
            for wi, d in enumerate(dones):
                if d:
                    pool.reset_one(wi, cfgs[wi % len(cfgs)], mode="full")
            if (done_steps // nw) % 6 == 0:
                peak_rss = max(peak_rss, sample_pool_rss_mib(pool.worker_pids()))
    else:
        sent_cnt = done_cnt = 0
        in_flight = ["step"] * nw
        for wi in range(nw):
            t_sent[wi] = time.perf_counter()
            pool.send_step(wi, act)
            sent_cnt += 1
        while any(s != "idle" for s in in_flight):
            busy = [wi for wi, s in enumerate(in_flight) if s != "idle"]
            ready = _wait_ready_coalesced(pool, busy, tau_ms)
            bszs.append(len(ready))
            for wi, payload in ready:
                if in_flight[wi] == "reset":
                    in_flight[wi] = "step" if sent_cnt < n_steps else "idle"
                    if in_flight[wi] == "step":
                        t_sent[wi] = time.perf_counter()
                        pool.send_step(wi, act)
                        sent_cnt += 1
                    continue
                _, _, d, _ = payload
                lats.append((time.perf_counter() - t_sent[wi]) * 1e3)
                done_cnt += 1
                if d:
                    in_flight[wi] = "reset"
                    pool.send_reset(wi, cfgs[(wi + done_cnt) % len(cfgs)], mode="full")
                elif sent_cnt < n_steps:
                    t_sent[wi] = time.perf_counter()
                    pool.send_step(wi, act)
                    sent_cnt += 1
                else:
                    in_flight[wi] = "idle"
            if done_cnt % 64 < nw:
                peak_rss = max(peak_rss, sample_pool_rss_mib(pool.worker_pids()))
    tot_s = time.perf_counter() - t0
    arr = np.asarray(lats, dtype=np.float64)
    return {
        "num_workers": nw, "tau_ms": tau_ms, "transitions": len(lats), "total_s": round(tot_s, 3),
        "env_steps_per_s": round(len(lats) / max(tot_s, 1e-6), 2), "mean_batch": round(float(np.mean(bszs)), 2),
        "lat_mean_ms": round(float(arr.mean()), 2), "lat_p50_ms": round(float(np.median(arr)), 2),
        "lat_p95_ms": round(float(np.percentile(arr, 95)), 2), "lat_max_ms": round(float(arr.max()), 2),
        "straggler_max_over_mean": round(float(arr.max() / max(arr.mean(), 1e-6)), 2),
        "peak_total_rss_mib": round(peak_rss, 2),
    }


def _run_preexp3_workers(cfgs: list[Any]) -> dict[str, Any]:
    print("[Pre-Exp 3] Worker scaling & async coalescing...", flush=True)
    res_12 = []
    with ZeroTorchParallelEnvPool(num_workers=12, max_screw_steps=56) as pool:
        zt12 = all(not x["torch_loaded"] for x in pool.verify_workers_zero_torch())
        for tau in (-1.0, 0.0, 3.0, 6.0):
            res_12.append(_run_pool_coalescing(pool, cfgs, 384, tau))
    scaling = [{"num_workers": 12, "zero_torch_ok": zt12, **res_12[1]}]
    max_safe_w = 12
    for nw in (16, 14):
        try:
            with ZeroTorchParallelEnvPool(num_workers=nw, max_screw_steps=56) as pool:
                zt = all(not x["torch_loaded"] for x in pool.verify_workers_zero_torch())
                r = _run_pool_coalescing(pool, cfgs, 384, 0.0)
                scaling.append({"num_workers": nw, "zero_torch_ok": zt, **r})
                if zt and r["peak_total_rss_mib"] < RSS_HARD_CAP_MIB and r["env_steps_per_s"] > scaling[0]["env_steps_per_s"]:
                    max_safe_w = nw
                    if nw == 16:
                        break
        except Exception as exc:
            scaling.append({"num_workers": nw, "error": str(exc)})
    return {"coalescing_12w": res_12, "scaling": scaling, "recommended_max_safe_workers": max_safe_w}


def _build_mixed_rollout_from_eps(eps: list[dict[str, Any]], t_roll: int = 64, nw: int = 12):
    usable = [e for e in eps if int(e["length"]) >= t_roll and int(e["seed"]) < 20][:nw]
    assert len(usable) == nw, f"Need {nw} eps of len>={t_roll}, got {len(usable)}"
    buf = _new_ppo_buf(t_roll, nw)
    flat_obs = FlatRolloutBuffer(t_roll, nw)
    roll_obs: list[list[dict[str, np.ndarray]]] = [[{} for _ in range(nw)] for _ in range(t_roll)]
    rng = np.random.default_rng(7)
    for w, ep in enumerate(usable):
        for t in range(t_roll):
            sd = {k: np.asarray(v[t].cpu().numpy() if isinstance(v, torch.Tensor) else v[t]) for k, v in ep["obs"].items()}
            roll_obs[t][w] = sd
            flat_obs.write_step(t, w, sd)
            buf["disc"][t, w] = int(ep["disc_act"][t])
            buf["sub"][t, w] = int(ep["sub_slot"][t])
            buf["cont"][t, w] = np.asarray(ep["cont_4"][t], dtype=np.float32)
            buf["cmode"][t, w] = int(ep["cmode"][t])
            buf["y_comp"][t, w] = float(ep["y_comp"][t])
            buf["y_fault"][t, w] = float(ep["y_fault"][t])
            buf["ep_start"][t, w] = t == 0
            buf["rew"][t, w] = float(rng.normal(0.0, 0.2))
            buf["old_lp"][t, w] = float(rng.uniform(-2.0, -0.2))
    zeros = np.zeros(nw, dtype=np.float32)
    buf["adv_rew"], buf["ret_rew"] = _compute_gae(buf["rew"], buf["val_r"], buf["done"], zeros)
    buf["adv_cs"], buf["ret_cs"] = _compute_gae(buf["cs"], buf["val_cs"], buf["done"], zeros)
    buf["adv_cf"], buf["ret_cf"] = _compute_gae(buf["cf"], buf["val_cf"], buf["done"], zeros)
    return roll_obs, flat_obs, buf


def _build_mixed_rollout_from_eps(eps: list[dict[str, Any]], t_roll: int = 64, nw: int = 12):
    usable = [e for e in eps if int(e["length"]) >= t_roll and int(e["seed"]) < 20][:nw]
    assert len(usable) == nw, f"Need {nw} eps of len>={t_roll}, got {len(usable)}"
    buf = _new_ppo_buf(t_roll, nw)
    flat_obs = FlatRolloutBuffer(t_roll, nw)
    roll_obs: list[list[dict[str, np.ndarray]]] = [[{} for _ in range(nw)] for _ in range(t_roll)]
    rng = np.random.default_rng(7)
    for w, ep in enumerate(usable):
        for t in range(t_roll):
            sd = {k: np.asarray(v[t].cpu().numpy() if isinstance(v, torch.Tensor) else v[t]) for k, v in ep["obs"].items()}
            roll_obs[t][w] = sd
            flat_obs.write_step(t, w, sd)
            buf["disc"][t, w], buf["sub"][t, w] = int(ep["disc_act"][t]), int(ep["sub_slot"][t])
            buf["cont"][t, w] = np.asarray(ep["cont_4"][t], dtype=np.float32)
            buf["cmode"][t, w] = int(ep["cmode"][t])
            buf["y_comp"][t, w], buf["y_fault"][t, w] = float(ep["y_comp"][t]), float(ep["y_fault"][t])
            buf["ep_start"][t, w] = t == 0
            buf["rew"][t, w] = float(rng.normal(0.0, 0.2))
            buf["old_lp"][t, w] = float(rng.uniform(-2.0, -0.2))
    zeros = np.zeros(nw, dtype=np.float32)
    buf["adv_rew"], buf["ret_rew"] = _compute_gae(buf["rew"], buf["val_r"], buf["done"], zeros)
    buf["adv_cs"], buf["ret_cs"] = _compute_gae(buf["cs"], buf["val_cs"], buf["done"], zeros)
    buf["adv_cf"], buf["ret_cf"] = _compute_gae(buf["cf"], buf["val_cf"], buf["done"], zeros)
    return roll_obs, flat_obs, buf


def _run_preexp4_ppo_parity(model_cpu: nn.Module, eps: list[dict[str, Any]]) -> dict[str, Any]:
    print("[Pre-Exp 4] PPO update & KL parity (Stage 0 + Stage 1)...", flush=True)
    cuda, cpu = torch.device("cuda"), torch.device("cpu")
    t_roll, nw = 64, 12
    roll_obs, flat_obs, buf = _build_mixed_rollout_from_eps(eps, t_roll, nw)
    s1_frac = float((flat_obs.data["stage"] == 1).mean())
    h_tw = np.zeros((t_roll, 1, nw, 64), dtype=np.float32)
    h_bc_tw = np.zeros((t_roll, 1, nw, 64), dtype=np.float32)
    roll_h = [torch.zeros((1, nw, 64)) for _ in range(t_roll)]
    roll_h_bc: list[torch.Tensor] = [torch.zeros((1, nw, 64)) for _ in range(t_roll)]
    anchor_gpu = copy.deepcopy(model_cpu).to(cuda).eval()
    for p in anchor_gpu.parameters():
        p.requires_grad_(False)
    cache_fp32 = FrozenAnchorCache(t_roll, nw, keys=ANCHOR_SCALAR_KEYS)
    cache_fpga = FrozenAnchorCache(t_roll, nw, keys=ANCHOR_SCALAR_KEYS)
    with torch.no_grad():
        hg = torch.zeros((1, nw, 64), device=cuda)
        for t in range(t_roll):
            roll_h_bc[t] = hg.detach().cpu().clone()
            h_bc_tw[t] = hg.detach().cpu().numpy()
            bg = stack_step_dicts(roll_obs[t], cuda)
            og, hg, _ = anchor_gpu.forward_structured(bg, hg, use_wealth_barrier=False, use_bf16=False)
            cache_fp32.write_batch_step(t, og)
    with FpgaDevice(PYNQ_HOST, PYNQ_PORT, timeout=10.0) as dev:
        anchor_fpga = copy.deepcopy(model_cpu).to(cpu).eval()
        offload_ccpn_anchor(anchor_fpga, dev, fpga_max_rows=1024, keep_originals=True, fallback_on_error=True)
        with torch.no_grad():
            hc = torch.zeros((1, nw, 64), device=cpu)
            for t in range(t_roll):
                bc = stack_step_dicts(roll_obs[t], cpu)
                of, hc, _ = anchor_fpga.forward_structured(bc, hc, use_wealth_barrier=False, use_bf16=False)
                cache_fpga.write_batch_step(t, of)
    results = {}
    ref_kl = None
    ref_params = None
    for tag, mode, fused in (
        ("baseline_6x_recompute", "orig", False),
        ("fast_1x_precompute_fp32", "precompute_1x_fp32", True),
        ("fast_cached_rollout_fp32", "cached_rollout_fp32", True),
        ("fast_cached_rollout_fpga_q8", "cached_rollout_fpga", True),
    ):
        m = copy.deepcopy(model_cpu).to(cuda).train()
        opt = torch.optim.AdamW(m.parameters(), lr=1.5e-4, fused=fused)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        if mode == "orig":
            um = _ppo_update_chunks(
                m, anchor_gpu, opt, roll_obs, roll_h, roll_h_bc, buf,
                chunk_len=16, ppo_epochs=6, clip_eps=0.20, ent_coef=0.005, kl_bc_coef=0.04,
                use_wealth_barrier=True, wealth_barrier_scale=0.5, lam_safety=0.25, lam_false=0.25,
                critic_only=False, target_kl=0.03, shuffle_seed=2026, device=cuda,
            )
            pack_s = None
        else:
            cb = cache_fp32 if mode == "cached_rollout_fp32" else (cache_fpga if mode == "cached_rollout_fpga" else None)
            um = ppo_update_chunks_fast(
                m, anchor_gpu, opt, flat_obs, h_tw, h_bc_tw, buf,
                chunk_len=16, ppo_epochs=6, device=cuda, bc_mode=mode, cached_bc=cb,
                use_wealth_barrier=True, wealth_barrier_scale=0.5, lam_safety=0.25, lam_false=0.25,
                target_kl=0.03, shuffle_seed=2026,
            )
            pack_s = round(um.pop("pack_s"), 4)
        torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        kl_v = float(um["kl_bc"])
        if ref_kl is None:
            ref_kl, ref_params, max_pd = kl_v, [p.detach().cpu().clone() for p in m.parameters()], 0.0
        else:
            max_pd = max(float((p.detach().cpu() - rp).abs().max().item()) for p, rp in zip(m.parameters(), ref_params))
        results[tag] = {
            "update_s": round(dt, 4), "pack_s": pack_s, "kl_bc": round(kl_v, 6),
            "kl_bc_rel_drift_pct": round(100.0 * abs(kl_v - ref_kl) / max(abs(ref_kl), 1e-8), 4),
            "policy_loss": round(float(um["policy_loss"]), 6), "value_loss": round(float(um["value_loss"]), 6),
            "approx_kl": round(float(um["approx_kl"]), 6), "max_param_diff": round(max_pd, 6),
        }
    return {"stage1_frac": round(s1_frac, 4), "arms": results}


def _run_preexp5_bc_streaming(model_cpu: nn.Module, eps: list[dict[str, Any]]) -> dict[str, Any]:
    import gc

    print("[Pre-Exp 5] Offline BC VRAM streaming (pinned dual-stream)...", flush=True)
    cuda = torch.device("cuda")
    train_pool = [e for e in eps if int(e["seed"]) < 20]
    out: dict[str, Any] = {}
    for n_eps in (384, 576):
        rep_eps = [train_pool[i % len(train_pool)] for i in range(n_eps)]
        row: dict[str, Any] = {"n_episodes": n_eps}
        ref_loss = None
        for tag in ("bc_full_vram_prepack", "bc_pinned_dual_stream"):
            gc.collect()
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(cuda)
            m = copy.deepcopy(model_cpu).to(cuda).train()
            opt = torch.optim.AdamW(m.parameters(), lr=3e-4, fused=(tag == "bc_pinned_dual_stream"))
            rng = np.random.default_rng(123)
            try:
                t0 = time.perf_counter()
                if tag == "bc_full_vram_prepack":
                    oa, ta, lens = _prepack_episodes(rep_eps, cuda)
                    torch.cuda.synchronize()
                    for _ in range(2):
                        perm = rng.permutation(n_eps)
                        tot_l, cnt = 0.0, 0
                        for st in range(0, n_eps, 48):
                            ob, tb = _slice_prepacked(oa, ta, lens, perm[st : st + 48], cuda)
                            opt.zero_grad(set_to_none=True)
                            loss, ml = _bc_batch_loss(m, ob, tb, use_bf16=False)
                            loss.backward()
                            opt.step()
                            tot_l += ml["total"]
                            cnt += 1
                    del oa, ta
                else:
                    oa_c, ta_c, lens = _prepack_episodes(rep_eps, torch.device("cpu"))
                    pref = DualStreamPinnedPrefetcher(oa_c, ta_c, lens, cuda)
                    for _ in range(2):
                        perm = rng.permutation(n_eps)
                        tot_l, cnt = 0.0, 0
                        for ob, tb in pref.iter_batches(perm, 48):
                            opt.zero_grad(set_to_none=True)
                            loss, ml = _bc_batch_loss(m, ob, tb, use_bf16=False)
                            loss.backward()
                            opt.step()
                            tot_l += ml["total"]
                            cnt += 1
                    del oa_c, ta_c, pref
                torch.cuda.synchronize()
                dt = time.perf_counter() - t0
                avg_l = tot_l / max(cnt, 1)
                if ref_loss is None:
                    ref_loss = avg_l
                peak_mb = torch.cuda.max_memory_allocated(cuda) / (1024.0 * 1024.0)
                row[tag] = {"peak_vram_mib": round(peak_mb, 2), "two_epoch_s": round(dt, 3), "loss": round(avg_l, 6), "loss_diff": round(abs(avg_l - ref_loss), 6)}
            except torch.cuda.OutOfMemoryError as exc:
                row[tag] = {"oom": True, "error": str(exc)[:120]}
            del m, opt
        if "bc_full_vram_prepack" in row and "peak_vram_mib" in row["bc_full_vram_prepack"] and "peak_vram_mib" in row.get("bc_pinned_dual_stream", {}):
            b_mb = row["bc_full_vram_prepack"]["peak_vram_mib"]
            p_mb = row["bc_pinned_dual_stream"]["peak_vram_mib"]
            row["vram_saved_pct"] = round(100.0 * (b_mb - p_mb) / max(b_mb, 1e-6), 2)
        out[f"N_{n_eps}"] = row
    return out


def _run_one_e2e_ppo_arm(
    tag: str, model_cpu: nn.Module, prior: Any, normalizer: Any, cfgs: list[Any], *,
    nw: int, tau_ms: float, use_fast_host: bool, update_threads: int,
    defer_reset: bool, bc_mode: str, fpga_runner: AsyncAnchorRunner | None,
    n_iters: int = 2, t_roll: int = 32,
) -> dict[str, Any]:
    from workv5_b1.learning.policy_ops import GROCalibrationParams

    cuda, cpu = torch.device("cuda"), torch.device("cpu")
    model_gpu = copy.deepcopy(model_cpu).to(cuda).train()
    anchor_gpu = copy.deepcopy(model_cpu).to(cuda).eval()
    for p in anchor_gpu.parameters():
        p.requires_grad_(False)
    mirror = CpuMirrorPolicySync(copy.deepcopy(model_cpu).to(cpu)) if use_fast_host else None
    opt = torch.optim.AdamW(model_gpu.parameters(), lr=1.5e-4, fused=use_fast_host)
    gro_cal = GROCalibrationParams(mu0_comp_windows=[0.12] * 4, mu0_fault_windows=[0.12] * 4, sparse_zero_bet_comp=[False] * 4, sparse_zero_bet_fault=[False] * 4, fitted=True)
    slots = [UnifiedCCPNBeliefSlot(prior, max_screw_steps=56) for _ in range(nw)]
    l1_caches: list[Any] = [None] * nw
    torch.cuda.reset_peak_memory_stats(cuda)
    t_rst = t_supd = t_bsd = t_inf = t_wait_fpga = t_wait_mj = t_upd = 0.0
    kl_last = 0.0
    t_all0 = time.perf_counter()
    with ZeroTorchParallelEnvPool(num_workers=nw, max_screw_steps=56) as pool:
        zt_ok = all(not x["torch_loaded"] for x in pool.verify_workers_zero_torch())
        pids = pool.worker_pids()
        peak_rss = sample_pool_rss_mib(pids)
        pending_reset = False
        cur_obs, cur_info = pool.reset_batch([cfgs[i % len(cfgs)] for i in range(nw)], modes=["full"] * nw)
        for wi in range(nw):
            slots[wi].reset(cur_obs[wi])
        for it in range(n_iters):
            if pending_reset:
                tr0 = time.perf_counter()
                cur_obs, cur_info = [None] * nw, [None] * nw
                for wi, (ro, ri) in pool.wait_ready(list(range(nw))):
                    cur_obs[wi], cur_info[wi] = ro, ri
                for wi in range(nw):
                    slots[wi].reset(cur_obs[wi])
                    l1_caches[wi] = None
                t_rst += time.perf_counter() - tr0
                pending_reset = False
            elif it > 0:
                tr0 = time.perf_counter()
                cur_obs, cur_info = pool.reset_batch([cfgs[(it * nw + i) % len(cfgs)] for i in range(nw)], modes=["full"] * nw)
                for wi in range(nw):
                    slots[wi].reset(cur_obs[wi])
                    l1_caches[wi] = None
                t_rst += time.perf_counter() - tr0
            if mirror is not None:
                mirror.sync_from(model_gpu)
            pol_mod = mirror.cpu_model if mirror is not None else model_gpu.eval()
            pol_dev = cpu if mirror is not None else cuda
            anc_mod = copy.deepcopy(model_cpu).to(cpu).eval() if (use_fast_host and fpga_runner is None) else anchor_gpu
            buf, flat_obs = _new_ppo_buf(t_roll, nw), FlatRolloutBuffer(t_roll, nw)
            cached_bc = FrozenAnchorCache(t_roll, nw, keys=ANCHOR_SCALAR_KEYS) if bc_mode in ("cached_rollout_fp32", "cached_rollout_fpga") else None
            roll_obs: list[list[dict[str, np.ndarray]]] = [[{} for _ in range(nw)] for _ in range(t_roll)]
            h_tw = np.zeros((t_roll, 1, nw, 64), dtype=np.float32)
            h_bc_tw = np.zeros((t_roll, 1, nw, 64), dtype=np.float32)
            h_cur = model_gpu.zero_hidden(nw, pol_dev)
            h_bc_cur = torch.zeros((1, nw, 64), device=(cpu if (fpga_runner is not None or use_fast_host) else cuda))
            ep_start, prev_fut, w_t, in_flight = np.ones(nw, dtype=bool), [None] * nw, [0] * nw, ["idle"] * nw
            with torch.no_grad():
                def _dispatch(wis: list[int]) -> None:
                    nonlocal t_bsd, t_inf, t_wait_fpga
                    if not wis:
                        return
                    tb0 = time.perf_counter()
                    if use_fast_host:
                        sub_c = [l1_caches[w] for w in wis]
                        sdicts = fast_build_step_dict_batched([slots[w] for w in wis], [cur_obs[w] for w in wis], normalizer, sub_c)
                        for bi, w in enumerate(wis):
                            l1_caches[w] = sub_c[bi]
                    else:
                        sdicts = [slots[w].build_step_dict(cur_obs[w], normalizer) for w in wis]
                    t_bsd += time.perf_counter() - tb0
                    ti0 = time.perf_counter()
                    batch = stack_step_dicts(sdicts, pol_dev)
                    h_cat = torch.cat([h_cur[:, w : w + 1, :] for w in wis], dim=1)
                    if fpga_runner is not None:
                        h_bc_snap = torch.cat([h_bc_cur[:, w : w + 1, :].clone() for w in wis], dim=1)
                        dm = torch.tensor([bool(ep_start[w]) for w in wis], dtype=torch.bool).unsqueeze(0)
                        fut = fpga_runner.submit(
                            fpga_runner.anchor_model.forward_structured, batch, h_bc_snap,
                            use_wealth_barrier=False, done_reset_mask=dm, use_bf16=False,
                        )
                        for bi, w in enumerate(wis):
                            h_bc_tw[w_t[w], :, w, :] = h_bc_snap[:, bi, :].numpy()
                            prev_fut[w] = (w_t[w], bi, fut)
                    else:
                        h_bc_cat = torch.cat([h_bc_cur[:, w : w + 1, :] for w in wis], dim=1)
                        obc, h_bc_next, _ = anc_mod.forward_structured(batch, h_bc_cat, use_wealth_barrier=False, use_bf16=False)
                        for bi, w in enumerate(wis):
                            t = w_t[w]
                            h_bc_tw[t, :, w, :] = h_bc_cat[:, bi, :].detach().cpu().numpy()
                            h_bc_cur[:, w : w + 1, :] = h_bc_next[:, bi : bi + 1, :].detach()
                            if cached_bc is not None and bc_mode == "cached_rollout_fp32":
                                cached_bc.write_worker_step(t, w, obc, bi)
                    out, h_next, _ = pol_mod.forward_structured(batch, h_cat, use_wealth_barrier=True, wealth_barrier_scale=0.5, use_bf16=False)
                    ap = sample_policy_action(pol_mod, out, batch, deterministic=True, hard_wealth_mask=False)
                    if pol_dev.type == "cuda":
                        torch.cuda.synchronize()
                    t_inf += time.perf_counter() - ti0
                    dn, sn, cn, lpn = ap["discrete_action"].cpu().numpy(), ap["sub_slot"].cpu().numpy(), ap["cont_4"].cpu().numpy(), ap["log_prob"].cpu().numpy()
                    vr, vcs, vcf = out["v_reward"].cpu().numpy(), out["v_cost_safety"].cpu().numpy(), out["v_cost_false_declare"].cpu().numpy()
                    for bi, w in enumerate(wis):
                        t = w_t[w]
                        h_tw[t, :, w, :] = h_cur[:, w, :].detach().cpu().numpy()
                        h_cur[:, w : w + 1, :] = h_next[:, bi : bi + 1, :].detach()
                        wt = slots[w].asm_belief.wealth
                        buf["wc_prev"][t, w], buf["tc_prev"][t, w] = float(wt.w_comp), float(wt.t_comp)
                        buf["wf_prev"][t, w], buf["tf_prev"][t, w] = float(wt.w_fault), float(wt.t_fault)
                        buf["ep_start"][t, w], ep_start[w] = bool(ep_start[w]), False
                        roll_obs[t][w] = sdicts[bi]
                        flat_obs.write_step(t, w, sdicts[bi])
                        buf["disc"][t, w], buf["sub"][t, w], buf["cont"][t, w], buf["old_lp"][t, w] = dn[bi], sn[bi], cn[bi], lpn[bi]
                        buf["val_r"][t, w], buf["val_cs"][t, w], buf["val_cf"][t, w] = vr[bi], vcs[bi], vcf[bi]
                        cm, yc, yf = compute_aux_targets(cur_obs[w], cur_info[w])
                        buf["cmode"][t, w], buf["y_comp"][t, w], buf["y_fault"][t, w] = cm, yc, yf
                        act = {"discrete_action": int(dn[bi]) % 6, "continuous_params": [1.0, 1.0]}
                        in_flight[w] = "step"
                        pool.send_step(w, act)
                _dispatch(list(range(nw)))
                while any(s != "idle" for s in in_flight):
                    busy = [w for w, s in enumerate(in_flight) if s != "idle"]
                    tm0 = time.perf_counter()
                    ready = _wait_ready_coalesced(pool, busy, tau_ms)
                    t_wait_mj += time.perf_counter() - tm0
                    need: list[int] = []
                    upd_jobs: list[tuple[int, Any, float, bool, Any]] = []
                    for w, payload in ready:
                        if in_flight[w] == "reset":
                            ro, ri = payload
                            slots[w].reset(ro)
                            l1_caches[w] = None
                            cur_obs[w], cur_info[w] = ro, ri
                            if w_t[w] < t_roll:
                                need.append(w)
                            else:
                                in_flight[w] = "idle"
                        else:
                            upd_jobs.append((w, *payload))
                    if upd_jobs:
                        tu0 = time.perf_counter()
                        def _do_bel(job: tuple[int, Any, float, bool, Any]) -> None:
                            w, no, _, _, _ = job
                            advance_belief_with_model(pol_mod, slots[w], no, h_cur[:, w : w + 1, :], normalizer, gro_cal, pol_dev)
                        if update_threads > 1 and len(upd_jobs) > 1:
                            with ThreadPoolExecutor(max_workers=update_threads) as ex:
                                list(ex.map(_do_bel, upd_jobs))
                        else:
                            for jb in upd_jobs:
                                _do_bel(jb)
                        t_supd += time.perf_counter() - tu0
                        for w, no, rew, done, ni in upd_jobs:
                            t = w_t[w]
                            buf["rew"][t, w], buf["done"][t, w] = float(rew), 1.0 if done else 0.0
                            buf["cs"][t, w], buf["cf"][t, w] = float(ni.get("cost_safety", 0.0)), float(ni.get("cost_false_declare", 0.0))
                            w_t[w] += 1
                            if prev_fut[w] is not None:
                                tf0, bi0, f0 = prev_fut[w]
                                tw0 = time.perf_counter()
                                of0, hbn0, _ = f0.wait()
                                t_wait_fpga += time.perf_counter() - tw0
                                if cached_bc is not None and bc_mode == "cached_rollout_fpga":
                                    cached_bc.write_worker_step(tf0, w, of0, bi0)
                                h_bc_cur[:, w : w + 1, :] = 0.0 if done else hbn0[:, bi0 : bi0 + 1, :].clone()
                                prev_fut[w] = None
                            if done:
                                h_cur[:, w, :] = 0.0
                                h_bc_cur[:, w, :] = 0.0
                                ep_start[w] = True
                                in_flight[w] = "reset"
                                pool.send_reset(w, cfgs[(w + it + w_t[w]) % len(cfgs)], mode="full")
                            else:
                                cur_obs[w], cur_info[w] = no, ni
                                if w_t[w] < t_roll:
                                    need.append(w)
                                else:
                                    in_flight[w] = "idle"
                    if need:
                        _dispatch(need)
            peak_rss = max(peak_rss, sample_pool_rss_mib(pids))
            if defer_reset and it + 1 < n_iters:
                for w in range(nw):
                    pool.send_reset(w, cfgs[((it + 1) * nw + w) % len(cfgs)], mode="full")
                pending_reset = True
            zeros = np.zeros(nw, dtype=np.float32)
            buf["adv_rew"], buf["ret_rew"] = _compute_gae(buf["rew"], buf["val_r"], buf["done"], zeros)
            buf["adv_cs"], buf["ret_cs"] = _compute_gae(buf["cs"], buf["val_cs"], buf["done"], zeros)
            buf["adv_cf"], buf["ret_cf"] = _compute_gae(buf["cf"], buf["val_cf"], buf["done"], zeros)
            tpu0 = time.perf_counter()
            if not use_fast_host:
                rh = [torch.from_numpy(h_tw[t]) for t in range(t_roll)]
                rhb = [torch.from_numpy(h_bc_tw[t]) for t in range(t_roll)]
                um = _ppo_update_chunks(
                    model_gpu.train(), anchor_gpu, opt, roll_obs, rh, rhb, buf,
                    chunk_len=16, ppo_epochs=6, clip_eps=0.20, ent_coef=0.005, kl_bc_coef=0.04,
                    use_wealth_barrier=True, wealth_barrier_scale=0.5, lam_safety=0.25, lam_false=0.25,
                    critic_only=False, target_kl=0.03, shuffle_seed=2026 + it, device=cuda,
                )
            else:
                um = ppo_update_chunks_fast(
                    model_gpu.train(), anchor_gpu, opt, flat_obs, h_tw, h_bc_tw, buf,
                    chunk_len=16, ppo_epochs=6, device=cuda, bc_mode=bc_mode, cached_bc=cached_bc,
                    use_wealth_barrier=True, wealth_barrier_scale=0.5, lam_safety=0.25, lam_false=0.25,
                    target_kl=0.03, shuffle_seed=2026 + it,
                )
            torch.cuda.synchronize()
            t_upd += time.perf_counter() - tpu0
            kl_last = float(um["kl_bc"])
    tot_s = time.perf_counter() - t_all0
    steps = n_iters * t_roll * nw
    return {
        "tag": tag, "num_workers": nw, "tau_ms": tau_ms, "bc_mode": bc_mode,
        "transitions": steps, "total_s": round(tot_s, 3), "env_steps_per_s": round(steps / max(tot_s, 1e-6), 2),
        "reset_s": round(t_rst, 3), "slot_update_s": round(t_supd, 3), "build_step_dict_s": round(t_bsd, 3),
        "policy_infer_s": round(t_inf, 3), "anchor_wait_s": round(t_wait_fpga, 3),
        "mujoco_wait_s": round(t_wait_mj, 3), "ppo_update_s": round(t_upd, 3),
        "peak_total_rss_mib": round(peak_rss, 2),
        "peak_gpu_vram_mib": round(torch.cuda.max_memory_allocated(cuda) / (1024.0 * 1024.0), 2),
        "kl_bc": round(kl_last, 6), "zero_torch_ok": zt_ok,
    }


def _run_preexp6_e2e_ppo(
    model_cpu: nn.Module, prior: Any, normalizer: Any, cfgs: list[Any],
    pre1: dict[str, Any], pre3: dict[str, Any], pre4: dict[str, Any],
) -> dict[str, Any]:
    print("[Pre-Exp 6] E2E faithful PPO pipeline (4 arms)...", flush=True)
    cand_c = [r for r in pre3["coalescing_12w"] if r["tau_ms"] >= 0.0]
    best_tau = max(cand_c, key=lambda r: r["env_steps_per_s"])["tau_ms"]
    max_w = int(pre3["recommended_max_safe_workers"])
    su = pre1["slot_update_12_ms"]
    upd_th = 4 if su["threads_4"] < min(su["threads_1"], su["threads_2"]) else (2 if su["threads_2"] < su["threads_1"] else 1)
    fp32_drift = float(pre4["arms"]["fast_cached_rollout_fp32"]["kl_bc_rel_drift_pct"])
    fpga_drift = float(pre4["arms"]["fast_cached_rollout_fpga_q8"]["kl_bc_rel_drift_pct"])
    h_mode = "cached_rollout_fp32" if fp32_drift <= 0.5 else "precompute_1x_fp32"
    f_mode = "cached_rollout_fpga" if fpga_drift <= 0.5 else "precompute_1x_fp32"
    a0 = _run_one_e2e_ppo_arm("Arm0_Faithful_PPO_Baseline", model_cpu, prior, normalizer, cfgs, nw=12, tau_ms=0.0, use_fast_host=False, update_threads=1, defer_reset=False, bc_mode="orig", fpga_runner=None)
    a1 = _run_one_e2e_ppo_arm("Arm1_Host_ModularPipeline_12w", model_cpu, prior, normalizer, cfgs, nw=12, tau_ms=best_tau, use_fast_host=True, update_threads=1, defer_reset=True, bc_mode=h_mode, fpga_runner=None)
    a2 = _run_one_e2e_ppo_arm("Arm2_Host_ModularPipeline_MaxSafeW", model_cpu, prior, normalizer, cfgs, nw=max_w, tau_ms=best_tau, use_fast_host=True, update_threads=upd_th, defer_reset=True, bc_mode=h_mode, fpga_runner=None)
    with FpgaDevice(PYNQ_HOST, PYNQ_PORT, timeout=10.0) as dev:
        anc_fpga = copy.deepcopy(model_cpu).cpu().eval()
        offload_ccpn_anchor(anc_fpga, dev, fpga_max_rows=1024, keep_originals=True, fallback_on_error=True)
        runner = AsyncAnchorRunner(anc_fpga, dev, fallback_model=copy.deepcopy(model_cpu).cpu().eval())
        a3 = _run_one_e2e_ppo_arm("Arm3_TriTier_CPU_GPU_FPGA_12w", model_cpu, prior, normalizer, cfgs, nw=12, tau_ms=best_tau, use_fast_host=True, update_threads=1, defer_reset=True, bc_mode=f_mode, fpga_runner=runner)
        a3["fpga_tripped"] = bool(runner.tripped)
    base_kl = a0["kl_bc"]
    for a in (a0, a1, a2, a3):
        a["kl_bc_rel_drift_pct"] = round(100.0 * abs(a["kl_bc"] - base_kl) / max(abs(base_kl), 1e-8), 4)
        a["speedup_vs_arm0_pct"] = round(100.0 * (a["env_steps_per_s"] - a0["env_steps_per_s"]) / max(a0["env_steps_per_s"], 1e-6), 2)
    return {
        "chosen_tau_ms": best_tau, "chosen_max_safe_workers": max_w, "chosen_update_threads": upd_th,
        "chosen_host_bc_mode": h_mode, "chosen_fpga_bc_mode": f_mode,
        "arms": {"Arm0": a0, "Arm1": a1, "Arm2": a2, "Arm3": a3},
    }


def main() -> None:
    torch.set_num_threads(1)
    assert torch.cuda.is_available(), "CUDA required"
    model_cpu, normalizer, _, _ = load_v3_checkpoint(CKPT, torch.device("cpu"))
    prior = load_l1_frozen_belief_prior(device="cpu")
    cfgs = _safe_dev_cfgs(24)
    eps = torch.load(ARCHIVE_DIR / "bc_demos_v32_pilot/bc_shard_00.pt", map_location="cpu", weights_only=False)
    pre1 = _run_preexp1_belief_ops(prior, normalizer, cfgs)
    pre2 = _run_preexp2_routing_matrix(model_cpu, prior, normalizer, cfgs)
    pre3 = _run_preexp3_workers(cfgs)
    pre4 = _run_preexp4_ppo_parity(model_cpu, eps)
    pre5 = _run_preexp5_bc_streaming(model_cpu, eps)
    pre6 = _run_preexp6_e2e_ppo(model_cpu, prior, normalizer, cfgs, pre1, pre3, pre4)
    out = {
        "preexp1_belief_and_feature_ops": pre1,
        "preexp2_inference_routing_matrix": pre2,
        "preexp3_worker_scaling_and_coalescing": pre3,
        "preexp4_ppo_update_and_kl_parity": pre4,
        "preexp5_offline_bc_vram_streaming": pre5,
        "preexp6_e2e_faithful_ppo_pipeline": pre6,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
