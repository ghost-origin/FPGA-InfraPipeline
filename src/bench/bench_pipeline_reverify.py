"""Clean-subprocess veto-clearance re-verification for Q1-Q6 council conditions."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import copy
import gc
import json
import os
from pathlib import Path
import subprocess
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

from bench_pipeline_preexp import (
    ARCHIVE_DIR, CKPT, PYNQ_HOST, PYNQ_PORT,
    _build_mixed_rollout_from_eps, _max_dict_diff, _new_ppo_buf, _safe_dev_cfgs, _wait_ready_coalesced,
)
from fpga_torch import AsyncAnchorRunner, FpgaDevice, offload_ccpn_anchor
from preexp_fast_ops import (
    ANCHOR_SCALAR_KEYS, CpuMirrorPolicySync, DeferredResetScheduler, DualStreamPinnedPrefetcher,
    FlatRolloutBuffer, FrozenAnchorCache, fast_build_step_dict_batched, ppo_update_chunks_fast,
    sample_pool_rss_mib,
)
from workv5_b1.env.parallel_env_pool import ZeroTorchParallelEnvPool
from workv5_b1.learning.belief_bridge import UnifiedCCPNBeliefSlot
from workv5_b1.learning.eval_v3_suite import load_l1_frozen_belief_prior, load_v3_checkpoint
from workv5_b1.learning.policy_ops import GROCalibrationParams, advance_belief_with_model, compute_aux_targets, sample_policy_action, stack_step_dicts
from workv5_b1.learning.train_v3_bc import _bc_batch_loss, _prepack_episodes, _slice_prepacked
from workv5_b1.learning.train_v3_ppo import _compute_gae, _ppo_update_chunks

OUT_JSON = ROOT / "docs/bench_pipeline_reverify.json"


def _check_a_q1(prior: Any, normalizer: Any, cfgs: list[Any]) -> dict[str, Any]:
    from workv5_b1.env.atomic_maze_screw_env import BlindMazeScrewAtomicEnv

    env = BlindMazeScrewAtomicEnv()
    slots = [UnifiedCCPNBeliefSlot(prior) for _ in range(4)]
    obs_l = []
    for i in range(4):
        o, _ = env.reset(cfgs[i])
        slots[i].reset(o)
        obs_l.append(o)
    # Advance slot 0 through 8 real Stage-0 actions to accumulate events and wall evidence
    env.reset(cfgs[0])
    cur_o = obs_l[0]
    for st in range(8):
        cur_o, _, done, _ = env.step({"discrete_action": st % 6, "continuous_params": [1.0, 1.0]})
        if done:
            break
        slots[0].update(cur_o)
    obs_l[0] = cur_o
    n_ev = len(slots[0].l1_belief.memory.events)
    wall_ev = float(slots[0].l1_belief.posterior.wall_evidence.item())
    bids = [slots[i].l1_belief.params.branch_ids for i in range(4)]
    bids_equal = all(torch.equal(b, bids[0]) for b in bids) if isinstance(bids[0], torch.Tensor) else all(b == bids[0] for b in bids)
    caches: list[Any] = [None] * 4
    ep_ids = [10, 10, 10, 10]
    ref_s0 = [slots[i].build_step_dict(obs_l[i], normalizer) for i in range(4)]
    cand_s0 = fast_build_step_dict_batched(slots, obs_l, normalizer, caches, ep_ids)
    d_s0, k_s0, nan_s0 = max((_max_dict_diff(ref_s0[i], cand_s0[i]) for i in range(4)), key=lambda x: x[0])
    # Check 3 varying Stage-1 steps + reset episode_id collision guard
    max_d_s1, nan_s1 = 0.0, False
    for sstep in (1, 2, 3):
        o1 = copy.deepcopy(obs_l[0])
        o1["stage"], o1["screw_steps"] = 1, sstep
        o1["screw_public_state"] = np.asarray(o1["screw_public_state"], dtype=np.float32) + 0.01 * sstep
        r1 = slots[0].build_step_dict(o1, normalizer)
        c1 = fast_build_step_dict_batched([slots[0]], [o1], normalizer, caches[:1], [ep_ids[0]])[0]
        d1, _, n1 = _max_dict_diff(r1, c1)
        max_d_s1, nan_s1 = max(max_d_s1, d1), nan_s1 or n1
    # Reset slot 0 to new episode and assert incremented episode_id never reuses stale cache
    o_new, _ = env.reset(cfgs[5])
    slots[0].reset(o_new)
    o_new_s1 = copy.deepcopy(o_new)
    o_new_s1["stage"], o_new_s1["screw_steps"] = 1, 1
    r_rst = slots[0].build_step_dict(o_new_s1, normalizer)
    c_rst = fast_build_step_dict_batched([slots[0]], [o_new_s1], normalizer, caches[:1], [11])[0]
    d_rst, _, n_rst = _max_dict_diff(r_rst, c_rst)
    return {
        "n_events_slot0": n_ev, "wall_evidence_slot0": round(wall_ev, 6),
        "branch_ids_equal": bids_equal,
        "max_abs_diff_s0_nonzero": d_s0, "worst_key_s0": k_s0, "has_nan_s0": nan_s0,
        "max_abs_diff_s1_3steps": max_d_s1, "has_nan_s1": nan_s1,
        "max_abs_diff_after_reset": d_rst, "has_nan_after_reset": n_rst,
    }


def _check_b_q2(model_cpu: nn.Module, eps: list[dict[str, Any]]) -> dict[str, Any]:
    cuda, cpu = torch.device("cuda"), torch.device("cpu")
    t_roll, nw = 64, 12
    roll_obs, flat_obs, buf = _build_mixed_rollout_from_eps(eps, t_roll, nw)
    h_tw = np.zeros((t_roll, 1, nw, 64), dtype=np.float32)
    h_bc_tw = np.zeros((t_roll, 1, nw, 64), dtype=np.float32)
    roll_h = [torch.zeros((1, nw, 64)) for _ in range(t_roll)]
    roll_h_bc: list[torch.Tensor] = [torch.zeros((1, nw, 64)) for _ in range(t_roll)]
    anchor_gpu = copy.deepcopy(model_cpu).to(cuda).eval()
    for p in anchor_gpu.parameters():
        p.requires_grad_(False)
    cache_fp32 = FrozenAnchorCache(t_roll, nw, keys=ANCHOR_SCALAR_KEYS)
    with torch.no_grad():
        hg = torch.zeros((1, nw, 64), device=cuda)
        for t in range(t_roll):
            roll_h_bc[t] = hg.detach().cpu().clone()
            h_bc_tw[t] = hg.detach().cpu().numpy()
            og, hg, _ = anchor_gpu.forward_structured(stack_step_dicts(roll_obs[t], cuda), hg, use_wealth_barrier=False, use_bf16=False)
            cache_fp32.write_batch_step(t, og)
    arms, ref_kl = {}, None
    for tag, mode, fused in (
        ("baseline_6x_unfused", "orig", False),
        ("fast_1x_unfused", "precompute_1x_fp32", False),
        ("fast_0x_unfused", "cached_rollout_fp32", False),
        ("fast_0x_fused", "cached_rollout_fp32", True),
    ):
        m = copy.deepcopy(model_cpu).to(cuda).train()
        opt = torch.optim.AdamW(m.parameters(), lr=1.5e-4, fused=fused)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        if mode == "orig":
            um = _ppo_update_chunks(m, anchor_gpu, opt, roll_obs, roll_h, roll_h_bc, buf, chunk_len=16, ppo_epochs=6, clip_eps=0.20, ent_coef=0.005, kl_bc_coef=0.04, use_wealth_barrier=True, wealth_barrier_scale=0.5, lam_safety=0.25, lam_false=0.25, critic_only=False, target_kl=0.03, shuffle_seed=2026, device=cuda)
        else:
            cb = cache_fp32 if mode == "cached_rollout_fp32" else None
            um = ppo_update_chunks_fast(m, anchor_gpu, opt, flat_obs, h_tw, h_bc_tw, buf, chunk_len=16, ppo_epochs=6, device=cuda, bc_mode=mode, cached_bc=cb, use_wealth_barrier=True, wealth_barrier_scale=0.5, lam_safety=0.25, lam_false=0.25, target_kl=0.03, shuffle_seed=2026)
        torch.cuda.synchronize()
        dt, kl_v = time.perf_counter() - t0, float(um["kl_bc"])
        ref_kl = kl_v if ref_kl is None else ref_kl
        arms[tag] = {"update_s": round(dt, 4), "kl_bc": round(kl_v, 6), "kl_bc_rel_drift_pct": round(100.0 * abs(kl_v - ref_kl) / max(abs(ref_kl), 1e-8), 5)}
    m_gpu, m_cpu = copy.deepcopy(model_cpu).to(cuda).eval(), copy.deepcopy(model_cpu).to(cpu).eval()
    with torch.no_grad():
        hg, hc = m_gpu.zero_hidden(nw, cuda), m_cpu.zero_hidden(nw, cpu)
        matches = tot = 0
        max_lp_d = max_logit_d = 0.0
        for t in range(16):
            bg, bc = stack_step_dicts(roll_obs[t], cuda), stack_step_dicts(roll_obs[t], cpu)
            og, hg, _ = m_gpu.forward_structured(bg, hg, use_wealth_barrier=True, wealth_barrier_scale=0.5, use_bf16=False)
            oc, hc, _ = m_cpu.forward_structured(bc, hc, use_wealth_barrier=True, wealth_barrier_scale=0.5, use_bf16=False)
            apg = sample_policy_action(m_gpu, og, bg, deterministic=True, hard_wealth_mask=False)
            apc = sample_policy_action(m_cpu, oc, bc, deterministic=True, hard_wealth_mask=False)
            matches += int((apg["discrete_action"].cpu() == apc["discrete_action"]).sum().item())
            tot += nw
            max_lp_d = max(max_lp_d, float((apg["log_prob"].cpu() - apc["log_prob"]).abs().max().item()))
            max_logit_d = max(max_logit_d, float((og["maze_logits"].cpu() - oc["maze_logits"]).abs().max().item()))
    return {"controlled_ppo_arms": arms, "same_traj_gpu_vs_cpu": {"disc_match_rate": round(matches / max(tot, 1), 6), "max_lp_diff": round(max_lp_d, 7), "max_logit_diff": round(max_logit_d, 7)}}


def _check_c_q6(model_cpu: nn.Module, eps: list[dict[str, Any]]) -> dict[str, Any]:
    cuda = torch.device("cuda")
    train_pool = [e for e in eps if int(e["seed"]) < 20]
    out: dict[str, Any] = {}
    for n_eps in (384, 576):
        rep_eps = [train_pool[i % len(train_pool)] for i in range(n_eps)]
        row: dict[str, Any] = {"n_episodes": n_eps}
        ref_loss = None
        for tag in ("bc_full_vram_unfused", "bc_pinned_2buf_unfused"):
            gc.collect(); torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats(cuda)
            m = copy.deepcopy(model_cpu).to(cuda).train()
            opt = torch.optim.AdamW(m.parameters(), lr=3e-4, fused=False)
            rng = np.random.default_rng(123)
            t0 = time.perf_counter()
            if tag == "bc_full_vram_unfused":
                oa, ta, lens = _prepack_episodes(rep_eps, cuda)
                torch.cuda.synchronize()
                for _ in range(2):
                    perm, tot_l, cnt = rng.permutation(n_eps), 0.0, 0
                    for st in range(0, n_eps, 48):
                        ob, tb = _slice_prepacked(oa, ta, lens, perm[st : st + 48], cuda)
                        opt.zero_grad(set_to_none=True); loss, ml = _bc_batch_loss(m, ob, tb, use_bf16=False); loss.backward(); opt.step()
                        tot_l += ml["total"]; cnt += 1
                pin_mb = 0.0
                del oa, ta
            else:
                oa_c, ta_c, lens = _prepack_episodes(rep_eps, torch.device("cpu"))
                pref = DualStreamPinnedPrefetcher(oa_c, ta_c, lens, cuda, max_batch=48)
                pin_mb = round(pref.host_pinned_mib(), 2)
                for _ in range(2):
                    perm, tot_l, cnt = rng.permutation(n_eps), 0.0, 0
                    for ob, tb in pref.iter_batches(perm, 48):
                        opt.zero_grad(set_to_none=True); loss, ml = _bc_batch_loss(m, ob, tb, use_bf16=False); loss.backward(); opt.step()
                        tot_l += ml["total"]; cnt += 1
                del oa_c, ta_c, pref
            torch.cuda.synchronize()
            dt, avg_l = time.perf_counter() - t0, tot_l / max(cnt, 1)
            ref_loss = avg_l if ref_loss is None else ref_loss
            row[tag] = {"peak_vram_mib": round(torch.cuda.max_memory_allocated(cuda) / (1024.0 * 1024.0), 2), "two_epoch_s": round(dt, 3), "loss": round(avg_l, 6), "loss_diff": round(abs(avg_l - ref_loss), 6), "host_pinned_mib": pin_mb}
            del m, opt
        b_mb, p_mb = row["bc_full_vram_unfused"]["peak_vram_mib"], row["bc_pinned_2buf_unfused"]["peak_vram_mib"]
        row["vram_saved_pct"] = round(100.0 * (b_mb - p_mb) / max(b_mb, 1e-6), 2)
        out[f"N_{n_eps}"] = row
    return out


def _run_isolated_arm(arm_name: str, n_iters: int = 3, t_roll: int = 32, nw: int = 12) -> dict[str, Any]:
    cuda, cpu = torch.device("cuda"), torch.device("cpu")
    model_cpu, normalizer, _, _ = load_v3_checkpoint(CKPT, cpu)
    prior = load_l1_frozen_belief_prior(device="cpu")
    cfgs = _safe_dev_cfgs(36)
    use_fast = arm_name != "Arm0_Baseline_GPU"
    use_4t = arm_name in ("Arm2_Host_AsyncCpuAnchor_4T", "Arm3_TriTier_AsyncFpgaAnchor_4T")
    use_async_cpu = arm_name == "Arm2_Host_AsyncCpuAnchor_4T"
    use_async_fpga = arm_name == "Arm3_TriTier_AsyncFpgaAnchor_4T"
    defer_reset = use_fast
    bc_mode = "orig" if not use_fast else ("precompute_1x_fp32" if use_async_fpga else "cached_rollout_fp32")
    model_gpu = copy.deepcopy(model_cpu).to(cuda).train()
    anchor_gpu = copy.deepcopy(model_cpu).to(cuda).eval()
    for p in anchor_gpu.parameters():
        p.requires_grad_(False)
    anc_cpu = copy.deepcopy(model_cpu).to(cpu).eval() if (use_fast and not use_async_fpga) else None
    mirror = CpuMirrorPolicySync(copy.deepcopy(model_cpu).to(cpu)) if use_fast else None
    opt = torch.optim.AdamW(model_gpu.parameters(), lr=1.5e-4, fused=use_fast)
    gro_cal = GROCalibrationParams(mu0_comp_windows=[0.12] * 4, mu0_fault_windows=[0.12] * 4, sparse_zero_bet_comp=[False] * 4, sparse_zero_bet_fault=[False] * 4, fitted=True)
    slots = [UnifiedCCPNBeliefSlot(prior, max_screw_steps=56) for _ in range(nw)]
    l1_caches: list[Any] = [None] * nw
    ep_ids = [i for i in range(nw)]
    next_ep = nw
    bel_pool = ThreadPoolExecutor(max_workers=4) if use_4t else None
    anc_pool = ThreadPoolExecutor(max_workers=1) if use_async_cpu else None
    fpga_dev = FpgaDevice(PYNQ_HOST, PYNQ_PORT, timeout=10.0) if use_async_fpga else None
    fpga_runner = None
    if fpga_dev is not None:
        anc_fpga = copy.deepcopy(model_cpu).cpu().eval()
        offload_ccpn_anchor(anc_fpga, fpga_dev, fpga_max_rows=1024, keep_originals=True, fallback_on_error=True)
        fpga_runner = AsyncAnchorRunner(anc_fpga, fpga_dev, fallback_model=copy.deepcopy(model_cpu).cpu().eval())
    torch.cuda.reset_peak_memory_stats(cuda)
    t_rst = t_supd = t_bsd = t_inf = t_wait_anc = t_wait_mj = t_upd = 0.0
    kl_last = 0.0
    t_all0 = time.perf_counter()
    try:
        with ZeroTorchParallelEnvPool(num_workers=nw, max_screw_steps=56) as pool:
            zt_ok = all(not x["torch_loaded"] for x in pool.verify_workers_zero_torch())
            pids = pool.worker_pids()
            peak_rss = sample_pool_rss_mib(pids)
            reset_sched = DeferredResetScheduler(pool)
            cur_obs, cur_info = pool.reset_batch([cfgs[i % len(cfgs)] for i in range(nw)], modes=["full"] * nw)
            for wi in range(nw):
                slots[wi].reset(cur_obs[wi])
            for it in range(n_iters):
                if reset_sched.has_pending:
                    tr0 = time.perf_counter()
                    cur_obs, cur_info = reset_sched.collect_resets()
                    for wi in range(nw):
                        slots[wi].reset(cur_obs[wi]); l1_caches[wi] = None; ep_ids[wi] = next_ep; next_ep += 1
                    t_rst += time.perf_counter() - tr0
                elif it > 0:
                    tr0 = time.perf_counter()
                    cur_obs, cur_info = pool.reset_batch([cfgs[(it * nw + i) % len(cfgs)] for i in range(nw)], modes=["full"] * nw)
                    for wi in range(nw):
                        slots[wi].reset(cur_obs[wi]); l1_caches[wi] = None; ep_ids[wi] = next_ep; next_ep += 1
                    t_rst += time.perf_counter() - tr0
                if mirror is not None:
                    mirror.sync_from(model_gpu)
                pol_mod = mirror.cpu_model if mirror is not None else model_gpu.eval()
                pol_dev = cpu if mirror is not None else cuda
                buf, flat_obs = _new_ppo_buf(t_roll, nw), FlatRolloutBuffer(t_roll, nw)
                cached_bc = FrozenAnchorCache(t_roll, nw, keys=ANCHOR_SCALAR_KEYS) if bc_mode == "cached_rollout_fp32" else None
                roll_obs: list[list[dict[str, np.ndarray]]] = [[{} for _ in range(nw)] for _ in range(t_roll)]
                h_tw = np.zeros((t_roll, 1, nw, 64), dtype=np.float32)
                h_bc_tw = np.zeros((t_roll, 1, nw, 64), dtype=np.float32)
                h_cur = model_gpu.zero_hidden(nw, pol_dev)
                h_bc_cur = torch.zeros((1, nw, 64), device=(cpu if use_fast else cuda))
                ep_start, prev_fut, w_t, in_flight = np.ones(nw, dtype=bool), [None] * nw, [0] * nw, ["idle"] * nw
                with torch.no_grad():
                    def _dispatch(wis: list[int]) -> None:
                        nonlocal t_bsd, t_inf
                        if not wis:
                            return
                        tb0 = time.perf_counter()
                        if use_fast:
                            sub_c = [l1_caches[w] for w in wis]
                            sdicts = fast_build_step_dict_batched([slots[w] for w in wis], [cur_obs[w] for w in wis], normalizer, sub_c, [ep_ids[w] for w in wis])
                            for bi, w in enumerate(wis):
                                l1_caches[w] = sub_c[bi]
                        else:
                            sdicts = [slots[w].build_step_dict(cur_obs[w], normalizer) for w in wis]
                        t_bsd += time.perf_counter() - tb0
                        ti0 = time.perf_counter()
                        batch = stack_step_dicts(sdicts, pol_dev)
                        h_cat = torch.cat([h_cur[:, w : w + 1, :] for w in wis], dim=1)
                        if fpga_runner is not None:
                            b_snap = {k: v.clone() for k, v in batch.items()}
                            h_snap = torch.cat([h_bc_cur[:, w : w + 1, :].clone() for w in wis], dim=1)
                            dm = torch.tensor([bool(ep_start[w]) for w in wis], dtype=torch.bool).unsqueeze(0)
                            fut = fpga_runner.submit(fpga_runner.anchor_model.forward_structured, b_snap, h_snap, use_wealth_barrier=False, done_reset_mask=dm, use_bf16=False)
                            for bi, w in enumerate(wis):
                                prev_fut[w] = (w_t[w], bi, fut)
                        elif anc_pool is not None and anc_cpu is not None:
                            b_snap = {k: v.clone() for k, v in batch.items()}
                            h_snap = torch.cat([h_bc_cur[:, w : w + 1, :].clone() for w in wis], dim=1)
                            dm = torch.tensor([bool(ep_start[w]) for w in wis], dtype=torch.bool).unsqueeze(0)
                            fut = anc_pool.submit(lambda b_=b_snap, h_=h_snap, d_=dm: anc_cpu.forward_structured(b_, h_, use_wealth_barrier=False, done_reset_mask=d_, use_bf16=False))
                            for bi, w in enumerate(wis):
                                h_bc_tw[w_t[w], :, w, :] = h_snap[:, bi, :].numpy()
                                prev_fut[w] = (w_t[w], bi, fut)
                        else:
                            am = anc_cpu if anc_cpu is not None else anchor_gpu
                            h_bc_cat = torch.cat([h_bc_cur[:, w : w + 1, :] for w in wis], dim=1)
                            dm = torch.tensor([bool(ep_start[w]) for w in wis], dtype=torch.bool, device=pol_dev).unsqueeze(0)
                            obc, h_bc_next, _ = am.forward_structured(batch, h_bc_cat, use_wealth_barrier=False, done_reset_mask=dm, use_bf16=False)
                            for bi, w in enumerate(wis):
                                h_bc_tw[w_t[w], :, w, :] = h_bc_cat[:, bi, :].detach().cpu().numpy()
                                h_bc_cur[:, w : w + 1, :] = h_bc_next[:, bi : bi + 1, :].detach()
                                if cached_bc is not None:
                                    cached_bc.write_worker_step(w_t[w], w, obc, bi)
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
                            in_flight[w] = "step"
                            pool.send_step(w, {"discrete_action": int(dn[bi]) % 6, "continuous_params": [1.0, 1.0]})
                    _dispatch(list(range(nw)))
                    while any(s != "idle" for s in in_flight):
                        busy = [w for w, s in enumerate(in_flight) if s != "idle"]
                        tm0 = time.perf_counter()
                        ready = _wait_ready_coalesced(pool, busy, 0.0)
                        t_wait_mj += time.perf_counter() - tm0
                        need, upd_jobs = [], []
                        for w, payload in ready:
                            if in_flight[w] == "reset":
                                ro, ri = payload
                                slots[w].reset(ro); l1_caches[w] = None; ep_ids[w] = next_ep; next_ep += 1
                                cur_obs[w], cur_info[w] = ro, ri
                                if w_t[w] < t_roll:
                                    need.append(w)
                                else:
                                    in_flight[w] = "idle"
                            else:
                                upd_jobs.append((w, *payload))
                        if upd_jobs:
                            tu0 = time.perf_counter()
                            def _do_bel(jb: tuple[int, Any, float, bool, Any]) -> None:
                                w_, no_, _, _, _ = jb
                                advance_belief_with_model(pol_mod, slots[w_], no_, h_cur[:, w_ : w_ + 1, :], normalizer, gro_cal, pol_dev)
                            if bel_pool is not None and len(upd_jobs) > 1:
                                list(bel_pool.map(_do_bel, upd_jobs))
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
                                    ob0, hbn0, _ = f0.wait() if hasattr(f0, "wait") else f0.result()
                                    t_wait_anc += time.perf_counter() - tw0
                                    if not use_async_fpga:
                                        if cached_bc is not None:
                                            cached_bc.write_worker_step(tf0, w, ob0, bi0)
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
                    reset_sched.schedule_next_wave(
                        [cfgs[((it + 1) * nw + w) % len(cfgs)] for w in range(nw)],
                        worker_states=in_flight,
                        modes=["full"] * nw,
                    )
                zeros = np.zeros(nw, dtype=np.float32)
                buf["adv_rew"], buf["ret_rew"] = _compute_gae(buf["rew"], buf["val_r"], buf["done"], zeros)
                buf["adv_cs"], buf["ret_cs"] = _compute_gae(buf["cs"], buf["val_cs"], buf["done"], zeros)
                buf["adv_cf"], buf["ret_cf"] = _compute_gae(buf["cf"], buf["val_cf"], buf["done"], zeros)
                tpu0 = time.perf_counter()
                upd_bc_mode, upd_cached_bc = bc_mode, cached_bc
                if use_async_fpga:
                    arm3_cache = FrozenAnchorCache(t_roll, nw, keys=ANCHOR_SCALAR_KEYS)
                    with torch.no_grad():
                        hg_bc = torch.zeros((1, nw, 64), device=cuda)
                        for t in range(t_roll):
                            dm = torch.from_numpy(buf["ep_start"][t]).to(cuda).unsqueeze(0)
                            hg_bc = torch.where(dm.unsqueeze(-1), torch.zeros_like(hg_bc), hg_bc)
                            h_bc_tw[t] = hg_bc.cpu().numpy()
                            og_bc, hg_bc, _ = anchor_gpu.forward_structured(stack_step_dicts(roll_obs[t], cuda), hg_bc, use_wealth_barrier=False, use_bf16=False)
                            arm3_cache.write_batch_step(t, og_bc)
                    upd_bc_mode, upd_cached_bc = "cached_rollout_fp32", arm3_cache
                if not use_fast:
                    rh, rhb = [torch.from_numpy(h_tw[t]) for t in range(t_roll)], [torch.from_numpy(h_bc_tw[t]) for t in range(t_roll)]
                    um = _ppo_update_chunks(model_gpu.train(), anchor_gpu, opt, roll_obs, rh, rhb, buf, chunk_len=16, ppo_epochs=6, clip_eps=0.20, ent_coef=0.005, kl_bc_coef=0.04, use_wealth_barrier=True, wealth_barrier_scale=0.5, lam_safety=0.25, lam_false=0.25, critic_only=False, target_kl=0.03, shuffle_seed=2026 + it, device=cuda)
                else:
                    um = ppo_update_chunks_fast(model_gpu.train(), anchor_gpu, opt, flat_obs, h_tw, h_bc_tw, buf, chunk_len=16, ppo_epochs=6, device=cuda, bc_mode=upd_bc_mode, cached_bc=upd_cached_bc, use_wealth_barrier=True, wealth_barrier_scale=0.5, lam_safety=0.25, lam_false=0.25, target_kl=0.03, shuffle_seed=2026 + it)
                torch.cuda.synchronize()
                t_upd += time.perf_counter() - tpu0
                kl_last = float(um["kl_bc"])
    finally:
        if bel_pool is not None:
            bel_pool.shutdown(wait=True)
        if anc_pool is not None:
            anc_pool.shutdown(wait=True)
        if fpga_dev is not None:
            fpga_dev.close()
    tot_s = time.perf_counter() - t_all0
    steps = n_iters * t_roll * nw
    return {
        "arm": arm_name, "transitions": steps, "total_s": round(tot_s, 3),
        "env_steps_per_s": round(steps / max(tot_s, 1e-6), 2),
        "reset_s": round(t_rst, 3), "slot_update_s": round(t_supd, 3), "build_step_dict_s": round(t_bsd, 3),
        "policy_infer_s": round(t_inf, 3), "anchor_wait_s": round(t_wait_anc, 3),
        "mujoco_wait_s": round(t_wait_mj, 3), "ppo_update_s": round(t_upd, 3),
        "peak_total_rss_mib": round(peak_rss, 2),
        "peak_gpu_vram_mib": round(torch.cuda.max_memory_allocated(cuda) / (1024.0 * 1024.0), 2),
        "kl_bc": round(kl_last, 6), "zero_torch_ok": zt_ok,
        "fpga_tripped": bool(fpga_runner.tripped) if fpga_runner is not None else False,
    }


ARMS = (
    "Arm0_Baseline_GPU",
    "Arm1_Host_SyncCpuAnchor_1T",
    "Arm2_Host_AsyncCpuAnchor_4T",
    "Arm3_TriTier_AsyncFpgaAnchor_4T",
)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("unit", "arm", "all"), default="all")
    ap.add_argument("--arm", choices=ARMS, default=ARMS[0])
    ap.add_argument("--out", default=str(OUT_JSON))
    args = ap.parse_args()
    out_p = Path(args.out)
    if args.mode == "unit":
        torch.set_num_threads(1)
        model_cpu, norm, _, _ = load_v3_checkpoint(CKPT, torch.device("cpu"))
        prior = load_l1_frozen_belief_prior(device="cpu")
        cfgs = _safe_dev_cfgs(24)
        eps = torch.load(ARCHIVE_DIR / "bc_demos_v32_pilot/bc_shard_00.pt", map_location="cpu", weights_only=False)
        res = {"check_a_q1": _check_a_q1(prior, norm, cfgs), "check_b_q2": _check_b_q2(model_cpu, eps), "check_c_q6": _check_c_q6(model_cpu, eps)}
        out_p.write_text(json.dumps(res, indent=2), encoding="utf-8")
        return
    if args.mode == "arm":
        torch.set_num_threads(1)
        res = _run_isolated_arm(args.arm)
        out_p.write_text(json.dumps(res, indent=2), encoding="utf-8")
        return
    scratch = ROOT / "src" / "bench" / "_reverify_tmp"
    scratch.mkdir(parents=True, exist_ok=True)
    merged: dict[str, Any] = {"arms": {}}
    u_out = scratch / "unit.json"
    print("[Reverify] Running isolated unit checks (Q1/Q2/Q6)...", flush=True)
    subprocess.run([sys.executable, __file__, "--mode", "unit", "--out", str(u_out)], check=True)
    merged.update(json.loads(u_out.read_text(encoding="utf-8")))
    for arm in ARMS:
        a_out = scratch / f"{arm}.json"
        print(f"[Reverify] Running isolated subprocess: {arm}...", flush=True)
        subprocess.run([sys.executable, __file__, "--mode", "arm", "--arm", arm, "--out", str(a_out)], check=True)
        merged["arms"][arm] = json.loads(a_out.read_text(encoding="utf-8"))
    base_s = merged["arms"]["Arm0_Baseline_GPU"]["env_steps_per_s"]
    a2_s = merged["arms"]["Arm2_Host_AsyncCpuAnchor_4T"]["env_steps_per_s"]
    for a in merged["arms"].values():
        a["speedup_vs_arm0_pct"] = round(100.0 * (a["env_steps_per_s"] - base_s) / max(base_s, 1e-6), 2)
    merged["fpga_vs_async_cpu_delta_pct"] = round(100.0 * (merged["arms"]["Arm3_TriTier_AsyncFpgaAnchor_4T"]["env_steps_per_s"] - a2_s) / max(a2_s, 1e-6), 2)
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(merged, indent=2), encoding="utf-8")
    print(f"Saved {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
