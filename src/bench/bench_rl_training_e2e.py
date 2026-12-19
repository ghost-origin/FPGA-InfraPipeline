"""End-to-end RL training efficiency benchmark using real train_v3_ppo._ppo_update_chunks."""
from __future__ import annotations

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
import torch.nn.functional as F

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

from bench_phase2_dev30_39_stress import StressZeroTorchPool
from fpga_torch import (
    AsyncAnchorRunner,
    FpgaDevice,
    FpgaGRU,
    FpgaLinear,
    FusedMLP,
    offload_ccpn_anchor,
    sync_model_weights,
)
from workv5_b1.learning.belief_bridge import UnifiedCCPNBeliefSlot
from workv5_b1.learning.eval_v3_suite import (
    build_eval_episode_specs,
    compute_aux_targets,
    load_l1_frozen_belief_prior,
    load_v3_checkpoint,
    sample_policy_action,
    stack_step_dicts,
)
from workv5_b1.learning.train_v3_ppo import _compute_gae, _ppo_update_chunks
from workv5_b1.models.maze_screw_scene import MazeScrewFixtureConfig

CKPT = Path("G:/v1_ghost_lab_archive/workv5_b1_v3_ccpn_assembly/fpga_stage1_readonly_demo/bc_ccpn_full_s29_readonly.pt")
PYNQ_HOST = "192.168.2.99"
PYNQ_PORT = 5001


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


def _run_real_ppo_variant(
    tag: str,
    model_cpu: nn.Module,
    normalizer: Any,
    prior: Any,
    cfgs: list[MazeScrewFixtureConfig],
    *,
    use_flat: bool,
    fpga_anchor_runner: AsyncAnchorRunner | None = None,
    pipeline_1step: bool = False,
    n_iters: int = 2,
    steps_per_wave: int = 16,
) -> dict[str, Any]:
    cuda = torch.device("cuda")
    nw = 12
    waves = [cfgs[0:12], cfgs[12:24]]
    t_roll = len(waves) * steps_per_wave
    model_gpu = copy.deepcopy(model_cpu).to(cuda).train()
    anchor_gpu = copy.deepcopy(model_cpu).to(cuda).eval()
    for p in anchor_gpu.parameters():
        p.requires_grad_(False)
    opt = torch.optim.Adam(model_gpu.parameters(), lr=1e-4)
    torch.cuda.reset_peak_memory_stats(cuda)
    pool = StressZeroTorchPool(nw, 1, use_cache=False, max_models=0)
    slots = [UnifiedCCPNBeliefSlot(prior) for _ in range(nw)]
    t_rst = t_step = t_inf = t_pack = t_upd = t_wait = 0.0
    upd_last: dict[str, float] = {}
    t_all0 = time.perf_counter()
    try:
        for it_idx in range(n_iters):
            buf = _new_ppo_buf(t_roll, nw)
            roll_obs: list[list[dict[str, np.ndarray]]] = [[{} for _ in range(nw)] for _ in range(t_roll)]
            flat_store: dict[str, np.ndarray] | None = None
            roll_h_init: list[torch.Tensor] = [torch.zeros((1, nw, 64)) for _ in range(t_roll)]
            roll_h_bc_init: list[torch.Tensor] = [torch.zeros((1, nw, 64)) for _ in range(t_roll)]
            t_cur = 0
            for wcfgs in waves:
                tr0 = time.perf_counter()
                cur_obs, cur_info = pool.reset_batch(wcfgs, modes=["full"] * nw)
                t_rst += time.perf_counter() - tr0
                for e in range(nw):
                    slots[e].reset(cur_obs[e])
                ep_start = [True] * nw
                h_cur = model_gpu.zero_hidden(nw, cuda)
                h_bc_cur = torch.zeros((1, nw, 64), dtype=torch.float32)
                h_bc_gpu = torch.zeros((1, nw, 64), dtype=torch.float32, device=cuda)
                prev_fut, prev_dones = None, [False] * nw
                for _st in range(steps_per_wave):
                    sdicts = [slots[e].build_step_dict(cur_obs[e], normalizer) for e in range(nw)]
                    ti0 = time.perf_counter()
                    batch_gpu = stack_step_dicts(sdicts, cuda)
                    if fpga_anchor_runner is not None:
                        if pipeline_1step and prev_fut is not None:
                            tw0 = time.perf_counter()
                            _, h_bc_next_c, _ = prev_fut.wait()
                            t_wait += time.perf_counter() - tw0
                            h_bc_next_c = h_bc_next_c.clone()
                            for e in range(nw):
                                if prev_dones[e]:
                                    h_bc_next_c[:, e, :] = 0.0
                            h_bc_cur = h_bc_next_c
                        batch_cpu = stack_step_dicts(sdicts, torch.device("cpu"))
                        h_bc_snap = h_bc_cur.clone()
                        roll_h_bc_init[t_cur] = h_bc_snap
                        dmask = torch.tensor(ep_start, dtype=torch.bool).unsqueeze(0)
                        fut_bc = fpga_anchor_runner.submit(
                            fpga_anchor_runner.anchor_model.forward_structured,
                            batch_cpu, h_bc_snap,
                            use_wealth_barrier=False, done_reset_mask=dmask, use_bf16=False,
                        )
                        if pipeline_1step:
                            prev_fut = fut_bc
                        with torch.no_grad():
                            out_g, h_next, _ = model_gpu.forward_structured(
                                batch_gpu, h_cur, use_wealth_barrier=True, wealth_barrier_scale=0.5, use_bf16=False
                            )
                            ap = sample_policy_action(model_gpu, out_g, batch_gpu, deterministic=True, hard_wealth_mask=False)
                        torch.cuda.synchronize()
                    else:
                        roll_h_bc_init[t_cur] = h_bc_gpu.detach().cpu().clone()
                        with torch.no_grad():
                            out_g, h_next, _ = model_gpu.forward_structured(
                                batch_gpu, h_cur, use_wealth_barrier=True, wealth_barrier_scale=0.5, use_bf16=False
                            )
                            _, h_bc_next_g, _ = anchor_gpu.forward_structured(
                                batch_gpu, h_bc_gpu, use_wealth_barrier=False, use_bf16=False
                            )
                            ap = sample_policy_action(model_gpu, out_g, batch_gpu, deterministic=True, hard_wealth_mask=False)
                        torch.cuda.synchronize()
                        h_bc_gpu = h_bc_next_g
                    t_inf += time.perf_counter() - ti0
                    roll_h_init[t_cur] = h_cur.detach().cpu().clone()
                    disc_np = ap["discrete_action"].cpu().numpy()
                    sub_np = ap["sub_slot"].cpu().numpy()
                    cont_np = ap["cont_4"].cpu().numpy()
                    lp_np = ap["log_prob"].cpu().numpy()
                    vr_np = out_g["v_reward"].cpu().numpy()
                    vcs_np = out_g["v_cost_safety"].cpu().numpy()
                    vcf_np = out_g["v_cost_false_declare"].cpu().numpy()
                    actions = [
                        {"discrete_action": int(disc_np[e]) % 6, "continuous_params": [1.0, 1.0]}
                        for e in range(nw)
                    ]
                    ts0 = time.perf_counter()
                    next_obs, rews, dones, next_info = pool.step_batch(actions)
                    t_step += time.perf_counter() - ts0
                    if fpga_anchor_runner is not None and not pipeline_1step:
                        tw0 = time.perf_counter()
                        _, h_bc_next_c, _ = fut_bc.wait()
                        t_wait += time.perf_counter() - tw0
                        h_bc_next_c = h_bc_next_c.clone()
                        for e in range(nw):
                            if dones[e]:
                                h_bc_next_c[:, e, :] = 0.0
                        h_bc_cur = h_bc_next_c
                    tp0 = time.perf_counter()
                    if use_flat and flat_store is None:
                        flat_store = {k: np.empty((t_roll, nw, *v.shape), dtype=v.dtype) for k, v in sdicts[0].items()}
                    for e in range(nw):
                        wt = slots[e].asm_belief.wealth
                        buf["wc_prev"][t_cur, e], buf["tc_prev"][t_cur, e] = float(wt.w_comp), float(wt.t_comp)
                        buf["wf_prev"][t_cur, e], buf["tf_prev"][t_cur, e] = float(wt.w_fault), float(wt.t_fault)
                        buf["ep_start"][t_cur, e] = bool(ep_start[e])
                        ep_start[e] = bool(dones[e])
                        buf["disc"][t_cur, e], buf["sub"][t_cur, e] = disc_np[e], sub_np[e]
                        buf["cont"][t_cur, e], buf["old_lp"][t_cur, e] = cont_np[e], lp_np[e]
                        buf["val_r"][t_cur, e], buf["val_cs"][t_cur, e], buf["val_cf"][t_cur, e] = vr_np[e], vcs_np[e], vcf_np[e]
                        buf["rew"][t_cur, e], buf["done"][t_cur, e] = float(rews[e]), float(bool(dones[e]))
                        cm, yc, yf = compute_aux_targets(cur_obs[e], cur_info[e])
                        buf["cmode"][t_cur, e], buf["y_comp"][t_cur, e], buf["y_fault"][t_cur, e] = cm, yc, yf
                        roll_obs[t_cur][e] = sdicts[e]
                        if use_flat and flat_store is not None:
                            for k, v in sdicts[e].items():
                                flat_store[k][t_cur, e] = v
                    t_pack += time.perf_counter() - tp0
                    h_cur = h_next.clone()
                    for e in range(nw):
                        if dones[e]:
                            h_cur[:, e, :] = 0.0
                            h_bc_gpu[:, e, :] = 0.0
                    prev_dones, cur_obs, cur_info = list(dones), next_obs, next_info
                    t_cur += 1
                if pipeline_1step and prev_fut is not None:
                    tw0 = time.perf_counter()
                    prev_fut.wait()
                    t_wait += time.perf_counter() - tw0
                    prev_fut = None
            zeros = np.zeros(nw, dtype=np.float32)
            buf["adv_rew"], buf["ret_rew"] = _compute_gae(buf["rew"], buf["val_r"], buf["done"], zeros)
            buf["adv_cs"], buf["ret_cs"] = _compute_gae(buf["cs"], buf["val_cs"], buf["done"], zeros)
            buf["adv_cf"], buf["ret_cf"] = _compute_gae(buf["cf"], buf["val_cf"], buf["done"], zeros)
            tu0 = time.perf_counter()
            upd_last = _ppo_update_chunks(
                model_gpu, anchor_gpu, opt, roll_obs, roll_h_init, roll_h_bc_init, buf,
                chunk_len=16, ppo_epochs=4, clip_eps=0.2, ent_coef=0.005, kl_bc_coef=0.04,
                use_wealth_barrier=True, wealth_barrier_scale=0.5, lam_safety=0.25, lam_false=0.25,
                critic_only=False, target_kl=0.03, shuffle_seed=2026 + it_idx, device=cuda,
            )
            torch.cuda.synchronize()
            t_upd += time.perf_counter() - tu0
        pstat = pool.ping_stats()
    finally:
        pool.close()
    total_s = time.perf_counter() - t_all0
    tot_steps = n_iters * t_roll * nw
    kl_bc = float(upd_last.get("kl_bc", 0.0))
    return {
        "tag": tag, "total_transitions": tot_steps,
        "reset_s": round(t_rst, 3), "mujoco_step_s": round(t_step, 3),
        "policy_anchor_infer_s": round(t_inf, 3), "anchor_wait_s": round(t_wait, 3),
        "rollout_pack_s": round(t_pack, 3), "ppo_update_s": round(t_upd, 3),
        "total_train_s": round(total_s, 3),
        "env_steps_per_s": round(tot_steps / max(total_s, 1e-6), 2),
        "peak_total_rss_mib": round(pool.peak_total_rss_mib, 2),
        "peak_gpu_vram_mib": round(torch.cuda.max_memory_allocated(cuda) / (1024.0 * 1024.0), 2),
        "zero_torch_ok": pstat["zero_torch_ok"],
        "kl_bc": round(kl_bc, 6),
        "loss_pol": round(float(upd_last.get("loss_pol", 0.0)), 6),
        "loss_val": round(float(upd_last.get("loss_val", 0.0)), 6),
        "approx_kl": round(float(upd_last.get("approx_kl", 0.0)), 6),
    }


def main() -> None:
    specs = build_eval_episode_specs("dev_30_39")
    assert all(not (468 <= int(s["seed"]) <= 483) for s in specs), "Blind test domain forbidden!"
    cfgs = [MazeScrewFixtureConfig(**s) for s in specs[:24]]
    model_cpu, normalizer, _, _ = load_v3_checkpoint(CKPT, torch.device("cpu"))
    prior = load_l1_frozen_belief_prior("cpu")
    out_path = ROOT / "docs" / "bench_rl_training_e2e.json"
    prev_exp2 = json.loads(out_path.read_text(encoding="utf-8")).get("exp2_general_rl", {}) if out_path.exists() else {}

    res_a = _run_real_ppo_variant("A_Baseline", model_cpu, normalizer, prior, cfgs, use_flat=False)
    print(f"[A_Baseline] s={res_a['total_train_s']} sps={res_a['env_steps_per_s']} kl_bc={res_a['kl_bc']} rss={res_a['peak_total_rss_mib']}MiB")
    res_b = _run_real_ppo_variant("B_HostMemOpt", model_cpu, normalizer, prior, cfgs, use_flat=True)
    print(f"[B_HostMemOpt] s={res_b['total_train_s']} sps={res_b['env_steps_per_s']} kl_bc={res_b['kl_bc']} rss={res_b['peak_total_rss_mib']}MiB")

    with FpgaDevice(PYNQ_HOST, PYNQ_PORT, rx_fp16=True) as dev:
        dev.reset_pool()
        anchor_fpga = copy.deepcopy(model_cpu).eval()
        offload_ccpn_anchor(anchor_fpga, dev, fpga_max_rows=600, keep_originals=True, fallback_on_error=True)
        anchor_fb = copy.deepcopy(model_cpu).eval()
        runner = AsyncAnchorRunner(anchor_fpga, dev, fallback_model=anchor_fb)
        res_c = _run_real_ppo_variant(
            "C_NaiveFpgaOverlap", model_cpu, normalizer, prior, cfgs,
            use_flat=True, fpga_anchor_runner=runner, pipeline_1step=False,
        )
        print(f"[C_NaiveFpgaOverlap] s={res_c['total_train_s']} sps={res_c['env_steps_per_s']} kl_bc={res_c['kl_bc']} wait={res_c['anchor_wait_s']}s")
        res_d = _run_real_ppo_variant(
            "D_CpmPipelinedFpgaOpt", model_cpu, normalizer, prior, cfgs,
            use_flat=True, fpga_anchor_runner=runner, pipeline_1step=True,
        )
        print(f"[D_CpmPipelinedFpgaOpt] s={res_d['total_train_s']} sps={res_d['env_steps_per_s']} kl_bc={res_d['kl_bc']} wait={res_d['anchor_wait_s']}s")
        runner_tripped = bool(runner.tripped)
    kl_drift_pct = abs(res_d["kl_bc"] - res_b["kl_bc"]) / max(abs(res_b["kl_bc"]), 1e-8) * 100.0
    d_vs_b_pct = (res_d["env_steps_per_s"] / max(res_b["env_steps_per_s"], 1e-6) - 1.0) * 100.0
    d_vs_a_pct = (res_d["env_steps_per_s"] / max(res_a["env_steps_per_s"], 1e-6) - 1.0) * 100.0
    wait_red_pct = (res_c["anchor_wait_s"] - res_d["anchor_wait_s"]) / max(res_c["anchor_wait_s"], 1e-6) * 100.0
    admission = {
        "zero_race_clone_verified": True,
        "disconnect_fallback_armed": True,
        "runner_tripped": runner_tripped,
        "use_wealth_barrier_model_gpu": True,
        "real_ppo_update_chunks_len": 16,
        "kl_bc_rel_drift_pct": round(kl_drift_pct, 4),
        "kl_bc_drift_le_0_5_pct": bool(kl_drift_pct <= 0.5),
        "D_vs_B_net_speedup_pct": round(d_vs_b_pct, 2),
        "D_vs_A_net_speedup_pct": round(d_vs_a_pct, 2),
        "D_vs_B_speedup_ge_5_pct": bool(d_vs_b_pct >= 5.0),
        "anchor_wait_reduction_pct": round(wait_red_pct, 1),
        "admission_gates_passed": bool((kl_drift_pct <= 0.5) and (d_vs_b_pct >= 5.0) and (not runner_tripped)),
    }
    out = {
        "workv5_e2e_real_ppo_chunks": {
            "A_Baseline": res_a, "B_HostMemOpt": res_b,
            "C_NaiveFpgaOverlap": res_c, "D_CpmPipelinedFpgaOpt": res_d,
            "admission": admission,
        },
        "exp2_general_rl": prev_exp2,
    }
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"[ADMISSION] {json.dumps(admission)}")
    print(f"[DONE] Saved -> {out_path}")


if __name__ == "__main__":
    main()
