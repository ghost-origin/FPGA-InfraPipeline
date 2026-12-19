"""End-to-end RL training efficiency benchmark with fpga_torch 0.6.0 on RTX 4060 + PYNQ-Z2."""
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
    load_l1_frozen_belief_prior,
    load_v3_checkpoint,
)
from workv5_b1.models.maze_screw_scene import MazeScrewFixtureConfig

CKPT = Path("G:/v1_ghost_lab_archive/workv5_b1_v3_ccpn_assembly/fpga_stage1_readonly_demo/bc_ccpn_full_s29_readonly.pt")
PYNQ_HOST = "192.168.2.99"
PYNQ_PORT = 5001


def _stack_to_dev(step_list: list[dict[str, np.ndarray]], dev: torch.device) -> dict[str, torch.Tensor]:
    keys = list(step_list[0].keys())
    return {k: torch.as_tensor(np.stack([sd[k] for sd in step_list], axis=0), device=dev) for k in keys}


def _ppo_update_gpu(
    model_gpu: nn.Module,
    anchor_gpu: nn.Module,
    opt: torch.optim.Optimizer,
    flat_obs: dict[str, np.ndarray],
    h_buf: np.ndarray,
    h_bc_buf: np.ndarray,
    mb_size: int = 128,
    epochs: int = 4,
) -> tuple[float, float]:
    cuda = torch.device("cuda")
    n_tot = h_buf.shape[1]
    obs_t = {k: torch.as_tensor(v, device=cuda) for k, v in flat_obs.items()}
    h_t = torch.as_tensor(h_buf, device=cuda)
    hbc_t = torch.as_tensor(h_bc_buf, device=cuda)
    rng = np.random.default_rng(2026)
    last_loss, last_kl = 0.0, 0.0
    for _ in range(epochs):
        perm = rng.permutation(n_tot)
        for st in range(0, n_tot, mb_size):
            idx = torch.as_tensor(perm[st : st + mb_size], device=cuda, dtype=torch.long)
            mb = {k: v[idx] for k, v in obs_t.items()}
            out, _, _ = model_gpu.forward_structured(mb, h_t[:, idx, :].contiguous(), use_wealth_barrier=False, use_bf16=False)
            with torch.no_grad():
                bo, _, _ = anchor_gpu.forward_structured(mb, hbc_t[:, idx, :].contiguous(), use_wealth_barrier=False, use_bf16=False)
            lp_m = F.log_softmax(out["maze_logits"].float(), dim=-1)
            p_m = F.softmax(bo["maze_logits"].float(), dim=-1)
            lp_s = F.log_softmax(out["screw_logits"].float(), dim=-1)
            p_s = F.softmax(bo["screw_logits"].float(), dim=-1)
            kl = F.kl_div(lp_m, p_m, reduction="batchmean") + F.kl_div(lp_s, p_s, reduction="batchmean")
            v_loss = F.smooth_l1_loss(out["v_reward"], bo["v_reward"])
            loss = out["maze_logits"].pow(2).mean() * 0.01 + v_loss + 0.04 * kl
            assert torch.isfinite(loss), "Non-finite PPO loss!"
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model_gpu.parameters(), 0.80)
            opt.step()
            last_loss, last_kl = float(loss.item()), float(kl.item())
    return last_loss, last_kl


def _run_workv5_variant(
    tag: str,
    model_cpu: nn.Module,
    normalizer: Any,
    prior: Any,
    cfgs: list[MazeScrewFixtureConfig],
    *,
    use_cache: bool,
    max_models: int,
    use_flat: bool,
    fpga_anchor_runner: AsyncAnchorRunner | None = None,
    pipeline_1step: bool = False,
    n_iters: int = 2,
    steps_per_wave: int = 12,
) -> dict[str, Any]:
    cuda = torch.device("cuda")
    model_gpu = copy.deepcopy(model_cpu).to(cuda).train()
    anchor_gpu = copy.deepcopy(model_cpu).to(cuda).eval()
    for p in anchor_gpu.parameters():
        p.requires_grad_(False)
    opt = torch.optim.Adam(model_gpu.parameters(), lr=1e-4)
    torch.cuda.reset_peak_memory_stats(cuda)
    pool = StressZeroTorchPool(12, 1, use_cache=use_cache, max_models=max_models)
    slots = [UnifiedCCPNBeliefSlot(prior) for _ in range(12)]
    waves = [cfgs[0:12], cfgs[12:24], cfgs[0:12]]
    n_trans = len(waves) * 12 * steps_per_wave
    t_rst = t_step = t_inf = t_pack = t_upd = 0.0
    t_anchor_wait = t_anchor_serial = 0.0
    last_loss = last_kl = 0.0
    t_all0 = time.perf_counter()
    try:
        for _it in range(n_iters):
            h_store = np.empty((1, n_trans, 64), dtype=np.float32)
            hbc_store = np.empty((1, n_trans, 64), dtype=np.float32)
            flat_buf: dict[str, np.ndarray] | None = None
            nested_steps: list[dict[str, np.ndarray]] = []
            cursor = 0
            for wi, wcfgs in enumerate(waves):
                t0 = time.perf_counter()
                obs_list, _ = pool.reset_batch(wcfgs, modes=["full"] * 12)
                pool.enforce_rss_guard()
                t_rst += time.perf_counter() - t0
                for e in range(12):
                    slots[e].reset(obs_list[e])
                h_cur = model_gpu.zero_hidden(12, cuda)
                h_bc_cur = torch.zeros((1, 12, 64), dtype=torch.float32)
                h_bc_gpu = torch.zeros((1, 12, 64), dtype=torch.float32, device=cuda)
                prev_fut = None
                prev_dones = [False] * 12
                for st in range(steps_per_wave):
                    sd_list = [slots[e].build_step_dict(obs_list[e], normalizer) for e in range(12)]
                    t_i0 = time.perf_counter()
                    batch_gpu = _stack_to_dev(sd_list, cuda)
                    h_np = h_cur.detach().cpu().numpy()
                    if fpga_anchor_runner is not None:
                        batch_cpu = _stack_to_dev(sd_list, torch.device("cpu"))
                        if pipeline_1step and prev_fut is not None:
                            tw0 = time.perf_counter()
                            _, h_bc_next_c, _ = prev_fut.wait()
                            t_anchor_wait += time.perf_counter() - tw0
                            for e in range(12):
                                if prev_dones[e]:
                                    h_bc_next_c[:, e, :] = 0.0
                            h_bc_cur = h_bc_next_c
                        hbc_np = h_bc_cur.numpy()
                        fut_bc = fpga_anchor_runner.submit(
                            fpga_anchor_runner.anchor_model.forward_structured,
                            batch_cpu, h_bc_cur, use_wealth_barrier=False, use_bf16=False,
                        )
                        if pipeline_1step:
                            prev_fut = fut_bc
                        with torch.no_grad():
                            out_g, h_next, _ = model_gpu.forward_structured(batch_gpu, h_cur, use_wealth_barrier=False, use_bf16=False)
                        torch.cuda.synchronize()
                    else:
                        ta0 = time.perf_counter()
                        hbc_np = h_bc_gpu.detach().cpu().numpy()
                        with torch.no_grad():
                            out_g, h_next, _ = model_gpu.forward_structured(batch_gpu, h_cur, use_wealth_barrier=False, use_bf16=False)
                            _, h_bc_next_g, _ = anchor_gpu.forward_structured(batch_gpu, h_bc_gpu, use_wealth_barrier=False, use_bf16=False)
                        torch.cuda.synchronize()
                        h_bc_gpu = h_bc_next_g
                        t_anchor_serial += time.perf_counter() - ta0
                    t_inf += time.perf_counter() - t_i0
                    disc_a = torch.argmax(out_g["maze_logits"], dim=-1).cpu().tolist()
                    actions = [{"discrete_action": int(d) % 6, "continuous_params": [1.0, 1.0]} for d in disc_a]
                    t_s0 = time.perf_counter()
                    obs_list, _, dones, _ = pool.step_batch(actions)
                    t_step += time.perf_counter() - t_s0
                    if fpga_anchor_runner is not None and not pipeline_1step:
                        tw0 = time.perf_counter()
                        _, h_bc_next_c, _ = fut_bc.wait()
                        t_anchor_wait += time.perf_counter() - tw0
                        h_bc_cur = h_bc_next_c
                    prev_dones = dones
                    h_cur = h_next
                    for e in range(12):
                        if dones[e]:
                            h_cur[:, e, :] = 0.0
                            h_bc_cur[:, e, :] = 0.0
                            h_bc_gpu[:, e, :] = 0.0
                    t_p0 = time.perf_counter()
                    h_store[:, cursor : cursor + 12, :] = h_np
                    hbc_store[:, cursor : cursor + 12, :] = hbc_np
                    if use_flat:
                        if flat_buf is None:
                            flat_buf = {k: np.empty((n_trans, *v.shape), dtype=v.dtype) for k, v in sd_list[0].items()}
                        for e in range(12):
                            for k, v in sd_list[e].items():
                                flat_buf[k][cursor + e] = v
                    else:
                        nested_steps.extend(sd_list)
                    t_pack += time.perf_counter() - t_p0
                    cursor += 12
                if pipeline_1step and prev_fut is not None:
                    tw0 = time.perf_counter()
                    prev_fut.wait()
                    t_anchor_wait += time.perf_counter() - tw0
                    prev_fut = None
                pool.enforce_rss_guard()
            t_p1 = time.perf_counter()
            if not use_flat:
                flat_buf = {k: np.stack([d[k] for d in nested_steps], axis=0) for k in nested_steps[0].keys()}
            t_pack += time.perf_counter() - t_p1
            t_u0 = time.perf_counter()
            assert flat_buf is not None
            last_loss, last_kl = _ppo_update_gpu(model_gpu, anchor_gpu, opt, flat_buf, h_store, hbc_store, mb_size=128, epochs=4)
            torch.cuda.synchronize()
            t_upd += time.perf_counter() - t_u0
        pstat = pool.ping_stats()
    finally:
        pool.close()
    total_s = time.perf_counter() - t_all0
    tot_steps = n_iters * n_trans
    return {
        "tag": tag, "total_transitions": tot_steps,
        "reset_s": round(t_rst, 3), "mujoco_step_s": round(t_step, 3),
        "policy_anchor_infer_s": round(t_inf, 3), "anchor_wait_s": round(t_anchor_wait, 3),
        "anchor_serial_s": round(t_anchor_serial, 3), "rollout_pack_s": round(t_pack, 3),
        "ppo_update_s": round(t_upd, 3), "total_train_s": round(total_s, 3),
        "env_steps_per_s": round(tot_steps / max(total_s, 1e-6), 2),
        "peak_total_rss_mib": round(pool.peak_total_rss_mib, 2),
        "peak_gpu_vram_mib": round(torch.cuda.max_memory_allocated(cuda) / (1024.0 * 1024.0), 2),
        "cache_hits": pstat["cache_hits"], "cache_misses": pstat["cache_misses"],
        "evictions": pstat["evictions"], "zero_torch_ok": pstat["zero_torch_ok"],
        "final_loss": round(last_loss, 5), "final_kl": round(last_kl, 5),
    }


def _bench_cuda(fn, warmup: int = 2, iters: int = 6) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) * 1000.0 / iters


def _run_scaling_and_autograd(dev: FpgaDevice) -> dict[str, Any]:
    cuda = torch.device("cuda")
    rows: list[dict[str, Any]] = []
    for d in (48, 256, 512, 1024):
        dev.reset_pool()
        actor = nn.Sequential(nn.Linear(d, d), nn.SiLU(), nn.Linear(d, d), nn.SiLU(), nn.Linear(d, d)).to(cuda)
        anchor_cpu = copy.deepcopy(actor).cpu().eval()
        anchor_gpu = copy.deepcopy(actor).eval()
        opt = torch.optim.Adam(actor.parameters(), lr=1e-4)
        lins = [m for m in anchor_cpu if isinstance(m, nn.Linear)]
        f_q8 = FusedMLP(lins, dev, hidden_act="silu", precision="q8")
        f_w4 = FusedMLP(lins, dev, hidden_act="silu", precision="w4")
        gru_c = nn.GRU(d, d, batch_first=True).eval()
        fgru = FpgaGRU.from_gru(gru_c, dev, offload_hh=False) if d <= 512 else None
        for bsz in (12, 32):
            xg = torch.randn(bsz, d, device=cuda)
            xc = xg.cpu()
            def _train_step():
                y = actor(xg)
                loss = y.pow(2).mean()
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
            def _gpu_only():
                with torch.no_grad():
                    _ = anchor_gpu(xg)
                _train_step()
            def _q8_ser():
                _ = f_q8(xc)
                _train_step()
            def _q8_ov():
                fut = f_q8.forward_async(xc)
                _train_step()
                fut.wait()
            def _w4_ov():
                fut = f_w4.forward_async(xc)
                _train_step()
                fut.wait()
            g_ms = _bench_cuda(_gpu_only)
            qs_ms = _bench_cuda(_q8_ser)
            qo_ms = _bench_cuda(_q8_ov)
            wo_ms = _bench_cuda(_w4_ov)
            row = {
                "width": d, "batch_size": bsz,
                "gpu_only_ms": round(g_ms, 3),
                "q8_serial_ms": round(qs_ms, 3),
                "q8_overlap_ms": round(qo_ms, 3),
                "w4_overlap_ms": round(wo_ms, 3),
                "q8_saved_vs_serial_pct": round((qs_ms - qo_ms) / max(qs_ms, 1e-6) * 100.0, 1),
                "q8_speedup_vs_gpu_pct": round((g_ms - qo_ms) / max(g_ms, 1e-6) * 100.0, 1),
                "w4_speedup_vs_gpu_pct": round((g_ms - wo_ms) / max(g_ms, 1e-6) * 100.0, 1),
            }
            if fgru is not None and bsz == 12:
                xgru = torch.randn(4, 4, d)
                t0 = time.perf_counter()
                gy, _ = fgru(xgru)
                row["fgru_4x4_ms"] = round((time.perf_counter() - t0) * 1000.0, 3)
                assert torch.isfinite(gy).all()
            rows.append(row)

    dev.reset_pool()
    torch.manual_seed(2026)
    policy = nn.Sequential(
        FpgaLinear(256, 256, device=dev, act="silu", trainable=True),
        FpgaLinear(256, 6, device=dev, act=None, trainable=True),
    )
    opt_p = torch.optim.Adam(policy.parameters(), lr=3e-2)
    x_rl = torch.randn(16, 256)
    target = torch.randn(16, 6)
    losses = []
    for _ in range(20):
        pred = policy(x_rl)
        loss = F.mse_loss(pred, target)
        assert torch.isfinite(loss)
        opt_p.zero_grad()
        loss.backward()
        opt_p.step()
        sync_model_weights(policy)
        losses.append(float(loss.item()))
    assert losses[-1] < 0.3 * losses[0], f"Convergence failed: {losses[0]:.4f} -> {losses[-1]:.4f}"
    return {
        "scaling_curve": rows,
        "autograd_20step": {
            "loss_step_0": round(losses[0], 4),
            "loss_step_10": round(losses[10], 4),
            "loss_step_19": round(losses[-1], 4),
            "ratio_final_to_init": round(losses[-1] / max(losses[0], 1e-6), 4),
        },
    }


def main() -> None:
    specs = build_eval_episode_specs("dev_30_39")
    assert all(not (468 <= int(s["seed"]) <= 483) for s in specs), "Blind test domain forbidden!"
    cfgs = [MazeScrewFixtureConfig(**s) for s in specs[:24]]
    model_cpu, normalizer, _, _ = load_v3_checkpoint(CKPT, torch.device("cpu"))
    prior = load_l1_frozen_belief_prior("cpu")

    res_a = _run_workv5_variant("A_Baseline", model_cpu, normalizer, prior, cfgs, use_cache=False, max_models=0, use_flat=False)
    print(f"[A_Baseline] s={res_a['total_train_s']} sps={res_a['env_steps_per_s']} rss={res_a['peak_total_rss_mib']}MiB")
    res_b = _run_workv5_variant("B_HostMemOpt", model_cpu, normalizer, prior, cfgs, use_cache=False, max_models=0, use_flat=True)
    print(f"[B_HostMemOpt] s={res_b['total_train_s']} sps={res_b['env_steps_per_s']} rss={res_b['peak_total_rss_mib']}MiB")

    with FpgaDevice(PYNQ_HOST, PYNQ_PORT, rx_fp16=True) as dev:
        dev.reset_pool()
        anchor_fpga = copy.deepcopy(model_cpu).eval()
        offload_ccpn_anchor(anchor_fpga, dev, fpga_max_rows=600, keep_originals=False)
        runner = AsyncAnchorRunner(anchor_fpga, dev)
        res_c = _run_workv5_variant(
            "C_NaiveFpgaOverlap", model_cpu, normalizer, prior, cfgs,
            use_cache=False, max_models=0, use_flat=True, fpga_anchor_runner=runner, pipeline_1step=False,
        )
        print(f"[C_NaiveFpgaOverlap] s={res_c['total_train_s']} sps={res_c['env_steps_per_s']} wait={res_c['anchor_wait_s']}s")
        res_d = _run_workv5_variant(
            "D_CpmPipelinedFpgaOpt", model_cpu, normalizer, prior, cfgs,
            use_cache=False, max_models=0, use_flat=True, fpga_anchor_runner=runner, pipeline_1step=True,
        )
        print(f"[D_CpmPipelinedFpgaOpt] s={res_d['total_train_s']} sps={res_d['env_steps_per_s']} wait={res_d['anchor_wait_s']}s")
        exp2 = _run_scaling_and_autograd(dev)
        print(f"[EXP2] Autograd 20-step: {exp2['autograd_20step']}")

    speedups = {
        "B_vs_A_throughput_x": round(res_b["env_steps_per_s"] / max(res_a["env_steps_per_s"], 1e-6), 3),
        "C_vs_B_throughput_x": round(res_c["env_steps_per_s"] / max(res_b["env_steps_per_s"], 1e-6), 3),
        "D_vs_B_throughput_x": round(res_d["env_steps_per_s"] / max(res_b["env_steps_per_s"], 1e-6), 3),
        "D_vs_A_throughput_x": round(res_d["env_steps_per_s"] / max(res_a["env_steps_per_s"], 1e-6), 3),
        "anchor_wait_reduction_pct": round((res_c["anchor_wait_s"] - res_d["anchor_wait_s"]) / max(res_c["anchor_wait_s"], 1e-6) * 100.0, 1),
    }
    out = {
        "workv5_e2e_ppo": {
            "A_Baseline": res_a, "B_HostMemOpt": res_b,
            "C_NaiveFpgaOverlap": res_c, "D_CpmPipelinedFpgaOpt": res_d,
            "speedups": speedups,
        },
        "exp2_general_rl": exp2,
    }
    out_path = ROOT / "docs" / "bench_rl_training_e2e.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"[DONE] Saved -> {out_path}")


if __name__ == "__main__":
    main()
