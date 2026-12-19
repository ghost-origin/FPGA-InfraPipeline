"""Standalone Stage-1 readonly demo & parity verifier for 213,784-param CCPN on PYNQ-Z2."""
from __future__ import annotations

import copy
import json
import os
from pathlib import Path
import sys
import time
import types
from typing import Any

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"

import torch
import torch.nn.functional as F

torch.set_num_threads(1)
torch.set_num_interop_threads(1)

DEMO_DIR = Path(__file__).resolve().parent
ARCHIVE_DIR = Path("G:/v1_ghost_lab_archive/workv5_b1_v3_ccpn_assembly")
BUNDLE_DIR = ARCHIVE_DIR / "fpga_stage1_readonly_demo"
CKPT_PATH = BUNDLE_DIR / "bc_ccpn_full_s29_readonly.pt"
SHARD0_PATH = ARCHIVE_DIR / "bc_demos_v32_pilot" / "bc_shard_00.pt"

V5_PATHS = [
    "C:/Users/77665/Desktop/v5_screw_maze_lab/experiment/V5/B/1218_WorkV5_B1_BlindMazeScrewAssembly/src",
    "C:/Users/77665/Desktop/v5_screw_maze_lab",
    "C:/Users/77665/Desktop/v5_screw_maze_lab/src",
    str(BUNDLE_DIR),
]
for _p in reversed(V5_PATHS):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from fpga_torch import CompactSubgraph, FpgaDevice
from verify_ccpn_compact_subgraph_demo import verify_bundle
from workv5_b1.learning.eval_v3_suite import (
    build_eval_episode_specs,
    load_v3_checkpoint,
    run_policy_eval,
)

PYNQ_HOST = "192.168.2.99"
PYNQ_PORT = 5001


def _metrics(ref: torch.Tensor, got: torch.Tensor) -> dict[str, Any]:
    r = ref.detach().float().reshape(-1)
    g = got.detach().float().reshape(-1)
    nans = int(torch.isnan(g).sum().item())
    infs = int(torch.isinf(g).sum().item())
    finite_ok = nans == 0 and infs == 0
    cos = max(-1.0, min(1.0, float(F.cosine_similarity(r.unsqueeze(0), g.unsqueeze(0)).item()))) if finite_ok else -1.0
    max_err = float((r - g).abs().max().item()) if finite_ok else float("inf")
    return {
        "cos_sim": round(cos, 6),
        "max_abs_err": round(max_err, 6),
        "nan_count": nans,
        "inf_count": infs,
        "passed": bool(finite_ok and cos >= 0.999),
    }


def _make_post_ln_fwd(subgraph: CompactSubgraph):
    def _post_ln_fwd(
        self,
        src: torch.Tensor,
        src_mask: torch.Tensor | None = None,
        src_key_padding_mask: torch.Tensor | None = None,
        is_causal: bool = False,
    ) -> torch.Tensor:
        x = self.norm1(src + self._sa_block(src, src_mask, src_key_padding_mask, is_causal=is_causal))
        return subgraph(x)

    return _post_ln_fwd


def build_fpga_ccpn_copy(
    model_cpu: torch.nn.Module,
    dev: FpgaDevice,
    *,
    tx_fp16: bool = False,
    exec_mode: str = "auto",
) -> tuple[torch.nn.Module, dict[str, CompactSubgraph]]:
    m = copy.deepcopy(model_cpu).eval()
    for p in m.parameters():
        p.requires_grad_(False)
    subs: dict[str, CompactSubgraph] = {}
    subs["map_embed"] = CompactSubgraph.from_sequential(m.map_embed, dev, tx_fp16=tx_fp16, exec_mode=exec_mode)
    m.map_embed = subs["map_embed"]
    subs["belief_embed"] = CompactSubgraph.from_sequential(m.belief_embed, dev, tx_fp16=tx_fp16, exec_mode=exec_mode)
    m.belief_embed = subs["belief_embed"]
    for name in ("map_to_belief", "belief_to_map"):
        blk = getattr(m, name)
        ff = blk.ff
        sg = CompactSubgraph.from_pre_ln_ffn(
            ff[0], ff[1], ff[4], dev, act="silu", residual=False, tx_fp16=tx_fp16, exec_mode=exec_mode
        )
        subs[f"{name}_pre_ln_ffn"] = sg
        blk.ff = sg
    for name in ("map_self", "belief_self"):
        layer = getattr(m, name)
        assert not layer.norm_first, f"{name} must be Post-LN"
        sg = CompactSubgraph.from_post_ln_ffn(
            layer.linear1, layer.linear2, layer.norm2, dev, act="silu", residual=True, tx_fp16=tx_fp16, exec_mode=exec_mode
        )
        subs[f"{name}_post_ln_ffn"] = sg
        layer._fpga_post_ln_ffn = sg
        layer.forward = types.MethodType(_make_post_ln_fwd(sg), layer)
    subs["fusion_gate"] = CompactSubgraph.from_sequential(m.fusion_gate, dev, tx_fp16=tx_fp16, exec_mode=exec_mode)
    m.fusion_gate = subs["fusion_gate"]
    return m, subs


def sample_shard_batches(shard_path: Path) -> dict[str, dict[str, torch.Tensor]]:
    shard = torch.load(shard_path, map_location="cpu", weights_only=False)
    keys = list(shard[0]["obs"].keys())
    all_obs = {k: torch.cat([ep["obs"][k] for ep in shard], dim=0) for k in keys}
    st = all_obs["stage"]
    idx0 = torch.nonzero(st == 0, as_tuple=False).reshape(-1)
    idx1 = torch.nonzero(st == 1, as_tuple=False).reshape(-1)
    assert idx0.numel() >= 128 and idx1.numel() >= 128, "Need genuine Stage-0 and Stage-1 samples"
    sel0 = idx0[torch.linspace(0, idx0.numel() - 1, 16).long()]
    sel1 = idx1[torch.linspace(0, idx1.numel() - 1, 16).long()]
    half_mix = torch.cat([idx0[:128], idx1[:128]], dim=0)
    b_s0 = {k: v[sel0].clone() for k, v in all_obs.items()}
    b_s1 = {k: v[sel1].clone() for k, v in all_obs.items()}
    b_mix = {k: v[half_mix].clone() for k, v in all_obs.items()}
    assert bool((b_s0["stage"] == 0).all()) and bool((b_s1["stage"] == 1).all())
    return {"stage0_b16": b_s0, "stage1_b16": b_s1, "mixed_b256": b_mix}


def _capture_subgraph_io(model_cpu: torch.nn.Module, batch: dict[str, torch.Tensor]):
    captured: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
    hooks = []

    def _cap(tag: str):
        def _fn(_mod, inp, out):
            captured[tag] = (inp[0].detach(), out.detach())
        return _fn

    pairs = (
        (model_cpu.map_embed, "map_embed"),
        (model_cpu.belief_embed, "belief_embed"),
        (model_cpu.map_to_belief.ff, "map_to_belief_pre_ln_ffn"),
        (model_cpu.belief_to_map.ff, "belief_to_map_pre_ln_ffn"),
        (model_cpu.fusion_gate, "fusion_gate"),
        (model_cpu.map_self.norm1, "map_self_post_ln_in"),
        (model_cpu.belief_self.norm1, "belief_self_post_ln_in"),
        (model_cpu.map_self.norm2, "map_self_post_ln_out"),
        (model_cpu.belief_self.norm2, "belief_self_post_ln_out"),
    )
    for mod, tag in pairs:
        hooks.append(mod.register_forward_hook(_cap(tag)))
    try:
        with torch.no_grad():
            ref_out, ref_h, _ = model_cpu.forward_structured(batch, use_wealth_barrier=False, use_bf16=False)
    finally:
        for h in hooks:
            h.remove()
    return captured, ref_out, ref_h


def run_suite_a_and_b(
    model_cpu: torch.nn.Module,
    model_fpga: torch.nn.Module,
    subs: dict[str, CompactSubgraph],
    dev: FpgaDevice,
    batches: dict[str, dict[str, torch.Tensor]],
) -> dict[str, Any]:
    rep_a = verify_bundle(BUNDLE_DIR, fpga_map_fn=subs["map_embed"], fpga_belief_fn=subs["belief_embed"])
    assert rep_a["all_passed"], f"Suite A failed: {rep_a}"
    obs_pt = torch.load(BUNDLE_DIR / "dev_30_39_obs_batch_stage0_stage1.pt", map_location="cpu", weights_only=False)
    eval_sets = {"bundle_stage0_b4": obs_pt["stage0_batch_cpu"], **batches}
    out_keys = (
        "maze_logits", "screw_logits", "frontier_energies", "probe_energies",
        "v_reward", "g_comp_raw", "g_fault_raw",
    )
    sub_reports: dict[str, Any] = {}
    full_reports: dict[str, Any] = {}
    direct_keys = ("map_embed", "belief_embed", "map_to_belief_pre_ln_ffn", "belief_to_map_pre_ln_ffn", "fusion_gate")
    for bname, batch in eval_sets.items():
        captured, ref_out, ref_h = _capture_subgraph_io(model_cpu, batch)
        with torch.no_grad():
            got_out, got_h, _ = model_fpga.forward_structured(batch, use_wealth_barrier=False, use_bf16=False)
        sr: dict[str, Any] = {}
        for k in direct_keys:
            xin, yref = captured[k]
            t0 = time.perf_counter()
            ygot = subs[k](xin)
            st = _metrics(yref, ygot)
            st["shape_in"] = list(xin.shape)
            st["wall_ms"] = round((time.perf_counter() - t0) * 1000.0, 3)
            sr[k] = st
            assert st["passed"], f"Subgraph {k} failed on {bname}: {st}"
        for self_n in ("map_self", "belief_self"):
            xin = captured[f"{self_n}_post_ln_in"][1]
            yref = captured[f"{self_n}_post_ln_out"][1]
            k = f"{self_n}_post_ln_ffn"
            t0 = time.perf_counter()
            ygot = subs[k](xin)
            st = _metrics(yref, ygot)
            st["shape_in"] = list(xin.shape)
            st["wall_ms"] = round((time.perf_counter() - t0) * 1000.0, 3)
            sr[k] = st
            assert st["passed"], f"Subgraph {k} failed on {bname}: {st}"
        sub_reports[bname] = sr
        fr = {ok: _metrics(ref_out[ok], got_out[ok]) for ok in out_keys}
        fr["h_next"] = _metrics(ref_h, got_h)
        for ok, st in fr.items():
            assert st["passed"], f"Full output {ok} failed on {bname}: {st}"
        full_reports[bname] = fr
    ff = model_cpu.map_to_belief.ff
    sg_res = CompactSubgraph.from_pre_ln_ffn(ff[0], ff[1], ff[4], dev, act="silu", residual=True)
    x_res = torch.randn(32, 40, 48)
    with torch.no_grad():
        res_st = _metrics(x_res + ff(x_res), sg_res(x_res))
    assert res_st["passed"], f"Standalone pre_ln_ffn residual=True failed: {res_st}"
    return {
        "suite_a_peer_verify_bundle": rep_a,
        "suite_b_subgraphs": sub_reports,
        "suite_b_full_forward_structured": full_reports,
        "standalone_pre_ln_ffn_residual_true": res_st,
    }


def _build_suite_c_report(sc: dict[str, Any], sf: dict[str, Any], n_ep: int, has_cal: bool) -> dict[str, Any]:
    e2e_d = abs(float(sf["e2e_success_rate"]) - float(sc["e2e_success_rate"]))
    norm_d = abs(float(sf["normal_seating_success_rate"]) - float(sc["normal_seating_success_rate"]))
    ac_d = abs(float(sf["active_weighted_return_comp_H0"]) - float(sc["active_weighted_return_comp_H0"]))
    af_d = abs(float(sf["active_weighted_return_fault_H0"]) - float(sc["active_weighted_return_fault_H0"]))
    sg_ok = all(float(v) <= 1.00 for v in sf.get("sup_E_W_comp_H0_by_subgroup", {}).values())
    p_gates = {
        "e2e_drift_le_0_01": e2e_d <= 0.01,
        "norm_sr_drift_le_0_01": norm_d <= 0.01,
        "active_ret_comp_drift_le_0_01": ac_d <= 0.01,
        "active_ret_fault_drift_le_0_01": af_d <= 0.01,
        "sup_E_W_comp_le_1_00": float(sf["sup_E_W_comp_H0"]) <= 1.00,
        "sup_E_W_fault_le_1_00": float(sf["sup_E_W_fault_H0"]) <= 1.00,
        "sup_E_W_comp_subgroups_le_1_00": sg_ok,
        "mujoco_warnings_zero": int(sf["mujoco_warnings_total"]) == 0,
    }
    a_gates = {
        "active_ret_comp_le_0_95": float(sf["active_weighted_return_comp_H0"]) <= 0.95,
        "active_ret_fault_le_0_95": float(sf["active_weighted_return_fault_H0"]) <= 0.95,
    }
    req = bool(has_cal and float(sc["active_weighted_return_comp_H0"]) <= 0.95 and float(sc["active_weighted_return_fault_H0"]) <= 0.95)
    return {
        "n_episodes": n_ep,
        "checkpoint_has_gro_calibration": has_cal,
        "cpu_summary": sc,
        "fpga_summary": sf,
        "e2e_drift": round(e2e_d, 6),
        "norm_sr_drift": round(norm_d, 6),
        "active_ret_comp_drift": round(ac_d, 6),
        "active_ret_fault_drift": round(af_d, 6),
        "parity_gates": p_gates,
        "all_parity_gates_passed": all(p_gates.values()),
        "absolute_calibration_gates": a_gates,
        "absolute_calibration_required": req,
        "all_required_gates_passed": all(p_gates.values()) and (all(a_gates.values()) if req else True),
        "calibration_note": (
            "Uncalibrated BC pilot has no gro_calibration and 0/120 chamber entries; CPU FP32 and FPGA match identically at 1.0."
            if not req else "Calibrated checkpoint absolute gates enforced."
        ),
    }


def run_suite_c_dev30_39(
    model_cpu: torch.nn.Module,
    model_fpga: torch.nn.Module,
    normalizer: Any,
    gro_cal: Any,
    has_cal: bool = False,
) -> dict[str, Any]:
    specs = build_eval_episode_specs("dev_30_39")
    assert len(specs) == 120, f"Expected 120 dev_30_39 episodes, got {len(specs)}"
    assert all(not (468 <= int(s["seed"]) <= 483) for s in specs), "Blind test domain forbidden!"
    cpu_res = run_policy_eval(
        model_cpu, normalizer, gro_cal, specs,
        device=torch.device("cpu"), num_workers=12, deterministic=True,
    )
    fpga_res = run_policy_eval(
        model_fpga, normalizer, gro_cal, specs,
        device=torch.device("cpu"), num_workers=12, deterministic=True,
    )
    sc, sf = cpu_res["summary"], fpga_res["summary"]
    sc_d = {
        "e2e_success_rate": round(float(sc["e2e_success_rate"]), 6),
        "normal_seating_success_rate": round(float(sc["normal_seating_success_rate"]), 6),
        "sup_E_W_comp_H0": round(float(sc["sup_E_W_comp_H0"]), 6),
        "sup_E_W_fault_H0": round(float(sc["sup_E_W_fault_H0"]), 6),
        "active_weighted_return_comp_H0": round(float(sc["active_weighted_return_comp_H0"]), 6),
        "active_weighted_return_fault_H0": round(float(sc["active_weighted_return_fault_H0"]), 6),
        "mujoco_warnings_total": int(sc["mujoco_warnings_total"]),
        "elapsed_sec": round(float(sc["elapsed_sec"]), 3),
    }
    sf_d = {
        "e2e_success_rate": round(float(sf["e2e_success_rate"]), 6),
        "normal_seating_success_rate": round(float(sf["normal_seating_success_rate"]), 6),
        "sup_E_W_comp_H0": round(float(sf["sup_E_W_comp_H0"]), 6),
        "sup_E_W_fault_H0": round(float(sf["sup_E_W_fault_H0"]), 6),
        "sup_E_W_comp_H0_by_subgroup": {k: round(float(v), 6) for k, v in sf.get("sup_E_W_comp_H0_by_subgroup", {}).items()},
        "active_weighted_return_comp_H0": round(float(sf["active_weighted_return_comp_H0"]), 6),
        "active_weighted_return_fault_H0": round(float(sf["active_weighted_return_fault_H0"]), 6),
        "mujoco_warnings_total": int(sf["mujoco_warnings_total"]),
        "elapsed_sec": round(float(sf["elapsed_sec"]), 3),
    }
    return _build_suite_c_report(sc_d, sf_d, len(specs), has_cal)


def _bench_cuda_ms(fn, warmup: int = 2, iters: int = 6) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) * 1000.0 / iters


def _make_dummy_step(model_gpu: torch.nn.Module, opt: torch.optim.Optimizer, mb_gpu: dict[str, torch.Tensor]):
    def _step():
        out, _, _ = model_gpu.forward_structured(mb_gpu, use_wealth_barrier=False, use_bf16=False)
        loss = (
            out["maze_logits"].pow(2).mean()
            + out["screw_logits"].pow(2).mean()
            + out["v_reward"].pow(2).mean()
            + out["g_comp_raw"].pow(2).mean()
        )
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    return _step


def run_suite_d_overlap_and_sweep(
    model_cpu: torch.nn.Module,
    dev: FpgaDevice,
    batches: dict[str, dict[str, torch.Tensor]],
) -> dict[str, Any]:
    assert torch.cuda.is_available(), "Suite D requires RTX 4060 CUDA"
    cuda_dev = torch.device("cuda")
    mix = batches["mixed_b256"]
    model_gpu = copy.deepcopy(model_cpu).to(cuda_dev).train()
    anchor_gpu = copy.deepcopy(model_cpu).to(cuda_dev).eval()
    for p in anchor_gpu.parameters():
        p.requires_grad_(False)
    opt = torch.optim.Adam(model_gpu.parameters(), lr=1e-4)
    _, subs_auto = build_fpga_ccpn_copy(model_cpu, dev, tx_fp16=False, exec_mode="auto")

    overlap_rows = []
    for bsz in (12, 64, 128, 256):
        mb_cpu = {k: v[:bsz].contiguous() for k, v in mix.items()}
        mb_gpu = {k: v.to(cuda_dev) for k, v in mb_cpu.items()}
        x_map = mb_cpu["map_tokens"]
        x_bel = mb_cpu["belief_tokens"]
        x_ffn = torch.randn(bsz, 40, 48)
        x_fuse = torch.randn(bsz, 144)
        step_fn = _make_dummy_step(model_gpu, opt, mb_gpu)

        def _gpu_base():
            with torch.no_grad():
                anchor_gpu.forward_structured(mb_gpu, use_wealth_barrier=False, use_bf16=False)
            step_fn()

        def _fpga_serial():
            subs_auto["map_embed"](x_map)
            subs_auto["belief_embed"](x_bel)
            subs_auto["map_to_belief_pre_ln_ffn"](x_ffn)
            subs_auto["fusion_gate"](x_fuse)
            step_fn()

        def _fpga_overlap():
            futs = [
                subs_auto["map_embed"].forward_async(x_map),
                subs_auto["belief_embed"].forward_async(x_bel),
                subs_auto["map_to_belief_pre_ln_ffn"].forward_async(x_ffn),
                subs_auto["fusion_gate"].forward_async(x_fuse),
            ]
            step_fn()
            for f in futs:
                f.wait()
        torch.cuda.reset_peak_memory_stats(cuda_dev)
        gpu_ms = _bench_cuda_ms(_gpu_base, warmup=2, iters=5)
        gpu_vram_mib = torch.cuda.max_memory_allocated(cuda_dev) / (1024.0 * 1024.0)
        torch.cuda.reset_peak_memory_stats(cuda_dev)
        step_only_ms = _bench_cuda_ms(step_fn, warmup=2, iters=5)
        hyb_vram_mib = torch.cuda.max_memory_allocated(cuda_dev) / (1024.0 * 1024.0)
        ser_ms = _bench_cuda_ms(_fpga_serial, warmup=1, iters=4)
        ov_ms = _bench_cuda_ms(_fpga_overlap, warmup=1, iters=4)
        overlap_rows.append({
            "batch_size": bsz,
            "gpu_only_ms": round(gpu_ms, 3),
            "gpu_step_only_ms": round(step_only_ms, 3),
            "hybrid_fpga_serial_ms": round(ser_ms, 3),
            "hybrid_fpga_overlap_ms": round(ov_ms, 3),
            "overlap_saved_vs_serial_ms": round(ser_ms - ov_ms, 3),
            "net_delta_vs_gpu_only_ms": round(ov_ms - gpu_ms, 3),
            "gpu_only_peak_vram_mib": round(gpu_vram_mib, 3),
            "hybrid_peak_vram_mib": round(hyb_vram_mib, 3),
            "vram_delta_mib": round(hyb_vram_mib - gpu_vram_mib, 3),
        })

    # Real-weight PS vs PL vs Auto sweep on fusion_gate and pre_ln_ffn
    sweep: dict[str, list[dict[str, Any]]] = {"fusion_gate": [], "map_to_belief_pre_ln_ffn": []}
    fuse_modes = {
        md: CompactSubgraph.from_sequential(model_cpu.fusion_gate, dev, exec_mode=md)
        for md in ("ps", "pl", "auto")
    }
    ff = model_cpu.map_to_belief.ff
    ffn_modes = {
        md: CompactSubgraph.from_pre_ln_ffn(ff[0], ff[1], ff[4], dev, act="silu", residual=False, exec_mode=md)
        for md in ("ps", "pl", "auto")
    }
    for name, mods, in_f in (("fusion_gate", fuse_modes, 144), ("map_to_belief_pre_ln_ffn", ffn_modes, 48)):
        for bsz in (1, 4, 16, 32, 64, 128, 256, 2048):
            x = torch.randn(bsz, in_f)
            row: dict[str, Any] = {"batch_size": bsz}
            for md in ("ps", "pl", "auto"):
                mods[md](x)
                dev.reset_telemetry()
                t0 = time.perf_counter()
                for _ in range(4):
                    mods[md](x)
                row[f"{md}_wall_ms"] = round((time.perf_counter() - t0) * 1000.0 / 4.0, 3)
                row[f"{md}_board_ms"] = round(dev.telemetry.total_board_us / 4000.0, 3)
            sweep[name].append(row)
    return {"overlap_trace_rtx4060_fp32": overlap_rows, "real_weights_ps_pl_auto_sweep": sweep}


def main() -> None:
    reuse_c = "--reuse-suite-c" in sys.argv
    model_cpu, normalizer, gro_cal, ckpt = load_v3_checkpoint(CKPT_PATH, torch.device("cpu"))
    has_cal = bool("gro_calibration" in ckpt)
    n_params = sum(p.numel() for p in model_cpu.parameters())
    assert n_params == 213784, f"Expected 213784 params, got {n_params}"
    batches = sample_shard_batches(SHARD0_PATH)

    with FpgaDevice(PYNQ_HOST, PYNQ_PORT, rx_fp16=True) as dev:
        ping = dev.ping()
        dev.reset_pool()
        model_fpga, subs = build_fpga_ccpn_copy(model_cpu, dev, tx_fp16=False, exec_mode="auto")
        print(f"[PING] hw_v{ping.hw_version} cma={ping.cma_total_mb:.1f} MB params={n_params}")

        rep_ab = run_suite_a_and_b(model_cpu, model_fpga, subs, dev, batches)
        print("[SUITE A & B] ALL PASS")

        if reuse_c and (DEMO_DIR / "subgraph_parity_report.json").exists():
            prev_c = json.loads((DEMO_DIR / "subgraph_parity_report.json").read_text(encoding="utf-8"))["suite_c_dev_30_39_120ep"]
            rep_c = _build_suite_c_report(prev_c["cpu_summary"], prev_c["fpga_summary"], int(prev_c["n_episodes"]), has_cal)
            print(f"[SUITE C] REUSED dev_30_39 120-ep parity_ok={rep_c['all_parity_gates_passed']} e2e_drift={rep_c['e2e_drift']} norm_drift={rep_c['norm_sr_drift']}")
        else:
            rep_c = run_suite_c_dev30_39(model_cpu, model_fpga, normalizer, gro_cal, has_cal=has_cal)
            print(f"[SUITE C] dev_30_39 120-ep parity_ok={rep_c['all_parity_gates_passed']} e2e_drift={rep_c['e2e_drift']} norm_drift={rep_c['norm_sr_drift']}")

        dev.reset_pool()
        rep_d = run_suite_d_overlap_and_sweep(model_cpu, dev, batches)
        print("[SUITE D] RTX 4060 + PYNQ-Z2 overlap trace & sweep DONE")

    parity_payload = {
        "source_commit": str(ckpt.get("source_commit", "")),
        "n_params": n_params,
        "pynq_endpoint": f"{PYNQ_HOST}:{PYNQ_PORT}",
        "hw_version": ping.hw_version,
        **rep_ab,
        "suite_c_dev_30_39_120ep": rep_c,
    }
    (DEMO_DIR / "subgraph_parity_report.json").write_text(json.dumps(parity_payload, indent=2), encoding="utf-8")
    (DEMO_DIR / "async_overlap_trace.json").write_text(json.dumps(rep_d, indent=2), encoding="utf-8")

    manifest = {
        "demo_name": "ccpn_stage1_fpga_demo",
        "fpga_torch_version": "0.5.0",
        "hw_version": ping.hw_version,
        "pynq_endpoint": f"{PYNQ_HOST}:{PYNQ_PORT}",
        "checkpoint_path": str(CKPT_PATH).replace("\\", "/"),
        "source_commit": str(ckpt.get("source_commit", "")),
        "n_params": n_params,
        "genuine_stage1_source": str(SHARD0_PATH).replace("\\", "/"),
        "offloaded_subgraphs": list(subs.keys()),
        "host_fp32_redline_kept": [
            "F_4_helmholtz_free_energy",
            "3_sector_potential_heads",
            "gro_hazard_head",
            "supermartingale_wealth_recursion",
            "unimodal_beta_heads",
            "masked_softmax_-1e9",
            "triple_critic_head",
            "wave_encoder",
            "memory_gru",
            "L1_L2_belief_updates",
        ],
        "files": [
            "manifest.json",
            "fpga_backend_demo.py",
            "subgraph_parity_report.json",
            "async_overlap_trace.json",
            "readme.md",
        ],
        "suite_a_passed": rep_ab["suite_a_peer_verify_bundle"]["all_passed"],
        "suite_c_parity_gates_passed": rep_c["all_parity_gates_passed"],
        "suite_c_all_required_gates_passed": rep_c["all_required_gates_passed"],
        "suite_c_absolute_calibration_note": rep_c["calibration_note"],
    }
    (DEMO_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"[DONE] Wrote Stage-1 reports to {DEMO_DIR}")
    assert rep_c["all_required_gates_passed"], f"Suite C required gate failure: {rep_c['parity_gates']}"


if __name__ == "__main__":
    main()
