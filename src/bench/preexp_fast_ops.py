"""Reusable pipeline optimization prototypes and WorkV5 thin adapter helpers."""
from __future__ import annotations

import math
from typing import Any

import numpy as np
import psutil
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Beta, kl_divergence


def sample_pool_rss_mib(worker_pids: list[int] | tuple[int, ...]) -> float:
    """Sum resident set size in MiB across the main process and worker PIDs."""
    total_bytes = 0
    try:
        total_bytes += psutil.Process().memory_info().rss
    except psutil.Error:
        pass
    for pid in worker_pids:
        try:
            total_bytes += psutil.Process(int(pid)).memory_info().rss
        except psutil.Error:
            pass
    return float(total_bytes) / (1024.0 * 1024.0)


class FlatRolloutBuffer:
    """Pre-allocated contiguous [T, W, ...] buffer with O(1) chunk view assembly."""

    def __init__(self, t_roll: int, num_workers: int) -> None:
        self.t_roll = int(t_roll)
        self.num_workers = int(num_workers)
        self.data: dict[str, np.ndarray] = {}

    def ensure_keys(self, sample: dict[str, np.ndarray]) -> None:
        if self.data:
            return
        for k, v in sample.items():
            arr = np.asarray(v)
            self.data[k] = np.empty((self.t_roll, self.num_workers, *arr.shape), dtype=arr.dtype)

    def write_step(self, t: int, w: int, sdict: dict[str, np.ndarray]) -> None:
        if not self.data:
            self.ensure_keys(sdict)
        for k, v in sdict.items():
            self.data[k][t, w] = v

    def write_batch_step(self, t: int, sdicts: list[dict[str, np.ndarray]]) -> None:
        for w, sd in enumerate(sdicts):
            self.write_step(t, w, sd)

    def to_chunk_tensors(self, chunk_len: int, device: torch.device) -> dict[str, torch.Tensor]:
        assert self.t_roll % chunk_len == 0
        n_cpw = self.t_roll // chunk_len
        n_tot = self.num_workers * n_cpw
        out: dict[str, torch.Tensor] = {}
        for k, arr in self.data.items():
            # [T, W, ...] -> [W, T, ...] -> [W * n_cpw, chunk_len, ...]
            tw_swapped = np.swapaxes(arr, 0, 1)
            flat_np = np.ascontiguousarray(tw_swapped).reshape((n_tot, chunk_len, *arr.shape[2:]))
            t = torch.from_numpy(flat_np)
            out[k] = t.pin_memory().to(device, non_blocking=True) if device.type == "cuda" else t.to(device)
        return out

ANCHOR_SCALAR_KEYS = (
    "maze_logits",
    "maze_alpha",
    "maze_beta",
    "screw_logits",
    "screw_alpha",
    "screw_beta",
)


def extract_bc_anchor_scalars(
    out_dict: dict[str, torch.Tensor], keys: tuple[str, ...] = ANCHOR_SCALAR_KEYS
) -> dict[str, np.ndarray]:
    """Extract compact scalar anchor outputs for the specified tensor keys."""
    return {k: out_dict[k].detach().float().cpu().numpy() for k in keys}


class FrozenAnchorCache:
    """Domain-agnostic cache for frozen anchor outputs across learner epochs."""

    def __init__(self, t_roll: int, num_workers: int, keys: tuple[str, ...] | None = None) -> None:
        self.t_roll = int(t_roll)
        self.num_workers = int(num_workers)
        self.keys = tuple(keys) if keys is not None else ANCHOR_SCALAR_KEYS
        self.buf: dict[str, np.ndarray] = {}

    def write_batch_step(self, t: int, out_dict: dict[str, torch.Tensor]) -> None:
        vals = extract_bc_anchor_scalars(out_dict, self.keys)
        if not self.buf:
            for k, v in vals.items():
                self.buf[k] = np.empty((self.t_roll, self.num_workers, *v.shape[1:]), dtype=np.float32)
        for k, v in vals.items():
            self.buf[k][t] = v

    def write_worker_step(self, t: int, w: int, out_dict: dict[str, torch.Tensor], bi: int = 0) -> None:
        vals = extract_bc_anchor_scalars(out_dict, self.keys)
        if not self.buf:
            for k, v in vals.items():
                self.buf[k] = np.empty((self.t_roll, self.num_workers, *v.shape[1:]), dtype=np.float32)
        for k, v in vals.items():
            self.buf[k][t, w] = v[bi]

    def to_chunk_tensors(self, chunk_len: int, device: torch.device) -> dict[str, torch.Tensor]:
        n_cpw = self.t_roll // chunk_len
        n_tot = self.num_workers * n_cpw
        out: dict[str, torch.Tensor] = {}
        for k, arr in self.buf.items():
            flat = np.ascontiguousarray(np.swapaxes(arr, 0, 1)).reshape((n_tot, chunk_len, *arr.shape[2:]))
            t = torch.from_numpy(flat)
            out[k] = t.pin_memory().to(device, non_blocking=True) if device.type == "cuda" else t.to(device)
        return out


class CpuMirrorPolicySync:
    """Shadow CPU rollout mirror with one-shot parameter copy from GPU learner."""

    def __init__(self, cpu_model: nn.Module) -> None:
        self.cpu_model = cpu_model.eval()
        for p in self.cpu_model.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def sync_from(self, gpu_model: nn.Module) -> None:
        for p_dst, p_src in zip(self.cpu_model.parameters(), gpu_model.parameters()):
            p_dst.copy_(p_src, non_blocking=False)
        for b_dst, b_src in zip(self.cpu_model.buffers(), gpu_model.buffers()):
            b_dst.copy_(b_src, non_blocking=False)


class DualStreamPinnedPrefetcher:
    """Double-buffered pinned staging + CUDA H2D stream prefetcher."""

    def __init__(
        self,
        obs_cpu: dict[str, torch.Tensor],
        tgt_cpu: dict[str, torch.Tensor],
        lengths: np.ndarray,
        device: torch.device,
        max_batch: int = 48,
    ) -> None:
        self.device = device
        self.lengths = lengths
        self.obs_cpu = obs_cpu
        self.tgt_cpu = tgt_cpu
        self.pin = device.type == "cuda"
        self.stream = torch.cuda.Stream(device=device) if self.pin else None
        self.max_batch = int(max_batch)
        self._buf_idx = 0
        self._stage_obs: list[dict[str, torch.Tensor]] = []
        self._stage_tgt: list[dict[str, torch.Tensor]] = []
        self._events: list[torch.cuda.Event] = []
        if self.pin:
            for _ in range(2):
                self._stage_obs.append({k: torch.empty((self.max_batch, *v.shape[1:]), dtype=v.dtype, pin_memory=True) for k, v in obs_cpu.items()})
                self._stage_tgt.append({k: torch.empty((self.max_batch, *v.shape[1:]), dtype=v.dtype, pin_memory=True) for k, v in tgt_cpu.items()})
                self._events.append(torch.cuda.Event())

    def host_pinned_mib(self) -> float:
        tot = 0
        for d in (*self._stage_obs, *self._stage_tgt):
            for t in d.values():
                tot += t.numel() * t.element_size()
        return float(tot) / (1024.0 * 1024.0)

    def _stage_batch(self, idx_np: np.ndarray, slot: int) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
        bsz = len(idx_np)
        t_max = int(self.lengths[idx_np].max())
        idx_t = torch.as_tensor(idx_np, dtype=torch.long)
        if self.stream is not None:
            self._events[slot].synchronize()
            so, st = self._stage_obs[slot], self._stage_tgt[slot]
            for k, v in self.obs_cpu.items():
                torch.index_select(v[:, :t_max], 0, idx_t, out=so[k][:bsz, :t_max])
            for k, v in self.tgt_cpu.items():
                torch.index_select(v[:, :t_max], 0, idx_t, out=st[k][:bsz, :t_max])
            with torch.cuda.stream(self.stream):
                obs_b = {k: so[k][:bsz, :t_max].to(self.device, non_blocking=True) for k in so}
                tgt_b = {k: st[k][:bsz, :t_max].to(self.device, non_blocking=True) for k in st}
                self._events[slot].record(self.stream)
            return obs_b, tgt_b
        obs_b = {k: v.index_select(0, idx_t)[:, :t_max].to(self.device) for k, v in self.obs_cpu.items()}
        tgt_b = {k: v.index_select(0, idx_t)[:, :t_max].to(self.device) for k, v in self.tgt_cpu.items()}
        return obs_b, tgt_b

    def iter_batches(self, perm: np.ndarray, batch_size: int):
        batches = [perm[st : st + batch_size] for st in range(0, len(perm), batch_size)]
        if not batches:
            return
        cur = self._stage_batch(batches[0], 0)
        try:
            for i in range(len(batches)):
                if self.stream is not None:
                    cs = torch.cuda.current_stream(self.device)
                    cs.wait_stream(self.stream)
                    for d in cur:
                        for t in d.values():
                            t.record_stream(cs)
                nxt = self._stage_batch(batches[i + 1], (i + 1) & 1) if i + 1 < len(batches) else None
                yield cur
                cur = nxt
        finally:
            if self.stream is not None:
                torch.cuda.current_stream(self.device).wait_stream(self.stream)


def _update_stage1_dynamic_fields(
    out: dict[str, np.ndarray],
    slot: Any,
    obs: dict[str, Any],
    normalizer: Any,
    z_max: float,
    rho_max: float,
    n_l1_tok: int,
    n_tot_tok: int,
    max_map_nodes: int,
    wf_len: int,
) -> dict[str, np.ndarray]:
    pt = obs["public_tool_spec"]
    sp_raw = obs["screw_public_state"]
    n_sym = max(1.0, float(pt[0]))
    rel_ang = math.atan2(float(sp_raw[10]), float(sp_raw[11])) / n_sym
    asm = slot.asm_belief.build_assembly_tokens_and_priors(sp_raw, slot_angle_rad=rel_ang)
    sp_norm = normalizer.transform_screw_pub(sp_raw)
    b_tok = np.zeros((n_tot_tok, 17), dtype=np.float32)
    b_mask = np.zeros((n_tot_tok,), dtype=bool)
    b_tok[n_l1_tok:] = asm["asm_belief_tokens"]
    b_mask[n_l1_tok:] = True
    aff = np.zeros((max_map_nodes, n_tot_tok), dtype=np.float32)
    aff[:, n_l1_tok:] = asm["asm_affinity_bias"]
    rec = out["global_receipt"]
    rec[4] = float(math.log1p(int(obs["n_frontiers"])) / 5.0)
    rec[5], rec[6] = 1.0, float(obs["maze_steps"]) / 90.0
    rec[7] = float(obs["screw_steps"]) / float(slot.max_screw_steps)
    rec[8] = float(obs["retract_count"]) / 6.0
    cyl_raw = np.asarray(obs["cyl_pos_l1"], dtype=np.float32)
    th_rel = ((float(cyl_raw[2]) - float(slot.l1_belief.memory.theta0) + math.pi) % (2.0 * math.pi)) - math.pi
    rec[9], rec[10], rec[11] = float(cyl_raw[0]) / z_max, float(cyl_raw[1]) / rho_max, float(th_rel) / math.pi
    rec[12:18] = np.asarray(obs["last_features_6d"], dtype=np.float32)
    rec[18:24] = np.array([float(pt[0]) / 6.0, float(pt[1]) / 0.00125, float(pt[2]) / 0.005, float(pt[3]) / 1.80, float(pt[4]) / 0.0051, float(pt[5]) / 18.0], dtype=np.float32)
    rec[24:40], rec[40:46] = sp_norm, asm["wealth_state"]
    rec[46], rec[47] = float(asm["noise_var_ema"][0]), float(slot.asm_belief.last_surprise)
    rec[48] = float(obs["maze_action_mask"][:6].sum()) / 6.0
    rec[49] = 1.0 if bool(obs["maze_action_mask"][7]) else 0.0
    wf_mask = np.zeros(wf_len, dtype=bool)
    wlen = int(obs["waveform_len"])
    if wlen > 0:
        wf_mask[: min(wlen, wf_len)] = True
    out.update({
        "stage": np.int64(1), "map_tokens": asm["asm_map_tokens"], "map_mask": asm["asm_map_mask"],
        "belief_tokens": b_tok, "belief_mask": b_mask, "affinity_bias": aff,
        "waveform_50hz": normalizer.transform_waveform(obs["waveform_50hz"], pt), "waveform_mask": wf_mask,
        "screw_public_norm": sp_norm, "wealth_state": asm["wealth_state"],
        "asm_prior_skill_grad": asm["asm_prior_skill_grad"], "asm_probe_feats": asm["asm_probe_feats"],
        "asm_cont_prior": asm["asm_cont_prior"], "asm_repulsion": asm["asm_repulsion"],
        "center_offset_yz": asm["center_offset_yz"], "noise_var_ema": asm["noise_var_ema"],
        "maze_action_mask": np.asarray(obs["maze_action_mask"], dtype=bool),
        "screw_action_mask": np.asarray(obs["screw_action_mask"], dtype=bool),
    })
    return out


@torch.no_grad()
def fast_build_step_dict_batched(
    slots: list[Any],
    obs_list: list[dict[str, Any]],
    normalizer: Any,
    l1_caches: list[tuple[tuple[Any, ...], dict[str, np.ndarray]] | None] | None = None,
    episode_ids: list[int] | None = None,
) -> list[dict[str, np.ndarray]]:
    """Batched L1 belief feature packing with direct p_blocked and Stage-1 cache."""
    from src.cylindrical_exploration.belief.contact_memory import RHO_MAX, Z_MAX
    from src.cylindrical_exploration.belief.cylindrical_kernels import CylindricalKernelParams, binary_entropy
    from src.cylindrical_exploration.policy.cylindrical_potential import (
        MAX_FRONTIERS, MAX_MAP_NODES, N_BELIEF_KERNELS, N_DEPTH_TOKENS, W_MIN_CLAMP,
        _BatchParamsView, huber_log_psi_and_grad, kernel_psi_and_grad,
    )
    from workv5_b1.learning.belief_bridge import (
        GLOBAL_RECEIPT_DIM, N_L1_BELIEF_TOKENS, N_TOTAL_BELIEF_TOKENS, WAVEFORM_LEN,
        _l1_node_psi_occ_huber, _l1_pose_occ_and_grad,
    )

    n = len(slots)
    out_list: list[dict[str, np.ndarray] | None] = [None] * n
    need_idx: list[int] = []
    for i in range(n):
        b = slots[i].l1_belief
        ep_id = 0 if episode_ids is None else int(episode_ids[i])
        key = (ep_id, float(b.memory.theta0), len(b.memory.events), int(obs_list[i]["map_n_valid"]), float(b.pose[0, 0]), float(b.pose[0, 1]), float(b.pose[0, 2]))
        if int(obs_list[i]["stage"]) == 1 and l1_caches is not None and l1_caches[i] is not None and l1_caches[i][0] == key:
            base = {k: v.copy() if isinstance(v, np.ndarray) else v for k, v in l1_caches[i][1].items()}
            out_list[i] = _update_stage1_dynamic_fields(
                base, slots[i], obs_list[i], normalizer, float(Z_MAX), float(RHO_MAX),
                N_L1_BELIEF_TOKENS, N_TOTAL_BELIEF_TOKENS, MAX_MAP_NODES, WAVEFORM_LEN,
            )
        else:
            need_idx.append(i)
    if not need_idx:
        return out_list  # type: ignore[return-value]
    b0 = slots[need_idx[0]].l1_belief
    dev, dty, cal = b0.device, b0.dtype, b0.calibration
    ps = [slots[i].l1_belief.params for i in need_idx]
    params_b = CylindricalKernelParams(
        pi=torch.stack([p.pi for p in ps], 0), mu_z=torch.stack([p.mu_z for p in ps], 0),
        sigma_z=torch.stack([p.sigma_z for p in ps], 0), mu_rho=torch.stack([p.mu_rho for p in ps], 0),
        sigma_rho=torch.stack([p.sigma_rho for p in ps], 0), mu_theta=torch.stack([p.mu_theta for p in ps], 0),
        kappa=torch.stack([p.kappa for p in ps], 0), alpha_free=torch.stack([p.alpha_free for p in ps], 0),
        alpha_comp=torch.stack([p.alpha_comp for p in ps], 0), alpha_goal=torch.stack([p.alpha_goal for p in ps], 0),
        branch_ids=ps[0].branch_ids,
    )
    w = torch.stack([slots[i].l1_belief.w for i in need_idx], 0)
    log_ev = torch.stack([slots[i].l1_belief.posterior.log_evidence.reshape(()) for i in need_idx], 0)
    wall_ev = torch.stack([slots[i].l1_belief.posterior.wall_evidence.reshape(()) for i in need_idx], 0)
    p_blk = cal.logit_blocked(log_ev, wall_ev).sigmoid()
    depth_b = torch.stack([slots[i].l1_belief.depth_belief for i in need_idx], 0)
    d_valid = torch.cat([slots[i].l1_belief.posterior.depth._valid() for i in need_idx], 0)
    pose_rel = torch.cat([slots[i].l1_belief.pose for i in need_idx], 0)
    theta0 = torch.tensor([float(slots[i].l1_belief.memory.theta0) for i in need_idx], device=dev, dtype=dty)
    coords_t = torch.as_tensor(np.stack([obs_list[i]["map_coords"] for i in need_idx], 0), device=dev, dtype=dty)
    emp_t = torch.as_tensor(np.stack([obs_list[i]["map_emp"] for i in need_idx], 0), device=dev, dtype=dty)
    n_val = torch.tensor([int(obs_list[i]["map_n_valid"]) for i in need_idx], device=dev).unsqueeze(1)
    map_mask = torch.arange(MAX_MAP_NODES, device=dev).unsqueeze(0) < n_val
    fr_mask = map_mask[:, :MAX_FRONTIERS] & (emp_t[:, :MAX_FRONTIERS, 5] > 0.5)
    cur_z, cur_rho, cur_theta = pose_rel[:, 0], pose_rel[:, 1], pose_rel[:, 2]
    z_q, rho_q = coords_t[:, :, 0], coords_t[:, :, 1]
    th_q_rel = (coords_t[:, :, 2] - theta0.unsqueeze(1) + math.pi) % (2.0 * math.pi) - math.pi
    psi_q, huber_q, (p_free, p_comp, p_goal) = _l1_node_psi_occ_huber(
        _BatchParamsView(params_b), w.unsqueeze(1), cal, z_q, rho_q, th_q_rel
    )
    ent_q = binary_entropy(p_free)
    dz_rel, drho_rel = (z_q - cur_z.unsqueeze(1)) / Z_MAX, (rho_q - cur_rho.unsqueeze(1)) / RHO_MAX
    dth_rel = (th_q_rel - cur_theta.unsqueeze(1) + math.pi) % (2.0 * math.pi) - math.pi
    y_free = emp_t[:, :, 1]
    y_wall = torch.maximum(emp_t[:, :, 2], 0.5 * emp_t[:, :, 3])
    obs_w = torch.maximum(emp_t[:, :, 0], y_wall)
    surp = obs_w * (-y_free * p_free.clamp_min(1e-4).log() - y_wall * (1.0 - p_free).clamp_min(1e-4).log()).clamp_max(6.0) / 6.0
    l1_map_tok = torch.stack((
        dz_rel, drho_rel, dth_rel.sin(), dth_rel.cos(), (2.0 * dth_rel).sin(), (2.0 * dth_rel).cos(),
        emp_t[:, :, 0], emp_t[:, :, 1], emp_t[:, :, 2], emp_t[:, :, 3],
        emp_t[:, :, 4], emp_t[:, :, 5], emp_t[:, :, 6], emp_t[:, :, 7],
        p_free, p_comp, p_goal, ent_q, obs_w * (y_free - p_free), obs_w * (emp_t[:, :, 4] - p_comp), surp,
    ), dim=-1).masked_fill(~map_mask.unsqueeze(-1), 0.0)
    bs = len(need_idx)
    l1_aff = torch.zeros((bs, MAX_MAP_NODES, N_TOTAL_BELIEF_TOKENS), device=dev, dtype=dty)
    l1_aff[:, :, :N_BELIEF_KERNELS] = (huber_q + w.clamp_min(W_MIN_CLAMP).log().unsqueeze(1)).masked_fill(~map_mask.unsqueeze(-1), 0.0)
    psi_p, _, grad_p_s = kernel_psi_and_grad(params_b, cur_z, cur_rho, cur_theta)
    (pf0, _, pg0), (gf_s, _, gg_s) = _l1_pose_occ_and_grad(params_b, w, cal, psi_p, grad_p_s)
    huber_p, _, huber_g_s = huber_log_psi_and_grad(params_b, cur_z, cur_rho, cur_theta, delta=2.0)
    b_tok = torch.zeros((bs, N_TOTAL_BELIEF_TOKENS, 17), device=dev, dtype=dty)
    b_mask = torch.zeros((bs, N_TOTAL_BELIEF_TOKENS), device=dev, dtype=torch.bool)
    k_dth = (params_b.mu_theta - cur_theta.unsqueeze(-1) + math.pi) % (2.0 * math.pi) - math.pi
    b_tok[:, :N_BELIEF_KERNELS] = torch.stack((
        (params_b.mu_z - cur_z.unsqueeze(-1)) / Z_MAX, (params_b.mu_rho - cur_rho.unsqueeze(-1)) / RHO_MAX,
        k_dth.sin(), k_dth.cos(), (2.0 * k_dth).sin(), (2.0 * k_dth).cos(),
        params_b.sigma_z / Z_MAX, params_b.sigma_rho / RHO_MAX, params_b.kappa / 20.0,
        w, params_b.alpha_free, params_b.alpha_comp, params_b.alpha_goal,
        psi_p, grad_p_s[:, :, 0], grad_p_s[:, :, 1], grad_p_s[:, :, 2],
    ), dim=-1)
    b_mask[:, :N_BELIEF_KERNELS] = True
    dn = depth_b.clone()
    dn[:, :, 0] /= Z_MAX
    dn[:, :, 1] = dn[:, :, 1].clamp_min(1e-12).sqrt() / Z_MAX
    dn = dn.masked_fill(~d_valid.unsqueeze(-1), 0.0)
    for m_i in range(N_DEPTH_TOKENS):
        col = N_BELIEF_KERNELS + m_i
        b_tok[:, col, 0], b_tok[:, col, 6], b_tok[:, col, 9] = dn[:, m_i, 0] - cur_z / Z_MAX, dn[:, m_i, 1], dn[:, m_i, 2]
        b_tok[:, col, 13], b_tok[:, col, 14] = d_valid[:, m_i].to(dty), float(m_i) / 3.0
        b_mask[:, col] = d_valid[:, m_i]
    g_comb = gf_s + 2.0 * gg_s
    loc_grad = torch.stack((g_comb[:, 0], -g_comb[:, 0], g_comb[:, 1], -g_comb[:, 1], g_comb[:, 2], -g_comb[:, 2]), dim=-1)
    fr_huber = huber_q[:, :MAX_FRONTIERS].masked_fill(~fr_mask.unsqueeze(-1), 0.0).cpu().numpy().astype(np.float32)
    fr_psi = psi_q[:, :MAX_FRONTIERS].masked_fill(~fr_mask.unsqueeze(-1), 0.0).cpu().numpy().astype(np.float32)
    fr_tr = emp_t[:, :MAX_FRONTIERS, 6].masked_fill(~fr_mask, 0.0).cpu().numpy().astype(np.float32)
    fr_pn = emp_t[:, :MAX_FRONTIERS, 7].masked_fill(~fr_mask, 0.0).cpu().numpy().astype(np.float32)
    np_mt, np_mm = l1_map_tok.cpu().numpy().astype(np.float32), map_mask.cpu().numpy().astype(bool)
    np_fm, np_aff = fr_mask.cpu().numpy().astype(bool), l1_aff.cpu().numpy().astype(np.float32)
    np_bt, np_bm = b_tok.cpu().numpy().astype(np.float32), b_mask.cpu().numpy().astype(bool)
    np_w, np_pp, np_gp = w.cpu().numpy().astype(np.float32), psi_p.cpu().numpy().astype(np.float32), grad_p_s.cpu().numpy().astype(np.float32)
    np_hp, np_hg = huber_p.cpu().numpy().astype(np.float32), huber_g_s.cpu().numpy().astype(np.float32)
    np_lg = loc_grad.cpu().numpy().astype(np.float32)
    np_le = (log_ev / 5.0).clamp(-2.0, 1.0).cpu().numpy().astype(np.float32)
    np_pb, np_pf0, np_pg0 = p_blk.cpu().numpy().astype(np.float32), pf0.cpu().numpy().astype(np.float32), pg0.cpu().numpy().astype(np.float32)
    for bi, i in enumerate(need_idx):
        obs = obs_list[i]
        slot = slots[i]
        b = slot.l1_belief
        stage = int(obs["stage"])
        rec = np.zeros(GLOBAL_RECEIPT_DIM, dtype=np.float32)
        rec[0], rec[1], rec[2], rec[3] = np_le[bi], np_pb[bi], np_pf0[bi], np_pg0[bi]
        rec[4] = float(math.log1p(int(obs["n_frontiers"])) / 5.0)
        rec[5], rec[6] = float(stage), float(obs["maze_steps"]) / 90.0
        rec[7] = float(obs["screw_steps"]) / float(slot.max_screw_steps)
        rec[8] = float(obs["retract_count"]) / 6.0
        cyl_raw = np.asarray(obs["cyl_pos_l1"], dtype=np.float32)
        th_rel = ((float(cyl_raw[2]) - float(b.memory.theta0) + math.pi) % (2.0 * math.pi)) - math.pi
        rec[9], rec[10], rec[11] = float(cyl_raw[0]) / float(Z_MAX), float(cyl_raw[1]) / float(RHO_MAX), float(th_rel) / math.pi
        rec[12:18] = np.asarray(obs["last_features_6d"], dtype=np.float32)
        rec[48] = float(obs["maze_action_mask"][:6].sum()) / 6.0
        rec[49] = 1.0 if bool(obs["maze_action_mask"][7]) else 0.0
        sd: dict[str, np.ndarray] = {
            "stage": np.int64(stage), "map_tokens": np_mt[bi], "map_mask": np_mm[bi],
            "frontier_mask": np_fm[bi], "belief_tokens": np_bt[bi], "belief_mask": np_bm[bi],
            "affinity_bias": np_aff[bi], "pose_w": np_w[bi], "pose_kernel_psi": np_pp[bi],
            "pose_kernel_grad": np_gp[bi], "pose_huber_log_psi": np_hp[bi],
            "pose_huber_grad_log": np_hg[bi], "frontier_huber_log_psi": fr_huber[bi],
            "frontier_psi_sharp": fr_psi[bi], "frontier_transit": fr_tr[bi],
            "frontier_penalty": fr_pn[bi], "global_receipt": rec, "local_belief_grad": np_lg[bi],
        }
        if stage == 1:
            if l1_caches is not None:
                ep_id = 0 if episode_ids is None else int(episode_ids[i])
                key = (ep_id, float(b.memory.theta0), len(b.memory.events), int(obs["map_n_valid"]), float(b.pose[0, 0]), float(b.pose[0, 1]), float(b.pose[0, 2]))
                l1_caches[i] = (key, {k: v.copy() if isinstance(v, np.ndarray) else v for k, v in sd.items()})
            sd = _update_stage1_dynamic_fields(
                sd, slot, obs, normalizer, float(Z_MAX), float(RHO_MAX),
                N_L1_BELIEF_TOKENS, N_TOTAL_BELIEF_TOKENS, MAX_MAP_NODES, WAVEFORM_LEN,
            )
        else:
            pt, sp_raw = obs["public_tool_spec"], obs["screw_public_state"]
            rel_ang = math.atan2(float(sp_raw[10]), float(sp_raw[11])) / max(1.0, float(pt[0]))
            asm = slot.asm_belief.build_assembly_tokens_and_priors(sp_raw, slot_angle_rad=rel_ang)
            wf_mask = np.zeros(WAVEFORM_LEN, dtype=bool)
            wlen = int(obs["waveform_len"])
            if wlen > 0:
                wf_mask[: min(wlen, WAVEFORM_LEN)] = True
            sd.update({
                "waveform_50hz": normalizer.transform_waveform(obs["waveform_50hz"], pt), "waveform_mask": wf_mask,
                "screw_public_norm": normalizer.transform_screw_pub(sp_raw), "wealth_state": asm["wealth_state"],
                "asm_prior_skill_grad": asm["asm_prior_skill_grad"], "asm_probe_feats": asm["asm_probe_feats"],
                "asm_cont_prior": asm["asm_cont_prior"], "asm_repulsion": asm["asm_repulsion"],
                "center_offset_yz": asm["center_offset_yz"], "noise_var_ema": asm["noise_var_ema"],
                "maze_action_mask": np.asarray(obs["maze_action_mask"], dtype=bool),
                "screw_action_mask": np.asarray(obs["screw_action_mask"], dtype=bool),
            })
        out_list[i] = sd
    return out_list  # type: ignore[return-value]


def _pack_flat_tw(arr: np.ndarray, n_tot: int, chunk_len: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    flat = np.ascontiguousarray(np.swapaxes(arr, 0, 1)).reshape((n_tot, chunk_len, *arr.shape[2:]))
    t = torch.from_numpy(flat)
    return t.pin_memory().to(device, non_blocking=True, dtype=dtype) if device.type == "cuda" else t.to(device, dtype=dtype)


def ppo_update_chunks_fast(
    model: nn.Module,
    bc_anchor: nn.Module | None,
    opt: torch.optim.Optimizer,
    flat_obs: FlatRolloutBuffer,
    h_tw: np.ndarray,
    h_bc_tw: np.ndarray,
    buf: dict[str, np.ndarray],
    *,
    chunk_len: int,
    ppo_epochs: int,
    device: torch.device,
    bc_mode: str = "recompute_6x",
    cached_bc: FrozenAnchorCache | None = None,
    clip_eps: float = 0.20,
    ent_coef: float = 0.005,
    kl_bc_coef: float = 0.04,
    use_wealth_barrier: bool = True,
    wealth_barrier_scale: float = 0.5,
    lam_safety: float = 0.25,
    lam_false: float = 0.25,
    target_kl: float = 0.03,
    shuffle_seed: int = 2026,
) -> dict[str, float]:
    """Drop-in fast PPO chunk updater preserving all WorkV5 losses in FP32."""
    import time
    from workv5_b1.learning.policy_ops import differentiable_gro_wealth_loss, evaluate_policy_actions
    from workv5_b1.learning.train_v3_bc import _gro_aux_loss

    tp0 = time.perf_counter()
    t_roll, nw = flat_obs.t_roll, flat_obs.num_workers
    n_cpw = t_roll // chunk_len
    n_tot = n_cpw * nw
    chunks_obs = flat_obs.to_chunk_tensors(chunk_len, device)
    h_ch = torch.from_numpy(np.ascontiguousarray(h_tw[::chunk_len].transpose(1, 2, 0, 3)).reshape(h_tw.shape[1], n_tot, h_tw.shape[3])).to(device)
    h_bc_ch = torch.from_numpy(np.ascontiguousarray(h_bc_tw[::chunk_len].transpose(1, 2, 0, 3)).reshape(h_bc_tw.shape[1], n_tot, h_bc_tw.shape[3])).to(device)
    adv_comb = buf["adv_rew"] - lam_safety * buf["adv_cs"] - lam_false * buf["adv_cf"]
    adv_comb = (adv_comb - float(adv_comb.mean())) / max(float(adv_comb.std()), 1e-5)
    disc_t = _pack_flat_tw(buf["disc"], n_tot, chunk_len, device, torch.long)
    sub_t = _pack_flat_tw(buf["sub"], n_tot, chunk_len, device, torch.long)
    cont_t = _pack_flat_tw(buf["cont"], n_tot, chunk_len, device, torch.float32)
    old_lp_t = _pack_flat_tw(buf["old_lp"], n_tot, chunk_len, device, torch.float32)
    adv_t = _pack_flat_tw(adv_comb, n_tot, chunk_len, device, torch.float32)
    ret_r_t = _pack_flat_tw(buf["ret_rew"], n_tot, chunk_len, device, torch.float32)
    ret_cs_t = _pack_flat_tw(buf["ret_cs"], n_tot, chunk_len, device, torch.float32)
    ret_cf_t = _pack_flat_tw(buf["ret_cf"], n_tot, chunk_len, device, torch.float32)
    cmode_t = _pack_flat_tw(buf["cmode"], n_tot, chunk_len, device, torch.long)
    yc_t = _pack_flat_tw(buf["y_comp"], n_tot, chunk_len, device, torch.float32)
    yf_t = _pack_flat_tw(buf["y_fault"], n_tot, chunk_len, device, torch.float32)
    reset_t = _pack_flat_tw(buf["ep_start"], n_tot, chunk_len, device, torch.bool)
    reset_t[:, 0] = False
    def _w0(a: np.ndarray) -> torch.Tensor:
        return torch.from_numpy(np.ascontiguousarray(a[::chunk_len].T).reshape(n_tot)).to(device, dtype=torch.float32)

    wc0_t, tc0_t = _w0(buf["wc_prev"]), _w0(buf["tc_prev"])
    wf0_t, tf0_t = _w0(buf["wf_prev"]), _w0(buf["tf_prev"])
    bc_chunks: dict[str, torch.Tensor] | None = None
    if bc_mode == "precompute_1x_fp32" and bc_anchor is not None and kl_bc_coef > 1e-6:
        with torch.no_grad():
            bc_full, _, _ = bc_anchor.forward_structured(chunks_obs, h_bc_ch, use_wealth_barrier=False, done_reset_mask=reset_t, use_bf16=False)
            bc_chunks = {k: bc_full[k].detach() for k in ANCHOR_SCALAR_KEYS}
    elif bc_mode in ("cached_rollout_fp32", "cached_rollout_fpga") and cached_bc is not None:
        bc_chunks = cached_bc.to_chunk_tensors(chunk_len, device)
    pack_s = time.perf_counter() - tp0
    mb_size = max(4, n_tot // 3)
    rng = np.random.default_rng(int(shuffle_seed))
    s_pol = s_val = s_kl = s_cnt = 0.0
    approx_kl_last = 0.0
    kl_stop = False
    for _ in range(int(ppo_epochs)):
        if kl_stop:
            break
        perm = rng.permutation(n_tot)
        for st in range(0, n_tot, mb_size):
            idx = torch.as_tensor(perm[st : st + mb_size], device=device, dtype=torch.long)
            mb_obs = {k: v[idx] for k, v in chunks_obs.items()}
            out, _, _ = model.forward_structured(
                mb_obs, h_ch[:, idx, :].contiguous(),
                use_wealth_barrier=use_wealth_barrier, wealth_barrier_scale=wealth_barrier_scale,
                done_reset_mask=reset_t[idx], use_bf16=False,
            )
            new_lp, _, _, ent = evaluate_policy_actions(model, out, mb_obs, disc_t[idx], sub_t[idx], cont_t[idx], hard_wealth_mask=False)
            log_r = (new_lp - old_lp_t[idx]).clamp(-10.0, 10.0)
            ratio = log_r.exp()
            loss_pol = -torch.minimum(ratio * adv_t[idx], ratio.clamp(1.0 - clip_eps, 1.0 + clip_eps) * adv_t[idx]).mean()
            loss_val = (
                F.smooth_l1_loss(out["v_reward"], ret_r_t[idx])
                + F.smooth_l1_loss(out["v_cost_safety"], ret_cs_t[idx])
                + F.smooth_l1_loss(out["v_cost_false_declare"], ret_cf_t[idx])
            )
            s1_m = mb_obs["stage"] == 1
            if bool(s1_m.any()):
                loss_aux = (
                    F.cross_entropy(out["contact_logits"][s1_m], cmode_t[idx][s1_m])
                    + _gro_aux_loss(out["g_comp_raw"], out["g_fault_raw"], yc_t[idx], yf_t[idx], s1_m)
                    + 0.50 * differentiable_gro_wealth_loss(out, yc_t[idx], yf_t[idx], s1_m, done_reset_mask=reset_t[idx], init_wealth=(wc0_t[idx], tc0_t[idx], wf0_t[idx], tf0_t[idx]))
                )
            else:
                loss_aux = loss_pol.new_zeros(())
            loss_kl = loss_pol.new_zeros(())
            if kl_bc_coef > 1e-6 and (bc_chunks is not None or bc_anchor is not None):
                if bc_chunks is not None:
                    bc_out = {k: v[idx] for k, v in bc_chunks.items()}
                else:
                    with torch.no_grad():
                        bc_out, _, _ = bc_anchor.forward_structured(mb_obs, h_bc_ch[:, idx, :].contiguous(), use_wealth_barrier=False, done_reset_mask=reset_t[idx], use_bf16=False)
                s0_m, mb_disc = mb_obs["stage"] == 0, disc_t[idx]
                if bool(s0_m.any()):
                    m0 = mb_obs["maze_action_mask"][s0_m]
                    p_bc0 = F.softmax(bc_out["maze_logits"][s0_m].masked_fill(~m0, -1e9), dim=-1)
                    lp_cur0 = F.log_softmax(out["maze_logits"][s0_m].masked_fill(~m0, -1e9), dim=-1)
                    loss_kl = loss_kl + F.kl_div(lp_cur0, p_bc0, reduction="batchmean")
                    mc0 = mb_disc[s0_m] <= 6
                    if bool(mc0.any()):
                        loss_kl = loss_kl + 0.25 * kl_divergence(Beta(out["maze_alpha"][s0_m][mc0], out["maze_beta"][s0_m][mc0]), Beta(bc_out["maze_alpha"][s0_m][mc0], bc_out["maze_beta"][s0_m][mc0])).sum(dim=-1).mean()
                if bool(s1_m.any()):
                    m1 = mb_obs["screw_action_mask"][s1_m]
                    p_bc1 = F.softmax(bc_out["screw_logits"][s1_m].masked_fill(~m1, -1e9), dim=-1)
                    lp_cur1 = F.log_softmax(out["screw_logits"][s1_m].masked_fill(~m1, -1e9), dim=-1)
                    loss_kl = loss_kl + F.kl_div(lp_cur1, p_bc1, reduction="batchmean")
                    sc1 = (mb_disc[s1_m] == 0) | (mb_disc[s1_m] == 1) | (mb_disc[s1_m] == 3)
                    if bool(sc1.any()):
                        loss_kl = loss_kl + 0.25 * kl_divergence(Beta(out["screw_alpha"][s1_m][sc1], out["screw_beta"][s1_m][sc1]), Beta(bc_out["screw_alpha"][s1_m][sc1], bc_out["screw_beta"][s1_m][sc1])).sum(dim=-1).mean()
            total_loss = loss_pol + 0.50 * loss_val - ent_coef * ent.mean() + 0.35 * loss_aux + kl_bc_coef * loss_kl
            opt.zero_grad(set_to_none=True)
            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 0.80)
            opt.step()
            s_pol += float(loss_pol.item())
            s_val += float(loss_val.item())
            s_kl += float(loss_kl.item())
            s_cnt += 1
            with torch.no_grad():
                approx_kl_last = float(((ratio - 1.0) - log_r).mean().item())
            if target_kl > 0.0 and approx_kl_last > 1.5 * target_kl:
                kl_stop = True
                break
    return {
        "pack_s": pack_s,
        "policy_loss": s_pol / max(s_cnt, 1),
        "value_loss": s_val / max(s_cnt, 1),
        "kl_bc": s_kl / max(s_cnt, 1),
        "approx_kl": approx_kl_last,
    }
