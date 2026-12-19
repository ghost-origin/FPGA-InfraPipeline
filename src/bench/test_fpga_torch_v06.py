"""Comprehensive v0.6.0 test suite: FpgaLayerNorm, FpgaGRU, functional, adaptive routing, offload_ccpn_anchor."""

from __future__ import annotations

import copy
import os
from pathlib import Path
import sys

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"

import torch
import torch.nn as nn
import torch.nn.functional as F

torch.set_num_threads(1)

V5_PATHS = [
    "C:/Users/77665/Desktop/v5_screw_maze_lab/experiment/V5/B/1218_WorkV5_B1_BlindMazeScrewAssembly/src",
    "C:/Users/77665/Desktop/v5_screw_maze_lab",
    "C:/Users/77665/Desktop/v5_screw_maze_lab/src",
]
for _p in reversed(V5_PATHS):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import fpga_torch
from fpga_torch import (
    AsyncAnchorRunner,
    CompactSubgraph,
    FpgaDevice,
    FpgaGRU,
    FpgaLayerNorm,
    functional as FF,
    offload_ccpn_anchor,
    offload_module,
    restore_module,
)
from workv5_b1.learning.eval_v3_suite import load_v3_checkpoint

CKPT = Path("G:/v1_ghost_lab_archive/workv5_b1_v3_ccpn_assembly/fpga_stage1_readonly_demo/bc_ccpn_full_s29_readonly.pt")
BUNDLE = Path("G:/v1_ghost_lab_archive/workv5_b1_v3_ccpn_assembly/fpga_stage1_readonly_demo/dev_30_39_obs_batch_stage0_stage1.pt")


def _cos(a: torch.Tensor, b: torch.Tensor) -> float:
    return max(-1.0, min(1.0, float(F.cosine_similarity(a.reshape(-1).float(), b.reshape(-1).float(), dim=0).item())))


def main() -> None:
    torch.manual_seed(2026)
    assert fpga_torch.__version__ == "0.7.0"
    with FpgaDevice("192.168.2.99", 5001, rx_fp16=True) as dev:
        dev.reset_pool()
        print("=== [1] FpgaLayerNorm & functional ===")
        ln = nn.LayerNorm(48).eval()
        fln = FpgaLayerNorm.from_layernorm(ln, dev, act="silu")
        x_ln = torch.randn(16, 40, 48)
        with torch.no_grad():
            ref = F.silu(ln(x_ln))
        got = fln(x_ln)
        c_ln = _cos(ref, got)
        assert c_ln >= 0.9999 and torch.isfinite(got).all()
        seq = nn.Sequential(nn.Linear(21, 48), nn.LayerNorm(48), nn.SiLU(), nn.Linear(48, 48)).eval()
        xs = torch.randn(8, 21)
        assert _cos(seq(xs), FF.fpga_compact_graph(xs, seq, device=dev)) >= 0.9999
        print(f"  PASS: FpgaLayerNorm cos={c_ln:.6f}, functional OK")

        print("=== [2] FpgaGRU: GRU(96->64) & 2-layer GRU(116->116) ===")
        for label, in_d, h_d, nl, bf in (
            ("GRU(96->64,1L)", 96, 64, 1, True),
            ("GRU(116->116,2L)", 116, 116, 2, False),
        ):
            gru = nn.GRU(in_d, h_d, num_layers=nl, batch_first=bf).eval()
            fgru = FpgaGRU.from_gru(gru, dev, offload_hh=True)
            xg = torch.randn(4, 6, in_d) if bf else torch.randn(6, 4, in_d)
            h0 = torch.randn(nl, 4, h_d)
            with torch.no_grad():
                ry, rh = gru(xg, h0)
            gy, gh = fgru(xg, h0)
            assert gy.shape == ry.shape and gh.shape == rh.shape
            cy, ch = _cos(ry, gy), _cos(rh, gh)
            assert cy >= 0.999 and ch >= 0.999 and torch.isfinite(gy).all()
            print(f"  PASS: {label} cos_y={cy:.6f} cos_h={ch:.6f}")

        print("=== [3] Adaptive fpga_max_rows Routing ===")
        sg_ad = CompactSubgraph.from_sequential(seq, dev, fpga_max_rows=16, host_fallback=copy.deepcopy(seq).eval())
        _ = sg_ad(torch.randn(8, 21))
        _ = sg_ad(torch.randn(8, 21))
        _ = sg_ad(torch.randn(32, 21))
        assert sg_ad.fpga_calls == 2 and sg_ad.host_calls == 1
        print(f"  PASS: fpga_calls={sg_ad.fpga_calls} host_calls={sg_ad.host_calls}")

        print("=== [4] offload_ccpn_anchor + AsyncAnchorRunner + Bit-Exact Restore ===")
        model_cpu, _, _, _ = load_v3_checkpoint(CKPT, torch.device("cpu"))
        obs = torch.load(BUNDLE, map_location="cpu", weights_only=False)["stage0_batch_cpu"]
        with torch.no_grad():
            r_out, r_h, _ = model_cpu.forward_structured(obs, use_wealth_barrier=False, use_bf16=False)
        model_off = copy.deepcopy(model_cpu).eval()
        rep = offload_ccpn_anchor(model_off, dev, fpga_max_rows=1024, keep_originals=True)
        assert rep.compact_subgraphs == 5 and rep.transformer_ffn_blocks == 2
        runner = AsyncAnchorRunner(model_off, dev)
        f_out, f_h, _ = runner.submit(model_off.forward_structured, obs, use_wealth_barrier=False, use_bf16=False).wait()
        for k in ("maze_logits", "screw_logits", "v_reward", "g_comp_raw", "g_fault_raw"):
            c = _cos(r_out[k], f_out[k])
            assert c >= 0.999 and torch.isfinite(f_out[k]).all(), f"{k} cos={c}"
        assert float((r_out["g_comp_raw"] - f_out["g_comp_raw"]).abs().max().item()) == 0.0
        assert float((r_out["g_fault_raw"] - f_out["g_fault_raw"]).abs().max().item()) == 0.0
        assert _cos(r_h, f_h) >= 0.999
        restored = restore_module(model_off)
        with torch.no_grad():
            rest_out, _, _ = model_off.forward_structured(obs, use_wealth_barrier=False, use_bf16=False)
        max_diff = max(float((r_out[k] - rest_out[k]).abs().max().item()) for k in ("maze_logits", "screw_logits", "v_reward"))
        assert restored == 7 and max_diff == 0.0
        print(f"  PASS: subgraphs={rep.compact_subgraphs} tx_ffn={rep.transformer_ffn_blocks} restored={restored} max_diff={max_diff}")

        print("=== [5] Generic offload_module (use_compact + offload_gru) ===")
        class _MiniRL(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.enc = nn.Sequential(nn.Linear(24, 48), nn.LayerNorm(48), nn.SiLU(), nn.Linear(48, 48))
                self.gru = nn.GRU(48, 64, batch_first=True)
            def forward(self, z):
                return self.gru(self.enc(z))[0]
        rl = _MiniRL().eval()
        zr = torch.randn(2, 4, 24)
        with torch.no_grad():
            yr = rl(zr)
        rep_rl = offload_module(rl, dev, min_params=0, use_compact=True, offload_gru=True, keep_originals=True)
        assert rep_rl.compact_subgraphs == 1 and rep_rl.gru_layers == 1
        assert _cos(yr, rl(zr)) >= 0.999
        assert restore_module(rl) == 2 and float((yr - rl(zr)).abs().max().item()) == 0.0
        print("  PASS: generic offload_module + restore_module max_diff=0.0")

    print("=== [6] Circuit-Breaker Disconnect Fallback Fault-Injection ===")
    with FpgaDevice("192.168.2.99", 5001, timeout=1.0) as dev_fi:
        sg_fi = CompactSubgraph.from_sequential(
            seq, dev_fi, host_fallback=copy.deepcopy(seq).eval(), fallback_on_error=True
        )
        dev_fi.reset_pool()
        y_fb = sg_fi(xs)
        max_fb = float((seq(xs) - y_fb).abs().max().item())
        assert sg_fi.tripped and sg_fi.fallback_errors == 1 and max_fb == 0.0
    with FpgaDevice("192.168.2.99", 59999, timeout=0.5) as dev_dead:
        def _boom(t: torch.Tensor) -> torch.Tensor:
            dev_dead.ping()
            return t
        r_fi = AsyncAnchorRunner(seq, dev_dead, fallback_model=copy.deepcopy(seq).eval())
        y_r = r_fi.submit(_boom, xs, fallback_fn=copy.deepcopy(seq).eval()).wait()
        assert r_fi.tripped and r_fi.fallback_count == 1
        assert float((seq(xs) - y_r).abs().max().item()) == 0.0
    print("  PASS: CompactSubgraph & AsyncAnchorRunner fallback max_diff=0.0")
    print("[ALL fpga_torch 0.7.0 TESTS PASSED]")


if __name__ == "__main__":
    main()
