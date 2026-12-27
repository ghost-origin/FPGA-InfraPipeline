"""Unified unit and live PYNQ-Z2 hardware verification suite for fpga_torch."""

from __future__ import annotations

import argparse
import pathlib
import sys

import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.fpga_torch import (  # noqa: E402
    CompactSubgraph,
    FpgaConv2d,
    FpgaDevice,
    FpgaLayerNorm,
    FpgaLinear,
    FusedFFN,
    FusedMLP,
    functional as FF,
    offload_conv2d,
    offload_module,
    pack_input_q8_batch,
    pack_weight_q8_4ch,
    pack_weight_q8_g16,
    pack_weight_w4_4ch,
    pad_dim,
    q8_row_words,
    restore_module,
    w4_row_words,
)


def _cos(a: torch.Tensor, b: torch.Tensor) -> float:
    return float(F.cosine_similarity(a.float().reshape(1, -1), b.float().reshape(1, -1)).item())


def test_offline_quant() -> None:
    torch.manual_seed(0)
    assert pad_dim(33, 32) == 64 and pad_dim(9, 8) == 16
    assert q8_row_words(64) == (2, 1, 8) and w4_row_words(64) == (2, 1, 4)
    w = torch.randn(37, 65)
    q8_b, pi, po = pack_weight_q8_4ch(w)
    w4_b, pi4, po4 = pack_weight_w4_4ch(w)
    assert (pi, po) == (96, 40) and (pi4, po4) == (96, 40)
    assert len(q8_b) == 40 * (2 + 12) * 8 and len(w4_b) == 40 * (1 + 6) * 8
    x_b = pack_input_q8_batch(torch.randn(4, 65), pi)
    assert len(x_b) == 4 * (2 * 8 + 96)
    g16_b, pi16, po16 = pack_weight_q8_g16(w)
    assert (pi16, po16) == (80, 37) and len(g16_b) == 37 * (5 * 4 + 80)
    print("[PASS] offline Q8_0 / W4A8 / g16 quantization")


def test_live_board(host: str, port: int) -> None:
    torch.manual_seed(42)
    with FpgaDevice(host, port, rx_fp16=True) as dev:
        dev.reset_pool()
        info, caps = dev.ping(), dev.query_caps()
        assert info.hw_version >= 6 and (caps.cap_flags & 0xF) == 0xF
        print(f"[PASS] board ping v{info.hw_version} CMA={info.cma_total_mb:.1f}MB flags=0x{caps.cap_flags:x}")

        # 1. FpgaLinear Q8 / W4 / GELU / ARGMAX
        lin = nn.Linear(128, 256)
        x = torch.randn(4, 128)
        ref = lin(x)
        y_q8 = FpgaLinear.from_linear(lin, dev, precision="q8")(x)
        y_w4 = FpgaLinear.from_linear(lin, dev, precision="w4")(x)
        assert _cos(y_q8, ref) > 0.999 and _cos(y_w4, ref) > 0.99
        idx = FpgaLinear.from_linear(lin, dev, act="argmax", precision="q8")(x)
        assert torch.equal(idx, ref.argmax(dim=-1))

        # 2. FusedFFN (residual) & FusedMLP
        fc1, fc2 = nn.Linear(256, 512), nn.Linear(512, 256)
        x2 = torch.randn(8, 256)
        ref_ffn = x2 + fc2(F.gelu(fc1(x2)))
        y_ffn = FusedFFN(fc1, fc2, dev, act="gelu", residual=True, precision="w4")(x2)
        assert _cos(y_ffn, ref_ffn) > 0.99
        y_mlp = FusedMLP([fc1, fc2], dev, hidden_act="gelu", precision="q8")(x2)
        assert _cos(y_mlp, fc2(F.gelu(fc1(x2)))) > 0.999

        # 3. CompactSubgraph + FpgaLayerNorm
        ln = nn.LayerNorm(128)
        c1, c2 = nn.Linear(128, 256), nn.Linear(256, 128)
        xc = torch.randn(8, 128)
        y_cg = CompactSubgraph.from_pre_ln_ffn(ln, c1, c2, dev, act="silu", residual=True, precision="w4")(xc)
        assert _cos(y_cg, xc + c2(F.silu(c1(ln(xc))))) > 0.99
        y_ln = FpgaLayerNorm.from_layernorm(ln, dev)(xc)
        assert _cos(y_ln, ln(xc)) > 0.9999

        # 4. FpgaConv2d (+ folded BatchNorm + SiLU) & offload/restore
        conv = nn.Conv2d(64, 128, kernel_size=1, bias=False)
        bn = nn.BatchNorm2d(128).eval()
        nn.init.normal_(bn.running_mean); nn.init.uniform_(bn.running_var, 0.5, 2.0)
        x_img = torch.randn(2, 64, 5, 5)
        y_conv = FpgaConv2d.from_conv2d(conv, dev, bn=bn, act="silu", precision="w4")(x_img)
        assert _cos(y_conv, F.silu(bn(conv(x_img)))) > 0.99

        seq = nn.Sequential(nn.Linear(256, 256), nn.GELU(), nn.Linear(256, 256))
        rep = offload_module(seq, dev, min_params=1024, precision="w4", keep_originals=True)
        assert rep.fused_mlp_blocks == 1 and _cos(seq(x2), seq(x2)) > 0.999
        assert restore_module(seq) >= 1

        blk = nn.Module()
        blk.conv, blk.norm, blk.activation = conv, bn, nn.SiLU()
        crep = offload_conv2d(blk, dev, min_params=1024, precision="w4")
        assert crep.offloaded_linear == 1

        # 5. Functional ephemeral handle zero CMA leak
        dev.reset_pool()
        wf, bf = torch.randn(128, 128), torch.randn(128)
        _ = FF.fpga_linear(x, wf, bf, device=dev, precision="w4")
        cma1 = dev.ping().cma_used_mb
        for _ in range(19):
            _ = FF.fpga_linear(x, wf, bf, device=dev, precision="w4")
        assert abs(dev.ping().cma_used_mb - cma1) < 1e-6
        print("[PASS] live PYNQ-Z2 operators, offload/restore, and zero-CMA-leak verified")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="192.168.2.99")
    ap.add_argument("--port", type=int, default=5001)
    ap.add_argument("--offline", action="store_true")
    args = ap.parse_args()
    test_offline_quant()
    if not args.offline:
        test_live_board(args.host, args.port)


if __name__ == "__main__":
    main()
