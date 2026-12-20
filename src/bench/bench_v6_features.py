"""Live PYNQ-Z2 v6 verification for fused NEON rx_fp16, compact W4+out_q8, stream recv, and 0B CMA leak."""

from __future__ import annotations

import json
import pathlib
import sys
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.fpga_torch import CompactSubgraph, FpgaDevice, FusedFFN, functional as FF  # noqa: E402


def _cos(a: torch.Tensor, b: torch.Tensor) -> float:
    return float(F.cosine_similarity(a.float().reshape(1, -1), b.float().reshape(1, -1)).item())


def _bench_fn(fn, iters: int = 10, warmup: int = 2) -> tuple[float, torch.Tensor]:
    out = None
    for _ in range(warmup):
        out = fn()
    t0 = time.perf_counter()
    for _ in range(iters):
        out = fn()
    return (time.perf_counter() - t0) * 1000.0 / iters, out


def main() -> None:
    torch.manual_seed(42)
    report: dict = {}
    with FpgaDevice("192.168.2.99", 5001, rx_fp16=False) as dev32:
        dev32.reset_pool()
        caps = dev32.query_caps()
        report["caps"] = {
            "hw_version": caps.hw_version,
            "max_batch": caps.max_batch,
            "cap_flags": caps.cap_flags,
            "cma_free_mb": round(caps.cma_free_mb, 2),
            "bias_free_kb": round(caps.bias_free_kb, 1),
        }
        print(f"[1] CAPS: v{caps.hw_version} flags=0x{caps.cap_flags:x} cma_free={caps.cma_free_mb:.1f}MB bias_free={caps.bias_free_kb:.0f}KB")
        assert caps.hw_version == 6 and (caps.cap_flags & 0xF) == 0xF

        fc1, fc2 = nn.Linear(768, 3072), nn.Linear(3072, 768)
        ffn = FusedFFN(fc1, fc2, dev32, act="gelu", precision="w4")
        rx_rows = []
        print("\n[2] FUSED NEON rx_fp16 vs rx_fp32 (W4A8 FusedFFN 768->3072->768):")
        for b in (1, 4, 16, 64, 256):
            x = torch.randn(b, 768)
            ref = fc2(F.gelu(fc1(x)))
            iters = 10 if b <= 16 else (6 if b == 64 else 3)
            dev32.rx_fp16 = False
            dev32.reset_telemetry()
            ms32, y32 = _bench_fn(lambda: ffn(x), iters=iters)
            b32 = dev32.telemetry.total_board_us / 1000.0 / (iters + 2)
            dev32.rx_fp16 = True
            dev32.reset_telemetry()
            ms16, y16 = _bench_fn(lambda: ffn(x), iters=iters)
            b16 = dev32.telemetry.total_board_us / 1000.0 / (iters + 2)
            dev32.rx_fp16 = False
            row = {
                "batch": b, "elems": b * 768,
                "fp32_wall_ms": round(ms32, 3), "fp16_wall_ms": round(ms16, 3),
                "fp32_board_ms": round(b32, 3), "fp16_board_ms": round(b16, 3),
                "wall_gain_pct": round((ms32 - ms16) / ms32 * 100.0, 2),
                "cos_fp32": round(_cos(y32, ref), 6), "cos_fp16": round(_cos(y16, ref), 6),
                "cos_32_vs_16": round(_cos(y32, y16), 6),
            }
            rx_rows.append(row)
            print(f"  B={b:3d}: fp32={ms32:6.2f}ms (bd={b32:5.2f}) | fp16={ms16:6.2f}ms (bd={b16:5.2f}) | gain={row['wall_gain_pct']:+5.1f}% | cos32v16={row['cos_32_vs_16']:.6f}")
            assert row["cos_32_vs_16"] > 0.9999
        report["rx_fp16_sweep"] = rx_rows

        dev32.reset_pool()
        ln, c1, c2 = nn.LayerNorm(256), nn.Linear(256, 1024), nn.Linear(1024, 256)
        x_c = torch.randn(64, 256)
        ref_c = x_c + c2(F.silu(c1(ln(x_c))))
        cg_q8 = CompactSubgraph.from_pre_ln_ffn(ln, c1, c2, dev32, act="silu", residual=True, precision="q8")
        cma_q8 = dev32.ping().cma_used_mb
        ms_q8, y_q8 = _bench_fn(lambda: cg_q8(x_c), iters=8)

        dev32.reset_pool()
        cg_w4 = CompactSubgraph.from_pre_ln_ffn(ln, c1, c2, dev32, act="silu", residual=True, precision="w4")
        cma_w4 = dev32.ping().cma_used_mb
        ms_w4, y_w4 = _bench_fn(lambda: cg_w4(x_c), iters=8)
        report["compact_w4_outq8"] = {
            "shape": "PreLN-FFN(256->1024->256, B=64)",
            "q8_wall_ms": round(ms_q8, 3), "w4_wall_ms": round(ms_w4, 3),
            "speedup_x": round(ms_q8 / ms_w4, 3),
            "cma_q8_mb": round(cma_q8, 3), "cma_w4_mb": round(cma_w4, 3),
            "cos_q8": round(_cos(y_q8, ref_c), 6), "cos_w4": round(_cos(y_w4, ref_c), 6),
        }
        print(
            f"\n[3] COMPACT PreLN-FFN (256->1024->256, B=64, out_q8 chain): "
            f"Q8={ms_q8:.2f}ms (CMA={cma_q8:.2f}MB, cos={_cos(y_q8, ref_c):.6f}) -> "
            f"W4={ms_w4:.2f}ms (CMA={cma_w4:.2f}MB, cos={_cos(y_w4, ref_c):.6f}) [{ms_q8/ms_w4:.2f}x]"
        )
        assert _cos(y_q8, ref_c) > 0.999 and _cos(y_w4, ref_c) > 0.99 and cma_w4 < cma_q8 * 0.65

        dev32.reset_pool()
        w_f, b_f, x_f = torch.randn(256, 256), torch.randn(256), torch.randn(4, 256)
        _ = FF.fpga_linear(x_f, w_f, b_f, device=dev32, precision="w4")
        cma_after_1 = dev32.ping().cma_used_mb
        for _ in range(49):
            _ = FF.fpga_linear(x_f, w_f, b_f, device=dev32, precision="w4")
        cma_after_50 = dev32.ping().cma_used_mb
        report["functional_cma_leak"] = {
            "cma_after_1_mb": round(cma_after_1, 4),
            "cma_after_50_mb": round(cma_after_50, 4),
            "delta_mb": round(cma_after_50 - cma_after_1, 6),
        }
        print(f"\n[4] FUNCTIONAL 50-CALL CMA CHECK: after_1={cma_after_1:.4f}MB after_50={cma_after_50:.4f}MB delta={cma_after_50 - cma_after_1:.6f}MB")
        assert abs(cma_after_50 - cma_after_1) < 1e-6

    out_p = ROOT / "docs" / "bench_v6_features.json"
    out_p.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[ALL V6 FEATURE TESTS PASSED] Saved -> {out_p}")


if __name__ == "__main__":
    main()
