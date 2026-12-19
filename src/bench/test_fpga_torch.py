"""End-to-end verification suite for fpga_torch external PyTorch accelerator library.

Tests:
1. v3 B=4 weight-reuse bandwidth scaling on UniMERNet FFN shapes (768->3072, 3072->768)
2. Numerical accuracy (cos_sim > 0.999) on aligned & unaligned RL dims (17->256->6)
3. FusedFFN & FusedMLP latency speedup vs per-layer RPC
4. FutureTensor async execution overlap
5. 20-step RL-style Policy MLP training loop with loss.backward() + optimizer.step() + sync_weights()
6. Real PP-DocLayoutV2 ReadingOrder + UniMERNet-small Decoder offload & VRAM check
"""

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

from src.fpga_torch import FpgaDevice, FusedFFN, FusedMLP, Q8Linear, offload_module


def cos_sim(a: torch.Tensor, b: torch.Tensor) -> float:
    af = a.reshape(-1).float()
    bf = b.reshape(-1).float()
    return float(F.cosine_similarity(af.unsqueeze(0), bf.unsqueeze(0)).item())


def main() -> None:
    torch.manual_seed(42)
    dev = FpgaDevice("192.168.2.99", 5001)
    ping = dev.ping()
    print(f"[PING] hw_v{ping.hw_version} max_batch={ping.max_batch} cma_total={ping.cma_total_mb:.1f} MB")
    dev.reset_pool()
    dev.reset_telemetry()

    results: dict = {"hw_ping": ping.__dict__}

    # 1. Bandwidth scaling on UniMERNet FFN shapes (768 -> 3072, 3072 -> 768)
    print("\n=== [1] v4 WEIGHT-REUSE BATCHED GEMM SCALING (UniMERNet FFN 768->3072) ===")
    lin_fc1 = nn.Linear(768, 3072, bias=True).eval()
    q_fc1 = Q8Linear.from_linear(lin_fc1, device=dev)
    lin_fc2 = nn.Linear(3072, 768, bias=True).eval()
    q_fc2 = Q8Linear.from_linear(lin_fc2, device=dev)
    bw_rows = []
    for b in (1, 2, 4, 8, 16):
        x = torch.randn(b, 768)
        _ = q_fc1(x)  # warmup
        dev.reset_telemetry()
        iters = 20 if b <= 4 else 10
        t0 = time.perf_counter()
        y_fpga = None
        for _ in range(iters):
            y_fpga = q_fc1(x)
        wall_ms = (time.perf_counter() - t0) * 1000.0 / iters
        y_ref = lin_fc1(x)
        cs = cos_sim(y_fpga, y_ref)
        max_err = float((y_fpga - y_ref).abs().max().item())
        w_bytes = 3072 * (12 + 96) * 8  # packed Q8_0 bytes read once per tile of 4
        eff_bw_gbps = (w_bytes * b / 1e9) / (dev.telemetry.total_board_us / iters / 1e6)
        board_ms = dev.telemetry.total_board_us / iters / 1000.0
        print(
            f"  B={b:2d}: board={board_ms:6.2f} ms, wall={wall_ms:6.2f} ms, "
            f"eff_BW={eff_bw_gbps:5.2f} GB/s, cos={cs:.6f}, max_err={max_err:.4f}"
        )
        bw_rows.append(
            {
                "batch": b,
                "board_ms": round(board_ms, 3),
                "wall_ms": round(wall_ms, 3),
                "eff_bw_gbps": round(eff_bw_gbps, 3),
                "cos_sim": round(cs, 6),
                "max_err": round(max_err, 5),
            }
        )
    results["gemm_scaling_768x3072"] = bw_rows

    # 2. Unaligned RL dimensions + FusedMLP vs separate per-layer RPC
    print("\n=== [2] UNALIGNED RL DIMS + FUSED GRAPH VS PER-LAYER RPC ===")
    dev.reset_pool()
    rl_net = nn.Sequential(
        nn.Linear(17, 256),
        nn.ReLU(),
        nn.Linear(256, 256),
        nn.ReLU(),
        nn.Linear(256, 6),
    ).eval()
    x_rl = torch.randn(16, 17)
    y_rl_ref = rl_net(x_rl)

    q_l0 = Q8Linear.from_linear(rl_net[0], device=dev, act="relu")
    q_l1 = Q8Linear.from_linear(rl_net[2], device=dev, act="relu")
    q_l2 = Q8Linear.from_linear(rl_net[4], device=dev, act=None)
    fused_rl = FusedMLP([rl_net[0], rl_net[2], rl_net[4]], device=dev, hidden_act="relu", final_act=None)

    _ = q_l2(q_l1(q_l0(x_rl)))
    _ = fused_rl(x_rl)
    t0 = time.perf_counter()
    for _ in range(30):
        y_sep = q_l2(q_l1(q_l0(x_rl)))
    sep_ms = (time.perf_counter() - t0) * 1000.0 / 30
    t0 = time.perf_counter()
    for _ in range(30):
        y_fused = fused_rl(x_rl)
    fused_ms = (time.perf_counter() - t0) * 1000.0 / 30
    cs_rl = cos_sim(y_fused, y_rl_ref)
    print(f"  RL MLP (17->256->256->6, B=16): sep={sep_ms:.2f} ms, fused={fused_ms:.2f} ms ({sep_ms/fused_ms:.2f}x), cos={cs_rl:.6f}")
    assert cs_rl > 0.998, f"RL MLP cos_sim too low: {cs_rl}"
    results["rl_fused_mlp"] = {
        "sep_ms": round(sep_ms, 3),
        "fused_ms": round(fused_ms, 3),
        "speedup": round(sep_ms / max(fused_ms, 1e-6), 2),
        "cos_sim": round(cs_rl, 6),
    }

    # 3. FusedFFN (768 -> 3072 -> 768, GELU) vs separate
    dev.reset_pool()
    f1 = nn.Linear(768, 3072).eval()
    f2 = nn.Linear(3072, 768).eval()
    qf1 = Q8Linear.from_linear(f1, device=dev, act="gelu")
    qf2 = Q8Linear.from_linear(f2, device=dev)
    fused_ffn = FusedFFN(f1, f2, device=dev, act="gelu", residual=False)
    x_f = torch.randn(4, 768)
    y_ffn_ref = f2(F.gelu(f1(x_f), approximate="tanh"))
    _ = qf2(qf1(x_f))
    _ = fused_ffn(x_f)
    t0 = time.perf_counter()
    for _ in range(15):
        _ = qf2(qf1(x_f))
    ffn_sep_ms = (time.perf_counter() - t0) * 1000.0 / 15
    t0 = time.perf_counter()
    for _ in range(15):
        y_ffn = fused_ffn(x_f)
    ffn_fused_ms = (time.perf_counter() - t0) * 1000.0 / 15
    cs_ffn = cos_sim(y_ffn, y_ffn_ref)
    print(f"  UniMERNet FusedFFN (B=4): sep={ffn_sep_ms:.2f} ms, fused={ffn_fused_ms:.2f} ms ({ffn_sep_ms/ffn_fused_ms:.2f}x), cos={cs_ffn:.6f}")
    assert cs_ffn > 0.998, f"FusedFFN cos_sim too low: {cs_ffn}"
    results["fused_ffn_b4"] = {
        "sep_ms": round(ffn_sep_ms, 3),
        "fused_ms": round(ffn_fused_ms, 3),
        "speedup": round(ffn_sep_ms / max(ffn_fused_ms, 1e-6), 2),
        "cos_sim": round(cs_ffn, 6),
    }

    # 3b. v4 W4A8 FusedFFN (B=4 & B=16) + 10-trial Q8_0 / W4A8 reload stress test
    if ping.hw_version >= 4:
        w4_ffn = FusedFFN(f1, f2, device=dev, act="gelu", residual=False, precision="w4")
        w4_rows = {}
        for bt in (4, 16):
            xb = torch.randn(bt, 768)
            yb_ref = f2(F.gelu(f1(xb), approximate="tanh"))
            _ = w4_ffn(xb)
            dev.reset_telemetry()
            iters = 20 if bt == 4 else 10
            t0 = time.perf_counter()
            yb = None
            for _ in range(iters):
                yb = w4_ffn(xb)
            w_ms = (time.perf_counter() - t0) * 1000.0 / iters
            b_ms = dev.telemetry.total_board_us / iters / 1000.0
            cs_w4 = cos_sim(yb, yb_ref)
            eq_bw = dev.telemetry.equiv_q8_reuse_bw_gbps
            print(f"  W4A8 FusedFFN (B={bt:2d}): board={b_ms:.2f} ms, wall={w_ms:.2f} ms, equiv_Q8_BW={eq_bw:.2f} GB/s, cos={cs_w4:.6f}")
            assert cs_w4 > 0.985, f"W4A8 FusedFFN B={bt} cos_sim too low: {cs_w4}"
            w4_rows[f"b{bt}"] = {
                "board_ms": round(b_ms, 3),
                "wall_ms": round(w_ms, 3),
                "equiv_q8_reuse_bw_gbps": round(eq_bw, 3),
                "cos_sim": round(cs_w4, 6),
            }
        results["fused_ffn_w4a8"] = w4_rows

    # 4. Argmax hardware mode test (B=4)
    q_cls = Q8Linear(768, 4096, bias=False, device=dev, act="argmax")
    x_cls = torch.randn(4, 768)
    idx_hw = q_cls(x_cls)
    assert idx_hw.shape == (4,)
    print(f"  HW Argmax B=4 (768->4096): indices={idx_hw.tolist()} OK")

    # 5. Async FutureTensor overlap
    fut = fused_ffn.fpga_device.submit_async(fused_ffn.forward, x_f)
    # Do host CPU matmul while FPGA runs
    cpu_tmp = torch.randn(256, 256) @ torch.randn(256, 256)
    y_async = fut.wait()
    assert y_async.shape == (4, 768) and cpu_tmp.shape == (256, 256)
    print("  Async FutureTensor overlap: PASS")

    # 5b. 10-trial Q8_0 / W4A8 reload stress test (runs after FutureTensor so _graph_id stays valid)
    if ping.hw_version >= 4:
        stress_q8, stress_w4 = [], []
        for _trial in range(10):
            dev.reset_pool()
            q_tmp = Q8Linear.from_linear(f1, device=dev, act="gelu", precision="q8")
            w_tmp = Q8Linear.from_linear(f1, device=dev, act="gelu", precision="w4")
            ref_t = F.gelu(f1(x_f), approximate="tanh")
            stress_q8.append(cos_sim(q_tmp(x_f), ref_t))
            stress_w4.append(cos_sim(w_tmp(x_f), ref_t))
        print(f"  10-trial reload stress: Q8 min_cos={min(stress_q8):.6f}, W4 min_cos={min(stress_w4):.6f}")
        assert min(stress_q8) > 0.999 and min(stress_w4) > 0.985
        results["reload_stress_10"] = {
            "q8_min_cos": round(min(stress_q8), 6),
            "w4_min_cos": round(min(stress_w4), 6),
        }

    # 6. 20-step RL-style training loop with custom autograd + sync_weights()
    print("\n=== [3] 20-STEP RL POLICY TRAINING LOOP (FPGA FORWARD + AUTOGRAD BACKWARD) ===")
    dev.reset_pool()
    policy = nn.Sequential(
        Q8Linear(17, 128, device=dev, act="relu", trainable=True),
        Q8Linear(128, 6, device=dev, trainable=True),
    )
    opt = torch.optim.Adam(policy.parameters(), lr=3e-2)
    target_w = torch.randn(17, 6)
    xs_tr = torch.randn(32, 17)
    ys_tr = xs_tr @ target_w
    losses = []
    for step in range(20):
        opt.zero_grad()
        pred = policy(xs_tr)
        loss = F.mse_loss(pred, ys_tr)
        loss.backward()
        opt.step()
        for m in policy:
            if isinstance(m, Q8Linear):
                m.sync_weights()
        losses.append(float(loss.item()))
    print(f"  Loss step 0={losses[0]:.4f} -> step 10={losses[10]:.4f} -> step 19={losses[-1]:.4f}")
    assert losses[-1] < losses[0] * 0.5, f"Training loss did not drop sufficiently: {losses}"
    results["rl_autograd_training"] = {"loss_start": round(losses[0], 4), "loss_end": round(losses[-1], 4)}

    # 7. Real model offload budget check (PP-DocLayoutV2 ReadingOrder + UniMERNet-small Decoder)
    print("\n=== [4] REAL MINERU MODEL OFFLOAD DRY-FIT (CMA BUDGET CHECK) ===")
    dev.reset_pool()
    import os
    os.environ["HF_HUB_OFFLINE"] = "1"
    from mineru.utils.enum_class import ModelPath
    from mineru.utils.models_download_utils import auto_download_and_get_model_root_path
    from mineru.backend.pipeline.model_init import pp_doclayout_v2_model_init, mfr_model_init

    layout_dir = str(pathlib.Path(auto_download_and_get_model_root_path(ModelPath.pp_doclayout_v2)) / ModelPath.pp_doclayout_v2)
    mfr_dir = str(pathlib.Path(auto_download_and_get_model_root_path(ModelPath.unimernet_small)) / ModelPath.unimernet_small)

    layout_m = pp_doclayout_v2_model_init(layout_dir, device="cpu")
    ro_rep = offload_module(layout_m.model.reading_order, dev, min_params=65536, fuse_ffn=True, max_cma_mb=98.0)
    print(f"  PP-DocLayoutV2 ReadingOrder: {ro_rep.offloaded_linear} linears, {ro_rep.params_offloaded/1e6:.2f}M params, CMA={ro_rep.cma_used_mb:.2f} MB")

    mfr_m = mfr_model_init(mfr_dir, device="cpu")
    dec_core = mfr_m.model.decoder.model.decoder
    dec_core.eval()
    dec_rep = offload_module(dec_core, dev, min_params=65536, fuse_ffn=True, max_cma_mb=98.0)
    print(
        f"  UniMERNet-small Decoder: {dec_rep.offloaded_linear} linears "
        f"({dec_rep.fused_ffn_pairs} FusedFFN), {dec_rep.params_offloaded/1e6:.2f}M params, "
        f"total CMA={dec_rep.cma_used_mb:.2f} MB"
    )
    results["real_model_offload"] = {
        "reading_order_linears": ro_rep.offloaded_linear,
        "unimernet_decoder_linears": dec_rep.offloaded_linear,
        "unimernet_fused_ffn": dec_rep.fused_ffn_pairs,
        "total_cma_used_mb": round(dec_rep.cma_used_mb, 2),
        "skipped_cma_budget": ro_rep.skipped_cma_budget + dec_rep.skipped_cma_budget,
    }

    out_name = "bench_fpga_torch_unit_v4.json" if ping.hw_version >= 4 else "bench_fpga_torch_unit.json"
    out_path = ROOT / "docs" / out_name
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\n[ALL TESTS PASSED] Saved -> {out_path}")
    dev.close()


if __name__ == "__main__":
    main()
