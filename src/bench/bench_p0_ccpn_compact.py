"""P0 benchmark: 16-aligned CompactSubgraph on exact ccpn_full blocks (CPU + PYNQ-Z2, zero CUDA)."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import json
import pathlib
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

from fpga_torch import (
    CompactSubgraph,
    FpgaDevice,
    FpgaInvalidHandleError,
    FpgaLinear,
)

HOST = "192.168.2.99"
PORT = 5001
ROOT = pathlib.Path(__file__).resolve().parents[2]


def _cos(a: torch.Tensor, b: torch.Tensor) -> float:
    return float(F.cosine_similarity(a.reshape(-1).float(), b.reshape(-1).float(), dim=0).item())


def _bench_ms(fn, warmup: int = 2, iters: int = 6) -> float:
    for _ in range(warmup):
        fn()
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    return (time.perf_counter() - t0) * 1000.0 / iters


class _PreLnFFN(nn.Module):
    def __init__(self, d: int = 48, h: int = 96) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(d)
        self.fc1 = nn.Linear(d, h)
        self.fc2 = nn.Linear(h, d)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.fc2(F.silu(self.fc1(self.norm(x))))


class _PostLnFFN(nn.Module):
    def __init__(self, d: int = 48, h: int = 96) -> None:
        super().__init__()
        self.fc1 = nn.Linear(d, h)
        self.fc2 = nn.Linear(h, d)
        self.norm = nn.LayerNorm(d)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.norm(x + self.fc2(F.silu(self.fc1(x))))


def _build_subgraphs(dev: FpgaDevice, tx_fp16: bool = False):
    torch.manual_seed(2026)
    map_seq = nn.Sequential(nn.Linear(21, 48), nn.LayerNorm(48), nn.SiLU(), nn.Linear(48, 48)).eval()
    bel_seq = nn.Sequential(nn.Linear(17, 48), nn.LayerNorm(48), nn.SiLU(), nn.Linear(48, 48)).eval()
    pre_ffn = _PreLnFFN(48, 96).eval()
    post_ffn = _PostLnFFN(48, 96).eval()
    fuse_seq = nn.Sequential(nn.Linear(144, 96), nn.SiLU(), nn.Dropout(0.1), nn.Linear(96, 48)).eval()
    refs = {
        "map_embed": (map_seq, (256, 21), (16, 16, 12, 21)),
        "belief_embed": (bel_seq, (256, 17), (16, 16, 8, 17)),
        "pre_ln_ffn": (pre_ffn, (256, 48), (2048, 48)),
        "post_ln_ffn": (post_ffn, (256, 48), (2048, 48)),
        "fusion_gate": (fuse_seq, (256, 144), (1, 144)),
    }
    fpgas = {
        "map_embed": CompactSubgraph.from_sequential(map_seq, dev, tx_fp16=tx_fp16),
        "belief_embed": CompactSubgraph.from_sequential(bel_seq, dev, tx_fp16=tx_fp16),
        "pre_ln_ffn": CompactSubgraph.from_pre_ln_ffn(pre_ffn.norm, pre_ffn.fc1, pre_ffn.fc2, dev, act="silu", tx_fp16=tx_fp16),
        "post_ln_ffn": CompactSubgraph.from_post_ln_ffn(post_ffn.fc1, post_ffn.fc2, post_ffn.norm, dev, act="silu", tx_fp16=tx_fp16),
        "fusion_gate": CompactSubgraph.from_sequential(fuse_seq, dev, tx_fp16=tx_fp16),
    }
    return refs, fpgas


def _run_accuracy_and_tx(dev: FpgaDevice) -> dict:
    dev.reset_pool()
    refs, fpgas = _build_subgraphs(dev, tx_fp16=False)
    acc_out: dict = {}
    print("=== [1] CCPN_FULL P0 SUBGRAPHS (Q8_0 g=16 + FUSED LN/SiLU/RES) ===")
    for name, (ref, s1, s2) in refs.items():
        acc_out[name] = {}
        for shape in (s1, s2):
            x = torch.randn(*shape)
            with torch.no_grad():
                ry = ref(x)
            dev.reset_telemetry()
            t0 = time.perf_counter()
            fy = fpgas[name](x)
            wall_ms = (time.perf_counter() - t0) * 1000.0
            board_ms = dev.telemetry.total_board_us / 1000.0
            # Warm steady-state average
            w_avg = _bench_ms(lambda: fpgas[name](x), warmup=2, iters=6)
            assert fy.shape == ry.shape and torch.isfinite(fy).all()
            cs = _cos(fy, ry)
            merr = float((fy - ry).abs().max().item())
            print(f"  {name:13s} {str(shape):18s}: board={board_ms:.3f}ms wall={w_avg:.3f}ms cos={cs:.6f} max_err={merr:.4f}")
            assert cs >= 0.999, f"{name} {shape} cos={cs} < 0.999"
            acc_out[name][str(shape)] = {
                "board_ms": round(board_ms, 3),
                "first_wall_ms": round(wall_ms, 3),
                "wall_ms": round(w_avg, 3),
                "cos_sim": round(cs, 6),
                "max_err": round(merr, 5),
            }

    print("\n=== [2] SINGLE-RPC COMPACT VS PER-LAYER v4 RPC (B=256) ===")
    map_seq, pre_ffn, fuse_seq = refs["map_embed"][0], refs["pre_ln_ffn"][0], refs["fusion_gate"][0]
    xm, xf, xfu = torch.randn(256, 21), torch.randn(256, 48), torch.randn(256, 144)
    m_l0 = FpgaLinear.from_linear(map_seq[0], dev)
    m_l1 = FpgaLinear.from_linear(map_seq[3], dev)
    p_l0 = FpgaLinear.from_linear(pre_ffn.fc1, dev, act="silu")
    p_l1 = FpgaLinear.from_linear(pre_ffn.fc2, dev)
    g_l0 = FpgaLinear.from_linear(fuse_seq[0], dev, act="silu")
    g_l1 = FpgaLinear.from_linear(fuse_seq[3], dev)

    def _sep():
        y1 = m_l1(F.silu(map_seq[1](m_l0(xm))))
        y2 = xf + p_l1(p_l0(pre_ffn.norm(xf)))
        y3 = g_l1(g_l0(xfu))
        return y1, y2, y3

    def _cmp():
        return fpgas["map_embed"](xm), fpgas["pre_ln_ffn"](xf), fpgas["fusion_gate"](xfu)

    sep_ms = _bench_ms(_sep, warmup=2, iters=6)
    cmp_ms = _bench_ms(_cmp, warmup=2, iters=6)
    spd = sep_ms / max(cmp_ms, 1e-6)
    print(f"  3 blocks (6 RPCs -> 3 RPCs): sep={sep_ms:.3f}ms compact={cmp_ms:.3f}ms ({spd:.2f}x)")

    print("\n=== [3] TX_FP16 VS TX_FP32 ===")
    _, fpgas_16 = _build_subgraphs(dev, tx_fp16=True)
    tx_cmp = {}
    for name, shape in (("pre_ln_ffn", (2048, 48)), ("map_embed", (16, 16, 12, 21))):
        x = torch.randn(*shape)
        ref_y = refs[name][0](x).detach()
        ms32 = _bench_ms(lambda: fpgas[name](x), warmup=2, iters=6)
        ms16 = _bench_ms(lambda: fpgas_16[name](x), warmup=2, iters=6)
        cs16 = _cos(fpgas_16[name](x), ref_y)
        print(f"  {name:12s} {str(shape):16s}: fp32={ms32:.3f}ms fp16={ms16:.3f}ms cos16={cs16:.6f}")
        assert cs16 >= 0.999, f"tx_fp16 cos too low: {cs16}"
        tx_cmp[name] = {"fp32_ms": round(ms32, 3), "fp16_ms": round(ms16, 3), "cos_fp16": round(cs16, 6)}
    return {"subgraphs": acc_out, "rpc_cmp": {"sep_ms": round(sep_ms, 3), "compact_ms": round(cmp_ms, 3), "speedup": round(spd, 2)}, "tx_fp16": tx_cmp}


def _run_overlap_and_concurrency(dev: FpgaDevice) -> dict:
    dev.reset_pool()
    refs, fpgas = _build_subgraphs(dev, tx_fp16=False)
    names = list(fpgas.keys())
    xs = {k: torch.randn(*refs[k][1]) for k in names}
    for k in names:
        fpgas[k](xs[k])

    print("\n=== [4] ASYNC BC_ANCHOR OVERLAP (CPU-ONLY, ZERO CUDA) ===")
    a, b = torch.randn(192, 192), torch.randn(192, 192)

    def _host_bwd_sim() -> float:
        acc = 0.0
        for _ in range(32):
            acc += float((a @ b)[0, 0].item())
        return acc

    host_ms = _bench_ms(_host_bwd_sim, warmup=2, iters=6)

    def _serial():
        _host_bwd_sim()
        return [fpgas[k](xs[k]) for k in names]

    def _overlap():
        futs = [fpgas[k].forward_async(xs[k]) for k in names]
        _host_bwd_sim()
        return [f.wait() for f in futs]

    ser_out = _serial()
    ov_out = _overlap()
    max_diff = max(float((so - oo).abs().max().item()) for so, oo in zip(ser_out, ov_out))
    assert max_diff == 0.0, f"Async overlap output mismatch: {max_diff}"
    ser_ms = _bench_ms(_serial, warmup=1, iters=6)
    ov_ms = _bench_ms(_overlap, warmup=1, iters=6)
    saved_ms = ser_ms - ov_ms
    saved_pct = (saved_ms / max(ser_ms, 1e-6)) * 100.0
    print(f"  host={host_ms:.2f}ms serial={ser_ms:.2f}ms overlap={ov_ms:.2f}ms saved={saved_ms:.2f}ms ({saved_pct:.1f}%)")

    print("\n=== [5] 8-THREAD CONCURRENCY & STALE-HANDLE CHECK ===")
    dev.reset_telemetry()
    t_xs = {
        "map_embed": [torch.randn(256, 21, generator=torch.Generator().manual_seed(500 + i)) for i in range(8)],
        "pre_ln_ffn": [torch.randn(256, 48, generator=torch.Generator().manual_seed(600 + i)) for i in range(8)],
    }
    t_refs = {k: [refs[k][0](x).detach() for x in t_xs[k]] for k in t_xs}

    def _worker(tid: int) -> tuple[float, float]:
        cm, cp = 1.0, 1.0
        for _ in range(4):
            cm = min(cm, _cos(fpgas["map_embed"](t_xs["map_embed"][tid]), t_refs["map_embed"][tid]))
            cp = min(cp, _cos(fpgas["pre_ln_ffn"](t_xs["pre_ln_ffn"][tid]), t_refs["pre_ln_ffn"][tid]))
        return cm, cp

    with ThreadPoolExecutor(max_workers=8) as pool:
        res = list(pool.map(_worker, range(8)))
    min_cm = min(r[0] for r in res)
    min_cp = min(r[1] for r in res)
    assert min_cm >= 0.999 and min_cp >= 0.999 and dev.telemetry.total_graph_ops == 64
    stale_mod = fpgas["pre_ln_ffn"]
    dev.reset_pool()
    try:
        stale_mod(xs["pre_ln_ffn"])
    except FpgaInvalidHandleError:
        pass
    else:
        raise AssertionError("Expected FpgaInvalidHandleError after reset_pool")
    print(f"  PASS: min_cos(map={min_cm:.6f}, pre_ln={min_cp:.6f}), ops=64, stale_guard=OK")
    return {
        "async_overlap": {"host_ms": round(host_ms, 3), "serial_ms": round(ser_ms, 3), "overlap_ms": round(ov_ms, 3), "saved_ms": round(saved_ms, 3), "saved_pct": round(saved_pct, 2), "max_diff": max_diff},
        "concurrency_8t": {"min_cos_map": round(min_cm, 6), "min_cos_pre_ln": round(min_cp, 6), "ops": 64},
    }


def main() -> None:
    torch.set_num_threads(1)
    with FpgaDevice(HOST, PORT) as dev:
        info = dev.ping()
        print(f"[PING] hw_v{info.hw_version} max_batch={info.max_batch} cma={info.cma_total_mb:.1f} MB")
        assert info.hw_version >= 5
        r1 = _run_accuracy_and_tx(dev)
        r2 = _run_overlap_and_concurrency(dev)
    out = {"hw_ping": info.__dict__, **r1, **r2}
    out_path = ROOT / "docs" / "bench_p0_ccpn_compact_v5.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\n[ALL P0 COMPACT SUBGRAPH TESTS PASSED] Saved -> {out_path}")


if __name__ == "__main__":
    main()
