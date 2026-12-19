"""API contract, autograd accuracy, concurrency, and offload/restore tests for fpga_torch."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import torch
import torch.nn as nn
import torch.nn.functional as F

import fpga_torch
from fpga_torch import (
    FpgaConfigError,
    FpgaConnectionError,
    FpgaDevice,
    FpgaInvalidHandleError,
    FpgaLinear,
    FpgaShapeError,
    FusedFFN,
    FusedMLP,
    Q8Linear,
    nn as fpga_nn,
    offload_module,
    restore_module,
    sync_model_weights,
)

HOST = "192.168.2.99"
PORT = 5001


def _cos(a: torch.Tensor, b: torch.Tensor) -> float:
    return float(F.cosine_similarity(a.reshape(-1).float(), b.reshape(-1).float(), dim=0).item())


def _expect_exc(exc_type: type[BaseException], fn, label: str) -> None:
    try:
        fn()
    except exc_type:
        return
    raise AssertionError(f"Expected {exc_type.__name__} for {label}")


def test_imports_and_lifecycle() -> None:
    print("=== [1] STANDALONE IMPORT, EXPORTS & CONTEXT MANAGER ===")
    assert fpga_torch.__version__ == "0.7.0"
    assert fpga_nn.FpgaLinear is FpgaLinear
    assert fpga_nn.Q8Linear is Q8Linear
    assert FpgaLinear is Q8Linear
    with FpgaDevice(HOST, PORT) as dev:
        info = dev.ping()
        assert info.hw_version >= 4
        assert not dev.closed
    assert dev.closed
    dev.close()  # idempotent
    _expect_exc(FpgaConnectionError, dev.ping, "ping after close")
    print(f"  PASS: version={fpga_torch.__version__}, hw_version={info.hw_version}")


def test_validation_and_epoch(dev: FpgaDevice) -> None:
    print("\n=== [2] STRICT VALIDATION & POOL EPOCH GUARDS ===")
    dev.reset_pool()
    _expect_exc(
        FpgaConfigError,
        lambda: FpgaLinear(32, 32, device=dev, precision="int4"),
        "invalid precision",
    )
    _expect_exc(
        FpgaConfigError,
        lambda: FpgaLinear(32, 32, device=dev, act="bad_act"),
        "invalid act",
    )
    _expect_exc(
        FpgaConfigError,
        lambda: FpgaLinear(32, 32, device=dev, act="argmax", trainable=True),
        "trainable argmax",
    )
    _expect_exc(
        FpgaConfigError,
        lambda: FusedMLP([nn.Linear(32, 32)], device=dev, final_act="argmax"),
        "FusedMLP final_act argmax",
    )
    lin = FpgaLinear(64, 32, device=dev, act="gelu")
    f1, f2 = nn.Linear(64, 128), nn.Linear(128, 64)
    ffn = FusedFFN(f1, f2, device=dev, act="gelu")
    mlp = FusedMLP([nn.Linear(64, 64), nn.Linear(64, 32)], device=dev, hidden_act="relu")
    assert "precision='q8'" in repr(lin) and "handle_id=" in repr(lin)
    assert "graph_id=" in repr(ffn) and "act='gelu'" in repr(ffn)
    assert "num_layers=2" in repr(mlp) and "graph_id=" in repr(mlp)
    _expect_exc(FpgaShapeError, lambda: lin(torch.randn(2, 32)), "wrong feature dim")
    dev.reset_pool()
    x = torch.randn(2, 64)
    _expect_exc(FpgaInvalidHandleError, lambda: lin(x), "stale FpgaLinear")
    _expect_exc(FpgaInvalidHandleError, lambda: ffn(x), "stale FusedFFN")
    _expect_exc(FpgaInvalidHandleError, lambda: mlp(x), "stale FusedMLP")
    print("  PASS: all invalid config/shape/epoch errors raised cleanly")


def test_shapes_and_async(dev: FpgaDevice) -> None:
    print("\n=== [3] 1D/2D/3D SHAPES & FORWARD_ASYNC ===")
    dev.reset_pool()
    torch.manual_seed(42)
    ref_lin = nn.Linear(64, 32)
    fpga_lin = FpgaLinear.from_linear(ref_lin, device=dev)
    fpga_amx = FpgaLinear.from_linear(ref_lin, device=dev, act="argmax")
    f1, f2 = nn.Linear(64, 128), nn.Linear(128, 64)
    ffn = FusedFFN(f1, f2, device=dev, act="gelu")
    mlp = FusedMLP([f1, f2], device=dev, hidden_act="silu")

    for shape in ((64,), (4, 64), (2, 3, 64)):
        x = torch.randn(*shape)
        ref_y = ref_lin(x)
        y = fpga_lin(x)
        assert y.shape == ref_y.shape and _cos(y, ref_y) > 0.999
        amx = fpga_amx(x)
        assert amx.shape == ref_y.shape[:-1]
        assert torch.equal(amx, y.argmax(dim=-1))
        yf = ffn(x)
        ref_f = f2(F.gelu(f1(x), approximate="tanh"))
        assert yf.shape == ref_f.shape and _cos(yf, ref_f) > 0.998
        ym = mlp(x)
        ref_m = f2(F.silu(f1(x)))
        assert ym.shape == ref_m.shape and _cos(ym, ref_m) > 0.998

    x2 = torch.randn(4, 64)
    ya = fpga_lin.forward_async(x2).wait()
    fa = ffn.forward_async(x2).wait()
    ma = mlp.forward_async(x2).wait()
    assert _cos(ya, ref_lin(x2)) > 0.999
    assert _cos(fa, f2(F.gelu(f1(x2), approximate="tanh"))) > 0.998
    assert _cos(ma, f2(F.silu(f1(x2)))) > 0.998
    print("  PASS: 1D/2D/3D shapes, argmax, and forward_async match reference")


def test_autograd_all_acts(dev: FpgaDevice) -> None:
    print("\n=== [4] AUTOGRAD EXACT GRADIENTS (LINEAR/RELU/GELU/SILU) ===")
    dev.reset_pool()
    for act_name in (None, "relu", "gelu", "silu"):
        torch.manual_seed(123)
        ref = nn.Linear(32, 32)
        dut = FpgaLinear.from_linear(ref, device=dev, act=act_name, trainable=True)
        x_ref = torch.randn(6, 32, requires_grad=True)
        x_dut = x_ref.detach().clone().requires_grad_(True)
        g_out = torch.randn(6, 32)

        y_ref = ref(x_ref)
        if act_name == "relu":
            y_ref = F.relu(y_ref)
        elif act_name == "gelu":
            y_ref = F.gelu(y_ref, approximate="tanh")
        elif act_name == "silu":
            y_ref = F.silu(y_ref)
        y_dut = dut(x_dut)

        (y_ref * g_out).sum().backward()
        (y_dut * g_out).sum().backward()
        cx = _cos(x_dut.grad, x_ref.grad)
        cw = _cos(dut.weight.grad, ref.weight.grad)
        cb = _cos(dut.bias.grad, ref.bias.grad)
        print(f"  act={str(act_name):6s}: cos(dx)={cx:.6f} cos(dw)={cw:.6f} cos(db)={cb:.6f}")
        assert min(cx, cw, cb) > 0.999, f"Low grad cos for act={act_name}: {(cx, cw, cb)}"

    torch.manual_seed(7)
    net = nn.Sequential(
        FpgaLinear(32, 64, device=dev, act="gelu", trainable=True),
        FpgaLinear(64, 32, device=dev, act="silu", trainable=True),
    )
    opt = torch.optim.Adam(net.parameters(), lr=0.03)
    xb = torch.randn(8, 32)
    yb = torch.randn(8, 32)
    losses = []
    for _ in range(15):
        opt.zero_grad()
        loss = F.mse_loss(net(xb), yb)
        loss.backward()
        opt.step()
        assert sync_model_weights(net) == 2
        losses.append(float(loss.item()))
    print(f"  sync_model_weights 15-step GELU+SiLU loss: {losses[0]:.4f} -> {losses[-1]:.4f}")
    assert losses[-1] < losses[0] * 0.5


class _MockMBartLayer(nn.Module):
    def __init__(self, d: int, h: int) -> None:
        super().__init__()
        self.fc1 = nn.Linear(d, h)
        self.fc2 = nn.Linear(h, d)
        self.activation_fn = nn.GELU()
        self.activation_dropout = 0.1

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(self.activation_fn(self.fc1(x)))


class _MockBertInter(nn.Module):
    def __init__(self, d: int, h: int) -> None:
        super().__init__()
        self.dense = nn.Linear(d, h)
        self.intermediate_act_fn = nn.SiLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.intermediate_act_fn(self.dense(x))


class _MockBertOut(nn.Module):
    def __init__(self, h: int, d: int) -> None:
        super().__init__()
        self.dense = nn.Linear(h, d)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.dense(x)


class _MockBertLayer(nn.Module):
    def __init__(self, d: int, h: int) -> None:
        super().__init__()
        self.intermediate = _MockBertInter(d, h)
        self.output = _MockBertOut(h, d)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.output(self.intermediate(x))


def test_concurrency_8_threads(dev: FpgaDevice) -> None:
    print("\n=== [5] 8-THREAD CONCURRENCY STRESS TEST ===")
    dev.reset_pool()
    dev.reset_telemetry()
    torch.manual_seed(99)
    mbart = _MockMBartLayer(256, 512).eval()
    bert = _MockBertLayer(256, 512).eval()
    f1, f2 = nn.Linear(256, 512), nn.Linear(512, 256)
    ffn_w4 = FusedFFN(f1, f2, device=dev, act="gelu", precision="w4")
    mlp_q8 = FusedMLP([f1, f2], device=dev, hidden_act="silu", precision="q8")

    # Pre-compute exact CPU refs before offloading mbart/bert
    xs = [torch.randn(4, 256, generator=torch.Generator().manual_seed(1000 + t)) for t in range(8)]
    ref_mbart = [mbart(x).detach() for x in xs]
    ref_bert = [bert(x).detach() for x in xs]
    ref_ffn = [f2(F.gelu(f1(x))).detach() for x in xs]
    ref_mlp = [f2(F.silu(f1(x))).detach() for x in xs]

    rep_m = offload_module(mbart, dev, min_params=1024, fuse_ffn=True, precision="q8")
    rep_b = offload_module(bert, dev, min_params=1024, fuse_ffn=True, precision="q8")
    assert rep_m.fused_ffn_pairs == 1 and rep_b.fused_ffn_pairs == 1

    def _worker(tid: int) -> tuple[float, float, float, float]:
        x = xs[tid]
        mins = [1.0, 1.0, 1.0, 1.0]
        for _ in range(4):
            mins[0] = min(mins[0], _cos(ffn_w4(x), ref_ffn[tid]))
            mins[1] = min(mins[1], _cos(mlp_q8(x), ref_mlp[tid]))
            mins[2] = min(mins[2], _cos(mbart(x), ref_mbart[tid]))
            mins[3] = min(mins[3], _cos(bert(x), ref_bert[tid]))
        return tuple(mins)

    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(_worker, range(8)))

    min_w4 = min(r[0] for r in results)
    min_mlp = min(r[1] for r in results)
    min_mb = min(r[2] for r in results)
    min_bt = min(r[3] for r in results)
    print(f"  min_cos: w4_ffn={min_w4:.6f}, q8_mlp={min_mlp:.6f}, mbart={min_mb:.6f}, bert={min_bt:.6f}")
    assert min_w4 > 0.990
    assert min(min_mlp, min_mb, min_bt) > 0.998
    assert dev.telemetry.total_graph_ops == 8 * 4 * 4, f"Bad count: {dev.telemetry.total_graph_ops}"
    print(f"  PASS: telemetry total_graph_ops={dev.telemetry.total_graph_ops}")


def test_offload_restore(dev: FpgaDevice) -> None:
    print("\n=== [6] OFFLOAD & RESTORE_MODULE ROUND-TRIP ===")
    dev.reset_pool()
    torch.manual_seed(55)

    class _Container(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.mbart = _MockMBartLayer(128, 256)
            self.bert = _MockBertLayer(128, 256)
            self.seq = nn.Sequential(nn.Linear(128, 128), nn.ReLU(), nn.Linear(128, 128))
            self.standalone = nn.Linear(128, 128)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.standalone(self.seq(self.bert(self.mbart(x))))

    model = _Container().eval()
    x = torch.randn(3, 128)
    ref_out = model(x).detach()
    orig_param_count = sum(p.numel() for p in model.parameters())

    rep = offload_module(model, dev, min_params=1024, fuse_ffn=True, keep_originals=True)
    assert rep.fused_ffn_pairs == 2 and rep.fused_mlp_blocks == 1
    assert isinstance(model.standalone, FpgaLinear)
    # Plain dict restore metadata must NOT register duplicate parameters
    assert sum(p.numel() for p in model.parameters()) == 0
    assert _cos(model(x), ref_out) > 0.998

    restored = restore_module(model)
    assert restored == 4
    assert isinstance(model.mbart.fc1, nn.Linear)
    assert isinstance(model.mbart.fc2, nn.Linear)
    assert isinstance(model.bert.intermediate.dense, nn.Linear)
    assert isinstance(model.bert.output.dense, nn.Linear)
    assert isinstance(model.seq[0], nn.Linear)
    assert isinstance(model.standalone, nn.Linear)
    assert sum(p.numel() for p in model.parameters()) == orig_param_count
    max_diff = float((model(x) - ref_out).abs().max().item())
    assert max_diff == 0.0, f"Restored output mismatch: {max_diff}"

    # Verify keep_originals=False leaves no restore metadata and zero duplicate params
    model2 = _MockMBartLayer(128, 256).eval()
    offload_module(model2, dev, min_params=1024, fuse_ffn=True, keep_originals=False)
    assert not hasattr(model2, "_fpga_restore_info")
    assert sum(p.numel() for p in model2.parameters()) == 0
    print(f"  PASS: restored={restored}, bit_exact max_diff={max_diff}")


def main() -> None:
    test_imports_and_lifecycle()
    with FpgaDevice(HOST, PORT) as dev:
        test_validation_and_epoch(dev)
        test_shapes_and_async(dev)
        test_autograd_all_acts(dev)
        test_concurrency_8_threads(dev)
        test_offload_restore(dev)
    print("\n[ALL API & CONCURRENCY TESTS PASSED]")


if __name__ == "__main__":
    main()
