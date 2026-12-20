"""Single-core offline CPU verification for fpga_torch 0.7.0 leak/VRAM/zero-copy fixes."""

from __future__ import annotations

import os
import struct
import warnings

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.set_num_threads(1)

from fpga_torch import (
    CompactSubgraph,
    FpgaConnectionError,
    FpgaDevice,
    FusedFFN,
    PingInfo,
    functional as FF,
    offload_module,
    restore_module,
)
from fpga_torch.client import _EXEC_RESP_FMT, _REQ_FMT, TCMD_EXEC_LINEAR, TCMD_EXEC_REG_GRAPH
from fpga_torch.quant import pack_input_q8_batch, pack_input_q8_view


class _MockSocket:
    """In-memory socket recording exact sendall() call count and serving binary responses."""

    def __init__(self, rx_fp16: bool = False, out_f: int = 16) -> None:
        self.send_calls = 0
        self.rx_fp16 = rx_fp16
        self.out_f = out_f
        self._resp = bytearray()

    def sendall(self, data) -> None:
        self.send_calls += 1
        mv = memoryview(data).cast("B")
        if len(mv) >= 24:
            _, cmd, _, arg1, _, flags = struct.unpack_from(_REQ_FMT, mv, 0)
            if cmd in (TCMD_EXEC_LINEAR, TCMD_EXEC_REG_GRAPH):
                bsz = arg1
                use_f16 = bool(flags & 0x2)
                dt = np.float16 if use_f16 else np.float32
                arr = np.arange(bsz * self.out_f, dtype=dt)
                raw = arr.tobytes()
                self._resp.extend(struct.pack(_EXEC_RESP_FMT, 0, 120, len(raw), 0))
                self._resp.extend(raw)

    def recv_into(self, mv, nbytes=None) -> int:
        want = len(mv) if nbytes is None else min(len(mv), nbytes)
        got = min(want, len(self._resp))
        mv[:got] = self._resp[:got]
        del self._resp[:got]
        return got

    def close(self) -> None:
        pass


class _MockDevice(FpgaDevice):
    """Offline FpgaDevice tracking handle IDs and CMA accounting with zero network I/O."""

    def __init__(self, fail_exec: bool = False, cma_used_mb: float = 0.0) -> None:
        super().__init__(host="127.0.0.1", port=59999, rx_fp16=False)
        self._hw_version = 5
        self.fail_exec = fail_exec
        self._cma_used_mb = cma_used_mb
        self.loaded_weight_ids: list[int] = []
        self.loaded_compact_w_ids: list[int] = []
        self.loaded_compact_ln_ids: list[int] = []
        self.registered_graph_ids: list[int] = []
        self.registered_cgraph_ids: list[int] = []

    def ping(self) -> PingInfo:
        return PingInfo(5, 4, len(self._weight_meta), 100.0, self._cma_used_mb)

    def load_weight(self, weight, bias=None, handle_id=None, precision="q8"):
        hid = self._next_handle if handle_id is None else int(handle_id)
        if handle_id is None:
            self._next_handle += 1
        self.loaded_weight_ids.append(hid)
        pi, po = ((int(weight.shape[1]) + 31) // 32) * 32, ((int(weight.shape[0]) + 7) // 8) * 8
        self._weight_meta[hid] = (pi, po, int(weight.shape[0]), pi * po, pi * po, precision)
        return hid, pi, po, int(weight.shape[0])

    def register_graph(self, ops, in_f_pad, graph_id=None):
        gid = self._next_graph_id if graph_id is None else int(graph_id)
        if graph_id is None:
            self._next_graph_id += 1
        self.registered_graph_ids.append(gid)
        self._graph_meta[gid] = (list(ops), int(in_f_pad))
        return gid

    def load_compact_weight(self, weight, bias=None, handle_id=None):
        hid = self._next_compact_w if handle_id is None else int(handle_id)
        if handle_id is None:
            self._next_compact_w += 1
        self.loaded_compact_w_ids.append(hid)
        self._compact_w_meta[hid] = (int(weight.shape[1]), int(weight.shape[0]), weight.numel())
        return hid, int(weight.shape[1]), int(weight.shape[0])

    def load_layernorm(self, dim, eps=1e-5, weight=None, bias=None, handle_id=None):
        hid = self._next_compact_ln if handle_id is None else int(handle_id)
        if handle_id is None:
            self._next_compact_ln += 1
        self.loaded_compact_ln_ids.append(hid)
        self._compact_ln_meta[hid] = int(dim)
        return hid

    def register_compact_graph(self, ops, in_f, out_f, graph_id=None):
        gid = self._next_compact_graph if graph_id is None else int(graph_id)
        if graph_id is None:
            self._next_compact_graph += 1
        self.registered_cgraph_ids.append(gid)
        self._compact_graph_meta[gid] = (list(ops), int(in_f), int(out_f))
        return gid

    def exec_linear(self, handle_id, x_2d, pad_in, out_f, act_mode=0, apply_bias=True, expected_epoch=None):
        if self.fail_exec:
            raise FpgaConnectionError("simulated link drop")
        return torch.zeros((x_2d.shape[0], out_f), dtype=torch.float32)

    def exec_reg_graph(self, graph_id, x_2d, final_out_f, expected_epoch=None):
        if self.fail_exec:
            raise FpgaConnectionError("simulated link drop")
        return torch.zeros((x_2d.shape[0], final_out_f), dtype=torch.float32)

    def exec_compact_graph(self, graph_id, x_2d, expected_epoch=None, tx_fp16=False, exec_mode="auto"):
        if self.fail_exec:
            raise FpgaConnectionError("simulated link drop")
        return torch.zeros((x_2d.shape[0], self._compact_graph_meta[graph_id][2]), dtype=torch.float32)


def test_quant_view_and_single_sendall() -> None:
    x = torch.randn(4, 30)
    b1 = pack_input_q8_batch(x, 32)
    b2 = pack_input_q8_view(x, 32).tobytes()
    assert b1 == b2
    dev = FpgaDevice(host="127.0.0.1", port=59999, rx_fp16=True)
    msock = _MockSocket(rx_fp16=True, out_f=16)
    dev._sock = msock  # type: ignore[assignment]
    dev._weight_meta[1] = (32, 16, 16, 512, 512, "q8")
    dev._graph_meta[1] = ([(1, 0, 0, 0)], 32)
    out1 = dev.exec_linear(1, torch.randn(2, 32), 32, 16)
    out2 = dev.exec_reg_graph(1, torch.randn(3, 32), 16)
    assert msock.send_calls == 2, f"Expected 1 sendall per call, got {msock.send_calls}"
    assert out1.dtype == torch.float16 and out2.dtype == torch.float16
    assert out1.shape == (2, 16) and out2.shape == (3, 16)
    dev._sock = None
    dev.close()
    print("  [1] PASS: single sendall, zero-copy direct FP16 recv, quant view parity")


def test_functional_ephemeral_no_leak() -> None:
    dev = _MockDevice()
    w, b = torch.randn(16, 32), torch.randn(16)
    x = torch.randn(2, 32)
    for _ in range(5):
        FF.fpga_linear(x, w, b, device=dev)
    assert len(set(dev.loaded_weight_ids)) == 1
    l1, l2 = nn.Linear(32, 32), nn.Linear(32, 16)
    for _ in range(5):
        FF.fpga_fused_mlp(x, [l1, l2], device=dev)
    assert len(set(dev.registered_graph_ids)) == 1
    seq = nn.Sequential(nn.Linear(32, 32), nn.LayerNorm(32), nn.SiLU(), nn.Linear(32, 16)).eval()
    for _ in range(5):
        FF.fpga_compact_graph(x, seq, device=dev)
        FF.fpga_layer_norm(x, torch.ones(32), torch.zeros(32), device=dev)
    assert len(set(dev.loaded_compact_w_ids)) == 2
    assert len(set(dev.loaded_compact_ln_ids)) == 2
    assert len(set(dev.registered_cgraph_ids)) == 2
    dev.close()
    print("  [2] PASS: functional.py reuses ephemeral CMA handles with zero leak")


class _MockMBart(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.fc1 = nn.Linear(32, 64)
        self.fc2 = nn.Linear(64, 32)
        self.activation_fn = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(self.activation_fn(self.fc1(x)))


def test_vram_release_and_cma_budget() -> None:
    dev = _MockDevice()
    m = _MockMBart().eval()
    x = torch.randn(6, 32)
    with torch.no_grad():
        ref = m(x)
    rep = offload_module(
        m, dev, min_params=0, fuse_ffn=True, fpga_max_batch=4,
        keep_originals=False, fallback_device="cpu", fallback_on_error=True,
    )
    assert rep.fused_ffn_pairs == 1
    assert not hasattr(m, "_fpga_restore_info")
    assert sum(p.numel() for p in m.parameters()) == 0
    got_fb = m(x)
    assert float((got_fb - ref).abs().max().item()) == 0.0
    m_keep = _MockMBart().eval()
    with torch.no_grad():
        ref2 = m_keep(x)
    offload_module(m_keep, dev, min_params=0, fuse_ffn=True, fpga_max_batch=4, keep_originals=True)
    assert sum(p.numel() for p in m_keep.parameters()) == 0
    assert restore_module(m_keep) == 1
    assert float((m_keep(x) - ref2).abs().max().item()) == 0.0
    tx = nn.TransformerEncoderLayer(d_model=32, nhead=4, dim_feedforward=64, activation="gelu", batch_first=True).eval()
    rep_tx = offload_module(tx, dev, min_params=0, offload_transformer_ffn=True, keep_originals=False)
    assert rep_tx.transformer_ffn_blocks == 1
    assert isinstance(tx.linear1, nn.Identity) and isinstance(tx.linear2, nn.Identity)
    dev_full = _MockDevice(cma_used_mb=95.99)
    seq = nn.Sequential(nn.Linear(64, 128), nn.LayerNorm(128), nn.SiLU(), nn.Linear(128, 64)).eval()
    rep_oom = offload_module(seq, dev_full, min_params=0, use_compact=True, max_cma_mb=96.0)
    assert rep_oom.compact_subgraphs == 0 and rep_oom.skipped_cma_budget == 1
    dev.close()
    dev_full.close()
    print("  [3] PASS: zero GPU retention, bit-exact CPU fallback/restore, compact CMA guard")


def test_fused_ffn_circuit_breaker() -> None:
    dev = _MockDevice(fail_exec=True)
    fc1, fc2 = nn.Linear(32, 64).eval(), nn.Linear(64, 32).eval()
    x = torch.randn(2, 32)
    with torch.no_grad():
        ref = fc2(F.gelu(fc1(x)))
    ffn = FusedFFN(fc1, fc2, dev, act="gelu", fallback_device="cpu", fallback_on_error=True)
    assert sum(p.numel() for p in ffn.parameters()) == 0
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        got = ffn(x)
    assert ffn.tripped and ffn.fallback_errors == 1 and ffn.host_calls == 1
    assert float((got - ref).abs().max().item()) == 0.0
    dev.close()
    print("  [4] PASS: FusedFFN circuit-breaker CPU fallback 0.0 diff")


def main() -> None:
    print("=== fpga_torch 0.7.0 Leak, VRAM & Zero-Copy Offline CPU Tests ===")
    test_quant_view_and_single_sendall()
    test_functional_ephemeral_no_leak()
    test_vram_release_and_cma_budget()
    test_fused_ffn_circuit_breaker()
    assert not torch.cuda.is_initialized()
    print("[ALL fpga_torch 0.7.0 FIX TESTS PASSED]")


if __name__ == "__main__":
    main()
