"""PyTorch-idiomatic functional helpers backed by PYNQ-Z2 tensor_server v5."""

from __future__ import annotations

import torch
import torch.nn as nn

from .client import FpgaDevice, resolve_act_mode, resolve_exec_mode, validate_precision
from .nn import CompactSubgraph, FpgaLayerNorm, FpgaLinear, FusedMLP


def fpga_linear(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None = None,
    *,
    device: FpgaDevice,
    act: str | None = None,
    precision: str = "q8",
) -> torch.Tensor:
    """One-shot quantized linear (+ optional fused activation) on PYNQ-Z2."""
    validate_precision(precision)
    resolve_act_mode(act)
    layer = FpgaLinear(
        in_features=int(weight.shape[1]),
        out_features=int(weight.shape[0]),
        bias=bias is not None,
        device=device,
        act=act,
        trainable=False,
        init_weight=weight,
        init_bias=bias,
        precision=precision,
    )
    return layer(x)


def fpga_layer_norm(
    x: torch.Tensor,
    weight: torch.Tensor | None = None,
    bias: torch.Tensor | None = None,
    *,
    device: FpgaDevice,
    eps: float = 1e-5,
    act: str | None = None,
    tx_fp16: bool = False,
) -> torch.Tensor:
    """One-shot LayerNorm (+ optional fused activation) via v5 CompactSubgraph."""
    dim = int(x.shape[-1])
    ln = nn.LayerNorm(dim, eps=eps, elementwise_affine=(weight is not None and bias is not None))
    if weight is not None and bias is not None:
        with torch.no_grad():
            ln.weight.copy_(weight)
            ln.bias.copy_(bias)
    op = FpgaLayerNorm.from_layernorm(ln, device=device, act=act, tx_fp16=tx_fp16)
    return op(x)


def fpga_fused_mlp(
    x: torch.Tensor,
    layers: list[nn.Linear],
    *,
    device: FpgaDevice,
    hidden_act: str = "relu",
    final_act: str | None = None,
    precision: str = "q8",
) -> torch.Tensor:
    """Execute a multi-layer Linear+Act MLP chain in one board RPC."""
    mlp = FusedMLP(layers, device=device, hidden_act=hidden_act, final_act=final_act, precision=precision)
    return mlp(x)


def fpga_compact_graph(
    x: torch.Tensor,
    seq: nn.Sequential,
    *,
    device: FpgaDevice,
    residual: bool = False,
    tx_fp16: bool = False,
    exec_mode: str = "auto",
) -> torch.Tensor:
    """Execute a Linear/LayerNorm/Act Sequential block in one v5 compact RPC."""
    resolve_exec_mode(exec_mode)
    sg = CompactSubgraph.from_sequential(seq, device=device, residual=residual, tx_fp16=tx_fp16, exec_mode=exec_mode)
    return sg(x)
