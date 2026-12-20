"""PyTorch-idiomatic functional helpers with leak-free ephemeral CMA handle reuse."""

from __future__ import annotations

import torch
import torch.nn as nn

from .client import (
    ACT_ARGMAX,
    ACT_GELU,
    ACT_LINEAR,
    ACT_RELU,
    ACT_SILU,
    CFLAG_ADD_SAVED_RESIDUAL,
    CFLAG_APPLY_BIAS,
    CFLAG_SAVE_RESIDUAL,
    COP_LAYERNORM,
    COP_LINEAR,
    FpgaDevice,
    resolve_act_mode,
    resolve_exec_mode,
    validate_precision,
)
from .exceptions import FpgaConfigError, FpgaShapeError
from .quant import pad_dim


def _reshape_out(out_2d: torch.Tensor, orig_shape: torch.Size, out_f: int, x: torch.Tensor) -> torch.Tensor:
    out = out_2d.to(device=x.device, dtype=x.dtype)
    if len(orig_shape) == 1:
        return out.squeeze(0)
    if len(orig_shape) > 2:
        return out.reshape(*orig_shape[:-1], out_f)
    return out


def fpga_linear(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None = None,
    *,
    device: FpgaDevice,
    act: str | None = None,
    precision: str = "q8",
) -> torch.Tensor:
    """One-shot quantized linear reusing shape-keyed ephemeral CMA handles."""
    precision = validate_precision(precision)
    act_mode = resolve_act_mode(act)
    in_f, out_f = int(weight.shape[1]), int(weight.shape[0])
    if x.ndim < 1 or int(x.shape[-1]) != in_f:
        raise FpgaShapeError(f"Expected last dim {in_f}, got {tuple(x.shape)}")
    pad_in, pad_out = pad_dim(in_f, 32), pad_dim(out_f, 8)
    hid = device.get_ephemeral_weight_handle(pad_in, pad_out, precision, slot_idx=0)
    device.load_weight(weight, bias, handle_id=hid, precision=precision)
    orig_shape = x.shape
    x_2d = x.unsqueeze(0) if x.ndim == 1 else x.reshape(-1, in_f)
    out_2d = device.exec_linear(
        hid, x_2d, pad_in, out_f, act_mode=act_mode, apply_bias=(bias is not None)
    )
    if act_mode == ACT_ARGMAX:
        out = out_2d.to(device=x.device)
        return out.squeeze(0) if len(orig_shape) == 1 else out.reshape(*orig_shape[:-1])
    return _reshape_out(out_2d, orig_shape, out_f, x)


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
    """One-shot LayerNorm (+ optional fused act) reusing ephemeral compact handles."""
    act_mode = resolve_act_mode(act)
    if act_mode == ACT_ARGMAX:
        raise FpgaConfigError("fpga_layer_norm does not support act='argmax'")
    dim = int(x.shape[-1])
    has_aff = weight is not None and bias is not None
    h_ln = device.get_ephemeral_compact_handle("ln", ("fn_ln", dim))
    device.load_layernorm(dim, float(eps), weight if has_aff else None, bias if has_aff else None, handle_id=h_ln)
    ops = [(COP_LAYERNORM, h_ln, act_mode, CFLAG_APPLY_BIAS if has_aff else 0)]
    gid = device.get_ephemeral_compact_handle("g", ("fn_ln", dim, act_mode, has_aff))
    device.register_compact_graph(ops, dim, dim, graph_id=gid)
    orig_shape = x.shape
    x_2d = x.unsqueeze(0) if x.ndim == 1 else x.reshape(-1, dim)
    out_2d = device.exec_compact_graph(gid, x_2d, tx_fp16=tx_fp16)
    return _reshape_out(out_2d, orig_shape, dim, x)


def fpga_fused_mlp(
    x: torch.Tensor,
    layers: list[nn.Linear],
    *,
    device: FpgaDevice,
    hidden_act: str = "relu",
    final_act: str | None = None,
    precision: str = "q8",
) -> torch.Tensor:
    """Execute a multi-layer Linear+Act MLP reusing ephemeral CMA handles."""
    if not layers:
        raise FpgaConfigError("fpga_fused_mlp requires at least one nn.Linear layer")
    precision = validate_precision(precision)
    h_act = resolve_act_mode(hidden_act)
    f_act = resolve_act_mode(final_act)
    if h_act == ACT_ARGMAX or f_act == ACT_ARGMAX:
        raise FpgaConfigError("fpga_fused_mlp does not support act='argmax'")
    ops: list[tuple[int, int, int, int]] = []
    pad_in0 = pad_dim(layers[0].in_features, 32)
    for idx, lin in enumerate(layers):
        if idx > 0 and layers[idx - 1].out_features != lin.in_features:
            raise FpgaShapeError(f"Layer {idx - 1} out != layer {idx} in")
        pi, po = pad_dim(lin.in_features, 32), pad_dim(lin.out_features, 8)
        hid = device.get_ephemeral_weight_handle(pi, po, precision, slot_idx=idx + 1)
        device.load_weight(lin.weight, lin.bias, handle_id=hid, precision=precision)
        act_m = h_act if idx + 1 < len(layers) else f_act
        ops.append((hid, act_m, 1 if lin.bias is not None else 0, 0))
    orig_shape = x.shape
    in_f, out_f = int(layers[0].in_features), int(layers[-1].out_features)
    x_2d = x.unsqueeze(0) if x.ndim == 1 else x.reshape(-1, in_f)
    if device.hw_version >= 4:
        gid = device.get_ephemeral_graph_id(("fn_mlp", tuple(ops), pad_in0))
        device.register_graph(ops, pad_in0, graph_id=gid)
        out_2d = device.exec_reg_graph(gid, x_2d, out_f)
    else:
        out_2d = device.exec_graph(ops, x_2d, pad_in0, out_f)
    return _reshape_out(out_2d, orig_shape, out_f, x)


def fpga_compact_graph(
    x: torch.Tensor,
    seq: nn.Sequential,
    *,
    device: FpgaDevice,
    residual: bool = False,
    tx_fp16: bool = False,
    exec_mode: str = "auto",
) -> torch.Tensor:
    """Execute a Linear/LayerNorm/Act Sequential reusing ephemeral compact handles."""
    resolve_exec_mode(exec_mode)
    ops: list[list[int]] = []
    in_f: int | None = None
    out_f: int | None = None
    w_slot = 0
    ln_slot = 0
    for child in seq.children():
        if isinstance(child, (nn.Dropout, nn.Identity)):
            continue
        if isinstance(child, nn.Linear):
            hid = device.get_ephemeral_compact_handle(
                "w", ("fn_cg_w", int(child.in_features), int(child.out_features), w_slot)
            )
            w_slot += 1
            _, c_in, c_out = device.load_compact_weight(child.weight, child.bias, handle_id=hid)
            if in_f is None:
                in_f = c_in
            out_f = c_out
            ops.append([COP_LINEAR, hid, ACT_LINEAR, CFLAG_APPLY_BIAS if child.bias is not None else 0])
        elif isinstance(child, nn.LayerNorm):
            dim = int(child.normalized_shape[0])
            has_aff = child.weight is not None and child.bias is not None
            hid = device.get_ephemeral_compact_handle("ln", ("fn_cg_ln", dim, ln_slot))
            ln_slot += 1
            device.load_layernorm(
                dim, float(child.eps), child.weight if has_aff else None, child.bias if has_aff else None, handle_id=hid
            )
            if in_f is None:
                in_f = dim
            out_f = dim
            ops.append([COP_LAYERNORM, hid, ACT_LINEAR, CFLAG_APPLY_BIAS if has_aff else 0])
        elif isinstance(child, (nn.SiLU, nn.GELU, nn.ReLU)):
            if not ops:
                raise FpgaConfigError("Activation cannot be first op in fpga_compact_graph")
            ops[-1][2] = ACT_SILU if isinstance(child, nn.SiLU) else (ACT_GELU if isinstance(child, nn.GELU) else ACT_RELU)
        else:
            raise FpgaConfigError(f"Unsupported layer in fpga_compact_graph: {type(child).__name__}")
    if not ops or in_f is None or out_f is None:
        raise FpgaConfigError("fpga_compact_graph requires at least one Linear or LayerNorm")
    if residual:
        if in_f != out_f:
            raise FpgaShapeError(f"Residual requires in_f == out_f, got {in_f} vs {out_f}")
        ops[0][3] |= CFLAG_SAVE_RESIDUAL
        ops[-1][3] |= CFLAG_ADD_SAVED_RESIDUAL
    op_tuples = [tuple(o) for o in ops]
    gid = device.get_ephemeral_compact_handle("g", ("fn_cg", tuple(op_tuples), in_f, out_f))
    device.register_compact_graph(op_tuples, in_f, out_f, graph_id=gid)
    orig_shape = x.shape
    x_2d = x.unsqueeze(0) if x.ndim == 1 else x.reshape(-1, in_f)
    out_2d = device.exec_compact_graph(gid, x_2d, tx_fp16=tx_fp16, exec_mode=exec_mode)
    return _reshape_out(out_2d, orig_shape, out_f, x)
