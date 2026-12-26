"""PyTorch nn.Module drop-in layers backed purely by PYNQ-Z2 Q8_0/W4A8 FPGA engines."""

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
    FutureTensor,
    resolve_act_mode,
    resolve_exec_mode,
    validate_precision,
)
from .exceptions import FpgaConfigError, FpgaInvalidHandleError, FpgaShapeError


def _flatten_2d(x: torch.Tensor, in_features: int) -> tuple[torch.Tensor, torch.Size]:
    if x.ndim < 1 or x.shape[-1] != in_features:
        raise FpgaShapeError(f"Expected last dim {in_features}, got shape {tuple(x.shape)}")
    return (x.unsqueeze(0) if x.ndim == 1 else x.reshape(-1, in_features)), x.shape


def _restore_shape(out_2d: torch.Tensor, orig_shape: torch.Size, x: torch.Tensor, out_features: int | None) -> torch.Tensor:
    out = out_2d.to(device=x.device) if out_features is None else out_2d.to(device=x.device, dtype=x.dtype)
    if len(orig_shape) == 1:
        return out.squeeze(0)
    if len(orig_shape) > 2:
        return out.reshape(*orig_shape[:-1]) if out_features is None else out.reshape(*orig_shape[:-1], out_features)
    return out


def _assert_epoch(device: FpgaDevice, pool_epoch: int, tag: str) -> None:
    if pool_epoch != device.pool_epoch:
        raise FpgaInvalidHandleError(f"{tag} invalidated by reset_pool()")


class FpgaLinear(nn.Module):
    """Drop-in nn.Linear executing forward purely on PYNQ-Z2 GEMM."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = True,
        device: FpgaDevice | None = None,
        act: str | None = None,
        init_weight: torch.Tensor | None = None,
        init_bias: torch.Tensor | None = None,
        precision: str = "q8",
    ) -> None:
        super().__init__()
        if device is None:
            raise FpgaConfigError("FpgaDevice must be provided to FpgaLinear")
        self.in_features, self.out_features = int(in_features), int(out_features)
        self.fpga_device = device
        self.act_name = "linear" if act is None else str(act)
        self.act_mode = resolve_act_mode(act)
        self.precision = validate_precision(precision)
        self._has_bias = bool(bias)
        self.fpga_calls, self.host_calls = 0, 0

        if init_weight is not None:
            w_data = init_weight.detach().to("cpu", torch.float32).clone()
        else:
            w_data = torch.empty(self.out_features, self.in_features, dtype=torch.float32)
            nn.init.kaiming_uniform_(w_data, a=5**0.5)
        b_data = (
            init_bias.detach().to("cpu", torch.float32).clone()
            if (bias and init_bias is not None)
            else (torch.zeros(self.out_features, dtype=torch.float32) if bias else None)
        )
        self.handle_id, self.pad_in, self.pad_out, self.orig_out = device.load_weight(w_data, b_data, precision=self.precision)
        self._pool_epoch = device.pool_epoch

    def extra_repr(self) -> str:
        return f"in={self.in_features}, out={self.out_features}, bias={self._has_bias}, prec={self.precision!r}, act={self.act_name!r}, hid={self.handle_id}"

    @classmethod
    def from_linear(cls, lin: nn.Linear, device: FpgaDevice, act: str | None = None, precision: str = "q8") -> "FpgaLinear":
        return cls(lin.in_features, lin.out_features, lin.bias is not None, device, act, lin.weight, lin.bias, precision)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        _assert_epoch(self.fpga_device, self._pool_epoch, f"FpgaLinear handle={self.handle_id}")
        x_2d, orig_shape = _flatten_2d(x, self.in_features)
        self.fpga_calls += 1
        out_2d = self.fpga_device.exec_linear(
            self.handle_id, x_2d, self.pad_in, self.out_features, self.act_mode, self._has_bias, self._pool_epoch
        )
        return _restore_shape(out_2d, orig_shape, x, None if self.act_mode == ACT_ARGMAX else self.out_features)

    def forward_async(self, x: torch.Tensor) -> FutureTensor:
        return self.fpga_device.submit_async(self.forward, x)


Q8Linear = FpgaLinear


class FusedFFN(nn.Module):
    """Fuses fc1 -> act(GELU/SiLU/ReLU) -> fc2 (+ optional residual) into one FPGA RPC."""

    def __init__(
        self,
        fc1: nn.Linear,
        fc2: nn.Linear,
        device: FpgaDevice,
        act: str = "gelu",
        residual: bool = False,
        precision: str = "q8",
    ) -> None:
        super().__init__()
        self.fpga_device = device
        self.in_features, self.out_features = int(fc1.in_features), int(fc2.out_features)
        self.act_name = "linear" if act is None else str(act)
        self.act_mode = resolve_act_mode(act)
        if self.act_mode == ACT_ARGMAX:
            raise FpgaConfigError("FusedFFN does not support act='argmax'")
        self.residual = bool(residual)
        self.precision = validate_precision(precision)
        self.fpga_calls, self.host_calls = 0, 0

        h1, self.pad_in, _, _ = device.load_weight(fc1.weight, fc1.bias, precision=self.precision)
        h2, _, _, self.orig_out = device.load_weight(fc2.weight, fc2.bias, precision=self.precision)
        self._ops = [
            (h1, self.act_mode, int(fc1.bias is not None), 0),
            (h2, ACT_LINEAR, int(fc2.bias is not None), int(self.residual)),
        ]
        if device.hw_version == 0:
            device.ping()
        self._graph_id = device.register_graph(self._ops, self.pad_in) if device.hw_version >= 4 else None
        self._pool_epoch = device.pool_epoch

    def extra_repr(self) -> str:
        return f"in={self.in_features}, out={self.out_features}, act={self.act_name!r}, res={self.residual}, prec={self.precision!r}, gid={self._graph_id}"

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        _assert_epoch(self.fpga_device, self._pool_epoch, f"FusedFFN graph_id={self._graph_id}")
        x_2d, orig_shape = _flatten_2d(x, self.in_features)
        self.fpga_calls += 1
        if self._graph_id is not None:
            out_2d = self.fpga_device.exec_reg_graph(self._graph_id, x_2d, self.out_features, self._pool_epoch)
        else:
            out_2d = self.fpga_device.exec_graph(self._ops, x_2d, self.pad_in, self.out_features, self._pool_epoch)
        return _restore_shape(out_2d, orig_shape, x, self.out_features)

    def forward_async(self, x: torch.Tensor) -> FutureTensor:
        return self.fpga_device.submit_async(self.forward, x)


class FusedMLP(nn.Module):
    """Compiles a sequence of Linear + activation layers into one FPGA RPC."""

    def __init__(
        self, layers: list[nn.Linear], device: FpgaDevice, hidden_act: str = "relu", final_act: str | None = None, precision: str = "q8"
    ) -> None:
        super().__init__()
        if not layers:
            raise FpgaConfigError("FusedMLP requires at least one nn.Linear layer")
        for idx in range(len(layers) - 1):
            if layers[idx].out_features != layers[idx + 1].in_features:
                raise FpgaShapeError(f"Layer {idx} out={layers[idx].out_features} != layer {idx + 1} in={layers[idx + 1].in_features}")
        self.fpga_device = device
        self.in_features, self.out_features = int(layers[0].in_features), int(layers[-1].out_features)
        self.num_layers, self.hidden_act, self.final_act = len(layers), hidden_act, final_act
        self.precision = validate_precision(precision)
        h_act, f_act = resolve_act_mode(hidden_act), resolve_act_mode(final_act)
        if h_act == ACT_ARGMAX or f_act == ACT_ARGMAX:
            raise FpgaConfigError("FusedMLP does not support act='argmax'")
        self._ops: list[tuple[int, int, int, int]] = []
        self.pad_in = 0
        for idx, lin in enumerate(layers):
            hid, pad_in, _, _ = device.load_weight(lin.weight, lin.bias, precision=self.precision)
            if idx == 0:
                self.pad_in = pad_in
            self._ops.append((hid, f_act if idx == len(layers) - 1 else h_act, int(lin.bias is not None), 0))
        if device.hw_version == 0:
            device.ping()
        self._graph_id = device.register_graph(self._ops, self.pad_in) if device.hw_version >= 4 else None
        self._pool_epoch = device.pool_epoch

    def extra_repr(self) -> str:
        return f"in={self.in_features}, out={self.out_features}, layers={self.num_layers}, prec={self.precision!r}, gid={self._graph_id}"

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        _assert_epoch(self.fpga_device, self._pool_epoch, f"FusedMLP graph_id={self._graph_id}")
        x_2d, orig_shape = _flatten_2d(x, self.in_features)
        if self._graph_id is not None:
            out_2d = self.fpga_device.exec_reg_graph(self._graph_id, x_2d, self.out_features, self._pool_epoch)
        else:
            out_2d = self.fpga_device.exec_graph(self._ops, x_2d, self.pad_in, self.out_features, self._pool_epoch)
        return _restore_shape(out_2d, orig_shape, x, self.out_features)

    def forward_async(self, x: torch.Tensor) -> FutureTensor:
        return self.fpga_device.submit_async(self.forward, x)


class CompactSubgraph(nn.Module):
    """Resident 16-aligned subgraph with fused LayerNorm, activation, and residual on PYNQ-Z2."""

    def __init__(
        self,
        device: FpgaDevice,
        ops: list[tuple[int, int, int, int]],
        in_features: int,
        out_features: int,
        tx_fp16: bool = False,
        exec_mode: str = "auto",
    ) -> None:
        super().__init__()
        resolve_exec_mode(exec_mode)
        if device.hw_version == 0:
            device.ping()
        if device.hw_version < 5:
            raise FpgaConfigError(f"CompactSubgraph requires tensor_server v5+, got v{device.hw_version}")
        self.fpga_device = device
        self.in_features, self.out_features = int(in_features), int(out_features)
        self.num_ops, self.tx_fp16, self.exec_mode = len(ops), bool(tx_fp16), exec_mode
        self.fpga_calls, self.host_calls = 0, 0
        self._ops = list(ops)
        self._graph_id = device.register_compact_graph(self._ops, self.in_features, self.out_features)
        self._pool_epoch = device.pool_epoch

    @classmethod
    def from_sequential(
        cls, seq: nn.Sequential, device: FpgaDevice, residual: bool = False, tx_fp16: bool = False, exec_mode: str = "auto", precision: str = "q8"
    ) -> "CompactSubgraph":
        ops: list[list[int]] = []
        in_f = cur_f = None
        for mod in seq.children():
            if isinstance(mod, (nn.Dropout, nn.Identity)):
                continue
            if isinstance(mod, nn.Linear):
                hid, inf, outf = device.load_compact_weight(mod.weight, mod.bias, precision=precision)
                in_f, cur_f = (inf if in_f is None else in_f), outf
                ops.append([COP_LINEAR, hid, ACT_LINEAR, CFLAG_APPLY_BIAS if mod.bias is not None else 0])
            elif isinstance(mod, nn.LayerNorm):
                if len(mod.normalized_shape) != 1:
                    raise FpgaConfigError("CompactSubgraph only supports 1D LayerNorm")
                dim = int(mod.normalized_shape[0])
                has_aff = mod.weight is not None and mod.bias is not None
                hid = device.load_layernorm(dim, float(mod.eps), mod.weight if has_aff else None, mod.bias if has_aff else None)
                in_f, cur_f = (dim if in_f is None else in_f), dim
                ops.append([COP_LAYERNORM, hid, ACT_LINEAR, CFLAG_APPLY_BIAS if has_aff else 0])
            elif isinstance(mod, (nn.SiLU, nn.GELU, nn.ReLU)):
                if not ops or ops[-1][2] != ACT_LINEAR:
                    raise FpgaConfigError(f"Cannot fuse {type(mod).__name__} without preceding op")
                ops[-1][2] = ACT_SILU if isinstance(mod, nn.SiLU) else (ACT_GELU if isinstance(mod, nn.GELU) else ACT_RELU)
            else:
                raise FpgaConfigError(f"Unsupported layer in CompactSubgraph: {type(mod).__name__}")
        if not ops or in_f is None or cur_f is None:
            raise FpgaConfigError("CompactSubgraph.from_sequential requires at least one layer")
        if residual:
            if in_f != cur_f:
                raise FpgaShapeError(f"Residual requires in_features={in_f} == out_features={cur_f}")
            ops[0][3] |= CFLAG_SAVE_RESIDUAL
            ops[-1][3] |= CFLAG_ADD_SAVED_RESIDUAL
        return cls(device, [tuple(o) for o in ops], in_f, cur_f, tx_fp16=tx_fp16, exec_mode=exec_mode)

    @classmethod
    def _from_ln_ffn(
        cls, ln: nn.LayerNorm, fc1: nn.Linear, fc2: nn.Linear, device: FpgaDevice,
        pre_ln: bool, act: str, residual: bool, tx_fp16: bool, exec_mode: str, precision: str,
    ) -> "CompactSubgraph":
        act_mode = resolve_act_mode(act)
        if act_mode == ACT_ARGMAX:
            raise FpgaConfigError("CompactSubgraph does not support act='argmax'")
        if residual and fc1.in_features != fc2.out_features:
            raise FpgaShapeError("LN-FFN residual requires fc1.in_features == fc2.out_features")
        dim = int(ln.normalized_shape[0])
        has_aff = ln.weight is not None and ln.bias is not None
        h_ln = device.load_layernorm(dim, float(ln.eps), ln.weight if has_aff else None, ln.bias if has_aff else None)
        h1, in_f, _ = device.load_compact_weight(fc1.weight, fc1.bias, precision=precision)
        h2, _, out_f = device.load_compact_weight(fc2.weight, fc2.bias, precision=precision)
        b_ln = CFLAG_APPLY_BIAS if has_aff else 0
        b1 = CFLAG_APPLY_BIAS if fc1.bias is not None else 0
        b2 = CFLAG_APPLY_BIAS if fc2.bias is not None else 0
        if pre_ln:
            ops = [
                (COP_LAYERNORM, h_ln, ACT_LINEAR, b_ln | (CFLAG_SAVE_RESIDUAL if residual else 0)),
                (COP_LINEAR, h1, act_mode, b1),
                (COP_LINEAR, h2, ACT_LINEAR, b2 | (CFLAG_ADD_SAVED_RESIDUAL if residual else 0)),
            ]
        else:
            ops = [
                (COP_LINEAR, h1, act_mode, b1 | (CFLAG_SAVE_RESIDUAL if residual else 0)),
                (COP_LINEAR, h2, ACT_LINEAR, b2 | (CFLAG_ADD_SAVED_RESIDUAL if residual else 0)),
                (COP_LAYERNORM, h_ln, ACT_LINEAR, b_ln),
            ]
        return cls(device, ops, in_f, out_f, tx_fp16=tx_fp16, exec_mode=exec_mode)

    @classmethod
    def from_pre_ln_ffn(
        cls, ln: nn.LayerNorm, fc1: nn.Linear, fc2: nn.Linear, device: FpgaDevice,
        act: str = "silu", residual: bool = True, tx_fp16: bool = False, exec_mode: str = "auto", precision: str = "q8",
    ) -> "CompactSubgraph":
        return cls._from_ln_ffn(ln, fc1, fc2, device, True, act, residual, tx_fp16, exec_mode, precision)

    @classmethod
    def from_post_ln_ffn(
        cls, fc1: nn.Linear, fc2: nn.Linear, ln: nn.LayerNorm, device: FpgaDevice,
        act: str = "silu", residual: bool = True, tx_fp16: bool = False, exec_mode: str = "auto", precision: str = "q8",
    ) -> "CompactSubgraph":
        return cls._from_ln_ffn(ln, fc1, fc2, device, False, act, residual, tx_fp16, exec_mode, precision)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        _assert_epoch(self.fpga_device, self._pool_epoch, f"CompactSubgraph graph_id={self._graph_id}")
        x_2d, orig_shape = _flatten_2d(x, self.in_features)
        self.fpga_calls += 1
        out_2d = self.fpga_device.exec_compact_graph(self._graph_id, x_2d, self._pool_epoch, self.tx_fp16, self.exec_mode)
        return _restore_shape(out_2d, orig_shape, x, self.out_features)

    def forward_async(self, x: torch.Tensor) -> FutureTensor:
        return self.fpga_device.submit_async(self.forward, x)


class FpgaLayerNorm(nn.Module):
    """Drop-in 1D LayerNorm (+ optional fused act) backed by CompactSubgraph."""

    def __init__(self, subgraph: CompactSubgraph, eps: float = 1e-5) -> None:
        super().__init__()
        self.subgraph = subgraph
        self.normalized_shape = (subgraph.in_features,)
        self.eps = float(eps)

    @classmethod
    def from_layernorm(
        cls, ln: nn.LayerNorm, device: FpgaDevice, act: str | None = None, tx_fp16: bool = False, exec_mode: str = "auto"
    ) -> "FpgaLayerNorm":
        if len(ln.normalized_shape) != 1:
            raise FpgaConfigError("FpgaLayerNorm only supports 1D normalized_shape")
        act_mode = resolve_act_mode(act)
        if act_mode == ACT_ARGMAX:
            raise FpgaConfigError("FpgaLayerNorm does not support act='argmax'")
        dim = int(ln.normalized_shape[0])
        has_aff = ln.weight is not None and ln.bias is not None
        hid = device.load_layernorm(dim, float(ln.eps), ln.weight if has_aff else None, ln.bias if has_aff else None)
        ops = [(COP_LAYERNORM, hid, act_mode, CFLAG_APPLY_BIAS if has_aff else 0)]
        return cls(CompactSubgraph(device, ops, dim, dim, tx_fp16=tx_fp16, exec_mode=exec_mode), eps=float(ln.eps))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.subgraph(x)


class FpgaConv2d(nn.Module):
    """Drop-in dense Conv2d (+ folded BatchNorm & fused activation) executed on PYNQ-Z2."""

    def __init__(
        self, in_channels: int, out_channels: int, kernel_size: tuple[int, int], stride: tuple[int, int],
        padding: tuple[int, int], device: FpgaDevice, w_2d: torch.Tensor, b_1d: torch.Tensor | None = None,
        act: str | None = None, precision: str = "w4",
    ) -> None:
        super().__init__()
        self.in_channels, self.out_channels = int(in_channels), int(out_channels)
        self.kernel_size = (int(kernel_size[0]), int(kernel_size[1]))
        self.stride = (int(stride[0]), int(stride[1]))
        self.padding = (int(padding[0]), int(padding[1]))
        self.in_features = self.in_channels * self.kernel_size[0] * self.kernel_size[1]
        self.fpga_device = device
        self.act_mode = resolve_act_mode(act)
        self.precision = validate_precision(precision)
        self._has_bias = b_1d is not None
        self.handle_id, self.pad_in, self.pad_out, self.orig_out = device.load_weight(w_2d, b_1d, precision=self.precision)
        self._pool_epoch = device.pool_epoch
        self.fpga_calls, self.host_calls = 0, 0

    @classmethod
    def from_conv2d(
        cls, conv: nn.Conv2d, device: FpgaDevice, bn: nn.Module | None = None, act: str | None = None, precision: str = "w4"
    ) -> "FpgaConv2d":
        if conv.groups != 1 or conv.dilation != (1, 1):
            raise FpgaConfigError(f"FpgaConv2d requires groups=1, dilation=1; got groups={conv.groups}")
        kh, kw = int(conv.kernel_size[0]), int(conv.kernel_size[1])
        w_2d = conv.weight.detach().to("cpu", torch.float32).reshape(conv.out_channels, -1).clone()
        b_1d = conv.bias.detach().to("cpu", torch.float32).clone() if conv.bias is not None else None
        if bn is not None and hasattr(bn, "running_mean") and hasattr(bn, "running_var"):
            rm = bn.running_mean.detach().to("cpu", torch.float32)
            rv = bn.running_var.detach().to("cpu", torch.float32)
            gw = bn.weight.detach().to("cpu", torch.float32) if getattr(bn, "weight", None) is not None else torch.ones_like(rm)
            gb = bn.bias.detach().to("cpu", torch.float32) if getattr(bn, "bias", None) is not None else torch.zeros_like(rm)
            scale = gw / torch.sqrt(rv + float(getattr(bn, "eps", 1e-5)))
            w_2d = w_2d * scale[:, None]
            b_1d = ((b_1d if b_1d is not None else torch.zeros_like(rm)) - rm) * scale + gb
        return cls(conv.in_channels, conv.out_channels, (kh, kw), conv.stride, conv.padding, device, w_2d, b_1d, act, precision)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        _assert_epoch(self.fpga_device, self._pool_epoch, f"FpgaConv2d handle={self.handle_id}")
        bsz, _, h, w = x.shape
        kh, kw, sh, sw, ph, pw = *self.kernel_size, *self.stride, *self.padding
        out_h, out_w = (h + 2 * ph - kh) // sh + 1, (w + 2 * pw - kw) // sw + 1
        if (kh, kw, sh, sw, ph, pw) == (1, 1, 1, 1, 0, 0):
            x_2d = x.permute(0, 2, 3, 1).contiguous().reshape(-1, self.in_channels)
        else:
            x_2d = torch.nn.functional.unfold(x, (kh, kw), padding=(ph, pw), stride=(sh, sw)).transpose(1, 2).contiguous().reshape(-1, self.in_features)
        self.fpga_calls += 1
        y_2d = self.fpga_device.exec_linear(self.handle_id, x_2d, self.pad_in, self.out_channels, self.act_mode, self._has_bias, self._pool_epoch)
        return y_2d.to(device=x.device, dtype=x.dtype).reshape(bsz, out_h, out_w, self.out_channels).permute(0, 3, 1, 2).contiguous()
