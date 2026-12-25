"""PyTorch nn.Module drop-in layers backed by PYNQ-Z2 v4 dual-precision GEMM IP."""

from __future__ import annotations

import warnings

import torch
import torch.nn as nn

from .autograd import FpgaLinearAutograd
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
from .exceptions import (
    FpgaConfigError,
    FpgaConnectionError,
    FpgaError,
    FpgaInvalidHandleError,
    FpgaShapeError,
)


def _to_device_async(t: torch.Tensor, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    if device.type == "cuda" and t.device.type == "cpu":
        return t.pin_memory().to(device=device, dtype=dtype, non_blocking=True)
    return t.to(device=device, dtype=dtype)


def _clone_linear_fallback(
    lin: nn.Linear, fallback_device: str | torch.device | None = "cpu"
) -> nn.Linear:
    dev = torch.device("cpu") if fallback_device is None else torch.device(fallback_device)
    dt = torch.float32 if dev.type == "cpu" else lin.weight.dtype
    fb = nn.Linear(int(lin.in_features), int(lin.out_features), bias=(lin.bias is not None), device=dev, dtype=dt)
    with torch.no_grad():
        fb.weight.copy_(lin.weight.detach().to(device=dev, dtype=dt))
        if lin.bias is not None and fb.bias is not None:
            fb.bias.copy_(lin.bias.detach().to(device=dev, dtype=dt))
    for p in fb.parameters():
        p.requires_grad_(False)
    return fb.eval()


def _run_module_cross_device(mod: nn.Module, x: torch.Tensor) -> torch.Tensor:
    first_p = next(mod.parameters(), None)
    if first_p is None:
        return mod(x)
    t_dev, t_dt = first_p.device, first_p.dtype
    if x.device == t_dev and x.dtype == t_dt:
        return mod(x)
    out = mod(x.detach().to(device=t_dev, dtype=t_dt))
    return _to_device_async(out, x.device, x.dtype)


class FpgaLinear(nn.Module):
    """Drop-in replacement for nn.Linear executing forward on PYNQ-Z2 v4 GEMM."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = True,
        device: FpgaDevice | None = None,
        act: str | None = None,
        trainable: bool = False,
        init_weight: torch.Tensor | None = None,
        init_bias: torch.Tensor | None = None,
        precision: str = "q8",
    ) -> None:
        super().__init__()
        if device is None:
            raise FpgaConfigError("FpgaDevice must be provided to FpgaLinear")
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.fpga_device = device
        self.act_name = "linear" if act is None else str(act)
        self.act_mode = resolve_act_mode(act)
        self.trainable = bool(trainable)
        self.precision = validate_precision(precision)
        if self.trainable and self.act_mode == ACT_ARGMAX:
            raise FpgaConfigError("trainable=True cannot be combined with act='argmax'")

        if init_weight is not None:
            w_data = init_weight.detach().to(device="cpu", dtype=torch.float32).clone()
        else:
            w_data = torch.empty(self.out_features, self.in_features, dtype=torch.float32)
            nn.init.kaiming_uniform_(w_data, a=5**0.5)

        b_data = None
        if bias:
            if init_bias is not None:
                b_data = init_bias.detach().to(device="cpu", dtype=torch.float32).clone()
            else:
                b_data = torch.zeros(self.out_features, dtype=torch.float32)

        if trainable:
            self.weight = nn.Parameter(w_data)
            self.bias = nn.Parameter(b_data) if b_data is not None else None
        else:
            self.register_buffer("weight", None, persistent=False)
            self.register_buffer("bias", None, persistent=False)
        self._has_bias = bias

        hid, pad_in, pad_out, orig_out = self.fpga_device.load_weight(w_data, b_data, precision=self.precision)
        self.handle_id = hid
        self.pad_in = pad_in
        self.pad_out = pad_out
        self.orig_out = orig_out
        self._pool_epoch = self.fpga_device.pool_epoch

    def extra_repr(self) -> str:
        return (
            f"in_features={self.in_features}, out_features={self.out_features}, "
            f"bias={self._has_bias}, precision={self.precision!r}, act={self.act_name!r}, "
            f"trainable={self.trainable}, handle_id={self.handle_id}"
        )

    @classmethod
    def from_linear(
        cls,
        lin: nn.Linear,
        device: FpgaDevice,
        act: str | None = None,
        trainable: bool = False,
        precision: str = "q8",
    ) -> "FpgaLinear":
        return cls(
            in_features=lin.in_features,
            out_features=lin.out_features,
            bias=(lin.bias is not None),
            device=device,
            act=act,
            trainable=trainable,
            init_weight=lin.weight,
            init_bias=lin.bias,
            precision=precision,
        )

    def sync_weights(self) -> None:
        """Re-quantize updated Parameter weights back to the same FPGA CMA handle."""
        if not self.trainable:
            return
        if self._pool_epoch != self.fpga_device.pool_epoch:
            raise FpgaInvalidHandleError(
                f"FpgaLinear handle={self.handle_id} invalidated by reset_pool()"
            )
        self.fpga_device.load_weight(
            self.weight, self.bias, handle_id=self.handle_id, precision=self.precision
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim < 1 or x.shape[-1] != self.in_features:
            raise FpgaShapeError(
                f"Expected last dim {self.in_features}, got shape {tuple(x.shape)}"
            )
        if self._pool_epoch != self.fpga_device.pool_epoch:
            raise FpgaInvalidHandleError(
                f"FpgaLinear handle={self.handle_id} invalidated by reset_pool()"
            )
        if self.trainable and torch.is_grad_enabled() and (
            x.requires_grad or self.weight.requires_grad
        ):
            return FpgaLinearAutograd.apply(
                x,
                self.weight,
                self.bias,
                self.fpga_device,
                self.handle_id,
                self.pad_in,
                self.out_features,
                self.act_mode,
                self._pool_epoch,
            )

        orig_shape = x.shape
        x_2d = x.unsqueeze(0) if x.ndim == 1 else x.reshape(-1, orig_shape[-1])
        out_2d = self.fpga_device.exec_linear(
            handle_id=self.handle_id,
            x_2d=x_2d,
            pad_in=self.pad_in,
            out_f=self.out_features,
            act_mode=self.act_mode,
            apply_bias=self._has_bias,
            expected_epoch=self._pool_epoch,
        )
        if self.act_mode == ACT_ARGMAX:
            out_idx = out_2d.to(device=x.device)
            if len(orig_shape) == 1:
                return out_idx.squeeze(0)
            if len(orig_shape) > 2:
                return out_idx.reshape(*orig_shape[:-1])
            return out_idx
        out = out_2d.to(device=x.device, dtype=x.dtype)
        if len(orig_shape) == 1:
            return out.squeeze(0)
        if len(orig_shape) > 2:
            return out.reshape(*orig_shape[:-1], self.out_features)
        return out

    def forward_async(self, x: torch.Tensor) -> FutureTensor:
        return self.fpga_device.submit_async(self.forward, x)


Q8Linear = FpgaLinear


class FusedFFN(nn.Module):
    """Fuses fc1 -> act(GELU/SiLU/ReLU) -> fc2 (+ optional residual) into ONE board RPC.

    When fpga_max_batch is set, batches with rows <= fpga_max_batch execute on PYNQ-Z2 v3
    while larger batches fall back to the original host/GPU fc1 -> act -> fc2 layers.
    """

    def __init__(
        self,
        fc1: nn.Linear,
        fc2: nn.Linear,
        device: FpgaDevice,
        act: str = "gelu",
        residual: bool = False,
        fpga_max_batch: int | None = None,
        precision: str = "q8",
        fallback_device: str | torch.device | None = "cpu",
        fallback_on_error: bool = False,
    ) -> None:
        super().__init__()
        self.fpga_device = device
        self.in_features = int(fc1.in_features)
        self.out_features = int(fc2.out_features)
        self.act_name = "linear" if act is None else str(act)
        self.act_mode = resolve_act_mode(act)
        if self.act_mode == ACT_ARGMAX:
            raise FpgaConfigError("FusedFFN does not support act='argmax'")
        self.residual = residual
        self.fc1_bias = fc1.bias is not None
        self.fc2_bias = fc2.bias is not None
        self.fpga_max_batch = fpga_max_batch
        self.precision = validate_precision(precision)
        self.fallback_on_error = bool(fallback_on_error)
        self.fpga_calls = 0
        self.host_calls = 0
        self.tripped = False
        self.fallback_errors = 0

        h1, pad_in1, _, _ = device.load_weight(fc1.weight, fc1.bias, precision=self.precision)
        h2, _, _, orig_out2 = device.load_weight(fc2.weight, fc2.bias, precision=self.precision)
        self.pad_in = pad_in1
        self.orig_out = orig_out2
        self._ops = [
            (h1, self.act_mode, 1 if self.fc1_bias else 0, 0),
            (h2, ACT_LINEAR, 1 if self.fc2_bias else 0, 1 if self.residual else 0),
        ]
        if device.hw_version == 0:
            device.ping()
        self._graph_id: int | None = (
            device.register_graph(self._ops, self.pad_in) if device.hw_version >= 4 else None
        )
        self._pool_epoch = device.pool_epoch
        # Store CPU fallback layers in a plain tuple so nn.Module.parameters()
        # and model.cuda() never pull fallback weights back into GPU VRAM.
        if fpga_max_batch is not None or self.fallback_on_error:
            self._host_fb: tuple[nn.Linear, nn.Linear] | None = (
                _clone_linear_fallback(fc1, fallback_device),
                _clone_linear_fallback(fc2, fallback_device),
            )
        else:
            self._host_fb = None

    def extra_repr(self) -> str:
        return (
            f"in_features={self.in_features}, out_features={self.out_features}, "
            f"act={self.act_name!r}, residual={self.residual}, precision={self.precision!r}, "
            f"graph_id={self._graph_id}, fpga_max_batch={self.fpga_max_batch}"
        )

    def _run_host_act(self, h: torch.Tensor) -> torch.Tensor:
        if self.act_name == "gelu":
            return torch.nn.functional.gelu(h)
        if self.act_name == "silu":
            return torch.nn.functional.silu(h)
        if self.act_name == "relu":
            return torch.nn.functional.relu(h)
        return h

    def reset_circuit_breaker(self) -> None:
        self.tripped = False

    def _run_host_fallback(self, x: torch.Tensor) -> torch.Tensor:
        assert self._host_fb is not None
        fc1, fc2 = self._host_fb
        fb_dev = fc1.weight.device
        fb_dt = fc1.weight.dtype
        x_in = x if (x.device == fb_dev and x.dtype == fb_dt) else x.detach().to(device=fb_dev, dtype=fb_dt)
        with torch.no_grad():
            h = self._run_host_act(fc1(x_in))
            out = fc2(h)
            if self.residual:
                out = out + x_in
        return _to_device_async(out, x.device, x.dtype)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim < 1 or x.shape[-1] != self.in_features:
            raise FpgaShapeError(
                f"Expected last dim {self.in_features}, got shape {tuple(x.shape)}"
            )
        if self.tripped and self._host_fb is not None:
            self.host_calls += 1
            return self._run_host_fallback(x)
        if getattr(self, "yield_when_busy", False) and self._host_fb is not None and self.fpga_device.is_busy:
            self.host_calls += 1
            return self._run_host_fallback(x)
        orig_shape = x.shape
        x_2d = x.unsqueeze(0) if x.ndim == 1 else x.reshape(-1, orig_shape[-1])
        if (
            self.fpga_max_batch is not None
            and self._host_fb is not None
            and x_2d.shape[0] > self.fpga_max_batch
        ):
            self.host_calls += 1
            return self._run_host_fallback(x)

        try:
            if self._pool_epoch != self.fpga_device.pool_epoch:
                raise FpgaInvalidHandleError(
                    f"FusedFFN graph_id={self._graph_id} invalidated by reset_pool()"
                )
            self.fpga_calls += 1
            if self._graph_id is not None:
                out_2d = self.fpga_device.exec_reg_graph(
                    self._graph_id, x_2d, self.out_features, expected_epoch=self._pool_epoch
                )
            else:
                out_2d = self.fpga_device.exec_graph(
                    ops=self._ops,
                    x_2d=x_2d,
                    in_f_pad=self.pad_in,
                    final_out_f=self.out_features,
                    expected_epoch=self._pool_epoch,
                )
        except (FpgaConnectionError, FpgaInvalidHandleError, FpgaError, OSError) as exc:
            if self.fallback_on_error and self._host_fb is not None:
                self.tripped = True
                self.fallback_errors += 1
                self.host_calls += 1
                warnings.warn(
                    f"FusedFFN graph_id={self._graph_id} tripped circuit breaker ({exc}); "
                    "falling back to host",
                    RuntimeWarning,
                    stacklevel=2,
                )
                return self._run_host_fallback(x)
            raise
        out = _to_device_async(out_2d, x.device, x.dtype)
        if len(orig_shape) == 1:
            return out.squeeze(0)
        if len(orig_shape) > 2:
            return out.reshape(*orig_shape[:-1], self.out_features)
        return out

    def forward_async(self, x: torch.Tensor) -> FutureTensor:
        return self.fpga_device.submit_async(self.forward, x)


class FusedMLP(nn.Module):
    """Compiles an arbitrary sequence of Linear + activation layers into ONE board RPC."""

    def __init__(
        self,
        layers: list[nn.Linear],
        device: FpgaDevice,
        hidden_act: str = "relu",
        final_act: str | None = None,
        precision: str = "q8",
    ) -> None:
        super().__init__()
        if not layers:
            raise FpgaConfigError("FusedMLP requires at least one nn.Linear layer")
        for idx in range(len(layers) - 1):
            if layers[idx].out_features != layers[idx + 1].in_features:
                raise FpgaShapeError(
                    f"FusedMLP layer {idx} out_features={layers[idx].out_features} "
                    f"!= layer {idx + 1} in_features={layers[idx + 1].in_features}"
                )
        self.fpga_device = device
        self.in_features = int(layers[0].in_features)
        self.out_features = int(layers[-1].out_features)
        self.num_layers = len(layers)
        self.hidden_act = hidden_act
        self.final_act = final_act
        self.precision = validate_precision(precision)
        h_act = resolve_act_mode(hidden_act)
        f_act = resolve_act_mode(final_act)
        if h_act == ACT_ARGMAX:
            raise FpgaConfigError("FusedMLP hidden_act cannot be 'argmax'")
        if f_act == ACT_ARGMAX:
            raise FpgaConfigError(
                "FusedMLP does not support final_act='argmax'; use FpgaLinear(act='argmax') instead"
            )

        self._ops: list[tuple[int, int, int, int]] = []
        self.pad_in = 0
        for idx, lin in enumerate(layers):
            hid, pad_in, _, _ = device.load_weight(lin.weight, lin.bias, precision=self.precision)
            if idx == 0:
                self.pad_in = pad_in
            is_last = idx == len(layers) - 1
            self._ops.append(
                (hid, f_act if is_last else h_act, 1 if lin.bias is not None else 0, 0)
            )
        if device.hw_version == 0:
            device.ping()
        self._graph_id: int | None = (
            device.register_graph(self._ops, self.pad_in) if device.hw_version >= 4 else None
        )
        self._pool_epoch = device.pool_epoch

    def extra_repr(self) -> str:
        return (
            f"in_features={self.in_features}, out_features={self.out_features}, "
            f"num_layers={self.num_layers}, hidden_act={self.hidden_act!r}, "
            f"final_act={self.final_act!r}, precision={self.precision!r}, graph_id={self._graph_id}"
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim < 1 or x.shape[-1] != self.in_features:
            raise FpgaShapeError(
                f"Expected last dim {self.in_features}, got shape {tuple(x.shape)}"
            )
        if self._pool_epoch != self.fpga_device.pool_epoch:
            raise FpgaInvalidHandleError(
                f"FusedMLP graph_id={self._graph_id} invalidated by reset_pool()"
            )
        orig_shape = x.shape
        x_2d = x.unsqueeze(0) if x.ndim == 1 else x.reshape(-1, orig_shape[-1])
        if self._graph_id is not None:
            out_2d = self.fpga_device.exec_reg_graph(
                self._graph_id, x_2d, self.out_features, expected_epoch=self._pool_epoch
            )
        else:
            out_2d = self.fpga_device.exec_graph(
                ops=self._ops,
                x_2d=x_2d,
                in_f_pad=self.pad_in,
                final_out_f=self.out_features,
                expected_epoch=self._pool_epoch,
            )
        out = out_2d.to(device=x.device, dtype=x.dtype)
        if len(orig_shape) == 1:
            return out.squeeze(0)
        if len(orig_shape) > 2:
            return out.reshape(*orig_shape[:-1], self.out_features)
        return out

    def forward_async(self, x: torch.Tensor) -> FutureTensor:
        return self.fpga_device.submit_async(self.forward, x)


def sync_model_weights(module: nn.Module) -> int:
    """Re-quantize and upload all trainable FpgaLinear layers inside a module."""
    count = 0
    for mod in module.modules():
        if isinstance(mod, FpgaLinear) and mod.trainable:
            mod.sync_weights()
            count += 1
    return count



class CompactSubgraph(nn.Module):
    """Resident 16-aligned Q8_0 subgraph with fused LayerNorm, SiLU/GELU/ReLU, and residual."""

    def __init__(
        self,
        device: FpgaDevice,
        ops: list[tuple[int, int, int, int]],
        in_features: int,
        out_features: int,
        tx_fp16: bool = False,
        exec_mode: str = "auto",
        fpga_max_rows: int | None = None,
        host_fallback: nn.Module | None = None,
        fallback_on_error: bool = True,
    ) -> None:
        super().__init__()
        resolve_exec_mode(exec_mode)
        if device.hw_version == 0:
            device.ping()
        if device.hw_version < 5:
            raise FpgaConfigError(
                f"CompactSubgraph requires tensor_server v5+, got hw_version={device.hw_version}"
            )
        self.fpga_device = device
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.num_ops = len(ops)
        self.tx_fp16 = bool(tx_fp16)
        self.exec_mode = exec_mode
        self.fpga_max_rows = fpga_max_rows
        self._host_fb_box: tuple[nn.Module] | None = (host_fallback,) if host_fallback is not None else None
        self.fallback_on_error = bool(fallback_on_error)
        self.tripped = False
        self.fallback_errors = 0
        self.fpga_calls = 0
        self.host_calls = 0
        self._ops = list(ops)
        self._graph_id = device.register_compact_graph(self._ops, self.in_features, self.out_features)
        self._pool_epoch = device.pool_epoch

    @classmethod
    def from_sequential(
        cls,
        seq: nn.Sequential,
        device: FpgaDevice,
        residual: bool = False,
        tx_fp16: bool = False,
        exec_mode: str = "auto",
        fpga_max_rows: int | None = None,
        host_fallback: nn.Module | None = None,
        fallback_on_error: bool = True,
        precision: str = "q8",
    ) -> "CompactSubgraph":
        ops: list[list[int]] = []
        in_f: int | None = None
        cur_f: int | None = None
        for mod in seq.children():
            if isinstance(mod, (nn.Dropout, nn.Identity)):
                continue
            if isinstance(mod, nn.Linear):
                hid, inf, outf = (
                    device.load_compact_weight(mod.weight, mod.bias, precision=precision)
                    if precision != "q8"
                    else device.load_compact_weight(mod.weight, mod.bias)
                )
                if in_f is None:
                    in_f = inf
                cur_f = outf
                fl = CFLAG_APPLY_BIAS if mod.bias is not None else 0
                ops.append([COP_LINEAR, hid, ACT_LINEAR, fl])
            elif isinstance(mod, nn.LayerNorm):
                dim = int(mod.normalized_shape[0])
                if len(mod.normalized_shape) != 1:
                    raise FpgaConfigError("CompactSubgraph only supports 1D LayerNorm")
                has_aff = mod.weight is not None and mod.bias is not None
                hid = device.load_layernorm(
                    dim, float(mod.eps), mod.weight if has_aff else None, mod.bias if has_aff else None
                )
                if in_f is None:
                    in_f = dim
                cur_f = dim
                ops.append([COP_LAYERNORM, hid, ACT_LINEAR, CFLAG_APPLY_BIAS if has_aff else 0])
            elif isinstance(mod, (nn.SiLU, nn.GELU, nn.ReLU)):
                if not ops or ops[-1][2] != ACT_LINEAR:
                    raise FpgaConfigError(f"Cannot fuse {type(mod).__name__} without preceding op")
                ops[-1][2] = (
                    ACT_SILU if isinstance(mod, nn.SiLU)
                    else (ACT_GELU if isinstance(mod, nn.GELU) else ACT_RELU)
                )
            else:
                raise FpgaConfigError(f"Unsupported layer in CompactSubgraph: {type(mod).__name__}")
        if not ops or in_f is None or cur_f is None:
            raise FpgaConfigError("CompactSubgraph.from_sequential requires at least one layer")
        if residual:
            if in_f != cur_f:
                raise FpgaShapeError(f"Residual requires in_features={in_f} == out_features={cur_f}")
            ops[0][3] |= CFLAG_SAVE_RESIDUAL
            ops[-1][3] |= CFLAG_ADD_SAVED_RESIDUAL
        return cls(
            device, [tuple(o) for o in ops], in_f, cur_f,
            tx_fp16=tx_fp16, exec_mode=exec_mode,
            fpga_max_rows=fpga_max_rows, host_fallback=host_fallback,
            fallback_on_error=fallback_on_error,
        )

    @classmethod
    def from_pre_ln_ffn(
        cls,
        ln: nn.LayerNorm,
        fc1: nn.Linear,
        fc2: nn.Linear,
        device: FpgaDevice,
        act: str = "silu",
        residual: bool = True,
        tx_fp16: bool = False,
        exec_mode: str = "auto",
        fpga_max_rows: int | None = None,
        host_fallback: nn.Module | None = None,
        fallback_on_error: bool = True,
        precision: str = "q8",
    ) -> "CompactSubgraph":
        act_mode = resolve_act_mode(act)
        if act_mode == ACT_ARGMAX:
            raise FpgaConfigError("CompactSubgraph does not support act='argmax'")
        if residual and fc1.in_features != fc2.out_features:
            raise FpgaShapeError("Pre-LN FFN residual requires fc1.in_features == fc2.out_features")
        dim = int(ln.normalized_shape[0])
        has_aff = ln.weight is not None and ln.bias is not None
        h_ln = device.load_layernorm(dim, float(ln.eps), ln.weight if has_aff else None, ln.bias if has_aff else None)
        h1, in_f, _ = (
            device.load_compact_weight(fc1.weight, fc1.bias, precision=precision)
            if precision != "q8"
            else device.load_compact_weight(fc1.weight, fc1.bias)
        )
        h2, _, out_f = (
            device.load_compact_weight(fc2.weight, fc2.bias, precision=precision)
            if precision != "q8"
            else device.load_compact_weight(fc2.weight, fc2.bias)
        )
        f0 = (CFLAG_APPLY_BIAS if has_aff else 0) | (CFLAG_SAVE_RESIDUAL if residual else 0)
        f1 = CFLAG_APPLY_BIAS if fc1.bias is not None else 0
        f2 = (CFLAG_APPLY_BIAS if fc2.bias is not None else 0) | (CFLAG_ADD_SAVED_RESIDUAL if residual else 0)
        ops = [(COP_LAYERNORM, h_ln, ACT_LINEAR, f0), (COP_LINEAR, h1, act_mode, f1), (COP_LINEAR, h2, ACT_LINEAR, f2)]
        return cls(
            device, ops, in_f, out_f,
            tx_fp16=tx_fp16, exec_mode=exec_mode,
            fpga_max_rows=fpga_max_rows, host_fallback=host_fallback,
            fallback_on_error=fallback_on_error,
        )

    @classmethod
    def from_post_ln_ffn(
        cls,
        fc1: nn.Linear,
        fc2: nn.Linear,
        ln: nn.LayerNorm,
        device: FpgaDevice,
        act: str = "silu",
        residual: bool = True,
        tx_fp16: bool = False,
        exec_mode: str = "auto",
        fpga_max_rows: int | None = None,
        host_fallback: nn.Module | None = None,
        fallback_on_error: bool = True,
        precision: str = "q8",
    ) -> "CompactSubgraph":
        act_mode = resolve_act_mode(act)
        if act_mode == ACT_ARGMAX:
            raise FpgaConfigError("CompactSubgraph does not support act='argmax'")
        if residual and fc1.in_features != fc2.out_features:
            raise FpgaShapeError("Post-LN FFN residual requires fc1.in_features == fc2.out_features")
        dim = int(ln.normalized_shape[0])
        has_aff = ln.weight is not None and ln.bias is not None
        h1, in_f, _ = (
            device.load_compact_weight(fc1.weight, fc1.bias, precision=precision)
            if precision != "q8"
            else device.load_compact_weight(fc1.weight, fc1.bias)
        )
        h2, _, out_f = (
            device.load_compact_weight(fc2.weight, fc2.bias, precision=precision)
            if precision != "q8"
            else device.load_compact_weight(fc2.weight, fc2.bias)
        )
        h_ln = device.load_layernorm(dim, float(ln.eps), ln.weight if has_aff else None, ln.bias if has_aff else None)
        f0 = (CFLAG_APPLY_BIAS if fc1.bias is not None else 0) | (CFLAG_SAVE_RESIDUAL if residual else 0)
        f1 = (CFLAG_APPLY_BIAS if fc2.bias is not None else 0) | (CFLAG_ADD_SAVED_RESIDUAL if residual else 0)
        f2 = CFLAG_APPLY_BIAS if has_aff else 0
        ops = [(COP_LINEAR, h1, act_mode, f0), (COP_LINEAR, h2, ACT_LINEAR, f1), (COP_LAYERNORM, h_ln, ACT_LINEAR, f2)]
        return cls(
            device, ops, in_f, out_f,
            tx_fp16=tx_fp16, exec_mode=exec_mode,
            fpga_max_rows=fpga_max_rows, host_fallback=host_fallback,
            fallback_on_error=fallback_on_error,
        )

    def extra_repr(self) -> str:
        return (
            f"in_features={self.in_features}, out_features={self.out_features}, "
            f"num_ops={self.num_ops}, tx_fp16={self.tx_fp16}, "
            f"exec_mode={self.exec_mode!r}, graph_id={self._graph_id}"
        )

    @property
    def _host_fallback(self) -> nn.Module | None:
        return None if self._host_fb_box is None else self._host_fb_box[0]

    def reset_circuit_breaker(self) -> None:
        self.tripped = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim < 1 or x.shape[-1] != self.in_features:
            raise FpgaShapeError(f"Expected last dim {self.in_features}, got shape {tuple(x.shape)}")
        if self.tripped and self._host_fallback is not None:
            self.host_calls += 1
            return _run_module_cross_device(self._host_fallback, x)
        orig_shape = x.shape
        x_2d = x.unsqueeze(0) if x.ndim == 1 else x.reshape(-1, orig_shape[-1])
        if (
            self.fpga_max_rows is not None
            and self._host_fallback is not None
            and x_2d.shape[0] > self.fpga_max_rows
        ):
            self.host_calls += 1
            return _run_module_cross_device(self._host_fallback, x)
        try:
            if self._pool_epoch != self.fpga_device.pool_epoch:
                raise FpgaInvalidHandleError(
                    f"CompactSubgraph graph_id={self._graph_id} invalidated by reset_pool()"
                )
            self.fpga_calls += 1
            out_2d = self.fpga_device.exec_compact_graph(
                self._graph_id,
                x_2d,
                expected_epoch=self._pool_epoch,
                tx_fp16=self.tx_fp16,
                exec_mode=self.exec_mode,
            )
        except (FpgaConnectionError, FpgaInvalidHandleError, FpgaError, OSError) as exc:
            if self.fallback_on_error and self._host_fallback is not None:
                self.tripped = True
                self.fallback_errors += 1
                self.host_calls += 1
                warnings.warn(
                    f"CompactSubgraph graph_id={self._graph_id} tripped circuit breaker ({exc}); "
                    "falling back to host FP32",
                    RuntimeWarning,
                    stacklevel=2,
                )
                return _run_module_cross_device(self._host_fallback, x)
            raise
        out = _to_device_async(out_2d, x.device, x.dtype)
        if len(orig_shape) == 1:
            return out.squeeze(0)
        if len(orig_shape) > 2:
            return out.reshape(*orig_shape[:-1], self.out_features)
        return out

    def forward_async(self, x: torch.Tensor) -> FutureTensor:
        return self.fpga_device.submit_async(self.forward, x)


class FpgaLayerNorm(nn.Module):
    """Drop-in 1D LayerNorm (+ optional fused act) backed by v5 CompactSubgraph."""

    def __init__(self, subgraph: CompactSubgraph, eps: float = 1e-5) -> None:
        super().__init__()
        self.subgraph = subgraph
        self.normalized_shape = (subgraph.in_features,)
        self.eps = float(eps)

    @classmethod
    def from_layernorm(
        cls,
        ln: nn.LayerNorm,
        device: FpgaDevice,
        act: str | None = None,
        fpga_max_rows: int | None = None,
        tx_fp16: bool = False,
        exec_mode: str = "auto",
    ) -> "FpgaLayerNorm":
        if len(ln.normalized_shape) != 1:
            raise FpgaConfigError("FpgaLayerNorm only supports 1D normalized_shape")
        act_mode = resolve_act_mode(act)
        if act_mode == ACT_ARGMAX:
            raise FpgaConfigError("FpgaLayerNorm does not support act='argmax'")
        dim = int(ln.normalized_shape[0])
        has_aff = ln.weight is not None and ln.bias is not None
        hid = device.load_layernorm(
            dim, float(ln.eps), ln.weight if has_aff else None, ln.bias if has_aff else None
        )
        ops = [(COP_LAYERNORM, hid, act_mode, CFLAG_APPLY_BIAS if has_aff else 0)]
        sg = CompactSubgraph(
            device, ops, dim, dim, tx_fp16=tx_fp16, exec_mode=exec_mode,
            fpga_max_rows=fpga_max_rows, host_fallback=ln if fpga_max_rows is not None else None,
        )
        return cls(sg, eps=float(ln.eps))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.subgraph(x)


class FpgaGRU(nn.Module):
    """Multi-layer GRU offloading W_ih (+ optional W_hh) to v5 CompactSubgraph."""

    def __init__(
        self,
        input_size: int,
        hidden_size: int,
        num_layers: int,
        batch_first: bool,
        ih_graphs: list[CompactSubgraph],
        hh_layers: list[nn.Module],
    ) -> None:
        super().__init__()
        self.input_size = int(input_size)
        self.hidden_size = int(hidden_size)
        self.num_layers = int(num_layers)
        self.batch_first = bool(batch_first)
        self.ih_graphs = nn.ModuleList(ih_graphs)
        self.hh_layers = nn.ModuleList(hh_layers)

    @classmethod
    def from_gru(
        cls,
        gru: nn.GRU,
        device: FpgaDevice,
        fpga_max_rows: int | None = None,
        offload_hh: bool = False,
        tx_fp16: bool = False,
        exec_mode: str = "auto",
    ) -> "FpgaGRU":
        if gru.bidirectional:
            raise FpgaConfigError("FpgaGRU does not support bidirectional=True")
        ih_graphs: list[CompactSubgraph] = []
        hh_layers: list[nn.Module] = []
        for lidx in range(gru.num_layers):
            lin_ih = _copy_gru_proj(gru, "ih", lidx)
            ih_graphs.append(
                CompactSubgraph.from_sequential(
                    nn.Sequential(lin_ih), device, tx_fp16=tx_fp16, exec_mode=exec_mode,
                    fpga_max_rows=fpga_max_rows, host_fallback=lin_ih if fpga_max_rows is not None else None,
                )
            )
            lin_hh = _copy_gru_proj(gru, "hh", lidx)
            hh_layers.append(
                CompactSubgraph.from_sequential(
                    nn.Sequential(lin_hh), device, tx_fp16=tx_fp16, exec_mode=exec_mode,
                    fpga_max_rows=fpga_max_rows, host_fallback=lin_hh if fpga_max_rows is not None else None,
                ) if offload_hh else lin_hh
            )
        return cls(gru.input_size, gru.hidden_size, gru.num_layers, gru.batch_first, ih_graphs, hh_layers)

    def forward(self, x: torch.Tensor, hx: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        seq = x.transpose(0, 1) if self.batch_first else x
        t_len, bsz, _ = seq.shape
        if hx is None:
            hx = seq.new_zeros((self.num_layers, bsz, self.hidden_size))
        h_out_list: list[torch.Tensor] = []
        cur_seq = seq
        for lidx in range(self.num_layers):
            gi_all = self.ih_graphs[lidx](cur_seq).to(device=seq.device, dtype=seq.dtype)
            hh_mod = self.hh_layers[lidx]
            h = hx[lidx]
            ys: list[torch.Tensor] = []
            for t in range(t_len):
                gi_r, gi_z, gi_n = gi_all[t].chunk(3, dim=-1)
                gh_r, gh_z, gh_n = hh_mod(h).to(device=seq.device, dtype=seq.dtype).chunk(3, dim=-1)
                r = torch.sigmoid(gi_r + gh_r)
                z = torch.sigmoid(gi_z + gh_z)
                n = torch.tanh(gi_n + r * gh_n)
                h = (1.0 - z) * n + z * h
                ys.append(h)
            cur_seq = torch.stack(ys, dim=0)
            h_out_list.append(h)
        out = cur_seq.transpose(0, 1) if self.batch_first else cur_seq
        return out, torch.stack(h_out_list, dim=0)


def _copy_gru_proj(gru: nn.GRU, kind: str, lidx: int) -> nn.Linear:
    w = getattr(gru, f"weight_{kind}_l{lidx}")
    b = getattr(gru, f"bias_{kind}_l{lidx}", None)
    lin = nn.Linear(int(w.shape[1]), int(w.shape[0]), bias=b is not None)
    with torch.no_grad():
        lin.weight.copy_(w.detach().cpu())
        if b is not None:
            lin.bias.copy_(b.detach().cpu())
    return lin



class FpgaConv2d(nn.Module):
    """Drop-in dense Conv2d (+ optional folded BatchNorm & on-chip act) executed on PYNQ-Z2 GEMM."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: tuple[int, int],
        stride: tuple[int, int],
        padding: tuple[int, int],
        device: FpgaDevice,
        w_2d: torch.Tensor,
        b_1d: torch.Tensor | None = None,
        act: str | None = None,
        precision: str = "w4",
    ) -> None:
        super().__init__()
        self.in_channels = int(in_channels)
        self.out_channels = int(out_channels)
        self.kernel_size = (int(kernel_size[0]), int(kernel_size[1]))
        self.stride = (int(stride[0]), int(stride[1]))
        self.padding = (int(padding[0]), int(padding[1]))
        self.in_features = self.in_channels * self.kernel_size[0] * self.kernel_size[1]
        self.fpga_device = device
        self.act_name = "linear" if act is None else str(act)
        self.act_mode = resolve_act_mode(act)
        self.precision = validate_precision(precision)
        self._has_bias = b_1d is not None
        hid, pad_in, pad_out, orig_out = device.load_weight(w_2d, b_1d, precision=self.precision)
        self.handle_id, self.pad_in, self.pad_out, self.orig_out = hid, pad_in, pad_out, orig_out
        self._pool_epoch = device.pool_epoch
        self.fpga_calls = 0
        self.host_calls = 0
        self.yield_when_busy = False
        self._cpu_w: torch.Tensor | None = w_2d.detach().to(device="cpu", dtype=torch.float32).contiguous()
        self._cpu_b: torch.Tensor | None = b_1d.detach().to(device="cpu", dtype=torch.float32).contiguous() if b_1d is not None else None

    @classmethod
    def from_conv2d(
        cls,
        conv: nn.Conv2d,
        device: FpgaDevice,
        bn: nn.Module | None = None,
        act: str | None = None,
        precision: str = "w4",
    ) -> "FpgaConv2d":
        if conv.groups != 1 or conv.dilation != (1, 1):
            raise FpgaConfigError(f"FpgaConv2d requires groups=1, dilation=1; got groups={conv.groups}")
        kh, kw = int(conv.kernel_size[0]), int(conv.kernel_size[1])
        w_2d = conv.weight.detach().to(device="cpu", dtype=torch.float32).reshape(conv.out_channels, -1).clone()
        b_1d = conv.bias.detach().to(device="cpu", dtype=torch.float32).clone() if conv.bias is not None else None
        if bn is not None and hasattr(bn, "running_mean") and hasattr(bn, "running_var"):
            eps = float(getattr(bn, "eps", 1e-5))
            rm = bn.running_mean.detach().to(device="cpu", dtype=torch.float32)
            rv = bn.running_var.detach().to(device="cpu", dtype=torch.float32)
            gw = bn.weight.detach().to(device="cpu", dtype=torch.float32) if getattr(bn, "weight", None) is not None else torch.ones_like(rm)
            gb = bn.bias.detach().to(device="cpu", dtype=torch.float32) if getattr(bn, "bias", None) is not None else torch.zeros_like(rm)
            scale = gw / torch.sqrt(rv + eps)
            w_2d = w_2d * scale[:, None]
            base_b = b_1d if b_1d is not None else torch.zeros_like(rm)
            b_1d = (base_b - rm) * scale + gb
        return cls(
            conv.in_channels, conv.out_channels, (kh, kw), conv.stride, conv.padding,
            device=device, w_2d=w_2d, b_1d=b_1d, act=act, precision=precision,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self._pool_epoch != self.fpga_device.pool_epoch:
            raise FpgaInvalidHandleError(f"FpgaConv2d handle={self.handle_id} invalidated by reset_pool()")
        bsz, _, h, w = x.shape
        kh, kw = self.kernel_size
        sh, sw = self.stride
        ph, pw = self.padding
        out_h = (h + 2 * ph - kh) // sh + 1
        out_w = (w + 2 * pw - kw) // sw + 1
        if kh == 1 and kw == 1 and sh == 1 and sw == 1 and ph == 0 and pw == 0:
            x_2d = x.permute(0, 2, 3, 1).contiguous().reshape(-1, self.in_channels)
        else:
            cols = torch.nn.functional.unfold(x, kernel_size=(kh, kw), padding=(ph, pw), stride=(sh, sw))
            x_2d = cols.transpose(1, 2).contiguous().reshape(-1, self.in_features)
        if self.yield_when_busy and self._cpu_w is not None and self.fpga_device.is_busy:
            self.host_calls += 1
            y_2d = torch.nn.functional.linear(x_2d.float(), self._cpu_w, self._cpu_b)
            if self.act_mode == ACT_RELU:
                y_2d = torch.relu(y_2d)
            elif self.act_mode == ACT_GELU:
                y_2d = torch.nn.functional.gelu(y_2d)
            elif self.act_mode == ACT_SILU:
                y_2d = torch.nn.functional.silu(y_2d)
            return y_2d.to(device=x.device, dtype=x.dtype).reshape(bsz, out_h, out_w, self.out_channels).permute(0, 3, 1, 2).contiguous()
        self.fpga_calls += 1
        y_2d = self.fpga_device.exec_linear(
            handle_id=self.handle_id, x_2d=x_2d, pad_in=self.pad_in, out_f=self.out_channels,
            act_mode=self.act_mode, apply_bias=self._has_bias, expected_epoch=self._pool_epoch,
        )
        return y_2d.to(device=x.device, dtype=x.dtype).reshape(bsz, out_h, out_w, self.out_channels).permute(0, 3, 1, 2).contiguous()
