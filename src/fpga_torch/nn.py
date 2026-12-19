"""PyTorch nn.Module drop-in layers backed by PYNQ-Z2 v3 B=4 Q8_0 GEMM IP."""

from __future__ import annotations

import torch
import torch.nn as nn

from .autograd import FpgaLinearAutograd
from .client import ACT_LINEAR, ACT_MAP, FpgaDevice, FutureTensor


class Q8Linear(nn.Module):
    """Drop-in replacement for nn.Linear executing forward on PYNQ-Z2 v3 B=4 GEMM."""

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
            raise ValueError("FpgaDevice must be provided to Q8Linear")
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.fpga_device = device
        self.act_mode = ACT_MAP[act]
        self.trainable = trainable
        self.precision = precision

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

    @classmethod
    def from_linear(
        cls,
        lin: nn.Linear,
        device: FpgaDevice,
        act: str | None = None,
        trainable: bool = False,
        precision: str = "q8",
    ) -> "Q8Linear":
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
        self.fpga_device.load_weight(self.weight, self.bias, handle_id=self.handle_id, precision=self.precision)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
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
            )

        orig_shape = x.shape
        x_2d = x.reshape(-1, orig_shape[-1])
        out_2d = self.fpga_device.exec_linear(
            handle_id=self.handle_id,
            x_2d=x_2d,
            pad_in=self.pad_in,
            out_f=self.out_features,
            act_mode=self.act_mode,
            apply_bias=self._has_bias,
        )
        out = out_2d.to(device=x.device, dtype=x.dtype)
        if len(orig_shape) > 2:
            out = out.reshape(*orig_shape[:-1], self.out_features)
        return out

    def forward_async(self, x: torch.Tensor) -> FutureTensor:
        return self.fpga_device.submit_async(self.forward, x)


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
    ) -> None:
        super().__init__()
        self.fpga_device = device
        self.in_features = int(fc1.in_features)
        self.out_features = int(fc2.out_features)
        self.act_name = act
        self.act_mode = ACT_MAP[act]
        self.residual = residual
        self.fc1_bias = fc1.bias is not None
        self.fc2_bias = fc2.bias is not None
        self.fpga_max_batch = fpga_max_batch
        self.precision = precision
        self.fpga_calls = 0
        self.host_calls = 0

        h1, pad_in1, _, _ = device.load_weight(fc1.weight, fc1.bias, precision=precision)
        h2, _, _, orig_out2 = device.load_weight(fc2.weight, fc2.bias, precision=precision)
        self.pad_in = pad_in1
        self.orig_out = orig_out2
        self._ops = [
            (h1, self.act_mode, 1 if self.fc1_bias else 0, 0),
            (h2, ACT_LINEAR, 1 if self.fc2_bias else 0, 1 if self.residual else 0),
        ]
        if device._hw_version == 0:
            device.ping()
        self._graph_id: int | None = (
            device.register_graph(self._ops, self.pad_in) if device._hw_version >= 4 else None
        )
        if fpga_max_batch is not None:
            self._host_fc1: nn.Linear | None = fc1
            self._host_fc2: nn.Linear | None = fc2
        else:
            self._host_fc1 = None
            self._host_fc2 = None

    def _run_host_act(self, h: torch.Tensor) -> torch.Tensor:
        if self.act_name == "gelu":
            return torch.nn.functional.gelu(h)
        if self.act_name == "silu":
            return torch.nn.functional.silu(h)
        if self.act_name == "relu":
            return torch.nn.functional.relu(h)
        return h

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_shape = x.shape
        x_2d = x.reshape(-1, orig_shape[-1])
        if (
            self.fpga_max_batch is not None
            and self._host_fc1 is not None
            and self._host_fc2 is not None
            and x_2d.shape[0] > self.fpga_max_batch
        ):
            self.host_calls += 1
            h = self._run_host_act(self._host_fc1(x))
            out = self._host_fc2(h)
            if self.residual:
                out = out + x
            return out

        self.fpga_calls += 1
        if self._graph_id is not None:
            out_2d = self.fpga_device.exec_reg_graph(self._graph_id, x_2d, self.out_features)
        else:
            out_2d = self.fpga_device.exec_graph(
                ops=self._ops,
                x_2d=x_2d,
                in_f_pad=self.pad_in,
                final_out_f=self.out_features,
            )
        out = out_2d.to(device=x.device, dtype=x.dtype)
        if len(orig_shape) > 2:
            out = out.reshape(*orig_shape[:-1], self.out_features)
        return out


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
            raise ValueError("FusedMLP requires at least one nn.Linear layer")
        self.fpga_device = device
        self.in_features = int(layers[0].in_features)
        self.out_features = int(layers[-1].out_features)
        self.precision = precision
        h_act = ACT_MAP[hidden_act]
        f_act = ACT_MAP[final_act]

        self._ops: list[tuple[int, int, int, int]] = []
        self.pad_in = 0
        for idx, lin in enumerate(layers):
            hid, pad_in, _, _ = device.load_weight(lin.weight, lin.bias, precision=precision)
            if idx == 0:
                self.pad_in = pad_in
            is_last = idx == len(layers) - 1
            self._ops.append(
                (hid, f_act if is_last else h_act, 1 if lin.bias is not None else 0, 0)
            )
        if device._hw_version == 0:
            device.ping()
        self._graph_id: int | None = (
            device.register_graph(self._ops, self.pad_in) if device._hw_version >= 4 else None
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_shape = x.shape
        x_2d = x.reshape(-1, orig_shape[-1])
        if self._graph_id is not None:
            out_2d = self.fpga_device.exec_reg_graph(self._graph_id, x_2d, self.out_features)
        else:
            out_2d = self.fpga_device.exec_graph(
                ops=self._ops,
                x_2d=x_2d,
                in_f_pad=self.pad_in,
                final_out_f=self.out_features,
            )
        out = out_2d.to(device=x.device, dtype=x.dtype)
        if len(orig_shape) > 2:
            out = out.reshape(*orig_shape[:-1], self.out_features)
        return out
