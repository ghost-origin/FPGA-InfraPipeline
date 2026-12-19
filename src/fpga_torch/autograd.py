"""Custom autograd Function bridging FPGA forward with exact PyTorch backward."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F

from .client import ACT_ARGMAX, ACT_GELU, ACT_LINEAR, ACT_RELU, ACT_SILU
from .exceptions import FpgaConfigError

_GELU_C = math.sqrt(2.0 / math.pi)
_GELU_K = 0.044715


class FpgaLinearAutograd(torch.autograd.Function):
    """Forward runs linear/ReLU on PYNQ-Z2 v4; backward runs exact host gradients."""

    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        weight: torch.Tensor,
        bias: torch.Tensor | None,
        device,
        handle_id: int,
        pad_in: int,
        out_f: int,
        act_mode: int,
        expected_epoch: int | None = None,
    ) -> torch.Tensor:
        if act_mode == ACT_ARGMAX:
            raise FpgaConfigError(
                "act='argmax' is non-differentiable and cannot be used with autograd."
            )
        if act_mode not in (ACT_LINEAR, ACT_RELU, ACT_GELU, ACT_SILU):
            raise FpgaConfigError(f"Unsupported autograd act_mode={act_mode}")

        orig_shape = x.shape
        x_2d = x.unsqueeze(0) if x.ndim == 1 else x.reshape(-1, orig_shape[-1])
        hw_act = act_mode if act_mode in (ACT_LINEAR, ACT_RELU) else ACT_LINEAR
        hw_out = device.exec_linear(
            handle_id=handle_id,
            x_2d=x_2d,
            pad_in=pad_in,
            out_f=out_f,
            act_mode=hw_act,
            apply_bias=(bias is not None),
            expected_epoch=expected_epoch,
        )

        if act_mode == ACT_LINEAR:
            out_2d = hw_out
            saved_act = None
        elif act_mode == ACT_RELU:
            out_2d = hw_out
            saved_act = hw_out
        elif act_mode == ACT_GELU:
            out_2d = F.gelu(hw_out, approximate="tanh")
            saved_act = hw_out
        else:
            out_2d = F.silu(hw_out)
            saved_act = hw_out

        ctx.save_for_backward(x_2d, weight, saved_act)
        ctx.has_bias = bias is not None
        ctx.act_mode = act_mode
        ctx.orig_shape = orig_shape
        ctx.out_f = out_f
        ctx.x_dtype = x.dtype
        ctx.x_device = x.device
        out = out_2d.to(device=x.device, dtype=x.dtype)
        if len(orig_shape) == 1:
            return out.squeeze(0)
        if len(orig_shape) > 2:
            return out.reshape(*orig_shape[:-1], out_f)
        return out

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        x_2d, weight, saved_act = ctx.saved_tensors
        g_2d = grad_output.reshape(-1, ctx.out_f).to(device=weight.device, dtype=weight.dtype)

        if ctx.act_mode == ACT_RELU and saved_act is not None:
            mask = (saved_act.to(device=g_2d.device) > 0).to(dtype=g_2d.dtype)
            g_2d = g_2d * mask
        elif ctx.act_mode == ACT_GELU and saved_act is not None:
            z = saved_act.to(device=g_2d.device, dtype=g_2d.dtype)
            z2 = z * z
            t = torch.tanh(_GELU_C * (z + _GELU_K * z2 * z))
            dgelu = 0.5 * (1.0 + t) + 0.5 * z * (1.0 - t * t) * _GELU_C * (1.0 + 3.0 * _GELU_K * z2)
            g_2d = g_2d * dgelu
        elif ctx.act_mode == ACT_SILU and saved_act is not None:
            z = saved_act.to(device=g_2d.device, dtype=g_2d.dtype)
            sig = torch.sigmoid(z)
            g_2d = g_2d * (sig * (1.0 + z * (1.0 - sig)))

        grad_x = None
        grad_w = None
        grad_b = None
        if ctx.needs_input_grad[0]:
            gx_2d = g_2d @ weight
            grad_x = gx_2d.to(device=ctx.x_device, dtype=ctx.x_dtype).reshape(ctx.orig_shape)
        if ctx.needs_input_grad[1]:
            grad_w = g_2d.t() @ x_2d.to(device=g_2d.device, dtype=g_2d.dtype)
        if ctx.has_bias and ctx.needs_input_grad[2]:
            grad_b = g_2d.sum(dim=0)

        return grad_x, grad_w, grad_b, None, None, None, None, None, None
