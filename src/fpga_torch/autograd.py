"""Custom autograd Function bridging FPGA Q8_0 forward with exact PyTorch backward."""

from __future__ import annotations

import torch


class FpgaLinearAutograd(torch.autograd.Function):
    """Forward executes on PYNQ-Z2 v3 B=4 GEMM; backward runs exact gradients on Host."""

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
    ) -> torch.Tensor:
        orig_shape = x.shape
        x_2d = x.reshape(-1, orig_shape[-1])
        out_2d = device.exec_linear(
            handle_id=handle_id,
            x_2d=x_2d,
            pad_in=pad_in,
            out_f=out_f,
            act_mode=act_mode,
            apply_bias=(bias is not None),
        )
        ctx.save_for_backward(x_2d, weight, out_2d if act_mode != 0 else None)
        ctx.has_bias = bias is not None
        ctx.act_mode = act_mode
        ctx.orig_shape = orig_shape
        ctx.out_f = out_f
        ctx.x_dtype = x.dtype
        ctx.x_device = x.device
        out = out_2d.to(device=x.device, dtype=x.dtype)
        if len(orig_shape) > 2:
            out = out.reshape(*orig_shape[:-1], out_f)
        return out

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        x_2d, weight, fwd_out = ctx.saved_tensors
        g_2d = grad_output.reshape(-1, ctx.out_f).to(device=weight.device, dtype=weight.dtype)
        if ctx.act_mode == 1 and fwd_out is not None:
            mask = (fwd_out.to(device=g_2d.device) > 0).to(dtype=g_2d.dtype)
            g_2d = g_2d * mask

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

        return grad_x, grad_w, grad_b, None, None, None, None, None
