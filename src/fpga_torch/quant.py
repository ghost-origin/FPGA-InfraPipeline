"""Vectorized Host-side Q8_0 group-32 quantization and 4-HP-channel striping."""

from __future__ import annotations

import numpy as np
import torch

Q8_GROUP_SIZE = 32


def pad_dim(dim: int, align: int) -> int:
    return ((int(dim) + align - 1) // align) * align


def q8_row_words(in_f: int) -> tuple[int, int, int]:
    """Return (n_groups, s_words_u64, w_words_u64) for padded input width in_f."""
    if in_f % Q8_GROUP_SIZE != 0:
        raise ValueError(f"in_f={in_f} must be a multiple of {Q8_GROUP_SIZE}")
    n_groups = in_f // Q8_GROUP_SIZE
    s_words = (n_groups + 1) // 2
    w_words = in_f // 8
    return n_groups, s_words, w_words


def pack_weight_q8_4ch(weight: torch.Tensor) -> tuple[bytes, int, int]:
    """Quantize [out_f, in_f] weight tensor into 4-channel contiguous Q8_0 FPGA bytes.

    Auto-pads in_f to multiple of 32 and out_f to multiple of 8.
    Returns (packed_bytes, padded_in_f, padded_out_f).
    """
    if weight.ndim != 2:
        raise ValueError(f"Expected 2D weight matrix, got shape {tuple(weight.shape)}")
    out_f, in_f = int(weight.shape[0]), int(weight.shape[1])
    pad_in = pad_dim(in_f, 32)
    pad_out = pad_dim(out_f, 8)
    if pad_in > 5120:
        raise ValueError(f"padded in_f={pad_in} exceeds FPGA MAX_N=5120")

    w_np = weight.detach().to(device="cpu", dtype=torch.float32).numpy()
    if pad_in != in_f or pad_out != out_f:
        padded = np.zeros((pad_out, pad_in), dtype=np.float32)
        padded[:out_f, :in_f] = w_np
        w_np = padded

    n_groups, s_words, w_words = q8_row_words(pad_in)
    w_grp = w_np.reshape(pad_out, n_groups, Q8_GROUP_SIZE)
    max_abs = np.max(np.abs(w_grp), axis=2)
    scales = np.where(max_abs > 0.0, max_abs / 127.0, 0.0).astype(np.float32)
    inv_scales = np.where(scales > 0.0, 1.0 / np.where(scales > 0.0, scales, 1.0), 0.0).astype(np.float32)
    q = np.clip(np.rint(w_grp * inv_scales[:, :, None]), -127.0, 127.0).astype(np.int8)
    q_bytes = q.reshape(pad_out, pad_in).view(np.uint8)

    # Pad scales to even count (s_words * 2 float32 values = s_words * 8 bytes)
    s_pad_cols = s_words * 2
    if s_pad_cols != n_groups:
        s_padded = np.zeros((pad_out, s_pad_cols), dtype=np.float32)
        s_padded[:, :n_groups] = scales
    else:
        s_padded = np.ascontiguousarray(scales, dtype=np.float32)
    s_bytes = s_padded.view(np.uint8).reshape(pad_out, s_words * 8)

    # Layout is already 4 contiguous row stripes (ch0..ch3), matching FPGA HP0..HP3
    row_packed = np.concatenate([s_bytes, q_bytes], axis=1)
    return np.ascontiguousarray(row_packed).tobytes(), pad_in, pad_out


def pack_input_q8_batch(x: torch.Tensor, pad_in: int) -> bytes:
    """Quantize [B, in_f] activation batch on Host into contiguous Q8_0 FPGA bytes."""
    if x.ndim != 2:
        raise ValueError(f"Expected 2D input batch [B, K], got shape {tuple(x.shape)}")
    batch, in_f = int(x.shape[0]), int(x.shape[1])
    if in_f > pad_in:
        raise ValueError(f"Input width {in_f} exceeds padded weight width {pad_in}")

    x_np = x.detach().to(device="cpu", dtype=torch.float32).contiguous().numpy()
    if pad_in != in_f:
        padded = np.zeros((batch, pad_in), dtype=np.float32)
        padded[:, :in_f] = x_np
        x_np = padded

    n_groups, s_words, _ = q8_row_words(pad_in)
    x_grp = x_np.reshape(batch, n_groups, Q8_GROUP_SIZE)
    max_abs = np.max(np.abs(x_grp), axis=2)
    scales = np.where(max_abs > 0.0, max_abs / 127.0, 0.0).astype(np.float32)
    inv_scales = np.where(scales > 0.0, 1.0 / np.where(scales > 0.0, scales, 1.0), 0.0).astype(np.float32)
    q = np.clip(np.rint(x_grp * inv_scales[:, :, None]), -127.0, 127.0).astype(np.int8)
    q_bytes = q.reshape(batch, pad_in).view(np.uint8)

    s_pad_cols = s_words * 2
    if s_pad_cols != n_groups:
        s_padded = np.zeros((batch, s_pad_cols), dtype=np.float32)
        s_padded[:, :n_groups] = scales
    else:
        s_padded = np.ascontiguousarray(scales, dtype=np.float32)
    s_bytes = s_padded.view(np.uint8).reshape(batch, s_words * 8)

    packed = np.concatenate([s_bytes, q_bytes], axis=1)
    return np.ascontiguousarray(packed).tobytes()
