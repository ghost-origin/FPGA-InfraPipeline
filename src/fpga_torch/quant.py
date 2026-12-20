"""Vectorized Host-side Q8_0 / W4A8 group-32 quantization and 4-HP-channel striping."""

from __future__ import annotations

import threading

import numpy as np
import torch

Q8_GROUP_SIZE = 32
Q8_COMPACT_GROUP_SIZE = 16

_TLS = threading.local()


def _get_buf_cache() -> dict[tuple[int, int], tuple[np.ndarray, ...]]:
    cache = getattr(_TLS, "buf_cache", None)
    if cache is None:
        cache = {}
        _TLS.buf_cache = cache
    return cache


def _copy_tensor_to_cpu_f32(x: torch.Tensor) -> np.ndarray:
    """Copy tensor to contiguous CPU float32 numpy without global CUDA sync."""
    x_det = x.detach()
    if not x_det.is_cuda:
        return x_det.to(dtype=torch.float32).contiguous().numpy()
    shape = tuple(x_det.shape)
    pin_cache = getattr(_TLS, "pin_d2h_cache", None)
    if pin_cache is None:
        pin_cache = {}
        _TLS.pin_d2h_cache = pin_cache
    buf = pin_cache.get(shape)
    if buf is None:
        buf = torch.empty(shape, dtype=torch.float32, pin_memory=True)
        if len(pin_cache) < 32:
            pin_cache[shape] = buf
    buf.copy_(x_det, non_blocking=True)
    ev = torch.cuda.Event()
    ev.record(torch.cuda.current_stream(x_det.device))
    ev.synchronize()
    return buf.numpy()


def pad_dim(dim: int, align: int) -> int:
    return ((int(dim) + align - 1) // align) * align


def q8_row_words(in_f: int) -> tuple[int, int, int]:
    """Return (n_groups, s_words_u64, w_words_u64) for Q8_0 padded input width in_f."""
    if in_f % Q8_GROUP_SIZE != 0:
        raise ValueError(f"in_f={in_f} must be a multiple of {Q8_GROUP_SIZE}")
    n_groups = in_f // Q8_GROUP_SIZE
    s_words = (n_groups + 1) // 2
    w_words = in_f // 8
    return n_groups, s_words, w_words


def w4_row_words(in_f: int) -> tuple[int, int, int]:
    """Return (n_groups, s_words_u64, w_words_u64) for W4A8 bf16-scale padded width in_f."""
    if in_f % Q8_GROUP_SIZE != 0:
        raise ValueError(f"in_f={in_f} must be a multiple of {Q8_GROUP_SIZE}")
    n_groups = in_f // Q8_GROUP_SIZE
    s_words = (n_groups + 3) // 4
    w_words = in_f // 16
    return n_groups, s_words, w_words


def pack_weight_q8_4ch(weight: torch.Tensor) -> tuple[bytes, int, int]:
    """Quantize [out_f, in_f] weight tensor into 4-channel contiguous Q8_0 FPGA bytes."""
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

    n_groups, s_words, _ = q8_row_words(pad_in)
    w_grp = w_np.reshape(pad_out, n_groups, Q8_GROUP_SIZE)
    max_abs = np.max(np.abs(w_grp), axis=2)
    scales = np.where(max_abs > 0.0, max_abs / 127.0, 0.0).astype(np.float32)
    inv_scales = np.where(scales > 0.0, 1.0 / np.where(scales > 0.0, scales, 1.0), 0.0).astype(np.float32)
    q = np.clip(np.rint(w_grp * inv_scales[:, :, None]), -127.0, 127.0).astype(np.int8)
    q_bytes = q.reshape(pad_out, pad_in).view(np.uint8)

    s_pad_cols = s_words * 2
    if s_pad_cols != n_groups:
        s_padded = np.zeros((pad_out, s_pad_cols), dtype=np.float32)
        s_padded[:, :n_groups] = scales
    else:
        s_padded = np.ascontiguousarray(scales, dtype=np.float32)
    s_bytes = s_padded.view(np.uint8).reshape(pad_out, s_words * 8)

    row_packed = np.concatenate([s_bytes, q_bytes], axis=1)
    return np.ascontiguousarray(row_packed).tobytes(), pad_in, pad_out


def pack_weight_w4_4ch(weight: torch.Tensor) -> tuple[bytes, int, int]:
    """Quantize [out_f, in_f] weight tensor into 4-channel W4A8 bytes ([-7..7] + bf16 scale).

    Matches HLS v4 exact layout per row:
      s_words = ceil(n_groups / 4) u64 words (4 bf16 scales per u64)
      w_words = in_f / 16 u64 words (16 signed 4-bit nibbles per u64, little-endian)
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

    n_groups, s_words, _ = w4_row_words(pad_in)
    w_grp = w_np.reshape(pad_out, n_groups, Q8_GROUP_SIZE)
    max_abs = np.max(np.abs(w_grp), axis=2)
    sc_f32 = np.where(max_abs > 0.0, max_abs / 7.0, 0.0).astype(np.float32)
    sc_u32 = sc_f32.view(np.uint32)
    sc_bf16 = ((sc_u32 + np.uint32(0x7FFF)) >> 16).astype(np.uint16)
    sc_eff = (sc_bf16.astype(np.uint32) << 16).view(np.float32)
    inv_sc = np.where(sc_eff > 0.0, 1.0 / np.where(sc_eff > 0.0, sc_eff, 1.0), 0.0).astype(np.float32)

    q = np.clip(np.rint(w_grp * inv_sc[:, :, None]), -7.0, 7.0).astype(np.int8)
    q_flat = q.reshape(pad_out, pad_in)
    lo = (q_flat[:, 0::2] & 0x0F).astype(np.uint8)
    hi = ((q_flat[:, 1::2] & 0x0F) << 4).astype(np.uint8)
    q_bytes = (lo | hi)  # [pad_out, pad_in // 2]

    s_pad_cols = s_words * 4
    if s_pad_cols != n_groups:
        s_padded = np.zeros((pad_out, s_pad_cols), dtype=np.uint16)
        s_padded[:, :n_groups] = sc_bf16
    else:
        s_padded = np.ascontiguousarray(sc_bf16, dtype=np.uint16)
    s_bytes = s_padded.view(np.uint8).reshape(pad_out, s_words * 8)

    row_packed = np.concatenate([s_bytes, q_bytes], axis=1)
    return np.ascontiguousarray(row_packed).tobytes(), pad_in, pad_out


def pack_input_q8_view(x: torch.Tensor, pad_in: int) -> np.ndarray:
    """Quantize [B, in_f] activation into cached contiguous uint8 buffer (zero tobytes copy)."""
    if x.ndim != 2:
        raise ValueError(f"Expected 2D input batch [B, K], got shape {tuple(x.shape)}")
    batch, in_f = int(x.shape[0]), int(x.shape[1])
    if in_f > pad_in:
        raise ValueError(f"Input width {in_f} exceeds padded weight width {pad_in}")

    x_np = _copy_tensor_to_cpu_f32(x)
    n_groups, s_words, _ = q8_row_words(pad_in)
    s_bytes_len = s_words * 8
    row_bytes_len = s_bytes_len + pad_in

    key = (batch, pad_in)
    buf_cache = _get_buf_cache()
    bufs = buf_cache.get(key)
    if bufs is None:
        pad_buf = np.zeros((batch, pad_in), dtype=np.float32)
        out_buf = np.zeros((batch, row_bytes_len), dtype=np.uint8)
        s_tmp = np.zeros((batch, s_words * 2), dtype=np.float32)
        work_grp = np.empty((batch, n_groups, Q8_GROUP_SIZE), dtype=np.float32)
        max_abs = np.empty((batch, n_groups), dtype=np.float32)
        inv_scales = np.empty((batch, n_groups), dtype=np.float32)
        bufs = (pad_buf, out_buf, s_tmp, work_grp, max_abs, inv_scales)
        if len(buf_cache) < 64:
            buf_cache[key] = bufs
    pad_buf, out_buf, s_tmp, work_grp, max_abs, inv_scales = bufs

    if pad_in != in_f:
        pad_buf[:, :in_f] = x_np
        pad_buf[:, in_f:] = 0.0
        work = pad_buf
    else:
        work = x_np

    x_grp = work.reshape(batch, n_groups, Q8_GROUP_SIZE)
    np.abs(x_grp, out=work_grp)
    np.max(work_grp, axis=2, out=max_abs)
    scales = s_tmp[:, :n_groups]
    np.multiply(max_abs, np.float32(1.0 / 127.0), out=scales)
    if s_words * 2 != n_groups:
        s_tmp[:, n_groups:] = 0.0
    nz = scales > 0.0
    inv_scales.fill(0.0)
    np.divide(1.0, scales, out=inv_scales, where=nz)
    np.multiply(x_grp, inv_scales[:, :, None], out=work_grp)
    np.rint(work_grp, out=work_grp)
    np.clip(work_grp, -127.0, 127.0, out=work_grp)

    out_buf[:, :s_bytes_len] = s_tmp.view(np.uint8).reshape(batch, s_bytes_len)
    out_buf[:, s_bytes_len:] = work_grp.astype(np.int8, copy=False).reshape(batch, pad_in).view(np.uint8)
    return out_buf


def pack_input_q8_batch(x: torch.Tensor, pad_in: int) -> bytes:
    """Quantize [B, in_f] activation batch on Host into contiguous Q8_0 bytes."""
    return pack_input_q8_view(x, pad_in).tobytes()


def pack_weight_q8_g16(weight: torch.Tensor) -> tuple[bytes, int, int]:
    """Quantize [out_f, in_f] weight into 16-aligned Q8_0 compact bytes.

    Payload layout matches CompactGraphEngine::load_weight:
      scales_f32 [out_f, pad_in // 16] followed by q_int8 [out_f, pad_in] in [-127, 127].
    """
    if weight.ndim != 2:
        raise ValueError(f"Expected 2D weight matrix, got shape {tuple(weight.shape)}")
    out_f, in_f = int(weight.shape[0]), int(weight.shape[1])
    pad_in = pad_dim(in_f, Q8_COMPACT_GROUP_SIZE)
    n_groups = pad_in // Q8_COMPACT_GROUP_SIZE

    w_np = weight.detach().to(device="cpu", dtype=torch.float32).numpy()
    if pad_in != in_f:
        padded = np.zeros((out_f, pad_in), dtype=np.float32)
        padded[:, :in_f] = w_np
        w_np = padded

    w_grp = w_np.reshape(out_f, n_groups, Q8_COMPACT_GROUP_SIZE)
    max_abs = np.max(np.abs(w_grp), axis=2)
    scales = np.where(max_abs > 0.0, max_abs / 127.0, 0.0).astype(np.float32)
    inv_scales = np.where(scales > 0.0, 1.0 / np.where(scales > 0.0, scales, 1.0), 0.0).astype(np.float32)
    q = np.clip(np.rint(w_grp * inv_scales[:, :, None]), -127.0, 127.0).astype(np.int8)
    s_bytes = np.ascontiguousarray(scales, dtype=np.float32).tobytes()
    q_bytes = np.ascontiguousarray(q.reshape(out_f, pad_in), dtype=np.int8).tobytes()
    return s_bytes + q_bytes, pad_in, out_f
