import math
import pathlib
import struct
import sys

import numpy as np


MAGIC_Q8 = 0x38514E50  # "PNQ8"
VERSION_Q8 = 1
GROUP_SIZE = 32


def quantize_array_q8(arr: np.ndarray, gs: int = GROUP_SIZE) -> tuple[np.ndarray, np.ndarray]:
    flat = np.ascontiguousarray(arr, dtype=np.float32).reshape(-1)
    assert flat.size % gs == 0, f"Size {flat.size} not divisible by group_size {gs}"
    groups = flat.reshape(-1, gs)
    max_abs = np.max(np.abs(groups), axis=1)
    scales = np.where(max_abs > 0, max_abs / 127.0, 1.0).astype(np.float32)
    q = np.clip(np.rint(groups / scales[:, None]), -127, 127).astype(np.int8)
    return q.reshape(-1), scales


def write_qtensor(f, arr: np.ndarray, gs: int = GROUP_SIZE) -> None:
    q, s = quantize_array_q8(arr, gs)
    f.write(q.tobytes())
    f.write(s.tobytes())


def convert_fp32_to_q8(src_path: pathlib.Path, dst_path: pathlib.Path) -> None:
    raw = src_path.read_bytes()
    dim, hidden_dim, n_layers, n_heads, n_kv_heads, vocab_raw, seq_len = struct.unpack_from("<7i", raw, 0)
    shared = vocab_raw > 0
    vocab_size = abs(vocab_raw)
    kv_dim = (dim * n_kv_heads) // n_heads
    head_size = dim // n_heads

    data = np.frombuffer(raw, dtype=np.float32, offset=28)
    off = 0

    def take(shape: tuple[int, ...]) -> np.ndarray:
        nonlocal off
        n = int(math.prod(shape))
        out = data[off : off + n].reshape(shape)
        off += n
        return out

    token_emb = take((vocab_size, dim))
    rms_att = take((n_layers, dim))
    wq = take((n_layers, dim, dim))
    wk = take((n_layers, kv_dim, dim))
    wv = take((n_layers, kv_dim, dim))
    wo = take((n_layers, dim, dim))
    rms_ffn = take((n_layers, dim))
    w1 = take((n_layers, hidden_dim, dim))
    w2 = take((n_layers, dim, hidden_dim))
    w3 = take((n_layers, hidden_dim, dim))
    rms_final = take((dim,))
    off += seq_len * (head_size // 2) * 2
    wcls = None if shared else take((vocab_size, dim))

    with open(dst_path, "wb") as f:
        header = struct.pack(
            "<10i",
            MAGIC_Q8,
            VERSION_Q8,
            dim,
            hidden_dim,
            n_layers,
            n_heads,
            n_kv_heads,
            vocab_raw,
            seq_len,
            GROUP_SIZE,
        )
        f.write(header)
        # Keep small RMSNorm weights in FP32
        f.write(np.ascontiguousarray(rms_att, dtype=np.float32).tobytes())
        f.write(np.ascontiguousarray(rms_ffn, dtype=np.float32).tobytes())
        f.write(np.ascontiguousarray(rms_final, dtype=np.float32).tobytes())
        # Quantized weight matrices (int8 + fp32 scales per 32-element group)
        write_qtensor(f, token_emb)
        write_qtensor(f, wq)
        write_qtensor(f, wk)
        write_qtensor(f, wv)
        write_qtensor(f, wo)
        write_qtensor(f, w1)
        write_qtensor(f, w2)
        write_qtensor(f, w3)
        if not shared and wcls is not None:
            write_qtensor(f, wcls)

    src_mb = src_path.stat().st_size / (1024 * 1024)
    dst_mb = dst_path.stat().st_size / (1024 * 1024)
    print(f"[Q8_0] Converted {src_path.name} ({src_mb:.2f} MB) -> {dst_path.name} ({dst_mb:.2f} MB), ratio={src_mb/dst_mb:.2f}x")


def main() -> None:
    root = pathlib.Path(__file__).resolve().parent / "tinystories15m"
    src = pathlib.Path(sys.argv[1]) if len(sys.argv) > 1 else root / "stories15M.bin"
    dst = pathlib.Path(sys.argv[2]) if len(sys.argv) > 2 else root / "stories15M_q80.bin"
    convert_fp32_to_q8(src, dst)


if __name__ == "__main__":
    main()
