"""Export UnimerMBartDecoder (8L + lm_head) into pre-packed PYNQ-Z2 v4 binaries.

Outputs under --out-dir (default pynq/models/unimer_dec/):
  1. unimer_dec_fpga.bin : 57 pre-packed 4ch PL matrices (76.64 MiB W4/Q8) + LNs + pos_emb
  2. unimer_embed_q8.bin : 50000 x 864 B Q8_0 embed_tokens * sqrt(768) for SD pread (43.2 MB)
"""

from __future__ import annotations

import argparse
import math
import os
import pathlib
import struct
import sys

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import numpy as np
import torch

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from mineru.model.mfr.unimernet.Unimernet import UnimernetModel  # noqa: E402
from mineru.utils.enum_class import ModelPath  # noqa: E402
from mineru.utils.models_download_utils import auto_download_and_get_model_root_path  # noqa: E402
from src.fpga_torch.quant import pack_weight_q8_4ch, pack_weight_w4_4ch  # noqa: E402

UMD_MAGIC = 0x554D4431  # "UMD1"


def _pack_embed_q8_rows(emb_w: torch.Tensor) -> bytes:
    """Pack [V, 768] float32 matrix into V rows of (24 fp32 scales + 768 int8) = 864 B/row."""
    w_np = emb_w.detach().to(device="cpu", dtype=torch.float32).numpy()
    v, d = w_np.shape
    assert d == 768 and d % 32 == 0
    ng = d // 32
    grp = w_np.reshape(v, ng, 32)
    max_abs = np.max(np.abs(grp), axis=2)
    scales = np.where(max_abs > 0.0, max_abs / 127.0, 1.0).astype(np.float32)
    q = np.clip(np.rint(grp / scales[:, :, None]), -127.0, 127.0).astype(np.int8).reshape(v, d)
    s_bytes = scales.view(np.uint8).reshape(v, ng * 4)
    q_bytes = q.view(np.uint8).reshape(v, d)
    return np.ascontiguousarray(np.concatenate([s_bytes, q_bytes], axis=1)).tobytes()


def _write_ln(f, ln: torch.nn.LayerNorm) -> None:
    f.write(ln.weight.detach().to(device="cpu", dtype=torch.float32).contiguous().numpy().tobytes())
    f.write(ln.bias.detach().to(device="cpu", dtype=torch.float32).contiguous().numpy().tobytes())


def _write_mat(f, w: torch.Tensor, b: torch.Tensor | None, w4: bool) -> tuple[int, int]:
    packed, pad_in, pad_out = pack_weight_w4_4ch(w) if w4 else pack_weight_q8_4ch(w)
    b_bytes = b""
    if b is not None:
        bn = np.zeros(pad_out, dtype=np.float32)
        src = b.detach().to(device="cpu", dtype=torch.float32).numpy()
        bn[: src.shape[0]] = src
        b_bytes = bn.tobytes()
    f.write(struct.pack("<6I", pad_in, pad_out, 1 if w4 else 0, 1 if b is not None else 0, len(packed), len(b_bytes)))
    f.write(packed)
    if b_bytes:
        f.write(b_bytes)
    return len(packed), len(b_bytes)


def export_unimer_decoder(out_dir: pathlib.Path) -> tuple[pathlib.Path, pathlib.Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    mw = os.path.join(auto_download_and_get_model_root_path(ModelPath.unimernet_small), ModelPath.unimernet_small)
    mfr = UnimernetModel(mw, "cpu")
    dec = mfr.model.decoder.model.decoder
    lm_head = mfr.model.decoder.lm_head

    d_model, ffn_dim, n_layers, n_heads = 768, 3072, len(dec.layers), 16
    qk_dim, v_dim = 384, 768
    vocab_size, max_pos = int(dec.embed_tokens.num_embeddings), int(dec.embed_positions.num_embeddings)
    assert vocab_size == 50000 and n_layers == 8 and d_model == 768

    # 1. Persistent SD-card Q8_0 embed_tokens * sqrt(768)
    emb_scaled = dec.embed_tokens.weight.detach().float() * math.sqrt(d_model)
    emb_path = out_dir / "unimer_embed_q8.bin"
    emb_bytes = _pack_embed_q8_rows(emb_scaled)
    emb_path.write_bytes(emb_bytes)

    # 2. Main pre-packed PL decoder weight + LN + pos_emb binary
    dec_path = out_dir / "unimer_dec_fpga.bin"
    tot_w, tot_b, n_mats = 0, 0, 0
    with dec_path.open("wb") as f:
        hdr = struct.pack(
            "<16I", UMD_MAGIC, 1, d_model, ffn_dim, n_layers, n_heads, qk_dim, v_dim,
            vocab_size, max_pos, vocab_size, 0, 0, 0, 0, 0,
        )
        f.write(hdr)
        f.write(dec.embed_positions.weight.detach().to(device="cpu", dtype=torch.float32).contiguous().numpy().tobytes())
        _write_ln(f, dec.layernorm_embedding)
        _write_ln(f, dec.layer_norm)
        for lyr in dec.layers:
            _write_ln(f, lyr.self_attn_layer_norm)
            _write_ln(f, lyr.encoder_attn_layer_norm)
            _write_ln(f, lyr.final_layer_norm)

        for lyr in dec.layers:
            sa, ca = lyr.self_attn, lyr.encoder_attn
            w_sqkv = torch.cat([sa.q_proj.weight.detach(), sa.k_proj.weight.detach(), sa.v_proj.weight.detach()], dim=0)
            b_sqkv = torch.cat([sa.q_proj.bias.detach(), sa.k_proj.bias.detach(), sa.v_proj.bias.detach()], dim=0)
            w_ckv = torch.cat([ca.k_proj.weight.detach(), ca.v_proj.weight.detach()], dim=0)
            b_ckv = torch.cat([ca.k_proj.bias.detach(), ca.v_proj.bias.detach()], dim=0)
            layer_mats = [
                (w_sqkv, b_sqkv, True),
                (sa.out_proj.weight.detach(), sa.out_proj.bias.detach(), True),
                (w_ckv, b_ckv, True),
                (ca.q_proj.weight.detach(), ca.q_proj.bias.detach(), True),
                (ca.out_proj.weight.detach(), ca.out_proj.bias.detach(), True),
                (lyr.fc1.weight.detach(), lyr.fc1.bias.detach(), True),
                (lyr.fc2.weight.detach(), lyr.fc2.bias.detach(), True),
            ]
            for wm, bm, is_w4 in layer_mats:
                wb, bb = _write_mat(f, wm, bm, is_w4)
                tot_w += wb; tot_b += bb; n_mats += 1

        wb, bb = _write_mat(f, lm_head.weight.detach(), None, False)
        tot_w += wb; tot_b += bb; n_mats += 1

    print(f"[EXPORT OK] mats={n_mats} PL_CMA={tot_w/1024/1024:.2f} MiB bias={tot_b/1024:.1f} KiB")
    print(f"  -> {dec_path} ({dec_path.stat().st_size/1024/1024:.2f} MiB)")
    print(f"  -> {emb_path} ({emb_path.stat().st_size/1024/1024:.2f} MiB)")
    return dec_path, emb_path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default=str(ROOT / "tmp" / "unimer_dec_bin"))
    args = ap.parse_args()
    export_unimer_decoder(pathlib.Path(args.out_dir))


if __name__ == "__main__":
    main()
