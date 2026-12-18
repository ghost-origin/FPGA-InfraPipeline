import math
import pathlib
import struct
import time
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F


@dataclass
class ModelConfig:
    dim: int
    hidden_dim: int
    n_layers: int
    n_heads: int
    n_kv_heads: int
    vocab_size: int
    seq_len: int
    shared_weights: bool

    @property
    def head_size(self) -> int:
        return self.dim // self.n_heads

    @property
    def kv_dim(self) -> int:
        return (self.dim * self.n_kv_heads) // self.n_heads


@dataclass
class PrefillResult:
    first_token: int
    kv_cache: np.ndarray  # shape [n_layers, 2, prompt_len, kv_dim], float32 or float16
    prompt_len: int
    prefill_ms: float
    kv_pack_ms: float


class GPULlama2Engine:
    """Exact llama2.c-compatible PyTorch CUDA Prefill & Decode engine for RTX 4060."""

    def __init__(self, model_path: str | pathlib.Path, device: str = "cuda") -> None:
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        self.model_path = pathlib.Path(model_path)
        self._load_weights()
        self._build_rope_tables()

    def _load_weights(self) -> None:
        raw = self.model_path.read_bytes()
        dim, hidden_dim, n_layers, n_heads, n_kv_heads, vocab_raw, seq_len = struct.unpack_from("<7i", raw, 0)
        shared = vocab_raw > 0
        vocab_size = abs(vocab_raw)
        self.cfg = ModelConfig(
            dim=dim,
            hidden_dim=hidden_dim,
            n_layers=n_layers,
            n_heads=n_heads,
            n_kv_heads=n_kv_heads,
            vocab_size=vocab_size,
            seq_len=seq_len,
            shared_weights=shared,
        )

        data = np.frombuffer(raw, dtype=np.float32, offset=28)
        off = 0

        def take(shape: tuple[int, ...]) -> torch.Tensor:
            nonlocal off
            size = int(math.prod(shape))
            arr = data[off : off + size].reshape(shape).copy()
            off += size
            return torch.from_numpy(arr).to(self.device)

        kv_dim = self.cfg.kv_dim
        head_size = self.cfg.head_size

        self.token_embedding = take((vocab_size, dim))
        self.rms_att_weight = take((n_layers, dim))
        self.wq = take((n_layers, dim, dim))
        self.wk = take((n_layers, kv_dim, dim))
        self.wv = take((n_layers, kv_dim, dim))
        self.wo = take((n_layers, dim, dim))
        self.rms_ffn_weight = take((n_layers, dim))
        self.w1 = take((n_layers, hidden_dim, dim))
        self.w2 = take((n_layers, dim, hidden_dim))
        self.w3 = take((n_layers, hidden_dim, dim))
        self.rms_final_weight = take((dim,))
        # Skip legacy freq_cis_real and freq_cis_imag tables in version-0 checkpoint.
        off += seq_len * (head_size // 2) * 2
        if shared:
            self.wcls = self.token_embedding
        else:
            self.wcls = take((vocab_size, dim))

    def _build_rope_tables(self) -> None:
        head_size = self.cfg.head_size
        pos = torch.arange(self.cfg.seq_len, device=self.device, dtype=torch.float32)
        pair_idx = torch.arange(0, head_size, 2, device=self.device, dtype=torch.float32)
        freqs = 1.0 / (10000.0 ** (pair_idx / float(head_size)))
        angles = torch.outer(pos, freqs)  # [seq_len, head_size // 2]
        self.rope_cos = torch.cos(angles)
        self.rope_sin = torch.sin(angles)

    @staticmethod
    def _rms_norm(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        inv = torch.rsqrt(torch.mean(x * x, dim=-1, keepdim=True) + 1e-5)
        return (x * inv) * weight

    def _apply_rope(self, x: torch.Tensor, start_pos: int) -> torch.Tensor:
        # x: [T, n_heads, head_size]
        t_len = x.shape[0]
        cos = self.rope_cos[start_pos : start_pos + t_len].unsqueeze(1)  # [T, 1, head_size//2]
        sin = self.rope_sin[start_pos : start_pos + t_len].unsqueeze(1)
        x0 = x[..., 0::2]
        x1 = x[..., 1::2]
        out0 = x0 * cos - x1 * sin
        out1 = x0 * sin + x1 * cos
        return torch.stack((out0, out1), dim=-1).flatten(-2)

    def _sync(self) -> None:
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)

    @torch.inference_mode()
    def lm_head_argmax(self, hidden_np: np.ndarray) -> int:
        """Fast GPU LM head (32000 x dim) for Split Co-Decode with PYNQ-Z2."""
        h = torch.from_numpy(hidden_np).to(self.device, non_blocking=False)
        logits = F.linear(h, self.wcls)
        return int(torch.argmax(logits).item())

    @torch.inference_mode()
    def prefill_streaming(self, prompt_tokens: list[int], kv_fp16: bool = True):
        """Layer-by-layer streaming prefill: yields ('kv_layer', l, bytes) after EACH layer
        so Ethernet transfer & board FP16->FP32 conversion overlap with layer l+1 prefill."""
        c = self.cfg
        t_len = len(prompt_tokens)
        if t_len == 0 or t_len >= c.seq_len:
            raise ValueError(f"prompt_len={t_len} out of range (1..{c.seq_len - 1})")

        self._sync()
        t0 = time.perf_counter()

        tok_t = torch.tensor(prompt_tokens, dtype=torch.long, device=self.device)
        x = self.token_embedding[tok_t]
        kv_dtype = torch.float16 if kv_fp16 else torch.float32
        head_size = c.head_size
        kv_mul = c.n_heads // c.n_kv_heads
        causal_mask = torch.triu(
            torch.full((t_len, t_len), float("-inf"), device=self.device, dtype=torch.float32),
            diagonal=1,
        )
        scale = 1.0 / math.sqrt(head_size)

        for l in range(c.n_layers):
            xb = self._rms_norm(x, self.rms_att_weight[l])
            q = self._apply_rope(F.linear(xb, self.wq[l]).view(t_len, c.n_heads, head_size), 0)
            k = self._apply_rope(F.linear(xb, self.wk[l]).view(t_len, c.n_kv_heads, head_size), 0)
            v = F.linear(xb, self.wv[l]).view(t_len, c.n_kv_heads, head_size)

            # Immediately pack & yield this layer's KV before even finishing FFN/next layer!
            layer_kv = torch.stack(
                (k.reshape(t_len, c.kv_dim).to(kv_dtype), v.reshape(t_len, c.kv_dim).to(kv_dtype)),
                dim=0,
            ).cpu().numpy()
            yield ("kv_layer", l, np.ascontiguousarray(layer_kv).tobytes())

            qh = q.transpose(0, 1)
            kh = k.repeat_interleave(kv_mul, dim=1).transpose(0, 1)
            vh = v.repeat_interleave(kv_mul, dim=1).transpose(0, 1)
            att = F.softmax(torch.matmul(qh, kh.transpose(-2, -1)) * scale + causal_mask, dim=-1)
            out = torch.matmul(att, vh).transpose(0, 1).contiguous().view(t_len, c.dim)
            x = x + F.linear(out, self.wo[l])

            xb = self._rms_norm(x, self.rms_ffn_weight[l])
            x = x + F.linear(F.silu(F.linear(xb, self.w1[l])) * F.linear(xb, self.w3[l]), self.w2[l])

        last_x = self._rms_norm(x[-1], self.rms_final_weight)
        logits = F.linear(last_x, self.wcls)
        first_token = int(torch.argmax(logits).item())
        self._sync()
        yield ("done", first_token, (time.perf_counter() - t0) * 1000.0)

    @torch.inference_mode()
    def prefill(self, prompt_tokens: list[int], kv_fp16: bool = True) -> PrefillResult:
        """Parallel batched prefill on GPU; returns exact KV cache and first next token."""
        c = self.cfg
        t_len = len(prompt_tokens)
        if t_len == 0 or t_len >= c.seq_len:
            raise ValueError(f"prompt_len={t_len} out of range (1..{c.seq_len - 1})")

        self._sync()
        t0 = time.perf_counter()

        tok_t = torch.tensor(prompt_tokens, dtype=torch.long, device=self.device)
        x = self.token_embedding[tok_t]  # [T, dim]

        kv_dtype = torch.float16 if kv_fp16 else torch.float32
        kv_tensor = torch.empty((c.n_layers, 2, t_len, c.kv_dim), dtype=kv_dtype, device=self.device)

        head_size = c.head_size
        kv_mul = c.n_heads // c.n_kv_heads
        causal_mask = torch.triu(
            torch.full((t_len, t_len), float("-inf"), device=self.device, dtype=torch.float32),
            diagonal=1,
        )
        scale = 1.0 / math.sqrt(head_size)

        for l in range(c.n_layers):
            xb = self._rms_norm(x, self.rms_att_weight[l])
            q = F.linear(xb, self.wq[l]).view(t_len, c.n_heads, head_size)
            k = F.linear(xb, self.wk[l]).view(t_len, c.n_kv_heads, head_size)
            v = F.linear(xb, self.wv[l]).view(t_len, c.n_kv_heads, head_size)

            q = self._apply_rope(q, 0)
            k = self._apply_rope(k, 0)

            kv_tensor[l, 0] = k.reshape(t_len, c.kv_dim).to(kv_dtype)
            kv_tensor[l, 1] = v.reshape(t_len, c.kv_dim).to(kv_dtype)

            # Attention [n_heads, T, head_size]
            qh = q.transpose(0, 1)
            kh = k.repeat_interleave(kv_mul, dim=1).transpose(0, 1)
            vh = v.repeat_interleave(kv_mul, dim=1).transpose(0, 1)

            att = torch.matmul(qh, kh.transpose(-2, -1)) * scale + causal_mask
            att = F.softmax(att, dim=-1)
            out = torch.matmul(att, vh).transpose(0, 1).contiguous().view(t_len, c.dim)

            x = x + F.linear(out, self.wo[l])

            xb = self._rms_norm(x, self.rms_ffn_weight[l])
            h1 = F.linear(xb, self.w1[l])
            h3 = F.linear(xb, self.w3[l])
            h = F.silu(h1) * h3
            x = x + F.linear(h, self.w2[l])

        last_x = self._rms_norm(x[-1], self.rms_final_weight)
        logits = F.linear(last_x, self.wcls)
        first_token = int(torch.argmax(logits).item())

        self._sync()
        t1 = time.perf_counter()

        kv_np = kv_tensor.cpu().numpy()
        t2 = time.perf_counter()

        return PrefillResult(
            first_token=first_token,
            kv_cache=kv_np,
            prompt_len=t_len,
            prefill_ms=(t1 - t0) * 1000.0,
            kv_pack_ms=(t2 - t1) * 1000.0,
        )

    @torch.inference_mode()
    def generate_full(
        self,
        prompt_tokens: list[int],
        max_new_tokens: int = 128,
        step_lock=None,
        on_token_ts=None,
    ) -> dict:
        """Full GPU Prefill + Decode baseline for numerical alignment & throughput benchmark."""
        c = self.cfg
        t_len = len(prompt_tokens)
        steps = min(max_new_tokens, c.seq_len - t_len - 1)
        head_size = c.head_size
        kv_mul = c.n_heads // c.n_kv_heads
        scale = 1.0 / math.sqrt(head_size)

        def lock_ctx():
            return step_lock if step_lock is not None else _NullCtx()

        with lock_ctx():
            self._sync()
            t0 = time.perf_counter()

            # Allocate full seq KV cache on GPU
            k_cache = torch.empty((c.n_layers, c.seq_len, c.n_kv_heads, head_size), device=self.device, dtype=torch.float32)
            v_cache = torch.empty((c.n_layers, c.seq_len, c.n_kv_heads, head_size), device=self.device, dtype=torch.float32)

            # Prefill
            tok_t = torch.tensor(prompt_tokens, dtype=torch.long, device=self.device)
            x = self.token_embedding[tok_t]
            causal_mask = torch.triu(
                torch.full((t_len, t_len), float("-inf"), device=self.device, dtype=torch.float32),
                diagonal=1,
            )
            for l in range(c.n_layers):
                xb = self._rms_norm(x, self.rms_att_weight[l])
                q = self._apply_rope(F.linear(xb, self.wq[l]).view(t_len, c.n_heads, head_size), 0)
                k = self._apply_rope(F.linear(xb, self.wk[l]).view(t_len, c.n_kv_heads, head_size), 0)
                v = F.linear(xb, self.wv[l]).view(t_len, c.n_kv_heads, head_size)
                k_cache[l, :t_len] = k
                v_cache[l, :t_len] = v

                qh = q.transpose(0, 1)
                kh = k.repeat_interleave(kv_mul, dim=1).transpose(0, 1)
                vh = v.repeat_interleave(kv_mul, dim=1).transpose(0, 1)
                att = F.softmax(torch.matmul(qh, kh.transpose(-2, -1)) * scale + causal_mask, dim=-1)
                out = torch.matmul(att, vh).transpose(0, 1).contiguous().view(t_len, c.dim)
                x = x + F.linear(out, self.wo[l])

                xb = self._rms_norm(x, self.rms_ffn_weight[l])
                x = x + F.linear(F.silu(F.linear(xb, self.w1[l])) * F.linear(xb, self.w3[l]), self.w2[l])

            logits = F.linear(self._rms_norm(x[-1], self.rms_final_weight), self.wcls)
            next_tok = int(torch.argmax(logits).item())
            self._sync()
            t_prefill_end = time.perf_counter()

        if on_token_ts is not None:
            on_token_ts(t_prefill_end)

        generated = [next_tok]
        step_ms_list: list[float] = []

        for step in range(steps):
            pos = t_len + step
            with lock_ctx():
                ts0 = time.perf_counter()
                x_vec = self.token_embedding[next_tok].unsqueeze(0)  # [1, dim]
                for l in range(c.n_layers):
                    xb = self._rms_norm(x_vec, self.rms_att_weight[l])
                    q = self._apply_rope(F.linear(xb, self.wq[l]).view(1, c.n_heads, head_size), pos)
                    k = self._apply_rope(F.linear(xb, self.wk[l]).view(1, c.n_kv_heads, head_size), pos)
                    v = F.linear(xb, self.wv[l]).view(1, c.n_kv_heads, head_size)
                    k_cache[l, pos] = k[0]
                    v_cache[l, pos] = v[0]

                    qh = q.transpose(0, 1)  # [n_heads, 1, head_size]
                    kh = k_cache[l, : pos + 1].repeat_interleave(kv_mul, dim=1).transpose(0, 1)
                    vh = v_cache[l, : pos + 1].repeat_interleave(kv_mul, dim=1).transpose(0, 1)
                    att = F.softmax(torch.matmul(qh, kh.transpose(-2, -1)) * scale, dim=-1)
                    out = torch.matmul(att, vh).transpose(0, 1).contiguous().view(1, c.dim)
                    x_vec = x_vec + F.linear(out, self.wo[l])

                    xb = self._rms_norm(x_vec, self.rms_ffn_weight[l])
                    x_vec = x_vec + F.linear(
                        F.silu(F.linear(xb, self.w1[l])) * F.linear(xb, self.w3[l]),
                        self.w2[l],
                    )

                logits = F.linear(self._rms_norm(x_vec[0], self.rms_final_weight), self.wcls)
                next_tok = int(torch.argmax(logits).item())
                self._sync()
                t_now = time.perf_counter()
            step_ms_list.append((t_now - ts0) * 1000.0)
            if on_token_ts is not None:
                on_token_ts(t_now)
            generated.append(next_tok)
            if next_tok == 2:
                break

        t_end = time.perf_counter()
        decode_s = max(t_end - t_prefill_end, 1e-6)
        n_dec = len(generated) - 1
        return {
            "tokens": generated,
            "prefill_ms": (t_prefill_end - t0) * 1000.0,
            "decode_ms": decode_s * 1000.0,
            "decode_tps": n_dec / decode_s,
            "step_ms": step_ms_list,
        }


class _NullCtx:
    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False
