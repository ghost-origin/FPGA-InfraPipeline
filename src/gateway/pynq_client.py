import socket
import struct
import time
from dataclasses import dataclass

import numpy as np

from .protocol import (
    CMD_CO_DECODE_SESSION,
    CMD_DECODE_WITH_KV,
    CMD_PING_STATUS,
    CMD_STANDALONE_PROMPT,
    CMD_STREAM_PREFILL_KV,
    DecodeSummary,
    FLAG_CO_DECODE,
    FLAG_KV_FP16,
    FLAG_USE_FPGA,
    FLAG_USE_INT8,
    MAGIC,
    REQ_HEADER_FMT,
    SUMMARY_FMT,
    SUMMARY_SIZE,
    TOKEN_DONE_SENTINEL,
    TOKEN_FRAME_FMT,
    TOKEN_FRAME_SIZE,
    recv_exact,
)


@dataclass
class BoardDecodeResult:
    tokens: list[int]
    token_step_us: list[int]
    kv_send_ms: float
    wall_ms: float
    summary: DecodeSummary


class PynqDecodeClient:
    """TCP client that offloads Decode (with GPU KV Cache) or Standalone runs to PYNQ-Z2."""

    def __init__(self, host: str = "192.168.2.99", port: int = 5000, timeout: float = 30.0) -> None:
        self.host = host
        self.port = port
        self.timeout = timeout

    def _connect(self) -> socket.socket:
        sock = socket.create_connection((self.host, self.port), timeout=self.timeout)
        sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        return sock

    def ping(self) -> DecodeSummary:
        with self._connect() as sock:
            hdr = struct.pack(REQ_HEADER_FMT, MAGIC, CMD_PING_STATUS, 0, 0, 0, 0)
            sock.sendall(hdr)
            raw = recv_exact(sock, SUMMARY_SIZE)
            return DecodeSummary(*struct.unpack(SUMMARY_FMT, raw))

    def decode_with_kv(
        self,
        prompt_len: int,
        first_token: int,
        kv_cache: np.ndarray,
        max_new_tokens: int = 128,
        use_int8: bool = True,
        use_fpga: bool = False,
        on_token=None,
    ) -> BoardDecodeResult:
        kv_is_fp16 = kv_cache.dtype == np.float16
        flags = (
            (FLAG_KV_FP16 if kv_is_fp16 else 0)
            | (FLAG_USE_INT8 if use_int8 else 0)
            | (FLAG_USE_FPGA if use_fpga else 0)
        )
        payload = np.ascontiguousarray(kv_cache).tobytes()
        hdr = struct.pack(
            REQ_HEADER_FMT,
            MAGIC,
            CMD_DECODE_WITH_KV,
            prompt_len,
            first_token,
            max_new_tokens,
            flags,
        )

        tokens = [first_token]
        step_us_list: list[int] = []

        t0 = time.perf_counter()
        with self._connect() as sock:
            sock.sendall(hdr)
            sock.sendall(payload)
            t_sent = time.perf_counter()

            while True:
                tok, step_us = struct.unpack(TOKEN_FRAME_FMT, recv_exact(sock, TOKEN_FRAME_SIZE))
                if tok == TOKEN_DONE_SENTINEL:
                    summary = DecodeSummary(*struct.unpack(SUMMARY_FMT, recv_exact(sock, SUMMARY_SIZE)))
                    break
                tokens.append(tok)
                step_us_list.append(step_us)
                if on_token is not None:
                    on_token(tok, step_us)

        t_end = time.perf_counter()
        return BoardDecodeResult(
            tokens=tokens,
            token_step_us=step_us_list,
            kv_send_ms=(t_sent - t0) * 1000.0,
            wall_ms=(t_end - t0) * 1000.0,
            summary=summary,
        )

    def run_standalone(
        self,
        prompt_tokens: list[int],
        max_new_tokens: int = 128,
        use_int8: bool = True,
        use_fpga: bool = False,
        on_token=None,
    ) -> BoardDecodeResult:
        flags = (FLAG_USE_INT8 if use_int8 else 0) | (FLAG_USE_FPGA if use_fpga else 0)
        payload = struct.pack(f"<{len(prompt_tokens)}i", *prompt_tokens)
        hdr = struct.pack(
            REQ_HEADER_FMT,
            MAGIC,
            CMD_STANDALONE_PROMPT,
            len(prompt_tokens),
            0,
            max_new_tokens,
            flags,
        )

        tokens: list[int] = []
        step_us_list: list[int] = []

        t0 = time.perf_counter()
        with self._connect() as sock:
            sock.sendall(hdr)
            sock.sendall(payload)
            t_sent = time.perf_counter()

            while True:
                tok, step_us = struct.unpack(TOKEN_FRAME_FMT, recv_exact(sock, TOKEN_FRAME_SIZE))
                if tok == TOKEN_DONE_SENTINEL:
                    summary = DecodeSummary(*struct.unpack(SUMMARY_FMT, recv_exact(sock, SUMMARY_SIZE)))
                    break
                tokens.append(tok)
                step_us_list.append(step_us)
                if on_token is not None:
                    on_token(tok, step_us)

        t_end = time.perf_counter()
        return BoardDecodeResult(
            tokens=tokens,
            token_step_us=step_us_list,
            kv_send_ms=(t_sent - t0) * 1000.0,
            wall_ms=(t_end - t0) * 1000.0,
            summary=summary,
        )

    def stream_decode_with_kv(
        self,
        prompt_len: int,
        first_token: int,
        kv_cache: np.ndarray,
        max_new_tokens: int = 128,
        use_int8: bool = True,
        use_fpga: bool = False,
    ):
        """Generator yielding ('token', tok, step_us) live, then ('done', kv_send_ms, summary)."""
        kv_is_fp16 = kv_cache.dtype == np.float16
        flags = (
            (FLAG_KV_FP16 if kv_is_fp16 else 0)
            | (FLAG_USE_INT8 if use_int8 else 0)
            | (FLAG_USE_FPGA if use_fpga else 0)
        )
        payload = np.ascontiguousarray(kv_cache).tobytes()
        hdr = struct.pack(
            REQ_HEADER_FMT, MAGIC, CMD_DECODE_WITH_KV, prompt_len, first_token, max_new_tokens, flags
        )
        t0 = time.perf_counter()
        with self._connect() as sock:
            sock.sendall(hdr)
            sock.sendall(payload)
            kv_send_ms = (time.perf_counter() - t0) * 1000.0
            while True:
                tok, step_us = struct.unpack(TOKEN_FRAME_FMT, recv_exact(sock, TOKEN_FRAME_SIZE))
                if tok == TOKEN_DONE_SENTINEL:
                    summary = DecodeSummary(*struct.unpack(SUMMARY_FMT, recv_exact(sock, SUMMARY_SIZE)))
                    yield ("done", kv_send_ms, summary)
                    return
                yield ("token", tok, step_us)

    def stream_standalone(
        self,
        prompt_tokens: list[int],
        max_new_tokens: int = 128,
        use_int8: bool = True,
        use_fpga: bool = False,
    ):
        """Generator yielding ('token', tok, step_us) live, then ('done', 0.0, summary)."""
        flags = (FLAG_USE_INT8 if use_int8 else 0) | (FLAG_USE_FPGA if use_fpga else 0)
        payload = struct.pack(f"<{len(prompt_tokens)}i", *prompt_tokens)
        hdr = struct.pack(
            REQ_HEADER_FMT, MAGIC, CMD_STANDALONE_PROMPT, len(prompt_tokens), 0, max_new_tokens, flags
        )
        with self._connect() as sock:
            sock.sendall(hdr)
            sock.sendall(payload)
            while True:
                tok, step_us = struct.unpack(TOKEN_FRAME_FMT, recv_exact(sock, TOKEN_FRAME_SIZE))
                if tok == TOKEN_DONE_SENTINEL:
                    summary = DecodeSummary(*struct.unpack(SUMMARY_FMT, recv_exact(sock, SUMMARY_SIZE)))
                    yield ("done", 0.0, summary)
                    return
                yield ("token", tok, step_us)

    def stream_co_decode_with_kv(
        self,
        prompt_len: int,
        first_token: int,
        kv_cache: np.ndarray,
        dim: int,
        lm_head_fn,
        max_new_tokens: int = 128,
        use_int8: bool = True,
        use_fpga: bool = False,
    ):
        """Split Co-Decode: PYNQ runs 6 Transformer layers + KV cache; RTX 4060 runs 32K lm_head."""
        kv_is_fp16 = kv_cache.dtype == np.float16
        flags = (
            (FLAG_KV_FP16 if kv_is_fp16 else 0)
            | (FLAG_USE_INT8 if use_int8 else 0)
            | (FLAG_USE_FPGA if use_fpga else 0)
        )
        payload = np.ascontiguousarray(kv_cache).tobytes()
        hdr = struct.pack(
            REQ_HEADER_FMT, MAGIC, CMD_CO_DECODE_SESSION, prompt_len, first_token, max_new_tokens, flags
        )
        hidden_bytes = dim * 4
        t0 = time.perf_counter()
        with self._connect() as sock:
            sock.sendall(hdr)
            sock.sendall(payload)
            kv_send_ms = (time.perf_counter() - t0) * 1000.0
            for _ in range(max_new_tokens):
                (step_us,) = struct.unpack("<I", recv_exact(sock, 4))
                h_raw = recv_exact(sock, hidden_bytes)
                h_np = np.frombuffer(h_raw, dtype=np.float32).copy()
                next_tok = int(lm_head_fn(h_np))
                sock.sendall(struct.pack("<I", next_tok))
                yield ("token", next_tok, step_us)
                if next_tok == 2:
                    break
            summary = DecodeSummary(*struct.unpack(SUMMARY_FMT, recv_exact(sock, SUMMARY_SIZE)))
            yield ("done", kv_send_ms, summary)

    def stream_pipelined_pd(
        self,
        prompt_tokens: list[int],
        prefill_stream_gen,
        dim: int,
        max_new_tokens: int = 128,
        kv_fp16: bool = True,
        use_int8: bool = True,
        use_fpga: bool = True,
        co_decode: bool = False,
        lm_head_fn=None,
    ):
        """Layer-by-layer streaming Prefill -> Ethernet KV -> FPGA Decode (zero serial bubble!)."""
        flags = (
            (FLAG_KV_FP16 if kv_fp16 else 0)
            | (FLAG_USE_INT8 if use_int8 else 0)
            | (FLAG_USE_FPGA if use_fpga else 0)
            | (FLAG_CO_DECODE if co_decode else 0)
        )
        hdr = struct.pack(
            REQ_HEADER_FMT, MAGIC, CMD_STREAM_PREFILL_KV, len(prompt_tokens), 0, max_new_tokens, flags
        )
        t0 = time.perf_counter()
        first_token = 1
        prefill_ms = 0.0
        with self._connect() as sock:
            sock.sendall(hdr)
            for item in prefill_stream_gen:
                if item[0] == "kv_layer":
                    sock.sendall(item[2])
                elif item[0] == "done":
                    first_token = int(item[1])
                    prefill_ms = float(item[2])
            sock.sendall(struct.pack("<I", first_token))
            ttft_ms = (time.perf_counter() - t0) * 1000.0
            yield ("first", first_token, ttft_ms, prefill_ms)

            if co_decode:
                hidden_bytes = dim * 4
                for _ in range(max_new_tokens):
                    (step_us,) = struct.unpack("<I", recv_exact(sock, 4))
                    h_raw = recv_exact(sock, hidden_bytes)
                    h_np = np.frombuffer(h_raw, dtype=np.float32).copy()
                    next_tok = int(lm_head_fn(h_np))
                    sock.sendall(struct.pack("<I", next_tok))
                    yield ("token", next_tok, step_us)
                    if next_tok == 2:
                        break
                summary = DecodeSummary(*struct.unpack(SUMMARY_FMT, recv_exact(sock, SUMMARY_SIZE)))
                yield ("done", ttft_ms, summary)
            else:
                while True:
                    tok, step_us = struct.unpack(TOKEN_FRAME_FMT, recv_exact(sock, TOKEN_FRAME_SIZE))
                    if tok == TOKEN_DONE_SENTINEL:
                        summary = DecodeSummary(*struct.unpack(SUMMARY_FMT, recv_exact(sock, SUMMARY_SIZE)))
                        yield ("done", ttft_ms, summary)
                        return
                    yield ("token", tok, step_us)
