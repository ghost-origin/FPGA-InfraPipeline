"""Persistent Gigabit TCP client and async FutureTensor for PYNQ-Z2 tensor_server."""

from __future__ import annotations

import socket
import struct
import threading
import time
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass

import numpy as np
import torch

from .quant import pack_input_q8_batch, pack_weight_q8_4ch, pack_weight_w4_4ch, q8_row_words

TENSOR_MAGIC = 0x46504741

TCMD_PING = 1
TCMD_RESET_POOL = 2
TCMD_LOAD_WEIGHT = 3
TCMD_EXEC_LINEAR = 4
TCMD_EXEC_GRAPH = 5
TCMD_REGISTER_GRAPH = 6
TCMD_EXEC_REG_GRAPH = 7

TFLAG_HAS_BIAS = 0x1
TFLAG_WEIGHT_W4 = 0x2
TFLAG_RX_FP16 = 0x2

ACT_LINEAR = 0
ACT_RELU = 1
ACT_ARGMAX = 2
ACT_GELU = 3
ACT_SILU = 4

ACT_MAP = {
    None: ACT_LINEAR,
    "none": ACT_LINEAR,
    "linear": ACT_LINEAR,
    "relu": ACT_RELU,
    "argmax": ACT_ARGMAX,
    "gelu": ACT_GELU,
    "silu": ACT_SILU,
}

_REQ_FMT = "<IIIIII"
_PING_RESP_FMT = "<IIIIII"
_PING_RESP_SIZE = struct.calcsize(_PING_RESP_FMT)
_STATUS_RESP_FMT = "<IIII"
_STATUS_RESP_SIZE = struct.calcsize(_STATUS_RESP_FMT)
_EXEC_RESP_FMT = "<IIII"
_EXEC_RESP_SIZE = struct.calcsize(_EXEC_RESP_FMT)
_GRAPH_OP_FMT = "<IIII"


def _recv_exact(sock: socket.socket, n: int) -> bytes:
    buf = bytearray(n)
    mv = memoryview(buf)
    got = 0
    while got < n:
        r = sock.recv_into(mv[got:], n - got)
        if r <= 0:
            raise ConnectionError(f"Socket closed while reading {n - got} remaining bytes")
        got += r
    return bytes(buf)


@dataclass
class PingInfo:
    hw_version: int
    max_batch: int
    weight_count: int
    cma_total_mb: float
    cma_used_mb: float


@dataclass
class DeviceTelemetry:
    total_ops: int = 0
    total_graph_ops: int = 0
    total_batch_items: int = 0
    total_board_us: int = 0
    total_wall_ms: float = 0.0
    total_weight_bytes_read: int = 0
    total_eff_weight_bytes: int = 0
    total_q8_equiv_weight_bytes: int = 0
    total_bytes_tx: int = 0
    total_bytes_rx: int = 0
    cma_used_mb: float = 0.0

    @property
    def eff_weight_bw_gbps(self) -> float:
        if self.total_board_us <= 0:
            return 0.0
        return (self.total_weight_bytes_read / 1e9) / (self.total_board_us / 1e6)

    @property
    def eff_reuse_bw_gbps(self) -> float:
        if self.total_board_us <= 0:
            return 0.0
        return (self.total_eff_weight_bytes / 1e9) / (self.total_board_us / 1e6)

    @property
    def equiv_q8_reuse_bw_gbps(self) -> float:
        if self.total_board_us <= 0:
            return 0.0
        return (self.total_q8_equiv_weight_bytes / 1e9) / (self.total_board_us / 1e6)


class FutureTensor:
    """Handle to an in-flight asynchronous FPGA tensor operation."""

    def __init__(self, future: Future) -> None:
        self._future = future

    def done(self) -> bool:
        return self._future.done()

    def wait(self, timeout: float | None = None) -> torch.Tensor:
        return self._future.result(timeout=timeout)


class FpgaDevice:
    """Thread-safe persistent RPC handle to a PYNQ-Z2 v3 B=4 tensor_server."""

    def __init__(
        self,
        host: str = "192.168.2.99",
        port: int = 5001,
        timeout: float = 30.0,
        max_workers: int = 2,
        rx_fp16: bool = False,
    ) -> None:
        self.host = host
        self.port = port
        self.timeout = timeout
        self.rx_fp16 = rx_fp16
        self._sock: socket.socket | None = None
        self._lock = threading.Lock()
        self._executor = ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix="fpga_rpc")
        self._next_handle = 1
        self._next_graph_id = 1
        self._hw_version: int = 0
        self._weight_meta: dict[int, tuple[int, int, int, int, int, str]] = {}
        self._graph_meta: dict[int, tuple[list[tuple[int, int, int, int]], int]] = {}
        self.telemetry = DeviceTelemetry()

    def _ensure_conn(self) -> socket.socket:
        if self._sock is None:
            sock = socket.create_connection((self.host, self.port), timeout=self.timeout)
            sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            self._sock = sock
        return self._sock

    def close(self) -> None:
        with self._lock:
            if self._sock is not None:
                try:
                    self._sock.close()
                except OSError:
                    pass
                self._sock = None
        self._executor.shutdown(wait=False)

    def reset_telemetry(self) -> None:
        self.telemetry = DeviceTelemetry(cma_used_mb=self.telemetry.cma_used_mb)

    def ping(self) -> PingInfo:
        with self._lock:
            sock = self._ensure_conn()
            hdr = struct.pack(_REQ_FMT, TENSOR_MAGIC, TCMD_PING, 0, 0, 0, 0)
            sock.sendall(hdr)
            status, hw_ver, max_b, w_cnt, cma_tot_kb, cma_used_kb = struct.unpack(
                _PING_RESP_FMT, _recv_exact(sock, _PING_RESP_SIZE)
            )
            if status != 0:
                raise RuntimeError(f"FPGA ping failed with status={status}")
            self._hw_version = int(hw_ver)
            self.telemetry.cma_used_mb = cma_used_kb / 1024.0
            return PingInfo(
                hw_version=hw_ver,
                max_batch=max_b,
                weight_count=w_cnt,
                cma_total_mb=cma_tot_kb / 1024.0,
                cma_used_mb=cma_used_kb / 1024.0,
            )

    def reset_pool(self) -> None:
        with self._lock:
            sock = self._ensure_conn()
            hdr = struct.pack(_REQ_FMT, TENSOR_MAGIC, TCMD_RESET_POOL, 0, 0, 0, 0)
            sock.sendall(hdr)
            status, cma_used_kb, _, _ = struct.unpack(
                _STATUS_RESP_FMT, _recv_exact(sock, _STATUS_RESP_SIZE)
            )
            if status != 0:
                raise RuntimeError(f"FPGA reset_pool failed with status={status}")
            self._next_handle = 1
            self._next_graph_id = 1
            self._weight_meta.clear()
            self._graph_meta.clear()
            self.telemetry.cma_used_mb = cma_used_kb / 1024.0

    def load_weight(
        self,
        weight: torch.Tensor,
        bias: torch.Tensor | None = None,
        handle_id: int | None = None,
        precision: str = "q8",
    ) -> tuple[int, int, int, int]:
        """Upload & pin Q8_0 or W4A8 4-channel weight (+ optional FP32 bias) in board CMA pool."""
        is_w4 = precision == "w4"
        if is_w4:
            packed_w, pad_in, pad_out = pack_weight_w4_4ch(weight)
        else:
            packed_w, pad_in, pad_out = pack_weight_q8_4ch(weight)
        _, s_words, w_words = q8_row_words(pad_in)
        q8_equiv_bytes = pad_out * (s_words + w_words) * 8
        orig_out = int(weight.shape[0])
        flags = (TFLAG_HAS_BIAS if bias is not None else 0) | (TFLAG_WEIGHT_W4 if is_w4 else 0)
        has_bias = bias is not None
        bias_bytes = b""
        if bias is not None:
            b_np = np.zeros(pad_out, dtype=np.float32)
            b_src = bias.detach().to(device="cpu", dtype=torch.float32).numpy()
            b_np[:orig_out] = b_src
            bias_bytes = b_np.tobytes()

        with self._lock:
            if handle_id is None:
                handle_id = self._next_handle
                self._next_handle += 1
            sock = self._ensure_conn()
            hdr = struct.pack(_REQ_FMT, TENSOR_MAGIC, TCMD_LOAD_WEIGHT, handle_id, pad_in, pad_out, flags)
            sock.sendall(hdr)
            sock.sendall(packed_w)
            if has_bias:
                sock.sendall(bias_bytes)
            status, cma_used_kb, _, _ = struct.unpack(
                _STATUS_RESP_FMT, _recv_exact(sock, _STATUS_RESP_SIZE)
            )
            if status != 0:
                raise RuntimeError(
                    f"FPGA load_weight failed (status={status}, handle={handle_id}, shape=({pad_out},{pad_in}))"
                )
            self._weight_meta[handle_id] = (pad_in, pad_out, orig_out, len(packed_w), q8_equiv_bytes, precision)
            self.telemetry.cma_used_mb = cma_used_kb / 1024.0
            return handle_id, pad_in, pad_out, orig_out

    def exec_linear(
        self,
        handle_id: int,
        x_2d: torch.Tensor,
        pad_in: int,
        out_f: int,
        act_mode: int = ACT_LINEAR,
        apply_bias: bool = True,
    ) -> torch.Tensor:
        """Execute batched Q8_0 linear (+ optional bias/act/argmax) on PYNQ-Z2 v3."""
        batch_size = int(x_2d.shape[0])
        if batch_size == 0:
            if act_mode == ACT_ARGMAX:
                return torch.empty((0,), dtype=torch.int64)
            return torch.empty((0, out_f), dtype=torch.float32)

        use_fp16 = self.rx_fp16 and act_mode != ACT_ARGMAX
        flags = (1 if apply_bias else 0) | (TFLAG_RX_FP16 if use_fp16 else 0)
        x_payload = pack_input_q8_batch(x_2d, pad_in)
        t0 = time.perf_counter()
        with self._lock:
            sock = self._ensure_conn()
            hdr = struct.pack(
                _REQ_FMT,
                TENSOR_MAGIC,
                TCMD_EXEC_LINEAR,
                handle_id,
                batch_size,
                int(act_mode),
                flags,
            )
            sock.sendall(hdr)
            sock.sendall(x_payload)
            status, elapsed_us, out_bytes, _ = struct.unpack(
                _EXEC_RESP_FMT, _recv_exact(sock, _EXEC_RESP_SIZE)
            )
            if status != 0:
                raise RuntimeError(f"FPGA exec_linear failed (status={status}, handle={handle_id})")
            raw_out = _recv_exact(sock, out_bytes)
        wall_ms = (time.perf_counter() - t0) * 1000.0

        meta = self._weight_meta.get(handle_id)
        if meta is not None:
            pad_out = meta[1]
            w_bytes = meta[3]
            n_tiles = (batch_size + 3) // 4
            self.telemetry.total_weight_bytes_read += w_bytes * n_tiles
            self.telemetry.total_eff_weight_bytes += w_bytes * batch_size
            self.telemetry.total_q8_equiv_weight_bytes += meta[4] * batch_size
        else:
            pad_out = out_f
        self.telemetry.total_ops += 1
        self.telemetry.total_batch_items += batch_size
        self.telemetry.total_board_us += elapsed_us
        self.telemetry.total_wall_ms += wall_ms
        self.telemetry.total_bytes_tx += 24 + len(x_payload)
        self.telemetry.total_bytes_rx += 16 + out_bytes

        if act_mode == ACT_ARGMAX:
            idx_np = np.frombuffer(raw_out, dtype=np.int32).copy()
            return torch.from_numpy(idx_np).to(dtype=torch.int64)
        out_dtype = np.float16 if use_fp16 else np.float32
        out_np = np.frombuffer(raw_out, dtype=out_dtype).reshape(batch_size, pad_out)
        if out_f != pad_out:
            out_np = out_np[:, :out_f]
        if use_fp16:
            return torch.from_numpy(out_np.astype(np.float32, copy=True))
        return torch.from_numpy(out_np.copy())

    def exec_graph(
        self,
        ops: list[tuple[int, int, int, int]],
        x_2d: torch.Tensor,
        in_f_pad: int,
        final_out_f: int,
    ) -> torch.Tensor:
        """Execute a fused multi-layer subgraph in ONE TCP round-trip.

        Each op tuple is (handle_id, act_mode, apply_bias, residual_add).
        """
        batch_size = int(x_2d.shape[0])
        if batch_size == 0:
            return torch.empty((0, final_out_f), dtype=torch.float32)

        op_bytes = b"".join(struct.pack(_GRAPH_OP_FMT, *op) for op in ops)
        flags = TFLAG_RX_FP16 if self.rx_fp16 else 0
        x_payload = pack_input_q8_batch(x_2d, in_f_pad)
        t0 = time.perf_counter()
        with self._lock:
            sock = self._ensure_conn()
            hdr = struct.pack(
                _REQ_FMT,
                TENSOR_MAGIC,
                TCMD_EXEC_GRAPH,
                batch_size,
                len(ops),
                in_f_pad,
                flags,
            )
            sock.sendall(hdr)
            sock.sendall(op_bytes)
            sock.sendall(x_payload)
            status, elapsed_us, out_bytes, _ = struct.unpack(
                _EXEC_RESP_FMT, _recv_exact(sock, _EXEC_RESP_SIZE)
            )
            if status != 0:
                raise RuntimeError(f"FPGA exec_graph failed (status={status}, ops={len(ops)})")
            raw_out = _recv_exact(sock, out_bytes)
        wall_ms = (time.perf_counter() - t0) * 1000.0

        last_meta = self._weight_meta[ops[-1][0]]
        last_pad_out = last_meta[1]
        n_tiles = (batch_size + 3) // 4
        for op in ops:
            m = self._weight_meta.get(op[0])
            if m is not None:
                self.telemetry.total_weight_bytes_read += m[3] * n_tiles
                self.telemetry.total_eff_weight_bytes += m[3] * batch_size
                self.telemetry.total_q8_equiv_weight_bytes += m[4] * batch_size
        self.telemetry.total_ops += len(ops)
        self.telemetry.total_graph_ops += 1
        self.telemetry.total_batch_items += batch_size
        self.telemetry.total_board_us += elapsed_us
        self.telemetry.total_wall_ms += wall_ms
        self.telemetry.total_bytes_tx += 24 + len(op_bytes) + len(x_payload)
        self.telemetry.total_bytes_rx += 16 + out_bytes

        out_dtype = np.float16 if self.rx_fp16 else np.float32
        out_np = np.frombuffer(raw_out, dtype=out_dtype).reshape(batch_size, last_pad_out)
        if final_out_f != last_pad_out:
            out_np = out_np[:, :final_out_f]
        if self.rx_fp16:
            return torch.from_numpy(out_np.astype(np.float32, copy=True))
        return torch.from_numpy(out_np.copy())

    def register_graph(self, ops: list[tuple[int, int, int, int]], in_f_pad: int) -> int:
        """Persist a fused multi-layer graph descriptor on tensor_server v4+."""
        op_bytes = b"".join(struct.pack(_GRAPH_OP_FMT, *op) for op in ops)
        with self._lock:
            gid = self._next_graph_id
            self._next_graph_id += 1
            sock = self._ensure_conn()
            hdr = struct.pack(_REQ_FMT, TENSOR_MAGIC, TCMD_REGISTER_GRAPH, gid, len(ops), in_f_pad, 0)
            sock.sendall(hdr)
            sock.sendall(op_bytes)
            status, cma_used_kb, _, _ = struct.unpack(
                _STATUS_RESP_FMT, _recv_exact(sock, _STATUS_RESP_SIZE)
            )
            if status != 0:
                raise RuntimeError(f"FPGA register_graph failed (status={status}, gid={gid})")
            self._graph_meta[gid] = (list(ops), int(in_f_pad))
            self.telemetry.cma_used_mb = cma_used_kb / 1024.0
            return gid

    def exec_reg_graph(self, graph_id: int, x_2d: torch.Tensor, final_out_f: int) -> torch.Tensor:
        """Execute a previously registered graph by ID (zero descriptor bytes per call)."""
        batch_size = int(x_2d.shape[0])
        if batch_size == 0:
            return torch.empty((0, final_out_f), dtype=torch.float32)
        ops, in_f_pad = self._graph_meta[graph_id]
        flags = TFLAG_RX_FP16 if self.rx_fp16 else 0
        x_payload = pack_input_q8_batch(x_2d, in_f_pad)
        t0 = time.perf_counter()
        with self._lock:
            sock = self._ensure_conn()
            hdr = struct.pack(_REQ_FMT, TENSOR_MAGIC, TCMD_EXEC_REG_GRAPH, graph_id, batch_size, 0, flags)
            sock.sendall(hdr)
            sock.sendall(x_payload)
            status, elapsed_us, out_bytes, _ = struct.unpack(
                _EXEC_RESP_FMT, _recv_exact(sock, _EXEC_RESP_SIZE)
            )
            if status != 0:
                raise RuntimeError(f"FPGA exec_reg_graph failed (status={status}, gid={graph_id})")
            raw_out = _recv_exact(sock, out_bytes)
        wall_ms = (time.perf_counter() - t0) * 1000.0
        last_pad_out = self._weight_meta[ops[-1][0]][1]
        n_tiles = (batch_size + 3) // 4
        for op in ops:
            m = self._weight_meta.get(op[0])
            if m is not None:
                self.telemetry.total_weight_bytes_read += m[3] * n_tiles
                self.telemetry.total_eff_weight_bytes += m[3] * batch_size
                self.telemetry.total_q8_equiv_weight_bytes += m[4] * batch_size
        self.telemetry.total_ops += len(ops)
        self.telemetry.total_graph_ops += 1
        self.telemetry.total_batch_items += batch_size
        self.telemetry.total_board_us += elapsed_us
        self.telemetry.total_wall_ms += wall_ms
        self.telemetry.total_bytes_tx += 24 + len(x_payload)
        self.telemetry.total_bytes_rx += 16 + out_bytes
        out_dtype = np.float16 if self.rx_fp16 else np.float32
        out_np = np.frombuffer(raw_out, dtype=out_dtype).reshape(batch_size, last_pad_out)
        if final_out_f != last_pad_out:
            out_np = out_np[:, :final_out_f]
        if self.rx_fp16:
            return torch.from_numpy(out_np.astype(np.float32, copy=True))
        return torch.from_numpy(out_np.copy())

    def submit_async(self, fn, *args, **kwargs) -> FutureTensor:
        return FutureTensor(self._executor.submit(fn, *args, **kwargs))

    def cma_free_mb(self) -> float:
        info = self.ping()
        return max(0.0, info.cma_total_mb - info.cma_used_mb)
