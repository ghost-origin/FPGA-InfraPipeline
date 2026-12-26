"""Persistent Gigabit TCP client and async FutureTensor for PYNQ-Z2 v4 tensor_server."""

from __future__ import annotations

import socket
import struct
import threading
import time
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch

from .exceptions import (
    FpgaConfigError,
    FpgaConnectionError,
    FpgaInvalidHandleError,
    raise_for_status,
)
from .quant import (
    pack_input_q8_batch,
    pack_input_q8_view,
    pack_weight_q8_4ch,
    pack_weight_q8_g16,
    pack_weight_w4_4ch,
    q8_row_words,
)

TENSOR_MAGIC = 0x46504741

TCMD_PING = 1
TCMD_RESET_POOL = 2
TCMD_LOAD_WEIGHT = 3
TCMD_EXEC_LINEAR = 4
TCMD_EXEC_GRAPH = 5
TCMD_REGISTER_GRAPH = 6
TCMD_EXEC_REG_GRAPH = 7
TCMD_LOAD_COMPACT_W = 8
TCMD_LOAD_LAYERNORM = 9
TCMD_REGISTER_COMPACT_GRAPH = 10
TCMD_EXEC_COMPACT_GRAPH = 11
TCMD_QUERY_CAPS = 12
TCMD_UNIMER_LOAD = 13
TCMD_UNIMER_DECODE_B4 = 14

UFLAG_USE_FPGA = 0x1
UFLAG_IN_FP16 = 0x2

TCAP_W4_COMPACT = 0x1
TCAP_NEON_FP16 = 0x2
TCAP_OUT_Q8_CHAIN = 0x4
TCAP_STREAM_RECV = 0x8
TCAP_UNIMER_CB = 0x10

TFLAG_HAS_BIAS = 0x1
TFLAG_WEIGHT_W4 = 0x2
TFLAG_RX_FP16 = 0x2
TFLAG_TX_FP16 = 0x4

COP_LINEAR = 1
COP_LAYERNORM = 2
CFLAG_APPLY_BIAS = 0x1
CFLAG_SAVE_RESIDUAL = 0x2
CFLAG_ADD_SAVED_RESIDUAL = 0x4

CEXEC_AUTO = 0
CEXEC_FORCE_PS = 1
CEXEC_FORCE_PL = 2

CEXEC_MAP = {
    "auto": CEXEC_AUTO,
    "ps": CEXEC_FORCE_PS,
    "pl": CEXEC_FORCE_PL,
}

ACT_LINEAR = 0
ACT_RELU = 1
ACT_ARGMAX = 2
ACT_GELU = 3
ACT_SILU = 4

VALID_PRECISIONS = ("q8", "w4")

ACT_MAP = {
    None: ACT_LINEAR,
    "none": ACT_LINEAR,
    "linear": ACT_LINEAR,
    "relu": ACT_RELU,
    "argmax": ACT_ARGMAX,
    "gelu": ACT_GELU,
    "silu": ACT_SILU,
}


def validate_precision(precision: str) -> str:
    """Validate weight quantization format."""
    if precision not in VALID_PRECISIONS:
        raise FpgaConfigError(
            f"Unsupported precision {precision!r}; expected one of {VALID_PRECISIONS}"
        )
    return precision


def resolve_act_mode(act: str | None) -> int:
    """Validate and translate an activation name into its PL mode code."""
    if act not in ACT_MAP:
        raise FpgaConfigError(
            f"Unsupported activation {act!r}; expected one of {tuple(ACT_MAP.keys())}"
        )
    return ACT_MAP[act]


def resolve_exec_mode(exec_mode: str) -> int:
    """Validate and translate a compact dispatch mode into its protocol code."""
    if exec_mode not in CEXEC_MAP:
        raise FpgaConfigError(
            f"Unsupported exec_mode {exec_mode!r}; expected one of {tuple(CEXEC_MAP.keys())}"
        )
    return CEXEC_MAP[exec_mode]


_REQ_FMT = "<IIIIII"
_PING_RESP_FMT = "<IIIIII"
_PING_RESP_SIZE = struct.calcsize(_PING_RESP_FMT)
_STATUS_RESP_FMT = "<IIII"
_STATUS_RESP_SIZE = struct.calcsize(_STATUS_RESP_FMT)
_EXEC_RESP_FMT = "<IIII"
_EXEC_RESP_SIZE = struct.calcsize(_EXEC_RESP_FMT)
_UNIMER_RESP_FMT = "<IIIIII"
_UNIMER_RESP_SIZE = struct.calcsize(_UNIMER_RESP_FMT)
_GRAPH_OP_FMT = "<IIII"


def _recv_exact_into(sock: socket.socket, mv: memoryview) -> None:
    n = len(mv)
    got = 0
    while got < n:
        r = sock.recv_into(mv[got:], n - got)
        if r <= 0:
            raise ConnectionError(f"Socket closed while reading {n - got} remaining bytes")
        got += r


def _recv_exact(sock: socket.socket, n: int) -> bytes:
    buf = bytearray(n)
    _recv_exact_into(sock, memoryview(buf))
    return bytes(buf)


def _recv_output_tensor(
    sock: socket.socket,
    out_bytes: int,
    batch_size: int,
    pad_out: int,
    out_f: int,
    use_fp16: bool,
) -> torch.Tensor:
    """Zero-copy recv_into directly into PyTorch tensor storage (preserves FP16 directly)."""
    torch_dtype = torch.float16 if use_fp16 else torch.float32
    elem_bytes = 2 if use_fp16 else 4
    expected = batch_size * pad_out * elem_bytes
    if out_bytes != expected:
        raw = bytearray(out_bytes)
        _recv_exact_into(sock, memoryview(raw))
        np_dt = np.float16 if use_fp16 else np.float32
        arr = np.frombuffer(raw, dtype=np_dt).reshape(batch_size, pad_out)
        if out_f != pad_out:
            arr = np.ascontiguousarray(arr[:, :out_f])
        return torch.from_numpy(arr.copy())
    t = torch.empty((batch_size, pad_out), dtype=torch_dtype)
    mv = memoryview(t.numpy()).cast("B")
    _recv_exact_into(sock, mv)
    if out_f != pad_out:
        return t[:, :out_f].contiguous()
    return t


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
    total_unimer_board_us: int = 0
    total_pl_us: int = 0
    total_ps_us: int = 0
    total_overlap_us: int = 0
    total_unimer_batches: int = 0
    total_unimer_steps: int = 0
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


@dataclass
class CapsInfo:
    hw_version: int
    max_batch: int
    cap_flags: int
    cma_free_mb: float
    bias_free_kb: float


class FutureTensor:
    """Handle to an in-flight asynchronous FPGA tensor operation."""

    def __init__(self, future: Future) -> None:
        self._future = future

    def done(self) -> bool:
        return self._future.done()

    def wait(self, timeout: float | None = None) -> torch.Tensor:
        return self._future.result(timeout=timeout)


class _PriorityBoardLock:
    """Strict priority mutex: short S2 FPGA ops always preempt queued S3 decoder waves."""

    def __init__(self) -> None:
        self._cond = threading.Condition(threading.Lock())
        self._owner: int | None = None
        self._hi_waiters = 0
        self._hi_sessions = 0
        self._session_tids: dict[int, bool] = {}

    def acquire(self, high_prio: bool = True) -> None:
        tid = threading.get_ident()
        with self._cond:
            if high_prio:
                self._hi_waiters += 1
                try:
                    while self._owner is not None:
                        self._cond.wait()
                    self._owner = tid
                    if tid in self._session_tids and not self._session_tids[tid]:
                        self._session_tids[tid] = True
                        self._hi_sessions += 1
                finally:
                    self._hi_waiters -= 1
            else:
                while self._owner is not None or self._hi_waiters > 0 or self._hi_sessions > 0:
                    self._cond.wait()
                self._owner = tid

    def release(self) -> None:
        with self._cond:
            self._owner = None
            self._cond.notify_all()

    def locked(self) -> bool:
        return self._owner is not None

    def __enter__(self) -> None:
        self.acquire(high_prio=True)

    def __exit__(self, *args) -> None:
        self.release()

    def high_priority_session(self):
        """Lazy-armed S2 chunk guard: arms on first FPGA op so Agg->FPN->RT-DETR completes atomically."""
        lock = self

        class _HiSessionCtx:
            def __enter__(self_c) -> None:
                tid = threading.get_ident()
                with lock._cond:
                    lock._session_tids[tid] = False

            def __exit__(self_c, *a) -> None:
                tid = threading.get_ident()
                with lock._cond:
                    armed = lock._session_tids.pop(tid, False)
                    if armed:
                        lock._hi_sessions = max(0, lock._hi_sessions - 1)
                        lock._cond.notify_all()

        return _HiSessionCtx()

    def low_priority(self):
        lock = self

        class _LowCtx:
            def __enter__(self_c) -> None:
                lock.acquire(high_prio=False)

            def __exit__(self_c, *a) -> None:
                lock.release()

        return _LowCtx()


class FpgaDevice:
    """Thread-safe persistent RPC handle to a PYNQ-Z2 v4 dual-precision tensor_server."""

    def __init__(
        self,
        host: str = "192.168.2.99",
        port: int = 5001,
        timeout: float = 30.0,
        max_workers: int = 2,
        rx_fp16: bool = False,
        rx_fp16_min_elems: int = 32768,
    ) -> None:
        self.host = host
        self.port = port
        self.timeout = timeout
        self.rx_fp16 = rx_fp16
        self.rx_fp16_min_elems = int(rx_fp16_min_elems)
        self._sock: socket.socket | None = None
        self._lock = _PriorityBoardLock()
        self._executor = ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix="fpga_rpc")
        self._closed = False
        self._pool_epoch = 0
        self._next_handle = 1
        self._next_graph_id = 1
        self._hw_version: int = 0
        self._inflight_start: float | None = None
        self._live_board_high_ms: float = 0.0
        self._weight_meta: dict[int, tuple[int, int, int, int, int, str]] = {}
        self._graph_meta: dict[int, tuple[list[tuple[int, int, int, int]], int]] = {}
        self._next_compact_w = 1
        self._next_compact_ln = 1
        self._next_compact_graph = 1
        self._compact_w_meta: dict[int, tuple[int, int, int]] = {}
        self._compact_ln_meta: dict[int, int] = {}
        self._compact_graph_meta: dict[int, tuple[list[tuple[int, int, int, int]], int, int]] = {}
        self._tx_buf = bytearray(65536)
        self._ephemeral_w: dict[tuple[int, int, str, int], int] = {}
        self._ephemeral_g: dict[tuple[Any, ...], int] = {}
        self._ephemeral_cw: dict[tuple[Any, ...], int] = {}
        self._ephemeral_cln: dict[tuple[Any, ...], int] = {}
        self._ephemeral_cg: dict[tuple[Any, ...], int] = {}
        self.telemetry = DeviceTelemetry()

    @property
    def hw_version(self) -> int:
        return self._hw_version

    @property
    def pool_epoch(self) -> int:
        return self._pool_epoch

    @property
    def closed(self) -> bool:
        return self._closed

    def __enter__(self) -> "FpgaDevice":
        if self._closed:
            raise FpgaConnectionError("FpgaDevice is closed")
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def _use_rx_fp16(self, batch_size: int, out_f: int) -> bool:
        return bool(self.rx_fp16 and (batch_size * out_f >= self.rx_fp16_min_elems))

    def _drop_conn_locked(self) -> None:
        if self._sock is not None:
            try:
                self._sock.close()
            except OSError:
                pass
            self._sock = None

    def _ensure_conn(self) -> socket.socket:
        if self._closed:
            raise FpgaConnectionError("FpgaDevice is closed")
        if self._sock is None:
            try:
                sock = socket.create_connection((self.host, self.port), timeout=self.timeout)
                sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            except OSError as exc:
                raise FpgaConnectionError(
                    f"Failed to connect to PYNQ-Z2 at {self.host}:{self.port}: {exc}"
                ) from exc
            self._sock = sock
        return self._sock

    def _send_frame(self, sock: socket.socket, hdr: bytes, *parts: bytes | memoryview | np.ndarray) -> int:
        """Coalesce header + payload into one sendall() to avoid split TCP packets."""
        views = [memoryview(p).cast("B") for p in parts if len(p) > 0]
        total = len(hdr) + sum(len(v) for v in views)
        if total <= 262144:
            if len(self._tx_buf) < total:
                self._tx_buf = bytearray(total)
            mv = memoryview(self._tx_buf)
            off = len(hdr)
            mv[:off] = hdr
            for v in views:
                end = off + len(v)
                mv[off:end] = v
                off = end
            sock.sendall(mv[:total])
            return total
        sock.sendall(hdr)
        for v in views:
            sock.sendall(v)
        return total

    def get_ephemeral_weight_handle(
        self, pad_in: int, pad_out: int, precision: str, slot_idx: int = 0
    ) -> int:
        key = (int(pad_in), int(pad_out), validate_precision(precision), int(slot_idx))
        with self._lock:
            hid = self._ephemeral_w.get(key)
            if hid is None:
                hid = self._next_handle
                self._next_handle += 1
                self._ephemeral_w[key] = hid
            return hid

    def get_ephemeral_graph_id(self, sig: tuple[Any, ...]) -> int:
        with self._lock:
            gid = self._ephemeral_g.get(sig)
            if gid is None:
                gid = self._next_graph_id
                self._next_graph_id += 1
                self._ephemeral_g[sig] = gid
            return gid

    def get_ephemeral_compact_handle(self, kind: str, sig: tuple[Any, ...]) -> int:
        with self._lock:
            if kind == "w":
                tbl, attr = self._ephemeral_cw, "_next_compact_w"
            elif kind == "ln":
                tbl, attr = self._ephemeral_cln, "_next_compact_ln"
            else:
                tbl, attr = self._ephemeral_cg, "_next_compact_graph"
            hid = tbl.get(sig)
            if hid is None:
                hid = getattr(self, attr)
                setattr(self, attr, hid + 1)
                tbl[sig] = hid
            return hid

    def close(self) -> None:
        with self._lock:
            self._closed = True
            self._drop_conn_locked()
        self._executor.shutdown(wait=False)

    def reset_telemetry(self) -> None:
        with self._lock:
            self._live_board_high_ms = 0.0
            self.telemetry = DeviceTelemetry(cma_used_mb=self.telemetry.cma_used_mb)

    def ping(self) -> PingInfo:
        with self._lock:
            sock = self._ensure_conn()
            hdr = struct.pack(_REQ_FMT, TENSOR_MAGIC, TCMD_PING, 0, 0, 0, 0)
            try:
                sock.sendall(hdr)
                status, hw_ver, max_b, w_cnt, cma_tot_kb, cma_used_kb = struct.unpack(
                    _PING_RESP_FMT, _recv_exact(sock, _PING_RESP_SIZE)
                )
            except (OSError, ConnectionError) as exc:
                self._drop_conn_locked()
                raise FpgaConnectionError(f"FPGA ping transport failed: {exc}") from exc
            raise_for_status(status, "FPGA ping failed")
            self._hw_version = int(hw_ver)
            self.telemetry.cma_used_mb = cma_used_kb / 1024.0
            return PingInfo(
                hw_version=hw_ver,
                max_batch=max_b,
                weight_count=w_cnt,
                cma_total_mb=cma_tot_kb / 1024.0,
                cma_used_mb=cma_used_kb / 1024.0,
            )

    def query_caps(self) -> CapsInfo:
        """Query v6 server capability bitmask and free CMA / bias pool budgets."""
        with self._lock:
            sock = self._ensure_conn()
            hdr = struct.pack(_REQ_FMT, TENSOR_MAGIC, TCMD_QUERY_CAPS, 0, 0, 0, 0)
            try:
                sock.sendall(hdr)
                status, hw_ver, max_b, cap_flags, cma_free_kb, bias_free_kb = struct.unpack(
                    _PING_RESP_FMT, _recv_exact(sock, _PING_RESP_SIZE)
                )
            except (OSError, ConnectionError) as exc:
                self._drop_conn_locked()
                raise FpgaConnectionError(f"FPGA query_caps transport failed: {exc}") from exc
            raise_for_status(status, "FPGA query_caps failed")
            self._hw_version = int(hw_ver)
            return CapsInfo(
                hw_version=hw_ver,
                max_batch=max_b,
                cap_flags=cap_flags,
                cma_free_mb=cma_free_kb / 1024.0,
                bias_free_kb=float(bias_free_kb),
            )

    def reset_pool(self) -> None:
        with self._lock:
            sock = self._ensure_conn()
            hdr = struct.pack(_REQ_FMT, TENSOR_MAGIC, TCMD_RESET_POOL, 0, 0, 0, 0)
            try:
                sock.sendall(hdr)
                status, cma_used_kb, _, _ = struct.unpack(
                    _STATUS_RESP_FMT, _recv_exact(sock, _STATUS_RESP_SIZE)
                )
            except (OSError, ConnectionError) as exc:
                self._drop_conn_locked()
                raise FpgaConnectionError(f"FPGA reset_pool transport failed: {exc}") from exc
            raise_for_status(status, "FPGA reset_pool failed")
            self._pool_epoch += 1
            self._next_handle = 1
            self._next_graph_id = 1
            self._weight_meta.clear()
            self._graph_meta.clear()
            self._next_compact_w = 1
            self._next_compact_ln = 1
            self._next_compact_graph = 1
            self._compact_w_meta.clear()
            self._compact_ln_meta.clear()
            self._compact_graph_meta.clear()
            self._ephemeral_w.clear()
            self._ephemeral_g.clear()
            self._ephemeral_cw.clear()
            self._ephemeral_cln.clear()
            self._ephemeral_cg.clear()
            self.telemetry.cma_used_mb = cma_used_kb / 1024.0

    def load_weight(
        self,
        weight: torch.Tensor,
        bias: torch.Tensor | None = None,
        handle_id: int | None = None,
        precision: str = "q8",
    ) -> tuple[int, int, int, int]:
        """Upload & pin Q8_0 or W4A8 4-channel weight (+ optional FP32 bias) in board CMA pool."""
        precision = validate_precision(precision)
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
            try:
                sock.sendall(hdr)
                sock.sendall(packed_w)
                if has_bias:
                    sock.sendall(bias_bytes)
                status, cma_used_kb, _, _ = struct.unpack(
                    _STATUS_RESP_FMT, _recv_exact(sock, _STATUS_RESP_SIZE)
                )
            except (OSError, ConnectionError) as exc:
                self._drop_conn_locked()
                raise FpgaConnectionError(f"FPGA load_weight transport failed: {exc}") from exc
            raise_for_status(
                status,
                f"FPGA load_weight failed handle={handle_id} shape=({pad_out},{pad_in})",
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
        expected_epoch: int | None = None,
    ) -> torch.Tensor:
        """Execute batched Q8_0 or W4A8 linear on PYNQ-Z2 v4."""
        batch_size = int(x_2d.shape[0])
        if batch_size == 0:
            if act_mode == ACT_ARGMAX:
                return torch.empty((0,), dtype=torch.int64)
            return torch.empty((0, out_f), dtype=torch.float32)

        use_fp16 = self._use_rx_fp16(batch_size, out_f) and act_mode != ACT_ARGMAX
        flags = (1 if apply_bias else 0) | (TFLAG_RX_FP16 if use_fp16 else 0)
        x_view = pack_input_q8_view(x_2d, pad_in)
        with self._lock:
            t0 = time.perf_counter()
            if expected_epoch is not None and expected_epoch != self._pool_epoch:
                raise FpgaInvalidHandleError(
                    f"Stale weight handle={handle_id}: epoch {expected_epoch} != {self._pool_epoch}"
                )
            sock = self._ensure_conn()
            hdr = struct.pack(
                _REQ_FMT, TENSOR_MAGIC, TCMD_EXEC_LINEAR, handle_id, batch_size, int(act_mode), flags
            )
            meta = self._weight_meta.get(handle_id)
            pad_out = meta[1] if meta is not None else out_f
            try:
                tx_bytes = self._send_frame(sock, hdr, x_view)
                status, elapsed_us, out_bytes, _ = struct.unpack(
                    _EXEC_RESP_FMT, _recv_exact(sock, _EXEC_RESP_SIZE)
                )
                raise_for_status(status, f"FPGA exec_linear failed handle={handle_id}")
                if act_mode == ACT_ARGMAX:
                    raw_out = _recv_exact(sock, out_bytes)
                    out_t = torch.from_numpy(np.frombuffer(raw_out, dtype=np.int32).copy()).to(dtype=torch.int64)
                else:
                    out_t = _recv_output_tensor(sock, out_bytes, batch_size, pad_out, out_f, use_fp16)
            except (OSError, ConnectionError) as exc:
                self._drop_conn_locked()
                raise FpgaConnectionError(f"FPGA exec_linear transport failed: {exc}") from exc
            wall_ms = (time.perf_counter() - t0) * 1000.0
            if meta is not None:
                w_bytes = meta[3]
                n_tiles = (batch_size + 3) // 4
                self.telemetry.total_weight_bytes_read += w_bytes * n_tiles
                self.telemetry.total_eff_weight_bytes += w_bytes * batch_size
                self.telemetry.total_q8_equiv_weight_bytes += meta[4] * batch_size
            self.telemetry.total_ops += 1
            self.telemetry.total_batch_items += batch_size
            self.telemetry.total_board_us += elapsed_us
            self.telemetry.total_wall_ms += wall_ms
            self.telemetry.total_bytes_tx += tx_bytes
            self.telemetry.total_bytes_rx += 16 + out_bytes
        return out_t

    def exec_graph(
        self,
        ops: list[tuple[int, int, int, int]],
        x_2d: torch.Tensor,
        in_f_pad: int,
        final_out_f: int,
        expected_epoch: int | None = None,
    ) -> torch.Tensor:
        """Execute a fused multi-layer subgraph in ONE TCP round-trip."""
        batch_size = int(x_2d.shape[0])
        if batch_size == 0:
            return torch.empty((0, final_out_f), dtype=torch.float32)

        op_bytes = b"".join(struct.pack(_GRAPH_OP_FMT, *op) for op in ops)
        use_fp16 = self._use_rx_fp16(batch_size, final_out_f)
        flags = TFLAG_RX_FP16 if use_fp16 else 0
        x_view = pack_input_q8_view(x_2d, in_f_pad)
        with self._lock:
            t0 = time.perf_counter()
            if expected_epoch is not None and expected_epoch != self._pool_epoch:
                raise FpgaInvalidHandleError(
                    f"Stale graph handles: epoch {expected_epoch} != {self._pool_epoch}"
                )
            sock = self._ensure_conn()
            hdr = struct.pack(
                _REQ_FMT, TENSOR_MAGIC, TCMD_EXEC_GRAPH, batch_size, len(ops), in_f_pad, flags
            )
            last_meta = self._weight_meta.get(ops[-1][0])
            last_pad_out = last_meta[1] if last_meta is not None else final_out_f
            try:
                tx_bytes = self._send_frame(sock, hdr, op_bytes, x_view)
                status, elapsed_us, out_bytes, _ = struct.unpack(
                    _EXEC_RESP_FMT, _recv_exact(sock, _EXEC_RESP_SIZE)
                )
                raise_for_status(status, f"FPGA exec_graph failed ops={len(ops)}")
                out_t = _recv_output_tensor(
                    sock, out_bytes, batch_size, last_pad_out, final_out_f, use_fp16
                )
            except (OSError, ConnectionError) as exc:
                self._drop_conn_locked()
                raise FpgaConnectionError(f"FPGA exec_graph transport failed: {exc}") from exc
            wall_ms = (time.perf_counter() - t0) * 1000.0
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
            self.telemetry.total_bytes_tx += tx_bytes
            self.telemetry.total_bytes_rx += 16 + out_bytes
        return out_t

    def register_graph(
        self, ops: list[tuple[int, int, int, int]], in_f_pad: int, graph_id: int | None = None
    ) -> int:
        """Persist a fused multi-layer graph descriptor on tensor_server v4+."""
        if not ops:
            raise FpgaConfigError("register_graph requires at least one op descriptor")
        op_bytes = b"".join(struct.pack(_GRAPH_OP_FMT, *op) for op in ops)
        with self._lock:
            if graph_id is None:
                gid = self._next_graph_id
                self._next_graph_id += 1
            else:
                gid = int(graph_id)
            sock = self._ensure_conn()
            hdr = struct.pack(_REQ_FMT, TENSOR_MAGIC, TCMD_REGISTER_GRAPH, gid, len(ops), in_f_pad, 0)
            try:
                self._send_frame(sock, hdr, op_bytes)
                status, cma_used_kb, _, _ = struct.unpack(
                    _STATUS_RESP_FMT, _recv_exact(sock, _STATUS_RESP_SIZE)
                )
            except (OSError, ConnectionError) as exc:
                self._drop_conn_locked()
                raise FpgaConnectionError(f"FPGA register_graph transport failed: {exc}") from exc
            raise_for_status(status, f"FPGA register_graph failed gid={gid}")
            self._graph_meta[gid] = (list(ops), int(in_f_pad))
            self.telemetry.cma_used_mb = cma_used_kb / 1024.0
            return gid

    def exec_reg_graph(
        self,
        graph_id: int,
        x_2d: torch.Tensor,
        final_out_f: int,
        expected_epoch: int | None = None,
    ) -> torch.Tensor:
        """Execute a previously registered graph by ID (zero descriptor bytes per call)."""
        batch_size = int(x_2d.shape[0])
        if batch_size == 0:
            return torch.empty((0, final_out_f), dtype=torch.float32)
        if expected_epoch is not None and expected_epoch != self._pool_epoch:
            raise FpgaInvalidHandleError(
                f"Stale graph_id={graph_id}: epoch {expected_epoch} != {self._pool_epoch}"
            )
        meta = self._graph_meta.get(graph_id)
        if meta is None:
            raise FpgaInvalidHandleError(f"Unknown or cleared graph_id={graph_id}")
        _, in_f_pad = meta
        use_fp16 = self._use_rx_fp16(batch_size, final_out_f)
        flags = TFLAG_RX_FP16 if use_fp16 else 0
        x_view = pack_input_q8_view(x_2d, in_f_pad)
        with self._lock:
            t0 = time.perf_counter()
            if expected_epoch is not None and expected_epoch != self._pool_epoch:
                raise FpgaInvalidHandleError(
                    f"Stale graph_id={graph_id}: epoch {expected_epoch} != {self._pool_epoch}"
                )
            meta = self._graph_meta.get(graph_id)
            if meta is None:
                raise FpgaInvalidHandleError(f"Unknown or cleared graph_id={graph_id}")
            ops, _ = meta
            sock = self._ensure_conn()
            hdr = struct.pack(_REQ_FMT, TENSOR_MAGIC, TCMD_EXEC_REG_GRAPH, graph_id, batch_size, 0, flags)
            last_meta = self._weight_meta.get(ops[-1][0])
            last_pad_out = last_meta[1] if last_meta is not None else final_out_f
            try:
                tx_bytes = self._send_frame(sock, hdr, x_view)
                status, elapsed_us, out_bytes, _ = struct.unpack(
                    _EXEC_RESP_FMT, _recv_exact(sock, _EXEC_RESP_SIZE)
                )
                raise_for_status(status, f"FPGA exec_reg_graph failed gid={graph_id}")
                out_t = _recv_output_tensor(
                    sock, out_bytes, batch_size, last_pad_out, final_out_f, use_fp16
                )
            except (OSError, ConnectionError) as exc:
                self._drop_conn_locked()
                raise FpgaConnectionError(f"FPGA exec_reg_graph transport failed: {exc}") from exc
            wall_ms = (time.perf_counter() - t0) * 1000.0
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
            self.telemetry.total_bytes_tx += tx_bytes
            self.telemetry.total_bytes_rx += 16 + out_bytes
        return out_t

    def submit_async(self, fn, *args, **kwargs) -> FutureTensor:
        if self._closed:
            raise FpgaConnectionError("FpgaDevice is closed")
        return FutureTensor(self._executor.submit(fn, *args, **kwargs))

    def load_compact_weight(
        self,
        weight: torch.Tensor,
        bias: torch.Tensor | None = None,
        handle_id: int | None = None,
        precision: str = "q8",
    ) -> tuple[int, int, int]:
        """Upload 16-aligned compact linear weight (Q8_0 or PL W4A8 + optional FP32 bias)."""
        prec = validate_precision(precision)
        packed_w, _, out_f = pack_weight_q8_g16(weight)
        in_f = int(weight.shape[1])
        has_bias = bias is not None
        flags = (TFLAG_HAS_BIAS if has_bias else 0) | (TFLAG_WEIGHT_W4 if prec == "w4" else 0)
        bias_bytes = (
            bias.detach().to(device="cpu", dtype=torch.float32).contiguous().numpy().tobytes()
            if has_bias
            else b""
        )
        with self._lock:
            if handle_id is None:
                handle_id = self._next_compact_w
                self._next_compact_w += 1
            sock = self._ensure_conn()
            hdr = struct.pack(_REQ_FMT, TENSOR_MAGIC, TCMD_LOAD_COMPACT_W, handle_id, in_f, out_f, flags)
            try:
                self._send_frame(sock, hdr, packed_w, bias_bytes)
                status, cma_used_kb, _, _ = struct.unpack(
                    _STATUS_RESP_FMT, _recv_exact(sock, _STATUS_RESP_SIZE)
                )
            except (OSError, ConnectionError) as exc:
                self._drop_conn_locked()
                raise FpgaConnectionError(f"FPGA load_compact_weight failed: {exc}") from exc
            raise_for_status(status, f"FPGA load_compact_weight failed handle={handle_id}")
            self.telemetry.cma_used_mb = cma_used_kb / 1024.0
            self._compact_w_meta[handle_id] = (in_f, out_f, len(packed_w))
            return handle_id, in_f, out_f

    def load_layernorm(
        self,
        dim: int,
        eps: float = 1e-5,
        weight: torch.Tensor | None = None,
        bias: torch.Tensor | None = None,
        handle_id: int | None = None,
    ) -> int:
        """Upload LayerNorm parameters for fused v5 compact subgraph execution."""
        has_bias = weight is not None and bias is not None
        if (weight is None) != (bias is None):
            raise FpgaConfigError("LayerNorm weight and bias must both be provided or both None")
        eps_u32 = struct.unpack("<I", struct.pack("<f", float(eps)))[0]
        flags = TFLAG_HAS_BIAS if has_bias else 0
        payload = b""
        if has_bias:
            w_np = weight.detach().to(device="cpu", dtype=torch.float32).contiguous().numpy()
            b_np = bias.detach().to(device="cpu", dtype=torch.float32).contiguous().numpy()
            payload = w_np.tobytes() + b_np.tobytes()
        with self._lock:
            if handle_id is None:
                handle_id = self._next_compact_ln
                self._next_compact_ln += 1
            sock = self._ensure_conn()
            hdr = struct.pack(_REQ_FMT, TENSOR_MAGIC, TCMD_LOAD_LAYERNORM, handle_id, int(dim), eps_u32, flags)
            try:
                sock.sendall(hdr)
                if payload:
                    sock.sendall(payload)
                status, _, _, _ = struct.unpack(
                    _STATUS_RESP_FMT, _recv_exact(sock, _STATUS_RESP_SIZE)
                )
            except (OSError, ConnectionError) as exc:
                self._drop_conn_locked()
                raise FpgaConnectionError(f"FPGA load_layernorm failed: {exc}") from exc
            raise_for_status(status, f"FPGA load_layernorm failed handle={handle_id}")
            self._compact_ln_meta[handle_id] = int(dim)
            return handle_id

    def register_compact_graph(
        self,
        ops: list[tuple[int, int, int, int]],
        in_f: int,
        out_f: int,
        graph_id: int | None = None,
    ) -> int:
        """Register a v5 16-aligned compact subgraph with fused LayerNorm/SiLU/Residual."""
        if not ops:
            raise FpgaConfigError("register_compact_graph requires at least one op")
        op_bytes = b"".join(struct.pack(_GRAPH_OP_FMT, *op) for op in ops)
        with self._lock:
            if graph_id is None:
                gid = self._next_compact_graph
                self._next_compact_graph += 1
            else:
                gid = int(graph_id)
            sock = self._ensure_conn()
            hdr = struct.pack(
                _REQ_FMT, TENSOR_MAGIC, TCMD_REGISTER_COMPACT_GRAPH, gid, len(ops), int(in_f), int(out_f)
            )
            try:
                self._send_frame(sock, hdr, op_bytes)
                status, _, _, _ = struct.unpack(
                    _STATUS_RESP_FMT, _recv_exact(sock, _STATUS_RESP_SIZE)
                )
            except (OSError, ConnectionError) as exc:
                self._drop_conn_locked()
                raise FpgaConnectionError(f"FPGA register_compact_graph failed: {exc}") from exc
            raise_for_status(status, f"FPGA register_compact_graph failed gid={gid}")
            self._compact_graph_meta[gid] = (list(ops), int(in_f), int(out_f))
            return gid

    def exec_compact_graph(
        self,
        graph_id: int,
        x_2d: torch.Tensor,
        expected_epoch: int | None = None,
        tx_fp16: bool = False,
        exec_mode: str = "auto",
    ) -> torch.Tensor:
        """Execute a registered v5 compact subgraph in ONE TCP round-trip."""
        mode_code = resolve_exec_mode(exec_mode)
        batch_size = int(x_2d.shape[0])
        if expected_epoch is not None and expected_epoch != self._pool_epoch:
            raise FpgaInvalidHandleError(f"Stale compact graph_id={graph_id}")
        meta = self._compact_graph_meta.get(graph_id)
        if meta is None:
            raise FpgaInvalidHandleError(f"Unknown compact graph_id={graph_id}")
        ops, _, out_f = meta
        if batch_size == 0:
            return torch.empty((0, out_f), dtype=torch.float32)

        x_np = (
            x_2d.detach()
            .to(device="cpu", dtype=torch.float16 if tx_fp16 else torch.float32)
            .contiguous()
            .numpy()
        )
        use_fp16 = self._use_rx_fp16(batch_size, out_f)
        flags = (TFLAG_RX_FP16 if use_fp16 else 0) | (TFLAG_TX_FP16 if tx_fp16 else 0)
        with self._lock:
            t0 = time.perf_counter()
            if expected_epoch is not None and expected_epoch != self._pool_epoch:
                raise FpgaInvalidHandleError(f"Stale compact graph_id={graph_id}")
            if graph_id not in self._compact_graph_meta:
                raise FpgaInvalidHandleError(f"Unknown compact graph_id={graph_id}")
            sock = self._ensure_conn()
            hdr = struct.pack(_REQ_FMT, TENSOR_MAGIC, TCMD_EXEC_COMPACT_GRAPH, graph_id, batch_size, mode_code, flags)
            try:
                tx_bytes = self._send_frame(sock, hdr, x_np)
                status, elapsed_us, out_bytes, _ = struct.unpack(
                    _EXEC_RESP_FMT, _recv_exact(sock, _EXEC_RESP_SIZE)
                )
                raise_for_status(status, f"FPGA exec_compact_graph gid={graph_id}")
                out_t = _recv_output_tensor(sock, out_bytes, batch_size, out_f, out_f, use_fp16)
            except (OSError, ConnectionError) as exc:
                self._drop_conn_locked()
                raise FpgaConnectionError(f"exec_compact_graph failed: {exc}") from exc
            wall_ms = (time.perf_counter() - t0) * 1000.0
            for op in ops:
                wm = self._compact_w_meta.get(op[1]) if op[0] == COP_LINEAR else None
                if wm is not None:
                    self.telemetry.total_weight_bytes_read += wm[2]
                    self.telemetry.total_eff_weight_bytes += wm[2] * batch_size
                    self.telemetry.total_q8_equiv_weight_bytes += wm[2] * batch_size
            self.telemetry.total_ops += len(ops)
            self.telemetry.total_graph_ops += 1
            self.telemetry.total_batch_items += batch_size
            self.telemetry.total_board_us += elapsed_us
            self.telemetry.total_wall_ms += wall_ms
            self.telemetry.total_bytes_tx += tx_bytes
            self.telemetry.total_bytes_rx += 16 + out_bytes
        return out_t

    def unimer_load(self, model_dir: str, reset_pool: bool = False) -> tuple[float, int, int]:
        """Load pre-packed closed-loop 8L UnimerMBartDecoder + lm_head into PYNQ-Z2 CMA."""
        path_bytes = model_dir.encode("utf-8")
        with self._lock:
            sock = self._ensure_conn()
            hdr = struct.pack(
                _REQ_FMT, TENSOR_MAGIC, TCMD_UNIMER_LOAD, 1 if reset_pool else 0, len(path_bytes), 0, 0
            )
            try:
                self._send_frame(sock, hdr, path_bytes)
                status, cma_used_kb, weight_count, elapsed_us = struct.unpack(
                    _STATUS_RESP_FMT, _recv_exact(sock, _STATUS_RESP_SIZE)
                )
            except (OSError, ConnectionError) as exc:
                self._drop_conn_locked()
                raise FpgaConnectionError(f"FPGA unimer_load failed: {exc}") from exc
            raise_for_status(status, f"FPGA unimer_load failed dir={model_dir}")
            if reset_pool:
                self._pool_epoch += 1
                self._weight_meta.clear()
                self._graph_meta.clear()
                self._compact_w_meta.clear()
                self._compact_graph_meta.clear()
            self.telemetry.cma_used_mb = cma_used_kb / 1024.0
            return self.telemetry.cma_used_mb, weight_count, elapsed_us

    def unimer_decode_b4(
        self, enc_hs: torch.Tensor, max_steps: int = 256, use_fpga: bool = True, in_fp16: bool = True
    ) -> tuple[list[list[int]], dict[str, int | float]]:
        """Run closed-loop 8L UniMERNet decode on PYNQ-Z2 (HEAD + TAIL 2 transfers only)."""
        if enc_hs.ndim != 3 or enc_hs.shape[2] != 768:
            raise FpgaConfigError(f"Expected enc_hs [B, S, 768], got {tuple(enc_hs.shape)}")
        bsz, src_len = int(enc_hs.shape[0]), int(enc_hs.shape[1])
        if bsz < 1 or bsz > 64 or src_len < 1 or src_len > 128:
            raise FpgaConfigError(f"Unsupported bsz={bsz} src_len={src_len}")
        x_np = enc_hs.detach().to("cpu", torch.float16 if in_fp16 else torch.float32).contiguous().numpy()
        flags = (UFLAG_USE_FPGA if use_fpga else 0) | (UFLAG_IN_FP16 if in_fp16 else 0)
        with self._lock.low_priority():
            t0 = time.perf_counter()
            self._inflight_start = t0
            sock = self._ensure_conn()
            hdr = struct.pack(_REQ_FMT, TENSOR_MAGIC, TCMD_UNIMER_DECODE_B4, bsz, src_len, int(max_steps), flags)
            try:
                tx_b = self._send_frame(sock, hdr, x_np)
                st, pl_us, ps_us, tot_us, steps, n_tok = struct.unpack(
                    _UNIMER_RESP_FMT, _recv_exact(sock, _UNIMER_RESP_SIZE)
                )
                raise_for_status(st, "FPGA unimer_decode_b4 failed")
                pay_b = (bsz + n_tok) * 4
                raw = _recv_exact(sock, pay_b)
            except (OSError, ConnectionError) as exc:
                self._drop_conn_locked()
                raise FpgaConnectionError(f"FPGA unimer_decode_b4 failed: {exc}") from exc
            finally:
                self._inflight_start = None
            wall_ms = (time.perf_counter() - t0) * 1000.0
            lens = struct.unpack(f"<{bsz}I", raw[: bsz * 4])
            toks = struct.unpack(f"<{n_tok}i", raw[bsz * 4 :]) if n_tok > 0 else ()
            seqs: list[list[int]] = []
            pos = 0
            for ln in lens:
                seqs.append(list(toks[pos : pos + ln]))
                pos += ln
            ckv_t = bsz * ((src_len + 3) // 4)
            wb = ckv_t * 3_981_312 + steps * 76_377_600
            eff_wb = (bsz * src_len) * 3_981_312 + n_tok * 76_377_600
            eff_qb = (bsz * src_len) * 7_962_624 + n_tok * 109_555_200
            ov_us = min(min(pl_us, ps_us), max(0, pl_us + ps_us - tot_us))
            t = self.telemetry
            t.total_ops += ckv_t * 8 + steps * 49
            t.total_graph_ops += 1
            t.total_batch_items += n_tok
            t.total_board_us += tot_us
            t.total_unimer_board_us += tot_us
            t.total_pl_us += pl_us
            t.total_ps_us += ps_us
            t.total_overlap_us += ov_us
            t.total_unimer_batches += 1
            t.total_unimer_steps += steps
            t.total_wall_ms += wall_ms
            t.total_weight_bytes_read += wb
            t.total_eff_weight_bytes += eff_wb
            t.total_q8_equiv_weight_bytes += eff_qb
            t.total_bytes_tx += tx_b
            t.total_bytes_rx += _UNIMER_RESP_SIZE + pay_b
        return seqs, {
            "pl_us": pl_us, "ps_us": ps_us, "overlap_us": ov_us, "total_us": tot_us, "steps": steps,
            "total_tokens": n_tok, "wall_ms": wall_ms, "tx_bytes": tx_b, "rx_bytes": _UNIMER_RESP_SIZE + pay_b,
        }

    @property
    def is_busy(self) -> bool:
        """True when another pipeline stage currently holds the FPGA board lock."""
        return self._inflight_start is not None or self._lock.locked()

    @property
    def live_board_ms(self) -> float:
        """Monotonic board busy ms including any currently in-flight closed-loop RPC."""
        base = self.telemetry.total_board_us / 1000.0
        st = self._inflight_start
        cur = base + ((time.perf_counter() - st) * 1000.0 if st is not None else 0.0)
        if cur < self._live_board_high_ms and base > 0.0:
            return self._live_board_high_ms
        self._live_board_high_ms = cur
        return cur

    def cma_free_mb(self) -> float:
        info = self.ping()
        return max(0.0, info.cma_total_mb - info.cma_used_mb)
