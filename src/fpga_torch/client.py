"""Persistent Gigabit TCP client for PYNQ-Z2 Q8_0/W4A8 tensor_server."""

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

from .exceptions import FpgaConfigError, FpgaConnectionError, FpgaInvalidHandleError, raise_for_status
from .quant import (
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

UFLAG_USE_FPGA, UFLAG_IN_FP16 = 0x1, 0x2
TCAP_W4_COMPACT, TCAP_NEON_FP16, TCAP_OUT_Q8_CHAIN, TCAP_STREAM_RECV, TCAP_UNIMER_CB = 0x1, 0x2, 0x4, 0x8, 0x10
TFLAG_HAS_BIAS, TFLAG_WEIGHT_W4, TFLAG_RX_FP16, TFLAG_TX_FP16 = 0x1, 0x2, 0x2, 0x4
COP_LINEAR, COP_LAYERNORM = 1, 2
CFLAG_APPLY_BIAS, CFLAG_SAVE_RESIDUAL, CFLAG_ADD_SAVED_RESIDUAL = 0x1, 0x2, 0x4
CEXEC_AUTO, CEXEC_FORCE_PS, CEXEC_FORCE_PL = 0, 1, 2
ACT_LINEAR, ACT_RELU, ACT_ARGMAX, ACT_GELU, ACT_SILU = 0, 1, 2, 3, 4

VALID_PRECISIONS = ("q8", "w4")
CEXEC_MAP = {"auto": CEXEC_AUTO, "ps": CEXEC_FORCE_PS, "pl": CEXEC_FORCE_PL}
ACT_MAP = {
    None: ACT_LINEAR, "none": ACT_LINEAR, "linear": ACT_LINEAR,
    "relu": ACT_RELU, "argmax": ACT_ARGMAX, "gelu": ACT_GELU, "silu": ACT_SILU,
}

_REQ_FMT = "<IIIIII"
_PING_FMT = "<IIIIII"
_STATUS_FMT = "<IIII"
_EXEC_FMT = "<IIII"
_UNIMER_FMT = "<IIIIII"
_OP_FMT = "<IIII"


def validate_precision(precision: str) -> str:
    if precision not in VALID_PRECISIONS:
        raise FpgaConfigError(f"Unsupported precision {precision!r}; expected {VALID_PRECISIONS}")
    return precision


def resolve_act_mode(act: str | None) -> int:
    if act not in ACT_MAP:
        raise FpgaConfigError(f"Unsupported activation {act!r}; expected {tuple(ACT_MAP)}")
    return ACT_MAP[act]


def resolve_exec_mode(exec_mode: str) -> int:
    if exec_mode not in CEXEC_MAP:
        raise FpgaConfigError(f"Unsupported exec_mode {exec_mode!r}; expected {tuple(CEXEC_MAP)}")
    return CEXEC_MAP[exec_mode]


def _recv_exact_into(sock: socket.socket, mv: memoryview) -> None:
    got, total = 0, len(mv)
    while got < total:
        n = sock.recv_into(mv[got:], total - got)
        if n <= 0:
            raise ConnectionError(f"Socket closed with {total - got} bytes remaining")
        got += n


def _recv_exact(sock: socket.socket, n: int) -> bytes:
    buf = bytearray(n)
    _recv_exact_into(sock, memoryview(buf))
    return bytes(buf)


def _recv_output_tensor(
    sock: socket.socket, out_bytes: int, batch_size: int, pad_out: int, out_f: int, use_fp16: bool
) -> torch.Tensor:
    """Zero-copy socket receive directly into PyTorch tensor storage."""
    dtype = torch.float16 if use_fp16 else torch.float32
    expected = batch_size * pad_out * (2 if use_fp16 else 4)
    if out_bytes != expected:
        raw = _recv_exact(sock, out_bytes)
        arr = np.frombuffer(raw, dtype=np.float16 if use_fp16 else np.float32).reshape(batch_size, pad_out)
        return torch.from_numpy(np.ascontiguousarray(arr[:, :out_f]).copy())
    tensor = torch.empty((batch_size, pad_out), dtype=dtype)
    _recv_exact_into(sock, memoryview(tensor.numpy()).cast("B"))
    return tensor[:, :out_f].contiguous() if out_f != pad_out else tensor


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

    def _bw_gbps(self, total_bytes: int) -> float:
        return (total_bytes / 1e9) / (self.total_board_us / 1e6) if self.total_board_us > 0 else 0.0

    @property
    def eff_weight_bw_gbps(self) -> float:
        return self._bw_gbps(self.total_weight_bytes_read)

    @property
    def eff_reuse_bw_gbps(self) -> float:
        return self._bw_gbps(self.total_eff_weight_bytes)

    @property
    def equiv_q8_reuse_bw_gbps(self) -> float:
        return self._bw_gbps(self.total_q8_equiv_weight_bytes)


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

    def __exit__(self, *_args) -> None:
        self.release()

    def high_priority_session(self):
        """Lazy-armed S2 guard: arms on first FPGA op so Agg->FPN->RT-DETR finishes atomically."""
        lock = self

        class _HiSession:
            def __enter__(self_c) -> None:
                with lock._cond:
                    lock._session_tids[threading.get_ident()] = False

            def __exit__(self_c, *_a) -> None:
                with lock._cond:
                    if lock._session_tids.pop(threading.get_ident(), False):
                        lock._hi_sessions = max(0, lock._hi_sessions - 1)
                        lock._cond.notify_all()

        return _HiSession()

    def low_priority(self):
        lock = self

        class _LowCtx:
            def __enter__(self_c) -> None:
                lock.acquire(high_prio=False)

            def __exit__(self_c, *_a) -> None:
                lock.release()

        return _LowCtx()


class FpgaDevice:
    """Thread-safe persistent RPC client for PYNQ-Z2 Q8_0/W4A8 tensor_server."""

    def __init__(
        self,
        host: str = "192.168.2.99",
        port: int = 5001,
        timeout: float = 30.0,
        max_workers: int = 2,
        rx_fp16: bool = False,
        rx_fp16_min_elems: int = 32768,
    ) -> None:
        self.host, self.port, self.timeout = host, port, timeout
        self.rx_fp16, self.rx_fp16_min_elems = rx_fp16, int(rx_fp16_min_elems)
        self._sock: socket.socket | None = None
        self._lock = _PriorityBoardLock()
        self._executor = ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix="fpga_rpc")
        self._closed = False
        self._pool_epoch = 0
        self._hw_version = 0
        self._inflight_start: float | None = None
        self._live_board_high_ms = 0.0
        self._tx_buf = bytearray(65536)
        self._reset_local_state()
        self.telemetry = DeviceTelemetry()

    def _reset_local_state(self) -> None:
        self._next_ids = {"w": 1, "g": 1, "cw": 1, "cln": 1, "cg": 1}
        self._ephemeral: dict[str, dict[Any, int]] = {k: {} for k in self._next_ids}
        self._weight_meta: dict[int, tuple[int, int, int, int, int, str]] = {}
        self._graph_meta: dict[int, tuple[list[tuple[int, int, int, int]], int]] = {}
        self._compact_w_meta: dict[int, tuple[int, int, int]] = {}
        self._compact_ln_meta: dict[int, int] = {}
        self._compact_graph_meta: dict[int, tuple[list[tuple[int, int, int, int]], int, int]] = {}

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

    def __exit__(self, *_exc) -> None:
        self.close()

    def _alloc_id(self, kind: str) -> int:
        val = self._next_ids[kind]
        self._next_ids[kind] = val + 1
        return val

    def _get_ephemeral_id(self, kind: str, key: tuple[Any, ...]) -> int:
        with self._lock:
            tbl = self._ephemeral[kind]
            if key not in tbl:
                tbl[key] = self._alloc_id(kind)
            return tbl[key]

    def get_ephemeral_weight_handle(self, pad_in: int, pad_out: int, precision: str, slot_idx: int = 0) -> int:
        return self._get_ephemeral_id("w", (int(pad_in), int(pad_out), validate_precision(precision), int(slot_idx)))

    def get_ephemeral_graph_id(self, sig: tuple[Any, ...]) -> int:
        return self._get_ephemeral_id("g", sig)

    def get_ephemeral_compact_handle(self, kind: str, sig: tuple[Any, ...]) -> int:
        return self._get_ephemeral_id({"w": "cw", "ln": "cln"}.get(kind, "cg"), sig)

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
                self._sock = sock
            except OSError as exc:
                raise FpgaConnectionError(f"Failed to connect to PYNQ-Z2 at {self.host}:{self.port}: {exc}") from exc
        return self._sock

    def _send_frame(self, sock: socket.socket, hdr: bytes, *parts: Any) -> int:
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
                mv[off : off + len(v)] = v
                off += len(v)
            sock.sendall(mv[:total])
            return total
        sock.sendall(hdr)
        for v in views:
            sock.sendall(v)
        return total

    def _rpc_locked(
        self, cmd: int, a1: int, a2: int, a3: int, a4: int, resp_fmt: str, *parts: Any, label: str = ""
    ) -> tuple[socket.socket, tuple[int, ...], int]:
        sock = self._ensure_conn()
        hdr = struct.pack(_REQ_FMT, TENSOR_MAGIC, cmd, a1, a2, a3, a4)
        try:
            tx_bytes = self._send_frame(sock, hdr, *parts)
            resp = struct.unpack(resp_fmt, _recv_exact(sock, struct.calcsize(resp_fmt)))
        except (OSError, ConnectionError) as exc:
            self._drop_conn_locked()
            raise FpgaConnectionError(f"FPGA {label or cmd} transport failed: {exc}") from exc
        raise_for_status(resp[0], f"FPGA {label or cmd} failed")
        return sock, resp, tx_bytes

    def _check_epoch(self, expected_epoch: int | None, desc: str) -> None:
        if expected_epoch is not None and expected_epoch != self._pool_epoch:
            raise FpgaInvalidHandleError(f"Stale {desc}: epoch {expected_epoch} != {self._pool_epoch}")

    def close(self) -> None:
        with self._lock:
            self._closed = True
            self._drop_conn_locked()
        self._executor.shutdown(wait=False)

    def reset_telemetry(self) -> None:
        with self._lock:
            self._live_board_high_ms = 0.0
            self.telemetry = DeviceTelemetry(cma_used_mb=self.telemetry.cma_used_mb)

    def _record_exec_telemetry(
        self, handles: list[int], batch_size: int, elapsed_us: int, wall_ms: float, tx_b: int, rx_b: int, graph_inc: int = 0
    ) -> None:
        t = self.telemetry
        n_tiles = (batch_size + 3) // 4
        for hid in handles:
            meta = self._weight_meta.get(hid)
            if meta is not None:
                t.total_weight_bytes_read += meta[3] * n_tiles
                t.total_eff_weight_bytes += meta[3] * batch_size
                t.total_q8_equiv_weight_bytes += meta[4] * batch_size
        t.total_ops += len(handles)
        t.total_graph_ops += graph_inc
        t.total_batch_items += batch_size
        t.total_board_us += elapsed_us
        t.total_wall_ms += wall_ms
        t.total_bytes_tx += tx_b
        t.total_bytes_rx += rx_b

    def ping(self) -> PingInfo:
        with self._lock:
            _, (_, hw_ver, max_b, w_cnt, cma_tot_kb, cma_used_kb), _ = self._rpc_locked(
                TCMD_PING, 0, 0, 0, 0, _PING_FMT, label="ping"
            )
            self._hw_version = int(hw_ver)
            self.telemetry.cma_used_mb = cma_used_kb / 1024.0
            return PingInfo(hw_ver, max_b, w_cnt, cma_tot_kb / 1024.0, cma_used_kb / 1024.0)

    def query_caps(self) -> CapsInfo:
        """Query server capability bitmask and free CMA / bias pool budgets."""
        with self._lock:
            _, (_, hw_ver, max_b, cap_flags, cma_free_kb, bias_free_kb), _ = self._rpc_locked(
                TCMD_QUERY_CAPS, 0, 0, 0, 0, _PING_FMT, label="query_caps"
            )
            self._hw_version = int(hw_ver)
            return CapsInfo(hw_ver, max_b, cap_flags, cma_free_kb / 1024.0, float(bias_free_kb))

    def reset_pool(self) -> None:
        with self._lock:
            _, (_, cma_used_kb, _, _), _ = self._rpc_locked(TCMD_RESET_POOL, 0, 0, 0, 0, _STATUS_FMT, label="reset_pool")
            self._pool_epoch += 1
            self._reset_local_state()
            self.telemetry.cma_used_mb = cma_used_kb / 1024.0

    def load_weight(
        self, weight: torch.Tensor, bias: torch.Tensor | None = None, handle_id: int | None = None, precision: str = "q8"
    ) -> tuple[int, int, int, int]:
        """Upload and pin Q8_0 or W4A8 4-channel weight (+ optional FP32 bias) in board CMA."""
        prec = validate_precision(precision)
        is_w4 = prec == "w4"
        packed_w, pad_in, pad_out = pack_weight_w4_4ch(weight) if is_w4 else pack_weight_q8_4ch(weight)
        _, s_words, w_words = q8_row_words(pad_in)
        q8_equiv_bytes = pad_out * (s_words + w_words) * 8
        orig_out = int(weight.shape[0])
        flags = (TFLAG_HAS_BIAS if bias is not None else 0) | (TFLAG_WEIGHT_W4 if is_w4 else 0)
        bias_bytes = b""
        if bias is not None:
            b_np = np.zeros(pad_out, dtype=np.float32)
            b_np[:orig_out] = bias.detach().to(device="cpu", dtype=torch.float32).numpy()
            bias_bytes = b_np.tobytes()
        with self._lock:
            hid = self._alloc_id("w") if handle_id is None else int(handle_id)
            _, (_, cma_used_kb, _, _), _ = self._rpc_locked(
                TCMD_LOAD_WEIGHT, hid, pad_in, pad_out, flags, _STATUS_FMT, packed_w, bias_bytes, label=f"load_weight({hid})"
            )
            self._weight_meta[hid] = (pad_in, pad_out, orig_out, len(packed_w), q8_equiv_bytes, prec)
            self.telemetry.cma_used_mb = cma_used_kb / 1024.0
            return hid, pad_in, pad_out, orig_out

    def _recv_tensor_locked(
        self, sock: socket.socket, out_bytes: int, batch_size: int, pad_out: int, out_f: int, use_fp16: bool, argmax: bool = False
    ) -> torch.Tensor:
        try:
            if argmax:
                return torch.from_numpy(np.frombuffer(_recv_exact(sock, out_bytes), dtype=np.int32).copy()).to(torch.int64)
            return _recv_output_tensor(sock, out_bytes, batch_size, pad_out, out_f, use_fp16)
        except (OSError, ConnectionError) as exc:
            self._drop_conn_locked()
            raise FpgaConnectionError(f"FPGA output receive failed: {exc}") from exc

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
        """Execute batched Q8_0 or W4A8 linear on PYNQ-Z2 PL."""
        batch_size = int(x_2d.shape[0])
        if batch_size == 0:
            return torch.empty((0,), dtype=torch.int64) if act_mode == ACT_ARGMAX else torch.empty((0, out_f), dtype=torch.float32)
        use_fp16 = self._use_rx_fp16(batch_size, out_f) and act_mode != ACT_ARGMAX
        flags = (1 if apply_bias else 0) | (TFLAG_RX_FP16 if use_fp16 else 0)
        x_view = pack_input_q8_view(x_2d, pad_in)
        with self._lock:
            t0 = time.perf_counter()
            self._check_epoch(expected_epoch, f"weight handle={handle_id}")
            meta = self._weight_meta.get(handle_id)
            pad_out = meta[1] if meta is not None else out_f
            sock, (_, elapsed_us, out_bytes, _), tx_b = self._rpc_locked(
                TCMD_EXEC_LINEAR, handle_id, batch_size, int(act_mode), flags, _EXEC_FMT, x_view, label=f"exec_linear({handle_id})"
            )
            out_t = self._recv_tensor_locked(sock, out_bytes, batch_size, pad_out, out_f, use_fp16, argmax=(act_mode == ACT_ARGMAX))
            self._record_exec_telemetry([handle_id], batch_size, elapsed_us, (time.perf_counter() - t0) * 1000.0, tx_b, 16 + out_bytes)
        return out_t

    def exec_graph(
        self, ops: list[tuple[int, int, int, int]], x_2d: torch.Tensor, in_f_pad: int, final_out_f: int, expected_epoch: int | None = None
    ) -> torch.Tensor:
        """Execute a fused multi-layer subgraph in one TCP round-trip."""
        batch_size = int(x_2d.shape[0])
        if batch_size == 0:
            return torch.empty((0, final_out_f), dtype=torch.float32)
        op_bytes = b"".join(struct.pack(_OP_FMT, *op) for op in ops)
        use_fp16 = self._use_rx_fp16(batch_size, final_out_f)
        x_view = pack_input_q8_view(x_2d, in_f_pad)
        with self._lock:
            t0 = time.perf_counter()
            self._check_epoch(expected_epoch, "graph handles")
            last_meta = self._weight_meta.get(ops[-1][0])
            last_pad_out = last_meta[1] if last_meta is not None else final_out_f
            sock, (_, elapsed_us, out_bytes, _), tx_b = self._rpc_locked(
                TCMD_EXEC_GRAPH, batch_size, len(ops), in_f_pad, TFLAG_RX_FP16 if use_fp16 else 0,
                _EXEC_FMT, op_bytes, x_view, label="exec_graph"
            )
            out_t = self._recv_tensor_locked(sock, out_bytes, batch_size, last_pad_out, final_out_f, use_fp16)
            self._record_exec_telemetry([op[0] for op in ops], batch_size, elapsed_us, (time.perf_counter() - t0) * 1000.0, tx_b, 16 + out_bytes, graph_inc=1)
        return out_t

    def register_graph(self, ops: list[tuple[int, int, int, int]], in_f_pad: int, graph_id: int | None = None) -> int:
        """Persist a fused multi-layer graph descriptor on tensor_server."""
        if not ops:
            raise FpgaConfigError("register_graph requires at least one op descriptor")
        op_bytes = b"".join(struct.pack(_OP_FMT, *op) for op in ops)
        with self._lock:
            gid = self._alloc_id("g") if graph_id is None else int(graph_id)
            _, (_, cma_used_kb, _, _), _ = self._rpc_locked(
                TCMD_REGISTER_GRAPH, gid, len(ops), in_f_pad, 0, _STATUS_FMT, op_bytes, label=f"register_graph({gid})"
            )
            self._graph_meta[gid] = (list(ops), int(in_f_pad))
            self.telemetry.cma_used_mb = cma_used_kb / 1024.0
            return gid

    def exec_reg_graph(self, graph_id: int, x_2d: torch.Tensor, final_out_f: int, expected_epoch: int | None = None) -> torch.Tensor:
        """Execute a registered graph by ID with zero descriptor overhead."""
        batch_size = int(x_2d.shape[0])
        if batch_size == 0:
            return torch.empty((0, final_out_f), dtype=torch.float32)
        self._check_epoch(expected_epoch, f"graph_id={graph_id}")
        meta = self._graph_meta.get(graph_id)
        if meta is None:
            raise FpgaInvalidHandleError(f"Unknown or cleared graph_id={graph_id}")
        use_fp16 = self._use_rx_fp16(batch_size, final_out_f)
        x_view = pack_input_q8_view(x_2d, meta[1])
        with self._lock:
            t0 = time.perf_counter()
            self._check_epoch(expected_epoch, f"graph_id={graph_id}")
            ops, _ = self._graph_meta[graph_id]
            last_meta = self._weight_meta.get(ops[-1][0])
            last_pad_out = last_meta[1] if last_meta is not None else final_out_f
            sock, (_, elapsed_us, out_bytes, _), tx_b = self._rpc_locked(
                TCMD_EXEC_REG_GRAPH, graph_id, batch_size, 0, TFLAG_RX_FP16 if use_fp16 else 0,
                _EXEC_FMT, x_view, label=f"exec_reg_graph({graph_id})"
            )
            out_t = self._recv_tensor_locked(sock, out_bytes, batch_size, last_pad_out, final_out_f, use_fp16)
            self._record_exec_telemetry([op[0] for op in ops], batch_size, elapsed_us, (time.perf_counter() - t0) * 1000.0, tx_b, 16 + out_bytes, graph_inc=1)
        return out_t

    def submit_async(self, fn, *args, **kwargs) -> FutureTensor:
        if self._closed:
            raise FpgaConnectionError("FpgaDevice is closed")
        return FutureTensor(self._executor.submit(fn, *args, **kwargs))

    def load_compact_weight(
        self, weight: torch.Tensor, bias: torch.Tensor | None = None, handle_id: int | None = None, precision: str = "q8"
    ) -> tuple[int, int, int]:
        """Upload 16-aligned compact linear weight (Q8_0 or W4A8 + optional FP32 bias)."""
        prec = validate_precision(precision)
        packed_w, _, out_f = pack_weight_q8_g16(weight)
        in_f = int(weight.shape[1])
        flags = (TFLAG_HAS_BIAS if bias is not None else 0) | (TFLAG_WEIGHT_W4 if prec == "w4" else 0)
        bias_bytes = bias.detach().to("cpu", torch.float32).contiguous().numpy().tobytes() if bias is not None else b""
        with self._lock:
            hid = self._alloc_id("cw") if handle_id is None else int(handle_id)
            _, (_, cma_used_kb, _, _), _ = self._rpc_locked(
                TCMD_LOAD_COMPACT_W, hid, in_f, out_f, flags, _STATUS_FMT, packed_w, bias_bytes, label=f"load_compact_weight({hid})"
            )
            self.telemetry.cma_used_mb = cma_used_kb / 1024.0
            self._compact_w_meta[hid] = (in_f, out_f, len(packed_w))
            return hid, in_f, out_f

    def load_layernorm(
        self, dim: int, eps: float = 1e-5, weight: torch.Tensor | None = None, bias: torch.Tensor | None = None, handle_id: int | None = None
    ) -> int:
        """Upload LayerNorm parameters for fused compact subgraph execution."""
        if (weight is None) != (bias is None):
            raise FpgaConfigError("LayerNorm weight and bias must both be provided or both None")
        has_aff = weight is not None and bias is not None
        eps_u32 = struct.unpack("<I", struct.pack("<f", float(eps)))[0]
        payload = (
            weight.detach().to("cpu", torch.float32).contiguous().numpy().tobytes()
            + bias.detach().to("cpu", torch.float32).contiguous().numpy().tobytes()
            if has_aff else b""
        )
        with self._lock:
            hid = self._alloc_id("cln") if handle_id is None else int(handle_id)
            self._rpc_locked(TCMD_LOAD_LAYERNORM, hid, int(dim), eps_u32, TFLAG_HAS_BIAS if has_aff else 0, _STATUS_FMT, payload, label=f"load_layernorm({hid})")
            self._compact_ln_meta[hid] = int(dim)
            return hid

    def register_compact_graph(self, ops: list[tuple[int, int, int, int]], in_f: int, out_f: int, graph_id: int | None = None) -> int:
        """Register a 16-aligned compact subgraph with fused LayerNorm/Act/Residual."""
        if not ops:
            raise FpgaConfigError("register_compact_graph requires at least one op")
        op_bytes = b"".join(struct.pack(_OP_FMT, *op) for op in ops)
        with self._lock:
            gid = self._alloc_id("cg") if graph_id is None else int(graph_id)
            self._rpc_locked(TCMD_REGISTER_COMPACT_GRAPH, gid, len(ops), int(in_f), int(out_f), _STATUS_FMT, op_bytes, label=f"register_compact_graph({gid})")
            self._compact_graph_meta[gid] = (list(ops), int(in_f), int(out_f))
            return gid

    def exec_compact_graph(
        self, graph_id: int, x_2d: torch.Tensor, expected_epoch: int | None = None, tx_fp16: bool = False, exec_mode: str = "auto"
    ) -> torch.Tensor:
        """Execute a registered compact subgraph in one TCP round-trip."""
        mode_code = resolve_exec_mode(exec_mode)
        batch_size = int(x_2d.shape[0])
        self._check_epoch(expected_epoch, f"compact graph_id={graph_id}")
        meta = self._compact_graph_meta.get(graph_id)
        if meta is None:
            raise FpgaInvalidHandleError(f"Unknown compact graph_id={graph_id}")
        ops, _, out_f = meta
        if batch_size == 0:
            return torch.empty((0, out_f), dtype=torch.float32)
        x_np = x_2d.detach().to("cpu", torch.float16 if tx_fp16 else torch.float32).contiguous().numpy()
        use_fp16 = self._use_rx_fp16(batch_size, out_f)
        flags = (TFLAG_RX_FP16 if use_fp16 else 0) | (TFLAG_TX_FP16 if tx_fp16 else 0)
        with self._lock:
            t0 = time.perf_counter()
            self._check_epoch(expected_epoch, f"compact graph_id={graph_id}")
            sock, (_, elapsed_us, out_bytes, _), tx_b = self._rpc_locked(
                TCMD_EXEC_COMPACT_GRAPH, graph_id, batch_size, mode_code, flags, _EXEC_FMT, x_np, label=f"exec_compact_graph({graph_id})"
            )
            out_t = self._recv_tensor_locked(sock, out_bytes, batch_size, out_f, out_f, use_fp16)
            t = self.telemetry
            for op in ops:
                wm = self._compact_w_meta.get(op[1]) if op[0] == COP_LINEAR else None
                if wm is not None:
                    t.total_weight_bytes_read += wm[2]
                    t.total_eff_weight_bytes += wm[2] * batch_size
                    t.total_q8_equiv_weight_bytes += wm[2] * batch_size
            t.total_ops += len(ops)
            t.total_graph_ops += 1
            t.total_batch_items += batch_size
            t.total_board_us += elapsed_us
            t.total_wall_ms += (time.perf_counter() - t0) * 1000.0
            t.total_bytes_tx += tx_b
            t.total_bytes_rx += 16 + out_bytes
        return out_t

    def unimer_load(self, model_dir: str, reset_pool: bool = False) -> tuple[float, int, int]:
        """Load pre-packed closed-loop 8L UnimerMBartDecoder + lm_head into PYNQ-Z2 CMA."""
        path_bytes = model_dir.encode("utf-8")
        with self._lock:
            _, (_, cma_used_kb, weight_count, elapsed_us), _ = self._rpc_locked(
                TCMD_UNIMER_LOAD, 1 if reset_pool else 0, len(path_bytes), 0, 0, _STATUS_FMT, path_bytes, label="unimer_load"
            )
            if reset_pool:
                self._pool_epoch += 1
                self._reset_local_state()
            self.telemetry.cma_used_mb = cma_used_kb / 1024.0
            return self.telemetry.cma_used_mb, weight_count, elapsed_us

    def unimer_decode_b4(
        self, enc_hs: torch.Tensor, max_steps: int = 256, use_fpga: bool = True, in_fp16: bool = True
    ) -> tuple[list[list[int]], dict[str, int | float]]:
        """Run closed-loop 8L UniMERNet decode on PYNQ-Z2 (HEAD + TAIL 2 transfers only)."""
        if enc_hs.ndim != 3 or enc_hs.shape[2] != 768:
            raise FpgaConfigError(f"Expected enc_hs [B, S, 768], got {tuple(enc_hs.shape)}")
        bsz, src_len = int(enc_hs.shape[0]), int(enc_hs.shape[1])
        if not (1 <= bsz <= 64 and 1 <= src_len <= 128):
            raise FpgaConfigError(f"Unsupported bsz={bsz} src_len={src_len}")
        x_np = enc_hs.detach().to("cpu", torch.float16 if in_fp16 else torch.float32).contiguous().numpy()
        flags = (UFLAG_USE_FPGA if use_fpga else 0) | (UFLAG_IN_FP16 if in_fp16 else 0)
        unimer_hdr_size = struct.calcsize(_UNIMER_FMT)
        with self._lock.low_priority():
            t0 = time.perf_counter()
            self._inflight_start = t0
            try:
                sock, (_, pl_us, ps_us, tot_us, steps, n_tok), tx_b = self._rpc_locked(
                    TCMD_UNIMER_DECODE_B4, bsz, src_len, int(max_steps), flags, _UNIMER_FMT, x_np, label="unimer_decode_b4"
                )
                pay_b = (bsz + n_tok) * 4
                try:
                    raw = _recv_exact(sock, pay_b)
                except (OSError, ConnectionError) as exc:
                    self._drop_conn_locked()
                    raise FpgaConnectionError(f"FPGA unimer_decode_b4 recv failed: {exc}") from exc
            finally:
                self._inflight_start = None
            wall_ms = (time.perf_counter() - t0) * 1000.0
            lens = struct.unpack(f"<{bsz}I", raw[: bsz * 4])
            toks = struct.unpack(f"<{n_tok}i", raw[bsz * 4 :]) if n_tok > 0 else ()
            seqs, pos = [], 0
            for ln in lens:
                seqs.append(list(toks[pos : pos + ln]))
                pos += ln
            ckv_t = bsz * ((src_len + 3) // 4)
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
            t.total_weight_bytes_read += ckv_t * 3_981_312 + steps * 76_377_600
            t.total_eff_weight_bytes += (bsz * src_len) * 3_981_312 + n_tok * 76_377_600
            t.total_q8_equiv_weight_bytes += (bsz * src_len) * 7_962_624 + n_tok * 109_555_200
            t.total_bytes_tx += tx_b
            t.total_bytes_rx += unimer_hdr_size + pay_b
        return seqs, {
            "pl_us": pl_us, "ps_us": ps_us, "overlap_us": ov_us, "total_us": tot_us, "steps": steps,
            "total_tokens": n_tok, "wall_ms": wall_ms, "tx_bytes": tx_b, "rx_bytes": unimer_hdr_size + pay_b,
        }

    @property
    def is_busy(self) -> bool:
        return self._inflight_start is not None or self._lock.locked()

    @property
    def live_board_ms(self) -> float:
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
