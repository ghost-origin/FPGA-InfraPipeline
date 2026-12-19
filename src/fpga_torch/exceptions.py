"""Typed exception hierarchy and status mapping for fpga_torch."""

from __future__ import annotations

STATUS_OK = 0
STATUS_ERR_BAD_MAGIC = 1
STATUS_ERR_BAD_HANDLE = 2
STATUS_ERR_OOM = 3
STATUS_ERR_BAD_SHAPE = 4
STATUS_ERR_HW_FAIL = 5
STATUS_ERR_BAD_CMD = 6


class FpgaError(RuntimeError):
    """Base error for all fpga_torch operations."""


class FpgaConnectionError(FpgaError):
    """TCP connection, timeout, or closed device error."""


class FpgaProtocolError(FpgaError):
    """Protocol magic, command, or framing mismatch."""


class FpgaOOMError(FpgaError):
    """PYNQ-Z2 CMA pool out-of-memory error."""


class FpgaShapeError(FpgaError):
    """Invalid tensor rank, dimension, or alignment error."""


class FpgaInvalidHandleError(FpgaError):
    """Unknown or stale weight/graph handle after reset_pool."""


class FpgaHardwareError(FpgaError):
    """PL IP execution failure reported by tensor_server."""


class FpgaConfigError(FpgaError):
    """Invalid configuration parameter such as precision or activation."""


_STATUS_MAP: dict[int, type[FpgaError]] = {
    STATUS_ERR_BAD_MAGIC: FpgaProtocolError,
    STATUS_ERR_BAD_HANDLE: FpgaInvalidHandleError,
    STATUS_ERR_OOM: FpgaOOMError,
    STATUS_ERR_BAD_SHAPE: FpgaShapeError,
    STATUS_ERR_HW_FAIL: FpgaHardwareError,
    STATUS_ERR_BAD_CMD: FpgaProtocolError,
}


def raise_for_status(status: int, context: str) -> None:
    """Raise a typed FpgaError matching a non-zero tensor_server status code."""
    if status == STATUS_OK:
        return
    exc_cls = _STATUS_MAP.get(int(status), FpgaError)
    raise exc_cls(f"{context} (status={status})")
