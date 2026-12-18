import socket
import struct
from dataclasses import dataclass

MAGIC = 0x50594E51  # "PYNQ"

CMD_DECODE_WITH_KV = 1
CMD_STANDALONE_PROMPT = 2
CMD_PING_STATUS = 3
CMD_CO_DECODE_SESSION = 4
CMD_STREAM_PREFILL_KV = 5

FLAG_KV_FP16 = 1 << 0
FLAG_USE_INT8 = 1 << 1
FLAG_USE_FPGA = 1 << 2
FLAG_CO_DECODE = 1 << 3

BACKEND_NAMES = {
    0: "ARM_FP32",
    1: "ARM_INT8_NEON",
    2: "FPGA_PL_GEMV",
}

REQ_HEADER_FMT = "<6I"
REQ_HEADER_SIZE = struct.calcsize(REQ_HEADER_FMT)

TOKEN_FRAME_FMT = "<II"
TOKEN_FRAME_SIZE = struct.calcsize(TOKEN_FRAME_FMT)
TOKEN_DONE_SENTINEL = 0xFFFFFFFF

SUMMARY_FMT = "<6I"
SUMMARY_SIZE = struct.calcsize(SUMMARY_FMT)


@dataclass
class DecodeSummary:
    n_generated: int
    kv_recv_us: int
    prefill_us: int
    decode_total_us: int
    backend_id: int
    reserved: int

    @property
    def backend_name(self) -> str:
        return BACKEND_NAMES.get(self.backend_id, f"UNKNOWN_{self.backend_id}")

    @property
    def decode_tps(self) -> float:
        if self.decode_total_us <= 0:
            return 0.0
        return self.n_generated / (self.decode_total_us / 1e6)


def recv_exact(sock: socket.socket, nbytes: int) -> bytes:
    buf = bytearray(nbytes)
    view = memoryview(buf)
    got = 0
    while got < nbytes:
        chunk = sock.recv(nbytes - got)
        if not chunk:
            raise ConnectionError(f"Socket closed early: expected {nbytes}, got {got}")
        view[got : got + len(chunk)] = chunk
        got += len(chunk)
    return bytes(buf)
