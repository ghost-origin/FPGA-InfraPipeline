"""External PyTorch accelerator library targeting PYNQ-Z2 v5 Q8_0/W4A8 + compact subgraphs."""

from . import nn
from .autograd import FpgaLinearAutograd
from .client import DeviceTelemetry, FpgaDevice, FutureTensor, PingInfo
from .exceptions import (
    FpgaConfigError,
    FpgaConnectionError,
    FpgaError,
    FpgaHardwareError,
    FpgaInvalidHandleError,
    FpgaOOMError,
    FpgaProtocolError,
    FpgaShapeError,
)
from .nn import CompactSubgraph, FpgaLinear, FusedFFN, FusedMLP, Q8Linear, sync_model_weights
from .offload import OffloadReport, offload_module, restore_module
from .quant import (
    pack_input_q8_batch,
    pack_weight_q8_4ch,
    pack_weight_q8_g16,
    pack_weight_w4_4ch,
    pad_dim,
    q8_row_words,
    w4_row_words,
)

__version__ = "0.5.0"

__all__ = [
    "__version__",
    "nn",
    "CompactSubgraph",
    "DeviceTelemetry",
    "FpgaConfigError",
    "FpgaConnectionError",
    "FpgaDevice",
    "FpgaError",
    "FpgaHardwareError",
    "FpgaInvalidHandleError",
    "FpgaLinear",
    "FpgaLinearAutograd",
    "FpgaOOMError",
    "FpgaProtocolError",
    "FpgaShapeError",
    "FusedFFN",
    "FusedMLP",
    "FutureTensor",
    "OffloadReport",
    "PingInfo",
    "Q8Linear",
    "offload_module",
    "pack_input_q8_batch",
    "pack_weight_q8_4ch",
    "pack_weight_q8_g16",
    "pack_weight_w4_4ch",
    "pad_dim",
    "q8_row_words",
    "restore_module",
    "sync_model_weights",
    "w4_row_words",
]
