"""External PyTorch accelerator library targeting PYNQ-Z2 Q8_0/W4A8 FPGA engines."""

from . import functional, nn
from .client import CapsInfo, DeviceTelemetry, FpgaDevice, FutureTensor, PingInfo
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
from .nn import (
    CompactSubgraph,
    FpgaConv2d,
    FpgaLayerNorm,
    FpgaLinear,
    FusedFFN,
    FusedMLP,
    Q8Linear,
)
from .offload import OffloadReport, offload_conv2d, offload_module, restore_module
from .quant import (
    pack_input_q8_batch,
    pack_weight_q8_4ch,
    pack_weight_q8_g16,
    pack_weight_w4_4ch,
    pad_dim,
    q8_row_words,
    w4_row_words,
)

__version__ = "0.8.0"

__all__ = [
    "__version__",
    "functional",
    "nn",
    "CapsInfo",
    "CompactSubgraph",
    "DeviceTelemetry",
    "FpgaConfigError",
    "FpgaConnectionError",
    "FpgaConv2d",
    "FpgaDevice",
    "FpgaError",
    "FpgaHardwareError",
    "FpgaInvalidHandleError",
    "FpgaLayerNorm",
    "FpgaLinear",
    "FpgaOOMError",
    "FpgaProtocolError",
    "FpgaShapeError",
    "FusedFFN",
    "FusedMLP",
    "FutureTensor",
    "OffloadReport",
    "PingInfo",
    "Q8Linear",
    "offload_conv2d",
    "offload_module",
    "pack_input_q8_batch",
    "pack_weight_q8_4ch",
    "pack_weight_q8_g16",
    "pack_weight_w4_4ch",
    "pad_dim",
    "q8_row_words",
    "restore_module",
    "w4_row_words",
]
