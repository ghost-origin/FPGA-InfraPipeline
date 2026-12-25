"""External PyTorch accelerator library targeting PYNQ-Z2 v5 Q8_0/W4A8 + compact subgraphs."""

from . import functional, nn, pipeline
from .autograd import FpgaLinearAutograd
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
    FpgaGRU,
    FpgaLayerNorm,
    FpgaLinear,
    FusedFFN,
    FusedMLP,
    Q8Linear,
    sync_model_weights,
)
from .offload import OffloadReport, offload_ccpn_anchor, offload_conv2d, offload_module, restore_module
from .quant import (
    pack_input_q8_batch,
    pack_weight_q8_4ch,
    pack_weight_q8_g16,
    pack_weight_w4_4ch,
    pad_dim,
    q8_row_words,
    w4_row_words,
)
from .rl import (
    VALID_ANCHOR_MODES,
    AsyncAnchorRunner,
    FrozenAnchorCache,
    FrozenAnchorReuse,
    extract_tensor_dict,
)

__version__ = "0.7.0"

__all__ = [
    "__version__",
    "functional",
    "nn",
    "pipeline",
    "AsyncAnchorRunner",
    "FrozenAnchorCache",
    "FrozenAnchorReuse",
    "VALID_ANCHOR_MODES",
    "extract_tensor_dict",
    "CapsInfo",
    "CompactSubgraph",
    "DeviceTelemetry",
    "FpgaConfigError",
    "FpgaConnectionError",
    "FpgaConv2d",
    "FpgaDevice",
    "FpgaError",
    "FpgaGRU",
    "FpgaHardwareError",
    "FpgaInvalidHandleError",
    "FpgaLayerNorm",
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
    "offload_ccpn_anchor",
    "offload_conv2d",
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
