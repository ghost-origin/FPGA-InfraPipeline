"""Generic external PyTorch accelerator library targeting PYNQ-Z2 v3 B=4 Q8_0 GEMM IP."""

from .autograd import FpgaLinearAutograd
from .client import FpgaDevice, FutureTensor
from .nn import FusedFFN, FusedMLP, Q8Linear
from .offload import OffloadReport, offload_module
from .quant import pad_dim, pack_input_q8_batch, pack_weight_q8_4ch

__all__ = [
    "FpgaDevice",
    "FpgaLinearAutograd",
    "FutureTensor",
    "FusedFFN",
    "FusedMLP",
    "OffloadReport",
    "Q8Linear",
    "offload_module",
    "pack_input_q8_batch",
    "pack_weight_q8_4ch",
    "pad_dim",
]
