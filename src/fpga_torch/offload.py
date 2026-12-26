"""Auto-partitioner offloading eligible Linear/FFN/MLP/Conv2d blocks purely to PYNQ-Z2."""

from __future__ import annotations

import threading
from dataclasses import dataclass, field
from typing import Callable

import torch
import torch.nn as nn

from .client import FpgaDevice, validate_precision
from .nn import CompactSubgraph, FpgaConv2d, FpgaLinear, FusedFFN, FusedMLP
from .quant import pad_dim, q8_row_words, w4_row_words


@dataclass
class OffloadReport:
    offloaded_linear: int = 0
    fused_ffn_pairs: int = 0
    fused_mlp_blocks: int = 0
    compact_subgraphs: int = 0
    skipped_too_small: int = 0
    skipped_too_wide: int = 0
    skipped_cma_budget: int = 0
    cma_used_mb: float = 0.0
    params_offloaded: int = 0
    layer_names: list[str] = field(default_factory=list)


def _est_packed_bytes(in_f: int, out_f: int, precision: str = "q8") -> int:
    pad_in, pad_out = pad_dim(in_f, 32), pad_dim(out_f, 8)
    _, s_words, w_words = w4_row_words(pad_in) if precision == "w4" else q8_row_words(pad_in)
    return pad_out * (s_words + w_words) * 8 + 128


def _extract_act_name(act_mod) -> str:
    cls_name = type(act_mod).__name__.lower()
    for name in ("gelu", "silu", "relu"):
        if name in cls_name:
            return name
    return "silu" if "swish" in cls_name else "linear"


def _make_ffn_pair_proxies(ffn: FusedFFN) -> tuple[nn.Module, nn.Module]:
    """Build paired trigger/return proxy modules sharing one thread-local FusedFFN RPC."""
    tls = threading.local()

    class _Trigger(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.ffn = ffn

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            tls.y = self.ffn(x)
            return x.new_empty((*x.shape[:-1], 1))

    class _Return(nn.Module):
        def forward(self, _x: torch.Tensor) -> torch.Tensor:
            y = tls.y
            del tls.y
            return y

    return _Trigger(), _Return()


def offload_module(
    module: nn.Module,
    device: FpgaDevice,
    min_params: int = 65536,
    fuse_ffn: bool = True,
    max_cma_mb: float = 96.0,
    module_filter: Callable[[str, nn.Module], bool] | None = None,
    only_fused_ffn: bool = False,
    max_ffn_blocks: int | None = None,
    precision: str = "q8",
    keep_originals: bool = False,
    use_compact: bool = False,
    tx_fp16: bool = False,
) -> OffloadReport:
    """Walk a PyTorch module and offload eligible Linear/FFN/MLP blocks purely to PYNQ-Z2."""
    precision = validate_precision(precision)
    report = OffloadReport()
    budget_bytes = int(max_cma_mb * 1024 * 1024)
    used_bytes = int(device.ping().cma_used_mb * 1024 * 1024)
    ffn_added = 0

    def _can_fit(est: int) -> bool:
        return (used_bytes + est) <= budget_bytes

    def _can_add_ffn() -> bool:
        return (max_ffn_blocks is None) or (ffn_added < max_ffn_blocks)

    def _try_fuse_ffn(mod: nn.Module, prefix: str, fc1: nn.Linear, fc2: nn.Linear, act_mod, style: str) -> bool:
        nonlocal used_bytes, ffn_added
        if fc1.in_features > 5120 or fc2.in_features > 5120:
            return False
        act_name = _extract_act_name(act_mod)
        if act_name not in ("gelu", "silu", "relu"):
            return False
        est = _est_packed_bytes(fc1.in_features, fc1.out_features, precision) + _est_packed_bytes(fc2.in_features, fc2.out_features, precision)
        n_params = fc1.weight.numel() + fc2.weight.numel()
        if n_params < min_params or not _can_fit(est):
            return False
        ffn = FusedFFN(fc1, fc2, device=device, act=act_name, residual=False, precision=precision)
        trig, ret = _make_ffn_pair_proxies(ffn)
        if style == "mbart":
            if keep_originals:
                mod._fpga_restore_info = {"kind": "mbart_ffn", "fc1": fc1, "fc2": fc2, "activation_fn": mod.activation_fn, "activation_dropout": getattr(mod, "activation_dropout", None)}
            mod.fc1, mod.fc2, mod.activation_fn = trig, ret, nn.Identity()
            if hasattr(mod, "activation_dropout"):
                mod.activation_dropout = 0.0
        else:
            if keep_originals:
                mod._fpga_restore_info = {"kind": "bert_ffn", "intermediate": mod.intermediate, "out_dense": mod.output.dense}
            mod.intermediate, mod.output.dense = trig, ret
        used_bytes += est
        ffn_added += 1
        report.fused_ffn_pairs += 1
        report.offloaded_linear += 2
        report.params_offloaded += n_params
        report.layer_names.append(f"{prefix}:FusedFFN({fc1.in_features}->{fc1.out_features}->{fc2.out_features},{act_name})")
        return True

    def _recurse(mod: nn.Module, prefix: str) -> None:
        nonlocal used_bytes, ffn_added
        if isinstance(mod, nn.Sequential) and _can_add_ffn() and (module_filter is None or module_filter(prefix, mod)):
            children = list(mod.children())
            lins = [c for c in children if isinstance(c, nn.Linear)]
            allowed = (nn.Linear, nn.LayerNorm, nn.SiLU, nn.GELU, nn.ReLU, nn.Dropout, nn.Identity)
            if use_compact and children and lins and all(isinstance(c, allowed) for c in children) and all(l.in_features <= 4096 and l.out_features <= 4096 for l in lins):
                n_params = sum(p.numel() for p in mod.parameters())
                est = sum(_est_packed_bytes(l.in_features, l.out_features, "q8") for l in lins)
                if n_params >= min_params:
                    if not _can_fit(est):
                        report.skipped_cma_budget += 1
                        return
                    sg = CompactSubgraph.from_sequential(mod, device=device, tx_fp16=tx_fp16)
                    if keep_originals:
                        mod._fpga_restore_info = {"kind": "sequential", "children": list(mod._modules.items())}
                    mod._modules.clear()
                    mod.add_module("compact_subgraph", sg)
                    used_bytes += est
                    report.compact_subgraphs += 1
                    report.offloaded_linear += len(lins)
                    report.params_offloaded += n_params
                    report.layer_names.append(f"{prefix}:CompactSubgraph({len(lins)}L)")
                    return
            acts = [c for c in children if isinstance(c, (nn.ReLU, nn.GELU, nn.SiLU))]
            if fuse_ffn and len(lins) >= 2 and len(lins) + len(acts) == len(children) and all(l.in_features <= 5120 for l in lins):
                est = sum(_est_packed_bytes(l.in_features, l.out_features, precision) for l in lins)
                n_params = sum(l.weight.numel() for l in lins)
                if n_params >= min_params and _can_fit(est):
                    h_act = _extract_act_name(acts[0]) if acts else "relu"
                    f_act = _extract_act_name(children[-1]) if not isinstance(children[-1], nn.Linear) else None
                    fused = FusedMLP(lins, device=device, hidden_act=h_act, final_act=f_act, precision=precision)
                    if keep_originals:
                        mod._fpga_restore_info = {"kind": "sequential", "children": list(mod._modules.items())}
                    mod._modules.clear()
                    mod.add_module("fused_mlp", fused)
                    used_bytes += est
                    ffn_added += 1
                    report.fused_mlp_blocks += 1
                    report.offloaded_linear += len(lins)
                    report.params_offloaded += n_params
                    report.layer_names.append(f"{prefix}:FusedMLP({len(lins)}L)")
                    return

        if fuse_ffn and _can_add_ffn() and not mod.training and (module_filter is None or module_filter(prefix, mod)):
            if isinstance(getattr(mod, "fc1", None), nn.Linear) and isinstance(getattr(mod, "fc2", None), nn.Linear) and hasattr(mod, "activation_fn"):
                _try_fuse_ffn(mod, prefix, mod.fc1, mod.fc2, mod.activation_fn, "mbart")
            elif isinstance(getattr(getattr(mod, "intermediate", None), "dense", None), nn.Linear) and isinstance(getattr(getattr(mod, "output", None), "dense", None), nn.Linear) and hasattr(mod.intermediate, "intermediate_act_fn"):
                _try_fuse_ffn(mod, prefix, mod.intermediate.dense, mod.output.dense, mod.intermediate.intermediate_act_fn, "bert")

        for name, child in list(mod.named_children()):
            full_name = f"{prefix}.{name}" if prefix else name
            if isinstance(child, (FpgaLinear, FusedFFN, FusedMLP, CompactSubgraph)):
                continue
            if isinstance(child, nn.Linear):
                if only_fused_ffn or (module_filter is not None and not module_filter(full_name, child)):
                    continue
                if child.weight.numel() < min_params:
                    report.skipped_too_small += 1
                    continue
                if child.in_features > 5120:
                    report.skipped_too_wide += 1
                    continue
                est = _est_packed_bytes(child.in_features, child.out_features, precision)
                if not _can_fit(est):
                    report.skipped_cma_budget += 1
                    continue
                if keep_originals:
                    mod.__dict__.setdefault("_fpga_restore_linears", {})[name] = child
                setattr(mod, name, FpgaLinear.from_linear(child, device=device, precision=precision))
                used_bytes += est
                report.offloaded_linear += 1
                report.params_offloaded += child.weight.numel()
                report.layer_names.append(f"{full_name}:FpgaLinear({child.in_features}->{child.out_features})")
            else:
                _recurse(child, full_name)

    _recurse(module, "")
    report.cma_used_mb = device.ping().cma_used_mb
    return report


def restore_module(module: nn.Module) -> int:
    """Restore blocks and Linear layers offloaded with keep_originals=True."""
    restored = 0
    for mod in list(module.modules()):
        info = mod.__dict__.pop("_fpga_restore_info", None)
        if info is not None:
            if info["kind"] == "sequential":
                mod._modules.clear()
                for name, child in info["children"]:
                    mod.add_module(name, child)
            elif info["kind"] == "mbart_ffn":
                mod.fc1, mod.fc2, mod.activation_fn = info["fc1"], info["fc2"], info["activation_fn"]
                if info["activation_dropout"] is not None:
                    mod.activation_dropout = info["activation_dropout"]
            elif info["kind"] == "bert_ffn":
                mod.intermediate, mod.output.dense = info["intermediate"], info["out_dense"]
            restored += 1
        for name, orig_lin in (mod.__dict__.pop("_fpga_restore_linears", None) or {}).items():
            setattr(mod, name, orig_lin)
            restored += 1
    return restored


def offload_conv2d(
    module: nn.Module,
    device: FpgaDevice,
    min_params: int = 65536,
    max_cma_mb: float = 99.0,
    precision: str = "w4",
    module_filter: Callable[[str, nn.Module], bool] | None = None,
) -> OffloadReport:
    """Offload eligible dense Conv2d (+ folded BatchNorm & fused activation) purely to PYNQ-Z2."""
    precision = validate_precision(precision)
    report = OffloadReport()
    budget_bytes = int(max_cma_mb * 1024 * 1024)
    used_bytes = int(device.ping().cma_used_mb * 1024 * 1024)

    def _try_replace(parent: nn.Module, prefix: str, conv_attr: str, bn_attr: str | None, act_attr: str | None) -> bool:
        nonlocal used_bytes
        conv = getattr(parent, conv_attr, None)
        if not isinstance(conv, nn.Conv2d) or conv.groups != 1 or conv.dilation != (1, 1):
            return False
        if module_filter is not None and not module_filter(prefix, parent):
            return False
        n_params = int(conv.weight.numel())
        if n_params < min_params:
            report.skipped_too_small += 1
            return False
        in_f, out_f = int(conv.in_channels * conv.kernel_size[0] * conv.kernel_size[1]), int(conv.out_channels)
        if in_f > 5120:
            report.skipped_too_wide += 1
            return False
        est = _est_packed_bytes(in_f, out_f, precision)
        if (used_bytes + est) > budget_bytes:
            report.skipped_cma_budget += 1
            return False
        bn = getattr(parent, bn_attr, None) if bn_attr else None
        has_bn = bn is not None and hasattr(bn, "running_mean") and hasattr(bn, "running_var")
        act_mod = getattr(parent, act_attr, None) if act_attr else None
        act_name = _extract_act_name(act_mod) if act_mod is not None else "linear"
        fuse_act = act_name if act_name in ("relu", "silu", "gelu") else None
        setattr(parent, conv_attr, FpgaConv2d.from_conv2d(conv, device, bn if has_bn else None, fuse_act, precision))
        if has_bn and bn_attr:
            setattr(parent, bn_attr, nn.Identity())
        if fuse_act is not None and act_attr:
            setattr(parent, act_attr, nn.Identity())
        used_bytes += est
        report.offloaded_linear += 1
        report.params_offloaded += n_params
        report.layer_names.append(f"{prefix}:FpgaConv2d({conv.kernel_size[0]}x{conv.kernel_size[1]},{in_f}->{out_f},{fuse_act or 'linear'})")
        return True

    def _walk(mod: nn.Module, prefix: str) -> None:
        for conv_a, bn_a, act_a in (("convolution", "normalization", "activation"), ("conv", "norm", "activation")):
            if isinstance(getattr(mod, conv_a, None), nn.Conv2d) and _try_replace(mod, prefix, conv_a, bn_a, act_a):
                return
        for name, child in list(mod.named_children()):
            full = f"{prefix}.{name}" if prefix else name
            if isinstance(child, FpgaConv2d):
                continue
            if isinstance(child, nn.Conv2d):
                _try_replace(mod, full, name, None, None)
            else:
                _walk(child, full)

    _walk(module, "")
    report.cma_used_mb = device.ping().cma_used_mb
    return report
