"""Cost-model auto-partitioner that offloads eligible Linear/FFN/MLP ops to PYNQ-Z2."""

from __future__ import annotations

import threading
from dataclasses import dataclass, field
from typing import Callable

import torch
import torch.nn as nn

from .client import FpgaDevice, validate_precision
from .nn import FpgaLinear, FusedFFN, FusedMLP
from .quant import pad_dim, q8_row_words, w4_row_words


@dataclass
class OffloadReport:
    offloaded_linear: int = 0
    fused_ffn_pairs: int = 0
    fused_mlp_blocks: int = 0
    skipped_too_small: int = 0
    skipped_too_wide: int = 0
    skipped_cma_budget: int = 0
    cma_used_mb: float = 0.0
    params_offloaded: int = 0
    layer_names: list[str] = field(default_factory=list)


def _est_packed_bytes(in_f: int, out_f: int, has_bias: bool, precision: str = "q8") -> int:
    pad_in = pad_dim(in_f, 32)
    pad_out = pad_dim(out_f, 8)
    _, s_words, w_words = w4_row_words(pad_in) if precision == "w4" else q8_row_words(pad_in)
    total = pad_out * (s_words + w_words) * 8
    if has_bias:
        total += pad_out * 4
    return total + 128  # alignment slack


def _extract_act_name(act_mod) -> str:
    cls_name = type(act_mod).__name__.lower()
    if "gelu" in cls_name:
        return "gelu"
    if "silu" in cls_name or "swish" in cls_name:
        return "silu"
    if "relu" in cls_name:
        return "relu"
    return "linear"


def _wrap_mbart_style_ffn(layer: nn.Module, ffn: FusedFFN) -> None:
    """Redirect fc1->activation_fn->fc2 on a mBART/UniMERNet DecoderLayer into 1 fused RPC."""
    tls = threading.local()

    class _Fc1Trigger(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.ffn = ffn

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            tls.y = self.ffn(x)
            return x.new_empty((*x.shape[:-1], 1))

    class _Fc2Return(nn.Module):
        def forward(self, _x: torch.Tensor) -> torch.Tensor:
            y = tls.y
            del tls.y
            return y

    class _NoOpAct(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x

    layer.fc1 = _Fc1Trigger()
    layer.fc2 = _Fc2Return()
    layer.activation_fn = _NoOpAct()


def _wrap_bert_style_ffn(layer: nn.Module, ffn: FusedFFN) -> None:
    """Redirect intermediate.dense->act->output.dense on BERT/PP-DocLayoutV2 layers into 1 RPC."""
    tls = threading.local()

    class _InterTrigger(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.ffn = ffn

        def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
            tls.y = self.ffn(hidden_states)
            return hidden_states.new_empty((*hidden_states.shape[:-1], 1))

    class _OutReturn(nn.Module):
        def forward(self, _x: torch.Tensor) -> torch.Tensor:
            y = tls.y
            del tls.y
            return y

    layer.intermediate = _InterTrigger()
    layer.output.dense = _OutReturn()


def offload_module(
    module: nn.Module,
    device: FpgaDevice,
    min_params: int = 65536,
    fuse_ffn: bool = True,
    max_cma_mb: float = 96.0,
    module_filter: Callable[[str, nn.Module], bool] | None = None,
    only_fused_ffn: bool = False,
    max_ffn_blocks: int | None = None,
    fpga_max_batch: int | None = None,
    precision: str = "q8",
    keep_originals: bool = False,
) -> OffloadReport:
    """Walk a PyTorch module and offload eligible Linear / FFN / MLP blocks to PYNQ-Z2.

    Leaves unsupported/small layers and vision/CNN backbones on Host untouched.
    """
    precision = validate_precision(precision)
    report = OffloadReport()
    budget_bytes = int(max_cma_mb * 1024 * 1024)
    used_bytes = int(device.ping().cma_used_mb * 1024 * 1024)
    ffn_added = 0

    def _can_fit(est: int) -> bool:
        return (used_bytes + est) <= budget_bytes

    def _can_add_ffn() -> bool:
        return (max_ffn_blocks is None) or (ffn_added < max_ffn_blocks)

    def _recurse(mod: nn.Module, prefix: str) -> None:
        nonlocal used_bytes, ffn_added

        # 1. Detect standard Sequential pure Linear/Act MLP blocks (RL Policy/Critic!)
        if isinstance(mod, nn.Sequential) and fuse_ffn and _can_add_ffn() and len(mod) >= 3:
            children = list(mod.children())
            lins = [c for c in children if isinstance(c, nn.Linear)]
            acts = [c for c in children if isinstance(c, (nn.ReLU, nn.GELU, nn.SiLU))]
            if len(lins) >= 2 and len(lins) + len(acts) == len(children):
                if all(lin.in_features <= 5120 for lin in lins):
                    est = sum(_est_packed_bytes(l.in_features, l.out_features, l.bias is not None, precision) for l in lins)
                    n_params = sum(l.weight.numel() for l in lins)
                    if n_params >= min_params and _can_fit(est):
                        h_act = _extract_act_name(acts[0]) if acts else "relu"
                        f_act = _extract_act_name(children[-1]) if not isinstance(children[-1], nn.Linear) else None
                        fused = FusedMLP(lins, device=device, hidden_act=h_act, final_act=f_act, precision=precision)
                        used_bytes += est
                        ffn_added += 1
                        report.fused_mlp_blocks += 1
                        report.offloaded_linear += len(lins)
                        report.params_offloaded += n_params
                        report.layer_names.append(f"{prefix}:FusedMLP({len(lins)}L)")
                        if keep_originals:
                            mod._fpga_restore_info = {
                                "kind": "sequential",
                                "children": list(mod._modules.items()),
                            }
                        mod._modules.clear()
                        mod.add_module("fused_mlp", fused)
                        return

        # 2a. Detect mBART/UniMERNet DecoderLayer FFN (fc1 -> activation_fn -> fc2)
        if (
            fuse_ffn
            and _can_add_ffn()
            and not mod.training
            and hasattr(mod, "fc1")
            and hasattr(mod, "fc2")
            and hasattr(mod, "activation_fn")
            and isinstance(mod.fc1, nn.Linear)
            and isinstance(mod.fc2, nn.Linear)
            and (module_filter is None or module_filter(prefix, mod))
        ):
            fc1, fc2 = mod.fc1, mod.fc2
            if fc1.in_features <= 5120 and fc2.in_features <= 5120:
                act_name = _extract_act_name(mod.activation_fn)
                if act_name in ("gelu", "silu", "relu"):
                    est = _est_packed_bytes(fc1.in_features, fc1.out_features, fc1.bias is not None, precision)
                    est += _est_packed_bytes(fc2.in_features, fc2.out_features, fc2.bias is not None, precision)
                    n_params = fc1.weight.numel() + fc2.weight.numel()
                    if n_params >= min_params and _can_fit(est):
                        orig_act = mod.activation_fn
                        orig_drop = getattr(mod, "activation_dropout", None)
                        ffn = FusedFFN(fc1, fc2, device=device, act=act_name, residual=False, fpga_max_batch=fpga_max_batch, precision=precision)
                        if keep_originals or fpga_max_batch is not None:
                            mod._fpga_restore_info = {
                                "kind": "mbart_ffn",
                                "fc1": fc1,
                                "fc2": fc2,
                                "activation_fn": orig_act,
                                "activation_dropout": orig_drop,
                            }
                        _wrap_mbart_style_ffn(mod, ffn)
                        if hasattr(mod, "activation_dropout"):
                            mod.activation_dropout = 0.0
                        used_bytes += est
                        ffn_added += 1
                        report.fused_ffn_pairs += 1
                        report.offloaded_linear += 2
                        report.params_offloaded += n_params
                        report.layer_names.append(f"{prefix}:FusedFFN({fc1.in_features}->{fc1.out_features}->{fc2.out_features},{act_name})")
                        del fc1, fc2

        # 2b. Detect BERT/PP-DocLayoutV2 ReadingOrderLayer FFN (intermediate.dense -> act -> output.dense)
        if (
            fuse_ffn
            and _can_add_ffn()
            and not mod.training
            and hasattr(mod, "intermediate")
            and hasattr(mod, "output")
            and hasattr(mod.intermediate, "dense")
            and hasattr(mod.intermediate, "intermediate_act_fn")
            and hasattr(mod.output, "dense")
            and isinstance(mod.intermediate.dense, nn.Linear)
            and isinstance(mod.output.dense, nn.Linear)
            and (module_filter is None or module_filter(prefix, mod))
        ):
            fc1, fc2 = mod.intermediate.dense, mod.output.dense
            if fc1.in_features <= 5120 and fc2.in_features <= 5120:
                act_name = _extract_act_name(mod.intermediate.intermediate_act_fn)
                if act_name in ("gelu", "silu", "relu"):
                    est = _est_packed_bytes(fc1.in_features, fc1.out_features, fc1.bias is not None, precision)
                    est += _est_packed_bytes(fc2.in_features, fc2.out_features, fc2.bias is not None, precision)
                    n_params = fc1.weight.numel() + fc2.weight.numel()
                    if n_params >= min_params and _can_fit(est):
                        ffn = FusedFFN(fc1, fc2, device=device, act=act_name, residual=False, fpga_max_batch=fpga_max_batch, precision=precision)
                        if keep_originals or fpga_max_batch is not None:
                            mod._fpga_restore_info = {
                                "kind": "bert_ffn",
                                "intermediate": mod.intermediate,
                                "out_dense": mod.output.dense,
                            }
                        _wrap_bert_style_ffn(mod, ffn)
                        used_bytes += est
                        ffn_added += 1
                        report.fused_ffn_pairs += 1
                        report.offloaded_linear += 2
                        report.params_offloaded += n_params
                        report.layer_names.append(f"{prefix}:BertFusedFFN({fc1.in_features}->{fc1.out_features}->{fc2.out_features},{act_name})")
                        del fc1, fc2

        # 3. Recurse over named children and replace eligible standalone nn.Linear
        for name, child in list(mod.named_children()):
            full_name = f"{prefix}.{name}" if prefix else name
            if isinstance(child, (FpgaLinear, FusedFFN, FusedMLP)):
                continue
            if isinstance(child, nn.Linear):
                if only_fused_ffn:
                    continue
                if module_filter is not None and not module_filter(full_name, child):
                    continue
                if child.weight.numel() < min_params:
                    report.skipped_too_small += 1
                    continue
                if child.in_features > 5120:
                    report.skipped_too_wide += 1
                    continue
                est = _est_packed_bytes(child.in_features, child.out_features, child.bias is not None, precision)
                if not _can_fit(est):
                    report.skipped_cma_budget += 1
                    continue
                q_lin = FpgaLinear.from_linear(child, device=device, precision=precision)
                if keep_originals:
                    orig_map = getattr(mod, "_fpga_restore_linears", None)
                    if orig_map is None:
                        orig_map = {}
                        mod._fpga_restore_linears = orig_map
                    orig_map[name] = child
                setattr(mod, name, q_lin)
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
        info = getattr(mod, "_fpga_restore_info", None)
        if info is not None:
            kind = info["kind"]
            if kind == "sequential":
                mod._modules.clear()
                for name, child in info["children"]:
                    mod.add_module(name, child)
                restored += 1
            elif kind == "mbart_ffn":
                mod.fc1 = info["fc1"]
                mod.fc2 = info["fc2"]
                mod.activation_fn = info["activation_fn"]
                if info["activation_dropout"] is not None:
                    mod.activation_dropout = info["activation_dropout"]
                restored += 1
            elif kind == "bert_ffn":
                mod.intermediate = info["intermediate"]
                mod.output.dense = info["out_dense"]
                restored += 1
            delattr(mod, "_fpga_restore_info")

        orig_map = getattr(mod, "_fpga_restore_linears", None)
        if orig_map:
            for name, orig_lin in orig_map.items():
                setattr(mod, name, orig_lin)
                restored += 1
            delattr(mod, "_fpga_restore_linears")
    return restored
