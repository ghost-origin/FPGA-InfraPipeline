"""Cost-model auto-partitioner that offloads eligible Linear/FFN/MLP ops to PYNQ-Z2."""

from __future__ import annotations

import copy
import threading
import types
from dataclasses import dataclass, field
from typing import Callable

import torch
import torch.nn as nn

from .client import FpgaDevice, validate_precision
from .nn import CompactSubgraph, FpgaConv2d, FpgaGRU, FpgaLinear, FusedFFN, FusedMLP
from .quant import pad_dim, q8_row_words, w4_row_words


@dataclass
class OffloadReport:
    offloaded_linear: int = 0
    fused_ffn_pairs: int = 0
    fused_mlp_blocks: int = 0
    compact_subgraphs: int = 0
    transformer_ffn_blocks: int = 0
    gru_layers: int = 0
    skipped_too_small: int = 0
    skipped_too_wide: int = 0
    skipped_cma_budget: int = 0
    cma_used_mb: float = 0.0
    params_offloaded: int = 0
    layer_names: list[str] = field(default_factory=list)


def _est_packed_bytes(in_f: int, out_f: int, has_bias: bool, precision: str = "q8") -> int:
    del has_bias  # Bias resides in dedicated 2048 KB bias_pool_, not the weight CMA arena.
    pad_in = pad_dim(in_f, 32)
    pad_out = pad_dim(out_f, 8)
    _, s_words, w_words = w4_row_words(pad_in) if precision == "w4" else q8_row_words(pad_in)
    return pad_out * (s_words + w_words) * 8 + 128  # 64B-aligned slack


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
    use_compact: bool = False,
    offload_transformer_ffn: bool = False,
    offload_gru: bool = False,
    fpga_max_rows: int | None = None,
    tx_fp16: bool = False,
    fallback_on_error: bool = True,
    fallback_device: str | torch.device | None = "cpu",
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

        # 1a. Compact Sequential block (Linear + LayerNorm + Act + Dropout)
        if isinstance(mod, nn.Sequential) and use_compact and _can_add_ffn():
            children = list(mod.children())
            allowed = (nn.Linear, nn.LayerNorm, nn.SiLU, nn.GELU, nn.ReLU, nn.Dropout, nn.Identity)
            lins = [c for c in children if isinstance(c, nn.Linear)]
            if (
                children
                and lins
                and all(isinstance(c, allowed) for c in children)
                and all(l.in_features <= 4096 and l.out_features <= 4096 for l in lins)
                and (module_filter is None or module_filter(prefix, mod))
            ):
                n_params = sum(p.numel() for p in mod.parameters())
                est = sum(_est_packed_bytes(l.in_features, l.out_features, l.bias is not None, "q8") for l in lins)
                if n_params >= min_params:
                    if not _can_fit(est):
                        report.skipped_cma_budget += 1
                        return
                    fb_dev = torch.device("cpu") if fallback_device is None else torch.device(fallback_device)
                    fb_dt = torch.float32 if fb_dev.type == "cpu" else None
                    fb = None
                    if fpga_max_rows is not None or fallback_on_error:
                        if keep_originals:
                            fb = copy.deepcopy(mod).eval().to(device=fb_dev, dtype=fb_dt)
                        else:
                            fb_seq = nn.Sequential(*children).eval().to(device=fb_dev, dtype=fb_dt)
                            for p in fb_seq.parameters():
                                p.requires_grad_(False)
                            fb = fb_seq
                    sg = CompactSubgraph.from_sequential(
                        mod, device=device, tx_fp16=tx_fp16,
                        fpga_max_rows=fpga_max_rows, host_fallback=fb,
                        fallback_on_error=fallback_on_error,
                    )
                    used_bytes += est
                    report.compact_subgraphs += 1
                    report.offloaded_linear += len(lins)
                    report.params_offloaded += n_params
                    report.layer_names.append(f"{prefix}:CompactSubgraph({len(lins)}L)")
                    if keep_originals:
                        mod._fpga_restore_info = {"kind": "sequential", "children": list(mod._modules.items())}
                    mod._modules.clear()
                    mod.add_module("compact_subgraph", sg)
                    return

        # 1b. Detect standard Sequential pure Linear/Act MLP blocks (RL Policy/Critic!)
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
                        ffn = FusedFFN(
                            fc1, fc2, device=device, act=act_name, residual=False,
                            fpga_max_batch=fpga_max_batch, precision=precision,
                            fallback_device=fallback_device, fallback_on_error=fallback_on_error,
                        )
                        if keep_originals:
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
                        ffn = FusedFFN(
                            fc1, fc2, device=device, act=act_name, residual=False,
                            fpga_max_batch=fpga_max_batch, precision=precision,
                            fallback_device=fallback_device, fallback_on_error=fallback_on_error,
                        )
                        if keep_originals:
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

        # 2c. Detect nn.TransformerEncoderLayer (offload ONLY FFN+LN, keep self-attn FP32)
        if (
            offload_transformer_ffn
            and isinstance(mod, nn.TransformerEncoderLayer)
            and not mod.training
            and (module_filter is None or module_filter(prefix, mod))
        ):
            act_fn = mod.activation
            act_name = getattr(act_fn, "__name__", type(act_fn).__name__).lower()
            if act_name in ("silu", "gelu", "relu"):
                est = _est_packed_bytes(mod.linear1.in_features, mod.linear1.out_features, mod.linear1.bias is not None, "q8")
                est += _est_packed_bytes(mod.linear2.in_features, mod.linear2.out_features, mod.linear2.bias is not None, "q8")
                if not _can_fit(est):
                    report.skipped_cma_budget += 1
                    return
                n_tx_params = mod.linear1.weight.numel() + mod.linear2.weight.numel()
                sg = _build_tx_ffn_subgraph(
                    mod, device, act_name, fpga_max_rows, tx_fp16, fallback_on_error,
                    fallback_device=fallback_device, keep_originals=keep_originals,
                )
                if keep_originals:
                    mod._fpga_restore_info = {"kind": "transformer_ffn", "forward": mod.__dict__.get("forward")}
                else:
                    mod.linear1 = nn.Identity()  # type: ignore[assignment]
                    mod.linear2 = nn.Identity()  # type: ignore[assignment]
                    mod.norm2 = nn.Identity()  # type: ignore[assignment]
                mod._fpga_tx_ffn = sg
                mod.forward = types.MethodType(_make_tx_ffn_fwd(sg, bool(mod.norm_first)), mod)
                used_bytes += est
                report.transformer_ffn_blocks += 1
                report.offloaded_linear += 2
                report.params_offloaded += n_tx_params
                report.layer_names.append(f"{prefix}:TransformerFFN({act_name})")
                return

        # 3. Recurse over named children and replace eligible standalone nn.Linear / nn.GRU
        for name, child in list(mod.named_children()):
            full_name = f"{prefix}.{name}" if prefix else name
            if isinstance(child, (FpgaLinear, FusedFFN, FusedMLP, CompactSubgraph, FpgaGRU)):
                continue
            if offload_gru and isinstance(child, nn.GRU) and not child.bidirectional:
                if module_filter is None or module_filter(full_name, child):
                    n_params = sum(p.numel() for p in child.parameters())
                    if n_params >= min_params:
                        f_gru = FpgaGRU.from_gru(child, device=device, fpga_max_rows=fpga_max_rows, tx_fp16=tx_fp16)
                        if keep_originals:
                            gmap = getattr(mod, "_fpga_restore_grus", None)
                            if gmap is None:
                                gmap = {}
                                mod._fpga_restore_grus = gmap
                            gmap[name] = child
                        setattr(mod, name, f_gru)
                        report.gru_layers += child.num_layers
                        report.params_offloaded += n_params
                        report.layer_names.append(f"{full_name}:FpgaGRU({child.input_size}->{child.hidden_size}x{child.num_layers})")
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
            elif kind == "transformer_ffn":
                orig_fwd = info["forward"]
                if orig_fwd is None:
                    mod.__dict__.pop("forward", None)
                else:
                    mod.forward = orig_fwd
                if hasattr(mod, "_fpga_tx_ffn"):
                    delattr(mod, "_fpga_tx_ffn")
                restored += 1
            delattr(mod, "_fpga_restore_info")

        orig_grus = getattr(mod, "_fpga_restore_grus", None)
        if orig_grus:
            for name, orig_gru in orig_grus.items():
                setattr(mod, name, orig_gru)
                restored += 1
            delattr(mod, "_fpga_restore_grus")

        orig_map = getattr(mod, "_fpga_restore_linears", None)
        if orig_map:
            for name, orig_lin in orig_map.items():
                setattr(mod, name, orig_lin)
                restored += 1
            delattr(mod, "_fpga_restore_linears")
    return restored


def _build_tx_ffn_subgraph(
    mod: nn.TransformerEncoderLayer,
    device: FpgaDevice,
    act_name: str,
    fpga_max_rows: int | None,
    tx_fp16: bool,
    fallback_on_error: bool = True,
    fallback_device: str | torch.device | None = "cpu",
    keep_originals: bool = True,
) -> CompactSubgraph:
    norm_first = bool(mod.norm_first)
    fb = None
    if fpga_max_rows is not None or fallback_on_error:
        fb_dev = torch.device("cpu") if fallback_device is None else torch.device(fallback_device)
        fb_dt = torch.float32 if fb_dev.type == "cpu" else None
        ln2_fb = (copy.deepcopy(mod.norm2) if keep_originals else mod.norm2).eval().to(device=fb_dev, dtype=fb_dt)
        l1_fb = (copy.deepcopy(mod.linear1) if keep_originals else mod.linear1).eval().to(device=fb_dev, dtype=fb_dt)
        l2_fb = (copy.deepcopy(mod.linear2) if keep_originals else mod.linear2).eval().to(device=fb_dev, dtype=fb_dt)
        act_fn = mod.activation
        class _HostTxFFN(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.norm2, self.linear1, self.linear2 = ln2_fb, l1_fb, l2_fb
            def forward(self, t: torch.Tensor) -> torch.Tensor:
                if norm_first:
                    return t + self.linear2(act_fn(self.linear1(self.norm2(t))))
                return self.norm2(t + self.linear2(act_fn(self.linear1(t))))
        fb = _HostTxFFN().eval()
        for p in fb.parameters():
            p.requires_grad_(False)
    if norm_first:
        return CompactSubgraph.from_pre_ln_ffn(
            mod.norm2, mod.linear1, mod.linear2, device=device, act=act_name,
            residual=True, tx_fp16=tx_fp16, fpga_max_rows=fpga_max_rows,
            host_fallback=fb, fallback_on_error=fallback_on_error,
        )
    return CompactSubgraph.from_post_ln_ffn(
        mod.linear1, mod.linear2, mod.norm2, device=device, act=act_name,
        residual=True, tx_fp16=tx_fp16, fpga_max_rows=fpga_max_rows,
        host_fallback=fb, fallback_on_error=fallback_on_error,
    )


def _make_tx_ffn_fwd(subgraph: CompactSubgraph, norm_first: bool):
    def _fwd(
        self,
        src: torch.Tensor,
        src_mask: torch.Tensor | None = None,
        src_key_padding_mask: torch.Tensor | None = None,
        is_causal: bool = False,
    ) -> torch.Tensor:
        if norm_first:
            x = src + self._sa_block(self.norm1(src), src_mask, src_key_padding_mask, is_causal=is_causal)
        else:
            x = self.norm1(src + self._sa_block(src, src_mask, src_key_padding_mask, is_causal=is_causal))
        return subgraph(x)
    return _fwd


_CCPN_ANCHOR_ALLOWLIST = frozenset({
    "map_embed",
    "belief_embed",
    "map_self",
    "belief_self",
    "map_to_belief.ff",
    "belief_to_map.ff",
    "fusion_gate",
})


def offload_ccpn_anchor(
    model: nn.Module,
    device: FpgaDevice,
    *,
    fpga_max_rows: int | None = 1024,
    keep_originals: bool = True,
    tx_fp16: bool = False,
    fallback_on_error: bool = True,
) -> OffloadReport:
    """Offload strictly the 7 frozen CCPN anchor subgraphs, leaving redline heads FP32."""
    model.eval()
    return offload_module(
        model,
        device=device,
        min_params=0,
        fuse_ffn=False,
        only_fused_ffn=True,
        use_compact=True,
        offload_transformer_ffn=True,
        offload_gru=False,
        fpga_max_rows=fpga_max_rows,
        tx_fp16=tx_fp16,
        keep_originals=keep_originals,
        fallback_on_error=fallback_on_error,
        module_filter=lambda name, _m: name in _CCPN_ANCHOR_ALLOWLIST,
    )



def offload_conv2d(
    module: nn.Module,
    device: FpgaDevice,
    min_params: int = 65536,
    max_cma_mb: float = 99.0,
    precision: str = "w4",
    module_filter: Callable[[str, nn.Module], bool] | None = None,
) -> OffloadReport:
    """Offload eligible dense Conv2d (+ folded BatchNorm & fused ReLU/SiLU/GELU) to PYNQ-Z2."""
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
        in_f = int(conv.in_channels * conv.kernel_size[0] * conv.kernel_size[1])
        out_f = int(conv.out_channels)
        if in_f > 5120:
            report.skipped_too_wide += 1
            return False
        bn = getattr(parent, bn_attr, None) if bn_attr else None
        has_bn = bn is not None and hasattr(bn, "running_mean") and hasattr(bn, "running_var")
        est = _est_packed_bytes(in_f, out_f, (conv.bias is not None) or has_bn, precision)
        if (used_bytes + est) > budget_bytes:
            report.skipped_cma_budget += 1
            return False
        act_mod = getattr(parent, act_attr, None) if act_attr else None
        act_name = _extract_act_name(act_mod) if act_mod is not None else "linear"
        fuse_act = act_name if act_name in ("relu", "silu", "gelu") else None
        fconv = FpgaConv2d.from_conv2d(conv, device=device, bn=bn if has_bn else None, act=fuse_act, precision=precision)
        setattr(parent, conv_attr, fconv)
        if has_bn and bn_attr:
            setattr(parent, bn_attr, nn.Identity())
        if fuse_act is not None and act_attr:
            setattr(parent, act_attr, nn.Identity())
        used_bytes += est
        report.offloaded_linear += 1
        report.params_offloaded += n_params
        k_tag = f"{conv.kernel_size[0]}x{conv.kernel_size[1]}"
        report.layer_names.append(f"{prefix}:FpgaConv2d({k_tag},{in_f}->{out_f},{fuse_act or 'linear'})")
        return True

    def _walk(mod: nn.Module, prefix: str) -> None:
        if hasattr(mod, "convolution") and isinstance(getattr(mod, "convolution"), nn.Conv2d):
            if _try_replace(mod, prefix, "convolution", "normalization", "activation"):
                return
        if hasattr(mod, "conv") and isinstance(getattr(mod, "conv"), nn.Conv2d):
            if _try_replace(mod, prefix, "conv", "norm", "activation"):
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
