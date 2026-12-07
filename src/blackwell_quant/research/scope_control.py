"""Research control for the cross-attention K/V protection used by SVDQuant.

This module is separate from the frozen inference path. Installation reuses the
original complete state and installer, then restores the original BF16 K/V
modules. Model installation is excluded from inference timing.
"""
from __future__ import annotations

import gc

import torch

from blackwell_quant.runtime import replace_layers, target_layers


def protected_text_kv(name: str) -> bool:
    return name.endswith((".attn2.to_k", ".attn2.to_v"))


def install_scope(transformer, state_dir, model: str, scope: str):
    """Install unchanged native states, optionally retaining original text K/V.

    Returns metadata for every target, including explicitly protected modules.
    The BF16 modules are retained by identity, without applying smoothing,
    low-rank factors, or quantized activation to their inputs.
    """
    if model not in {"pixart", "sana"} or scope not in {"all", "text_kv_bf16"}:
        raise ValueError("Scope control supports PixArt/SANA and all/text_kv_bf16")
    targets = target_layers(transformer)
    expected = {"pixart": (280, 56), "sana": (200, 40)}[model]
    protected = {name: layer for name, layer in targets.items() if protected_text_kv(name)}
    if (len(targets), len(protected)) != expected:
        raise ValueError(f"Unexpected {model} target layout: {len(targets)}, {len(protected)}")
    if scope == "all":
        protected = {}
    for name, layer in protected.items():
        if layer.weight.dtype != torch.bfloat16:
            raise ValueError(f"{name}: expected original BF16 projection")
    del targets
    metadata = replace_layers(transformer, state_dir, "native")
    for name, layer in protected.items():
        parent_name, _, leaf = name.rpartition(".")
        setattr(transformer.get_submodule(parent_name), leaf, layer)
        metadata[name] = {
            "execution_kind": "bf16_protected",
            "reason": "cross_attention_text_kv",
            "weight_shape": list(layer.weight.shape),
            "dtype": str(layer.weight.dtype),
            "parameter_bytes": sum(p.numel() * p.element_size() for p in layer.parameters()),
            "original_module_restored": True,
        }
    gc.collect()
    if torch.cuda.is_initialized():
        torch.cuda.empty_cache()
    return metadata
