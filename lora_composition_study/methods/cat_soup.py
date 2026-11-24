"""Rank-preserving LoRA-Soup CAT composition.

For compatible LoRA updates ``B_i A_i`` and non-negative weights ``w_i``,
concatenating ``sqrt(w_i) B_i`` and ``sqrt(w_i) A_i`` represents the exact
weighted sum without a dense merge or an SVD rank bottleneck.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file


def _pairs(tensors: dict[str, torch.Tensor]):
    for key in tensors:
        if "lora_A" not in key:
            continue
        b_key = key.replace("lora_A", "lora_B")
        if b_key in tensors:
            yield key, b_key


def compose(paths: dict[str, Path], weights: dict[str, float], output: Path) -> dict:
    """Write a CAT adapter whose dense update exactly equals the weighted sum."""
    if set(paths) != set(weights):
        raise ValueError("paths and weights must name the same experts")
    if any(value < 0 for value in weights.values()):
        raise ValueError("CAT weights must be non-negative")
    names = tuple(paths)
    loaded = {name: load_file(str(path / "pytorch_lora_weights.safetensors")) for name, path in paths.items()}
    first = loaded[names[0]]
    if any(set(item) != set(first) for item in loaded.values()):
        raise ValueError("adapter tensors mismatch")
    result: dict[str, torch.Tensor] = {}
    audit: dict[str, dict] = {}
    for a_key, b_key in _pairs(first):
        a_parts, b_parts, dense = [], [], []
        for name in names:
            a, b = loaded[name][a_key].float(), loaded[name][b_key].float()
            if a.shape[1] != first[a_key].shape[1] or b.shape[0] != first[b_key].shape[0]:
                raise ValueError(f"incompatible target dimensions for {a_key}")
            scale = math.sqrt(float(weights[name]))
            a_parts.append(a * scale)
            b_parts.append(b * scale)
            dense.append((b @ a) * float(weights[name]))
        merged_a = torch.cat(a_parts, dim=0)
        merged_b = torch.cat(b_parts, dim=1)
        exact = sum(dense)
        reconstruction = merged_b @ merged_a
        result[a_key] = merged_a.to(first[a_key].dtype).contiguous()
        result[b_key] = merged_b.to(first[b_key].dtype).contiguous()
        audit[a_key] = {
            "output_rank": int(merged_a.shape[0]),
            "relative_reconstruction_error": float((reconstruction - exact).norm() / (exact.norm() + 1e-12)),
        }
    output.mkdir(parents=True, exist_ok=True)
    save_file(result, str(output / "pytorch_lora_weights.safetensors"))
    (output / "run.json").write_text(json.dumps({
        "method": "cat_soup", "inputs": {name: str(path) for name, path in paths.items()},
        "weights": weights, "selection_split": "validation", "audit": audit,
    }, indent=2) + "\n")
    return audit
