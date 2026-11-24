"""OSRM-style training-time orthogonality regularizer for LoRA updates."""
from __future__ import annotations

from pathlib import Path

import torch
from safetensors.torch import load_file


def load_reference_deltas(paths: list[Path]) -> dict[str, list[torch.Tensor]]:
    """Load frozen compatible dense updates keyed by their ``lora_A`` name."""
    refs: dict[str, list[torch.Tensor]] = {}
    for path in paths:
        tensors = load_file(str(path / "pytorch_lora_weights.safetensors"))
        for a_key, a in tensors.items():
            if "lora_A" not in a_key:
                continue
            b_key = a_key.replace("lora_A", "lora_B")
            if b_key not in tensors:
                raise ValueError(f"missing paired tensor {b_key} in {path}")
            refs.setdefault(a_key, []).append((tensors[b_key].float() @ a.float()).cpu())
    return refs


def orthogonality_penalty(model, references: dict[str, list[torch.Tensor]]) -> torch.Tensor:
    """Mean squared cosine overlap between current and frozen dense LoRA updates."""
    named = dict(model.named_parameters())
    values = []
    for a_key, ref_deltas in references.items():
        # PEFT parameter paths use `lora_A.default.weight`, whereas exported
        # Diffusers keys use a `.lora_A.weight` fragment. Match by suffix.
        needle = a_key.replace(".weight", "")
        a_name = next((name for name in named if needle in name and name.endswith("lora_A.default.weight")), None)
        if a_name is None:
            continue
        b_name = a_name.replace("lora_A.default.weight", "lora_B.default.weight")
        if b_name not in named:
            continue
        current = named[b_name].float() @ named[a_name].float()
        current_norm = current.norm().clamp_min(1e-12)
        for reference in ref_deltas:
            fixed = reference.to(current.device, dtype=current.dtype)
            overlap = (current * fixed).sum() / (current_norm * fixed.norm().clamp_min(1e-12))
            values.append(overlap.square())
    if not values:
        return next(model.parameters()).new_zeros(())
    return torch.stack(values).mean()
