"""KnOTS-style shared-subspace alignment followed by TIES merging.

The implementation deliberately operates on the *effective* dense LoRA
updates, but aligns them before merging.  For each target module a shared
left/right basis is obtained from the joint SVD of all expert deltas.  TIES
then operates in the resulting small core matrix.  The final update is
re-factorised as an ordinary serialisable LoRA adapter.
"""
from __future__ import annotations

import json
import random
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


def _trim_and_sign_merge(
    cores: list[torch.Tensor], density: float, dare_drop: float, rng: random.Random
) -> torch.Tensor:
    trimmed = []
    for core in cores:
        count = max(1, int(core.numel() * density))
        threshold = torch.topk(core.abs().flatten(), count).values[-1]
        value = torch.where(core.abs() >= threshold, core, torch.zeros_like(core))
        if dare_drop:
            generator = torch.Generator(device=value.device).manual_seed(rng.randrange(2**31))
            keep = torch.rand(value.shape, generator=generator, device=value.device) >= dare_drop
            value = value * keep / (1.0 - dare_drop)
        trimmed.append(value)
    stack = torch.stack(trimmed)
    signs = torch.sign(stack.sum(0))
    aligned = torch.where(torch.sign(stack) == signs, stack, torch.zeros_like(stack))
    return aligned.sum(0) / aligned.ne(0).sum(0).clamp_min(1)


def _factorize(delta: torch.Tensor, rank: int, dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor, float]:
    u, singular, vh = torch.linalg.svd(delta, full_matrices=False)
    kept = min(rank, len(singular))
    root = singular[:kept].sqrt()
    a = root[:, None] * vh[:kept]
    b = u[:, :kept] * root[None, :]
    reconstruction = b @ a
    error = float((reconstruction - delta).norm() / (delta.norm() + 1e-12))
    return a.to(dtype).contiguous(), b.to(dtype).contiguous(), error


def merge(
    paths: list[Path], output: Path, *, density: float = 0.5, dare_drop: float = 0.0,
    basis_rank: int = 32, rank: int = 16, seed: int = 0,
    shard_index: int = 0, num_shards: int = 1,
) -> dict:
    """Create a KnOTS-TIES fused adapter from compatible independent experts."""
    if not 0 < density <= 1:
        raise ValueError("density must be in (0,1]")
    if not 0 <= dare_drop < 1:
        raise ValueError("dare_drop must be in [0,1)")
    if num_shards < 1 or not 0 <= shard_index < num_shards:
        raise ValueError('invalid shard index or count')
    tensors = [load_file(str(path / "pytorch_lora_weights.safetensors")) for path in paths]
    if not tensors:
        raise ValueError("at least one adapter is required")
    if any(set(item) != set(tensors[0]) for item in tensors[1:]):
        raise ValueError("adapter tensors mismatch")

    result: dict[str, torch.Tensor] = {}
    audit: dict[str, dict] = {}
    rng = random.Random(seed)
    for layer_index, (a_key, b_key) in enumerate(_pairs(tensors[0])):
        if layer_index % num_shards != shard_index:
            # Preserve the unsharded random-number stream: DARE draws one
            # seed per input expert, in the original layer iteration order.
            if dare_drop:
                for _ in tensors: rng.randrange(2**31)
            continue
        deltas = [item[b_key].float() @ item[a_key].float() for item in tensors]
        out_features, in_features = deltas[0].shape
        if any(delta.shape != (out_features, in_features) for delta in deltas):
            raise ValueError(f"incompatible dense delta shapes for {a_key}")
        # Joint SVD bases. Concatenating on the corresponding dimension keeps
        # information from every expert rather than adopting one reference LoRA.
        left, _, _ = torch.linalg.svd(torch.cat(deltas, dim=1), full_matrices=False)
        _, _, right_h = torch.linalg.svd(torch.cat(deltas, dim=0), full_matrices=False)
        shared_rank = min(basis_rank, left.shape[1], right_h.shape[0])
        u = left[:, :shared_rank]
        v = right_h[:shared_rank].T
        cores = [u.T @ delta @ v for delta in deltas]
        merged_core = _trim_and_sign_merge(cores, density, dare_drop, rng)
        merged = u @ merged_core @ v.T
        a, b, error = _factorize(merged, rank, tensors[0][a_key].dtype)
        result[a_key], result[b_key] = a, b
        projected = [float((u @ core @ v.T - delta).norm() / (delta.norm() + 1e-12)) for core, delta in zip(cores, deltas)]
        audit[a_key] = {
            "shared_basis_rank": shared_rank,
            "per_expert_projection_error": projected,
            "relative_svd_error": error,
        }

    if not result:
        raise ValueError('shard contains no LoRA layers')
    output.mkdir(parents=True, exist_ok=True)
    save_file({key: value.contiguous() for key, value in result.items()}, str(output / "pytorch_lora_weights.safetensors"))
    (output / "run.json").write_text(json.dumps({
        "method": "knots_dare_ties" if dare_drop else "knots_ties",
        "inputs": [str(path) for path in paths], "density": density, "dare_drop": dare_drop,
        "basis_rank": basis_rank, "rank": rank, "seed": seed, "shard_index":shard_index,
        "num_shards":num_shards, "audit": audit,
    }, indent=2) + "\n")
    return audit
