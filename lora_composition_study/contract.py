"""Shared contracts, provenance, routing, and adapter compatibility checks."""
from __future__ import annotations
import hashlib, json
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Mapping
import torch
from safetensors.torch import load_file

from . import EXPERTS, ACTIVE_SURFACE_EXPERTS, STUDY_VERSION

BASE_MODELS = {
    "wan22_1_3b": Path("/home/vault/v123be/v123be36/Wan2.2-1.3B-Diffusers"),
    "wan22_t2v_a14b": Path("/home/vault/v123be/v123be36/sceneweaver_models/Wan2.2-T2V-A14B-Diffusers"),
}

def sha256_path(path: Path) -> str:
    h = hashlib.sha256()
    if path.is_file():
        h.update(path.read_bytes())
    else:
        for p in sorted(x for x in path.rglob("*") if x.is_file() and x.name in {"model_index.json", "config.json"}):
            h.update(str(p.relative_to(path)).encode()); h.update(p.read_bytes())
    return h.hexdigest()

def l2_normalize(weights: Mapping[str, float]) -> dict[str, float]:
    norm = sum(float(v) ** 2 for v in weights.values()) ** .5
    return {k: (float(v) / norm if norm else 0.0) for k, v in weights.items()}

def active_experts(condition: Mapping[str, str]) -> tuple[str, ...]:
    # Surface study: properties explicitly present in the structured condition.
    names = tuple(x for x in ACTIVE_SURFACE_EXPERTS if condition.get(x, "na") != "na")
    return names or ("force",)

def validate_weights(weights: Mapping[str, float], allowed: tuple[str, ...]) -> dict[str, float]:
    if not set(weights).issubset(set(allowed)):
        raise ValueError(f"Incompatible experts: {sorted(set(weights)-set(allowed))}; allowed={allowed}")
    if any(float(v) < 0 for v in weights.values()):
        raise ValueError("Composition weights must be non-negative")
    normalized = l2_normalize(weights)
    if sum(v*v for v in normalized.values()) > 1.00001:
        raise AssertionError("L2 normalization failed")
    return normalized

def adapter_fingerprint(path: Path) -> dict:
    weight = path / "pytorch_lora_weights.safetensors"
    run = path / "run.json"
    if not weight.is_file() or not run.is_file():
        raise FileNotFoundError(f"Incomplete adapter: {path}")
    tensors = load_file(str(weight))
    return {"path": str(path), "sha256": sha256_path(weight), "keys": sorted(tensors),
            "shapes": {k: list(v.shape) for k,v in tensors.items()}, "run": json.loads(run.read_text())}

def validate_adapter_set(adapter_paths: Mapping[str, Path], base_id: str) -> dict[str, dict]:
    if base_id not in BASE_MODELS or not BASE_MODELS[base_id].is_dir():
        raise FileNotFoundError(f"Base {base_id} is unavailable: {BASE_MODELS.get(base_id)}")
    fps = {name: adapter_fingerprint(path) for name,path in adapter_paths.items()}
    expected_base = sha256_path(BASE_MODELS[base_id] / 'model_index.json')
    for name, fp in fps.items():
        if fp['run'].get('base_id') != base_id or fp['run'].get('base_fingerprint') != expected_base:
            raise ValueError(f'{name} does not match the requested base checkpoint')
    first = next(iter(fps.values()))
    for name, fp in fps.items():
        if fp["keys"] != first["keys"] or fp["shapes"] != first["shapes"]:
            raise ValueError(f"{name} has incompatible LoRA tensors")
        for key in ("rank", "lr"):
            if fp["run"].get(key) != first["run"].get(key):
                raise ValueError(f"{name} has incompatible {key}")
    return {"study_version": STUDY_VERSION, "base_id": base_id,
            "base_fingerprint": sha256_path(BASE_MODELS[base_id]), "adapters": fps}

@dataclass(frozen=True)
class GenerationSpec:
    method: str; base_id: str; prompt: str; seed: int; conditions: dict
    active_experts: tuple[str, ...]; raw_weights: dict[str, float]; normalized_weights: dict[str, float]
    frames: int = 97; fps: int = 12; height: int = 256; width: int = 448; steps: int = 20; guidance: float = 5.0
    def record(self) -> dict: return asdict(self) | {"study_version": STUDY_VERSION}
