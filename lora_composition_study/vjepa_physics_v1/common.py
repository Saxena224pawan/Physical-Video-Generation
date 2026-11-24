"""Shared, dependency-light contracts for the V-JEPA physics experiment."""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any, Iterable

import numpy as np

STUDY_ROOT = Path("video_physical/lora_composition_study")
COMPOSITION_ROOT = STUDY_ROOT / "data/composition_v1"
EXPERIMENT_ROOT = STUDY_ROOT / "vjepa_physics_v1"
# `/scratch` is node-local on Alex. This pipeline spans multiple Slurm nodes,
# so clips and feature caches must live on a shared filesystem.
SHARED_STAGE_ROOT = Path("/home/vault/v123be/v123be36/video_physical/vjepa_physics_v1")
SCRATCH_ROOT = SHARED_STAGE_ROOT  # compatibility alias for existing CLI flags
RAW_ARCHIVE_ROOT = Path("/home/vault/v123be/v123be36/phyco_kubric/pool_table_force")
WINDOW_FRAMES = 16
SOURCE_FPS = 12
MODEL_FPS = 4
CONTEXT_FRAMES = 4
PREDICTION_FRAMES = WINDOW_FRAMES - CONTEXT_FRAMES
SPATIAL_SIDE = 4
CONTROL_NAMES = ("force_x", "force_y", "friction", "restitution")


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def write_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row, sort_keys=True) + "\n" for row in rows), encoding="utf-8")


def sha256_file(path: Path, chunk_size: int = 1 << 20) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def stable_rank(sample_id: str) -> int:
    return int(hashlib.sha256(("worldmodel_v1:" + sample_id).encode()).hexdigest(), 16)


def direction_components(direction: str, magnitude: float) -> tuple[float, float]:
    mapping = {"right": (1.0, 0.0), "left": (-1.0, 0.0), "up": (0.0, -1.0), "down": (0.0, 1.0)}
    if direction not in mapping:
        raise ValueError(f"Unsupported cardinal direction: {direction}")
    dx, dy = mapping[direction]
    return magnitude * dx, magnitude * dy


def training_stats(rows: list[dict[str, Any]]) -> dict[str, dict[str, float]]:
    if not rows:
        raise ValueError("Cannot normalize controls from an empty training split")
    result: dict[str, dict[str, float]] = {}
    for name in ("force", "friction", "restitution"):
        values = np.asarray([float(row[name]) for row in rows], dtype=np.float64)
        scale = float(values.std())
        result[name] = {"mean": float(values.mean()), "std": max(scale, 1e-8), "count": int(values.size)}
    return result


def normalize(value: float, stats: dict[str, float]) -> float:
    return (float(value) - float(stats["mean"])) / max(float(stats["std"]), 1e-8)


def control_schedule(row: dict[str, Any], stats: dict[str, dict[str, float]], transitions: int = WINDOW_FRAMES - 1) -> np.ndarray:
    """Return target-transition controls: impulse once, environment always."""
    if transitions < CONTEXT_FRAMES:
        raise ValueError("Transition count must include the context-to-future boundary")
    magnitude = normalize(float(row["force"]), stats["force"])
    fx, fy = direction_components(str(row["direction"]), magnitude)
    friction = normalize(float(row["friction"]), stats["friction"])
    restitution = normalize(float(row["restitution"]), stats["restitution"])
    output = np.zeros((transitions, len(CONTROL_NAMES)), dtype=np.float32)
    output[:, 2] = friction
    output[:, 3] = restitution
    # The impulse coincides with the first transition whose target is evaluated.
    output[CONTEXT_FRAMES - 1, 0:2] = (fx, fy)
    return output


def flipped_row(row: dict[str, Any], property_name: str, train_rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Return a deterministic counterfactual control without touching video pixels."""
    result = dict(row)
    if property_name == "direction":
        opposite = {"left": "right", "right": "left", "up": "down", "down": "up"}
        result["direction"] = opposite[str(row["direction"])]
        return result
    if property_name not in {"force", "friction", "restitution"}:
        raise ValueError(f"Unknown counterfactual property: {property_name}")
    values = sorted(float(item[property_name]) for item in train_rows)
    median = values[len(values) // 2]
    low, high = values[len(values) // 4], values[(3 * len(values)) // 4]
    result[property_name] = high if float(row[property_name]) <= median else low
    return result


def window_start(sample_id: str, epoch: int, frame_count: int = 97) -> int:
    """A reproducible 4-second window start for a training epoch."""
    stride = SOURCE_FPS // MODEL_FPS
    span = (WINDOW_FRAMES - 1) * stride + 1
    maximum = max(frame_count - span, 0)
    if maximum == 0:
        return 0
    seed = stable_rank(f"{sample_id}:{epoch}")
    return int(seed % (maximum + 1))


def canonical_test_cells() -> list[dict[str, Any]]:
    rows = read_jsonl(COMPOSITION_ROOT / "manifests/test.jsonl")
    output, seen = [], set()
    for row in rows:
        key = tuple(row[name] for name in ("force_band", "friction_band", "restitution_band", "direction"))
        if key not in seen:
            seen.add(key)
            output.append(row)
    if len(output) != 32:
        raise ValueError(f"Expected 32 frozen test cells, found {len(output)}")
    return output


def condition_key(row: dict[str, Any]) -> tuple[str, str, str, str]:
    return tuple(str(row[name]) for name in ("force_band", "friction_band", "restitution_band", "direction"))


def provenance_hash(paths: Iterable[Path]) -> str:
    digest = hashlib.sha256()
    for path in sorted(paths):
        digest.update(str(path).encode())
        digest.update(sha256_file(path).encode())
    return digest.hexdigest()
