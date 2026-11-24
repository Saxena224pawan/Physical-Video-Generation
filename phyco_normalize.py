"""Normalize trusted local PhyCo metadata and trajectories into JSON manifests.

The archive copy is treated as immutable.  Normalized records are written next
to extracted pilot samples and retain both source (24 FPS) and project training
(12 FPS) time coordinates.
"""

from __future__ import annotations

import argparse
import json
import pickle
from pathlib import Path
from typing import Any, Iterable

from video_physical.phyco_dataset import SOURCE_FPS, TRAINING_FPS, TRAINING_FRAME_COUNT


def _number(value: Any, default: float | None = None) -> float | None:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _ball_metadata(metadata: dict[str, Any]) -> dict[str, Any]:
    """Extract the ball's per-object fields from PhyCo's columnar metadata."""
    objects = metadata.get("object_data", {})
    object_types = objects.get("type", [])
    try:
        index = object_types.index("ball")
    except ValueError:
        index = len(object_types) - 1 if object_types else 0

    def item(name: str, fallback: Any = None) -> Any:
        values = objects.get(name, [])
        return values[index] if isinstance(values, list) and index < len(values) else fallback

    return {
        "object_index": index,
        "object_type": item("type", "unknown"),
        "mass": _number(item("mass")),
        "friction": _number(item("friction", metadata.get("ball_friction"))),
        "restitution": _number(item("restitution", metadata.get("ball_restitution"))),
        "initial_position_world": item("position"),
        "scale_world": item("scale"),
        "segmentation_id": item("segmentation_id"),
        "segmentation_color_rgb": item("segmentation_color"),
    }


def _select_dynamic_trajectory(animation: dict[str, Any]) -> tuple[str, list[list[float]]]:
    """Choose the trajectory with the largest vertical displacement."""
    candidates: list[tuple[float, str, list[list[float]]]] = []
    for key, value in animation.items():
        positions = value.get("position") if isinstance(value, dict) else None
        if not isinstance(positions, list) or len(positions) < 3:
            continue
        try:
            xyz = [[float(point[0]), float(point[1]), float(point[2])] for point in positions]
        except (IndexError, TypeError, ValueError):
            continue
        displacement = max(point[2] for point in xyz) - min(point[2] for point in xyz)
        candidates.append((displacement, str(key), xyz))
    if not candidates:
        raise ValueError("animation_data.pkl contains no usable position trajectory")
    _, key, positions = max(candidates, key=lambda candidate: candidate[0])
    return key, positions


def normalize_sample(record: dict[str, Any]) -> dict[str, Any]:
    """Build a JSON-safe ground-truth record from one extracted PhyCo sample.

    ``animation_data.pkl`` is loaded only from the local dataset selected by
    the user.  Do not use this routine on untrusted pickle files.
    """
    files = record["files"]
    metadata = json.loads(Path(files["metadata.json"]).read_text(encoding="utf-8"))
    with Path(files["animation_data.pkl"]).open("rb") as handle:
        animation = pickle.load(handle)
    if not isinstance(animation, dict):
        raise ValueError("animation_data.pkl must contain a dictionary")

    trajectory_key, positions = _select_dynamic_trajectory(animation)
    positions = positions[:TRAINING_FRAME_COUNT]
    ground_z = sum(point[2] for point in positions[-min(10, len(positions)):]) / min(10, len(positions))
    heights = [point[2] - ground_z for point in positions]
    start_height = max(heights[0], 1e-8)
    minimum_index = min(range(len(heights)), key=heights.__getitem__)
    contact_threshold = min(heights) + 0.05 * max(start_height - min(heights), 1e-8)
    contact_frame = next((index for index, height in enumerate(heights) if height <= contact_threshold), minimum_index)

    frames = list(range(len(positions)))
    trajectory = {
        "frame": frames,
        "time_source_seconds": [frame / SOURCE_FPS for frame in frames],
        "time_training_seconds": [frame / TRAINING_FPS for frame in frames],
        "position_world": positions,
        "height_above_ground_world": heights,
        "height_normalized_to_initial": [height / start_height for height in heights],
    }
    ball = _ball_metadata(metadata)
    caption = "A rigid ball falls onto a platform and bounces."
    return {
        "schema_version": 1,
        "sample_id": record["sample_id"],
        "scenario": record["scenario"],
        "split": record["split"],
        "source_files": files,
        "video_timing": {
            "source_fps": SOURCE_FPS,
            "training_fps": TRAINING_FPS,
            "frame_count": len(frames),
            "retimed_for_training": True,
        },
        "caption": caption,
        "physics_target": {
            "ball": ball,
            "ground_z_world": ground_z,
            "contact_frame_ground_truth": contact_frame,
            "contact_time_source_seconds": contact_frame / SOURCE_FPS,
            "contact_time_training_seconds": contact_frame / TRAINING_FPS,
        },
        "trajectory_key": trajectory_key,
        "trajectory": trajectory,
    }


def normalize_manifest(input_path: Path, output_path: Path) -> list[dict[str, Any]]:
    records = [json.loads(line) for line in input_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    normalized: list[dict[str, Any]] = []
    for record in records:
        item = normalize_sample(record)
        sample_json = Path(record["sample_dir"]) / "sample.json"
        sample_json.write_text(json.dumps(item, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        item["sample_json"] = str(sample_json)
        normalized.append(item)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("".join(json.dumps(item, sort_keys=True) + "\n" for item in normalized), encoding="utf-8")
    return normalized


def main() -> None:
    parser = argparse.ArgumentParser(description="Normalize extracted PhyCo samples into trajectory manifests.")
    parser.add_argument("--input", type=Path, default=Path("video_physical/data/phyco_pilot/manifests/samples.jsonl"))
    parser.add_argument("--output", type=Path, default=Path("video_physical/data/phyco_pilot/manifests/normalized_samples.jsonl"))
    args = parser.parse_args()
    normalized = normalize_manifest(args.input, args.output)
    print(json.dumps({"normalized_samples": len(normalized), "output": str(args.output)}, indent=2))


if __name__ == "__main__":
    main()
