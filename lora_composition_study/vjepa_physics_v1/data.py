"""Immutable PhyCo split construction and bounded RGB-video preparation."""
from __future__ import annotations

import json
import math
import shutil
import tarfile
from collections import Counter
from pathlib import Path, PurePosixPath
from typing import Any, Iterable

from video_physical.lora_composition_study.conversion import convert_97
from .common import COMPOSITION_ROOT, RAW_ARCHIVE_ROOT, read_jsonl, stable_rank, training_stats, write_jsonl


def _direction(vector: Any) -> str:
    if not isinstance(vector, (list, tuple)) or len(vector) < 2:
        raise ValueError("force_vector_world is missing or malformed")
    angle = (math.degrees(math.atan2(float(vector[1]), float(vector[0]))) + 360.0) % 360.0
    return "right" if angle < 45 or angle >= 315 else "up" if angle < 135 else "left" if angle < 225 else "down"


def _metadata_row(metadata: dict[str, Any], archive: Path, date: str, uuid: str) -> dict[str, Any]:
    forces = metadata.get("applied_forces_simulator", metadata.get("forces", []))
    if not forces:
        raise ValueError("no applied force")
    force = forces[0]
    magnitude = force.get("force_magnitude", force.get("magnitude"))
    vector = force.get("force_vector_world", force.get("direction"))
    return {
        "scenario": "pool_table_force",
        "archive": str(archive),
        "date": date,
        "uuid": uuid,
        "sample_id": f"pool_table_force:{date}:{uuid}",
        "force": float(magnitude),
        "direction": _direction(vector),
        "friction": float(metadata["pool_table_friction"]),
        "restitution": float(metadata["pool_table_restitution"]),
    }


def scan_archives(archive_root: Path = RAW_ARCHIVE_ROOT) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Read only metadata members and return usable records plus archive provenance."""
    rows: list[dict[str, Any]] = []
    inventory: list[dict[str, Any]] = []
    for archive in sorted(archive_root.glob("20*.tar.gz")):
        parsed: dict[tuple[str, str], dict[str, Any]] = {}
        rgb_members: set[tuple[str, str]] = set()
        malformed = 0
        with tarfile.open(archive, "r:gz") as handle:
            for member in handle:
                if not member.isfile():
                    continue
                parts = PurePosixPath(member.name).parts
                if len(parts) != 3:
                    continue
                if parts[2] == "rgba.mp4":
                    rgb_members.add((parts[0], parts[1]))
                if parts[2] != "metadata.json":
                    continue
                source = handle.extractfile(member)
                try:
                    if source is None:
                        raise ValueError("unreadable member")
                    metadata = json.load(source)
                    parsed[(parts[0], parts[1])] = _metadata_row(metadata, archive, parts[0], parts[1])
                except (KeyError, TypeError, ValueError, json.JSONDecodeError):
                    malformed += 1
                finally:
                    if source is not None:
                        source.close()
        usable_rows = [row for key, row in parsed.items() if key in rgb_members]
        rows.extend(usable_rows)
        inventory.append({
            "archive": str(archive), "bytes": archive.stat().st_size,
            "usable_metadata_rows": len(usable_rows), "skipped_metadata_rows": malformed,
            "metadata_without_rgb": len(parsed) - len(usable_rows),
        })
    return rows, inventory


def add_training_bands(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Annotate bands only for readable reporting; statistics remain continuous."""
    output = [dict(row) for row in rows]
    for name in ("force", "friction", "restitution"):
        values = sorted(float(row[name]) for row in output)
        if not values:
            continue
        low, high = values[len(values) // 4], values[(3 * len(values)) // 4]
        for row in output:
            value = float(row[name])
            row[f"{name}_band"] = "low" if value <= low else "high" if value >= high else "middle"
    return output


def frozen_ids(split: str) -> set[str]:
    return {str(row["sample_id"]) for row in read_jsonl(COMPOSITION_ROOT / "manifests" / f"{split}.jsonl")}


def build_splits(rows: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    """Protect composition_v1 validation/test IDs before assigning worldmodel_v1."""
    development = frozen_ids("validation")
    audit = frozen_ids("test")
    overlap = development & audit
    if overlap:
        raise ValueError(f"Frozen validation/test overlap: {len(overlap)} IDs")
    by_id = {str(row["sample_id"]): dict(row) for row in rows}
    missing = (development | audit) - set(by_id)
    if missing:
        raise ValueError(f"Frozen composition IDs absent from raw archive index: {len(missing)}")
    splits = {
        "train": [dict(row) for row in rows if row["sample_id"] not in development | audit],
        "development": [by_id[sample_id] for sample_id in sorted(development)],
        "test": [by_id[sample_id] for sample_id in sorted(audit)],
    }
    for split, split_rows in splits.items():
        for row in split_rows:
            row["split"] = split
    if set(row["sample_id"] for row in splits["train"]) & (development | audit):
        raise AssertionError("held-out IDs entered worldmodel training")
    return {name: sorted(value, key=lambda row: stable_rank(str(row["sample_id"]))) for name, value in splits.items()}


def attach_existing_clips(splits: dict[str, list[dict[str, Any]]]) -> None:
    """Reuse the frozen clips only when the ID and split are exact matches."""
    clip_manifest = COMPOSITION_ROOT / "manifests" / "composition_clips.jsonl"
    if not clip_manifest.exists():
        return
    clips = {str(row["sample_id"]): row for row in read_jsonl(clip_manifest)}
    aliases = {"validation": "development", "test": "test", "train": "train"}
    for split, rows in splits.items():
        for row in rows:
            clip = clips.get(str(row["sample_id"]))
            if clip is not None and aliases.get(str(clip.get("split"))) == split:
                row["video"] = str(clip["video"])
                row["frame_count"] = int(clip.get("frame_count", 97))
                row["fps"] = int(clip.get("fps", 12))


def extract_and_convert(splits: dict[str, list[dict[str, Any]]], scratch_root: Path) -> list[dict[str, Any]]:
    """Extract only RGB temporarily, convert it, then remove temporary source files.

    This deliberately does not call the generic PhyCo extractor: V-JEPA needs
    no segmentation/depth/trajectory files and writing those 60k extra files
    would exhaust shared-storage file quotas.
    """
    required = {name: [row for row in rows if not row.get("video")] for name, rows in splits.items()}
    converted = []
    pending = {row["sample_id"]: row for rows in required.values() for row in rows}
    by_archive: dict[str, dict[tuple[str, str], dict[str, Any]]] = {}
    for row in pending.values():
        by_archive.setdefault(str(row["archive"]), {})[(str(row["date"]), str(row["uuid"]))] = row
    staging = scratch_root / "_rgb_staging"
    try:
        for archive_name, wanted in by_archive.items():
            with tarfile.open(archive_name, "r:gz") as handle:
                for member in handle:
                    if not member.isfile():
                        continue
                    parts = PurePosixPath(member.name).parts
                    if len(parts) != 3 or parts[2] != "rgba.mp4" or (parts[0], parts[1]) not in wanted:
                        continue
                    source = wanted[(parts[0], parts[1])]
                    temporary = staging / source["split"] / parts[0] / parts[1] / "rgba.mp4"
                    temporary.parent.mkdir(parents=True, exist_ok=True)
                    archive_stream = handle.extractfile(member)
                    if archive_stream is None:
                        raise RuntimeError(f"Cannot read {member.name} from {archive_name}")
                    with archive_stream, temporary.open("wb") as output:
                        while block := archive_stream.read(1024 * 1024):
                            output.write(block)
                    item = {"sample_id": source["sample_id"], "split": source["split"], "caption": "PhyCo pool-table-force video for latent world-model training.",
                            "source_files": {"rgba.mp4": str(temporary)}}
                    video = convert_97(item, scratch_root / "clips_12fps")
                    temporary.unlink()
                    source.update(video)
                    converted.append(video)
    finally:
        # This tree is created solely by this function and contains only
        # temporary RGB bytes, including a partially extracted member on error.
        shutil.rmtree(staging, ignore_errors=True)
    missing = [row["sample_id"] for rows in splits.values() for row in rows if not row.get("video")]
    if missing:
        raise RuntimeError(f"Video conversion failed for {len(missing)} samples")
    return converted


def manifest_summary(splits: dict[str, list[dict[str, Any]]], inventory: list[dict[str, Any]]) -> dict[str, Any]:
    train = splits["train"]
    cells = Counter((row.get("force_band"), row.get("friction_band"), row.get("restitution_band"), row["direction"]) for row in train)
    return {
        "version": "worldmodel_v1", "counts": {name: len(rows) for name, rows in splits.items()},
        "train_control_normalization": training_stats(train), "train_control_cells": len(cells),
        "source_archives": inventory, "window": {"frames": 16, "fps": 4, "context": 4, "prediction": 12},
        "stored_clip": {"frames": 97, "fps": 12},
        "held_out_policy": "composition_v1 validation and test IDs are excluded from worldmodel_v1 training",
    }


def write_splits(root: Path, splits: dict[str, list[dict[str, Any]]], inventory: list[dict[str, Any]]) -> None:
    manifest_root = root / "manifests"
    for name, rows in splits.items():
        write_jsonl(manifest_root / f"{name}.jsonl", rows)
    summary = manifest_summary(splits, inventory)
    (manifest_root / "worldmodel_v1_summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    (manifest_root / "control_normalization.json").write_text(json.dumps(summary["train_control_normalization"], indent=2, sort_keys=True) + "\n", encoding="utf-8")
