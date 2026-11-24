"""Combine frozen v3 tracker records with tracker results for new fusion methods.

Legacy methods are read from their immutable v3 ``per_video.jsonl``. New
methods are tracked from v4 MP4s only after their dependent rendering arrays
have completed. This avoids rerendering or changing any frozen baseline asset.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2

from .evaluate_generated_physics import (
    ground_truth_features, paired_vs_base, read_video, summarize, track_ball,
    trajectory_features,
)
from .render_comparison_v2 import METHODS as LEGACY_METHODS, cells


ROOT = Path("video_physical/lora_composition_study")
BASE_ID = "wan22_t2v_a14b"
NEW_METHODS = ("cat_soup", "knots_ties", "knots_dare_ties", "osrm_knots_ties")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evaluation-id", default="evaluation_v4_new_methods")
    parser.add_argument("--seed-replicas", type=int, default=8)
    parser.add_argument(
        "--legacy-per-video", type=Path,
        default=ROOT / "runs/wan22_t2v_a14b/evaluation_v3_multiseed/generated_physics/per_video.jsonl",
    )
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()
    if args.seed_replicas != 8:
        raise ValueError("the frozen A14B v3/v4 benchmark uses exactly eight shared seeds")
    if not args.legacy_per_video.is_file():
        raise FileNotFoundError(f"missing frozen legacy tracker records: {args.legacy_per_video}")
    output = args.output or (ROOT / "runs/wan22_t2v_a14b" / args.evaluation_id / "generated_physics_unified")
    output.mkdir(parents=True, exist_ok=True)

    legacy = [json.loads(line) for line in args.legacy_per_video.read_text(encoding="utf-8").splitlines() if line.strip()]
    expected_legacy = set(LEGACY_METHODS)
    if {row.get("method") for row in legacy} != expected_legacy:
        raise ValueError("legacy per-video records do not contain the exact frozen v3 method set")
    if any(row.get("base_id") != BASE_ID for row in legacy):
        raise ValueError("legacy records are from a different base")

    render_root = ROOT / "runs/wan22_t2v_a14b" / args.evaluation_id / "renders"
    new_records = []
    for seed_index in range(args.seed_replicas):
        for cell_index, row in enumerate(cells()):
            case = f"{cell_index:02d}_{row['force_band']}F_{row['friction_band']}Mu_{row['restitution_band']}E_{row['direction']}"
            for method in NEW_METHODS:
                video = render_root / f"seed_{seed_index:02d}" / case / f"{method}.mp4"
                if not video.is_file() or video.stat().st_size == 0:
                    raise FileNotFoundError(f"incomplete v4 render set; missing {video}")
                entry = {
                    "base_id": BASE_ID, "method": method, "sample_id": row["sample_id"], "case": case,
                    "seed_index": seed_index,
                    "conditions": {key: row[key] for key in ("force_band", "friction_band", "restitution_band", "direction")},
                    "video": str(video), "ground_truth": ground_truth_features(row),
                }
                try:
                    frames, fps = read_video(video)
                    track = track_ball(frames)
                    entry.update({"decoded_frames": len(frames), "fps": fps, "track": track,
                                  "features": trajectory_features(track["detections"], track.get("frame_size", [448, 256]), row["direction"])})
                except (FileNotFoundError, cv2.error, OSError) as error:
                    # Decode failures are retained as explicit unscorable
                    # observations, never silently dropped from a method.
                    entry.update({"decoded_frames": 0, "track": {"detections": [], "coverage": 0.0},
                                  "features": {"track_coverage": 0.0, "scorable": False}, "error": str(error)})
                new_records.append(entry)

    records = legacy + new_records
    all_methods = tuple(LEGACY_METHODS) + NEW_METHODS
    records_by_method = {method: [row for row in records if row["method"] == method] for method in all_methods}
    expected_per_method = len(cells()) * args.seed_replicas
    if any(len(rows) != expected_per_method for rows in records_by_method.values()):
        raise RuntimeError("incomplete method record set after tracker evaluation")
    report = {
        "schema_version": 1, "base_id": BASE_ID, "evaluation_id": args.evaluation_id,
        "control_cells": len(cells()), "seed_replicas": args.seed_replicas,
        "expected_frames": 97, "fps": 12,
        "legacy_per_video": str(args.legacy_per_video), "new_render_root": str(render_root),
        "legacy_methods": list(LEGACY_METHODS), "new_methods": list(NEW_METHODS),
        "metric_scope": "generated MP4 trajectory contrasts; not denoising MSE or human-study results",
        "methods": {method: summarize(rows) for method, rows in records_by_method.items()},
        "paired_vs_base": {method: paired_vs_base(rows, records_by_method["base"]) for method, rows in records_by_method.items() if method != "base"},
        "per_video": str(output / "per_video.jsonl"),
    }
    (output / "per_video.jsonl").write_text("".join(json.dumps(row, sort_keys=True) + "\n" for row in records), encoding="utf-8")
    (output / "report.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
