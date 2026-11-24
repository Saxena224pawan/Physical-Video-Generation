"""Evaluate ground-truth gravity trajectories in normalized PhyCo manifests."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from statistics import median

from video_physical.benchmark import compute_gravity_metrics


def evaluate_record(record: dict) -> dict:
    trajectory = record["trajectory"]
    contact = int(record["physics_target"]["contact_frame_ground_truth"])
    times = trajectory["time_source_seconds"][:contact]
    heights = trajectory["height_above_ground_world"][:contact]
    if len(times) < 3:
        return {"sample_id": record["sample_id"], "status": "insufficient_precontact_frames"}
    downward = [heights[0] - height for height in heights]
    return {
        "sample_id": record["sample_id"],
        "split": record["split"],
        "contact_frame_ground_truth": contact,
        "status": "ok",
        **compute_gravity_metrics(times, downward, target_gravity=9.81),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate normalized PhyCo ground-truth trajectories.")
    parser.add_argument("--input", type=Path, default=Path("video_physical/data/phyco_pilot/manifests/normalized_samples.jsonl"))
    parser.add_argument("--output", type=Path, default=Path("video_physical/data/phyco_pilot/reports/ground_truth_metrics.jsonl"))
    args = parser.parse_args()
    records = [json.loads(line) for line in args.input.read_text(encoding="utf-8").splitlines() if line.strip()]
    results = [evaluate_record(record) for record in records]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("".join(json.dumps(result, sort_keys=True) + "\n" for result in results), encoding="utf-8")
    valid = [result for result in results if result["status"] == "ok"]
    print(json.dumps({
        "samples": len(results),
        "valid_gravity_fits": len(valid),
        "median_gravity_error": median(result["gravity_error"] for result in valid) if valid else None,
        "median_gravity_r2": median(result["gravity_r2"] for result in valid) if valid else None,
        "output": str(args.output),
    }, indent=2))


if __name__ == "__main__":
    main()
