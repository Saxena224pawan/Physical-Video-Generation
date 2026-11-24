"""Validate PhyCo object identity and contact timing from segmentation videos."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from statistics import median
from typing import Any

import cv2
import numpy as np


def _ball_bgr(record: dict[str, Any]) -> np.ndarray:
    rgb = record["physics_target"]["ball"].get("segmentation_color_rgb")
    if not isinstance(rgb, list) or len(rgb) != 3:
        raise ValueError(f"{record['sample_id']} has no usable ball segmentation color")
    return np.asarray(list(reversed(rgb)), dtype=np.int16)


def _mask_for_color(frame: np.ndarray, target_bgr: np.ndarray, tolerance: int) -> np.ndarray:
    difference = np.abs(frame.astype(np.int16) - target_bgr.reshape(1, 1, 3))
    return np.all(difference <= tolerance, axis=2).astype(np.uint8)


def validate_record(record: dict[str, Any], tolerance: int = 28, min_pixels: int = 16) -> dict[str, Any]:
    """Track the metadata-identified ball through a segmentation video."""
    video = Path(record["source_files"]["segmentation.mp4"])
    capture = cv2.VideoCapture(str(video))
    if not capture.isOpened():
        raise FileNotFoundError(f"Cannot decode segmentation video: {video}")
    expected_frames = int(record["video_timing"]["frame_count"])
    target_bgr = _ball_bgr(record)
    detections: list[dict[str, float] | None] = []
    while len(detections) < expected_frames:
        ok, frame = capture.read()
        if not ok:
            break
        mask = _mask_for_color(frame, target_bgr, tolerance)
        area = int(mask.sum())
        if area < min_pixels:
            detections.append(None)
            continue
        ys, xs = np.nonzero(mask)
        detections.append({"x": float(xs.mean()), "y": float(ys.mean()), "area": float(area)})
    capture.release()

    observed_frames = len(detections)
    found = [item for item in detections if item is not None]
    target_contact = int(record["physics_target"]["contact_frame_ground_truth"])
    visible_contact = target_contact < observed_frames and detections[target_contact] is not None
    # A stable ID requires both a long unbroken observation and no vanishing at
    # the known physics contact event.
    contiguous = 0
    best_contiguous = 0
    for item in detections:
        contiguous = contiguous + 1 if item is not None else 0
        best_contiguous = max(best_contiguous, contiguous)
    return {
        "sample_id": record["sample_id"],
        "split": record["split"],
        "segmentation_video": str(video),
        "expected_frame_count": expected_frames,
        "decoded_frame_count": observed_frames,
        "frame_count_matches": observed_frames == expected_frames,
        "target_color_bgr": target_bgr.tolist(),
        "color_tolerance": tolerance,
        "tracking_success_rate": len(found) / expected_frames if expected_frames else 0.0,
        "longest_contiguous_track": best_contiguous,
        "object_id_stable": len(found) == expected_frames and best_contiguous == expected_frames,
        "contact_frame_ground_truth": target_contact,
        "object_visible_at_contact": visible_contact,
        "median_mask_area_pixels": median(item["area"] for item in found) if found else None,
        "detections": detections,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate PhyCo segmentation identity and contact visibility.")
    parser.add_argument("--input", type=Path, default=Path("video_physical/data/phyco_pilot/manifests/normalized_samples.jsonl"))
    parser.add_argument("--output", type=Path, default=Path("video_physical/data/phyco_pilot/reports/segmentation_validation.jsonl"))
    parser.add_argument("--tolerance", type=int, default=28)
    args = parser.parse_args()
    records = [json.loads(line) for line in args.input.read_text(encoding="utf-8").splitlines() if line.strip()]
    results = [validate_record(record, args.tolerance) for record in records]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("".join(json.dumps(result, sort_keys=True) + "\n" for result in results), encoding="utf-8")
    print(json.dumps({
        "samples": len(results),
        "frame_count_matches": sum(result["frame_count_matches"] for result in results),
        "stable_object_ids": sum(result["object_id_stable"] for result in results),
        "visible_at_contact": sum(result["object_visible_at_contact"] for result in results),
        "median_tracking_success_rate": median(result["tracking_success_rate"] for result in results),
        "output": str(args.output),
    }, indent=2))


if __name__ == "__main__":
    main()
