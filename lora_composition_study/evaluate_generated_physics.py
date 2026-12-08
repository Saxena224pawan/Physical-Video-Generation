"""Evaluate physics expressed by generated pool-table videos.

This is deliberately separate from denoising MSE.  Denoising MSE is useful
while selecting an adapter, but it is calculated on a noised *reference*
video.  This program measures motion in the generated MP4s themselves and
tests whether controlled prompt changes induce the expected visual effects.

The automatic tracker is conservative: a video without a sufficiently long
ball track is marked ``unscorable`` rather than assigned a poor score.  Its
per-frame track is written to JSON so it can be audited or replaced with a
manual track before any final human-study claim is made.
"""
from __future__ import annotations

import argparse
import json
import math
import pickle
from collections import defaultdict
from pathlib import Path
from statistics import mean
from typing import Any, Iterable

import cv2
import numpy as np

from .render_comparison_v2 import METHODS, cells, runs

ROOT = Path("video_physical/lora_composition_study")
EPS = 1e-8
DIRECTION = {
    "left": np.array([-1.0, 0.0]), "right": np.array([1.0, 0.0]),
    "up": np.array([0.0, -1.0]), "down": np.array([0.0, 1.0]),
}


def _finite(value: Any) -> float | None:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if math.isfinite(result) else None


def read_video(path: Path, frame_limit: int = 97) -> tuple[list[np.ndarray], float]:
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise FileNotFoundError(f"Cannot decode generated video: {path}")
    fps = float(capture.get(cv2.CAP_PROP_FPS) or 0.0)
    frames: list[np.ndarray] = []
    while len(frames) < frame_limit:
        ok, frame = capture.read()
        if not ok:
            break
        frames.append(frame)
    capture.release()
    return frames, fps


def _hough_candidates(frame: np.ndarray) -> list[tuple[float, float, float, float]]:
    """Return (x, y, radius, cost) circle candidates for a pool ball."""
    gray = cv2.medianBlur(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), 5)
    height, width = gray.shape
    minimum = max(3, round(min(height, width) * 0.012))
    maximum = max(minimum + 1, round(min(height, width) * 0.12))
    circles = cv2.HoughCircles(gray, cv2.HOUGH_GRADIENT, dp=1.2,
                               minDist=max(10, minimum * 2), param1=90,
                               param2=18, minRadius=minimum, maxRadius=maximum)
    if circles is None:
        return []
    return [(float(x), float(y), float(radius), 0.0) for x, y, radius in circles[0][:24]]


def _motion_candidates(previous: np.ndarray | None, frame: np.ndarray) -> list[tuple[float, float, float, float]]:
    """Supply compact moving blobs when circle detection is unavailable."""
    if previous is None:
        return []
    delta = cv2.absdiff(cv2.cvtColor(previous, cv2.COLOR_BGR2GRAY), cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY))
    _, mask = cv2.threshold(delta, 22, 255, cv2.THRESH_BINARY)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    result: list[tuple[float, float, float, float]] = []
    height, width = mask.shape
    for contour in contours:
        area = cv2.contourArea(contour)
        if not 8 <= area <= 0.04 * height * width:
            continue
        (x, y), radius = cv2.minEnclosingCircle(contour)
        if radius < 2:
            continue
        result.append((float(x), float(y), float(radius), 0.65))
    return sorted(result, key=lambda item: item[2], reverse=True)[:24]


def track_ball(frames: list[np.ndarray]) -> dict[str, Any]:
    """Track the most temporally consistent small circular/moving object.

    A dynamic-programming path prevents one-frame detections from becoming a
    trajectory.  Missing frames are retained as nulls; feature extraction
    rejects tracks that do not meet the requested coverage threshold.
    """
    if not frames:
        return {"detections": [], "coverage": 0.0, "tracker": "hough_motion_v1"}
    candidates: list[list[tuple[float, float, float, float]]] = []
    previous: np.ndarray | None = None
    for frame in frames:
        circles = _hough_candidates(frame)
        motion = _motion_candidates(previous, frame)
        # Static circular table features (for example pockets) are common.
        # A circle that overlaps a moving blob is therefore substantially
        # preferred; a circle is still retained as a fallback at a stop.
        found: list[tuple[float, float, float, float]] = []
        for x, y, radius, _ in circles:
            overlaps_motion = any(np.hypot(x - mx, y - my) <= radius + mr + 8 for mx, my, mr, _ in motion)
            found.append((x, y, radius, 0.08 if overlaps_motion else 0.90))
        found.extend(motion)
        # Exact duplicate candidates make the dynamic-programming state noisy.
        unique: list[tuple[float, float, float, float]] = []
        for item in found:
            if not any(np.hypot(item[0] - old[0], item[1] - old[1]) < 3 for old in unique):
                unique.append(item)
        candidates.append(unique[:32])
        previous = frame

    height, width = frames[0].shape[:2]
    diagonal = float(np.hypot(width, height))
    # State zero is an explicit missing detection, with a moderate cost.  This
    # lets a trajectory bridge a brief Hough failure but discourages all-null.
    states = [[(0.0, 0.0, 0.0, 0.9)] + row for row in candidates]
    costs: list[np.ndarray] = [np.array([state[3] for state in states[0]], dtype=float)]
    back: list[np.ndarray] = []
    for index in range(1, len(states)):
        current = np.full(len(states[index]), np.inf)
        prior_choice = np.zeros(len(states[index]), dtype=np.int32)
        for now, target in enumerate(states[index]):
            for old, source in enumerate(states[index - 1]):
                if source[2] == 0 or target[2] == 0:
                    transition = 0.35
                else:
                    transition = min(3.0, 5.0 * np.hypot(target[0] - source[0], target[1] - source[1]) / diagonal)
                candidate_cost = costs[-1][old] + target[3] + transition
                if candidate_cost < current[now]:
                    current[now], prior_choice[now] = candidate_cost, old
        costs.append(current)
        back.append(prior_choice)
    choice = int(np.argmin(costs[-1]))
    path: list[tuple[float, float, float, float]] = []
    for index in range(len(states) - 1, -1, -1):
        path.append(states[index][choice])
        if index:
            choice = int(back[index - 1][choice])
    path.reverse()
    detections = [None if point[2] == 0 else {"x": round(point[0], 3), "y": round(point[1], 3), "radius": round(point[2], 3)} for point in path]
    found = sum(point is not None for point in detections)
    return {"detections": detections, "coverage": found / len(frames), "tracker": "hough_motion_v1", "frame_size": [width, height]}


def _interpolate_short_gaps(points: list[dict[str, float] | None], maximum_gap: int = 3) -> np.ndarray:
    output = np.full((len(points), 2), np.nan, dtype=float)
    for index, point in enumerate(points):
        if point is not None:
            output[index] = [point["x"], point["y"]]
    known = np.flatnonzero(np.isfinite(output[:, 0]))
    for left, right in zip(known, known[1:]):
        if 1 < right - left <= maximum_gap + 1:
            for missing in range(left + 1, right):
                weight = (missing - left) / (right - left)
                output[missing] = (1 - weight) * output[left] + weight * output[right]
    return output


def trajectory_features(points: list[dict[str, float] | None], frame_size: Iterable[int], direction: str | None = None) -> dict[str, Any]:
    """Image-space motion features; returns null metrics for inadequate tracks."""
    width, height = list(frame_size)
    xy = _interpolate_short_gaps(points)
    valid = np.isfinite(xy[:, 0])
    coverage = float(valid.mean()) if len(valid) else 0.0
    result: dict[str, Any] = {"track_coverage": coverage, "scorable": coverage >= 0.70}
    if not result["scorable"]:
        return result
    first, last = int(np.flatnonzero(valid)[0]), int(np.flatnonzero(valid)[-1])
    segment = xy[first:last + 1]
    # Only fully observed velocities are used: we do not manufacture motion
    # across a long tracker failure.
    velocities = np.diff(segment, axis=0)
    velocity_valid = np.isfinite(velocities).all(axis=1)
    speeds = np.linalg.norm(velocities[velocity_valid], axis=1)
    if len(speeds) < 8:
        result["scorable"] = False
        return result
    displacement = segment[np.isfinite(segment).all(axis=1)][-1] - segment[np.isfinite(segment).all(axis=1)][0]
    diagonal = float(np.hypot(width, height))
    third = max(2, len(speeds) // 3)
    initial_speed = float(np.median(speeds[:third]))
    final_speed = float(np.median(speeds[-third:]))
    # A rebound is a substantial change in velocity direction.  The score is
    # its post/pre speed ratio, weighted by directional reversal.
    rebound_ratio: float | None = None
    reversal_strength = 0.0
    for index in range(2, len(segment) - 2):
        before = segment[index] - segment[index - 2]
        after = segment[index + 2] - segment[index]
        if not (np.isfinite(before).all() and np.isfinite(after).all()):
            continue
        before_norm, after_norm = np.linalg.norm(before), np.linalg.norm(after)
        if before_norm < 1 or after_norm < 1:
            continue
        reversal = max(0.0, -float(np.dot(before, after) / (before_norm * after_norm)))
        if reversal > reversal_strength:
            reversal_strength = reversal
            rebound_ratio = float(after_norm / (before_norm + EPS))
    direction_cosine: float | None = None
    if direction in DIRECTION and np.linalg.norm(displacement) > EPS:
        direction_cosine = float(np.dot(displacement, DIRECTION[direction]) / (np.linalg.norm(displacement) + EPS))
    result.update({
        "displacement_norm": float(np.linalg.norm(displacement) / diagonal),
        "initial_speed_px_frame": initial_speed,
        "final_speed_px_frame": final_speed,
        "speed_retention": float(final_speed / (initial_speed + EPS)),
        "deceleration_proxy": float((initial_speed - final_speed) / (initial_speed + EPS)),
        "reversal_strength": reversal_strength,
        "rebound_ratio": rebound_ratio,
        "direction_cosine": direction_cosine,
    })
    return result


def ground_truth_features(row: dict[str, Any]) -> dict[str, Any]:
    """Record trusted simulator motion for audit; never use it for tuning."""
    path = ROOT / "data/composition_v1/extracted/test" / row["date"] / row["uuid"] / "animation_data.pkl"
    if not path.exists():
        return {"available": False, "reason": "animation_data.pkl missing"}
    # Dataset files are from the immutable local PhyCo archive, not user input.
    with path.open("rb") as handle:
        animation = pickle.load(handle)
    trajectories: list[tuple[float, list[list[float]]]] = []
    for value in animation.values() if isinstance(animation, dict) else []:
        positions = value.get("position") if isinstance(value, dict) else None
        if not isinstance(positions, list) or len(positions) < 8:
            continue
        try:
            xyz = [[float(v[0]), float(v[1]), float(v[2])] for v in positions[:97]]
        except (TypeError, ValueError, IndexError):
            continue
        variation = float(np.linalg.norm(np.asarray(xyz[-1]) - np.asarray(xyz[0])))
        trajectories.append((variation, xyz))
    if not trajectories:
        return {"available": False, "reason": "no usable trajectory"}
    _, xyz = max(trajectories, key=lambda item: item[0])
    positions = np.asarray(xyz, dtype=float)
    delta = np.diff(positions[:, :2], axis=0)
    speeds = np.linalg.norm(delta, axis=1)
    third = max(2, len(speeds) // 3)
    return {
        "available": True, "source": str(path),
        "world_displacement": float(np.linalg.norm(positions[-1, :2] - positions[0, :2])),
        "world_initial_speed": float(np.median(speeds[:third])),
        "world_speed_retention": float(np.median(speeds[-third:]) / (np.median(speeds[:third]) + EPS)),
    }


def _pairwise(records: list[dict[str, Any]], property_name: str) -> dict[str, Any]:
    """Evaluate controlled high/low contrasts, matching all nuisance factors."""
    observations = _property_observations(records, property_name)
    outcomes = [item["hard_win"] for item in observations.values()]
    soft_support = [item["soft_adherence"] for item in observations.values()]
    summary = _rate_summary(outcomes, "comparable_pairs", "expected_effect_rate")
    summary["soft_adherence"] = _numeric_summary(soft_support, "soft_adherence")
    return summary


def _property_observations(records: list[dict[str, Any]], property_name: str) -> dict[tuple[Any, ...], dict[str, float | bool]]:
    """Return one continuous, matched response score per property/seed cell."""
    group_keys = ["force_band", "friction_band", "restitution_band", "direction"]
    group_keys.remove(f"{property_name}_band")
    grouped: dict[tuple[Any, ...], dict[str, dict[str, Any]]] = defaultdict(dict)
    for record in records:
        features = record["features"]
        if not features.get("scorable"):
            continue
        # The seed is part of the pairing key for the multi-seed benchmark.
        key = (record.get("seed_index", 0), *(record["conditions"][key] for key in group_keys))
        grouped[key][record["conditions"][f"{property_name}_band"]] = features
    observations: dict[tuple[Any, ...], dict[str, float | bool]] = {}
    for key, pair in grouped.items():
        if not {"high", "low"} <= set(pair):
            continue
        low, high = pair["low"], pair["high"]
        if property_name == "force":
            expected, opposite = high.get("displacement_norm"), low.get("displacement_norm")
        elif property_name == "friction":
            # With high friction the ball should retain *less* speed.  Put
            # low-friction retention in the numerator so larger is correct.
            expected, opposite = low.get("speed_retention"), high.get("speed_retention")
        else:
            expected, opposite = high.get("rebound_ratio"), low.get("rebound_ratio")
        if _finite(expected) is None or _finite(opposite) is None:
            continue
        expected_value, opposite_value = float(expected), float(opposite)
        # This is a bounded, continuous effect-strength score. Equal outcomes
        # score .50; expected is twice opposite scores .667; a reversal falls
        # below .50.  It is deliberately not described as a calibrated model
        # probability: it is a probability-like normalized response share.
        observations[key] = {
            "hard_win": expected_value > opposite_value,
            "soft_adherence": expected_value / (expected_value + opposite_value + EPS),
        }
    return observations


def _rate_summary(outcomes: list[bool], count_name: str, rate_name: str) -> dict[str, Any]:
    """Deterministic non-parametric 95% bootstrap interval for a rate."""
    if not outcomes:
        return {count_name: 0, rate_name: None, f"{rate_name}_ci95": None}
    values = np.asarray(outcomes, dtype=float)
    generator = np.random.default_rng(20261018)
    bootstrap = generator.choice(values, size=(2000, len(values)), replace=True).mean(axis=1)
    return {
        count_name: len(outcomes), rate_name: float(values.mean()),
        f"{rate_name}_ci95": [float(np.quantile(bootstrap, .025)), float(np.quantile(bootstrap, .975))],
    }


def _numeric_summary(values: list[float], name: str) -> dict[str, Any]:
    """Deterministic bootstrap interval for a bounded continuous metric."""
    if not values:
        return {"count": 0, name: None, f"{name}_ci95": None}
    samples = np.asarray(values, dtype=float)
    generator = np.random.default_rng(20261018)
    bootstrap = generator.choice(samples, size=(2000, len(samples)), replace=True).mean(axis=1)
    return {
        "count": len(samples), name: float(samples.mean()),
        f"{name}_ci95": [float(np.quantile(bootstrap, .025)), float(np.quantile(bootstrap, .975))],
    }


def _direction_observations(records: list[dict[str, Any]]) -> dict[tuple[Any, ...], float]:
    """Return a soft direction score for each exact control cell and seed."""
    result: dict[tuple[Any, ...], float] = {}
    for record in records:
        value = record["features"].get("direction_cosine")
        if not record["features"].get("scorable") or _finite(value) is None:
            continue
        conditions = record["conditions"]
        key = (record.get("seed_index", 0), *(conditions[name] for name in ("force_band", "friction_band", "restitution_band", "direction")))
        result[key] = (float(value) + 1.0) / 2.0
    return result


def _paired_improvement(method_values: dict[tuple[Any, ...], float], base_values: dict[tuple[Any, ...], float]) -> dict[str, Any]:
    """Compare a method with Base on exactly the same prompt/seed units."""
    keys = sorted(set(method_values) & set(base_values))
    deltas = [method_values[key] - base_values[key] for key in keys]
    return {
        "matched_units": len(deltas),
        "mean_soft_adherence_delta": _numeric_summary(deltas, "mean_soft_adherence_delta"),
        "probability_better_than_base": _rate_summary(
            [delta > 0 for delta in deltas], "matched_units", "probability_better_than_base"
        ),
    }


def paired_vs_base(method_records: list[dict[str, Any]], base_records: list[dict[str, Any]]) -> dict[str, Any]:
    """Matched seed-wise comparisons, not an unpaired score ranking."""
    result = {
        "direction": _paired_improvement(_direction_observations(method_records), _direction_observations(base_records)),
    }
    for property_name in ("force", "friction", "restitution"):
        method = {key: float(value["soft_adherence"]) for key, value in _property_observations(method_records, property_name).items()}
        base = {key: float(value["soft_adherence"]) for key, value in _property_observations(base_records, property_name).items()}
        result[property_name] = _paired_improvement(method, base)
    return result


def summarize(method_records: list[dict[str, Any]]) -> dict[str, Any]:
    scorable = [item for item in method_records if item["features"].get("scorable")]
    direction = [item["features"].get("direction_cosine") for item in scorable]
    direction = [value for value in direction if value is not None]
    # Map cosine [-1, 1] to a scale where .50 is orthogonal/no directional
    # preference, 1 is perfectly requested direction, and 0 is opposite.
    direction_soft = [(value + 1.0) / 2.0 for value in direction]
    return {
        "videos": len(method_records), "scorable_videos": len(scorable),
        "tracking_coverage_mean": mean(item["features"]["track_coverage"] for item in method_records) if method_records else None,
        # Cosine > .5 means motion is within 60 degrees of the requested
        # screen direction.  A near-orthogonal path must not count as success.
        "direction_compliance": _rate_summary([value > .5 for value in direction], "scorable_direction_videos", "rate"),
        "direction_soft_adherence": _numeric_summary(direction_soft, "soft_adherence"),
        "force_contrast": _pairwise(method_records, "force"),
        "friction_contrast": _pairwise(method_records, "friction"),
        "restitution_contrast": _pairwise(method_records, "restitution"),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-id", choices=("wan22_1_3b", "wan22_t2v_a14b"), required=True)
    parser.add_argument("--evaluation-id", default="evaluation_v2")
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--methods", nargs="*", choices=METHODS, default=list(METHODS))
    parser.add_argument("--max-cases", type=int, default=None,
                        help="Optional smoke-test limit; omitted evaluates every frozen rendered cell.")
    parser.add_argument("--seed-replicas", type=int, default=1,
                        help="Number of matched seed folders (seed_00, seed_01, ...) beneath renders/.")
    parser.add_argument("--screen-direction-confirmed", action="store_true", help="Use direction labels only after confirming they correspond to screen coordinates.")
    parser.add_argument("--from-per-video", type=Path, default=None,
                        help="Regenerate summaries from an existing per_video.jsonl without rerunning tracking.")
    args = parser.parse_args()
    output = args.output or (runs(args.base_id) / args.evaluation_id / "generated_physics")
    output.mkdir(parents=True, exist_ok=True)
    cases = cells()
    if args.seed_replicas < 1:
        raise ValueError("--seed-replicas must be positive")
    if args.max_cases is not None:
        if args.max_cases < 1:
            raise ValueError("--max-cases must be positive")
        cases = cases[:args.max_cases]
    records: list[dict[str, Any]] = []
    if args.from_per_video is not None:
        records = [json.loads(line) for line in args.from_per_video.read_text(encoding="utf-8").splitlines() if line.strip()]
        if any(record.get("base_id") != args.base_id for record in records):
            raise ValueError("--from-per-video contains records from a different base")
        if not args.screen_direction_confirmed:
            for record in records:
                record.get("features", {}).pop("direction_cosine", None)
    cases_to_evaluate = cases if args.from_per_video is None else []
    for seed_index in range(args.seed_replicas):
        for index, row in enumerate(cases_to_evaluate):
            case = f"{index:02d}_{row['force_band']}F_{row['friction_band']}Mu_{row['restitution_band']}E_{row['direction']}"
            for method in args.methods:
                render_root = runs(args.base_id) / args.evaluation_id / "renders"
                if args.seed_replicas > 1:
                    render_root = render_root / f"seed_{seed_index:02d}"
                video = render_root / case / f"{method}.mp4"
                entry: dict[str, Any] = {"base_id": args.base_id, "method": method, "sample_id": row["sample_id"], "case": case,
                                         "seed_index": seed_index,
                                         "conditions": {key: row[key] for key in ("force_band", "friction_band", "restitution_band", "direction")},
                                         "video": str(video), "ground_truth": ground_truth_features(row)}
                try:
                    frames, fps = read_video(video)
                    track = track_ball(frames)
                    entry.update({"decoded_frames": len(frames), "fps": fps, "track": track,
                                  "features": trajectory_features(track["detections"], track.get("frame_size", [448, 256]), row["direction"] if args.screen_direction_confirmed else None)})
                except (FileNotFoundError, cv2.error, OSError) as error:
                    entry.update({"decoded_frames": 0, "track": {"detections": [], "coverage": 0.0},
                                  "features": {"track_coverage": 0.0, "scorable": False}, "error": str(error)})
                records.append(entry)
    if args.from_per_video is None:
        (output / "per_video.jsonl").write_text("".join(json.dumps(row, sort_keys=True) + "\n" for row in records), encoding="utf-8")
    records_by_method = {method: [row for row in records if row["method"] == method] for method in args.methods}
    by_method = {method: summarize(method_records) for method, method_records in records_by_method.items()}
    base_records = records_by_method.get("base", [])
    paired = {method: paired_vs_base(method_records, base_records) for method, method_records in records_by_method.items() if method != "base"}
    report = {"schema_version": 1, "base_id": args.base_id, "evaluation_id": args.evaluation_id,
              "control_cells": len(cases), "seed_replicas": args.seed_replicas,
              "generated_cases": len(cases) * args.seed_replicas, "expected_frames": 97, "fps": 12,
              "metric_scope": "UNVALIDATED image-space trajectory proxies; not evidence of physical correctness or human-study results",
              "tracker_accuracy_validated": False, "screen_direction_confirmed": args.screen_direction_confirmed,
              "limitations": ["Track coverage is not tracking accuracy", "Physical proxies need independent human-annotated validation", "Single-camera image motion can confound camera and object motion"],
              "soft_adherence_definition": "expected_response / (expected_response + opposite_response); .50 is neutral, >.50 favors the requested physical response",
              "methods": by_method, "paired_vs_base": paired, "per_video": str(output / "per_video.jsonl")}
    (output / "report.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
