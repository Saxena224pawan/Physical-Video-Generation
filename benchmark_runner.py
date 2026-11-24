"""Small CLI runner for benchmark evaluation.

This is the first executable benchmark harness for the physics LoRA study.
It evaluates a set of synthetic gravity/bounce cases and writes a JSON summary.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List

try:
    from video_physical.benchmark import (
        compute_bounce_metrics,
        compute_composition_score,
        compute_gravity_metrics,
    )
except ModuleNotFoundError:  # pragma: no cover - direct package-local execution fallback
    from benchmark import compute_bounce_metrics, compute_composition_score, compute_gravity_metrics


def run_sample_case(case: Dict[str, Any]) -> Dict[str, Any]:
    kind = case["kind"]
    if kind == "gravity":
        metrics = compute_gravity_metrics(case["times"], case["positions"], case["target_gravity"])
        return {"kind": kind, **metrics}
    if kind == "bounce":
        metrics = compute_bounce_metrics(
            pre_impact_velocity=case["pre_impact_velocity"],
            post_impact_velocity=case["post_impact_velocity"],
            target_restitution=case["target_restitution"],
            pre_peak_height=case["pre_peak_height"],
            post_peak_height=case["post_peak_height"],
        )
        return {"kind": kind, **metrics}
    raise ValueError(f"Unsupported benchmark kind: {kind}")


def run_benchmark(cases: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    return [run_sample_case(case) for case in cases]


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the physics benchmark for gravity and bounce cases.")
    parser.add_argument("--output", type=str, default="video_physical/results/benchmark_summary.json")
    args = parser.parse_args()

    cases = [
        {
            "kind": "gravity",
            "times": [0.0, 0.5, 1.0, 1.5, 2.0],
            "positions": [0.0, 1.22625, 4.905, 11.03125, 19.62],
            "target_gravity": 9.81,
        },
        {
            "kind": "bounce",
            "pre_impact_velocity": 2.0,
            "post_impact_velocity": 1.4,
            "target_restitution": 0.7,
            "pre_peak_height": 1.0,
            "post_peak_height": 0.49,
        },
    ]

    results = run_benchmark(cases)
    score = compute_composition_score(0.9, 0.8)
    results.append({"kind": "composition", "composition_score": score})

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
