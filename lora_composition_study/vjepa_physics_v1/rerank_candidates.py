"""Locked best-of-four selection over existing v3 candidates; never renders MP4s."""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from .common import sha256_file, write_jsonl


BLOCKS = ((0, 1, 2, 3), (4, 5, 6, 7))
NUMERIC_TRACKER_FEATURES = ("track_coverage", "direction_cosine", "displacement_norm", "initial_speed_px_frame", "speed_retention", "deceleration_proxy", "reversal_strength", "rebound_ratio")


def _bootstrap(values: list[float], seed: int = 20261027, samples: int = 2000) -> dict[str, float]:
    if not values:
        return {"mean": float("nan"), "lower": float("nan"), "upper": float("nan")}
    values_array = np.asarray(values, dtype=float); rng = np.random.default_rng(seed)
    means = rng.choice(values_array, size=(samples, len(values_array)), replace=True).mean(axis=1)
    return {"mean": float(values_array.mean()), "lower": float(np.quantile(means, .025)), "upper": float(np.quantile(means, .975))}


def _selection_records(scores: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, int], list[dict[str, Any]]] = defaultdict(list)
    for row in scores:
        grouped[(str(row["method"]), int(row["cell_index"]))].append(row)
    output = []
    for (method, cell_index), values in sorted(grouped.items()):
        by_seed = {int(row["seed_index"]): row for row in values}
        for block in BLOCKS:
            candidates = [by_seed[seed] for seed in block if seed in by_seed]
            if len(candidates) != 4:
                raise RuntimeError(f"{method} cell {cell_index} block {block} has {len(candidates)}, expected exactly four scored existing videos")
            selected = min(candidates, key=lambda row: float(row["energy_correct"]))
            paths = [Path(row["video"]) for row in candidates]
            if not all(path.is_file() for path in paths):
                raise RuntimeError(f"A reranking candidate does not exist for {method}, cell {cell_index}, block {block}")
            output.append({
                "method": method, "cell_index": cell_index, "sample_id": selected["sample_id"], "conditions": selected["conditions"],
                "seed_block": list(block), "candidate_paths": [str(path.resolve()) for path in paths],
                "candidate_sha256": [sha256_file(path) for path in paths], "candidate_energies": [float(row["energy_correct"]) for row in candidates],
                "selected_path": str(Path(selected["video"]).resolve()), "selected_sha256": sha256_file(Path(selected["video"])),
                "selected_seed_index": int(selected["seed_index"]), "selected_energy": float(selected["energy_correct"]),
            })
    return output


def _tracker_summary(selections: list[dict[str, Any]], tracker_rows: list[dict[str, Any]]) -> dict[str, Any]:
    tracks = {str(Path(row["video"]).resolve()): row for row in tracker_rows}
    differences: dict[str, list[float]] = defaultdict(list)
    selected_values: dict[str, list[float]] = defaultdict(list)
    candidate_means: dict[str, list[float]] = defaultdict(list)
    for selection in selections:
        selected = tracks.get(selection["selected_path"])
        candidates = [tracks.get(path) for path in selection["candidate_paths"]]
        if selected is None or any(value is None for value in candidates):
            continue
        for name in NUMERIC_TRACKER_FEATURES:
            selected_value = selected.get("features", {}).get(name)
            values = [candidate.get("features", {}).get(name) for candidate in candidates]
            if selected_value is None or any(value is None for value in values):
                continue
            try:
                selected_float, candidate_mean = float(selected_value), float(np.mean([float(value) for value in values]))
            except (TypeError, ValueError):
                continue
            selected_values[name].append(selected_float); candidate_means[name].append(candidate_mean); differences[name].append(selected_float - candidate_mean)
    return {name: {"selected": _bootstrap(selected_values[name]), "candidate_block_mean": _bootstrap(candidate_means[name]), "paired_difference": _bootstrap(differences[name])} for name in NUMERIC_TRACKER_FEATURES}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scores", type=Path, required=True, help="generated_scores.jsonl from score_worldmodel")
    parser.add_argument("--tracker-per-video", type=Path, required=True, help="independent tracker per_video.jsonl")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    scores = [json.loads(line) for line in args.scores.read_text().splitlines() if line.strip()]
    tracker = [json.loads(line) for line in args.tracker_per_video.read_text().splitlines() if line.strip()]
    selections = _selection_records(scores)
    args.output.mkdir(parents=True, exist_ok=True)
    write_jsonl(args.output / "reranking_selections.jsonl", selections)
    by_method: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for selection in selections: by_method[selection["method"]].append(selection)
    report = {"candidate_blocks": [list(block) for block in BLOCKS], "selection_metric": "minimum frozen-world-model correct-condition energy", "methods": {}}
    for method, method_selections in sorted(by_method.items()):
        report["methods"][method] = {
            "selections": len(method_selections), "selected_energy": _bootstrap([float(item["selected_energy"]) for item in method_selections]),
            "tracker_independent_outcomes": _tracker_summary(method_selections, [row for row in tracker if row.get("method") == method]),
        }
    (args.output / "reranking_report.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"selection_manifest": str(args.output / "reranking_selections.jsonl"), "methods": len(by_method), "selections": len(selections)}, indent=2))


if __name__ == "__main__":
    main()
