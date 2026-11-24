"""Calibrate the frozen PhyCo world model and score immutable generated videos."""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch

from .common import CONTEXT_FRAMES, EXPERIMENT_ROOT, control_schedule, flipped_row, read_jsonl, sha256_file, write_jsonl
from .dataset import read_window
from .encoder import FrozenVJEPAEncoder
from .model import ActionConditionedPredictor, PredictorConfig, cosine_energy


def _load_model(path: Path, device: torch.device) -> ActionConditionedPredictor:
    state = torch.load(path, map_location=device, weights_only=False)
    model = ActionConditionedPredictor(PredictorConfig(**state["config"])).to(device)
    model.load_state_dict(state["state_dict"], strict=True)
    return model.eval()


def _energy(model: ActionConditionedPredictor, latents: torch.Tensor, controls: torch.Tensor) -> tuple[float, list[float]]:
    with torch.inference_mode():
        prediction = model.rollout(latents, controls)
        per = cosine_energy(prediction, latents[:, CONTEXT_FRAMES:])
    return float(per.mean()), [float(value) for value in per.mean(dim=(0, 2)).cpu()]


def _bootstrap(values: list[float], seed: int = 20261027, samples: int = 2000) -> dict[str, float]:
    if not values:
        return {"mean": float("nan"), "lower": float("nan"), "upper": float("nan")}
    rng = np.random.default_rng(seed)
    array = np.asarray(values, dtype=np.float64)
    draws = np.mean(rng.choice(array, size=(samples, len(array)), replace=True), axis=1)
    return {"mean": float(array.mean()), "lower": float(np.quantile(draws, .025)), "upper": float(np.quantile(draws, .975))}


def _record(model: ActionConditionedPredictor, latents: torch.Tensor, row: dict[str, Any], stats: dict, train_rows: list[dict[str, Any]]) -> dict[str, Any]:
    controls = torch.from_numpy(control_schedule(row, stats)).unsqueeze(0).to(latents.device)
    correct, horizon = _energy(model, latents, controls)
    result: dict[str, Any] = {"energy_correct": correct, "energy_horizon": horizon}
    for property_name in ("force", "direction", "friction", "restitution"):
        cf = flipped_row(row, property_name, train_rows)
        cf_energy, _ = _energy(model, latents, torch.from_numpy(control_schedule(cf, stats)).unsqueeze(0).to(latents.device))
        result[f"energy_counterfactual_{property_name}"] = cf_energy
        result[f"margin_{property_name}"] = cf_energy - correct
    return result


def _calibration_report(records: list[dict[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {"count": len(records), "properties": {}}
    all_margins: list[float] = []
    for property_name in ("force", "direction", "friction", "restitution"):
        margins = [float(row[f"margin_{property_name}"]) for row in records]
        all_margins.extend(margins)
        win = [1.0 if value > 0 else 0.0 for value in margins]
        result["properties"][property_name] = {"margin": _bootstrap(margins), "win_rate": _bootstrap(win)}
    shuffled = [float(row["margin_control_shuffled"]) for row in records if "margin_control_shuffled" in row]
    if shuffled:
        result["control_shuffled_baseline"] = {"margin": _bootstrap(shuffled), "win_rate": _bootstrap([1.0 if value > 0 else 0.0 for value in shuffled])}
    # Gate reflects every requested control, not an average that can hide failure.
    result["gate"] = {
        "passed": all(item["margin"]["lower"] > 0 and item["win_rate"]["lower"] > .5 for item in result["properties"].values()),
        "criterion": "each single-property paired margin bootstrap lower bound > 0 and win-rate lower bound > 0.5",
    }
    return result


def score_real(args: argparse.Namespace, model: ActionConditionedPredictor, device: torch.device, stats: dict, train_rows: list[dict]) -> None:
    cache = read_jsonl(args.cache_index)
    manifest = {row["sample_id"]: row for row in read_jsonl(args.manifest)}
    records = []
    latent_rows: list[tuple[torch.Tensor, dict[str, Any]]] = []
    for item in cache:
        if item["sample_id"] not in manifest:
            raise RuntimeError(f"Latent cache ID absent from requested manifest: {item['sample_id']}")
        payload = torch.load(item["latent_path"], map_location=device, weights_only=True)
        latents = payload["latents"].float().unsqueeze(0).to(device)
        record = {"sample_id": item["sample_id"], **_record(model, latents, manifest[item["sample_id"]], stats, train_rows)}
        records.append(record)
        latent_rows.append((latents, manifest[item["sample_id"]]))
    # A cyclic, ID-stable rotation is a true control-shuffled baseline: pixels
    # stay fixed while the entire action/environment vector comes from another
    # held-out clip. It is diagnostic only and never used to choose checkpoints.
    if len(latent_rows) > 1:
        ordered = sorted(latent_rows, key=lambda pair: str(pair[1]["sample_id"]))
        shuffled_rows = ordered[1:] + ordered[:1]
        by_id = {record["sample_id"]: record for record in records}
        for (latents, correct_row), (_, shuffled_row) in zip(ordered, shuffled_rows):
            shuffled_controls = torch.from_numpy(control_schedule(shuffled_row, stats)).unsqueeze(0).to(device)
            shuffled_energy, _ = _energy(model, latents, shuffled_controls)
            target = by_id[correct_row["sample_id"]]
            target["energy_control_shuffled"] = shuffled_energy
            target["margin_control_shuffled"] = shuffled_energy - float(target["energy_correct"])
    report = _calibration_report(records)
    report.update({"mode": "real_video_calibration", "manifest": str(args.manifest), "cache_index": str(args.cache_index), "checkpoint": str(args.checkpoint)})
    args.output.mkdir(parents=True, exist_ok=True)
    write_jsonl(args.output / "real_calibration_scores.jsonl", records)
    (args.output / "real_calibration_report.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(json.dumps(report["gate"], indent=2))


def _generated_items(renders: Path, test_manifest: Path) -> list[dict[str, Any]]:
    test_by_id = {row["sample_id"]: row for row in read_jsonl(test_manifest)}
    items: list[dict[str, Any]] = []
    for metadata in sorted(renders.glob("seed_*/*/*.json")):
        payload = json.loads(metadata.read_text())
        video = metadata.with_suffix(".mp4")
        sample_id = payload["sample_id"]
        if sample_id not in test_by_id:
            raise RuntimeError(f"Generated render does not reference frozen composition test ID: {sample_id}")
        if not video.exists():
            raise RuntimeError(f"Generated render metadata has no MP4: {video}")
        items.append({"metadata": payload, "video": video, "row": test_by_id[sample_id]})
    if not items:
        raise RuntimeError(f"No v3 render metadata under {renders}")
    return items


def score_generated(args: argparse.Namespace, model: ActionConditionedPredictor, device: torch.device, stats: dict, train_rows: list[dict]) -> None:
    calibration = json.loads(args.calibration.read_text())
    if not calibration.get("gate", {}).get("passed", False):
        raise RuntimeError("Refusing generated-video scoring: real-video calibration gate did not pass")
    encoder = FrozenVJEPAEncoder(args.encoder_checkpoint, device, args.encoder_revision)
    records = []
    for item in _generated_items(args.renders, args.manifest):
        frames = read_window(item["video"], 0).unsqueeze(0)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            latents = encoder.encode(frames).float()
        values = _record(model, latents, item["row"], stats, train_rows)
        records.append({"video": str(item["video"].resolve()), "video_sha256": sha256_file(item["video"]), "sample_id": item["row"]["sample_id"],
                        "method": item["metadata"]["method"], "seed": item["metadata"]["seed"], "seed_index": item["metadata"]["seed_index"], "cell_index": item["metadata"]["cell_index"],
                        "conditions": item["metadata"]["conditions"], **values})
    by_method: dict[str, list[dict]] = defaultdict(list)
    for row in records: by_method[row["method"]].append(row)
    summary = {method: {"count": len(rows), "energy_correct": _bootstrap([row["energy_correct"] for row in rows]),
                        **{f"margin_{name}": _bootstrap([row[f"margin_{name}"] for row in rows]) for name in ("force", "direction", "friction", "restitution")}}
               for method, rows in sorted(by_method.items())}
    args.output.mkdir(parents=True, exist_ok=True)
    write_jsonl(args.output / "generated_scores.jsonl", records)
    (args.output / "generated_score_report.json").write_text(json.dumps({"mode": "generated_video", "methods": summary, "count": len(records), "calibration": str(args.calibration)}, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"records": len(records), "methods": sorted(summary)}, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("real", "generated"), required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--train-manifest", type=Path, required=True)
    parser.add_argument("--control-normalization", type=Path, default=EXPERIMENT_ROOT / "manifests/control_normalization.json")
    parser.add_argument("--output", type=Path, default=EXPERIMENT_ROOT / "scores")
    parser.add_argument("--cache-index", type=Path)
    parser.add_argument("--calibration", type=Path)
    parser.add_argument("--renders", type=Path)
    parser.add_argument("--encoder-checkpoint", default="/home/vault/v123be/v123be36/models/vjepa2/vjepa2-vitl-fpc64-256")
    parser.add_argument("--encoder-revision", default=None)
    args = parser.parse_args()
    if args.mode == "real" and args.cache_index is None: parser.error("--cache-index is required in real mode")
    if args.mode == "generated" and (args.calibration is None or args.renders is None): parser.error("--calibration and --renders are required in generated mode")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = _load_model(args.checkpoint, device)
    stats, train_rows = json.loads(args.control_normalization.read_text()), read_jsonl(args.train_manifest)
    if args.mode == "real": score_real(args, model, device, stats, train_rows)
    else: score_generated(args, model, device, stats, train_rows)


if __name__ == "__main__":
    main()
