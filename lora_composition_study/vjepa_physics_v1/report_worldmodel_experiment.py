"""Create a compact, provenance-forward report for the V-JEPA experiment."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from .common import EXPERIMENT_ROOT, provenance_hash


def _read(path: Path | None) -> dict[str, Any] | None:
    return json.loads(path.read_text()) if path and path.exists() else None


def _line(label: str, value: Any) -> str:
    return f"| {label} | {value} |"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=EXPERIMENT_ROOT / "reports/worldmodel_v1")
    parser.add_argument("--summary", type=Path, default=EXPERIMENT_ROOT / "manifests/worldmodel_v1_summary.json")
    parser.add_argument("--checkpoint-provenance", type=Path, default=EXPERIMENT_ROOT / "provenance/vjepa2_checkpoint.json")
    parser.add_argument("--calibration", type=Path, default=EXPERIMENT_ROOT / "scores/real_calibration_report.json")
    parser.add_argument("--generated", type=Path, default=EXPERIMENT_ROOT / "scores/generated_score_report.json")
    parser.add_argument("--reranking", type=Path, default=EXPERIMENT_ROOT / "reranking/reranking_report.json")
    parser.add_argument("--job-ids", type=Path, default=None)
    args = parser.parse_args()
    files = [path for path in (args.summary, args.checkpoint_provenance, args.calibration, args.generated, args.reranking, args.job_ids) if path and path.exists()]
    summary, checkpoint, calibration, generated, reranking, jobs = (_read(args.summary), _read(args.checkpoint_provenance), _read(args.calibration), _read(args.generated), _read(args.reranking), _read(args.job_ids))
    payload = {"schema_version": 1, "experiment": "vjepa_physics_v1", "provenance_hash": provenance_hash(files) if files else None,
               "dataset": summary, "checkpoint": checkpoint, "calibration": calibration, "generated": generated, "reranking": reranking, "slurm_jobs": jobs}
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "report.json").write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    gate = (calibration or {}).get("gate", {})
    lines = ["# PhyCo V-JEPA 2 Action-Conditioned Physics Experiment", "", "## Locked outcome", "", "| Item | Value |", "| --- | --- |",
             _line("Real-video calibration gate", gate.get("passed", "not run")),
             _line("Gate criterion", gate.get("criterion", "not available")),
             _line("Training split", (summary or {}).get("counts", {}).get("train", "not prepared")),
             _line("Development split", (summary or {}).get("counts", {}).get("development", "not prepared")),
             _line("Held-out real audit", (summary or {}).get("counts", {}).get("test", "not prepared")),
             _line("Generated methods scored", len((generated or {}).get("methods", {}))),
             _line("Reranking methods", len((reranking or {}).get("methods", {}))),
             "", "## Interpretation", "", "World-model energy is a condition-consistency diagnostic, not a replacement for independent trajectory metrics or human ratings.",
             "Generated-video and reranking claims remain disabled unless the real-video calibration gate passes.", "", "## Provenance", "", f"`{payload['provenance_hash']}`"]
    (args.output / "report.md").write_text("\n".join(lines) + "\n")
    print(json.dumps({"report": str(args.output / "report.md"), "calibration_gate": gate.get("passed")}, indent=2))


if __name__ == "__main__":
    main()
