"""Choose one KnOTS grid candidate using validation loss only.

This is intentionally a small post-array selector: every grid worker writes a
complete rank-16 candidate plus validation score, and this program materialises
only the minimum-score candidate after all workers have returned successfully.
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", choices=("knots_ties", "knots_dare_ties"), required=True)
    parser.add_argument("--grid-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--expected", type=int, default=9)
    args = parser.parse_args()
    summaries = sorted(args.grid_root.glob("basis_*_density_*/method_summary.json"))
    if len(summaries) != args.expected:
        raise RuntimeError(f"expected {args.expected} completed grid summaries, found {len(summaries)}")
    candidates = []
    for summary_path in summaries:
        summary = json.loads(summary_path.read_text())
        if summary.get("method") != args.method:
            raise ValueError(f"wrong method in {summary_path}: {summary.get('method')}")
        if summary.get("selection_split") != "validation":
            raise ValueError(f"non-validation selection in {summary_path}")
        selected = summary.get("selected")
        if not isinstance(selected, dict) or "validation_loss" not in selected:
            raise ValueError(f"missing selected candidate in {summary_path}")
        fused = summary_path.parent / "fused_adapter"
        if not (fused / "pytorch_lora_weights.safetensors").is_file() or not (fused / "run.json").is_file():
            raise FileNotFoundError(f"incomplete fused candidate: {fused}")
        candidates.append({
            "grid_summary": str(summary_path), "fused_adapter": str(fused),
            "basis_rank": selected["basis_rank"], "density": selected["density"],
            "validation_loss": float(selected["validation_loss"]),
        })
    best = min(candidates, key=lambda row: row["validation_loss"])
    destination = args.output / "fused_adapter"
    if destination.exists():
        raise FileExistsError(f"refusing to overwrite an existing selected adapter: {destination}")
    args.output.mkdir(parents=True, exist_ok=True)
    shutil.copytree(best["fused_adapter"], destination)
    (args.output / "method_summary.json").write_text(json.dumps({
        "method": args.method, "selection_split": "validation", "grid_root": str(args.grid_root),
        "candidate_count": len(candidates), "selected": best, "candidates": candidates,
    }, indent=2) + "\n")


if __name__ == "__main__":
    main()
