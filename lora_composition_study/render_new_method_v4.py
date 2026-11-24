"""Render one newly materialised A14B adapter on the frozen v3 prompt/seed suite.

The array index is deliberately a *seed replica*, not a cell: each task loads
the 14B pipeline once and renders all 32 control cells for one shared seed.
This makes a newly completed fusion method an eight-task, 256-video addition
to the frozen benchmark rather than 256 expensive model initialisations.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

from .render_comparison_v2 import cells
from .run_composition_method import BASES


ROOT = Path("video_physical/lora_composition_study")
METHOD_ADAPTERS = {
    "cat_soup": ROOT / "runs/wan22_t2v_a14b/cat_soup/fused_adapter",
    "knots_ties": ROOT / "runs/wan22_t2v_a14b/knots_ties/fused_adapter",
    "knots_dare_ties": ROOT / "runs/wan22_t2v_a14b/knots_dare_ties/fused_adapter",
    "osrm_knots_ties": ROOT / "runs/wan22_t2v_a14b/osrm_knots_ties/fused_adapter",
}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", required=True, choices=tuple(METHOD_ADAPTERS))
    parser.add_argument("--evaluation-id", default="evaluation_v4_new_methods")
    parser.add_argument("--seed-index", type=int, default=int(os.environ.get("SLURM_ARRAY_TASK_ID", "0")))
    parser.add_argument("--seed-replicas", type=int, default=8)
    args = parser.parse_args()
    if not 0 <= args.seed_index < args.seed_replicas:
        raise IndexError(f"seed index {args.seed_index} outside 0..{args.seed_replicas - 1}")

    adapter = METHOD_ADAPTERS[args.method]
    weights = adapter / "pytorch_lora_weights.safetensors"
    run = adapter / "run.json"
    if not weights.is_file() or not run.is_file():
        raise FileNotFoundError(f"incomplete adapter for {args.method}: {adapter}")
    adapter_run = json.loads(run.read_text())
    seed = 861000 + args.seed_index
    output = ROOT / "runs/wan22_t2v_a14b" / args.evaluation_id / "renders" / f"seed_{args.seed_index:02d}"

    import torch
    from diffusers import WanPipeline
    from diffusers.utils import export_to_video

    pipe = WanPipeline.from_pretrained(str(BASES["wan22_t2v_a14b"]), torch_dtype=torch.bfloat16)
    pipe.load_lora_weights(str(adapter), adapter_name=args.method)
    pipe.enable_model_cpu_offload(device="cuda")
    pipe.enable_lora()
    pipe.set_adapters((args.method,), adapter_weights=[1.0])

    for cell_index, row in enumerate(cells()):
        case = f"{cell_index:02d}_{row['force_band']}F_{row['friction_band']}Mu_{row['restitution_band']}E_{row['direction']}"
        destination = output / case
        destination.mkdir(parents=True, exist_ok=True)
        target = destination / f"{args.method}.mp4"
        if target.is_file() and target.stat().st_size > 0:
            continue
        frames = pipe(
            prompt=row["caption"], height=256, width=448, num_frames=97,
            num_inference_steps=20, guidance_scale=5.0,
            generator=torch.Generator("cuda").manual_seed(seed),
        ).frames[0]
        export_to_video(frames, str(target), fps=12)
        (destination / f"{args.method}.json").write_text(json.dumps({
            "base_id": "wan22_t2v_a14b", "evaluation_id": args.evaluation_id,
            "method": args.method, "sample_id": row["sample_id"], "prompt": row["caption"],
            "conditions": {key: row[key] for key in ("force_band", "friction_band", "restitution_band", "direction")},
            "seed": seed, "seed_index": args.seed_index, "cell_index": cell_index,
            "frames": 97, "fps": 12, "height": 256, "width": 448,
            "adapter": str(adapter), "adapter_sha256": _sha256(weights), "adapter_run": adapter_run,
        }, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
