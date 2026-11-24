"""Render matched A14B physics controls over multiple shared random seeds."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from .methods.router import route
from .render_comparison_v2 import EXPERTS, METHODS, cells, runs, selected
from .run_composition_method import BASES


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-id", choices=("wan22_t2v_a14b",), default="wan22_t2v_a14b")
    parser.add_argument("--evaluation-id", default="evaluation_v3_multiseed")
    parser.add_argument("--seed-replicas", type=int, default=8)
    parser.add_argument("--index", type=int, default=int(os.environ.get("SLURM_ARRAY_TASK_ID", "0")))
    args = parser.parse_args()
    if args.seed_replicas < 2:
        raise ValueError("multi-seed benchmark requires at least two seed replicas")
    heldout = cells()
    total = len(heldout) * args.seed_replicas
    if not 0 <= args.index < total:
        raise IndexError(f"index {args.index} outside 0..{total - 1}")
    seed_index, cell_index = divmod(args.index, len(heldout))
    row = heldout[cell_index]
    # Every control cell shares this seed within a replica. This makes every
    # high-vs-low comparison a common-random-number paired experiment.
    seed = 861000 + seed_index
    method_runs = runs(args.base_id)
    output = method_runs / args.evaluation_id / "renders"

    import torch
    from diffusers import WanPipeline
    from diffusers.utils import export_to_video

    pipe = WanPipeline.from_pretrained(str(BASES[args.base_id]), torch_dtype=torch.bfloat16)
    study = Path("video_physical/lora_composition_study")
    for name in EXPERTS:
        pipe.load_lora_weights(str(study / "adapters" / args.base_id / name), adapter_name=name)
    for name, path in {
        "ties": method_runs / "ties/fused_adapter",
        "dare_ties": method_runs / "dare_ties/fused_adapter",
        "ziplora": method_runs / "ziplora/fused_pair_force_friction",
    }.items():
        pipe.load_lora_weights(str(path), adapter_name=name)
    pipe.enable_model_cpu_offload(device="cuda")

    zip_raw = selected(method_runs / "ziplora_plus_restitution/method_summary.json")
    specs: dict[str, dict[str, float] | None] = {
        "base": None,
        "force_expert": {"force": 1.0},
        "friction_expert": {"friction": 1.0},
        "restitution_expert": {"restitution": 1.0},
        "task_arithmetic": {name: 1 / 3**0.5 for name in EXPERTS},
        "lorahub": selected(method_runs / "lorahub/selected_weights.json"),
        "ties": {"ties": 1.0},
        "dare_ties": {"dare_ties": 1.0},
        "ziplora_force_friction": {"ziplora": 1.0},
        "ziplora_plus_restitution": {
            "ziplora": zip_raw.get("ziplora_force_friction", 0.0),
            "restitution": zip_raw.get("restitution", 0.0),
        },
    }
    _names, _raw, router_weights = route(
        {"force": row["force_band"], "friction": row["friction_band"], "restitution": row["restitution_band"]}, .5
    )
    specs["router"] = router_weights
    if tuple(specs) != METHODS:
        raise AssertionError("comparison method contract changed")

    case = f"{cell_index:02d}_{row['force_band']}F_{row['friction_band']}Mu_{row['restitution_band']}E_{row['direction']}"
    destination = output / f"seed_{seed_index:02d}" / case
    destination.mkdir(parents=True, exist_ok=True)
    for method, weights in specs.items():
        target = destination / f"{method}.mp4"
        if target.exists():
            continue
        if weights:
            names = tuple(name for name, value in weights.items() if value > 0)
            pipe.enable_lora()
            pipe.set_adapters(names, adapter_weights=[weights[name] for name in names])
        else:
            pipe.disable_lora()
        frames = pipe(
            prompt=row["caption"], height=256, width=448, num_frames=97,
            num_inference_steps=20, guidance_scale=5.0,
            generator=torch.Generator("cuda").manual_seed(seed),
        ).frames[0]
        export_to_video(frames, str(target), fps=12)
        (destination / f"{method}.json").write_text(json.dumps({
            "base_id": args.base_id, "evaluation_id": args.evaluation_id,
            "method": method, "sample_id": row["sample_id"], "prompt": row["caption"],
            "conditions": {key: row[key] for key in ("force_band", "friction_band", "restitution_band", "direction")},
            "seed": seed, "seed_index": seed_index, "cell_index": cell_index,
            "frames": 97, "fps": 12, "height": 256, "width": 448, "weights": weights,
        }, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
