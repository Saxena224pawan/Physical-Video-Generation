"""Generate reproducible base-Wan videos for every pilot training caption."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description="Run base Wan inference on a caption manifest.")
    parser.add_argument("--manifest", type=Path, default=Path("video_physical/data/phyco_pilot/manifests/training_manifest.jsonl"))
    parser.add_argument("--model-dir", type=Path, default=Path("/home/vault/v123be/v123be36/Wan2.2-1.3B-Diffusers"))
    parser.add_argument("--output-root", type=Path, default=Path("video_physical/results/baseline_phyco_pilot"))
    parser.add_argument("--num-frames", type=int, default=97, help="Wan requires 4k+1 frames.")
    parser.add_argument("--fps", type=int, default=12)
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--seed-base", type=int, default=41000)
    args = parser.parse_args()
    if (args.num_frames - 1) % 4:
        raise ValueError("Wan inference num_frames must be 4k+1.")
    if not args.model_dir.is_dir():
        raise FileNotFoundError(f"Wan model directory not found: {args.model_dir}")

    import torch
    from diffusers import WanPipeline
    from diffusers.utils import export_to_video

    if not torch.cuda.is_available():
        raise RuntimeError("Wan baseline inference requires a CUDA GPU.")
    entries = [json.loads(line) for line in args.manifest.read_text(encoding="utf-8").splitlines() if line.strip()]
    args.output_root.mkdir(parents=True, exist_ok=True)
    pipe = WanPipeline.from_pretrained(str(args.model_dir), torch_dtype=torch.bfloat16).to("cuda")
    negative = "blurry, distorted, scene cut, extra objects, people, text, teleportation"
    for index, entry in enumerate(entries):
        prompt = Path(entry["caption"]).read_text(encoding="utf-8").strip()
        sample_dir = args.output_root / entry["split"] / entry["sample_id"].replace(":", "_")
        video_path = sample_dir / "generated.mp4"
        metadata_path = sample_dir / "metadata.json"
        if metadata_path.is_file() and video_path.is_file():
            continue
        sample_dir.mkdir(parents=True, exist_ok=True)
        seed = args.seed_base + index
        result = pipe(
            prompt=prompt,
            negative_prompt=negative,
            height=480,
            width=832,
            num_frames=args.num_frames,
            num_inference_steps=args.steps,
            guidance_scale=5.0,
            generator=torch.Generator(device="cuda").manual_seed(seed),
        )
        export_to_video(result.frames[0], str(video_path), fps=args.fps)
        metadata_path.write_text(json.dumps({
            "method": "base_wan",
            "source_sample_id": entry["sample_id"],
            "prompt": prompt,
            "seed": seed,
            "model_dir": str(args.model_dir),
            "num_frames": args.num_frames,
            "fps": args.fps,
            "inference_steps": args.steps,
            "guidance_scale": 5.0,
        }, indent=2) + "\n", encoding="utf-8")
        print(json.dumps({"completed": index + 1, "total": len(entries), "sample_id": entry["sample_id"]}), flush=True)


if __name__ == "__main__":
    main()
