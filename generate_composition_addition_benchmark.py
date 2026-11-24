"""Generate a matched-seed comparison of raw, normalized, and parameterized LoRA addition."""
import json
from pathlib import Path

SUITE = [
    ("restitution_low", "A rigid ball falls onto a platform with low restitution and barely rebounds."),
    ("restitution_high", "A rigid ball falls onto a platform with high restitution and rebounds high."),
    ("friction_low", "A rectangular brick slides far across a smooth flat surface with low friction."),
    ("friction_high", "A rectangular brick slides a short distance across a rough flat surface with high friction."),
    ("force_left", "A brick is pushed strongly toward the left across a flat surface."),
    ("force_right", "A brick is pushed strongly toward the right across a flat surface."),
    ("deformation_soft", "A soft elastic ball falls onto a platform, visibly deforms on impact, then recovers."),
    ("deformation_stiff", "A stiff elastic ball falls onto a platform with little deformation."),
]
NAMES = ("restitution", "friction", "force", "deformation")
PARAMETERIZED_RAW = [1.0, 0.5, 0.75, 1.25]
PARAMETERIZED_NORM = sum(weight * weight for weight in PARAMETERIZED_RAW) ** 0.5
METHODS = {
    "base": None,
    "simple_add": [1.0, 1.0, 1.0, 1.0],
    "normalized_add": [0.5, 0.5, 0.5, 0.5],
    "parameterized_add": [weight / PARAMETERIZED_NORM for weight in PARAMETERIZED_RAW],
}


def main() -> None:
    import torch
    from diffusers import WanPipeline
    from diffusers.utils import export_to_video

    root = Path("video_physical")
    out = Path(__import__("os").environ.get("OUTPUT_ROOT", str(root / "results" / "composition_addition_benchmark")))
    pipe = WanPipeline.from_pretrained(
        "/home/vault/v123be/v123be36/Wan2.2-1.3B-Diffusers", torch_dtype=torch.bfloat16
    ).to("cuda")
    for method, weights in METHODS.items():
        if weights is not None:
            for name in NAMES:
                pipe.load_lora_weights(str(root / "adapters_properties" / name), adapter_name=name)
            pipe.set_adapters(NAMES, adapter_weights=weights)
        for index, (label, prompt) in enumerate(SUITE):
            directory = out / label
            directory.mkdir(parents=True, exist_ok=True)
            target = directory / f"{method}.mp4"
            seed = 190000 + index
            if not target.exists():
                frames = pipe(
                    prompt=prompt, height=256, width=448, num_frames=97,
                    num_inference_steps=20, guidance_scale=5.0,
                    generator=torch.Generator("cuda").manual_seed(seed),
                ).frames[0]
                export_to_video(frames, str(target), fps=12)
            (directory / "spec.json").write_text(json.dumps({
                "label": label, "prompt": prompt, "seed": seed, "frames": 97, "fps": 12,
                "methods": {name: {"adapter_order": list(NAMES), "weights": vector} for name, vector in METHODS.items()},
            }, indent=2) + "\n")
        if weights is not None:
            pipe.unload_lora_weights()


if __name__ == "__main__":
    main()
