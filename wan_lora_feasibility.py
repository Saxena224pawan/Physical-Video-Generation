"""GPU feasibility check for Wan LoRA adapters before full training."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", type=Path, default=Path("/home/vault/v123be/v123be36/Wan2.2-1.3B-Diffusers"))
    parser.add_argument("--output-dir", type=Path, default=Path("video_physical/adapters/feasibility"))
    parser.add_argument("--rank", type=int, default=16)
    args = parser.parse_args()

    import torch
    from diffusers import WanPipeline
    from peft import get_peft_model_state_dict
    from peft import LoraConfig

    if not torch.cuda.is_available():
        raise RuntimeError("Wan LoRA feasibility requires a CUDA GPU")
    if not args.model_dir.is_dir():
        raise FileNotFoundError(args.model_dir)

    pipe = WanPipeline.from_pretrained(str(args.model_dir), torch_dtype=torch.bfloat16).to("cuda")
    targets = ["to_q", "to_k", "to_v", "to_out.0"]
    pipe.transformer.add_adapter(LoraConfig(r=args.rank, lora_alpha=args.rank, target_modules=targets, bias="none"))
    trainable = sum(p.numel() for p in pipe.transformer.parameters() if p.requires_grad)
    total = sum(p.numel() for p in pipe.transformer.parameters())
    args.output_dir.mkdir(parents=True, exist_ok=True)
    pipe.save_lora_weights(str(args.output_dir), transformer_lora_layers=get_peft_model_state_dict(pipe.transformer))
    result = {"model": str(args.model_dir), "rank": args.rank, "target_modules": targets, "trainable_parameters": trainable, "total_transformer_parameters": total, "cuda_peak_bytes": torch.cuda.max_memory_allocated(), "adapter_dir": str(args.output_dir)}
    (args.output_dir / "feasibility.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
