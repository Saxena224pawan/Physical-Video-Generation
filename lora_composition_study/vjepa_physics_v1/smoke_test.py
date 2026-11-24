"""One-clip GPU smoke test for the official frozen encoder and predictor contract."""
from __future__ import annotations

import json
from pathlib import Path

import torch

from .common import EXPERIMENT_ROOT, SHARED_STAGE_ROOT, control_schedule, read_jsonl
from .dataset import read_window
from .encoder import FrozenVJEPAEncoder, write_checkpoint_provenance
from .model import ActionConditionedPredictor, PredictorConfig, losses


def main() -> None:
    manifest = EXPERIMENT_ROOT / "manifests/development.jsonl"
    stats = json.loads((EXPERIMENT_ROOT / "manifests/control_normalization.json").read_text())
    row = read_jsonl(manifest)[0]
    device = torch.device("cuda")
    encoder = FrozenVJEPAEncoder("/home/vault/v123be/v123be36/models/vjepa2/vjepa2-vitl-fpc64-256", device)
    frames = read_window(row["video"], 0).unsqueeze(0)
    with torch.inference_mode(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        latents = encoder.encode(frames).float()
    if tuple(latents.shape) != (1, 16, 16, 1024):
        raise RuntimeError(f"Unexpected frozen feature shape {tuple(latents.shape)}")
    # Inference-mode encoder outputs cannot participate in predictor backward;
    # frozen targets are copied into a regular detached tensor.
    latents = latents.clone()
    controls = torch.from_numpy(control_schedule(row, stats)).unsqueeze(0).to(device)
    predictor = ActionConditionedPredictor(PredictorConfig()).to(device)
    optimizer = torch.optim.AdamW(predictor.parameters(), lr=2e-4, weight_decay=.05)
    values = losses(predictor, latents, controls)
    values["objective"].backward()
    optimizer.step()
    output = EXPERIMENT_ROOT / "provenance" / "smoke_test.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps({"sample_id": row["sample_id"], "latent_shape": list(latents.shape), "objective": float(values["objective"].detach()), "device": str(device)}, indent=2) + "\n")
    write_checkpoint_provenance(EXPERIMENT_ROOT / "provenance/vjepa2_checkpoint.json", "/home/vault/v123be/v123be36/models/vjepa2/vjepa2-vitl-fpc64-256")
    print(output.read_text())


if __name__ == "__main__":
    main()
