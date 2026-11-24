"""Train the PhyCo-conditioned predictor from frozen V-JEPA feature caches."""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import torch
from torch.optim import AdamW
from torch.utils.data import DataLoader

from .common import EXPERIMENT_ROOT, provenance_hash
from .dataset import LatentDataset
from .model import ActionConditionedPredictor, PredictorConfig, losses


def _batch(items: list[dict]) -> dict[str, torch.Tensor]:
    return {"latents": torch.stack([item["latents"] for item in items]), "controls": torch.stack([item["controls"] for item in items])}


def _evaluate(model: ActionConditionedPredictor, loader: DataLoader, device: torch.device) -> dict[str, float]:
    model.eval(); totals = {"teacher": 0.0, "rollout": 0.0, "objective": 0.0}; count = 0
    with torch.inference_mode():
        for batch in loader:
            values = losses(model, batch["latents"].to(device), batch["controls"].to(device))
            size = batch["latents"].shape[0]
            count += size
            for key in totals: totals[key] += float(values[key]) * size
    return {key: value / max(count, 1) for key, value in totals.items()}


def _scheduler(optimizer: AdamW, warmup: int, maximum: int):
    def factor(step: int) -> float:
        if step < warmup:
            return max(float(step + 1) / max(warmup, 1), 1e-8)
        progress = min(max(step - warmup, 0) / max(maximum - warmup, 1), 1.0)
        return 0.5 * (1 + math.cos(math.pi * progress))
    return torch.optim.lr_scheduler.LambdaLR(optimizer, factor)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-index", type=Path, required=True)
    parser.add_argument("--development-index", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=EXPERIMENT_ROOT / "checkpoints/action_predictor")
    parser.add_argument("--seed", type=int, default=20261027)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--grad-accumulation", type=int, default=4)
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument("--weight-decay", type=float, default=0.05)
    parser.add_argument("--warmup-steps", type=int, default=1000)
    parser.add_argument("--max-steps", type=int, default=50000)
    parser.add_argument("--validate-every", type=int, default=1000)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--latent-dim", type=int, default=1024)
    args = parser.parse_args()
    torch.manual_seed(args.seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_set, development_set = LatentDataset(args.train_index), LatentDataset(args.development_index)
    if not train_set or not development_set:
        raise ValueError("Training and development latent caches must be non-empty")
    train_ids = {item["sample_id"] for item in train_set.rows}; dev_ids = {item["sample_id"] for item in development_set.rows}
    if train_ids & dev_ids:
        raise RuntimeError("Development IDs leaked into training cache")
    train = DataLoader(train_set, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers, pin_memory=True, collate_fn=_batch, drop_last=True)
    development = DataLoader(development_set, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=True, collate_fn=_batch)
    config = PredictorConfig(latent_dim=args.latent_dim)
    model = ActionConditionedPredictor(config).to(device)
    optimizer = AdamW(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
    scheduler = _scheduler(optimizer, args.warmup_steps, args.max_steps)
    output = args.output; output.mkdir(parents=True, exist_ok=True)
    metrics_path = output / "metrics.jsonl"; metrics_path.write_text("")
    best, bad_validations, step = float("inf"), 0, 0
    iterator = iter(train); started = time.time()
    while step < args.max_steps and bad_validations < args.patience:
        model.train(); optimizer.zero_grad(set_to_none=True)
        total = 0.0
        for _ in range(args.grad_accumulation):
            try: batch = next(iterator)
            except StopIteration: iterator = iter(train); batch = next(iterator)
            latents, controls = batch["latents"].to(device), batch["controls"].to(device)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                values = losses(model, latents, controls); objective = values["objective"] / args.grad_accumulation
            objective.backward(); total += float(values["objective"].detach())
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step(); scheduler.step(); step += 1
        record = {"step": step, "train_objective": total / args.grad_accumulation, "learning_rate": optimizer.param_groups[0]["lr"], "seconds": time.time() - started}
        if step % args.validate_every == 0 or step == args.max_steps:
            validation = _evaluate(model, development, device); record.update({f"development_{key}": value for key, value in validation.items()})
            if validation["rollout"] < best:
                best, bad_validations = validation["rollout"], 0
                checkpoint = {"state_dict": model.state_dict(), "config": config.asdict(), "step": step, "development": validation,
                              "train_index_hash": provenance_hash([args.train_index]), "development_index_hash": provenance_hash([args.development_index]), "seed": args.seed}
                torch.save(checkpoint, output / "best.pt")
                (output / "selected_checkpoint.json").write_text(json.dumps({"checkpoint": str((output / "best.pt").resolve()), "step": step, "development": validation}, indent=2) + "\n")
            else: bad_validations += 1
            record["best_rollout"] = best; record["bad_validations"] = bad_validations
        with metrics_path.open("a") as handle: handle.write(json.dumps(record, sort_keys=True) + "\n")
    (output / "train_config.json").write_text(json.dumps(vars(args) | {"device": str(device), "predictor": config.asdict(), "stopped_at": step}, indent=2, default=str) + "\n")
    print(json.dumps({"output": str(output), "steps": step, "best_development_rollout": best, "early_stopped": bad_validations >= args.patience}, indent=2))


if __name__ == "__main__":
    main()
