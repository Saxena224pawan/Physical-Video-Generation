"""Cache frozen V-JEPA features for deterministic PhyCo clip windows."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from .common import EXPERIMENT_ROOT, SCRATCH_ROOT, sha256_file, write_jsonl
from .dataset import ClipDataset
from .encoder import CHECKPOINT_ID, FrozenVJEPAEncoder, write_checkpoint_provenance


def _collate(items: list[dict]) -> dict:
    return {"sample_id": [item["sample_id"] for item in items], "row": [item["row"] for item in items],
            "frames": torch.stack([item["frames"] for item in items]), "controls": torch.stack([item["controls"] for item in items]),
            "window_start": [item["window_start"] for item in items]}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--control-normalization", type=Path, default=EXPERIMENT_ROOT / "manifests/control_normalization.json")
    parser.add_argument("--split", required=True, choices=("train", "development", "test", "generated"))
    parser.add_argument("--cache-root", type=Path, default=SCRATCH_ROOT / "latent_cache")
    parser.add_argument("--checkpoint", default="/home/vault/v123be/v123be36/models/vjepa2/vjepa2-vitl-fpc64-256")
    parser.add_argument("--revision", default=None)
    parser.add_argument("--epoch", type=int, default=0)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--shard-count", type=int, default=1)
    args = parser.parse_args()
    if args.shard_index < 0 or args.shard_index >= args.shard_count:
        raise ValueError("Invalid cache shard")
    stats = json.loads(args.control_normalization.read_text())
    dataset = ClipDataset(args.manifest, stats, epoch=args.epoch, fixed_window=args.split != "train")
    selected = [index for index in range(len(dataset)) if index % args.shard_count == args.shard_index]
    loader = DataLoader(torch.utils.data.Subset(dataset, selected), batch_size=args.batch_size, num_workers=args.num_workers, collate_fn=_collate, pin_memory=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    encoder = FrozenVJEPAEncoder(args.checkpoint, device, args.revision)
    output_root = args.cache_root / args.split / f"epoch_{args.epoch:04d}" / f"shard_{args.shard_index:04d}"
    output_root.mkdir(parents=True, exist_ok=True)
    records = []
    for batch in loader:
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            latents = encoder.encode(batch["frames"])
        for item_index, sample_id in enumerate(batch["sample_id"]):
            target = output_root / f"{sample_id.replace(':', '__')}.pt"
            torch.save({"latents": latents[item_index].cpu().to(torch.float16), "controls": batch["controls"][item_index].cpu().to(torch.float32),
                        "sample_id": sample_id, "window_start": int(batch["window_start"][item_index])}, target)
            records.append({"sample_id": sample_id, "latent_path": str(target.resolve()), "latent_sha256": sha256_file(target),
                            "window_start": int(batch["window_start"][item_index]), "split": args.split})
    index = output_root / "index.jsonl"
    write_jsonl(index, records)
    provenance = EXPERIMENT_ROOT / "provenance" / "vjepa2_checkpoint.json"
    meta = write_checkpoint_provenance(provenance, args.checkpoint, args.revision)
    meta.update({"cache_index": str(index.resolve()), "split": args.split, "epoch": args.epoch, "shard": [args.shard_index, args.shard_count], "checkpoint_id": CHECKPOINT_ID})
    (output_root / "cache_metadata.json").write_text(json.dumps(meta, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"index": str(index), "records": len(records), "device": str(device)}, indent=2))


if __name__ == "__main__":
    main()
