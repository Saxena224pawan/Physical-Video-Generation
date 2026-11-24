"""Create a persistent FiftyOne view of the converted PhyCo pilot clips."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path


def physics_tags(ball: dict) -> list[str]:
    tags = ["has_gravity", "has_friction", "has_restitution"]
    friction = ball.get("friction")
    if friction is not None:
        tags.append(f"friction_{friction:.2f}")
    restitution = ball.get("restitution")
    if restitution is not None:
        tags.append("restitution_low" if restitution < 1 / 3 else "restitution_medium" if restitution < 2 / 3 else "restitution_high")
    return tags


def main() -> None:
    parser = argparse.ArgumentParser(description="Import the PhyCo pilot manifest into FiftyOne.")
    parser.add_argument("--manifest", type=Path, default=Path("video_physical/data/phyco_pilot/manifests/training_manifest.jsonl"))
    parser.add_argument("--dataset-name", default="phyco_pilot_98f_12fps")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--launch-app", action="store_true")
    args = parser.parse_args()

    project_dir = Path(__file__).resolve().parent
    ffmpeg_bin = project_dir / ".fiftyone-ffmpeg" / "bin"
    venv_bin = project_dir / ".fiftyone-venv" / "bin"
    os.environ["PATH"] = os.pathsep.join((str(ffmpeg_bin), str(venv_bin), os.environ.get("PATH", "")))

    import fiftyone as fo

    if args.dataset_name in fo.list_datasets():
        if not args.overwrite:
            dataset = fo.load_dataset(args.dataset_name)
            print(json.dumps({"dataset": args.dataset_name, "samples": len(dataset), "status": "already_exists"}, indent=2))
            if args.launch_app:
                session = fo.launch_app(dataset)
                session.wait()
            return
        fo.delete_dataset(args.dataset_name)

    dataset = fo.Dataset(args.dataset_name, persistent=True)
    dataset.description = "PhyCo-Sim pilot: converted 98-frame, 12-FPS Wan training clips"
    dataset.info = {
        "source_manifest": str(args.manifest),
        "frame_count": 98,
        "fps": 12,
        "license": "CC BY-ND 4.0; source videos are referenced locally and not copied by FiftyOne.",
    }
    samples = []
    for line in args.manifest.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        entry = json.loads(line)
        source = json.loads(Path(entry["source_sample_json"]).read_text(encoding="utf-8"))
        physics = source["physics_target"]
        ball = physics["ball"]
        sample = fo.Sample(filepath=entry["video"], tags=["phyco", entry["split"], "training_98f_12fps", *physics_tags(ball)])
        sample["sample_id"] = entry["sample_id"]
        sample["split"] = entry["split"]
        sample["caption"] = Path(entry["caption"]).read_text(encoding="utf-8").strip()
        sample["frame_count"] = entry["frame_count"]
        sample["fps"] = entry["fps"]
        sample["scenario"] = source["scenario"]
        sample["contact_frame_ground_truth"] = physics["contact_frame_ground_truth"]
        sample["restitution"] = ball.get("restitution")
        sample["friction"] = ball.get("friction")
        sample["mass"] = ball.get("mass")
        sample["tracking_split"] = source["split"]
        samples.append(sample)
    dataset.add_samples(samples)
    dataset.save()
    summary = {"dataset": dataset.name, "samples": len(dataset), "media_type": dataset.media_type, "tags": dataset.count_sample_tags()}
    print(json.dumps(summary, indent=2))
    if args.launch_app:
        session = fo.launch_app(dataset)
        session.wait()


if __name__ == "__main__":
    main()
