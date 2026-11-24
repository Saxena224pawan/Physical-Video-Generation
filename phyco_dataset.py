"""Reproducible, bounded preparation utilities for the local PhyCo-Sim copy.

This module never modifies the source archives.  It inventories archives,
selects disjoint sample-level splits, and extracts only an explicit selection
of samples.  The manifest records both PhyCo's source timing (98 frames at
24 FPS) and this project's training convention (the same 98 frames at
12 FPS).  Retiming is therefore visible rather than silently changing the
physical time base.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import tarfile
from collections import defaultdict
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from typing import Iterable, Iterator, Sequence


REQUIRED_SAMPLE_FILES = (
    "rgba.mp4",
    "segmentation.mp4",
    "depth.mp4",
    "metadata.json",
    "animation_data.pkl",
)
SOURCE_FPS = 24.0
SOURCE_FRAME_COUNT = 98
TRAINING_FPS = 12.0
TRAINING_FRAME_COUNT = 98


@dataclass(frozen=True)
class SampleRef:
    """One complete simulation sample held inside a PhyCo archive."""

    scenario: str
    archive: str
    generation_date: str
    sample_uuid: str

    @property
    def sample_id(self) -> str:
        return f"{self.scenario}:{self.generation_date}:{self.sample_uuid}"


def _archive_date(archive: Path) -> str:
    """Return the date stem, retaining non-date archive names verbatim."""
    name = archive.name
    return name[:-7] if name.endswith(".tar.gz") else archive.stem


def scenario_archives(dataset_root: Path, scenario: str | None = None) -> Iterator[tuple[str, Path]]:
    """Yield scenario/archive pairs in stable order."""
    scenario_dirs = [dataset_root / scenario] if scenario else sorted(path for path in dataset_root.iterdir() if path.is_dir())
    for scenario_dir in scenario_dirs:
        if not scenario_dir.is_dir():
            continue
        for archive in sorted(scenario_dir.glob("*.tar.gz")):
            if archive.name == "data_stats_json.tar.gz":
                continue
            yield scenario_dir.name, archive


def samples_in_archive(scenario: str, archive: Path) -> list[SampleRef]:
    """List sample roots without extracting the archive."""
    sample_files: dict[str, set[str]] = defaultdict(set)
    with tarfile.open(archive, "r:gz") as handle:
        for member in handle:
            if not member.isfile():
                continue
            parts = PurePosixPath(member.name).parts
            # Dataset members have the form YYYY-MM-DD/<uuid>/<file>.
            if len(parts) != 3 or parts[-1] not in REQUIRED_SAMPLE_FILES:
                continue
            sample_files[parts[1]].add(parts[-1])
    date = _archive_date(archive)
    return [
        SampleRef(scenario, str(archive), date, uuid)
        for uuid, files in sorted(sample_files.items())
        if set(REQUIRED_SAMPLE_FILES).issubset(files)
    ]


def build_inventory(dataset_root: Path, scenario: str | None = None) -> dict:
    """Return a JSON-serializable archive inventory, including sample counts."""
    archives = []
    for scenario_name, archive in scenario_archives(dataset_root, scenario):
        stat = archive.stat()
        archives.append({
            "scenario": scenario_name,
            "archive_path": str(archive),
            "archive_size_bytes": stat.st_size,
            "generation_date": _archive_date(archive),
            "complete_sample_count": len(samples_in_archive(scenario_name, archive)),
            "available_caption_files": sorted(path.name for path in archive.parent.glob("common_caption*.txt")),
            "available_statistics_files": sorted(path.name for path in archive.parent.glob("*stats*")),
        })
    return {
        "dataset_root": str(dataset_root),
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "source_video": {"frame_count": SOURCE_FRAME_COUNT, "fps": SOURCE_FPS},
        "training_video": {
            "frame_count": TRAINING_FRAME_COUNT,
            "fps": TRAINING_FPS,
            "retimed_from_source": True,
            "note": "Same decoded frames are encoded at 12 FPS; no frames are inserted or removed.",
        },
        "archives": archives,
    }


def _stable_rank(sample: SampleRef, salt: str) -> str:
    return hashlib.sha256(f"{salt}:{sample.sample_id}".encode("utf-8")).hexdigest()


def select_disjoint_samples(
    samples: Iterable[SampleRef],
    gravity_count: int,
    bounce_count: int,
    evaluator_count: int,
    salt: str = "phyco-v1",
) -> dict[str, list[SampleRef]]:
    """Create deterministic, mutually exclusive selections from complete runs."""
    requested = gravity_count + bounce_count + evaluator_count
    ordered = sorted(samples, key=lambda sample: _stable_rank(sample, salt))
    if requested > len(ordered):
        raise ValueError(f"Requested {requested} samples but only {len(ordered)} complete samples are available.")
    return {
        "gravity": ordered[:gravity_count],
        "bounce": ordered[gravity_count:gravity_count + bounce_count],
        "evaluator_test": ordered[gravity_count + bounce_count:requested],
    }


def _member_for_sample(member_name: str, sample: SampleRef) -> str | None:
    parts = PurePosixPath(member_name).parts
    if len(parts) != 3 or parts[1] != sample.sample_uuid or parts[2] not in REQUIRED_SAMPLE_FILES:
        return None
    return parts[2]


def extract_selection(selection: dict[str, Sequence[SampleRef]], destination: Path) -> list[dict]:
    """Extract only required regular files for an explicit, bounded selection."""
    manifests: list[dict] = []
    for split, samples in selection.items():
        by_archive: dict[str, list[SampleRef]] = defaultdict(list)
        for sample in samples:
            by_archive[sample.archive].append(sample)
        for archive_name, archive_samples in by_archive.items():
            archive = Path(archive_name)
            wanted = {sample.sample_uuid: sample for sample in archive_samples}
            copied: dict[str, set[str]] = defaultdict(set)
            with tarfile.open(archive, "r:gz") as handle:
                for member in handle:
                    if not member.isfile():
                        continue
                    parts = PurePosixPath(member.name).parts
                    if len(parts) != 3 or parts[1] not in wanted:
                        continue
                    sample = wanted[parts[1]]
                    filename = _member_for_sample(member.name, sample)
                    if filename is None:
                        continue
                    target = destination / "extracted" / split / sample.generation_date / sample.sample_uuid / filename
                    target.parent.mkdir(parents=True, exist_ok=True)
                    source = handle.extractfile(member)
                    if source is None:
                        raise RuntimeError(f"Cannot read {member.name} from {archive}")
                    with source, target.open("wb") as output:
                        while block := source.read(1024 * 1024):
                            output.write(block)
                    copied[sample.sample_uuid].add(filename)
            for sample in archive_samples:
                missing = set(REQUIRED_SAMPLE_FILES) - copied[sample.sample_uuid]
                if missing:
                    raise RuntimeError(f"Incomplete extraction for {sample.sample_id}: missing {sorted(missing)}")
                sample_dir = destination / "extracted" / split / sample.generation_date / sample.sample_uuid
                record = {
                    **asdict(sample),
                    "sample_id": sample.sample_id,
                    "split": split,
                    "sample_dir": str(sample_dir),
                    "files": {name: str(sample_dir / name) for name in REQUIRED_SAMPLE_FILES},
                    "source_video": {"frame_count": SOURCE_FRAME_COUNT, "fps": SOURCE_FPS},
                    "training_video": {"frame_count": TRAINING_FRAME_COUNT, "fps": TRAINING_FPS, "retimed_from_source": True},
                }
                manifests.append(record)
    return manifests


def _write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _write_jsonl(path: Path, records: Iterable[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(record, sort_keys=True) + "\n" for record in records), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Inventory and safely extract selected PhyCo-Sim samples.")
    parser.add_argument("--dataset-root", type=Path, default=Path("/home/vault/v123be/v123be36/phyco_kubric"))
    parser.add_argument("--output", type=Path, default=Path("video_physical/data/phyco_pilot"))
    parser.add_argument("--scenario", default="ball_drop_v2")
    parser.add_argument("--inventory-only", action="store_true")
    parser.add_argument("--gravity-count", type=int, default=0)
    parser.add_argument("--bounce-count", type=int, default=0)
    parser.add_argument("--evaluator-count", type=int, default=0)
    parser.add_argument("--extract", action="store_true")
    args = parser.parse_args()

    inventory = build_inventory(args.dataset_root, None if args.inventory_only else args.scenario)
    _write_json(args.output / "manifests" / "dataset_inventory.json", inventory)
    if args.inventory_only:
        print(json.dumps({"inventory": str(args.output / "manifests" / "dataset_inventory.json")}, indent=2))
        return

    samples = [sample for scenario, archive in scenario_archives(args.dataset_root, args.scenario) for sample in samples_in_archive(scenario, archive)]
    selection = select_disjoint_samples(samples, args.gravity_count, args.bounce_count, args.evaluator_count)
    selection_data = {split: [asdict(sample) | {"sample_id": sample.sample_id} for sample in refs] for split, refs in selection.items()}
    _write_json(args.output / "manifests" / "split_selection.json", selection_data)
    if args.extract:
        records = extract_selection(selection, args.output)
        _write_jsonl(args.output / "manifests" / "samples.jsonl", records)
    print(json.dumps({split: len(refs) for split, refs in selection.items()}, indent=2))


if __name__ == "__main__":
    main()
