"""Create immutable worldmodel_v1 manifests and optionally stage RGB clips."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from .common import EXPERIMENT_ROOT, RAW_ARCHIVE_ROOT, SCRATCH_ROOT
from .data import add_training_bands, attach_existing_clips, build_splits, extract_and_convert, scan_archives, write_splits


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive-root", type=Path, default=RAW_ARCHIVE_ROOT)
    parser.add_argument("--output", type=Path, default=EXPERIMENT_ROOT)
    parser.add_argument("--scratch-root", type=Path, default=SCRATCH_ROOT)
    parser.add_argument("--extract", action="store_true", help="Boundedly stage/convert RGB clips missing from frozen manifests")
    args = parser.parse_args()

    rows, inventory = scan_archives(args.archive_root)
    splits = build_splits(add_training_bands(rows))
    attach_existing_clips(splits)
    if args.extract:
        extract_and_convert(splits, args.scratch_root)
    write_splits(args.output, splits, inventory)
    print(json.dumps({"output": str(args.output), "counts": {name: len(value) for name, value in splits.items()}, "extracted": args.extract}, indent=2))


if __name__ == "__main__":
    main()
