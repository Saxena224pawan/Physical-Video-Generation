"""Decode-gate the frozen composition clips before LoRA training.

The validator intentionally decodes pixels with the same OpenCV backend used by
``wan_lora_train.py``. Container/metadata inspection alone cannot catch an
intermittent FFmpeg or shared-filesystem read failure.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import cv2


REPORT_VERSION = 1


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def clip_stat(path: Path) -> dict[str, int]:
    stat = path.stat()
    return {"size_bytes": stat.st_size, "mtime_ns": stat.st_mtime_ns}


def decode_frame_count(path: Path) -> tuple[int, float, str | None]:
    """Fully decode a clip, returning decoded-frame count and declared fps."""
    started = time.monotonic()
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        return 0, 0.0, "VideoCapture could not open file"
    fps = float(capture.get(cv2.CAP_PROP_FPS))
    count = 0
    try:
        while True:
            ok, _frame = capture.read()
            if not ok:
                break
            count += 1
    finally:
        capture.release()
    return count, time.monotonic() - started, None


def validate_clip(path: Path, expected_frames: int, retries: int) -> dict:
    attempts = []
    for attempt in range(1, retries + 1):
        try:
            frames, seconds, error = decode_frame_count(path)
        except Exception as exc:  # Record decoder/backend failures in the report.
            frames, seconds, error = 0, 0.0, f"{type(exc).__name__}: {exc}"
        attempts.append(
            {
                "attempt": attempt,
                "decoded_frames": frames,
                "seconds": round(seconds, 3),
                "error": error,
            }
        )
        if error is None and frames == expected_frames:
            return {"ok": True, "attempts": attempts, "decoded_frames": frames}
        # Reopen the file after a transient storage/FFmpeg failure.
        if attempt < retries:
            time.sleep(0.25 * attempt)
    return {"ok": False, "attempts": attempts, "decoded_frames": attempts[-1]["decoded_frames"]}


def records_from_manifest(manifest: Path, split: str | None) -> list[dict]:
    rows = [json.loads(line) for line in manifest.read_text().splitlines() if line.strip()]
    if split is not None:
        rows = [row for row in rows if row.get("split") == split]
    if not rows:
        raise ValueError(f"No records selected from {manifest} (split={split!r})")
    by_video: dict[str, dict] = {}
    for row in rows:
        if "video" not in row:
            raise ValueError(f"Manifest row lacks video path: {row.get('sample_id', '<unknown>')}")
        by_video.setdefault(str(Path(row["video"]).resolve()), row)
    return [by_video[path] for path in sorted(by_video)]


def main() -> None:
    parser = argparse.ArgumentParser(description="Decode and certify training clips before LoRA training")
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--split", default=None, help="optional manifest split filter")
    parser.add_argument("--expected-frames", type=int, default=97)
    parser.add_argument("--expected-clips", type=int, default=None)
    parser.add_argument("--retries", type=int, default=3)
    args = parser.parse_args()

    if args.expected_frames < 1 or args.retries < 1:
        raise ValueError("expected-frames and retries must be positive")
    records = records_from_manifest(args.manifest, args.split)
    if args.expected_clips is not None and len(records) != args.expected_clips:
        raise ValueError(f"Expected {args.expected_clips} unique clips, found {len(records)}")

    report = {
        "report_version": REPORT_VERSION,
        "created_at_epoch": time.time(),
        "manifest": str(args.manifest.resolve()),
        "manifest_sha256": file_sha256(args.manifest),
        "split": args.split,
        "expected_frames": args.expected_frames,
        "expected_clips": args.expected_clips,
        "retries": args.retries,
        "clips": [],
    }
    failures = []
    total = len(records)
    for index, row in enumerate(records, start=1):
        path = Path(row["video"]).resolve()
        entry = {"sample_id": row.get("sample_id"), "video": str(path)}
        try:
            entry.update(clip_stat(path))
            entry.update(validate_clip(path, args.expected_frames, args.retries))
        except OSError as exc:
            entry.update({"ok": False, "decoded_frames": 0, "attempts": [], "error": f"{type(exc).__name__}: {exc}"})
        report["clips"].append(entry)
        if not entry["ok"]:
            failures.append(entry)
        print(f"[{index}/{total}] {'OK' if entry['ok'] else 'FAIL'} {entry['sample_id']}", flush=True)

    report["passed"] = not failures
    report["clip_count"] = total
    report["failure_count"] = len(failures)
    report["failed_sample_ids"] = [entry.get("sample_id") for entry in failures]
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"report": str(args.report), "clips": total, "failures": len(failures), "passed": report["passed"]}), flush=True)
    if failures:
        sys.exit(1)


if __name__ == "__main__":
    main()
