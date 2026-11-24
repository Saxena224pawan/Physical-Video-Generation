"""Decode every declared clip before feature caching/training; write an auditable report."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2


def inspect(row: dict) -> dict:
    video = Path(str(row.get("video", "")))
    result = {"sample_id": row.get("sample_id"), "video": str(video), "ok": False}
    capture = cv2.VideoCapture(str(video))
    try:
        if not capture.isOpened():
            result["error"] = "cannot_open"
            return result
        frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT)); fps = float(capture.get(cv2.CAP_PROP_FPS) or 0)
        ok, _ = capture.read()
        result.update({"frames": frames, "fps": fps, "ok": bool(ok and frames >= 97 and abs(fps - 12) < .1)})
        if not result["ok"]: result["error"] = "requires_decodable_97_frame_12fps_clip"
        return result
    finally:
        capture.release()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, action="append", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=None, help="Smoke-test only; omit to preflight every clip")
    args = parser.parse_args()
    rows = []
    for manifest in args.manifest:
        rows.extend(json.loads(line) for line in manifest.read_text().splitlines() if line.strip())
    if args.limit is not None: rows = rows[:args.limit]
    report = [inspect(row) for row in rows]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("".join(json.dumps(row, sort_keys=True) + "\n" for row in report))
    failures = [row for row in report if not row["ok"]]
    print(json.dumps({"checked": len(report), "failures": len(failures), "report": str(args.output)}, indent=2))
    if failures: raise SystemExit(2)


if __name__ == "__main__":
    main()
