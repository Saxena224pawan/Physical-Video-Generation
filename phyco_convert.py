"""Create frame-preserving 98-frame, 12-FPS Wan training clips and captions."""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
from pathlib import Path

import cv2

from video_physical.phyco_dataset import TRAINING_FPS, TRAINING_FRAME_COUNT


def convert_record(record: dict, output_root: Path) -> dict:
    sample_id = record["sample_id"]
    safe_id = sample_id.replace(":", "_")
    sample_dir = output_root / record["split"] / safe_id
    sample_dir.mkdir(parents=True, exist_ok=True)
    output_video = sample_dir / "video.mp4"
    intermediate_video = sample_dir / "video.mpeg4.mp4"
    caption_path = sample_dir / "caption.txt"
    input_video = Path(record["source_files"]["rgba.mp4"])
    capture = cv2.VideoCapture(str(input_video))
    if not capture.isOpened():
        raise FileNotFoundError(f"Cannot decode RGB video: {input_video}")
    frames = []
    while len(frames) < TRAINING_FRAME_COUNT:
        ok, frame = capture.read()
        if not ok:
            break
        frames.append(frame)
    capture.release()
    padded_final_frame = False
    if len(frames) == TRAINING_FRAME_COUNT - 1:
        frames.append(frames[-1].copy())
        padded_final_frame = True
    if len(frames) != TRAINING_FRAME_COUNT:
        raise ValueError(f"{sample_id}: expected {TRAINING_FRAME_COUNT} RGB frames, decoded {len(frames)}")
    height, width = frames[0].shape[:2]
    writer = cv2.VideoWriter(str(intermediate_video), cv2.VideoWriter_fourcc(*"mp4v"), TRAINING_FPS, (width, height))
    if not writer.isOpened():
        raise RuntimeError(f"Cannot create training video: {output_video}")
    for frame in frames:
        writer.write(frame)
    writer.release()
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        try:
            import imageio_ffmpeg
            ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
        except ImportError:
            pass
    if ffmpeg is None:
        raise RuntimeError("ffmpeg is required to encode browser-compatible H.264 clips")
    subprocess.run([ffmpeg, "-y", "-v", "error", "-i", str(intermediate_video), "-map", "0:v:0", "-an", "-c:v", "libx264", "-preset", "medium", "-crf", "18", "-pix_fmt", "yuv420p", "-r", str(TRAINING_FPS), "-movflags", "+faststart", str(output_video)], check=True)
    intermediate_video.unlink()
    caption_path.write_text(record["caption"] + "\n", encoding="utf-8")
    return {
        "sample_id": sample_id,
        "split": record["split"],
        "padded_final_frame": padded_final_frame,
        "video": str(output_video),
        "caption": str(caption_path),
        "frame_count": TRAINING_FRAME_COUNT,
        "fps": TRAINING_FPS,
        "source_sample_json": record["sample_json"],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert curated PhyCo clips for Wan LoRA training.")
    parser.add_argument("--input", type=Path, default=Path("video_physical/data/phyco_pilot/manifests/curated_normalized_samples.jsonl"))
    parser.add_argument("--output-root", type=Path, default=Path("video_physical/data/phyco_pilot/training_12fps"))
    parser.add_argument("--manifest", type=Path, default=Path("video_physical/data/phyco_pilot/manifests/training_manifest.jsonl"))
    args = parser.parse_args()
    records = [json.loads(line) for line in args.input.read_text(encoding="utf-8").splitlines() if line.strip()]
    converted = [convert_record(record, args.output_root) for record in records]
    args.manifest.parent.mkdir(parents=True, exist_ok=True)
    args.manifest.write_text("".join(json.dumps(item, sort_keys=True) + "\n" for item in converted), encoding="utf-8")
    print(json.dumps({"converted": len(converted), "manifest": str(args.manifest)}, indent=2))


if __name__ == "__main__":
    main()
