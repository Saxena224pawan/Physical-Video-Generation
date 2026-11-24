"""Fixed 97-frame / 12-fps conversion used only by composition_v1."""
from __future__ import annotations

from pathlib import Path


FRAMES = 97
FPS = 12


def convert_97(record: dict, output_root: Path) -> dict:
    import cv2
    """Uniformly sample exactly 97 frames and encode a 12-fps study clip."""
    source = Path(record["source_files"]["rgba.mp4"])
    cap = cv2.VideoCapture(str(source))
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    if frame_count < FRAMES or width <= 0 or height <= 0:
        cap.release()
        raise RuntimeError(f"Cannot create 97-frame clip from {source}: {frame_count} frames")
    indices = [round(i * (frame_count - 1) / (FRAMES - 1)) for i in range(FRAMES)]
    frames = []
    wanted = set(indices)
    for index in range(frame_count):
        ok, frame = cap.read()
        if not ok:
            break
        if index in wanted:
            frames.append(frame)
    cap.release()
    if len(frames) != FRAMES:
        raise RuntimeError(f"Read {len(frames)}, expected {FRAMES}, from {source}")
    output = output_root / record["split"] / f"{record['sample_id'].replace(':', '__')}.mp4"
    output.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(output), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (width, height))
    if not writer.isOpened():
        raise RuntimeError(f"Could not open output video {output}")
    for frame in frames:
        writer.write(frame)
    writer.release()
    return {"sample_id": record["sample_id"], "split": record["split"],
            "video": str(output.resolve()), "prompt": record["caption"],
            "frame_count": FRAMES, "fps": FPS}
