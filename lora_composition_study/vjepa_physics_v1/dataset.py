"""Clip-window and cached-latent datasets used by the world-model commands."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
from torch import Tensor
from torch.utils.data import Dataset

from .common import MODEL_FPS, SOURCE_FPS, WINDOW_FRAMES, control_schedule, window_start


def read_window(path: str | Path, start: int) -> Tensor:
    """Read 16 4fps RGB frames from a 97-frame, 12fps MP4."""
    source = Path(path)
    cap = cv2.VideoCapture(str(source))
    count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    stride = SOURCE_FPS // MODEL_FPS
    indices = [start + step * stride for step in range(WINDOW_FRAMES)]
    if count <= indices[-1]:
        cap.release()
        raise RuntimeError(f"{source} has {count} frames; requires index {indices[-1]}")
    output: list[np.ndarray] = []
    wanted = set(indices)
    for index in range(indices[-1] + 1):
        ok, frame = cap.read()
        if not ok:
            cap.release()
            raise RuntimeError(f"Could not decode frame {index} from {source}")
        if index in wanted:
            output.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    cap.release()
    if len(output) != WINDOW_FRAMES:
        raise RuntimeError(f"Decoded {len(output)} instead of {WINDOW_FRAMES} frames from {source}")
    return torch.from_numpy(np.stack(output)).permute(0, 3, 1, 2).contiguous()


class ClipDataset(Dataset[dict[str, Any]]):
    def __init__(self, manifest: Path, control_stats: dict, epoch: int = 0, fixed_window: bool = False) -> None:
        self.rows = [json.loads(line) for line in manifest.read_text().splitlines() if line.strip()]
        self.stats = control_stats
        self.epoch = epoch
        self.fixed_window = fixed_window

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> dict[str, Any]:
        row = self.rows[index]
        if not row.get("video"):
            raise RuntimeError(f"Sample {row['sample_id']} has not been extracted/converted")
        epoch = 0 if self.fixed_window else self.epoch
        start = window_start(str(row["sample_id"]), epoch, int(row.get("frame_count", 97)))
        return {
            "sample_id": row["sample_id"], "row": row, "frames": read_window(row["video"], start),
            "controls": torch.from_numpy(control_schedule(row, self.stats)), "window_start": start,
        }


class LatentDataset(Dataset[dict[str, Any]]):
    def __init__(self, index_path: Path) -> None:
        self.rows = [json.loads(line) for line in index_path.read_text().splitlines() if line.strip()]

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> dict[str, Any]:
        row = self.rows[index]
        payload = torch.load(row["latent_path"], map_location="cpu", weights_only=True)
        return {"sample_id": row["sample_id"], "latents": payload["latents"].float(), "controls": payload["controls"].float()}
