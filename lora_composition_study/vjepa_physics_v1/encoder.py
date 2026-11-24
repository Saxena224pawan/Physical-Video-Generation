"""Strict frozen V-JEPA 2 encoder adapter and checkpoint provenance checks."""
from __future__ import annotations

import json
import hashlib
from pathlib import Path
from typing import Any

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .common import SPATIAL_SIDE, sha256_file


CHECKPOINT_ID = "facebook/vjepa2-vitl-fpc64-256"
CHECKPOINT_URL = f"https://huggingface.co/{CHECKPOINT_ID}"
LICENSE_HINT = "See the official Hugging Face model card and V-JEPA 2 repository before use."


class EncoderContractError(RuntimeError):
    pass


def checkpoint_provenance(checkpoint: str | Path, revision: str | None = None) -> dict[str, Any]:
    path = Path(checkpoint)
    files: dict[str, str] = {}
    if path.exists():
        for file in sorted(item for item in path.rglob("*") if item.is_file()):
            files[str(file.relative_to(path))] = sha256_file(file)
    tree_material = "".join(f"{name}:{digest}\n" for name, digest in sorted(files.items())).encode()
    return {
        "checkpoint_id": CHECKPOINT_ID, "source_url": CHECKPOINT_URL, "requested_revision": revision,
        "local_path": str(path), "files_sha256": files,
        "artifact_tree_sha256": hashlib.sha256(tree_material).hexdigest() if files else None,
        "license_note": LICENSE_HINT,
        "preprocessing": {
            "input_size": 256, "source_window_frames": 16,
            "encoder_input_frames": 32,
            "temporal_adapter": "repeat_each_4fps_source_frame_twice_for_VJEPA2_tubelet_size_2",
            "spatial_pool": "adaptive_avg_pool_16x16_to_4x4", "normalization": "processor-config",
        },
    }


def write_checkpoint_provenance(path: Path, checkpoint: str | Path, revision: str | None = None) -> dict[str, Any]:
    result = checkpoint_provenance(checkpoint, revision)
    if not result["files_sha256"]:
        raise EncoderContractError(f"Official V-JEPA checkpoint is unavailable at {checkpoint}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return result


def pool_spatial_tokens(features: Tensor, spatial_side: int = SPATIAL_SIDE) -> Tensor:
    """Convert B,T,H,W,D or B,T,N,D encoder features to B,T,16,D."""
    if features.ndim == 5:
        # V-JEPA implementations may use B,T,H,W,D or B,T,D,H,W.
        if features.shape[2] == features.shape[3] and features.shape[4] != features.shape[3]:
            maps = features.permute(0, 1, 4, 2, 3)
        elif features.shape[3] == features.shape[4] and features.shape[2] != features.shape[3]:
            maps = features
        else:
            raise EncoderContractError(f"Cannot infer H/W/channel order from {features.shape}")
    elif features.ndim == 4:
        batch, frames, tokens, dim = features.shape
        edge = int(tokens**0.5)
        if edge * edge != tokens:
            raise EncoderContractError(f"V-JEPA token count is not a square grid: {features.shape}")
        maps = features.reshape(batch, frames, edge, edge, dim).permute(0, 1, 4, 2, 3)
    elif features.ndim == 3:
        # Some implementations flatten time and space. The ViT-L fpc64 model
        # must expose enough tokens to recover a 16-frame grid.
        batch, tokens, dim = features.shape
        if tokens % 16:
            raise EncoderContractError(f"Cannot recover 16 frames from flattened tokens: {features.shape}")
        per_frame = tokens // 16
        edge = int(per_frame**0.5)
        if edge * edge != per_frame:
            raise EncoderContractError(f"Flattened token count is not spatially square: {features.shape}")
        maps = features.reshape(batch, 16, edge, edge, dim).permute(0, 1, 4, 2, 3)
    else:
        raise EncoderContractError(f"Unsupported V-JEPA output shape {features.shape}")
    batch, frames, channels, height, width = maps.shape
    pooled = F.adaptive_avg_pool2d(maps.reshape(batch * frames, channels, height, width), (spatial_side, spatial_side))
    return pooled.reshape(batch, frames, channels, spatial_side * spatial_side).transpose(2, 3).contiguous()


class FrozenVJEPAEncoder(nn.Module):
    """Loads only the official generic encoder; never an AC/robot predictor."""

    def __init__(self, checkpoint: str | Path, device: torch.device, revision: str | None = None) -> None:
        super().__init__()
        try:
            from transformers import AutoModel, AutoVideoProcessor
        except ImportError as exc:  # pragma: no cover - environment error
            raise EncoderContractError("transformers with V-JEPA 2 support is required") from exc
        kwargs: dict[str, Any] = {"trust_remote_code": True}
        if revision:
            kwargs["revision"] = revision
        self.processor = AutoVideoProcessor.from_pretrained(str(checkpoint), **kwargs)
        self.model = AutoModel.from_pretrained(str(checkpoint), **kwargs).eval().to(device)
        for parameter in self.model.parameters():
            parameter.requires_grad_(False)
        self.device = device

    @torch.inference_mode()
    def encode(self, frames: Tensor) -> Tensor:
        """Encode uint8/float RGB B,T,C,H,W frames, returning B,16,16,D tokens."""
        if frames.ndim != 5 or frames.shape[2] != 3:
            raise EncoderContractError(f"Expected B,T,3,H,W RGB frames, got {frames.shape}")
        # Processor config is registered in provenance. Direct resizing keeps
        # batching deterministic; its mean/std are used when exposed.
        pixels = frames.float()
        if pixels.max() > 1.0:
            pixels = pixels / 255.0
        batch, steps, channels, height, width = pixels.shape
        pixels = F.interpolate(pixels.reshape(batch * steps, channels, height, width), size=(256, 256), mode="bicubic", align_corners=False)
        pixels = pixels.reshape(batch, steps, channels, 256, 256).to(self.device)
        mean = torch.tensor(getattr(self.processor, "image_mean", [0.485, 0.456, 0.406]), device=self.device).view(1, 1, 3, 1, 1)
        std = torch.tensor(getattr(self.processor, "image_std", [0.229, 0.224, 0.225]), device=self.device).view(1, 1, 3, 1, 1)
        pixels = (pixels - mean) / std
        # V-JEPA 2 uses temporal tubelets of two frames. Repeating each sampled
        # 4-fps image yields one feature map per original 16-frame state rather
        # than collapsing the contract to eight tubelet states or interpolating
        # learned features. The generic frozen encoder remains unchanged.
        pixels = pixels.repeat_interleave(2, dim=1)
        features = self.model.get_vision_features(pixel_values_videos=pixels)
        return pool_spatial_tokens(features)
