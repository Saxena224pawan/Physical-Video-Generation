"""Action-conditioned latent predictor; the V-JEPA encoder stays frozen outside it."""
from __future__ import annotations

from dataclasses import asdict, dataclass

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .common import CONTEXT_FRAMES, CONTROL_NAMES, SPATIAL_SIDE, WINDOW_FRAMES


@dataclass(frozen=True)
class PredictorConfig:
    latent_dim: int = 1024
    hidden_dim: int = 1024
    layers: int = 6
    heads: int = 16
    spatial_side: int = SPATIAL_SIDE
    max_frames: int = WINDOW_FRAMES
    dropout: float = 0.0

    def asdict(self) -> dict:
        return asdict(self)


class ActionConditionedPredictor(nn.Module):
    """Causal token predictor with a one-step impulse and persistent environment."""

    def __init__(self, config: PredictorConfig = PredictorConfig()) -> None:
        super().__init__()
        if config.hidden_dim % config.heads:
            raise ValueError("hidden_dim must be divisible by heads")
        self.config = config
        self.state_in = nn.Sequential(nn.LayerNorm(config.latent_dim), nn.Linear(config.latent_dim, config.hidden_dim))
        self.action_in = nn.Sequential(nn.LayerNorm(len(CONTROL_NAMES)), nn.Linear(len(CONTROL_NAMES), config.hidden_dim), nn.GELU(), nn.Linear(config.hidden_dim, config.hidden_dim))
        self.time_position = nn.Parameter(torch.zeros(1, config.max_frames - 1, 1, config.hidden_dim))
        self.spatial_position = nn.Parameter(torch.zeros(1, 1, config.spatial_side ** 2, config.hidden_dim))
        block = nn.TransformerEncoderLayer(
            d_model=config.hidden_dim, nhead=config.heads, dim_feedforward=4 * config.hidden_dim,
            dropout=config.dropout, activation="gelu", batch_first=True, norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(block, num_layers=config.layers, norm=nn.LayerNorm(config.hidden_dim))
        self.state_out = nn.Sequential(nn.LayerNorm(config.hidden_dim), nn.Linear(config.hidden_dim, config.latent_dim))
        self._reset_parameters()

    def _reset_parameters(self) -> None:
        nn.init.trunc_normal_(self.time_position, std=0.02)
        nn.init.trunc_normal_(self.spatial_position, std=0.02)

    def _causal_mask(self, steps: int, device: torch.device) -> Tensor:
        # Tokens at time t can attend to every spatial location at <= t, never future states.
        time = torch.arange(steps, device=device).repeat_interleave(self.config.spatial_side ** 2)
        return time[:, None] < time[None, :]

    def forward(self, states: Tensor, controls: Tensor) -> Tensor:
        """Predict successor states for each supplied state.

        states: [B,T,16,D] for z_0..z_(T-1); controls: [B,T,4] for their
        transitions. Output t predicts z_(t+1).  Only t>=3 is evaluated.
        """
        if states.ndim != 4 or controls.ndim != 3:
            raise ValueError("Expected states [B,T,S,D] and controls [B,T,4]")
        batch, steps, spatial, dim = states.shape
        if dim != self.config.latent_dim or spatial != self.config.spatial_side ** 2:
            raise ValueError(f"Latent shape mismatch: expected spatial={self.config.spatial_side ** 2}, dim={self.config.latent_dim}; got {states.shape}")
        if controls.shape != (batch, steps, len(CONTROL_NAMES)):
            raise ValueError(f"Control shape mismatch: {controls.shape}")
        if steps > self.config.max_frames - 1:
            raise ValueError("Sequence longer than configured causal context")
        hidden = self.state_in(states)
        hidden = hidden + self.action_in(controls).unsqueeze(2)
        hidden = hidden + self.time_position[:, :steps] + self.spatial_position[:, :, :spatial]
        hidden = hidden.reshape(batch, steps * spatial, self.config.hidden_dim)
        hidden = self.transformer(hidden, mask=self._causal_mask(steps, states.device))
        return self.state_out(hidden).reshape(batch, steps, spatial, self.config.latent_dim)

    def teacher_forced(self, latents: Tensor, controls: Tensor) -> Tensor:
        if latents.shape[1] != controls.shape[1] + 1:
            raise ValueError("latents must include one more frame than transition controls")
        return self(latents[:, :-1], controls)

    def rollout(self, latents: Tensor, controls: Tensor) -> Tensor:
        """Autoregressively predict all twelve future 4x4 latent maps."""
        if latents.shape[1] != WINDOW_FRAMES or controls.shape[1] != WINDOW_FRAMES - 1:
            raise ValueError("Rollout requires a 16-frame window and 15 controls")
        history = latents[:, :CONTEXT_FRAMES]
        generated: list[Tensor] = []
        for transition in range(CONTEXT_FRAMES - 1, controls.shape[1]):
            prediction = self(history, controls[:, :history.shape[1]])[:, -1:]
            generated.append(prediction)
            history = torch.cat((history, prediction), dim=1)
        return torch.cat(generated, dim=1)


def cosine_energy(prediction: Tensor, target: Tensor) -> Tensor:
    """Mean 1-cosine loss reduced by batch, preserving per-horizon token scores."""
    if prediction.shape != target.shape:
        raise ValueError(f"Prediction/target mismatch: {prediction.shape} != {target.shape}")
    return 1.0 - F.cosine_similarity(prediction.float(), target.float(), dim=-1)


def losses(model: ActionConditionedPredictor, latents: Tensor, controls: Tensor) -> dict[str, Tensor]:
    teacher = model.teacher_forced(latents, controls)[:, CONTEXT_FRAMES - 1:]
    target = latents[:, CONTEXT_FRAMES:]
    rollout = model.rollout(latents, controls)
    teacher_energy = cosine_energy(teacher, target)
    rollout_energy = cosine_energy(rollout, target)
    return {
        "teacher": teacher_energy.mean(), "rollout": rollout_energy.mean(),
        "objective": 0.5 * (teacher_energy.mean() + rollout_energy.mean()),
        "teacher_horizon": teacher_energy.mean(dim=(0, 2)), "rollout_horizon": rollout_energy.mean(dim=(0, 2)),
    }
