"""Fast contract tests for the V-JEPA physics package (no model download required)."""
from __future__ import annotations

import tempfile
import io
import json
import tarfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

from video_physical.lora_composition_study.vjepa_physics_v1.common import CONTEXT_FRAMES, control_schedule, training_stats, window_start
from video_physical.lora_composition_study.vjepa_physics_v1.data import build_splits, scan_archives
from video_physical.lora_composition_study.vjepa_physics_v1.encoder import pool_spatial_tokens
from video_physical.lora_composition_study.vjepa_physics_v1.model import ActionConditionedPredictor, PredictorConfig, losses


def row(sample_id: str, direction: str = "right") -> dict:
    return {"sample_id": sample_id, "force": 2.0, "direction": direction, "friction": .3, "restitution": .6}


class VJepaPhysicsContractTest(unittest.TestCase):
    def test_archive_index_requires_an_rgb_member(self) -> None:
        metadata = {"applied_forces_simulator": [{"force_magnitude": 2, "force_vector_world": [1, 0, 0]}], "pool_table_friction": .3, "pool_table_restitution": .6}
        with tempfile.TemporaryDirectory() as directory:
            archive = Path(directory) / "2025-09-26.tar.gz"
            with tarfile.open(archive, "w:gz") as handle:
                encoded = json.dumps(metadata).encode()
                info = tarfile.TarInfo("2025-09-26/has_rgb/metadata.json"); info.size = len(encoded)
                handle.addfile(info, io.BytesIO(encoded))
                rgb = b"not-a-real-video"
                info = tarfile.TarInfo("2025-09-26/has_rgb/rgba.mp4"); info.size = len(rgb)
                handle.addfile(info, io.BytesIO(rgb))
                info = tarfile.TarInfo("2025-09-26/no_rgb/metadata.json"); info.size = len(encoded)
                handle.addfile(info, io.BytesIO(encoded))
            rows, inventory = scan_archives(Path(directory))
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["uuid"], "has_rgb")
        self.assertEqual(inventory[0]["metadata_without_rgb"], 1)

    def test_split_disjointness_and_held_out_exclusion(self) -> None:
        rows = [row(f"pool_table_force:date:{number}") for number in range(5)]
        with patch("video_physical.lora_composition_study.vjepa_physics_v1.data.frozen_ids", side_effect=lambda split: {"pool_table_force:date:1"} if split == "validation" else {"pool_table_force:date:2"}):
            splits = build_splits(rows)
        self.assertEqual({item["sample_id"] for item in splits["development"]}, {"pool_table_force:date:1"})
        self.assertEqual({item["sample_id"] for item in splits["test"]}, {"pool_table_force:date:2"})
        self.assertFalse({item["sample_id"] for item in splits["train"]} & {"pool_table_force:date:1", "pool_table_force:date:2"})

    def test_training_only_normalization_and_impulse_schedule(self) -> None:
        train = [row("a"), row("b", "left")]
        train[1]["force"] = 4.0
        stats = training_stats(train)
        schedule = control_schedule(row("evaluation"), stats)
        self.assertEqual(tuple(schedule.shape), (15, 4))
        self.assertTrue((schedule[:CONTEXT_FRAMES - 1, :2] == 0).all())
        self.assertTrue((schedule[CONTEXT_FRAMES:, :2] == 0).all())
        self.assertNotEqual(float(schedule[CONTEXT_FRAMES - 1, 0]), 0.0)
        self.assertTrue((schedule[:, 2] == schedule[0, 2]).all())
        self.assertTrue((schedule[:, 3] == schedule[0, 3]).all())

    def test_window_is_deterministic_and_fit_to_97_frames(self) -> None:
        one = window_start("sample", 7); two = window_start("sample", 7)
        self.assertEqual(one, two)
        self.assertGreaterEqual(one, 0)
        self.assertLessEqual(one + 45, 96)

    def test_spatial_pool_shape(self) -> None:
        pooled = pool_spatial_tokens(torch.randn(2, 16, 16, 16, 32))
        self.assertEqual(tuple(pooled.shape), (2, 16, 16, 32))

    def test_predictor_rollout_shapes_and_loss(self) -> None:
        config = PredictorConfig(latent_dim=8, hidden_dim=8, layers=1, heads=2)
        model = ActionConditionedPredictor(config)
        latents = torch.randn(2, 16, 16, 8)
        controls = torch.randn(2, 15, 4)
        self.assertEqual(tuple(model.rollout(latents, controls).shape), (2, 12, 16, 8))
        values = losses(model, latents, controls)
        self.assertTrue(torch.isfinite(values["objective"]))


if __name__ == "__main__":
    unittest.main()
