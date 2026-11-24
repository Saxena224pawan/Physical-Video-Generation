import numpy as np

from video_physical.lora_composition_study.evaluate_generated_physics import trajectory_features, _pairwise


def _track(dx, dy=0.0):
    return [{"x": 50 + i * dx, "y": 40 + i * dy, "radius": 8} for i in range(30)]


def test_trajectory_features_direction_and_displacement():
    result = trajectory_features(_track(2), (200, 100), "right")
    assert result["scorable"]
    assert result["displacement_norm"] > 0
    assert result["direction_cosine"] > 0.99


def test_force_contrast_requires_matched_nuisance_conditions():
    common = {"friction_band": "low", "restitution_band": "high", "direction": "right"}
    records = []
    for band, displacement in (("low", 0.1), ("high", 0.3)):
        records.append({"conditions": {**common, "force_band": band}, "features": {"scorable": True, "displacement_norm": displacement}})
    result = _pairwise(records, "force")
    assert result["comparable_pairs"] == 1
    assert result["expected_effect_rate"] == 1.0
    assert result["expected_effect_rate_ci95"] == [1.0, 1.0]


def test_soft_adherence_keeps_effect_magnitude():
    """A threefold expected displacement scores .75, not merely a hard win."""
    common = {"friction_band": "low", "restitution_band": "high", "direction": "right"}
    records = [
        {"conditions": {**common, "force_band": "low"}, "features": {"scorable": True, "displacement_norm": 1.0}},
        {"conditions": {**common, "force_band": "high"}, "features": {"scorable": True, "displacement_norm": 3.0}},
    ]
    result = _pairwise(records, "force")
    assert result["expected_effect_rate"] == 1.0
    assert abs(result["soft_adherence"]["soft_adherence"] - 0.75) < 1e-6
