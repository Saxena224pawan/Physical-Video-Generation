import math

import pytest

try:
    from video_physical.benchmark import (
        compute_bounce_metrics,
        compute_composition_score,
        compute_gravity_metrics,
    )
    from video_physical.video_pipeline import extract_trajectory, fit_physics
except ModuleNotFoundError:  # pragma: no cover - direct package-local execution fallback
    from benchmark import compute_bounce_metrics, compute_composition_score, compute_gravity_metrics
    from video_pipeline import extract_trajectory, fit_physics


def test_gravity_metrics_match_target_trajectory():
    times = [0.0, 0.5, 1.0, 1.5, 2.0]
    positions = [0.0, 1.22625, 4.905, 11.03125, 19.62]

    metrics = compute_gravity_metrics(times, positions, target_gravity=9.81)

    assert metrics["gravity_error"] < 0.1
    # The sample trajectory is intentionally near-parabolic and includes small
    # rounding drift, so the benchmark should validate a very low but realistic
    # normalized RMSE rather than demanding exact zero due to decimal truncation.
    assert metrics["trajectory_nrmse"] < 1e-4
    assert metrics["gravity_r2"] > 0.999


def test_gravity_fit_recovers_acceleration_with_small_measurement_noise():
    times = [index * 0.25 for index in range(9)]
    clean = [2.0 + 1.5 * time + 0.5 * 9.81 * time * time for time in times]
    noise = [0.0, 0.01, -0.01, 0.015, -0.005, 0.005, -0.01, 0.01, 0.0]

    metrics = compute_gravity_metrics(times, [value + error for value, error in zip(clean, noise)], 9.81)

    assert metrics["gravity_error"] < 0.01
    assert metrics["gravity_r2"] > 0.999


def test_gravity_metrics_reject_invalid_inputs():
    with pytest.raises(ValueError, match="same length"):
        compute_gravity_metrics([0.0, 1.0, 2.0], [0.0, 1.0], 9.81)
    with pytest.raises(ValueError, match="At least 3"):
        compute_gravity_metrics([0.0, 1.0], [0.0, 1.0], 9.81)
    with pytest.raises(ValueError, match="Degenerate"):
        compute_gravity_metrics([1.0, 1.0, 1.0], [0.0, 1.0, 2.0], 9.81)


def test_bounce_metrics_match_restitution_target():
    metrics = compute_bounce_metrics(
        pre_impact_velocity=2.0,
        post_impact_velocity=1.4,
        target_restitution=0.7,
        pre_peak_height=1.0,
        post_peak_height=0.49,
    )

    assert abs(metrics["restitution_error"]) < 1e-9
    assert abs(metrics["bounce_height_error"]) < 1e-9
    assert metrics["contact_consistency"] >= 0.0


def test_bounce_metrics_use_velocity_magnitude_and_clamp_contact_score():
    metrics = compute_bounce_metrics(-2.0, 1.0, 0.5, 1.0, 0.25)

    assert math.isclose(metrics["estimated_restitution"], 0.5)
    assert math.isclose(metrics["bounce_height_error"], 0.0)

    unphysical = compute_bounce_metrics(1.0, 4.0, 0.1, 1.0, 0.01)
    assert unphysical["contact_consistency"] == 0.0


def test_bounce_metrics_reject_zero_impact_velocity():
    with pytest.raises(ValueError, match="non-zero"):
        compute_bounce_metrics(0.0, 1.0, 0.5, 1.0, 0.25)


def test_composition_score_uses_geometric_mean():
    score = compute_composition_score(0.9, 0.8)
    assert math.isclose(score, math.sqrt(0.9 * 0.8), rel_tol=1e-9)


def test_trajectory_extraction_tracks_missing_frames_and_scale_variation():
    tracked = [
        {"centroid": [10.0, 20.0], "bbox": [8, 18, 4, 4]},
        None,
        {"centroid": [12.0, 15.0], "bbox": [8, 13, 8, 8]},
    ]

    trajectory = extract_trajectory(tracked, fps=2.0)

    assert trajectory["frames"] == [0, 2]
    assert trajectory["times"] == [0.0, 1.0]
    assert trajectory["y"] == [-20.0, -15.0]
    assert trajectory["object_scale_coefficient_of_variation"] > 0.0


def test_physics_fit_flags_implausible_gravity():
    trajectory = {
        "times": [0.0, 0.5, 1.0, 1.5],
        "y": [0.0, 10.0, 40.0, 90.0],
        "observations": 4,
        "object_scale_coefficient_of_variation": 0.05,
    }

    metrics = fit_physics(trajectory, target_gravity=9.81)

    assert metrics["status"] == "quality_warning"
    assert "gravity_estimate_implausible" in metrics["quality_flags"]
