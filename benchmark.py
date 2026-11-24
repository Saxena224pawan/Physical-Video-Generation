"""Physics benchmark utilities for Wan LoRA evaluation.

This module provides the first concrete benchmark implementation for the
thesis plan: simple, deterministic trajectory metrics for gravity and bounce.
It is intentionally lightweight and can be expanded to tracking-backed video
metrics once the benchmark workflow is validated.
"""

from __future__ import annotations

import math
from typing import Dict, Iterable, List, Tuple


def _solve_linear_system(matrix: List[List[float]], vector: List[float]) -> List[float]:
    """Solve a small dense linear system with Gaussian elimination."""
    n = len(vector)
    augmented = [list(row) + [value] for row, value in zip(matrix, vector)]

    for col in range(n):
        pivot = max(range(col, n), key=lambda row: abs(augmented[row][col]))
        if abs(augmented[pivot][col]) < 1e-15:
            raise ValueError("Degenerate trajectory; cannot fit a quadratic model.")
        if pivot != col:
            augmented[col], augmented[pivot] = augmented[pivot], augmented[col]

        pivot_value = augmented[col][col]
        for j in range(col, n + 1):
            augmented[col][j] /= pivot_value

        for row in range(n):
            if row == col:
                continue
            factor = augmented[row][col]
            if abs(factor) < 1e-15:
                continue
            for j in range(col, n + 1):
                augmented[row][j] -= factor * augmented[col][j]

    return [augmented[i][n] for i in range(n)]


def _quadratic_fit(times: Iterable[float], positions: Iterable[float]) -> Tuple[float, float, float]:
    xs = list(times)
    ys = list(positions)
    if len(xs) < 3:
        raise ValueError("At least 3 samples are required for quadratic fitting.")

    n = len(xs)
    s_x = sum(xs)
    s_x2 = sum(x * x for x in xs)
    s_x3 = sum(x ** 3 for x in xs)
    s_x4 = sum(x ** 4 for x in xs)
    s_y = sum(ys)
    s_xy = sum(x * y for x, y in zip(xs, ys))
    s_x2y = sum((x ** 2) * y for x, y in zip(xs, ys))

    try:
        import numpy as np

        X = np.column_stack([np.ones(n), xs, np.square(xs)])
        beta, *_ = np.linalg.lstsq(X, np.asarray(ys, dtype=float), rcond=None)
        c, b, a = beta
        return float(a), float(b), float(c)
    except Exception:
        matrix = [
            [float(n), s_x, s_x2],
            [s_x, s_x2, s_x3],
            [s_x2, s_x3, s_x4],
        ]
        vector = [s_y, s_xy, s_x2y]
        c, b, a = _solve_linear_system(matrix, vector)
        return float(a), float(b), float(c)


def compute_gravity_metrics(
    times: Iterable[float],
    positions: Iterable[float],
    target_gravity: float,
    epsilon: float = 1e-6,
) -> Dict[str, float]:
    """Compute gravity-specific metrics from raw vertical positions.

    Parameters
    ----------
    times: sequence of frame times in seconds
    positions: vertical positions in scene coordinates
    target_gravity: target gravitational acceleration in scene units
    epsilon: small constant for numerical stability

    Returns
    -------
    dict with gravity_error, trajectory_nrmse, gravity_r2
    """
    xs = list(times)
    ys = list(positions)
    if len(xs) != len(ys):
        raise ValueError("times and positions must have the same length.")
    if len(xs) < 3:
        raise ValueError("At least 3 samples are required for quadratic fitting.")
    if len(set(xs)) < 3:
        raise ValueError("Degenerate trajectory; cannot fit a quadratic model.")

    a, b, c = _quadratic_fit(xs, ys)
    estimated_gravity = 2.0 * a
    gravity_error = abs(estimated_gravity - target_gravity) / (abs(target_gravity) + epsilon)

    y_hat = [a * x * x + b * x + c for x in xs]
    rmse = math.sqrt(sum((y - yhat) ** 2 for y, yhat in zip(ys, y_hat)) / len(ys))
    scene_height = max(1.0, max(abs(y) for y in ys) - min(abs(y) for y in ys))
    trajectory_nrmse = rmse / max(scene_height, epsilon)

    y_mean = sum(ys) / len(ys)
    ss_tot = sum((y - y_mean) ** 2 for y in ys)
    ss_res = sum((y - yhat) ** 2 for y, yhat in zip(ys, y_hat))
    gravity_r2 = 1.0 - (ss_res / max(ss_tot, epsilon)) if ss_tot > 0 else 1.0

    return {
        "gravity_error": float(gravity_error),
        "trajectory_nrmse": float(trajectory_nrmse),
        "gravity_r2": float(gravity_r2),
        "estimated_gravity": float(estimated_gravity),
        "quadratic_a": float(a),
        "quadratic_b": float(b),
        "quadratic_c": float(c),
    }


def compute_bounce_metrics(
    pre_impact_velocity: float,
    post_impact_velocity: float,
    target_restitution: float,
    pre_peak_height: float,
    post_peak_height: float,
) -> Dict[str, float]:
    """Compute bounce-specific metrics from impact velocities and peak heights."""
    if abs(pre_impact_velocity) < 1e-12:
        raise ValueError("pre_impact_velocity must be non-zero for restitution estimation.")

    estimated_restitution = abs(post_impact_velocity) / abs(pre_impact_velocity)
    restitution_error = abs(estimated_restitution - target_restitution)
    bounce_height_error = abs(math.sqrt(max(post_peak_height, 0.0) / max(pre_peak_height, 1e-12)) - target_restitution)

    # A simple score that penalizes unphysical contact behavior.
    contact_consistency = max(0.0, 1.0 - abs(restitution_error) - abs(bounce_height_error))

    return {
        "restitution_error": float(restitution_error),
        "bounce_height_error": float(bounce_height_error),
        "estimated_restitution": float(estimated_restitution),
        "contact_consistency": float(contact_consistency),
    }


def compute_composition_score(gravity_score: float, bounce_score: float) -> float:
    """Return the geometric composition score described in the project plan."""
    return float(math.sqrt(max(0.0, gravity_score) * max(0.0, bounce_score)))


if __name__ == "__main__":
    sample = compute_gravity_metrics([0.0, 0.5, 1.0, 1.5, 2.0], [0.0, 1.22625, 4.905, 11.03125, 19.62], 9.81)
    print(sample)
