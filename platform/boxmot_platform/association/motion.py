"""Serializable constant-velocity Kalman motion on a calibrated ground plane.

Coordinates are metres, velocities are metres per second, and timestamps share
the cameras' observation clock. Camera-local box dimensions are never part of
this state: perspective-dependent image Kalman states cannot be copied between
cameras.
"""

from __future__ import annotations

import copy
import math
from typing import Any

import numpy as np


def initialize_motion(
    position: list[float] | tuple[float, float],
    observed_at: float,
    *,
    position_noise_m: float,
    max_speed_m_s: float,
) -> dict[str, Any]:
    """Start a JSON-safe world filter with an explicitly uncertain velocity."""
    return {
        "mean": [float(position[0]), float(position[1]), 0.0, 0.0],
        "covariance": np.diag([position_noise_m**2] * 2 + [max_speed_m_s**2] * 2).tolist(),
        "observed_at": float(observed_at),
        "first_observed_at": float(observed_at),
        "observations": 1,
    }


def predict_motion(
    motion: dict[str, Any],
    observed_at: float,
    *,
    acceleration_noise_m_s2: float,
    max_horizon_s: float,
    max_position_std_m: float,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Predict without mutation; refuse reverse time or unbounded extrapolation."""
    elapsed = float(observed_at) - motion["observed_at"]
    if elapsed < 0 or elapsed > max_horizon_s:
        return None
    transition = np.eye(4)
    transition[0, 2] = transition[1, 3] = elapsed
    acceleration = np.array([[elapsed**2 / 2, 0], [0, elapsed**2 / 2], [elapsed, 0], [0, elapsed]])
    mean = transition @ np.asarray(motion["mean"], dtype=np.float64)
    covariance = (
        transition @ np.asarray(motion["covariance"], dtype=np.float64) @ transition.T
        + acceleration @ acceleration.T * acceleration_noise_m_s2**2
    )
    if (
        not np.isfinite(mean).all()
        or not np.isfinite(covariance).all()
        or np.linalg.eigvalsh(covariance[:2, :2])[-1] > max_position_std_m**2
    ):
        return None
    return mean, covariance


def innovation_distance(
    prediction: tuple[np.ndarray, np.ndarray],
    position: list[float] | np.ndarray,
    *,
    position_noise_m: float,
    position_covariance: np.ndarray | None = None,
) -> tuple[float, float]:
    """Compare a floor observation or independently predicted position.

    A predicted target contributes its full position covariance, including
    velocity uncertainty accumulated while advancing to the comparison time.
    """
    mean, covariance = prediction
    residual = np.asarray(position, dtype=np.float64) - mean[:2]
    innovation = covariance[:2, :2] + np.eye(2) * position_noise_m**2
    if position_covariance is not None:
        innovation = innovation + position_covariance
    return float(np.linalg.norm(residual)), float(residual @ np.linalg.solve(innovation, residual))


def update_motion(
    motion: dict[str, Any],
    prediction: tuple[np.ndarray, np.ndarray],
    position: list[float] | tuple[float, float],
    observed_at: float,
    *,
    position_noise_m: float,
    max_speed_m_s: float,
) -> dict[str, Any]:
    """Correct a prediction with Joseph covariance and a physical velocity cap."""
    if observed_at < motion["observed_at"]:
        raise ValueError("World motion cannot be updated backwards in time.")
    mean, covariance = prediction
    noise = np.eye(2) * position_noise_m**2
    innovation = covariance[:2, :2] + noise
    gain = np.linalg.solve(innovation, covariance[:2, :]).T
    mean = mean + gain @ (np.asarray(position, dtype=np.float64) - mean[:2])
    correction = np.eye(4)
    correction[:, :2] -= gain
    covariance = correction @ covariance @ correction.T + gain @ noise @ gain.T
    covariance = (covariance + covariance.T) / 2
    speed = math.hypot(*mean[2:])
    if speed > max_speed_m_s:
        mean[2:] *= max_speed_m_s / speed
    result = copy.deepcopy(motion)
    result.update(
        mean=mean.tolist(),
        covariance=covariance.tolist(),
        observed_at=float(observed_at),
        observations=motion["observations"] + 1,
    )
    return result
