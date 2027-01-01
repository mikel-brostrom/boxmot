"""World Kalman motion fits velocity without transferring camera-box state."""

from __future__ import annotations

import copy
import json

import numpy as np
import pytest
from boxmot_platform.association.motion import initialize_motion, innovation_distance, predict_motion, update_motion


def fitted_motion() -> dict:
    """Fit a known walking trajectory from noisy independent floor positions."""
    motion = initialize_motion([2, 3], 10, position_noise_m=0.15, max_speed_m_s=3)
    for index in range(1, 21):
        elapsed = index * 0.1
        prediction = predict_motion(
            motion, 10 + elapsed, acceleration_noise_m_s2=0.4, max_horizon_s=2, max_position_std_m=1
        )
        assert prediction is not None
        motion = update_motion(
            motion,
            prediction,
            [2 + elapsed + 0.01 * (-1) ** index, 3 - 0.5 * elapsed],
            10 + elapsed,
            position_noise_m=0.15,
            max_speed_m_s=3,
        )
    return motion


def test_fitted_world_velocity_and_uncertainty_survive_json_restart():
    motion = fitted_motion()
    assert motion["mean"] == pytest.approx([4, 2, 1, -0.5], abs=0.02)
    before = copy.deepcopy(motion)
    options = dict(acceleration_noise_m_s2=0.4, max_horizon_s=2, max_position_std_m=1)
    mean, covariance = predict_motion(json.loads(json.dumps(motion, allow_nan=False)), 12.5, **options)
    assert mean == pytest.approx([4.5, 1.75, 1, -0.5], abs=0.02)
    assert covariance[0, 0] > motion["covariance"][0][0]
    assert np.linalg.eigvalsh(covariance).min() > 0
    assert motion == before


def test_prediction_rejects_negative_time_long_gaps_and_excessive_uncertainty():
    motion = fitted_motion()
    options = dict(acceleration_noise_m_s2=1, max_horizon_s=2, max_position_std_m=1)
    assert predict_motion(motion, 11.9, **options) is None
    assert predict_motion(motion, 14.1, **options) is None
    assert predict_motion(motion, 14, **options) is None
    assert predict_motion(motion, 12, **options) is not None


def test_correction_caps_speed_preserves_covariance_and_rejects_reverse_time():
    motion = fitted_motion()
    prediction = predict_motion(motion, 12.1, acceleration_noise_m_s2=1, max_horizon_s=2, max_position_std_m=1)
    result = update_motion(motion, prediction, [100, 100], 12.1, position_noise_m=0.15, max_speed_m_s=3)
    assert np.linalg.norm(result["mean"][2:]) == pytest.approx(3)
    covariance = np.asarray(result["covariance"])
    np.testing.assert_allclose(covariance, covariance.T)
    assert np.linalg.eigvalsh(covariance).min() > 0
    with pytest.raises(ValueError, match="backwards"):
        update_motion(motion, prediction, [4, 2], 11, position_noise_m=0.15, max_speed_m_s=3)


def test_predicted_target_covariance_contributes_to_common_time_comparison():
    first = (np.array([2, 3, 0, 0]), np.diag([0.04, 0.09, 1, 1]))
    covariance = np.array([[0.16, 0.03], [0.03, 0.25]])
    distance, mahalanobis = innovation_distance(
        first, np.array([2.2, 3.3]), position_noise_m=0, position_covariance=covariance
    )
    residual = np.array([0.2, 0.3])
    assert distance == pytest.approx(np.linalg.norm(residual))
    assert mahalanobis == pytest.approx(residual @ np.linalg.solve(first[1][:2, :2] + covariance, residual))
