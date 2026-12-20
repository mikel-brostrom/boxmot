"""Ground-plane estimation requires held-out evidence and bounded image geometry."""

from __future__ import annotations

from copy import deepcopy

import cv2
import numpy as np
import pytest
from boxmot_platform.calibration.geometry import calibrate_camera, normalize_camera, project_world_motion


@pytest.fixture
def camera():
    coordinates = [[50, 50], [550, 50], [550, 400], [50, 400], [150, 150], [400, 300]]
    return {
        "camera_id": "a",
        "capture": {"width": 640, "height": 480},
        "lens": None,
        "points": [
            {"image": point, "world": [v / 100 for v in point], "role": "fit" if i < 4 else "check"}
            for i, point in enumerate(coordinates)
        ],
        "region": [[40, 40], [560, 40], [560, 410], [40, 410]],
    }


def test_exact_floor_map_reports_independent_errors(camera):
    report = calibrate_camera(camera, {"max_error_m": 0.1, "max_error_px": 2})
    assert report["accepted"] is True
    assert (report["fit_points"], report["check_points"], report["inliers"]) == (4, 2, 4)
    np.testing.assert_allclose(report["image_to_ground"], np.diag([0.01, 0.01, 1]), atol=1e-8)
    assert report["errors"]["max_m"] < 1e-8
    assert report["errors"]["max_px"] < 1e-6
    assert report["warnings"]


def test_perfect_fit_does_not_override_bad_check_points(camera):
    camera["points"][-1]["world"][0] += 1
    report = calibrate_camera(camera, {"max_error_m": 0.1, "max_error_px": 2})
    assert report["accepted"] is False
    assert report["errors"]["max_m"] == pytest.approx(1)
    assert report["errors"]["max_px"] == pytest.approx(100)


def test_ransac_discards_fit_outlier(camera):
    camera["points"].append({"image": [300, 55], "world": [20, 20], "role": "fit"})
    report = calibrate_camera(camera, {"max_error_m": 0.05, "max_error_px": 2})
    assert report["accepted"] is True
    assert report["inliers"] == 4


def test_imported_lens_uses_original_pixels_for_pixel_errors(camera):
    matrix = np.asarray([[550, 0, 320], [0, 550, 240], [0, 0, 1]], dtype=float)
    distortion = np.asarray([-0.12, 0.015, 0, 0, 0])
    camera["lens"] = {"camera_matrix": matrix.tolist(), "distortion": distortion.tolist(), "width": 640, "height": 480}
    for point in camera["points"]:
        normalized = np.linalg.inv(matrix) @ np.asarray([*point["image"], 1])
        distorted, _ = cv2.projectPoints(normalized[None], np.zeros(3), np.zeros(3), matrix, distortion)
        point["image"] = distorted.reshape(2).tolist()
    result = calibrate_camera(camera, {"max_error_m": 0.01, "max_error_px": 1})
    assert result["accepted"] is True
    assert result["errors"]["max_px"] < 0.01
    assert not result["warnings"]


@pytest.mark.parametrize(
    "kind", ["collinear", "duplicate_check", "no_checks", "outside", "nan", "crossed_region", "lens_resolution"]
)
def test_invalid_geometry_is_rejected(camera, kind):
    if kind == "collinear":
        for i, point in enumerate(camera["points"][:4]):
            point["image"] = [50 + i * 20, 50 + i * 20]
    elif kind == "duplicate_check":
        camera["points"][-1]["image"] = camera["points"][0]["image"]
    elif kind == "no_checks":
        camera["points"][-1]["role"] = "fit"
    elif kind == "outside":
        camera["points"][0]["image"] = [640, 50]
    elif kind == "nan":
        camera["points"][0]["world"][0] = float("nan")
    elif kind == "crossed_region":
        camera["region"] = [[20, 20], [300, 400], [20, 400], [300, 20]]
    else:
        camera["lens"] = {"width": 320, "height": 240}
    with pytest.raises(ValueError):
        normalize_camera(camera, width=640, height=480)


def test_valid_region_cannot_cross_projective_horizon(camera):
    mapping = np.asarray([[1, 0, 0], [0, 1, 0], [-1 / 320, 0, 1]])
    for point in camera["points"]:
        point["image"][0] /= 2
        ground = mapping @ np.asarray([*point["image"], 1])
        point["world"] = (ground[:2] / ground[2]).tolist()
    with pytest.raises(ValueError, match="horizon"):
        calibrate_camera(camera, {"max_error_m": 0.1, "max_error_px": 2})


def test_pixel_threshold_is_independent_of_metric_threshold(camera):
    camera["points"][-1]["world"][0] += 0.05
    result = calibrate_camera(deepcopy(camera), {"max_error_m": 0.1, "max_error_px": 2})
    assert result["errors"]["max_m"] < 0.1
    assert result["errors"]["max_px"] > 2
    assert result["accepted"] is False


def test_lens_curved_region_edge_cannot_cross_horizon(camera):
    matrix = np.asarray([[500, 0, 320], [0, 500, 240], [0, 0, 1]], dtype=float)
    distortion = np.asarray([0.5, 0, 0, 0, 0])
    mapping = np.asarray([[0.01, 0, 0], [0, 0.01, 0], [0.001, 0, -0.06]])
    camera["lens"] = {"camera_matrix": matrix.tolist(), "distortion": distortion.tolist(), "width": 640, "height": 480}
    camera["region"] = [[10, 10], [630, 10], [630, 470], [10, 470]]
    for point, coordinates in zip(
        camera["points"], [[100, 100], [550, 100], [550, 400], [100, 400], [150, 150], [400, 300]]
    ):
        point["image"] = coordinates
        undistorted = cv2.undistortPoints(
            np.asarray(coordinates, dtype=float).reshape(1, 1, 2), matrix, distortion, P=matrix
        ).reshape(2)
        ground = mapping @ np.asarray([*undistorted, 1])
        point["world"] = (ground[:2] / ground[2]).tolist()
    with pytest.raises(ValueError, match="horizon"):
        calibrate_camera(camera, {"max_error_m": 0.1, "max_error_px": 2})


@pytest.mark.parametrize("value", [True, "50"])
def test_coordinate_numbers_cannot_be_booleans_or_strings(camera, value):
    camera["points"][0]["image"][0] = value
    with pytest.raises(ValueError, match="numeric"):
        normalize_camera(camera, width=640, height=480)


def test_noninvertible_lens_domain_is_rejected(camera):
    camera["lens"] = {
        "camera_matrix": [[300, 0, 320], [0, 300, 240], [0, 0, 1]],
        "distortion": [-3, 0, 0, 0, 0],
        "width": 640,
        "height": 480,
    }
    with pytest.raises(ValueError, match="lens distortion"):
        calibrate_camera(camera, {"max_error_m": 0.1, "max_error_px": 2})


def test_world_motion_projection_rotates_scales_velocity_and_full_covariance(camera):
    mapping = np.array([[0, -80, 500], [120, 0, 50], [0, 0, 1]], dtype=float)
    report = {"camera_id": "a", "accepted": True, "image_to_ground": np.linalg.inv(mapping).tolist()}
    covariance = np.array([[0.04, 0, 0.01, 0], [0, 0.09, 0, 0.02], [0.01, 0, 0.16, 0], [0, 0.02, 0, 0.25]])
    result = project_world_motion(camera, report, [2, 2, 1, -0.5], covariance.tolist(), width=640, height=480)
    assert result["mean"] == pytest.approx([340, 290, 40, 120])
    jacobian = np.zeros((4, 4))
    jacobian[:2, :2] = jacobian[2:, 2:] = mapping[:2, :2]
    np.testing.assert_allclose(result["jacobian"], jacobian, atol=1e-8)
    np.testing.assert_allclose(result["covariance"], jacobian @ covariance @ jacobian.T, atol=1e-8)


def test_perspective_velocity_covariance_accounts_for_position_uncertainty(camera):
    mapping = np.array([[100, 0, 30], [0, 100, 20], [0.1, 0.05, 1]], dtype=float)
    report = {"camera_id": "a", "accepted": True, "image_to_ground": np.linalg.inv(mapping).tolist()}
    mean = np.array([2, 2, 1, -0.5])
    covariance = np.diag([0.04, 0.09, 0, 0])
    result = project_world_motion(camera, report, mean.tolist(), covariance.tolist(), width=640, height=480)
    position = mapping @ [*mean[:2], 1]
    position = position[:2] / position[2]
    denominator = mapping[2] @ [*mean[:2], 1]
    derivative = (mapping[:2, :2] - position[:, None] * mapping[2, :2]) / denominator
    hessian = np.array(
        [
            -(derivative[axis, :, None] * mapping[2, :2] + derivative[axis, None, :] * mapping[2, :2, None])
            / denominator
            for axis in range(2)
        ]
    )
    jacobian = np.zeros((4, 4))
    jacobian[:2, :2] = jacobian[2:, 2:] = derivative
    jacobian[2:, :2] = np.einsum("ijk,k->ij", hessian, mean[2:])
    np.testing.assert_allclose(result["mean"], [*position, *(derivative @ mean[2:])], rtol=1e-8)
    np.testing.assert_allclose(result["jacobian"], jacobian, rtol=1e-7, atol=1e-7)
    np.testing.assert_allclose(result["covariance"], jacobian @ covariance @ jacobian.T, rtol=1e-7, atol=1e-7)
    assert np.asarray(result["covariance"])[2, 2] > 0


def test_world_motion_projection_preserves_original_lens_distortion(camera):
    camera["lens"] = {
        "camera_matrix": [[500, 0, 320], [0, 500, 240], [0, 0, 1]],
        "distortion": [0.1, 0, 0, 0, 0],
        "width": 640,
        "height": 480,
    }
    report = {"camera_id": "a", "accepted": True, "image_to_ground": np.diag([0.01, 0.01, 1]).tolist()}
    result = project_world_motion(camera, report, [5, 3, 1, -0.5], np.eye(4).tolist(), width=640, height=480)
    x, y = 0.36, 0.12
    radial = x**2 + y**2
    derivative = 100 * np.array(
        [[1 + 0.1 * (radial + 2 * x**2), 0.2 * x * y], [0.2 * x * y, 1 + 0.1 * (radial + 2 * y**2)]]
    )
    assert result["mean"][:2] == pytest.approx([320 + 500 * x * (1 + 0.1 * radial), 240 + 500 * y * (1 + 0.1 * radial)])
    np.testing.assert_allclose(np.asarray(result["jacobian"])[:2, :2], derivative, rtol=1e-8)
    np.testing.assert_allclose(result["mean"][2:], derivative @ [1, -0.5], rtol=1e-8)


def test_world_motion_projection_rejects_bad_covariance_resolution_and_unaccepted_map(camera):
    report = {"camera_id": "a", "accepted": True, "image_to_ground": np.diag([0.01, 0.01, 1]).tolist()}
    covariance = np.eye(4).tolist()
    assert project_world_motion(camera, report, [-1, 3, 1, 0], covariance, width=640, height=480) is None
    with pytest.raises(ValueError, match="dimensions"):
        project_world_motion(camera, report, [2, 3, 1, 0], covariance, width=320, height=240)
    with pytest.raises(ValueError, match="accepted"):
        project_world_motion(camera, {**report, "accepted": False}, [2, 3, 1, 0], covariance, width=640, height=480)
    covariance[0][0] = -1
    with pytest.raises(ValueError, match="positive semidefinite"):
        project_world_motion(camera, report, [2, 3, 1, 0], covariance, width=640, height=480)
