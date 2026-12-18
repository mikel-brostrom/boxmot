"""Ground-plane estimation requires held-out evidence and bounded image geometry."""

from __future__ import annotations

from copy import deepcopy

import cv2
import numpy as np
import pytest
from boxmot_platform.calibration.geometry import calibrate_camera, normalize_camera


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
