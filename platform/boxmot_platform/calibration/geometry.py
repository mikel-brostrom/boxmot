"""Validated ground-plane calibration in original camera pixel coordinates.

An imported lens model is applied to points, not to the displayed JPEG. The
homography consumes undistorted pixel coordinates; reported pixel errors are
mapped back to the original (distorted) image for comparison with annotations.
"""

from __future__ import annotations

import math
from typing import Any

import cv2
import numpy as np


def _array(value: Any, shape: tuple[int, ...], label: str) -> np.ndarray:
    """Reject malformed, boolean, nonfinite and excessively large coordinates."""
    try:
        original = np.asarray(value)
        if original.dtype.kind not in "iuf" or any(
            isinstance(item, bool) for item in np.asarray(value, dtype=object).flat
        ):
            raise ValueError("Coordinates must be numbers.")
        result = original.astype(np.float64)
    except (ValueError, TypeError, OverflowError):
        raise ValueError(f"{label} must contain finite numeric coordinates.") from None
    if result.shape != shape or not np.isfinite(result).all() or np.max(np.abs(result)) > 1e8:
        raise ValueError(f"{label} has invalid dimensions or coordinates.")
    return result


def dimensions(width: Any, height: Any) -> tuple[int, int]:
    """Validate original camera dimensions without allocating a full image."""
    if any(type(value) is not int or not 2 <= value <= 16384 for value in (width, height)):
        raise ValueError("Camera dimensions must be integers between 2 and 16384.")
    return width, height


def thresholds(value: Any) -> dict[str, float]:
    """Require explicit, finite metric and pixel acceptance thresholds."""
    if not isinstance(value, dict) or set(value) != {"max_error_m", "max_error_px"}:
        raise ValueError("Both max_error_m and max_error_px thresholds are required.")
    result = {}
    for name, maximum in (("max_error_m", 100), ("max_error_px", 1000)):
        number = value[name]
        if type(number) not in (float, int) or not math.isfinite(number) or not 0 < number <= maximum:
            raise ValueError(f"{name} must be positive and at most {maximum}.")
        result[name] = float(number)
    return result


def _noncollinear(points: np.ndarray, label: str) -> None:
    centered = points - points.mean(axis=0)
    singular = np.linalg.svd(centered, compute_uv=False)
    if singular[0] < 1e-8 or singular[-1] < singular[0] * 1e-5:
        raise ValueError(f"{label} must span an area, not a line.")


def _simple_polygon(region: np.ndarray) -> None:
    """Reject zero-area, repeated and self-intersecting valid-region polygons."""
    _noncollinear(region, "The valid region")
    if len(np.unique(region, axis=0)) != len(region):
        raise ValueError("The valid region cannot repeat vertices.")

    def orientation(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float:
        v, w = b - a, c - a
        return float(v[0] * w[1] - v[1] * w[0])

    def on_segment(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> bool:
        return bool(np.all(c >= np.minimum(a, b) - 1e-8) and np.all(c <= np.maximum(a, b) + 1e-8))

    for i in range(len(region)):
        a, b = region[i], region[(i + 1) % len(region)]
        for j in range(i + 1, len(region)):
            if j == i + 1 or (i == 0 and j == len(region) - 1):
                continue
            c, d = region[j], region[(j + 1) % len(region)]
            abc, abd, cda, cdb = orientation(a, b, c), orientation(a, b, d), orientation(c, d, a), orientation(c, d, b)
            cross = abc * abd < 0 and cda * cdb < 0
            touch = any(
                abs(o) <= 1e-8 and on_segment(p, q, r)
                for o, p, q, r in ((abc, a, b, c), (abd, a, b, d), (cda, c, d, a), (cdb, c, d, b))
            )
            if cross or touch:
                raise ValueError("The valid region cannot intersect itself.")


def normalize_camera(value: Any, *, width: int, height: int) -> dict[str, Any]:
    """Validate one camera's annotations and imported pinhole lens parameters."""
    dimensions(width, height)
    if not isinstance(value, dict):
        raise ValueError("Each camera calibration must be an object.")
    points = value.get("points")
    if not isinstance(points, list) or not 6 <= len(points) <= 512:
        raise ValueError("Each camera requires 6 to 512 landmarks, including held-out check points.")
    normalized = []
    for point in points:
        if not isinstance(point, dict) or point.get("role") not in {"fit", "check"}:
            raise ValueError("Every landmark requires a fit or check role.")
        image = _array(point.get("image"), (2,), "Image landmark")
        world = _array(point.get("world"), (2,), "Floor landmark")
        if np.any(image < 0) or image[0] >= width or image[1] >= height:
            raise ValueError("Landmarks must use original camera pixels inside the image.")
        normalized.append({"image": image.tolist(), "world": world.tolist(), "role": point["role"]})
    fit = [point for point in normalized if point["role"] == "fit"]
    check = [point for point in normalized if point["role"] == "check"]
    if len(fit) < 4 or len(check) < 2:
        raise ValueError("At least four fit landmarks and two independent check landmarks are required.")
    for field in ("image", "world"):
        all_points = np.asarray([point[field] for point in normalized])
        if len(np.unique(all_points, axis=0)) != len(all_points):
            raise ValueError("Landmarks must be distinct; check landmarks cannot reuse fit landmarks.")
        _noncollinear(np.asarray([point[field] for point in fit]), f"Fit {field} landmarks")
    region = value.get("region")
    if not isinstance(region, list) or not 3 <= len(region) <= 64:
        raise ValueError("The valid region requires 3 to 64 polygon vertices.")
    polygon = _array(region, (len(region), 2), "Valid region")
    if np.any(polygon < 0) or np.any(polygon[:, 0] >= width) or np.any(polygon[:, 1] >= height):
        raise ValueError("The valid region must be inside the original image.")
    _simple_polygon(polygon)
    lens = value.get("lens")
    if lens is not None:
        if not isinstance(lens, dict) or (lens.get("width"), lens.get("height")) != (width, height):
            raise ValueError("Imported lens dimensions must match the original camera resolution.")
        matrix = _array(lens.get("camera_matrix"), (3, 3), "Lens camera matrix")
        distortion = lens.get("distortion")
        if not isinstance(distortion, list) or len(distortion) not in (4, 5, 8, 12, 14):
            raise ValueError("Pinhole distortion requires 4, 5, 8, 12 or 14 coefficients.")
        coefficients = _array(distortion, (len(distortion),), "Lens distortion")
        if (
            matrix[0, 0] <= 0
            or matrix[1, 1] <= 0
            or not np.allclose(matrix[2], [0, 0, 1], atol=1e-9)
            or abs(matrix[1, 0]) > 1e-9
            or abs(matrix[0, 1]) > 1e-9
            or not 0 <= matrix[0, 2] < width
            or not 0 <= matrix[1, 2] < height
        ):
            raise ValueError("The pinhole camera matrix requires positive focal lengths, zero skew and a valid centre.")
        lens = {"camera_matrix": matrix.tolist(), "distortion": coefficients.tolist(), "width": width, "height": height}
    return {"points": normalized, "region": polygon.tolist(), "lens": lens}


def _undistort(points: np.ndarray, lens: dict[str, Any] | None) -> np.ndarray:
    if lens is None:
        return points.copy()
    matrix = np.asarray(lens["camera_matrix"], dtype=np.float64)
    result = cv2.undistortPointsIter(
        points.reshape(-1, 1, 2),
        matrix,
        np.asarray(lens["distortion"], dtype=np.float64),
        None,
        matrix,
        (cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 50, 1e-10),
    ).reshape(-1, 2)
    if not np.isfinite(result).all() or np.any(np.abs(result) > 1e8):
        raise ValueError("Imported lens distortion produces unstable undistorted coordinates.")
    roundtrip = _distort(result, lens)
    if not np.isfinite(roundtrip).all() or np.any(np.linalg.norm(roundtrip - points, axis=1) > 0.05):
        raise ValueError("Imported lens distortion cannot be reliably inverted in the valid region.")
    # A folded distortion mapping can have multiple inverse roots, even with
    # low round-trip error. Reject local orientation reversals and singularities.
    dx = (_distort(result + [0.01, 0], lens) - roundtrip) / 0.01
    dy = (_distort(result + [0, 0.01], lens) - roundtrip) / 0.01
    determinant = dx[:, 0] * dy[:, 1] - dx[:, 1] * dy[:, 0]
    if (
        not np.isfinite(determinant).all()
        or np.any(determinant <= 1e-6)
        or np.any(dx[:, 0] <= 0)
        or np.any(dy[:, 1] <= 0)
    ):
        raise ValueError("Imported lens distortion folds or collapses the valid region.")
    return result


def _distort(points: np.ndarray, lens: dict[str, Any] | None) -> np.ndarray:
    if lens is None:
        return points.copy()
    matrix = np.asarray(lens["camera_matrix"], dtype=np.float64)
    normalized = np.column_stack((points, np.ones(len(points)))) @ np.linalg.inv(matrix).T
    result, _ = cv2.projectPoints(
        normalized, np.zeros(3), np.zeros(3), matrix, np.asarray(lens["distortion"], dtype=np.float64)
    )
    return result.reshape(-1, 2)


def _project(points: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    projected = np.column_stack((points, np.ones(len(points)))) @ matrix.T
    if not np.isfinite(projected).all() or np.any(np.abs(projected[:, 2]) < 1e-10):
        raise ValueError("Calibration projects points onto a horizon; revise the landmarks and valid region.")
    result = projected[:, :2] / projected[:, 2:]
    if not np.isfinite(result).all() or np.any(np.abs(result) > 1e8):
        raise ValueError("Calibration produces unstable projected coordinates.")
    return result


def project_ground_point(
    camera: dict[str, Any],
    report: dict[str, Any],
    point: tuple[float, float] | list[float],
    *,
    width: int,
    height: int,
) -> tuple[float, float] | None:
    """Map one original-image contact point to metres inside an accepted ROI.

    Resolution changes require a new calibration. Points outside the original
    image or authored valid region are deliberately left unprojected. Lens
    correction follows the same convention used to fit the homography.
    """
    return project_ground_points(camera, report, [point], width=width, height=height)[0]


def project_ground_points(
    camera: dict[str, Any],
    report: dict[str, Any],
    points: list[tuple[float, float] | list[float]],
    *,
    width: int,
    height: int,
) -> list[tuple[float, float] | None]:
    """Project a frame's contact points together, preserving outside-ROI gaps."""
    dimensions(width, height)
    capture = camera["capture"]
    if (width, height) != (capture["width"], capture["height"]):
        raise ValueError("Observation dimensions do not match the calibration capture.")
    if not report.get("accepted") or report.get("camera_id") != camera.get("camera_id"):
        raise ValueError("Ground projection requires an accepted report for this camera.")
    if not points:
        return []
    pixels = _array(points, (len(points), 2), "Contact points")
    polygon = np.asarray(camera["region"], dtype=np.float32)
    indices = [
        index
        for index, (x, y) in enumerate(pixels)
        if 0 <= x < width and 0 <= y < height and cv2.pointPolygonTest(polygon, (float(x), float(y)), False) >= 0
    ]
    result: list[tuple[float, float] | None] = [None] * len(points)
    if not indices:
        return result
    matrix = _array(report["image_to_ground"], (3, 3), "Image-to-ground mapping")
    projected = _project(_undistort(pixels[indices], camera.get("lens")), matrix)
    for index, point in zip(indices, projected):
        result[index] = (float(point[0]), float(point[1]))
    return result


def project_world_motion(
    camera: dict[str, Any],
    report: dict[str, Any],
    mean: list[float],
    covariance: list[list[float]],
    *,
    width: int,
    height: int,
) -> dict[str, list[Any]] | None:
    """Project floor position/velocity and uncertainty into one camera image.

    The input state is ``[x_m, y_m, vx_m_s, vy_m_s]``. Output position is the
    ground contact point in original, distorted pixels, and output velocity is
    pixels per second. The full state Jacobian includes the position dependence
    of image velocity under perspective; copying an image-space velocity or
    rotating only its covariance would be incorrect. This does not predict a
    person's height or initialize a camera-local bounding-box tracker.
    """
    dimensions(width, height)
    if (width, height) != (camera["capture"]["width"], camera["capture"]["height"]):
        raise ValueError("Observation dimensions do not match the calibration capture.")
    if not report.get("accepted") or report.get("camera_id") != camera.get("camera_id"):
        raise ValueError("Motion projection requires an accepted report for this camera.")
    state = _array(mean, (4,), "World motion mean")
    uncertainty = _array(covariance, (4, 4), "World motion covariance")
    if not np.allclose(uncertainty, uncertainty.T, atol=1e-10) or np.linalg.eigvalsh(uncertainty)[0] < -1e-10:
        raise ValueError("World motion covariance must be symmetric and positive semidefinite.")
    try:
        mapping = np.linalg.inv(_array(report["image_to_ground"], (3, 3), "Image-to-ground mapping"))
    except np.linalg.LinAlgError:
        raise ValueError("Image-to-ground mapping must be invertible.") from None

    def project(position: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Compose the inverse homography derivative with original-pixel lens distortion."""
        undistorted = _project(position[None], mapping)[0]
        denominator = mapping[2, :2] @ position + mapping[2, 2]
        derivative = (mapping[:2, :2] - undistorted[:, None] * mapping[2, :2]) / denominator
        lens = camera.get("lens")
        if lens is None:
            return undistorted, derivative
        # A small central difference handles every accepted OpenCV pinhole
        # distortion model, including rational, thin-prism and tilted sensors.
        offsets = np.array([[0.01, 0], [-0.01, 0], [0, 0.01], [0, -0.01]])
        distorted = _distort(undistorted[None] + offsets, lens)
        lens_derivative = np.column_stack(((distorted[0] - distorted[1]) / 0.02, (distorted[2] - distorted[3]) / 0.02))
        return _distort(undistorted[None], lens)[0], lens_derivative @ derivative

    pixels, position_jacobian = project(state[:2])
    if not np.isfinite(pixels).all() or not np.isfinite(position_jacobian).all():
        raise ValueError("Calibration produces unstable motion coordinates.")
    if not (
        0 <= pixels[0] < width
        and 0 <= pixels[1] < height
        and cv2.pointPolygonTest(np.asarray(camera["region"], dtype=np.float32), tuple(pixels), False) >= 0
    ):
        return None
    jacobian = np.zeros((4, 4))
    jacobian[:2, :2] = jacobian[2:, 2:] = position_jacobian
    for axis in range(2):
        offset = np.zeros(2)
        offset[axis] = 0.001
        _, positive = project(state[:2] + offset)
        _, negative = project(state[:2] - offset)
        jacobian[2:, axis] = (positive - negative) @ state[2:] / 0.002
    pixel_state = np.concatenate((pixels, position_jacobian @ state[2:]))
    pixel_covariance = jacobian @ uncertainty @ jacobian.T
    if not np.isfinite(pixel_state).all() or not np.isfinite(pixel_covariance).all():
        raise ValueError("Calibration produces unstable motion uncertainty.")
    return {"mean": pixel_state.tolist(), "covariance": pixel_covariance.tolist(), "jacobian": jacobian.tolist()}


def _region_samples(region: np.ndarray) -> np.ndarray:
    """Sample curved lens-domain boundaries and a bounded grid inside the ROI."""
    edges = [a + t * (b - a) for a, b in zip(region, np.roll(region, -1, axis=0)) for t in np.linspace(0, 1, 33)]
    low, high = region.min(axis=0), region.max(axis=0)
    polygon = region.astype(np.float32)
    interior = [
        [x, y]
        for x in np.linspace(low[0], high[0], 33)
        for y in np.linspace(low[1], high[1], 33)
        if cv2.pointPolygonTest(polygon, (float(x), float(y)), False) >= 0
    ]
    return np.asarray([*edges, *interior])


def calibrate_camera(camera: dict[str, Any], acceptance: dict[str, float]) -> dict[str, Any]:
    """Fit on designated landmarks and accept solely against held-out errors."""
    capture = camera["capture"]
    data = normalize_camera(camera, width=capture["width"], height=capture["height"])
    limits = thresholds(acceptance)
    fit = [point for point in data["points"] if point["role"] == "fit"]
    check = [point for point in data["points"] if point["role"] == "check"]
    source = _undistort(np.asarray([point["image"] for point in fit]), data["lens"])
    target = np.asarray([point["world"] for point in fit])
    _noncollinear(source, "Undistorted fit landmarks")
    matrix, mask = cv2.findHomography(
        source, target, cv2.RANSAC, limits["max_error_m"], maxIters=2000, confidence=0.995
    )
    if matrix is None or mask is None or int(mask.sum()) < 4 or int(mask.sum()) < len(fit) / 2:
        raise ValueError("A stable floor mapping could not be estimated from the fit landmarks.")
    if not np.isfinite(matrix).all() or np.linalg.matrix_rank(matrix) < 3:
        raise ValueError("The estimated floor mapping is singular.")
    inverse = np.linalg.inv(matrix)
    region = _undistort(_region_samples(np.asarray(data["region"])), data["lens"])
    # Lens correction curves polygon edges; corners alone cannot detect every
    # horizon crossing. Check dense boundary and interior samples as well.
    domain = np.vstack((region, source, _undistort(np.asarray([p["image"] for p in check]), data["lens"])))
    denominator = np.column_stack((domain, np.ones(len(domain)))) @ matrix[2]
    if not np.isfinite(domain).all() or not (np.all(denominator > 1e-8) or np.all(denominator < -1e-8)):
        raise ValueError("The valid region or landmarks cross the floor mapping horizon.")
    _project(region, matrix)
    check_image = np.asarray([point["image"] for point in check])
    check_world = np.asarray([point["world"] for point in check])
    metric_errors = np.linalg.norm(_project(_undistort(check_image, data["lens"]), matrix) - check_world, axis=1)
    pixel_errors = np.linalg.norm(_distort(_project(check_world, inverse), data["lens"]) - check_image, axis=1)
    if not np.isfinite(pixel_errors).all():
        raise ValueError("Imported lens distortion produces unstable pixel projections.")
    errors = {}
    for suffix, values in (("m", metric_errors), ("px", pixel_errors)):
        errors.update(
            {
                f"rms_{suffix}": float(np.sqrt(np.mean(values**2))),
                f"p95_{suffix}": float(np.percentile(values, 95)),
                f"max_{suffix}": float(values.max()),
            }
        )
    accepted = errors["max_m"] <= limits["max_error_m"] and errors["max_px"] <= limits["max_error_px"]
    warnings = (
        ["Lens distortion was not corrected; validate across the full working area."] if data["lens"] is None else []
    )
    return {
        "camera_id": camera["camera_id"],
        "accepted": accepted,
        "image_to_ground": matrix.tolist(),
        "ground_to_image": inverse.tolist(),
        "fit_points": len(fit),
        "check_points": len(check),
        "inliers": int(mask.sum()),
        "errors": errors,
        "warnings": warnings,
    }


def calibrate_group(document: dict[str, Any]) -> dict[str, Any]:
    """Estimate every member of an immutable camera-group document."""
    reports = [calibrate_camera(camera, document["thresholds"]) for camera in document["cameras"]]
    return {"accepted": all(report["accepted"] for report in reports), "cameras": reports}
