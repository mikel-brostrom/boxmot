from types import SimpleNamespace

import numpy as np
import pytest

from boxmot.trackers.bytetrack.sa_siou import (
    sa_siou_distance,
    sa_siou_similarity,
)


def test_identical_boxes_have_unit_similarity():
    boxes = np.array([[0, 0, 10, 20]], dtype=np.float32)

    similarity = sa_siou_similarity(boxes, boxes)

    np.testing.assert_allclose(similarity, [[1.0]])


def test_vertical_interval_overlap_modulates_iou():
    boxes_a = np.array([[0, 0, 10, 20]], dtype=np.float32)
    boxes_b = np.array([[0, 10, 10, 30]], dtype=np.float32)

    similarity = sa_siou_similarity(boxes_a, boxes_b)

    # IoU=1/3、纵向区间IoU=1/3、宽高比惩罚为1。
    np.testing.assert_allclose(similarity, [[1.0 / 9.0]], rtol=1e-6)


def test_aspect_ratio_difference_applies_exponential_shape_penalty():
    boxes_a = np.array([[0, 0, 10, 10]], dtype=np.float32)
    boxes_b = np.array([[0, 0, 20, 10]], dtype=np.float32)

    similarity = sa_siou_similarity(boxes_a, boxes_b)

    # IoU=1/2、纵向区间IoU=1、|AR1-AR2|=1。
    np.testing.assert_allclose(similarity, [[0.5 * np.exp(-1.0)]], rtol=1e-6)


def test_similarity_is_symmetric_and_bounded():
    boxes_a = np.array([[0, 0, 10, 20], [5, 2, 18, 24]], dtype=np.float32)
    boxes_b = np.array([[1, 3, 12, 21], [6, 0, 20, 28]], dtype=np.float32)

    forward = sa_siou_similarity(boxes_a, boxes_b)
    reverse = sa_siou_similarity(boxes_b, boxes_a)

    np.testing.assert_allclose(forward, reverse.T)
    assert np.all((forward >= 0.0) & (forward <= 1.0))


def test_distance_returns_one_minus_similarity_for_track_boxes():
    track_a = SimpleNamespace(xyxy=np.array([0, 0, 10, 10], dtype=np.float32))
    track_b = SimpleNamespace(xyxy=np.array([0, 0, 20, 10], dtype=np.float32))

    distance = sa_siou_distance([track_a], [track_b])

    np.testing.assert_allclose(distance, [[1.0 - 0.5 * np.exp(-1.0)]], rtol=1e-6)


def test_empty_inputs_keep_matrix_shape():
    boxes = np.array([[0, 0, 10, 10]], dtype=np.float32)

    assert sa_siou_similarity([], boxes).shape == (0, 1)
    assert sa_siou_similarity(boxes, []).shape == (1, 0)
    assert sa_siou_distance([], [SimpleNamespace(xyxy=boxes[0])]).shape == (0, 1)


def test_degenerate_and_reversed_boxes_stay_finite():
    boxes_a = np.array([[10, 10, 0, 0], [1, 1, 1, 1]], dtype=np.float32)
    boxes_b = np.array([[0, 0, 10, 10]], dtype=np.float32)

    similarity = sa_siou_similarity(boxes_a, boxes_b)

    assert np.isfinite(similarity).all()
    np.testing.assert_allclose(similarity[0, 0], 1.0)
    assert similarity[1, 0] == 0.0


def test_non_finite_coordinates_are_rejected():
    boxes_a = np.array([[0, 0, np.inf, 10]], dtype=np.float32)

    with pytest.raises(ValueError, match="finite coordinates"):
        sa_siou_similarity(boxes_a, [[0, 0, 10, 10]])
