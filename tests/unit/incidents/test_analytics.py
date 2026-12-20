"""Fixed-memory, observed object-seconds with no prediction or wall-clock fill."""

from __future__ import annotations

import pytest
from boxmot_platform.incidents.analytics import CentroidHeatmap


def test_initial_snapshot_and_reset_are_detached_and_do_not_advance_time():
    heatmap = CentroidHeatmap()
    assert heatmap.snapshot() == {
        "width": 32,
        "height": 18,
        "window_seconds": 60,
        "bucket_seconds": 1,
        "values": [0.0] * 576,
    }
    heatmap.update({1: (0, (0.5, 0.5))}, 0)
    heatmap.update({1: (0, (0.5, 0.5))}, 1)
    snapshot = heatmap.snapshot()
    assert sum(snapshot["values"]) == 1
    snapshot["values"][9 * 32 + 16] = 900
    assert sum(heatmap.snapshot()["values"]) == 1
    heatmap.reset()
    heatmap.update({1: (0, (0.5, 0.5))}, 100)
    assert sum(heatmap.snapshot()["values"]) == 0


def test_object_seconds_use_previous_centroid_and_confirmed_same_class_interval():
    heatmap = CentroidHeatmap()
    heatmap.update({1: (0, (0.0, 0.0)), 2: (2, (1.0, 1.0)), 3: (0, (0.5, 0.5))}, 0)
    heatmap.update({1: (0, (0.5, 0.5)), 2: (2, (1.0, 1.0)), 3: (1, (0.5, 0.5))}, 0.5)
    values = heatmap.snapshot()["values"]
    assert values[0] == 0.5 and values[-1] == 0.5 and sum(values) == 1
    heatmap.update({}, 1)
    heatmap.update({1: (0, (0.0, 0.0))}, 1.5)
    assert sum(heatmap.snapshot()["values"]) == 1


def test_non_square_row_major_grid_counts_all_observed_classes():
    heatmap = CentroidHeatmap()
    points = {1: (0, (0.25, 0.5)), 2: (9, (0.25, 0.5)), 3: (7, (-0.1, 0.5))}
    heatmap.update(points, 0)
    heatmap.update(points, 2)
    values = heatmap.snapshot()["values"]
    assert values[9 * 32 + 8] == 4
    assert sum(values) == 4


def test_sliding_minute_expires_old_activity_and_memory_is_bounded():
    heatmap = CentroidHeatmap()
    points = {1: (0, (0.5, 0.5))}
    for index in range(1001):
        heatmap.update(points, index / 4)
    assert sum(heatmap.snapshot()["values"]) == pytest.approx(60)
    assert len(heatmap._buckets) <= 61
    for now in range(251, 312):
        heatmap.update({}, now)
    assert sum(heatmap.snapshot()["values"]) == 0
    assert not heatmap._buckets


def test_partial_oldest_bucket_reports_one_second_precision():
    heatmap = CentroidHeatmap()
    points = {1: (0, (0.5, 0.5))}
    heatmap.update(points, 0)
    heatmap.update(points, 1)
    for now in range(2, 61):
        heatmap.update({}, now)
    heatmap.update({}, 60.5)
    assert sum(heatmap.snapshot()["values"]) == pytest.approx(0.5)
    assert heatmap.snapshot()["bucket_seconds"] == 1


@pytest.mark.parametrize("fps", [1, 10, 30])
def test_same_observed_time_has_the_same_intensity_at_different_frame_rates(fps):
    """Frame sampling density must not change sixty seconds of stationary presence."""
    heatmap = CentroidHeatmap()
    points = {1: (0, (0.25, 0.5)), 2: (2, (0.25, 0.5))}
    for frame in range(65 * fps + 1):
        heatmap.update(points, frame / fps)
    heatmap.update(points, 65.5)
    values = heatmap.snapshot()["values"]
    assert values[9 * 32 + 8] == pytest.approx(120.0)
    assert sum(values) == pytest.approx(120.0)


@pytest.mark.parametrize("now", [-1, 0, float("nan"), float("inf"), 100])
def test_invalid_or_discontinuous_time_clears_continuity(now):
    heatmap = CentroidHeatmap()
    points = {1: (0, (0.5, 0.5))}
    heatmap.update(points, 0)
    heatmap.update(points, 1)
    heatmap.update(points, now)
    assert sum(heatmap.snapshot()["values"]) == 0
