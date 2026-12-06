"""核对 UAV 关联门控及重复过滤的关键边界。"""
import numpy as np
import pytest

from boxmot.trackers.bytetrack.bytetrack import ByteTrack, STrack
from boxmot.trackers.bytetrack.pakf import PAKalmanFilterXYWH
from boxmot.trackers.bytetrack.uav_matching import mdrm_cost, suppress_duplicates
from boxmot.trackers.bytetrack.sa_siou import sa_siou_similarity
from boxmot.utils.matching import iou_distance


def det(x1, y1, x2, y2, score=0.95):
    return STrack(np.array([x1, y1, x2, y2, score, 1, 0]), max_obs=30)


def test_sa_siou_hard_gate_and_empty():
    track = det(0, 0, 10, 10)
    track.activate(PAKalmanFilterXYWH(), 1)
    assert mdrm_cost([track], [], 2).shape == (1, 0)
    costs = mdrm_cost([track], [det(0, 0, 10, 10), det(100, 100, 110, 110)], 2)
    assert costs[0, 0] < 0.9
    assert costs[0, 1] > 1


def test_mdrm_gate_uses_sa_siou_instead_of_raw_iou():
    track = det(0, 0, 10, 10)
    track.activate(PAKalmanFilterXYWH(), 1)
    detection = det(0, 0, 10, 20)
    raw_iou = 1 - iou_distance([track], [detection])[0, 0]
    similarity = sa_siou_similarity([track.xyxy], [detection.xyxy])[0, 0]

    assert raw_iou > 0.3
    assert similarity < 0.3
    assert mdrm_cost([track], [detection], 2)[0, 0] == 1e5


def test_dsi_requires_nonempty_and_all_overlapping_tracks():
    track = det(0, 0, 10, 10)
    track.activate(PAKalmanFilterXYWH(), 1)
    target = det(0, 0, 10, 10)
    assert suppress_duplicates([], [target], 2)[1] == 0
    assert suppress_duplicates([track], [target], 2)[1] == 1
    uncertain = det(0, 0, 10, 10, 0.95)
    uncertain.activate(PAKalmanFilterXYWH(), 1)
    uncertain.start_frame = -100
    uncertain.frame_id = -100
    assert suppress_duplicates([track, uncertain], [target], 2)[1] == 0


def test_mdrm_xywh_default_gating_and_numeric_cost(monkeypatch):
    track = det(0, 0, 20, 10)
    kf = PAKalmanFilterXYWH()
    track.activate(kf, 1)
    candidates = [det(0, 0, 20, 10, 0.4), det(2, 0, 22, 10, 0.3)]
    seen = []
    original = kf.project

    def capture(mean, covariance, confidence=0.0):
        seen.append(confidence)
        return original(mean, covariance, confidence)

    monkeypatch.setattr(kf, 'project', capture)
    observed = []
    gating = kf.gating_distance

    def capture_gating(mean, covariance, measurements):
        observed.append(measurements.copy())
        return gating(mean, covariance, measurements)

    monkeypatch.setattr(kf, 'gating_distance', capture_gating)
    actual = mdrm_cost([track], candidates, 2)[0]
    assert seen == [0.0]
    measurements = np.array([[10., 5., 20., 10.], [12., 5., 20., 10.]])
    np.testing.assert_array_equal(observed[0], measurements)
    mean, covariance = original(track.mean, track.covariance)
    differences = measurements - mean
    distances = np.einsum('ni,ij,nj->n', differences, np.linalg.inv(covariance), differences)
    weights = np.exp(-np.minimum(distances, 9.4877))
    motion = weights / weights.sum()
    overlap = sa_siou_similarity([track.xyxy], [candidate.xyxy for candidate in candidates])[0]
    confidence = 0.95 ** 5 * np.array([0.4, 0.3])
    expected = 1 - (overlap + 0.2 * confidence * overlap + 0.4 * motion + 0.4 * confidence) / 2
    np.testing.assert_allclose(actual, expected, rtol=1e-12)
    assert actual[0] < actual[1]


def test_low_mdrm_executes_with_pakf_and_counts(monkeypatch):
    tracker = ByteTrack()
    image = np.zeros((60, 80, 3), dtype=np.uint8)
    tracker.update(np.array([[0, 0, 20, 10, 0.9, 0]]), image)
    track = tracker.active_tracks[0]
    calls = []
    original = tracker.kalman_filter.project

    def capture(mean, covariance, confidence=0.0):
        calls.append(confidence)
        return original(mean, covariance, confidence)

    monkeypatch.setattr(tracker.kalman_filter, 'project', capture)
    output = tracker.update(np.array([[1, 0, 21, 10, 0.4, 0]]), image)
    assert len(output) == 1 and tracker.active_tracks[0] is track
    assert tracker.uav_stats == {'frames': 2, 'high_matches': 0, 'low_matches': 1, 'dsi_first': 0, 'dsi_second': 0}
    assert calls == pytest.approx([0.0, 0.4])
    assert track.previous_iou == pytest.approx(19 / 21)


@pytest.mark.parametrize('second_pass', [False, True])
def test_dsi_both_tracker_paths(second_pass):
    tracker = ByteTrack()
    image = np.zeros((60, 80, 3), dtype=np.uint8)
    box = np.array([[0, 0, 20, 10, 0.95, 0]])
    if second_pass:
        tracker.update(np.empty((0, 6)), image)
    tracker.update(box, image)
    tracker.update(np.vstack([box, box]), image)
    assert tracker.uav_stats['dsi_first'] == (0 if second_pass else 1)
    assert tracker.uav_stats['dsi_second'] == (1 if second_pass else 0)
    assert tracker.uav_stats['high_matches'] == (0 if second_pass else 1)
    assert len(tracker.active_tracks) == 1
