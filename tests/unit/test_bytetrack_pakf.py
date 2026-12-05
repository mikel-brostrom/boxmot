"""验证 ByteTrack 专用 PAKF 和第二轮原始 IoU 匹配。"""

import numpy as np
import pytest

from boxmot.motion.kalman_filters.aabb.xywh_kf import KalmanFilterXYWH
from boxmot.trackers.bytetrack.basetrack import TrackState
from boxmot.trackers.bytetrack.bytetrack import ByteTrack, STrack
from boxmot.trackers.bytetrack.pakf import PAKalmanFilterXYWH
from boxmot.utils.matching import iou_distance


def detection(x=0, score=0.8):
    return STrack(np.array([x, 0, x + 20, 10, score, 0, 0], dtype=float), 30)


def test_process_covariance_and_batch_match_scalar():
    kf = PAKalmanFilterXYWH()
    mean, cov = kf.initiate(np.array([10., 5., 20., 10.]))
    means = np.stack([mean, mean, mean])
    covs = np.stack([cov, cov, cov])
    ious = [None, 0.9, 1.0]
    batch_means, batch_covs = kf.multi_predict(means, covs, ious)
    baseline_cov = kf._motion_mat @ cov @ kf._motion_mat.T
    _, reference = KalmanFilterXYWH().predict(mean, cov)
    for i, iou in enumerate(ious):
        single_mean, single_cov = kf.predict(mean, cov, iou)
        np.testing.assert_allclose(batch_means[i], single_mean)
        np.testing.assert_allclose(batch_covs[i], single_cov)
        factor = 1 if iou is None else max(1e-6, 1 - iou ** 25)
        np.testing.assert_allclose(single_cov - baseline_cov, (reference - baseline_cov) * factor, atol=1e-14)


@pytest.mark.parametrize('score', [0.0, 0.4, 1.0])
def test_measurement_covariance_factor(score):
    kf = PAKalmanFilterXYWH()
    mean, cov = kf.initiate(np.array([10., 5., 20., 10.]))
    _, actual = kf.project(mean, cov, score)
    _, base = KalmanFilterXYWH().project(mean, cov, 0)
    projected = kf._update_mat @ cov @ kf._update_mat.T
    np.testing.assert_allclose(actual - projected, (base - projected) * max(1e-6, 1 - score ** 0.1), atol=1e-14)


def test_xywh_lost_prediction_and_raw_iou_on_both_update_paths():
    kf = PAKalmanFilterXYWH()
    track = detection(score=0.9)
    track.activate(kf, 1)
    np.testing.assert_allclose(track.mean[:4], [10, 5, 20, 10])
    track.mean[4:] = [1, 2, 3, 4]
    track.state = TrackState.Lost
    other = detection(score=0.9)
    other.activate(kf, 1)
    other.mean = track.mean.copy()
    other.covariance = track.covariance.copy()
    other.state = TrackState.Lost
    track.predict()
    STrack.multi_predict([other])
    np.testing.assert_allclose(track.mean, other.mean)
    np.testing.assert_allclose(track.mean[:4], [11, 7, 20, 10])
    for method in (track.re_activate, track.update):
        det = detection(3, 0.3)
        raw = 1 - iou_distance([track], [det])[0, 0]
        method(det, 2)
        assert track.previous_iou == pytest.approx(raw)


@pytest.mark.parametrize(
    ('first_score', 'second_score', 'offset', 'matched'),
    [(0.46, 0.44, 7, False), (0.99, 0.11, 6, True)],
)
def test_second_association_uses_raw_iou(first_score, second_score, offset, matched):
    tracker = ByteTrack()
    image = np.zeros((60, 80, 3), dtype=np.uint8)
    tracker.update(np.array([[0, 0, 20, 10, first_score, 0]]), image)
    track = tracker.active_tracks[0]
    outputs = tracker.update(
        np.array([[offset, 0, offset + 20, 10, second_score, 0]]), image
    )
    assert (track.state == TrackState.Tracked) is matched
    assert bool(len(outputs)) is matched


def test_tracker_matching_branches_record_raw_iou():
    tracker = ByteTrack()
    image = np.zeros((60, 80, 3), dtype=np.uint8)
    def step(x, score):
        return tracker.update(np.array([[x, 0, x + 20, 10, score, 0]], dtype=float), image)
    step(0, 0.9)
    track = tracker.active_tracks[0]
    step(2, 0.7)
    assert track.previous_iou == pytest.approx(18 / 22)
    predicted, _ = track.kalman_filter.predict(track.mean, track.covariance, track.previous_iou)
    tmp = detection(3, 0.2)
    proxy = detection()
    proxy.mean = predicted
    expected = 1 - iou_distance([proxy], [tmp])[0, 0]
    step(3, 0.2)
    assert track.previous_iou == pytest.approx(expected)
    tracker.update(np.empty((0, 6)), image)
    assert track.state == TrackState.Lost
    # 下一帧会先预测，按同样的丢失轨迹规则得到匹配前的位置。
    state = track.mean.copy()
    state[6:8] = 0
    predicted, _ = track.kalman_filter.predict(state, track.covariance, track.previous_iou)
    proxy.mean = predicted
    expected = 1 - iou_distance([proxy], [detection(4, 0.9)])[0, 0]
    step(4, 0.9)
    assert track.state == TrackState.Tracked
    assert track.previous_iou == pytest.approx(expected)


def test_unconfirmed_match_records_unfused_iou():
    tracker = ByteTrack()
    image = np.zeros((60, 80, 3), dtype=np.uint8)
    tracker.update(np.empty((0, 6)), image)
    tracker.update(np.array([[0, 0, 20, 10, 0.9, 0]]), image)
    track = tracker.active_tracks[0]
    assert not track.is_activated
    tracker.update(np.array([[2, 0, 22, 10, 0.7, 0]]), image)
    assert track.is_activated
    assert track.previous_iou == pytest.approx(18 / 22)
