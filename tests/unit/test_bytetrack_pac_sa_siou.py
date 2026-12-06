"""核对 SA-SIoU 在 PAC 高分和未确认关联中的接入位置。"""

import numpy as np

from boxmot.trackers.bytetrack import bytetrack as bytetrack_module
from boxmot.trackers.bytetrack.bytetrack import ByteTrack


def test_high_confidence_association_uses_sa_siou(monkeypatch):
    calls = []
    original = bytetrack_module.sa_siou_distance

    def capture(tracks, detections):
        calls.append((len(tracks), len(detections)))
        return original(tracks, detections)

    monkeypatch.setattr(bytetrack_module, "sa_siou_distance", capture)
    tracker = ByteTrack()
    image = np.zeros((60, 80, 3), dtype=np.uint8)
    detection = np.array([[0, 0, 20, 10, 0.95, 0]], dtype=float)

    tracker.update(detection, image)
    calls.clear()
    outputs = tracker.update(detection, image)

    assert (1, 1) in calls
    assert len(outputs) == 1


def test_unconfirmed_association_uses_sa_siou(monkeypatch):
    calls = []
    original = bytetrack_module.sa_siou_distance

    def capture(tracks, detections):
        calls.append((len(tracks), len(detections)))
        return original(tracks, detections)

    monkeypatch.setattr(bytetrack_module, "sa_siou_distance", capture)
    tracker = ByteTrack()
    image = np.zeros((60, 80, 3), dtype=np.uint8)
    detection = np.array([[0, 0, 20, 10, 0.95, 0]], dtype=float)

    tracker.update(np.empty((0, 6)), image)
    tracker.update(detection, image)
    calls.clear()
    outputs = tracker.update(detection, image)

    assert (0, 1) in calls  # 高分轮候选池为空，检测留给未确认轮。
    assert (1, 1) in calls
    assert len(outputs) == 1
