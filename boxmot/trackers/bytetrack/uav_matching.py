"""UAV-ByteTrack 论文启发的关联与重复检测过滤。"""

import numpy as np

from boxmot.trackers.bytetrack.sa_siou import sa_siou_similarity
from boxmot.utils.matching import iou_distance


def reliability(tracks, frame_id):
    """估算轨迹在当前帧的可靠度。"""
    age = np.asarray([frame_id - t.start_frame + 1 for t in tracks])
    gap = np.asarray([max(1, frame_id - t.frame_id) for t in tracks])
    return np.where(age < 7, 0.95 ** (7 - age), 0.95 ** (gap - 1))


def shape_similarity(tracks, detections, frame_id):
    """按检测与轨迹可靠度缩放宽高一致性。"""
    tw = np.maximum(np.asarray([t.xyxy[2:] - t.xyxy[:2] for t in tracks]), 1e-6)
    dw = np.maximum(np.asarray([d.xyxy[2:] - d.xyxy[:2] for d in detections]), 1e-6)
    diff = ((tw[:, None, :] - dw[None, :, :]) ** 2 / (tw[:, None, :] * dw[None, :, :])).sum(axis=2)
    return np.exp(-diff) * reliability(tracks, frame_id)[:, None] * np.asarray([d.conf for d in detections])[None, :]


def mdrm_cost(tracks, detections, frame_id):
    """组合空间、可靠度、运动与形状，硬门控防止无重叠配对。"""
    if not tracks or not detections:
        return np.empty((len(tracks), len(detections)))
    siou = sa_siou_similarity(
        [track.xyxy for track in tracks], [detection.xyxy for detection in detections]
    )
    det_scores = np.asarray([d.conf for d in detections])
    conf = reliability(tracks, frame_id)[:, None] * det_scores[None, :]
    measurements = np.asarray([d.xywh for d in detections])
    motion = np.empty(siou.shape, dtype=np.float64)
    for i, track in enumerate(tracks):
        dist = track.kalman_filter.gating_distance(track.mean, track.covariance, measurements)
        logits = 9.4877 - np.minimum(dist, 9.4877)
        weights = np.exp(logits - logits.max())
        motion[i] = weights / weights.sum()
    shape = shape_similarity(tracks, detections, frame_id)
    wc, wm, ws = 0.2, 0.4, 0.4
    similarity = (siou + wc * conf * siou + wm * motion + ws * shape) / (1 + wc + wm + ws)
    cost = 1 - similarity
    cost[siou < 0.3] = 1e5
    return cost


def suppress_duplicates(tracks, detections, frame_id):
    """过滤与所有重叠轨迹均高度相似的未匹配检测。"""
    if not tracks or not detections:
        return list(detections), 0
    overlap = 1.0 - iou_distance(tracks, detections) > 0.5
    shape = shape_similarity(tracks, detections, frame_id)
    suppress = overlap.any(axis=0) & np.all(~overlap | (shape > 0.7), axis=0)
    return [d for d, drop in zip(detections, suppress) if not drop], int(suppress.sum())
