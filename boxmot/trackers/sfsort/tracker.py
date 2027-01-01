# Mikel Broström 🔥 BoxMOT 🧾 Apache-2.0 license
# Full license text: https://github.com/mikel-brostrom/boxmot/blob/master/LICENSES/Apache-2.0.txt
# SFSORT implementation adapted for BoxMOT

from __future__ import annotations

from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from typing import Iterable, Literal

import numpy as np
from typing_extensions import Unpack

from boxmot.trackers.common.association.iou import AssociationFunction
from boxmot.trackers.common.association.matching import fuse_score, linear_assignment
from boxmot.trackers.common.box.base import BoxTracker
from boxmot.trackers.common.constructor import BoxTrackerOptions, validate_runtime_options
from boxmot.trackers.common.geometry.obb import (
    align_obb_measurement,
    normalize_angle,
    smooth_obb_corners,
)
from boxmot.trackers.common.tracking.track import (
    TrackState as CommonTrackState,
)
from boxmot.trackers.common.tracking.track import (
    sync_track_meta,
)
from boxmot.trackers.sfsort.config import SFSORTConfig


class TrackState:
    """Enumeration of possible states of a track."""

    Active = 0
    Lost = 1


@dataclass(eq=False)
class Track:
    """Lightweight track container for SFSORT."""

    bbox: np.ndarray
    last_frame: int
    track_id: int
    conf: float
    cls: int
    det_ind: int
    max_obs: int = 50
    state: int = TrackState.Active
    history_observations: deque = None
    time_since_update: int = 0
    lost_region: Literal["central", "marginal"] | None = None
    _plot_angle: float | None = None
    theta_damping: float = 0.8
    _theta_velocity: float = 0.0

    def __post_init__(self) -> None:
        self.bbox = np.asarray(self.bbox, dtype=np.float32)
        self.conf = float(self.conf)
        self.cls = int(self.cls)
        self.det_ind = int(self.det_ind)
        self.max_obs = max(1, int(self.max_obs))
        self.theta_damping = float(np.clip(self.theta_damping, 0.0, 1.0))
        if self.bbox.shape[0] == 5:
            self.history_observations = deque([self._state_obb_for_plot()], maxlen=self.max_obs)
        else:
            self.history_observations = deque([self.bbox.copy()], maxlen=self.max_obs)
        self.time_since_update = 0
        self._theta_velocity = 0.0
        self._sync_meta(CommonTrackState.TRACKED)

    @property
    def id(self) -> int:
        return self.track_id

    @property
    def xyxy(self) -> np.ndarray:
        """Expose canonical AABB geometry for shared association gates."""
        if len(self.bbox) == 5:
            from boxmot.trackers.common.geometry.obb import xywha_to_xyxy

            return xywha_to_xyxy(self.bbox.reshape(1, 5))[0]
        return self.bbox

    @property
    def xywha(self) -> np.ndarray:
        """Expose native oriented geometry for shared association gates."""
        return self.bbox

    @staticmethod
    def _wrap_angle(angle: float) -> float:
        return float(normalize_angle(angle))

    @classmethod
    def _align_obb_measurement(cls, measurement: np.ndarray, reference: np.ndarray) -> np.ndarray:
        """Align equivalent OBB forms to the current track state."""
        return align_obb_measurement(measurement, reference)

    def _state_obb_for_plot(self) -> np.ndarray:
        """Return current OBB state as corners with state-only angle smoothing."""
        corners, self._plot_angle = smooth_obb_corners(self.bbox, self._plot_angle)
        return corners

    def update(self, box: np.ndarray, frame_id: int, conf: float, cls: int, det_ind: int) -> None:
        """Update a matched track with latest detection."""

        incoming_bbox = np.asarray(box, dtype=np.float32).reshape(-1)
        if self.bbox.shape[0] == 5 and incoming_bbox.shape[0] == 5:
            aligned = self._align_obb_measurement(incoming_bbox, self.bbox)
            prev_theta = float(self.bbox[4])
            theta_delta = self._wrap_angle(float(aligned[4]) - prev_theta)
            self._theta_velocity = (self.theta_damping * self._theta_velocity) + (
                (1.0 - self.theta_damping) * theta_delta
            )
            aligned[4] = self._wrap_angle(prev_theta + self._theta_velocity)
            self.bbox = aligned.astype(np.float32)
        else:
            self.bbox = incoming_bbox

        if self.bbox.shape[0] == 5:
            self.history_observations.append(self._state_obb_for_plot())
        else:
            self.history_observations.append(self.bbox.copy())
        self.state = TrackState.Active
        self.lost_region = None
        self.time_since_update = 0
        self.last_frame = frame_id
        self.conf = float(conf)
        self.cls = int(cls)
        self.det_ind = int(det_ind)
        self._sync_meta(CommonTrackState.TRACKED)

    def mark_lost(self, region: Literal["central", "marginal"]) -> None:
        """Mark the track lost while preserving SFSORT's region distinction."""
        self.state = TrackState.Lost
        self.lost_region = region
        self._sync_meta(CommonTrackState.LOST)

    def _sync_meta(self, state: CommonTrackState) -> None:
        sync_track_meta(self, state)


class SFSORT(BoxTracker):
    """Track AABB or OBB detections with geometric matching and region timeouts.

    Uses observed boxes and OBB angle smoothing without a Kalman filter.
    Frame dimensions define central and marginal regions; image pixels and
    appearance embeddings are unused.
    """

    requires_frame = False
    uses_frame_dimensions_for_association = True

    def __init__(
        self,
        config: SFSORTConfig | None = None,
        **kwargs: Unpack[BoxTrackerOptions],
    ) -> None:
        """Configure confidence stages, density adjustments, and image regions.

        Args:
            config: Immutable algorithm settings. None selects SFSORTConfig defaults.
            **kwargs: Runtime ``per_class``, ``is_obb``, ``class_ids``, ``class_names``,
                ``mask_guidance``, and ``edgetam`` settings.
        """
        config = SFSORTConfig.resolve(config)
        validate_runtime_options(kwargs)
        self.config = config
        det_thresh = float(config.high_th)
        super().__init__(
            det_thresh=det_thresh,
            max_age=config.max_age,
            max_obs=config.max_obs,
            min_hits=config.min_hits,
            iou_threshold=config.iou_threshold,
            asso_func=config.asso_func,
            centroid_max_distance=config.centroid_max_distance,
            **kwargs,
        )

        self.high_th = self.clamp(float(config.high_th), 0.0, 1.0)
        self.match_th_first = self._geometry_cost_threshold(self.clamp(float(config.match_th_first), 0.0, 0.67))
        self.new_track_th = self.clamp(float(config.new_track_th), self.high_th, 1.0)
        self.low_th = self.clamp(float(config.low_th), 0.0, self.high_th)
        self.match_th_second = self._geometry_cost_threshold(self.clamp(float(config.match_th_second), 0.0, 1.0))

        self.dynamic_tuning = bool(config.dynamic_tuning)
        self.cth = self.clamp(float(config.cth), self.low_th, 1.0)
        if self.dynamic_tuning:
            self.high_th_m = self.clamp(float(config.high_th_m), 0.02, 0.1)
            self.new_track_th_m = self.clamp(float(config.new_track_th_m), 0.02, 0.08)
            self.match_th_first_m = self.clamp(float(config.match_th_first_m), 0.02, 0.08)
        else:
            self.high_th_m = float(config.high_th_m)
            self.new_track_th_m = float(config.new_track_th_m)
            self.match_th_first_m = float(config.match_th_first_m)
        self.obb_theta_damping = self.clamp(float(config.obb_theta_damping), 0.0, 1.0)

        self.marginal_timeout = int(self.clamp(float(config.marginal_timeout), 0, 500))
        self.central_timeout = int(self.clamp(float(config.central_timeout), 0, 1000))

        self.frame_width = config.frame_width
        self.frame_height = config.frame_height
        self.horizontal_margin = config.horizontal_margin
        self.vertical_margin = config.vertical_margin

        self.l_margin = 0.0
        self.r_margin = 0.0
        self.t_margin = 0.0
        self.b_margin = 0.0
        self._margins_ready = False
        self._maybe_set_margins(config.frame_width, config.frame_height)
        # Region metadata and centroid association use dimensions; optional
        # temporal guidance also needs the source-image pixels.
        self._requires_frame = self._mask_guidance is not None or not self._margins_ready
        self._requires_frame_dimensions_only = self._requires_frame and self._mask_guidance is None

        self.id_counter = self.id_allocator.next_id
        self.active_tracks: list[Track] = []
        self.lost_tracks: list[Track] = []

    def _track_detections(
        self,
        dets: np.ndarray,
        img: np.ndarray,
        embs: np.ndarray | None = None,
        masks: np.ndarray = None,
    ) -> np.ndarray:
        if not self._margins_ready and hasattr(self, "w") and hasattr(self, "h"):
            self._maybe_set_margins(self.w, self.h)

        self.frame_count += 1

        batch = self._make_detection_batch(dets, copy=False)

        hth, nth, mth = self._dynamic_thresholds(batch.confs)
        high_batch, second_batch = batch.split_by_confidence(
            high_thresh=hth,
            low_thresh=self.low_th,
        )

        next_active_tracks: list[Track] = []

        self._purge_stale_lost_tracks()

        track_pool = self.active_tracks + self.lost_tracks
        recovered_ids: set[int] = set()

        # With no high-confidence detections, every current track must remain
        # eligible for the low-confidence second pass.
        unmatched_tracks = np.arange(len(track_pool), dtype=int)
        if len(high_batch):
            definite_boxes = high_batch.boxes
            definite_scores = high_batch.confs
            definite_classes = high_batch.clss
            definite_det_inds = high_batch.det_inds

            if track_pool:
                cost = self.calculate_cost(
                    track_pool,
                    definite_boxes,
                    is_obb=self.is_obb,
                    association_function=self.asso_func,
                )
                if self.config.fuse_detection_score:
                    cost = fuse_score(cost, definite_scores)
                cost = self._condition_association(cost, track_pool, definite_boxes, threshold=mth)
                # Shape and center cues rank pairs within the radius; their
                # combined cost must not impose a second centroid cutoff.
                cost_limit = None if self._asso_func_base_name == "centroid" else mth
                matches, unmatched_tracks, unmatched_detections = linear_assignment(cost, cost_limit)
                for track_idx, detection_idx in matches:
                    track = track_pool[track_idx]
                    track.update(
                        definite_boxes[detection_idx],
                        self.frame_count,
                        definite_scores[detection_idx],
                        definite_classes[detection_idx],
                        definite_det_inds[detection_idx],
                    )
                    next_active_tracks.append(track)
                    recovered_ids.add(id(track))

                for detection_idx in unmatched_detections:
                    if definite_scores[detection_idx] > nth:
                        next_active_tracks.append(
                            self._new_track(
                                box=definite_boxes[detection_idx],
                                frame_id=self.frame_count,
                                conf=definite_scores[detection_idx],
                                cls=definite_classes[detection_idx],
                                det_ind=definite_det_inds[detection_idx],
                            )
                        )
            else:
                for detection_idx, score in enumerate(definite_scores):
                    if score > nth:
                        next_active_tracks.append(
                            self._new_track(
                                box=definite_boxes[detection_idx],
                                frame_id=self.frame_count,
                                conf=definite_scores[detection_idx],
                                cls=definite_classes[detection_idx],
                                det_ind=definite_det_inds[detection_idx],
                            )
                        )

        unmatched_track_pool = [track_pool[idx] for idx in unmatched_tracks] if len(unmatched_tracks) else []
        next_lost_tracks = unmatched_track_pool.copy()

        if len(second_batch) and len(unmatched_tracks):
            possible_boxes = second_batch.boxes
            possible_scores = second_batch.confs
            possible_classes = second_batch.clss
            possible_det_inds = second_batch.det_inds

            cost = self.calculate_cost(
                unmatched_track_pool,
                possible_boxes,
                iou_only=True,
                is_obb=self.is_obb,
                association_function=self.asso_func,
            )
            cost = self._condition_association(
                cost, unmatched_track_pool, possible_boxes, threshold=self.match_th_second
            )
            matches, unmatched_second_tracks, unmatched_detections = linear_assignment(cost, self.match_th_second)

            for track_idx, detection_idx in matches:
                track = unmatched_track_pool[track_idx]
                track.update(
                    possible_boxes[detection_idx],
                    self.frame_count,
                    possible_scores[detection_idx],
                    possible_classes[detection_idx],
                    possible_det_inds[detection_idx],
                )
                next_active_tracks.append(track)
                recovered_ids.add(id(track))
            next_lost_tracks = [unmatched_track_pool[index] for index in unmatched_second_tracks]

        if not (len(high_batch) or len(second_batch)):
            next_lost_tracks = track_pool.copy()

        self.lost_tracks = [track for track in self.lost_tracks if id(track) not in recovered_ids]
        self._update_lost_tracks(next_lost_tracks)
        self.active_tracks = next_active_tracks.copy()

        return self.format_outputs(next_active_tracks, dtype=np.float32)

    def _dynamic_thresholds(self, scores: np.ndarray) -> tuple[float, float, float]:
        hth = self.high_th
        nth = self.new_track_th
        mth = self.match_th_first
        if self.dynamic_tuning:
            count = len(scores[scores > self.cth])
            if count < 1:
                count = 1
            lnc = np.log10(count)
            hth = self.clamp(hth - (self.high_th_m * lnc), 0.0, 1.0)
            nth = self.clamp(nth + (self.new_track_th_m * lnc), hth, 1.0)
            mth = self.clamp(mth - (self.match_th_first_m * lnc), 0.0, 0.67)
        return hth, nth, self._geometry_cost_threshold(mth)

    def _purge_stale_lost_tracks(self) -> None:
        """Expire lost identities in one stable pass through the pool."""
        self.lost_tracks = [
            track
            for track in self.lost_tracks
            if self.frame_count - track.last_frame
            <= (self.central_timeout if track.lost_region == "central" else self.marginal_timeout)
        ]

    def _update_lost_tracks(self, next_lost_tracks: Iterable[Track]) -> None:
        """Keep existing pool order, appending each newly lost identity once."""
        lost_ids = {id(track) for track in self.lost_tracks}
        for track in next_lost_tracks:
            track.time_since_update = max(0, self.frame_count - track.last_frame)
            if id(track) not in lost_ids:
                self.lost_tracks.append(track)
                lost_ids.add(id(track))
                if track.bbox.shape[0] == 5:
                    u, v = float(track.bbox[0]), float(track.bbox[1])
                else:
                    u = track.bbox[0] + (track.bbox[2] - track.bbox[0]) / 2.0
                    v = track.bbox[1] + (track.bbox[3] - track.bbox[1]) / 2.0
                region = (
                    "central"
                    if (self.l_margin < u < self.r_margin) and (self.t_margin < v < self.b_margin)
                    else "marginal"
                )
                track.mark_lost(region)
            else:
                track._sync_meta(CommonTrackState.LOST)

    def _maybe_set_margins(self, frame_width: int | None, frame_height: int | None) -> None:
        if frame_width is None or frame_height is None:
            return

        self.l_margin = 0.0
        self.r_margin = float(frame_width)
        if self.horizontal_margin is not None:
            self.l_margin = float(self.clamp(self.horizontal_margin, 0, frame_width))
            self.r_margin = float(self.clamp(frame_width - self.horizontal_margin, 0, frame_width))

        self.t_margin = 0.0
        self.b_margin = float(frame_height)
        if self.vertical_margin is not None:
            self.t_margin = float(self.clamp(self.vertical_margin, 0, frame_height))
            self.b_margin = float(self.clamp(frame_height - self.vertical_margin, 0, frame_height))

        self._margins_ready = True
        if self.asso_func_name in {"centroid", "centroid_obb"}:
            self._initialize_frame_dimensions(width=frame_width, height=frame_height)

    def _new_track(self, box: np.ndarray, frame_id: int, conf: float, cls: float, det_ind: int) -> Track:
        track_id = self.id_allocator.alloc()
        self.id_counter = self.id_allocator.next_id
        track = Track(
            bbox=box,
            last_frame=frame_id,
            track_id=track_id,
            conf=float(conf),
            cls=int(cls),
            det_ind=int(det_ind),
            max_obs=self.max_obs,
            theta_damping=self.obb_theta_damping,
        )
        return track

    def reset(self) -> None:
        self._reset_common_state()
        self.id_counter = self.id_allocator.next_id
        self._margins_ready = False
        self._maybe_set_margins(self.frame_width, self.frame_height)

    @staticmethod
    def _format_track(track: Track) -> list[float]:
        bbox = [float(v) for v in track.bbox.tolist()]
        return bbox + [
            float(track.track_id),
            float(track.conf),
            float(track.cls),
            float(track.det_ind),
        ]

    @staticmethod
    def clamp(value: float, min_value: float, max_value: float) -> float:
        return max(min_value, min(value, max_value))

    @staticmethod
    def _obb_center_penalty(active_boxes: np.ndarray, boxes: np.ndarray) -> np.ndarray:
        """Normalize center displacement by each OBB's support along that displacement."""
        active = np.asarray(active_boxes, dtype=np.float64)
        candidates = np.asarray(boxes, dtype=np.float64)
        delta_x = candidates[None, :, 0] - active[:, None, 0]
        delta_y = candidates[None, :, 1] - active[:, None, 1]
        distance = np.hypot(delta_x, delta_y)
        direction_x = np.divide(delta_x, distance, out=np.zeros_like(delta_x), where=distance > 0.0)
        direction_y = np.divide(delta_y, distance, out=np.zeros_like(delta_y), where=distance > 0.0)

        active_cos = np.cos(active[:, 4])[:, None]
        active_sin = np.sin(active[:, 4])[:, None]
        candidate_cos = np.cos(candidates[:, 4])[None, :]
        candidate_sin = np.sin(candidates[:, 4])[None, :]
        active_support = 0.5 * (
            active[:, 2, None] * np.abs(direction_x * active_cos + direction_y * active_sin)
            + active[:, 3, None] * np.abs(-direction_x * active_sin + direction_y * active_cos)
        )
        candidate_support = 0.5 * (
            candidates[None, :, 2] * np.abs(direction_x * candidate_cos + direction_y * candidate_sin)
            + candidates[None, :, 3] * np.abs(-direction_x * candidate_sin + direction_y * candidate_cos)
        )
        outer_support = distance + active_support + candidate_support
        return np.divide(distance, outer_support, out=np.zeros_like(distance), where=outer_support > 0.0)

    @staticmethod
    def calculate_cost(
        tracks: list[Track],
        boxes: np.ndarray,
        iou_only: bool = False,
        is_obb: bool = False,
        association_function: Callable[[np.ndarray, np.ndarray], np.ndarray] | None = None,
    ) -> np.ndarray:
        """Calculate cost from the selected geometry and SFSORT box cues."""
        active_boxes = [track.bbox for track in tracks]
        if len(active_boxes) == 0 or boxes.size == 0:
            return np.empty((len(active_boxes), len(boxes)))

        active_boxes = np.asarray(active_boxes, dtype=np.float32)
        boxes = np.asarray(boxes, dtype=np.float32)

        if is_obb:
            return SFSORT._calculate_cost_obb(
                active_boxes,
                boxes,
                iou_only=iou_only,
                association_function=association_function,
            )
        return SFSORT._calculate_cost_aabb(
            active_boxes,
            boxes,
            iou_only=iou_only,
            association_function=association_function,
        )

    @staticmethod
    def _calculate_cost_obb(
        active_boxes: np.ndarray,
        boxes: np.ndarray,
        iou_only: bool = False,
        association_function: Callable[[np.ndarray, np.ndarray], np.ndarray] | None = None,
    ) -> np.ndarray:
        association_function = association_function or AssociationFunction.iou_batch_obb
        iou = association_function(active_boxes, boxes)
        if iou_only:
            return 1.0 - iou

        box1_width = active_boxes[:, 2]
        box2_width = boxes[:, 2]
        box1_height = active_boxes[:, 3]
        box2_height = boxes[:, 3]
        direct_sw = np.minimum(box1_width[:, None], box2_width) / np.maximum(box1_width[:, None], box2_width)
        direct_sh = np.minimum(box1_height[:, None], box2_height) / np.maximum(box1_height[:, None], box2_height)
        swapped_sw = np.minimum(box1_width[:, None], box2_height) / np.maximum(box1_width[:, None], box2_height)
        swapped_sh = np.minimum(box1_height[:, None], box2_width) / np.maximum(box1_height[:, None], box2_width)
        use_swapped = (swapped_sw + swapped_sh) > (direct_sw + direct_sh)
        sw = np.where(use_swapped, swapped_sw, direct_sw)
        sh = np.where(use_swapped, swapped_sh, direct_sh)

        center_penalty = SFSORT._obb_center_penalty(active_boxes, boxes)
        return 1.0 - ((iou - center_penalty + sh + sw) / 3.0)

    @staticmethod
    def _calculate_cost_aabb(
        active_boxes: np.ndarray,
        boxes: np.ndarray,
        iou_only: bool = False,
        association_function: Callable[[np.ndarray, np.ndarray], np.ndarray] | None = None,
    ) -> np.ndarray:
        eps = 1e-7
        b1_x1, b1_y1, b1_x2, b1_y2 = active_boxes.T
        b2_x1, b2_y1, b2_x2, b2_y2 = boxes.T

        h_intersection = (np.minimum(b1_x2[:, None], b2_x2) - np.maximum(b1_x1[:, None], b2_x1)).clip(0)
        w_intersection = (np.minimum(b1_y2[:, None], b2_y2) - np.maximum(b1_y1[:, None], b2_y1)).clip(0)

        box1_height = b1_x2 - b1_x1
        box2_height = b2_x2 - b2_x1
        box1_width = b1_y2 - b1_y1
        box2_width = b2_y2 - b2_y1

        association_function = association_function or AssociationFunction.iou_batch
        iou = association_function(active_boxes, boxes)

        if iou_only:
            return 1.0 - iou

        centerx1 = (b1_x1 + b1_x2) / 2.0
        centery1 = (b1_y1 + b1_y2) / 2.0
        centerx2 = (b2_x1 + b2_x2) / 2.0
        centery2 = (b2_y1 + b2_y2) / 2.0
        delta_w = np.abs(box2_width - box1_width[:, None])
        sw = w_intersection / np.abs(w_intersection + delta_w + eps)
        delta_h = np.abs(box2_height - box1_height[:, None])
        sh = h_intersection / np.abs(h_intersection + delta_h + eps)

        return SFSORT._combine_cost_terms(
            iou=iou,
            centerx1=centerx1,
            centery1=centery1,
            centerx2=centerx2,
            centery2=centery2,
            active_xyxy=active_boxes,
            boxes_xyxy=boxes,
            sw=sw,
            sh=sh,
        )

    @staticmethod
    def _combine_cost_terms(
        iou: np.ndarray,
        centerx1: np.ndarray,
        centery1: np.ndarray,
        centerx2: np.ndarray,
        centery2: np.ndarray,
        active_xyxy: np.ndarray,
        boxes_xyxy: np.ndarray,
        sw: np.ndarray,
        sh: np.ndarray,
    ) -> np.ndarray:
        eps = 1e-7
        inner_diag = np.abs(centerx1[:, None] - centerx2) + np.abs(centery1[:, None] - centery2)

        xxc1 = np.minimum(active_xyxy[:, 0][:, None], boxes_xyxy[:, 0])
        yyc1 = np.minimum(active_xyxy[:, 1][:, None], boxes_xyxy[:, 1])
        xxc2 = np.maximum(active_xyxy[:, 2][:, None], boxes_xyxy[:, 2])
        yyc2 = np.maximum(active_xyxy[:, 3][:, None], boxes_xyxy[:, 3])
        outer_diag = np.abs(xxc2 - xxc1) + np.abs(yyc2 - yyc1)
        outer_diag = np.maximum(outer_diag, eps)

        diou = iou - (inner_diag / outer_diag)
        bbsi = diou + sh + sw
        return 1.0 - (bbsi / 3.0)
