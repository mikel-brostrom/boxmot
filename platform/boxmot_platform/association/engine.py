"""Bounded, restartable ground-plane association without tracker state transfer.

The engine accepts ordered metadata, not images. It keeps local identities
intact and only publishes a cross-camera identity after repeated unambiguous
matches. Published interval identities stay intact; independently numbered
tracks can adopt a common identity prospectively after repeated mutual proof.
"""

from __future__ import annotations

import copy
import json
import math
import uuid
from collections import Counter
from dataclasses import dataclass
from typing import Any

import numpy as np

from boxmot_platform.association.limits import MAX_EMBEDDING_DIMENSIONS
from boxmot_platform.association.matching import MAX_COMPONENT_VERTICES, candidate_components, joint_assignment
from boxmot_platform.association.motion import (
    initialize_motion,
    innovation_distance,
    predict_motion,
    update_motion,
)
from boxmot_platform.calibration.geometry import project_ground_points

DEFAULTS: dict[str, float | int] = {
    "max_distance_m": 0.75,
    "max_speed_m_s": 3.0,
    "max_time_skew_s": 0.5,
    "max_timing_uncertainty_s": 0.25,
    "confirmation_observations": 3,
    "new_identity_delay_s": 1.0,
    "ambiguity_margin_m": 0.25,
    "max_cosine_distance": 0.3,
    "local_ttl_s": 10.0,
    "max_tracks": 2000,
    "max_handoff_s": 2.0,
    "position_noise_m": 0.15,
    "acceleration_noise_m_s2": 1.0,
    "max_position_std_m": 1.0,
    "mahalanobis_limit": 9.21,
    "handoff_min_speed_m_s": 0.2,
}


def _key(*parts: Any) -> str:
    """Encode collision-free local identifiers as JSON object keys."""
    return json.dumps(parts, separators=(",", ":"), ensure_ascii=True)


def _finite(value: Any) -> bool:
    return type(value) in (float, int) and math.isfinite(value)


def _embedding(track: dict[str, Any]) -> tuple[list[float] | None, str | None]:
    """Retain a normalized, bounded descriptor only with an explicit model ID."""
    values, model = track.get("embedding"), track.get("embedding_model")
    if values is None:
        return None, None
    if (
        not isinstance(values, list)
        or not 1 <= len(values) <= MAX_EMBEDDING_DIMENSIONS
        or not isinstance(model, str)
        or not 1 <= len(model) <= 256
        or not all(_finite(value) for value in values)
    ):
        raise ValueError("An embedding requires finite values and a bounded model identifier.")
    vector = np.asarray(values, dtype=np.float64)
    norm = float(np.linalg.norm(vector))
    if not math.isfinite(norm) or norm < 1e-12:
        raise ValueError("An embedding must have nonzero finite length.")
    return (vector / norm).tolist(), model


@dataclass(frozen=True)
class _OverlapMatches:
    """Immutable pair choices from complete, near-time camera observations."""

    peers: dict[str, tuple[str, ...]]
    ambiguous: frozenset[str]
    current: frozenset[str]


class AssociationEngine:
    """Associate person tracks while persisting all decisions in JSON state."""

    def __init__(self, config: dict[str, Any] | None = None) -> None:
        supplied = config or {}
        unknown = set(supplied) - set(DEFAULTS)
        if unknown:
            raise ValueError(f"Unknown association parameters: {', '.join(sorted(unknown))}.")
        self.config = {**DEFAULTS, **supplied}
        for name, value in self.config.items():
            allow_zero = name in {"max_timing_uncertainty_s", "new_identity_delay_s"}
            if not _finite(value) or value < 0 or (value == 0 and not allow_zero):
                raise ValueError(f"{name} must be finite and {'nonnegative' if allow_zero else 'positive'}.")
        for name in ("confirmation_observations", "max_tracks"):
            if type(self.config[name]) is not int:
                raise ValueError(f"{name} must be an integer.")
        if not 2 <= self.config["confirmation_observations"] <= 100:
            raise ValueError("confirmation_observations must be between 2 and 100.")
        if not 1 <= self.config["max_tracks"] <= 100000:
            raise ValueError("max_tracks must be between 1 and 100000.")
        if self.config["max_cosine_distance"] > 2:
            raise ValueError("max_cosine_distance must not exceed 2.")
        if self.config["max_position_std_m"] < self.config["position_noise_m"]:
            raise ValueError("max_position_std_m must be at least position_noise_m.")
        if self.config["handoff_min_speed_m_s"] > self.config["max_speed_m_s"]:
            raise ValueError("handoff_min_speed_m_s must not exceed max_speed_m_s.")
        if self.config["local_ttl_s"] <= max(self.config["new_identity_delay_s"], self.config["max_time_skew_s"]):
            raise ValueError("local_ttl_s must exceed the identity delay and time skew.")

    def process(
        self,
        state: dict[str, Any],
        observations: list[dict[str, Any]],
        calibration: dict[str, Any],
    ) -> tuple[dict[str, Any], list[dict[str, Any]], dict[str, int]]:
        """Return a new state, assignment updates and per-call diagnostic counts.

        The caller commits these results and queue acknowledgements together.
        Input objects are never mutated. An activation epoch is distinct from a
        calibration version, so rolling back to an older version starts a new
        association interval instead of resurrecting old decisions.
        """
        group, version = calibration["group_id"], calibration["version_id"]
        epoch = calibration.get("epoch", version)
        metrics: Counter[str] = Counter()
        if (
            state.get("format") != 2
            or state.get("group_id") != group
            or state.get("calibration_version") != version
            or state.get("calibration_epoch") != epoch
        ):
            metrics["state_resets"] += bool(state)
            result: dict[str, Any] = {
                "format": 2,
                "group_id": group,
                "calibration_version": version,
                "calibration_epoch": epoch,
                "watermark": 0.0,
                "locals": {},
                "streams": {},
                "world_motion": {},
            }
        else:
            result = copy.deepcopy(state)
        if not calibration.get("report", {}).get("accepted"):
            raise ValueError("Association requires an accepted calibration group.")
        cameras = {camera["camera_id"]: camera for camera in calibration["document"]["cameras"]}
        reports = {report["camera_id"]: report for report in calibration["report"]["cameras"]}
        # Only the durable store supplies these trusted records. They preserve
        # published identities when an inactive local was evicted from state.
        prior_assignments = {
            _key(item["camera_id"], item["session_id"], item["generation"], item["track_id"]): item
            for item in calibration.get("prior_assignments", [])
            if item.get("group_id") == group and item.get("calibration_epoch") == epoch
        }
        assignments: dict[str, dict[str, Any]] = {}
        singleton_closures: dict[str, dict[str, Any]] = {}
        frames = []
        for frame in observations:
            if self._valid_frame(frame) and frame["camera_id"] in cameras:
                frames.append(frame)
            else:
                metrics["invalid_frames"] += 1
        for frame in sorted(frames, key=lambda item: (item["observed_at"], item["camera_id"], item["sequence"])):
            now = float(frame["observed_at"])
            if frame["timing_uncertainty_s"] > self.config["max_timing_uncertainty_s"]:
                metrics["uncertain_frames"] += 1
                continue
            if now < result["watermark"] - self.config["max_time_skew_s"]:
                metrics["late_frames"] += 1
                continue
            stream_key = _key(frame["camera_id"], frame["session_id"], frame["generation"])
            previous = result["streams"].get(stream_key)
            if previous and (frame["sequence"] <= previous["sequence"] or now <= previous["observed_at"]):
                metrics["duplicate_or_reordered_frames"] += 1
                continue
            result["watermark"] = max(now, result["watermark"])
            self._prune(result, metrics)
            result["streams"][stream_key] = {"sequence": frame["sequence"], "observed_at": now}
            camera = cameras[frame["camera_id"]]
            report = reports.get(frame["camera_id"], {})
            if (frame["width"], frame["height"]) != (camera["capture"]["width"], camera["capture"]["height"]):
                metrics["resolution_mismatch_frames"] += 1
                continue
            seen = set()
            projected_tracks = [
                track
                for track in frame["tracks"]
                if self._valid_box(track)
                and type(track.get("class_id")) is int
                and track["class_id"] == 0
                and track.get("geometry_mode") == "aabb"
            ]
            try:
                positions = project_ground_points(
                    camera,
                    report,
                    [
                        [(track["geometry"][0] + track["geometry"][2]) / 2, track["geometry"][3]]
                        for track in projected_tracks
                    ],
                    width=frame["width"],
                    height=frame["height"],
                )
            except (ValueError, KeyError, TypeError):
                metrics["projection_failed_frames"] += 1
                continue
            projections = {id(track): position for track, position in zip(projected_tracks, positions)}
            published_locals: dict[tuple[str, str], dict[str, dict[str, Any]]] = {}
            for key, local in result["locals"].items():
                if local["global_id"] is not None:
                    published_locals.setdefault((local["camera_id"], local["global_id"]), {})[key] = local
            # Update the complete camera frame before deciding which published
            # intervals contradict independent views. Closing one local while
            # its peer still has the previous frame would make swapped IDs
            # depend on box iteration order.
            tracks = sorted(
                frame["tracks"],
                key=lambda track: (
                    not bool(
                        result["locals"]
                        .get(
                            _key(frame["camera_id"], frame["session_id"], frame["generation"], track.get("track_id")),
                            {},
                        )
                        .get("global_id")
                    )
                    if isinstance(track, dict)
                    else True
                ),
            )
            updated_locals: dict[str, dict[str, Any]] = {}
            previous_endpoints: dict[str, dict[str, Any] | None] = {}
            for track in tracks:
                local_key = (
                    _key(frame["camera_id"], frame["session_id"], frame["generation"], track.get("track_id"))
                    if isinstance(track, dict)
                    else ""
                )
                if local_key in seen:
                    metrics["invalid_tracks"] += 1
                    continue
                seen.add(local_key)
                prior = prior_assignments.get(local_key)
                published = result["locals"].get(local_key, prior or {}).get("global_id")
                if published is not None and any(
                    key != local_key and abs(other["last_seen"] - now) <= self.config["max_time_skew_s"]
                    for key, other in published_locals.get((frame["camera_id"], published), {}).items()
                ):
                    # A temporarily lost local can return after another local
                    # has taken over its identity. Keep the original history,
                    # but do not extend a now-conflicting assignment interval.
                    metrics["identity_conflict_tracks"] += 1
                    continue
                previous_local = result["locals"].get(local_key)
                endpoint = (
                    {name: previous_local[name] for name in ("global_id", "last_seen", "last_timestamp_s")}
                    if previous_local is not None
                    else None
                )
                local = self._update_local(result, frame, track, projections.get(id(track)), local_key, metrics)
                if local is None:
                    continue
                previous_endpoints[local_key] = endpoint
                if local["global_id"] is None and prior is not None and not local.get("identity_suspended"):
                    if prior.get("ended_timestamp_s") is not None:
                        local.update(identity_suspended=True, suspended_after_timestamp_s=prior["ended_timestamp_s"])
                    else:
                        for name in (
                            "global_id",
                            "first_seen",
                            "first_timestamp_s",
                            "confirmed_at",
                            "confirmed_timestamp_s",
                        ):
                            local[name] = prior[name]
                updated_locals[local_key] = local
                if local["global_id"] is not None:
                    published_locals.setdefault((local["camera_id"], local["global_id"]), {})[local_key] = local
            overlap = self._joint_overlap(result, frame, updated_locals, metrics)
            contradicted = self._contradicted_locals(result, updated_locals, overlap)
            for closed in self._rebind_singletons(
                result, updated_locals, previous_endpoints, set(contradicted), overlap
            ):
                closed_key = _key(closed["camera_id"], closed["session_id"], closed["generation"], closed["track_id"])
                singleton_closures[_key(closed_key, closed["confirmed_timestamp_s"])] = closed
            for local_key in contradicted:
                local = updated_locals[local_key]
                if local["global_id"] is not None:
                    closed = self._close_interval(result, local)
                    assignments[_key(local_key, closed["confirmed_timestamp_s"])] = closed
                    published_locals.get((local["camera_id"], closed["global_id"]), {}).pop(local_key, None)
                    metrics["identity_suspended_tracks"] += 1
            for local_key, local in updated_locals.items():
                if local["global_id"] is None:
                    self._associate(result, local_key, local, overlap, metrics)
                if local["global_id"] is not None:
                    self._update_world_motion(result, local, metrics)
                    assignments[_key(local_key, local["confirmed_timestamp_s"])] = self._assignment(result, local)
                    published_locals.setdefault((local["camera_id"], local["global_id"]), {})[local_key] = local
            metrics["frames"] += 1
        self._prune(result, metrics)
        metrics["active_locals"] = len(result["locals"])
        metrics["pending_locals"] = sum(local["global_id"] is None for local in result["locals"].values())
        metrics["active_world_tracks"] = len(result["world_motion"])
        metrics["singleton_rebound_tracks"] = len(singleton_closures)
        # A previous frame in this transaction may already have emitted the old
        # open interval. Its explicit closure must win without changing its ID.
        assignments.update(singleton_closures)
        return result, list(assignments.values()), dict(metrics)

    @staticmethod
    def _valid_frame(frame: Any) -> bool:
        """Validate the compact public input contract before ordering frames."""
        return bool(
            isinstance(frame, dict)
            and isinstance(frame.get("camera_id"), str)
            and 1 <= len(frame["camera_id"]) <= 64
            and isinstance(frame.get("session_id"), str)
            and 1 <= len(frame["session_id"]) <= 256
            and type(frame.get("generation")) is int
            and frame["generation"] >= 0
            and type(frame.get("sequence")) is int
            and frame["sequence"] >= 0
            and _finite(frame.get("observed_at"))
            and frame["observed_at"] > 0
            and _finite(frame.get("timestamp_s"))
            and frame["timestamp_s"] >= 0
            and _finite(frame.get("timing_uncertainty_s"))
            and frame["timing_uncertainty_s"] >= 0
            and frame.get("clock_source") == "decoder_receipt"
            and type(frame.get("width")) is int
            and 2 <= frame["width"] <= 16384
            and type(frame.get("height")) is int
            and 2 <= frame["height"] <= 16384
            and isinstance(frame.get("tracks"), list)
            and len(frame["tracks"]) <= 10000
        )

    def _update_local(
        self,
        state: dict[str, Any],
        frame: dict[str, Any],
        track: Any,
        position: tuple[float, float] | None,
        key: str,
        metrics: Counter[str],
    ) -> dict[str, Any] | None:
        """Project a person's foot point and update bounded local motion state."""
        if not isinstance(track, dict) or type(track.get("track_id")) is not int or track["track_id"] < 0:
            metrics["invalid_tracks"] += 1
            return None
        if type(track.get("class_id")) is not int or track["class_id"] != 0 or track.get("geometry_mode") != "aabb":
            metrics["unsupported_tracks"] += 1
            return None
        if not self._valid_box(track):
            metrics["invalid_tracks"] += 1
            return None
        try:
            embedding, model = _embedding(track)
        except (ValueError, KeyError, TypeError):
            metrics["invalid_tracks"] += 1
            return None
        if position is None:
            metrics["outside_region_tracks"] += 1
            return None
        local = state["locals"].get(key)
        now = float(frame["observed_at"])
        if local is None:
            if len(state["locals"]) >= self.config["max_tracks"]:
                metrics["capacity_dropped_tracks"] += 1
                return None
            local = {
                "camera_id": frame["camera_id"],
                "session_id": frame["session_id"],
                "generation": frame["generation"],
                "track_id": track["track_id"],
                "first_seen": now,
                "first_timestamp_s": frame["timestamp_s"],
                "last_seen": now,
                "last_timestamp_s": frame["timestamp_s"],
                "position": list(position),
                "motion": self._initialize_motion(position, now, frame["timing_uncertainty_s"]),
                "samples": 0,
                "global_id": None,
                "candidate_id": None,
                "candidate_count": 0,
                "candidate_reference": None,
                "candidate_reference_time": None,
                "class_id": 0,
            }
            state["locals"][key] = local
        elif local["samples"]:
            elapsed = now - local["last_seen"]
            if elapsed <= 0:
                metrics["duplicate_or_reordered_tracks"] += 1
                return None
            dx, dy = position[0] - local["position"][0], position[1] - local["position"][1]
            if math.hypot(dx, dy) > self.config["max_distance_m"] + self.config["max_speed_m_s"] * elapsed:
                metrics["motion_rejected_tracks"] += 1
                return None
            prediction = self._predict_motion(local["motion"], now, measurement_available=True)
            local["motion"] = (
                self._correct_motion(local["motion"], prediction, position, now, frame["timing_uncertainty_s"])
                if prediction is not None
                else self._initialize_motion(position, now, frame["timing_uncertainty_s"])
            )
        local.update(
            {
                "last_seen": now,
                "last_timestamp_s": frame["timestamp_s"],
                "position": list(position),
                "sequence": frame["sequence"],
                "uncertainty": frame["timing_uncertainty_s"],
                "samples": local["samples"] + 1,
            }
        )
        # A previous person's descriptor must not stand in for an observation
        # whose encoder output is missing after an occlusion or local ID switch.
        local.update({"embedding": embedding, "embedding_model": model})
        return local

    @staticmethod
    def _valid_box(track: Any) -> bool:
        """Reject malformed coordinates before batch projection affects peers."""
        if not isinstance(track, dict):
            return False
        box = track.get("geometry")
        return bool(
            isinstance(box, list)
            and len(box) == 4
            and all(_finite(value) and abs(value) <= 1e8 for value in box)
            and box[0] < box[2]
            and box[1] < box[3]
            and _finite(track.get("confidence"))
            and 0 <= track["confidence"] <= 1
        )

    def _motion_comparison(
        self, local: dict[str, Any], other: dict[str, Any], motion: dict[str, Any]
    ) -> tuple[float, float, bool] | None:
        """Compare independent positions forward, retaining all physical gates."""
        elapsed = local["last_seen"] - other["last_seen"]
        if elapsed < -self.config["max_time_skew_s"] or elapsed > self.config["max_handoff_s"]:
            return None
        # A separate queue batch can put an accepted target slightly behind a
        # reference or another fused camera. Predict both forward, never rewind.
        compared_at = max(local["last_seen"], other["last_seen"], motion["observed_at"])
        lead = compared_at - local["last_seen"]
        if lead > self.config["max_time_skew_s"]:
            return None
        prediction = self._predict_motion(motion, compared_at)
        if prediction is None:
            return None
        uncertainty = local["uncertainty"] + other["uncertainty"]
        if lead > 0:
            target = self._predict_motion(local["motion"], compared_at)
            if target is None:
                return None
            distance, mahalanobis = innovation_distance(
                prediction, target[0][:2], position_noise_m=0, position_covariance=target[1][:2, :2]
            )
        else:
            distance, mahalanobis = innovation_distance(
                prediction, local["position"], position_noise_m=self._measurement_noise(uncertainty)
            )
        raw_distance = math.dist(local["position"], other["position"])
        compatible = (
            raw_distance <= self.config["max_distance_m"] + self.config["max_speed_m_s"] * (abs(elapsed) + uncertainty)
            and distance <= self.config["max_distance_m"] + self.config["max_speed_m_s"] * uncertainty
            and mahalanobis <= self.config["mahalanobis_limit"]
        )
        return distance, mahalanobis, compatible

    def _joint_overlap(
        self,
        state: dict[str, Any],
        frame: dict[str, Any],
        updated: dict[str, dict[str, Any]],
        metrics: Counter[str],
    ) -> _OverlapMatches:
        """Match whole current camera views before any global ownership changes.

        Consumption cursors identify the exact latest frame, including empty or
        rejected frames. A track absent from that frame cannot masquerade as a
        current detection. Independent motion brings near-time observations to
        a common forward time; neither a fused identity nor its UUID is a cost.
        """
        latest: dict[str, tuple[tuple[float, int, str], str]] = {}
        for stream_key, cursor in state["streams"].items():
            camera, session, generation = json.loads(stream_key)
            order = (cursor["observed_at"], generation, session)
            if camera not in latest or order > latest[camera][0]:
                latest[camera] = (order, stream_key)
        views: dict[str, dict[str, dict[str, Any]]] = {}
        for key, local in state["locals"].items():
            camera = local["camera_id"]
            stream_key = _key(camera, local["session_id"], local["generation"])
            cursor = state["streams"].get(stream_key)
            if (
                camera not in latest
                or latest[camera][1] != stream_key
                or cursor["sequence"] != local["sequence"]
                or cursor["observed_at"] != local["last_seen"]
                or abs(local["last_seen"] - frame["observed_at"]) > self.config["max_time_skew_s"]
            ):
                continue
            views.setdefault(camera, {})[key] = local
        peers: dict[str, list[str]] = {}
        current_rows = updated.keys() & views.get(frame["camera_id"], {}).keys()
        # A late observation from a superseded camera session is not the
        # current source view either. It cannot create an overlap identity or
        # silently fall back to a new identity or stale-source handoff.
        ambiguous: set[str] = updated.keys() - current_rows
        rows = sorted(current_rows)
        for camera, view in sorted(views.items()):
            if camera == frame["camera_id"] or not rows:
                continue
            columns = sorted(view)
            if len(rows) * len(columns) > 65536:
                metrics["joint_oversized_components"] += 1
                ambiguous.update(rows)
                ambiguous.update(columns)
                continue
            costs = np.zeros((len(rows), len(columns)), dtype=np.float64)
            allowed = np.zeros_like(costs, dtype=bool)
            for row, key in enumerate(rows):
                local = updated[key]
                for column, other_key in enumerate(columns):
                    other = view[other_key]
                    raw_bound = self.config["max_distance_m"] + self.config["max_speed_m_s"] * (
                        abs(local["last_seen"] - other["last_seen"]) + local["uncertainty"] + other["uncertainty"]
                    )
                    if math.dist(local["position"], other["position"]) > raw_bound:
                        continue
                    if local.get("embedding") is not None and other.get("embedding") is not None:
                        appearance = self._appearance_match(local, other)
                        if appearance is not True:
                            metrics["joint_appearance_rejected_pairs"] += 1
                            metric = (
                                "incompatible_embeddings" if appearance is None else "appearance_rejected_candidates"
                            )
                            metrics[metric] += 1
                            continue
                    allowed[row, column] = True
            # Bound expensive motion comparisons before computing every dense
            # pair. Cheap gates form a conservative superset of the final graph;
            # overflowing a component is an abstention, never a greedy match.
            for component_rows, component_columns in candidate_components(allowed):
                if len(component_rows) + len(component_columns) > MAX_COMPONENT_VERTICES:
                    metrics["joint_oversized_components"] += 1
                    ambiguous.update(rows[index] for index in component_rows)
                    ambiguous.update(columns[index] for index in component_columns)
                    allowed[np.ix_(component_rows, component_columns)] = False
                    continue
                for row in component_rows:
                    local = updated[rows[row]]
                    for column in component_columns:
                        if not allowed[row, column]:
                            continue
                        other = view[columns[column]]
                        forward = self._motion_comparison(local, other, other["motion"])
                        reverse = self._motion_comparison(other, local, local["motion"])
                        if forward is None or reverse is None or not forward[2] or not reverse[2]:
                            metrics["joint_motion_rejected_pairs"] += 1
                            allowed[row, column] = False
                            continue
                        costs[row, column] = (forward[0] + reverse[0]) / 2
            solution = joint_assignment(
                costs,
                allowed=allowed,
                row_keys=rows,
                column_keys=columns,
                # Preserve the configured distance for an isolated pair: its
                # alternative is to leave both endpoints unmatched. Competing
                # whole assignments must still clear the ambiguity margin.
                unmatched_cost=(self.config["max_distance_m"] + self.config["ambiguity_margin_m"]) / 2,
                ambiguity_margin=self.config["ambiguity_margin_m"],
            )
            metrics["joint_matched_pairs"] += len(solution.pairs)
            metrics["joint_ambiguous_pairs"] += len(solution.ambiguous_pairs)
            metrics["joint_oversized_components"] += solution.oversized_components
            for row, column in solution.pairs:
                peers.setdefault(rows[row], []).append(columns[column])
                peers.setdefault(columns[column], []).append(rows[row])
            for row, column in solution.ambiguous_pairs:
                ambiguous.add(rows[row])
                ambiguous.add(columns[column])
                # Unselected competitors must not invent a separate identity
                # while the assignment cannot distinguish them from this pair.
                ambiguous.update(rows[index] for index in solution.unmatched_rows if allowed[index, column])
                ambiguous.update(columns[index] for index in solution.unmatched_columns if allowed[row, index])
            if solution.oversized_components:
                # Preserve the bounded solver's abstention through callers;
                # capacity overflow must never silently become a greedy link.
                ambiguous.update(rows[index] for index in solution.unmatched_rows if allowed[index].any())
                ambiguous.update(columns[index] for index in solution.unmatched_columns if allowed[:, index].any())
        identity_rows: dict[str, set[str]] = {}
        for key, selected in peers.items():
            identities = {state["locals"][other]["global_id"] for other in selected}
            identities.discard(None)
            if len(identities) > 1:
                ambiguous.add(key)
            if key in updated:
                for identity in identities:
                    identity_rows.setdefault(identity, set()).add(key)
        # Pairwise assignments can independently select two foreign views of
        # one identity for different incoming boxes. Resolve this conflict
        # before any row claims ownership; iteration order is not evidence.
        for claimants in identity_rows.values():
            if len(claimants) > 1:
                ambiguous.update(claimants)
                for key in claimants:
                    ambiguous.update(peers[key])
        return _OverlapMatches(
            {key: tuple(sorted(selected)) for key, selected in peers.items()},
            frozenset(ambiguous),
            frozenset(key for view in views.values() for key in view),
        )

    def _contradicted_locals(
        self, state: dict[str, Any], updated: dict[str, dict[str, Any]], overlap: _OverlapMatches
    ) -> list[str]:
        """Decide all closures before changing the frame's identity assignments.

        An occupied alternative normally blocks recovery. The narrow exception
        is a reciprocal pair whose two owners are both contradicted in this
        frame, with established world motion supporting both proposed swaps.
        This breaks a local-ID permutation deadlock without allowing a single
        conflicting box to evict a valid owner or rewriting published history.
        """
        alternatives = {
            key: target
            for key, local in updated.items()
            if local["global_id"] is not None
            and (target := self._identity_alternative(state, key, local, overlap)) is not None
        }
        contradicted = set()
        for key, target in alternatives.items():
            local = updated[key]
            owners = [
                other_key
                for other_key, other in state["locals"].items()
                if other["global_id"] == target
                and other["camera_id"] == local["camera_id"]
                and abs(other["last_seen"] - local["last_seen"]) <= self.config["max_time_skew_s"]
            ]
            if not owners:
                contradicted.add(key)
                continue
            if len(owners) != 1 or owners[0] not in updated:
                continue
            peer_key = owners[0]
            peer = updated[peer_key]
            if alternatives.get(peer_key) != local["global_id"]:
                continue
            if self._world_supports_swap(state, local, peer) and self._world_supports_swap(state, peer, local):
                contradicted.update((key, peer_key))
        return sorted(contradicted)

    def _world_supports_swap(
        self, state: dict[str, Any], local: dict[str, Any], peer: dict[str, Any]
    ) -> bool:
        """Require motion continuity to distinguish which camera swapped IDs.

        The independent contradiction is established separately. Shared motion
        is an additional conservative gate, never sole evidence for identity.
        Both positions must reject their current motion and fit the other's;
        a contaminated, stale or uncertain world fit cannot authorize a swap.
        """
        own = state["world_motion"].get(local["global_id"])
        alternative = state["world_motion"].get(peer["global_id"])
        if any(
            motion is None or motion["observations"] < self.config["confirmation_observations"]
            for motion in (own, alternative)
        ):
            return False
        current = self._motion_comparison(local, local, own)
        proposed = self._motion_comparison(local, local, alternative)
        return bool(
            current is not None
            and proposed is not None
            and not current[2]
            and proposed[2]
            and current[0] - proposed[0] >= self.config["ambiguity_margin_m"]
        )

    def _identity_alternative(
        self, state: dict[str, Any], key: str, local: dict[str, Any], overlap: _OverlapMatches
    ) -> str | None:
        """Find independent opposing evidence without changing identity ownership.

        The shared filter may already contain the suspect local's observations.
        Use fresh foreign-camera fits to corroborate or contradict its identity;
        closeness to another person alone never closes a published interval.
        """
        own, alternatives = [], {}
        for other_key, other in state["locals"].items():
            identity = other["global_id"]
            if (
                identity is None
                or other_key not in overlap.current
                or other["camera_id"] == local["camera_id"]
                or abs(other["last_seen"] - local["last_seen"]) > self.config["max_time_skew_s"]
            ):
                continue
            comparison = self._motion_comparison(local, other, other["motion"])
            if comparison is None:
                continue
            distance, _, compatible = comparison
            appearance = self._appearance_match(local, other)
            if identity == local["global_id"]:
                if compatible and appearance is not False:
                    # Missing or incompatible encoders are not evidence of an
                    # identity switch. Only comparable appearance (or a fully
                    # geometry-only pair) can corroborate an interval's tail.
                    comparable = appearance is True or (
                        local.get("embedding") is None and other.get("embedding") is None
                    )
                    if (
                        comparable
                        and key not in overlap.ambiguous
                        and other_key not in overlap.ambiguous
                        and other_key in overlap.peers.get(key, ())
                    ):
                        local["corroborated_at"] = local["last_seen"]
                        local["corroborated_timestamp_s"] = local["last_timestamp_s"]
                    return None
                own.append((distance, compatible, appearance))
            elif compatible and key not in overlap.ambiguous and other_key in overlap.peers.get(key, ()):
                if local.get("embedding") is not None and other.get("embedding") is not None:
                    if appearance is not True:
                        continue
                previous = alternatives.get(identity)
                if previous is None or distance < previous[0]:
                    alternatives[identity] = (distance, appearance)
        ordered = sorted(alternatives.items(), key=lambda item: (item[1][0], item[0]))
        if not own or not ordered:
            return None
        best_distance, best_appearance = ordered[0][1]
        # When geometry cannot distinguish crossing people, require positive
        # appearance evidence for the alternative before using appearance to
        # contradict the old identity. No model mismatch or missing descriptor
        # can supply this proof, and a single observation still cannot rebind.
        if any(compatible and best_appearance is not True for _, compatible, _ in own):
            return None
        own_distance = min(
            math.inf if appearance is False and best_appearance is True else distance
            for distance, _, appearance in own
        )
        if (
            (len(ordered) == 1 or ordered[1][1][0] - best_distance >= self.config["ambiguity_margin_m"])
            and own_distance - best_distance >= self.config["ambiguity_margin_m"]
        ):
            return ordered[0][0]
        return None

    def _appearance_match(self, local: dict[str, Any], other: dict[str, Any]) -> bool | None:
        """Compare current descriptors; missing or incompatible models are unknown."""
        first, second = local.get("embedding"), other.get("embedding")
        if (
            first is None
            or second is None
            or local["embedding_model"] != other["embedding_model"]
            or len(first) != len(second)
        ):
            return None
        return 1 - float(np.dot(first, second)) <= self.config["max_cosine_distance"]

    def _singleton_neighbor(self, state: dict[str, Any], key: str, overlap: _OverlapMatches) -> str | None:
        """Find the joint assignment's exclusive, appearance-compatible owner."""
        local = state["locals"][key]
        if local["global_id"] is None or key in overlap.ambiguous:
            return None
        fresh = {
            other_key: other
            for other_key, other in state["locals"].items()
            if other["global_id"] is not None
            and abs(other["last_seen"] - local["last_seen"]) <= self.config["max_time_skew_s"]
        }
        owners: dict[str, list[str]] = {}
        for other_key, other in fresh.items():
            owners.setdefault(other["global_id"], []).append(other_key)
        if len(owners.get(local["global_id"], [])) != 1:
            return None
        candidates: dict[str, tuple[float, str]] = {}
        for other_key, other in fresh.items():
            if (
                other_key not in overlap.peers.get(key, ())
                or other["camera_id"] == local["camera_id"]
                or other["global_id"] == local["global_id"]
            ):
                continue
            distance = math.dist(local["position"], other["position"])
            if distance > self.config["max_distance_m"] or self._appearance_match(local, other) is not True:
                continue
            comparison = self._motion_comparison(local, other, other["motion"])
            if comparison is None or not comparison[2]:
                continue
            previous = candidates.get(other["global_id"])
            if previous is None or distance < previous[0]:
                candidates[other["global_id"]] = (distance, other_key)
        ranked = sorted(candidates.items(), key=lambda item: (item[1][0], item[0]))
        if len(ranked) != 1:
            return None
        identity, (_, other_key) = ranked[0]
        if len(owners[identity]) != 1:
            return None
        return other_key

    def _rebind_singletons(
        self,
        state: dict[str, Any],
        updated: dict[str, dict[str, Any]],
        previous_endpoints: dict[str, dict[str, Any] | None],
        contradicted: set[str],
        overlap: _OverlapMatches,
    ) -> list[dict[str, Any]]:
        """Reconcile independently born IDs prospectively, retaining earlier evidence.

        Both identities must have one fresh owner, in different cameras, and
        prefer each other unambiguously. Positive comparable appearance and a
        direct distance bound are required in addition to independent motion.
        Repeated observations from both cameras must span the identity delay.
        Only the higher UUID's future local interval changes; no old global ID
        or historical assignment is renamed.
        """
        closures = []
        for key in sorted(updated):
            local = updated[key]
            peer_key = self._singleton_neighbor(state, key, overlap) if key not in contradicted else None
            peer = state["locals"].get(peer_key)
            if (
                peer is None
                or peer_key in contradicted
                or self._singleton_neighbor(state, peer_key, overlap) != key
                or not local["global_id"] > peer["global_id"]
            ):
                local.pop("singleton_candidate", None)
                continue
            previous = previous_endpoints.get(key)
            if previous is None or previous["global_id"] != local["global_id"]:
                local.pop("singleton_candidate", None)
                continue
            target = _key(peer_key, peer["global_id"])
            evidence = local.get("singleton_candidate")
            if (
                evidence is None
                or evidence["target"] != target
                or local["last_seen"] - evidence["local_time"] > self.config["max_handoff_s"]
            ):
                evidence = {
                    "target": target,
                    "first_seen": local["last_seen"],
                    "first_peer_time": peer["last_seen"],
                    "count": 0,
                    "local_time": float("-inf"),
                    "peer_time": float("-inf"),
                }
            if local["last_seen"] > evidence["local_time"] and peer["last_seen"] > evidence["peer_time"]:
                evidence.update(count=evidence["count"] + 1, local_time=local["last_seen"], peer_time=peer["last_seen"])
            local["singleton_candidate"] = evidence
            if (
                evidence["count"] < self.config["confirmation_observations"]
                or min(
                    evidence["local_time"] - evidence["first_seen"],
                    evidence["peer_time"] - evidence["first_peer_time"],
                ) + 1e-8 < self.config["new_identity_delay_s"]
            ):
                continue
            # Recheck ownership immediately before changing this one interval.
            # The lower UUID remains unchanged in its camera.
            if (
                self._singleton_neighbor(state, key, overlap) != peer_key
                or self._singleton_neighbor(state, peer_key, overlap) != key
            ):
                local.pop("singleton_candidate", None)
                continue
            closed = self._assignment(state, local)
            closed.update(
                last_seen=previous["last_seen"],
                last_timestamp_s=previous["last_timestamp_s"],
                ended_timestamp_s=local["last_timestamp_s"],
            )
            closures.append(closed)
            local.update(first_seen=local["last_seen"], first_timestamp_s=local["last_timestamp_s"])
            self._confirm(local, peer["global_id"])
            local.pop("singleton_candidate", None)
        return closures

    def _close_interval(self, state: dict[str, Any], local: dict[str, Any]) -> dict[str, Any]:
        """Close old evidence, reset suspect local motion and require reproof."""
        closed = self._assignment(state, local)
        closed.update(
            ended_timestamp_s=local["last_timestamp_s"],
            last_seen=local.get("corroborated_at", local["confirmed_at"]),
            last_timestamp_s=local.get("corroborated_timestamp_s", local["confirmed_timestamp_s"]),
        )
        local.update(
            global_id=None,
            identity_suspended=True,
            suspended_after_timestamp_s=local["last_timestamp_s"],
            first_seen=local["last_seen"],
            first_timestamp_s=local["last_timestamp_s"],
            samples=1,
            motion=self._initialize_motion(local["position"], local["last_seen"], local["uncertainty"]),
            candidate_id=None,
            candidate_count=0,
            candidate_reference=None,
            candidate_reference_time=None,
        )
        return closed

    def _associate(
        self,
        state: dict[str, Any],
        key: str,
        local: dict[str, Any],
        overlap: _OverlapMatches,
        metrics: Counter[str],
    ) -> None:
        """Confirm a unique existing identity, or create a new identity after grace."""
        candidates: dict[str, tuple[float, dict[str, Any], bool]] = {}
        recovering = local.get("identity_suspended", False)
        overlap_identities = {
            state["locals"][other_key]["global_id"]
            for other_key in overlap.peers.get(key, ())
            if state["locals"][other_key]["global_id"] is not None
        }
        occupied = {
            other["global_id"]
            for other in state["locals"].values()
            if other["global_id"] is not None
            and other["camera_id"] == local["camera_id"]
            and abs(other["last_seen"] - local["last_seen"]) <= self.config["max_time_skew_s"]
        }
        for other_key, other in state["locals"].items():
            global_id = other["global_id"]
            if (
                global_id is None
                or (global_id in occupied and not recovering)
                or other["camera_id"] == local["camera_id"]
            ):
                continue
            elapsed = local["last_seen"] - other["last_seen"]
            fresh = abs(elapsed) <= self.config["max_time_skew_s"]
            if fresh and other_key not in overlap.peers.get(key, ()):
                continue
            if not fresh and overlap_identities:
                continue
            if recovering and abs(elapsed) > self.config["max_time_skew_s"]:
                continue
            # Overlapping views provide independent measurements. A shared fit
            # may already contain the target's previous mistakes, so it cannot
            # supply independent evidence for a new overlap link. Use shared
            # motion only for a bounded handoff after the source view is stale.
            motion = (
                other["motion"]
                if recovering or abs(elapsed) <= self.config["max_time_skew_s"]
                else state["world_motion"].get(global_id)
            )
            if motion is None:
                continue
            comparison = self._motion_comparison(local, other, motion)
            if comparison is None:
                metrics["uncertain_motion_candidates"] += 1
                continue
            distance, mahalanobis, compatible = comparison
            if not compatible:
                metrics["motion_rejected_candidates"] += mahalanobis > self.config["mahalanobis_limit"]
                continue
            handoff = (
                not recovering
                and elapsed > self.config["max_time_skew_s"]
                and self._supports_handoff(motion, local)
            )
            if elapsed > self.config["max_time_skew_s"] and not handoff:
                continue
            if local.get("embedding") is not None and other.get("embedding") is not None:
                if local["embedding_model"] != other["embedding_model"] or len(local["embedding"]) != len(
                    other["embedding"]
                ):
                    metrics["incompatible_embeddings"] += 1
                    continue
                cosine_distance = 1 - float(np.dot(local["embedding"], other["embedding"]))
                if cosine_distance > self.config["max_cosine_distance"]:
                    metrics["appearance_rejected_candidates"] += 1
                    continue
            previous = candidates.get(global_id)
            if previous is None or distance < previous[0]:
                candidates[global_id] = (distance, other, handoff)
        ordered = sorted(candidates.items(), key=lambda item: (item[1][0], item[0]))
        ambiguous = key in overlap.ambiguous or len(overlap_identities) > 1
        ambiguous = ambiguous or (
            not overlap_identities
            and len(ordered) > 1
            and ordered[1][1][0] - ordered[0][1][0] < self.config["ambiguity_margin_m"]
        )
        ambiguous = ambiguous or bool(recovering and ordered and ordered[0][0] in occupied)
        if ambiguous:
            metrics["ambiguous_tracks"] += 1
        if ordered and not ambiguous:
            global_id, (_, reference, handoff) = ordered[0]
            reference_key = _key(
                reference["camera_id"],
                reference["session_id"],
                reference["generation"],
                reference["track_id"],
                reference["sequence"],
            )
            if local["candidate_id"] != global_id:
                local.update(
                    {
                        "candidate_id": global_id,
                        "candidate_count": 0,
                        "candidate_reference": None,
                        "candidate_reference_time": None,
                    }
                )
            fresh_reference = reference_key != local["candidate_reference"] and (
                local["candidate_reference_time"] is None or reference["last_seen"] > local["candidate_reference_time"]
            )
            if fresh_reference or handoff:
                # This method runs once per accepted target observation. A
                # stale source is sufficient only when independent target
                # motion corroborates the global trajectory, never merely
                # because another frame arrived near a stationary source.
                local["candidate_count"] += 1
                local["candidate_reference"] = reference_key
                local["candidate_reference_time"] = reference["last_seen"]
            recovery_ready = not local.get("identity_suspended") or (
                local["last_seen"] - local["first_seen"] >= self.config["new_identity_delay_s"]
                and local["last_timestamp_s"] > local["suspended_after_timestamp_s"]
            )
            if local["candidate_count"] >= self.config["confirmation_observations"] and recovery_ready:
                recovered = bool(local.get("identity_suspended"))
                self._confirm(local, global_id)
                metrics["identity_rebound_tracks"] += recovered
                metrics["matched_tracks"] += 1
                metrics["motion_handoffs"] += bool(handoff and not fresh_reference)
        else:
            local.update(
                {
                    "candidate_id": None,
                    "candidate_count": 0,
                    "candidate_reference": None,
                    "candidate_reference_time": None,
                }
            )
            if (
                not ambiguous
                and not local.get("identity_suspended")
                and local["samples"] >= self.config["confirmation_observations"]
                and local["last_seen"] - local["first_seen"] >= self.config["new_identity_delay_s"]
            ):
                identity = _key(
                    state["group_id"],
                    state["calibration_epoch"],
                    local["camera_id"],
                    local["session_id"],
                    local["generation"],
                    local["track_id"],
                    local["first_seen"],
                )
                self._confirm(local, str(uuid.uuid5(uuid.NAMESPACE_URL, f"boxmot:association:{identity}")))
                metrics["new_global_tracks"] += 1

    def _initialize_motion(self, position: Any, observed_at: float, timing_uncertainty_s: float) -> dict[str, Any]:
        """Use the same physical units and noise model for local and shared fits."""
        return initialize_motion(
            position,
            observed_at,
            position_noise_m=self._measurement_noise(timing_uncertainty_s),
            max_speed_m_s=self.config["max_speed_m_s"],
        )

    def _predict_motion(
        self, motion: dict[str, Any], observed_at: float, *, measurement_available: bool = False
    ) -> tuple[np.ndarray, np.ndarray] | None:
        """Bound extrapolation; allow a wide local prior when a measurement exists."""
        uncertainty_limit = self.config["max_position_std_m"]
        if measurement_available:
            # At lower publication rates an initially unknown velocity yields
            # a broad prior. The local observation can still fit it; the strict
            # covariance bound applies when extrapolation proposes an identity.
            uncertainty_limit = math.hypot(
                uncertainty_limit, self.config["max_speed_m_s"] * self.config["max_handoff_s"]
            )
        return predict_motion(
            motion,
            observed_at,
            acceleration_noise_m_s2=self.config["acceleration_noise_m_s2"],
            max_horizon_s=self.config["max_handoff_s"],
            max_position_std_m=uncertainty_limit,
        )

    def _measurement_noise(self, timing_uncertainty_s: float) -> float:
        """Account for receipt-clock uncertainty as additional position noise."""
        return math.hypot(self.config["position_noise_m"], self.config["max_speed_m_s"] * timing_uncertainty_s)

    def _correct_motion(
        self,
        motion: dict[str, Any],
        prediction: tuple[np.ndarray, np.ndarray],
        position: Any,
        observed_at: float,
        timing_uncertainty_s: float,
    ) -> dict[str, Any]:
        """Apply one independent floor observation without image-box state."""
        return update_motion(
            motion,
            prediction,
            position,
            observed_at,
            position_noise_m=self._measurement_noise(timing_uncertainty_s),
            max_speed_m_s=self.config["max_speed_m_s"],
        )

    def _supports_handoff(self, motion: dict[str, Any], local: dict[str, Any]) -> bool:
        """Require independent, consistent movement before using a stale source."""
        target = local["motion"]
        if (
            motion["observations"] < self.config["confirmation_observations"]
            or target["observations"] < 2
            or target["observed_at"] - target["first_observed_at"] < 0.1
        ):
            return False
        source_velocity = np.asarray(motion["mean"][2:])
        target_velocity = np.asarray(target["mean"][2:])
        source_speed, target_speed = np.linalg.norm(source_velocity), np.linalg.norm(target_velocity)
        return bool(
            min(source_speed, target_speed) >= self.config["handoff_min_speed_m_s"]
            and float(source_velocity @ target_velocity) >= 0.5 * source_speed * target_speed
            and np.linalg.norm(source_velocity - target_velocity) <= max(0.5, self.config["max_speed_m_s"] / 2)
            and all(
                np.linalg.eigvalsh(np.asarray(fit["covariance"])[2:, 2:])[-1] <= self.config["max_speed_m_s"] ** 2 / 4
                for fit in (motion, target)
            )
        )

    def _update_world_motion(self, state: dict[str, Any], local: dict[str, Any], metrics: Counter[str]) -> None:
        """Fuse confirmed views into one durable filter, retaining identity on gaps."""
        identity = local["global_id"]
        motion = state["world_motion"].get(identity)
        if motion is None:
            state["world_motion"][identity] = copy.deepcopy(local["motion"])
            return
        elapsed = local["last_seen"] - motion["observed_at"]
        if elapsed < 0:
            metrics["reordered_world_observations"] += 1
            return
        # This is a measurement correction, not an extrapolated identity
        # proposal. At low publication rates the prior may exceed the strict
        # association uncertainty limit while a real observation can still
        # constrain it. Preserve both cameras' accumulated evidence instead
        # of repeatedly replacing the shared fit with one local camera's fit.
        prediction = self._predict_motion(motion, local["last_seen"], measurement_available=True)
        if prediction is None:
            # The durable identity survives a long interruption, but a stale
            # velocity must not masquerade as continuous measured motion.
            state["world_motion"][identity] = copy.deepcopy(local["motion"])
            metrics["world_motion_resets"] += 1
            return
        distance, mahalanobis = innovation_distance(
            prediction, local["position"], position_noise_m=self._measurement_noise(local["uncertainty"])
        )
        if (
            distance > self.config["max_distance_m"] + self.config["max_speed_m_s"] * local["uncertainty"]
            or mahalanobis > self.config["mahalanobis_limit"]
        ):
            metrics["world_motion_rejected_observations"] += 1
            return
        state["world_motion"][identity] = self._correct_motion(
            motion, prediction, local["position"], local["last_seen"], local["uncertainty"]
        )

    @staticmethod
    def _confirm(local: dict[str, Any], global_id: str) -> None:
        """Record the first publication time without changing a local track ID."""
        local.update(
            {
                "global_id": global_id,
                "confirmed_at": local["last_seen"],
                "confirmed_timestamp_s": local["last_timestamp_s"],
                "identity_suspended": False,
                "corroborated_at": local["last_seen"],
                "corroborated_timestamp_s": local["last_timestamp_s"],
            }
        )

    @staticmethod
    def _assignment(state: dict[str, Any], local: dict[str, Any]) -> dict[str, Any]:
        """Expose both shared-clock and camera-local historical intervals."""
        result = {
            name: local[name]
            for name in (
                "camera_id",
                "session_id",
                "generation",
                "track_id",
                "global_id",
                "first_seen",
                "last_seen",
                "confirmed_at",
                "first_timestamp_s",
                "last_timestamp_s",
                "confirmed_timestamp_s",
            )
        }
        result.update(
            {
                "group_id": state["group_id"],
                "calibration_version": state["calibration_version"],
                "calibration_epoch": state["calibration_epoch"],
                "ended_timestamp_s": None,
            }
        )
        return result

    def _prune(self, state: dict[str, Any], metrics: Counter[str]) -> None:
        """Expire inactive tracklets and cap stream cursors independently."""
        before = len(state["locals"])
        cutoff = state["watermark"] - self.config["local_ttl_s"]
        state["locals"] = {key: value for key, value in state["locals"].items() if value["last_seen"] >= cutoff}
        metrics["expired_locals"] += before - len(state["locals"])
        active_identities = {local["global_id"] for local in state["locals"].values() if local["global_id"] is not None}
        state["world_motion"] = {key: value for key, value in state["world_motion"].items() if key in active_identities}
        streams = sorted(
            ((key, value) for key, value in state["streams"].items() if value["observed_at"] >= cutoff),
            key=lambda item: item[1]["observed_at"],
            reverse=True,
        )
        state["streams"] = dict(streams[: 2 * self.config["max_tracks"]])
