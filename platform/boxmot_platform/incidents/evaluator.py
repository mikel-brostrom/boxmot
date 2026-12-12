"""Pure observed-track incident evaluation and bounded camera activity metrics."""

from __future__ import annotations

import copy
import json
import math
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Any
from uuid import NAMESPACE_URL, uuid5

from boxmot_platform.incidents.analytics import CentroidHeatmap
from boxmot_platform.incidents.geometry import (
    Point,
    box_centroid,
    contains,
    crossing_direction,
    line_side,
    within_line_extent,
)


@dataclass
class _Visit:
    started: float
    captured: float
    sample: str
    last_observed: float
    last_captured: float
    fired: bool = False
    event_id: str | None = None
    session_id: str | None = None
    generation: int | None = None

    def progress(self, status: str) -> dict[str, Any]:
        """Describe confirmed observations only, without extrapolation."""
        return {
            "visit_dwell_seconds": self.last_observed - self.started,
            "visit_last_seen_at_unix_s": self.last_captured,
            "visit_status": status,
        }


@dataclass
class _Observation:
    class_id: int
    point: Point
    inside: bool = False
    stable_point: Point | None = None


@dataclass
class _RuleState:
    observed: dict[int, _Observation] = field(default_factory=dict)
    visits: dict[int, _Visit] = field(default_factory=dict)
    episode: _Visit | None = None
    count: int | None = 0
    peak_count: int = 0
    entries: int = 0
    exits: int = 0
    crossings_a_to_b: int = 0
    crossings_b_to_a: int = 0
    max_dwell_seconds: float = 0.0
    mean_dwell_seconds: float = 0.0
    threshold_active: bool = False
    condition_dwell_seconds: float = 0.0
    kind: str = "dwell"

    def metrics(self, identity: str, revision: int) -> dict[str, Any]:
        return {
            "id": identity,
            "revision": revision,
            "type": self.kind,
            **{
                name: getattr(self, name)
                for name in (
                    "count",
                    "peak_count",
                    "entries",
                    "exits",
                    "crossings_a_to_b",
                    "crossings_b_to_a",
                    "max_dwell_seconds",
                    "mean_dwell_seconds",
                    "threshold_active",
                    "condition_dwell_seconds",
                )
            },
        }


class IncidentEvaluator:
    """Evaluate rules once per tracked frame using observed box centroids.

    Durations use the source's monotonic clock. Track loss, rule revision, reconnects,
    resolution changes and processing gaps discard continuity. No prediction,
    browser clock, or missing frame manufactures a crossing or elapsed stay.
    """

    def __init__(self, camera_id: str, *, max_gap_s: float = 2.0) -> None:
        if type(max_gap_s) not in (int, float) or not math.isfinite(max_gap_s) or max_gap_s <= 0:
            raise ValueError("Incident maximum gap must be positive and finite.")
        self.camera_id, self.max_gap_s = camera_id, max_gap_s
        self._states: dict[tuple[str, int], _RuleState] = {}
        self._progress: OrderedDict[str, dict[str, Any]] = OrderedDict()
        self._context: tuple[Any, ...] | None = None
        self._last: float | None = None
        self._captured: float | None = None
        self._started: float | None = None
        self._heatmap = CentroidHeatmap()
        self.ignored_tracks = 0
        self.dropped_events = 0
        self.dropped_progress = 0

    def _record_progress(self, visit: _Visit, status: str) -> None:
        """Coalesce bounded scalar updates for already emitted incidents."""
        if visit.event_id is None:
            return
        previous = self._progress.get(visit.event_id)
        if previous is not None and previous["visit_status"] != "active":
            return
        if previous is None and len(self._progress) >= 4096:
            oldest_active = next(
                (event_id for event_id, progress in self._progress.items() if progress["visit_status"] == "active"),
                None,
            )
            self.dropped_progress += 1
            if oldest_active is not None:
                del self._progress[oldest_active]
            elif status == "active":
                return
            else:
                self._progress.popitem(last=False)
        self._progress[visit.event_id] = {
            "camera_id": self.camera_id,
            "id": visit.event_id,
            "session_id": visit.session_id,
            "generation": visit.generation,
            **visit.progress(status),
        }
        self._progress.move_to_end(visit.event_id)

    def drain_progress(self) -> list[dict[str, Any]]:
        """Transfer detached latest updates, including ended and interrupted visits."""
        updates = list(self._progress.values())
        self._progress.clear()
        return updates

    def _interrupt(self, state: _RuleState) -> None:
        for visit in state.visits.values():
            self._record_progress(visit, "interrupted")
        if state.episode is not None:
            self._record_progress(state.episode, "interrupted")

    def reset(self) -> None:
        """Clear metrics and continuity while retaining pending terminal progress."""
        for state in self._states.values():
            self._interrupt(state)
        self._states.clear()
        self._context = self._last = self._captured = self._started = None
        self._heatmap.reset()

    def finish(self) -> None:
        """Close recording observations without implying exits or erasing final counts."""
        for state in self._states.values():
            for visit in state.visits.values():
                self._record_progress(visit, "completed")
            if state.episode is not None:
                self._record_progress(state.episode, "completed")

    def snapshot(self) -> dict[str, Any]:
        """Return detached current-session metrics, never advance their clocks."""
        return {
            "session_id": self._context[0] if self._context else None,
            "generation": self._context[1] if self._context else None,
            "captured_at_unix_s": self._captured,
            "started_at_unix_s": self._started,
            "rules": [state.metrics(*key) for key, state in self._states.items()],
            "heatmap": self._heatmap.snapshot(),
        }

    @staticmethod
    def _visit(metadata: dict[str, Any]) -> _Visit:
        now, captured = metadata["observed_monotonic"], metadata["captured_at_unix_s"]
        return _Visit(now, captured, metadata["sample_id"], now, captured)

    def _emit(
        self,
        events: list[dict[str, Any]],
        zone: dict[str, Any],
        metadata: dict[str, Any],
        *,
        track: dict[str, Any] | None = None,
        point: Point | None = None,
        visit: _Visit | None = None,
        extra: dict[str, Any] | None = None,
    ) -> None:
        if visit is not None:
            visit.fired = True
        if len(events) >= 128:
            self.dropped_events += 1
            return
        kind = zone.get("type", "dwell")
        track_id = track["track_id"] if track is not None else None
        identifier = uuid5(
            NAMESPACE_URL,
            json.dumps(
                [
                    "boxmot-incident",
                    self.camera_id,
                    *self._context,
                    zone["id"],
                    zone["revision"],
                    kind,
                    track_id,
                    visit.sample if visit else metadata["sample_id"],
                    visit.started if visit else metadata["observed_monotonic"],
                ],
                separators=(",", ":"),
            ),
        ).hex
        provenance = {
            name: metadata[name]
            for name in (
                "session_id",
                "generation",
                "frame_index",
                "sample_id",
                "timestamp_s",
                "captured_at_unix_s",
                "width",
                "height",
            )
        }
        event = {
            **provenance,
            "id": identifier,
            "camera_id": self.camera_id,
            "type": kind,
            "zone_id": zone["id"],
            "zone_name": zone["name"],
            "zone_revision": zone["revision"],
            "zone": copy.deepcopy(zone),
            "track_id": track_id,
            "class_id": track["class_id"] if track is not None else None,
            "track": copy.deepcopy(track),
            "started_at_unix_s": visit.captured if visit else metadata["captured_at_unix_s"],
            "dwell_seconds": visit.last_observed - visit.started if visit else 0.0,
            "max_gap_s": self.max_gap_s,
            "timing_source": metadata.get("timing_source", "capture_monotonic"),
            "support_point": list(point) if point is not None else None,
            **(copy.deepcopy(extra) if extra else {}),
        }
        if visit is not None:
            visit.event_id = identifier
            visit.session_id = metadata["session_id"]
            visit.generation = metadata["generation"]
            event.update(visit.progress("active"))
            self._record_progress(visit, "active")
        events.append(event)

    def _polygon(
        self,
        state: _RuleState,
        zone: dict[str, Any],
        observed: dict[int, tuple[dict[str, Any], Point]],
        metadata: dict[str, Any],
        events: list[dict[str, Any]],
    ) -> None:
        now = metadata["observed_monotonic"]
        current: dict[int, _Observation] = {}
        visits: dict[int, _Visit] = {}
        occupants: list[dict[str, Any]] = []
        for identity, (track, point) in observed.items():
            if track["class_id"] not in zone["class_ids"]:
                continue
            previous = state.observed.get(identity)
            if previous is not None and previous.class_id != track["class_id"]:
                previous = None
            inside = contains(zone["polygon"], point)
            current[identity] = _Observation(track["class_id"], point, inside)
            if previous is not None and previous.inside != inside:
                if inside:
                    state.entries += 1
                else:
                    state.exits += 1
                if state.kind == ("region_entry" if inside else "region_exit"):
                    self._emit(events, zone, metadata, track=track, point=point)
            if not inside:
                continue
            occupants.append(track)
            visit = state.visits.get(identity) if previous is not None else None
            if visit is None:
                visit = self._visit(metadata)
            visits[identity] = visit
            visit.last_observed, visit.last_captured = now, metadata["captured_at_unix_s"]
            if state.kind == "dwell":
                if visit.fired:
                    self._record_progress(visit, "active")
                elif now - visit.started >= zone["dwell_seconds"]:
                    self._emit(events, zone, metadata, track=track, point=point, visit=visit)
        for identity, visit in state.visits.items():
            if visits.get(identity) is not visit:
                after, before = current.get(identity), state.observed.get(identity)
                ended = (
                    after is not None and before is not None and after.class_id == before.class_id and not after.inside
                )
                self._record_progress(visit, "ended" if ended else "interrupted")
        state.observed, state.visits = current, visits
        state.count = len(occupants)
        state.peak_count = max(state.peak_count, state.count)
        durations = [now - visit.started for visit in visits.values()]
        state.max_dwell_seconds = max(durations, default=0.0)
        state.mean_dwell_seconds = sum(durations) / len(durations) if durations else 0.0
        if state.kind == "occupancy":
            state.threshold_active = state.count >= zone["count_threshold"]
            if state.threshold_active:
                if state.episode is None:
                    state.episode = self._visit(metadata)
                episode = state.episode
                episode.last_observed, episode.last_captured = now, metadata["captured_at_unix_s"]
                state.condition_dwell_seconds = now - episode.started
                if episode.fired:
                    self._record_progress(episode, "active")
                elif state.condition_dwell_seconds >= zone["dwell_seconds"]:
                    self._emit(
                        events,
                        zone,
                        metadata,
                        visit=episode,
                        extra={
                            "count": state.count,
                            "count_threshold": zone["count_threshold"],
                            "tracks": occupants[:32],
                            "evidence_truncated": state.count > 32,
                        },
                    )
            else:
                if state.episode is not None:
                    self._record_progress(state.episode, "ended")
                state.episode = None
                state.condition_dwell_seconds = 0.0
        elif state.kind == "dwell":
            state.condition_dwell_seconds = state.max_dwell_seconds
            state.threshold_active = bool(visits) and state.max_dwell_seconds >= zone["dwell_seconds"]

    def _line(
        self,
        state: _RuleState,
        zone: dict[str, Any],
        observed: dict[int, tuple[dict[str, Any], Point]],
        metadata: dict[str, Any],
        events: list[dict[str, Any]],
    ) -> None:
        current: dict[int, _Observation] = {}
        for identity, (track, point) in observed.items():
            if track["class_id"] not in zone["class_ids"]:
                continue
            previous = state.observed.get(identity)
            if previous is not None and previous.class_id != track["class_id"]:
                previous = None
            stable = previous.stable_point if previous is not None else None
            side = line_side(zone["polygon"], point)
            if not side and not within_line_extent(zone["polygon"], point):
                # A known path through the deadband beyond an endpoint must not
                # become a fabricated straight crossing between stable sides.
                stable = None
            if stable is not None and side:
                direction = crossing_direction(zone["polygon"], stable, point)
                if direction is not None:
                    name = f"crossings_{direction}"
                    setattr(state, name, getattr(state, name) + 1)
                    if zone.get("direction", "both") in ("both", direction):
                        self._emit(events, zone, metadata, track=track, point=point, extra={"direction": direction})
            current[identity] = _Observation(track["class_id"], point, stable_point=point if side else stable)
        state.observed = current
        state.count = None

    def update(
        self, tracks: list[dict[str, Any]], zones: list[dict[str, Any]], metadata: dict[str, Any]
    ) -> list[dict[str, Any]]:
        """Evaluate one successfully processed frame against a consistent rule set."""
        now = metadata["observed_monotonic"]
        if type(now) not in (int, float) or not math.isfinite(now):
            self.reset()
            return []
        context = (metadata["session_id"], metadata["generation"], metadata["width"], metadata["height"])
        if context != self._context or self._last is None or now <= self._last or now - self._last > self.max_gap_s:
            self.reset()
        if self._started is None:
            self._started = metadata["captured_at_unix_s"]
        self._context, self._last, self._captured = context, now, metadata["captured_at_unix_s"]
        observed: dict[int, tuple[dict[str, Any], Point]] = {}
        self.ignored_tracks += max(0, len(tracks) - 4096)
        for track in tracks[:4096]:
            identity, class_id = track.get("track_id"), track.get("class_id")
            if type(identity) is not int or type(class_id) is not int or class_id < 0 or identity in observed:
                continue
            point = box_centroid(track, metadata["width"], metadata["height"])
            if point is not None:
                observed[identity] = (track, point)
        self._heatmap.update(
            {identity: (track["class_id"], point) for identity, (track, point) in observed.items()}, now
        )
        current: dict[tuple[str, int], _RuleState] = {}
        events: list[dict[str, Any]] = []
        for zone in zones[:64]:
            if not zone["enabled"]:
                continue
            key = (zone["id"], zone["revision"])
            if key in current:
                continue
            state = self._states.get(key) or _RuleState(kind=zone.get("type", "dwell"))
            current[key] = state
            if state.kind == "line_crossing":
                self._line(state, zone, observed, metadata, events)
            else:
                self._polygon(state, zone, observed, metadata, events)
        for key, state in self._states.items():
            if key not in current:
                self._interrupt(state)
        self._states = current
        return events
