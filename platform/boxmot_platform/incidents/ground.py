"""Metric rules on confirmed global observations, independent of cameras and images."""

from __future__ import annotations

import copy
import json
import math
from typing import Any
from uuid import NAMESPACE_URL, uuid5

from boxmot_platform.incidents.geometry import contains, crossing_direction, line_side, within_line_extent
from boxmot_platform.incidents.rules import identity, zone_spec

MAX_GAP_S = 2.0
MAX_RULE_TRACKS = 256
LINE_DEADBAND_M = 0.05
MAX_PENDING_EVENTS = 1024


class GroundRuleCapacityError(RuntimeError):
    """The current batch cannot retain complete bounded ground evidence."""


def ground_zone_spec(body: dict[str, Any]) -> dict[str, Any]:
    """Require explicitly scoped metre coordinates, including negative positions."""
    value = dict(body)
    version = identity(value.pop("calibration_version", None), "Calibration version")
    epoch = value.pop("calibration_epoch", None)
    if type(epoch) is not int or not 1 <= epoch < 2**63:
        raise ValueError("Calibration epoch must be a positive integer.")
    if value.pop("coordinate_space", "ground_m") != "ground_m":
        raise ValueError("Ground rules require coordinates in metres.")
    spec = zone_spec(value, coordinate_limit=100000.0)
    # Association currently supports people. Reject silently ineffective filters.
    if spec["class_ids"] != [0]:
        raise ValueError("Ground rules currently support people (class 0) only.")
    return {**spec, "coordinate_space": "ground_m", "calibration_version": version, "calibration_epoch": epoch}


def confirmed_ground_points(state: dict[str, Any], now: float) -> list[dict[str, Any]]:
    """Select latest observed identities once, retaining camera provenance.

    This is the worker-side equivalent of the live map: absent, suspended,
    conflicting or stale local tracks cannot supply presence. A world filter
    correction is used only at its measured timestamp, never extrapolated.
    """
    newest: dict[str, tuple[str, dict[str, Any]]] = {}
    for key, stream in state.get("streams", {}).items():
        camera, _session, _generation = json.loads(key)
        observed = stream["observed_at"]
        if 0 <= now - observed <= MAX_GAP_S and (camera not in newest or observed > newest[camera][1]["observed_at"]):
            newest[camera] = (key, stream)
    members: dict[str, list[dict[str, Any]]] = {}
    for local in state.get("locals", {}).values():
        camera = local["camera_id"]
        global_id = local.get("global_id")
        if camera not in newest or global_id is None or local.get("identity_suspended"):
            continue
        key, stream = newest[camera]
        if (
            json.dumps([camera, local["session_id"], local["generation"]], separators=(",", ":")) != key
            or local.get("sequence") != stream["sequence"]
            or local["last_seen"] != stream["observed_at"]
        ):
            continue
        members.setdefault(global_id, []).append(
            {name: local[name] for name in ("camera_id", "session_id", "generation", "track_id")}
        )
    points = []
    for global_id, sources in sorted(members.items()):
        motion = state.get("world_motion", {}).get(global_id)
        if not motion or not 0 <= now - motion["observed_at"] <= MAX_GAP_S:
            continue
        cameras = sorted({item["camera_id"] for item in sources})
        if len(cameras) != len(sources):
            continue
        position = motion["mean"][:2]
        if len(position) != 2 or not all(type(v) in (float, int) and math.isfinite(v) for v in position):
            continue
        points.append(
            {
                "global_id": global_id,
                "class_id": 0,
                "position": position,
                "observed_at": motion["observed_at"],
                "camera_ids": cameras,
                "members": sources,
            }
        )
    return points


def _metrics(rule: dict[str, Any]) -> dict[str, Any]:
    return {
        "id": rule["id"],
        "revision": rule["revision"],
        "type": rule["type"],
        "count": 0,
        "peak_count": 0,
        "entries": 0,
        "exits": 0,
        "crossings_a_to_b": 0,
        "crossings_b_to_a": 0,
        "max_dwell_seconds": 0.0,
        "mean_dwell_seconds": 0.0,
        "threshold_active": False,
        "condition_dwell_seconds": 0.0,
        "capacity_limited": False,
    }


class GroundRuleEvaluator:
    """Restartable JSON state; all duration advances require new observations."""

    def __init__(self, group_id: str, version: str, epoch: int, state: dict[str, Any] | None = None) -> None:
        self.scope = {"group_id": group_id, "calibration_version": version, "calibration_epoch": epoch}
        self.state = copy.deepcopy(state or {})
        if self.state.get("format") != 1 or any(self.state.get(k) != v for k, v in self.scope.items()):
            self.state = {"format": 1, **self.scope, "observed_at": None, "started_at": None, "rules": {}}
        self.events: list[dict[str, Any]] = []
        self._event_bytes = 0
        self.progress: dict[str, dict[str, Any]] = {}

    def _progress(self, visit: dict[str, Any], status: str) -> None:
        if visit.get("event_id"):
            self.progress[visit["event_id"]] = {
                "visit_dwell_seconds": max(0.0, visit["last"] - visit["start"]),
                "visit_last_seen_at_unix_s": visit["last"],
                "visit_status": status,
            }

    def _interrupt(self, rule: dict[str, Any]) -> None:
        for observation in rule.get("observed", {}).values():
            if observation.get("visit"):
                self._progress(observation["visit"], "interrupted")
        if rule.get("episode"):
            self._progress(rule["episode"], "interrupted")

    def _event(
        self,
        zone: dict[str, Any],
        point: dict[str, Any] | None,
        now: float,
        started: float,
        *,
        direction: str | None = None,
        inside: list[dict[str, Any]] | None = None,
    ) -> str:
        kind = zone["type"]
        global_id = point["global_id"] if point else None
        event_id = uuid5(
            NAMESPACE_URL,
            json.dumps([*self.scope.values(), zone["id"], zone["revision"], kind, global_id, started, direction]),
        ).hex
        duration = max(0.0, now - started) if kind in {"dwell", "occupancy"} else 0.0
        sources = point["members"] if point else []
        event = {
            "id": event_id,
            "type": kind,
            **self.scope,
            "coordinate_space": "ground_m",
            "evidence_kind": "ground",
            "zone_id": zone["id"],
            "zone_revision": zone["revision"],
            "zone": copy.deepcopy(zone),
            "global_id": global_id,
            "class_id": point["class_id"] if point else None,
            "support_point": list(point["position"]) if point else None,
            "members": copy.deepcopy(sources),
            "camera_ids": list(point["camera_ids"]) if point else [],
            "captured_at_unix_s": now,
            "started_at_unix_s": started,
            "timestamp_s": now,
            "dwell_seconds": duration,
        }
        if kind in {"dwell", "occupancy"}:
            event.update(visit_dwell_seconds=duration, visit_last_seen_at_unix_s=now, visit_status="active")
        if direction is not None:
            event["direction"] = direction
        if inside is not None:
            event.update(
                count=len(inside),
                count_threshold=zone["count_threshold"],
                tracks=copy.deepcopy(inside[:32]),
                evidence_truncated=len(inside) > 32,
                members=[copy.deepcopy(member) for item in inside[:32] for member in item["members"]],
                camera_ids=sorted({camera for item in inside for camera in item["camera_ids"]}),
            )
        event_bytes = len(json.dumps(event, allow_nan=False, separators=(",", ":")).encode())
        if len(self.events) >= MAX_PENDING_EVENTS or self._event_bytes + event_bytes > 8 * 1024 * 1024:
            raise GroundRuleCapacityError("Ground incident batch event capacity exceeded.")
        self._event_bytes += event_bytes
        self.events.append(event)
        return event_id

    def update(self, zones: list[dict[str, Any]], points: list[dict[str, Any]], now: float) -> None:
        """Observe one accepted source frame; duplicate world points do not age visits."""
        last = self.state["observed_at"]
        if last is not None and now < last:
            return
        active = {
            zone["id"]: zone
            for zone in zones
            if zone["enabled"]
            and all(zone.get(name) == self.scope[name] for name in ("calibration_version", "calibration_epoch"))
        }
        states = self.state["rules"]
        for key in list(states):
            if (
                key not in active
                or states[key]["metrics"]["revision"] != active[key]["revision"]
                or (last is not None and now - last > MAX_GAP_S)
            ):
                self._interrupt(states.pop(key))
        if last is None or now - last > MAX_GAP_S:
            self.state["started_at"] = now
        self.state["observed_at"] = now
        for key, zone in active.items():
            current = states.setdefault(key, {"metrics": _metrics(zone), "observed": {}, "episode": None})
            selected = {point["global_id"]: point for point in points if point["class_id"] in zone["class_ids"]}
            if len(selected) > MAX_RULE_TRACKS:
                self._interrupt(current)
                current.update(observed={}, episode=None)
                current["metrics"].update(
                    count=None, capacity_limited=True, threshold_active=False, condition_dwell_seconds=0.0
                )
                continue
            current["metrics"]["capacity_limited"] = False
            self._rule(zone, current, selected)

    def _rule(self, zone: dict[str, Any], state: dict[str, Any], points: dict[str, dict[str, Any]]) -> None:
        metrics, observed = state["metrics"], state["observed"]
        kind, polygon = zone["type"], zone["polygon"]
        missing_inside = any(
            value["inside"] and (key not in points or points[key]["observed_at"] - value["at"] > MAX_GAP_S)
            for key, value in observed.items()
        )
        for global_id in list(observed):
            if global_id not in points:
                previous = observed.pop(global_id)
                if previous.get("visit"):
                    self._progress(previous["visit"], "interrupted")
        for global_id, point in points.items():
            previous = observed.get(global_id)
            now, position = point["observed_at"], point["position"]
            if previous and now <= previous["at"]:
                continue
            if previous and now - previous["at"] > MAX_GAP_S:
                if previous.get("visit"):
                    self._progress(previous["visit"], "interrupted")
                previous = None
            current = {"at": now, "position": position, "inside": False, "visit": None, "stable": None}
            if kind == "line_crossing":
                stable = previous.get("stable") if previous else None
                if stable and line_side(polygon, tuple(position), deadband=LINE_DEADBAND_M):
                    direction = crossing_direction(polygon, tuple(stable), tuple(position), deadband=LINE_DEADBAND_M)
                    if direction:
                        metrics["crossings_" + direction] += 1
                        if zone["direction"] in {"both", direction}:
                            self._event(zone, point, now, now, direction=direction)
                if line_side(polygon, tuple(position), deadband=LINE_DEADBAND_M):
                    current["stable"] = position if within_line_extent(polygon, tuple(position)) else None
                else:
                    current["stable"] = stable
            else:
                current["inside"] = contains(polygon, tuple(position))
                if previous and current["inside"] != previous["inside"]:
                    entering = current["inside"]
                    metrics["entries" if entering else "exits"] += 1
                    if kind == ("region_entry" if entering else "region_exit"):
                        self._event(zone, point, now, now)
                    if not entering and previous.get("visit"):
                        self._progress(previous["visit"], "ended")
                if current["inside"]:
                    visit = (
                        copy.deepcopy(previous["visit"])
                        if previous and previous.get("visit")
                        else {
                            "start": now,
                            "last": now,
                            "event_id": None,
                        }
                    )
                    visit["last"] = now
                    if kind == "dwell" and not visit["event_id"] and now - visit["start"] >= zone["dwell_seconds"]:
                        visit["event_id"] = self._event(zone, point, now, visit["start"])
                    self._progress(visit, "active")
                    current["visit"] = visit
            observed[global_id] = current
        inside = [points[key] for key, value in observed.items() if value["inside"]]
        count = len(inside)
        metrics["count"] = None if kind == "line_crossing" else count
        metrics["peak_count"] = max(metrics["peak_count"], count)
        durations = [item["visit"]["last"] - item["visit"]["start"] for item in observed.values() if item["visit"]]
        metrics.update(
            max_dwell_seconds=max(durations, default=0.0),
            mean_dwell_seconds=sum(durations) / len(durations) if durations else 0.0,
        )
        if kind == "occupancy":
            reached = count >= zone["count_threshold"]
            episode = state["episode"]
            if episode and missing_inside:
                self._progress(episode, "interrupted")
                episode = None
            if reached:
                # Conservative intersection: every counted object must have a
                # newer observation before the continuous count clock advances.
                at = min(item["observed_at"] for item in inside)
                if episode is None:
                    episode = {"start": max(item["observed_at"] for item in inside), "last": at, "event_id": None}
                episode["last"] = max(episode["start"], episode["last"], at)
                if not episode["event_id"] and episode["last"] - episode["start"] >= zone["dwell_seconds"]:
                    episode["event_id"] = self._event(zone, None, episode["last"], episode["start"], inside=inside)
                self._progress(episode, "active")
            elif episode:
                self._progress(episode, "ended")
                episode = None
            state["episode"] = episode
            metrics.update(
                threshold_active=reached,
                condition_dwell_seconds=(episode["last"] - episode["start"] if episode else 0.0),
            )
        elif kind == "dwell":
            metrics.update(
                threshold_active=any(duration >= zone["dwell_seconds"] for duration in durations),
                condition_dwell_seconds=max(durations, default=0.0),
            )

    def snapshot(self) -> dict[str, Any]:
        """Read metrics without advancing observation time."""
        return {
            **self.scope,
            "observed_at": self.state["observed_at"],
            "started_at": self.state["started_at"],
            "rules": [copy.deepcopy(rule["metrics"]) for rule in self.state["rules"].values()],
        }
