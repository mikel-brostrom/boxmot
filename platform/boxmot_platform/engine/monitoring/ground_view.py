"""Read-only, bounded ground-plane views of the current association state."""

from __future__ import annotations

import json
import math
import re
from typing import Any

import cv2

from boxmot_platform.calibration.geometry import project_ground_points

MAX_AGE_S = 2.0
_MAX_TRACKS = 2000


def _finite(value: Any) -> bool:
    """Accept real JSON numbers, excluding booleans and nonfinite values."""
    return type(value) in (float, int) and math.isfinite(value)


def _fresh(value: Any, now: float) -> bool:
    """Allow only the small clock lead also accepted by live previews."""
    return _finite(value) and value > 0 and -0.25 <= now - value <= MAX_AGE_S


def _coverage(document: dict[str, Any], report: dict[str, Any], camera_ids: list[str]) -> list[dict[str, Any]]:
    """Project calibrated coverage, sampling curved lens-corrected boundaries."""
    cameras = document.get("cameras")
    reports = report.get("cameras")
    if not isinstance(cameras, list) or not isinstance(reports, list) or len(cameras) != len(camera_ids):
        raise ValueError("Incomplete calibrated camera coverage.")
    by_camera = {item["camera_id"]: item for item in cameras}
    by_report = {item["camera_id"]: item for item in reports}
    if set(by_camera) != set(camera_ids) or set(by_report) != set(camera_ids):
        raise ValueError("Calibration members do not match the group.")
    result = []
    for camera_id in camera_ids:
        camera = by_camera[camera_id]
        region = camera["region"]
        if not isinstance(region, list) or not 3 <= len(region) <= 64:
            raise ValueError("Invalid calibrated region.")
        samples = 16 if camera.get("lens") else 1
        points = [
            [start[axis] + (end[axis] - start[axis]) * step / samples for axis in (0, 1)]
            for start, end in zip(region, region[1:] + region[:1])
            for step in range(samples)
        ]
        projected = project_ground_points(
            camera, by_report[camera_id], points,
            width=camera["capture"]["width"], height=camera["capture"]["height"],
        )
        # Roundoff on an authored edge can place an interpolated sample just
        # outside its float32 polygon. Keep the remaining ordered boundary.
        boundary = [list(point) for point in projected if point is not None]
        if len(boundary) < 3 or not all(_finite(value) for point in boundary for value in point):
            raise ValueError("Ground coverage could not be projected.")
        result.append({"camera_id": camera_id, "region": boundary})
    return result


def ground_view_snapshot(row: dict[str, Any]) -> dict[str, Any]:
    """Expose current global positions without leaking mutable internal state.

    Positions are the last shared-filter corrections, never predictions to wall
    time. A local must occur in the newest consumed frame for its camera; state
    retention alone is not evidence that the object is still visible.
    """
    now = float(row["generated_at"])
    result: dict[str, Any] = {
        "group_id": row["id"],
        "calibration_version": row["active_version"],
        "calibration_epoch": row["calibration_epoch"],
        "status": "uncalibrated",
        "generated_at": now,
        "max_age_s": MAX_AGE_S,
        "cameras": [],
        "tracks": [],
        "pending_count": 0,
    }
    camera_ids = row["camera_ids"]
    document, report = row.get("document"), row.get("report")
    if (row["mode"] != "overlapping" or not row["active_version"] or row.get("version_status") != "valid"
            or not isinstance(document, dict) or not isinstance(report, dict) or report.get("accepted") is not True):
        return result
    result["status"] = "unavailable"
    if not isinstance(camera_ids, list) or not 1 <= len(camera_ids) <= 64 or row.get("ambiguous"):
        return result
    try:
        result["cameras"] = _coverage(document, report, camera_ids)
    except (ValueError, KeyError, TypeError, IndexError, ArithmeticError, cv2.error):
        return result
    state = row.get("state")
    if (not isinstance(state, dict) or state.get("format") != 2 or state.get("group_id") != row["id"]
            or state.get("calibration_version") != row["active_version"]
            or state.get("calibration_epoch") != row["calibration_epoch"]):
        return result
    locals_, streams, world = (state.get(name) for name in ("locals", "streams", "world_motion"))
    if (not all(isinstance(value, dict) for value in (locals_, streams, world))
            or len(locals_) > _MAX_TRACKS or len(streams) > 2 * _MAX_TRACKS or len(world) > _MAX_TRACKS):
        return result
    heartbeat = row.get("heartbeat_at")
    # Warning statuses may concern another group. This group separately proves
    # accepted calibration, unambiguous membership and fresh committed state.
    processing = {"running", "group_capacity", "ambiguous_groups", "invalid_calibration", "capacity_limited"}
    if row.get("service_status") not in processing or not _finite(heartbeat) or not -0.25 <= now - heartbeat < 30:
        return result
    result["status"] = "stale"
    if not _fresh(row.get("updated_at"), now):
        return result
    newest: dict[str, tuple[str, dict[str, Any]]] = {}
    for key, stream in streams.items():
        if not isinstance(stream, dict) or not _fresh(stream.get("observed_at"), now):
            continue
        try:
            camera, session, generation = json.loads(key)
        except (ValueError, TypeError):
            continue
        if (not isinstance(camera, str) or camera not in camera_ids or not isinstance(session, str)
                or type(generation) is not int
                or type(stream.get("sequence")) is not int):
            continue
        if camera not in newest or stream["observed_at"] > newest[camera][1]["observed_at"]:
            newest[camera] = (key, stream)
    if not newest:
        return result
    result["status"] = "ready"
    members: dict[str, list[dict[str, Any]]] = {}
    for local in locals_.values():
        if not isinstance(local, dict):
            continue
        camera, session, generation, track = (local.get(name) for name in
                                             ("camera_id", "session_id", "generation", "track_id"))
        if (not isinstance(camera, str) or camera not in newest or not isinstance(session, str)
                or type(generation) is not int or type(track) is not int or track < 0):
            continue
        key, stream = newest[camera]
        if (json.dumps([camera, session, generation], separators=(",", ":")) != key
                or local.get("sequence") != stream["sequence"] or local.get("last_seen") != stream["observed_at"]):
            continue
        identity = local.get("global_id")
        if identity is None or local.get("identity_suspended"):
            result["pending_count"] += 1
            continue
        if not isinstance(identity, str) or not re.fullmatch(r"[A-Za-z0-9_-]{1,128}", identity):
            continue
        members.setdefault(identity, []).append({
            "camera_id": camera, "session_id": session, "generation": generation, "track_id": track,
        })
    for identity, sources in sorted(members.items()):
        motion = world.get(identity)
        if not isinstance(motion, dict) or not _fresh(motion.get("observed_at"), now):
            continue
        mean = motion.get("mean")
        if not isinstance(mean, list) or len(mean) != 4 or not all(_finite(value) for value in mean):
            continue
        # Concurrent local tracks claiming one global identity are unresolved,
        # matching the same safeguard used by live camera overlays.
        cameras = sorted({member["camera_id"] for member in sources})
        if len(cameras) != len(sources):
            continue
        result["tracks"].append({
            "global_id": identity, "position": mean[:2], "observed_at": motion["observed_at"],
            "camera_ids": cameras, "members": sources,
        })
    return result


def read_ground_view(db: Any, cameras: list[str], group_id: str) -> dict[str, Any]:
    """Read calibration and matching association state in one scoped snapshot."""
    from psycopg.types.json import Jsonb

    if not re.fullmatch(r"[a-z0-9][a-z0-9-]{0,63}", group_id):
        raise ValueError("Invalid camera group.")
    row = db.execute(
        """SELECT g.id,g.mode,g.camera_ids,g.active_version,h.epoch AS calibration_epoch,
        v.status AS version_status,v.document,v.report,
        CASE WHEN octet_length(s.state::text)<=8388608 THEN s.state END AS state,
        extract(epoch FROM s.updated_at) AS updated_at,
        extract(epoch FROM a.heartbeat) AS heartbeat_at,a.status AS service_status,
        extract(epoch FROM statement_timestamp()) AS generated_at,
        EXISTS(SELECT 1 FROM boxmot_attributes.calibration_groups other
          WHERE other.id<>g.id AND other.active_version IS NOT NULL AND other.camera_ids ?| ARRAY(
            SELECT jsonb_array_elements_text(g.camera_ids))) AS ambiguous
        FROM boxmot_attributes.calibration_groups g
        LEFT JOIN boxmot_attributes.calibration_versions v ON v.id=g.active_version AND v.group_id=g.id
        CROSS JOIN LATERAL (SELECT COALESCE(max(id),0) AS epoch
          FROM boxmot_attributes.calibration_history WHERE group_id=g.id) h
        LEFT JOIN boxmot_attributes.association_states s ON s.group_id=g.id
          AND s.calibration_version=g.active_version AND s.calibration_epoch=h.epoch
        LEFT JOIN boxmot_attributes.association_service a ON a.id=1
        WHERE g.id=%s AND g.camera_ids <@ %s::jsonb""",
        (group_id, Jsonb(cameras)),
    ).fetchone()
    if row is None:
        raise KeyError("Camera group was not found for these cameras.")
    # PostgreSQL epoch extraction uses Decimal; public timestamps use JSON numbers.
    row = {**row, **{name: float(row[name]) if row[name] is not None else None
                    for name in ("generated_at", "updated_at", "heartbeat_at")}}
    return ground_view_snapshot(row)
