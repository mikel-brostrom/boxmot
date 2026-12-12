"""Camera-scoped incident rules, fenced publication and bounded evidence."""

from __future__ import annotations

import json
import math
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import asdict
from typing import Any

from boxmot_platform.attributes.database import connect, ensure_schema, lock_incidents, prune_incidents
from boxmot_platform.attributes.streams import CameraLease
from boxmot_platform.incidents.config import IncidentConfig
from boxmot_platform.incidents.rules import INCIDENT_TYPES, identity, zone_identity, zone_spec


class IncidentConflict(RuntimeError):
    """The submitted rule revision or available storage capacity has changed."""


def _json(value: Any) -> Any:
    from psycopg.types.json import Jsonb

    return Jsonb(value)


def _zone(row: dict[str, Any]) -> dict[str, Any]:
    """Apply current rule defaults without rewriting historical incident snapshots."""
    return {
        "type": "dwell",
        "notification_sound": False,
        **row["spec"],
        "camera_id": row["camera_id"],
        "revision": row["revision"],
        "created_at": row["created_at"].isoformat(),
        "updated_at": row["updated_at"].isoformat(),
    }


def _event(row: dict[str, Any]) -> dict[str, Any]:
    return {
        **row["payload"],
        "created_at": row["created_at"].isoformat(),
        "acknowledged_at": row["acknowledged_at"].isoformat() if row["acknowledged_at"] else None,
    }


def _validate_event(event: dict[str, Any]) -> None:
    """Require the evidence shape for the rule that produced this incident."""
    kind, zone = event.get("type"), event.get("zone")
    if (
        not isinstance(kind, str)
        or kind not in INCIDENT_TYPES
        or not isinstance(zone, dict)
        or kind != zone.get("type", "dwell")
    ):
        raise ValueError("Incident type must match its rule snapshot.")
    for field in ("captured_at_unix_s", "started_at_unix_s", "timestamp_s", "dwell_seconds"):
        value = event.get(field)
        if type(value) not in (int, float) or not math.isfinite(value):
            raise ValueError("Incident timing metadata must be finite.")
    if event["dwell_seconds"] < 0:
        raise ValueError("Incident duration must be nonnegative.")
    if type(event.get("generation")) is not int or event["generation"] < 1:
        raise ValueError("Incident generation must be a positive integer.")
    visit_fields = {"visit_dwell_seconds", "visit_last_seen_at_unix_s", "visit_status"}
    if kind in {"dwell", "occupancy"}:
        if (
            event.get("visit_dwell_seconds") != event["dwell_seconds"]
            or event.get("visit_last_seen_at_unix_s") != event["captured_at_unix_s"]
            or event.get("visit_status") != "active"
            or event["dwell_seconds"] < zone["dwell_seconds"]
        ):
            raise ValueError("Duration incidents require their active visit at the original trigger.")
    elif visit_fields.intersection(event) or event["dwell_seconds"] != 0:
        raise ValueError("Instantaneous incidents do not contain ongoing visit timing.")
    if kind == "occupancy":
        count, threshold, tracks = event.get("count"), event.get("count_threshold"), event.get("tracks")
        if (
            any(event.get(field) is not None for field in ("track", "track_id", "class_id", "support_point"))
            or type(count) is not int
            or type(threshold) is not int
            or not 1 <= threshold <= count <= 4096
            or threshold != zone.get("count_threshold")
            or not isinstance(tracks, list)
            or len(tracks) != min(count, 32)
            or any(not isinstance(track, dict) for track in tracks)
            or type(event.get("evidence_truncated")) is not bool
            or event["evidence_truncated"] != (count > 32)
        ):
            raise ValueError("Occupancy incidents require a bounded snapshot of the observed count.")
    else:
        track, point = event.get("track"), event.get("support_point")
        if (
            not isinstance(track, dict)
            or type(event.get("track_id")) is not int
            or type(event.get("class_id")) is not int
            or event["track_id"] != track.get("track_id")
            or event["class_id"] != track.get("class_id")
            or not isinstance(point, (list, tuple))
            or len(point) != 2
            or any(type(value) not in (int, float) or not math.isfinite(value) for value in point)
        ):
            raise ValueError("A tracked incident requires its observed object and centroid.")
    if kind == "line_crossing" and (
        not isinstance(event.get("direction"), str)
        or event["direction"] not in {"a_to_b", "b_to_a"}
        or zone.get("direction") not in {"both", event.get("direction")}
    ):
        raise ValueError("Line-crossing direction must match the configured rule.")


class IncidentStore:
    """Bounded concurrent management access and ownership-fenced worker writes."""

    def __init__(self, database_url_env: str) -> None:
        self.database_url_env = database_url_env
        self._closed = threading.Event()
        self._slots = threading.BoundedSemaphore(8)
        with connect(database_url_env) as db:
            ensure_schema(db)

    @contextmanager
    def _connection(self) -> Iterator[Any]:
        if self._closed.is_set():
            raise RuntimeError("Incident store is closed.")
        if not self._slots.acquire(timeout=2):
            raise IncidentConflict("Incident store is busy; retry shortly.")
        try:
            with connect(self.database_url_env) as db, db.transaction():
                yield db
        finally:
            self._slots.release()

    def close(self) -> None:
        """Refuse new work; individual requests own their connections."""
        self._closed.set()

    def configure(self, camera_id: str, config: IncidentConfig, *, ownership: CameraLease) -> None:
        """Persist this camera's retention policy under the current writer fence."""
        identity(camera_id, "Camera ID")
        if camera_id != ownership.camera_id:
            raise ValueError("Incident policy belongs to another camera.")
        with self._connection() as db:
            ownership.guard(db)
            lock_incidents(db, camera_id)
            db.execute(
                "INSERT INTO boxmot_attributes.incident_policies(camera_id,config) VALUES(%s,%s) "
                "ON CONFLICT(camera_id) DO UPDATE SET config=excluded.config",
                (camera_id, _json(asdict(config))),
            )
            prune_incidents(db, camera_id)

    def list_zones(self, camera_id: str) -> list[dict[str, Any]]:
        """Return the bounded rule set for a single authorized camera."""
        identity(camera_id, "Camera ID")
        with self._connection() as db:
            return [
                _zone(row)
                for row in db.execute(
                    "SELECT * FROM boxmot_attributes.incident_zones WHERE camera_id=%s ORDER BY id LIMIT 64",
                    (camera_id,),
                ).fetchall()
            ]

    def save_zone(self, camera_id: str, body: dict[str, Any]) -> dict[str, Any]:
        """Create a zone or replace its complete specification with an optimistic revision."""
        identity(camera_id, "Camera ID")
        spec = zone_spec(body)
        with self._connection() as db:
            lock_incidents(db, camera_id)
            row = db.execute(
                "SELECT revision FROM boxmot_attributes.incident_zones WHERE camera_id=%s AND id=%s FOR UPDATE",
                (camera_id, spec["id"]),
            ).fetchone()
            if row is None:
                if "revision" in body:
                    raise IncidentConflict("Zone no longer exists; reload before saving.")
                count = db.execute(
                    "SELECT count(*) AS n FROM boxmot_attributes.incident_zones WHERE camera_id=%s", (camera_id,)
                ).fetchone()["n"]
                if count >= 64:
                    raise IncidentConflict("This camera has reached its 64-zone limit.")
                row = db.execute(
                    "INSERT INTO boxmot_attributes.incident_zones(camera_id,id,spec) VALUES(%s,%s,%s) RETURNING *",
                    (camera_id, spec["id"], _json(spec)),
                ).fetchone()
            else:
                if body.get("revision") != row["revision"]:
                    raise IncidentConflict("Zone changed; reload before saving.")
                row = db.execute(
                    "UPDATE boxmot_attributes.incident_zones SET spec=%s,"
                    "revision=nextval('boxmot_attributes.incident_zone_revision'),updated_at=clock_timestamp() "
                    "WHERE camera_id=%s AND id=%s RETURNING *",
                    (_json(spec), camera_id, spec["id"]),
                ).fetchone()
        return _zone(row)

    def delete_zone(self, camera_id: str, zone_id: str, revision: int) -> None:
        """Delete only the reviewed rule revision; historical incidents retain their snapshot."""
        identity(camera_id, "Camera ID")
        zone_identity(zone_id)
        if type(revision) is not int or revision < 1:
            raise ValueError("Zone revision must be a positive integer.")
        with self._connection() as db:
            lock_incidents(db, camera_id)
            if not db.execute(
                "DELETE FROM boxmot_attributes.incident_zones WHERE camera_id=%s AND id=%s AND revision=%s",
                (camera_id, zone_id, revision),
            ).rowcount:
                raise IncidentConflict("Zone changed or no longer exists; reload before deleting.")

    def publish(self, event: dict[str, Any], image: bytes, *, ownership: CameraLease) -> bool:
        """Atomically store one original event image, ignoring retries and obsolete rules."""
        camera_id = identity(event.get("camera_id"), "Camera ID")
        identity(event.get("id"), "Incident ID")
        zone_identity(event.get("zone_id"))
        identity(event.get("session_id"), "Session ID")
        if camera_id != ownership.camera_id:
            raise ValueError("Incident belongs to another camera.")
        _validate_event(event)
        if not isinstance(image, bytes) or not image.startswith(b"\xff\xd8"):
            raise ValueError("An incident requires JPEG evidence.")
        encoded = json.dumps(event, allow_nan=False, separators=(",", ":")).encode()
        size = len(encoded) + len(image)
        if len(encoded) > 65536 or size > 4 * 1024 * 1024:
            return False
        with self._connection() as db:
            ownership.guard(db, event["session_id"])
            lock_incidents(db, camera_id)
            row = db.execute(
                "SELECT * FROM boxmot_attributes.incident_zones WHERE camera_id=%s AND id=%s FOR SHARE",
                (camera_id, event["zone_id"]),
            ).fetchone()
            if row is None or row["revision"] != event["zone_revision"] or not row["spec"]["enabled"]:
                return False
            if event["zone"] != _zone(row):
                raise ValueError("Incident rule snapshot does not match the stored revision.")
            policy_row = db.execute(
                "SELECT config FROM boxmot_attributes.incident_policies WHERE camera_id=%s", (camera_id,)
            ).fetchone()
            if policy_row is None:
                return False
            policy = IncidentConfig(**policy_row["config"])
            if not policy.enabled or size > policy.max_bytes:
                return False
            inserted = db.execute(
                "INSERT INTO boxmot_attributes.incidents(camera_id,id,payload,image,size) VALUES(%s,%s,%s,%s,%s) "
                "ON CONFLICT(camera_id,id) DO NOTHING RETURNING id",
                (camera_id, event["id"], _json(event), image, size),
            ).fetchone()
            prune_incidents(db, camera_id)
            return inserted is not None

    def needs_review_counts(self, camera_ids: list[str]) -> dict[str, int]:
        """Count retained unreviewed events without loading payloads or evidence."""
        for camera_id in camera_ids:
            identity(camera_id, "Camera ID")
        counts = {}
        for camera_id in sorted(set(camera_ids)):
            # Retention takes a camera lock; release it before reading the next camera.
            with self._connection() as db:
                prune_incidents(db, camera_id)
                row = db.execute(
                    "SELECT count(*) AS count FROM boxmot_attributes.incidents "
                    "WHERE camera_id=%s AND acknowledged_at IS NULL",
                    (camera_id,),
                ).fetchone()
                counts[camera_id] = row["count"]
        return counts

    def list_events(
        self, camera_id: str, state: str = "open", limit: int = 100, *, incident_type: str | None = None,
    ) -> list[dict[str, Any]]:
        """Read recent events without transferring evidence image bytes."""
        identity(camera_id, "Camera ID")
        if state not in {"open", "reviewed", "all"} or type(limit) is not int or not 1 <= limit <= 100:
            raise ValueError("Incident list requires state open/reviewed/all and a limit between 1 and 100.")
        if incident_type is not None and incident_type not in INCIDENT_TYPES:
            raise ValueError("Incident type must identify a supported alert rule.")
        review_filter = {
            "open": " AND acknowledged_at IS NULL",
            "reviewed": " AND acknowledged_at IS NOT NULL",
            "all": "",
        }[state]
        type_filter = " AND payload->>'type'=%s" if incident_type is not None else ""
        params = (camera_id, incident_type, limit) if incident_type is not None else (camera_id, limit)
        with self._connection() as db:
            prune_incidents(db, camera_id)
            return [
                _event(row)
                for row in db.execute(
                    "SELECT payload,created_at,acknowledged_at FROM boxmot_attributes.incidents WHERE camera_id=%s"
                    f"{review_filter}{type_filter} ORDER BY created_at DESC,id DESC LIMIT %s",
                    params,
                ).fetchall()
            ]

    def update_progress(self, updates: list[dict[str, Any]], *, ownership: CameraLease) -> int:
        """Advance observed visits without changing trigger evidence or acknowledgement.

        Updates are fenced to their original active stream session and generation.
        Terminal visits cannot resume, and old payloads without visit metadata are
        left intact. Retries with identical or older observations are harmless.
        """
        if not isinstance(updates, list) or len(updates) > 4096:
            raise ValueError("Incident progress requires a batch of at most 4096 updates.")
        if not updates:
            return 0
        for update in updates:
            camera_id = identity(update.get("camera_id"), "Camera ID")
            identity(update.get("id"), "Incident ID")
            identity(update.get("session_id"), "Session ID")
            if camera_id != ownership.camera_id:
                raise ValueError("Incident progress belongs to another camera.")
            if type(update.get("generation")) is not int or update["generation"] < 1:
                raise ValueError("Incident progress generation must be a positive integer.")
            for name in ("visit_dwell_seconds", "visit_last_seen_at_unix_s"):
                value = update.get(name)
                if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
                    raise ValueError("Incident progress timing must be finite and nonnegative.")
            if update.get("visit_status") not in {"active", "ended", "interrupted", "completed"}:
                raise ValueError("Incident progress status must be active, ended, interrupted or completed.")
        fields = ("visit_dwell_seconds", "visit_last_seen_at_unix_s", "visit_status")
        camera_id = ownership.camera_id
        changed = 0
        with self._connection() as db:
            for session_id in sorted({update["session_id"] for update in updates}):
                ownership.guard(db, session_id)
            lock_incidents(db, camera_id)
            prune_incidents(db, camera_id)
            rows = {
                row["id"]: row
                for row in db.execute(
                    "SELECT id,payload,octet_length(image) AS image_size FROM boxmot_attributes.incidents "
                    "WHERE camera_id=%s AND id=ANY(%s) FOR UPDATE",
                    (camera_id, [update["id"] for update in updates]),
                ).fetchall()
            }
            for update in updates:
                row = rows.get(update["id"])
                if row is None:
                    continue
                payload = row["payload"]
                if (
                    any(name not in payload for name in fields)
                    or payload["session_id"] != update["session_id"]
                    or payload["generation"] != update["generation"]
                    or payload["visit_status"] != "active"
                    or update["visit_dwell_seconds"] < max(payload["visit_dwell_seconds"], payload["dwell_seconds"])
                    or (
                        update["visit_status"] == "active"
                        and update["visit_dwell_seconds"] == payload["visit_dwell_seconds"]
                    )
                    or all(payload[name] == update[name] for name in fields)
                ):
                    continue
                payload = {**payload, **{name: update[name] for name in fields}}
                encoded = json.dumps(payload, allow_nan=False, separators=(",", ":")).encode()
                size = len(encoded) + row["image_size"]
                if len(encoded) > 65536 or size > 4 * 1024 * 1024:
                    continue
                db.execute(
                    "UPDATE boxmot_attributes.incidents SET payload=%s,size=%s WHERE camera_id=%s AND id=%s",
                    (_json(payload), size, camera_id, update["id"]),
                )
                row["payload"] = payload
                changed += 1
            prune_incidents(db, camera_id)
        return changed

    def get_event(self, camera_id: str, event_id: str) -> dict[str, Any]:
        """Read one event's metadata within its camera scope."""
        with self._connection() as db:
            return _event(self._get(db, camera_id, event_id))

    def _get(self, db: Any, camera_id: str, event_id: str, *, image: bool = False) -> dict[str, Any]:
        identity(camera_id, "Camera ID")
        identity(event_id, "Incident ID")
        prune_incidents(db, camera_id)
        fields = "payload,created_at,acknowledged_at" + (",image" if image else "")
        row = db.execute(
            f"SELECT {fields} FROM boxmot_attributes.incidents WHERE camera_id=%s AND id=%s", (camera_id, event_id)
        ).fetchone()
        if row is None:
            raise KeyError("Incident is unavailable or its retention period has ended.")
        return row

    def acknowledge(self, camera_id: str, event_id: str) -> dict[str, Any]:
        """Acknowledge idempotently; keep the first acknowledgement timestamp."""
        with self._connection() as db:
            self._get(db, camera_id, event_id)
            row = db.execute(
                "UPDATE boxmot_attributes.incidents SET acknowledged_at=COALESCE(acknowledged_at,clock_timestamp()) "
                "WHERE camera_id=%s AND id=%s RETURNING payload,created_at,acknowledged_at",
                (camera_id, event_id),
            ).fetchone()
            return _event(row)

    def evidence(self, camera_id: str, event_id: str) -> tuple[bytes, dict[str, Any]]:
        """Return the exact retained event image plus its original/encoded dimensions."""
        with self._connection() as db:
            row = self._get(db, camera_id, event_id, image=True)
            return bytes(row["image"]), _event(row)
