"""Durable group rules and ground evidence fenced by active calibration and revisions."""

from __future__ import annotations

import json
from typing import Any

from boxmot_platform.engine.incidents.store import IncidentConflict, _event, _json
from boxmot_platform.incidents.ground import (
    MAX_GAP_S,
    MAX_PENDING_EVENTS,
    GroundRuleCapacityError,
    GroundRuleEvaluator,
    confirmed_ground_points,
    ground_zone_spec,
)
from boxmot_platform.incidents.rules import INCIDENT_TYPES, identity, zone_identity

MAX_PENDING_PROGRESS = 4096


def _lock(db: Any, group_id: str) -> None:
    db.execute("SELECT pg_advisory_xact_lock(1196576580,hashtext(%s))", (group_id,))


def _group(db: Any, group_id: str, cameras: list[str]) -> dict[str, Any]:
    identity(group_id, "Camera group")
    row = db.execute(
        """SELECT g.*,v.status AS version_status,v.report,
        extract(epoch FROM statement_timestamp()) AS now,
        EXISTS(SELECT 1 FROM boxmot_attributes.calibration_groups other
          WHERE other.id<>g.id AND other.active_version IS NOT NULL AND other.camera_ids ?| ARRAY(
            SELECT jsonb_array_elements_text(g.camera_ids))) AS ambiguous,
        COALESCE((SELECT max(h.id) FROM boxmot_attributes.calibration_history h WHERE h.group_id=g.id),0) AS epoch
        FROM boxmot_attributes.calibration_groups g
        LEFT JOIN boxmot_attributes.calibration_versions v ON v.id=g.active_version
        WHERE g.id=%s AND g.camera_ids <@ %s::jsonb FOR SHARE OF g""",
        (group_id, _json(cameras)),
    ).fetchone()
    if row is None:
        raise KeyError("Camera group was not found for these cameras.")
    return row


def _zone(row: dict[str, Any]) -> dict[str, Any]:
    return {
        **row["spec"],
        "group_id": row["group_id"],
        "revision": row["revision"],
        "created_at": row["created_at"].isoformat(),
        "updated_at": row["updated_at"].isoformat(),
    }


def _interrupt_events(db: Any, group_id: str, zone_id: str) -> None:
    db.execute(
        """UPDATE boxmot_attributes.ground_incidents
               SET payload=jsonb_set(payload,'{visit_status}','"interrupted"'::jsonb)
               WHERE group_id=%s AND payload->>'zone_id'=%s AND payload->>'visit_status'='active'""",
        (group_id, zone_id),
    )


class GroundIncidentStore:
    """Reuse the incident service's bounded connection pool, with distinct group ownership."""

    def __init__(self, incident_store: Any) -> None:
        self.store = incident_store

    def list_zones(self, group_id: str, cameras: list[str]) -> list[dict[str, Any]]:
        with self.store._connection() as db:
            _group(db, group_id, cameras)
            return [
                _zone(row)
                for row in db.execute(
                    "SELECT * FROM boxmot_attributes.ground_incident_zones WHERE group_id=%s ORDER BY id LIMIT 64",
                    (group_id,),
                ).fetchall()
            ]

    def save_zone(self, group_id: str, cameras: list[str], body: dict[str, Any]) -> dict[str, Any]:
        spec = ground_zone_spec(body)
        with self.store._connection() as db:
            group = _group(db, group_id, cameras)
            if (
                group["ambiguous"]
                or group["mode"] != "overlapping"
                or group["version_status"] != "valid"
                or not group["report"]
                or not group["report"].get("accepted")
                or group["active_version"] != spec["calibration_version"]
                or group["epoch"] != spec["calibration_epoch"]
            ):
                raise IncidentConflict(
                    "Camera group calibration changed or is unavailable; reload the map before saving."
                )
            _lock(db, group_id)
            old = db.execute(
                "SELECT * FROM boxmot_attributes.ground_incident_zones WHERE group_id=%s AND id=%s",
                (group_id, spec["id"]),
            ).fetchone()
            if old is None:
                if "revision" in body:
                    raise IncidentConflict("Ground rule no longer exists; reload before saving.")
                count = db.execute(
                    "SELECT count(*) AS n FROM boxmot_attributes.ground_incident_zones WHERE group_id=%s", (group_id,)
                ).fetchone()["n"]
                if count >= 64:
                    raise IncidentConflict("This camera group has reached its 64-rule limit.")
                row = db.execute(
                    "INSERT INTO boxmot_attributes.ground_incident_zones(group_id,id,spec) "
                    "VALUES(%s,%s,%s) RETURNING *",
                    (group_id, spec["id"], _json(spec)),
                ).fetchone()
            else:
                if old["revision"] != body.get("revision"):
                    raise IncidentConflict("Ground rule changed; reload before saving.")
                _interrupt_events(db, group_id, spec["id"])
                row = db.execute(
                    "UPDATE boxmot_attributes.ground_incident_zones SET spec=%s,"
                    "revision=nextval('boxmot_attributes.incident_zone_revision'),updated_at=clock_timestamp() "
                    "WHERE group_id=%s AND id=%s RETURNING *",
                    (_json(spec), group_id, spec["id"]),
                ).fetchone()
            return _zone(row)

    def delete_zone(self, group_id: str, cameras: list[str], zone_id: str, revision: int) -> None:
        zone_identity(zone_id)
        if type(revision) is not int or not 1 <= revision < 2**63:
            raise ValueError("Ground rule revision must be a positive integer.")
        with self.store._connection() as db:
            _group(db, group_id, cameras)
            _lock(db, group_id)
            if not db.execute(
                "DELETE FROM boxmot_attributes.ground_incident_zones WHERE group_id=%s AND id=%s AND revision=%s",
                (group_id, zone_id, revision),
            ).rowcount:
                raise IncidentConflict("Ground rule changed or no longer exists; reload before deleting.")
            _interrupt_events(db, group_id, zone_id)

    def analytics(self, group_id: str, cameras: list[str]) -> dict[str, Any]:
        with self.store._connection() as db:
            group = _group(db, group_id, cameras)
            row = db.execute(
                "SELECT analytics FROM boxmot_attributes.ground_incident_states WHERE group_id=%s", (group_id,)
            ).fetchone()
            empty = {
                "group_id": group_id,
                "calibration_version": group["active_version"],
                "calibration_epoch": group["epoch"],
                "observed_at": None,
                "started_at": None,
                "rules": [],
                "status": "unavailable" if group["active_version"] else "uncalibrated",
            }
            if (
                group["ambiguous"]
                or group["version_status"] != "valid"
                or not group["report"]
                or not group["report"].get("accepted")
                or row is None
                or row["analytics"].get("calibration_version") != group["active_version"]
                or row["analytics"].get("calibration_epoch") != group["epoch"]
            ):
                return empty
            revisions = {
                row["id"]: row["revision"]
                for row in db.execute(
                    "SELECT id,revision FROM boxmot_attributes.ground_incident_zones WHERE group_id=%s",
                    (group_id,),
                ).fetchall()
            }
            return {
                **row["analytics"],
                "status": "capacity_limited"
                if row["analytics"].get("capacity_limited")
                else "ready"
                if row["analytics"].get("observed_at") is not None
                and 0 <= float(group["now"]) - row["analytics"]["observed_at"] <= 2
                else "stale",
                "rules": [item for item in row["analytics"]["rules"] if revisions.get(item["id"]) == item["revision"]],
            }

    def list_events(
        self, group_id: str, cameras: list[str], *, state: str = "open", incident_type: str | None = None
    ) -> list[dict[str, Any]]:
        if (
            state not in {"open", "reviewed", "all"}
            or incident_type is not None
            and incident_type not in INCIDENT_TYPES
        ):
            raise ValueError("Invalid ground incident filters.")
        with self.store._connection() as db:
            _group(db, group_id, cameras)
            return [
                _event(row)
                for row in db.execute(
                    """SELECT * FROM boxmot_attributes.ground_incidents WHERE group_id=%s
                AND (%s='all' OR (%s='open' AND acknowledged_at IS NULL)
                     OR (%s='reviewed' AND acknowledged_at IS NOT NULL))
                AND (%s::text IS NULL OR payload->>'type'=%s) ORDER BY created_at DESC,id LIMIT 100""",
                    (group_id, state, state, state, incident_type, incident_type),
                ).fetchall()
            ]

    def event(self, group_id: str, cameras: list[str], event_id: str, *, acknowledge: bool = False) -> dict[str, Any]:
        zone_identity(event_id)
        with self.store._connection() as db:
            _group(db, group_id, cameras)
            if acknowledge:
                row = db.execute(
                    "UPDATE boxmot_attributes.ground_incidents "
                    "SET acknowledged_at=COALESCE(acknowledged_at,clock_timestamp()) "
                    "WHERE group_id=%s AND id=%s RETURNING *",
                    (group_id, event_id),
                ).fetchone()
            else:
                row = db.execute(
                    "SELECT * FROM boxmot_attributes.ground_incidents WHERE group_id=%s AND id=%s", (group_id, event_id)
                ).fetchone()
            if row is None:
                raise KeyError("Ground incident was not found.")
            return _event(row)

    def needs_review_counts(self, cameras: list[str]) -> dict[str, int]:
        with self.store._connection() as db:
            return {
                row["group_id"]: row["n"]
                for row in db.execute(
                    """SELECT e.group_id,count(*) AS n FROM boxmot_attributes.ground_incidents e
                JOIN boxmot_attributes.calibration_groups g ON g.id=e.group_id
                WHERE e.acknowledged_at IS NULL AND g.camera_ids <@ %s::jsonb GROUP BY e.group_id""",
                    (_json(cameras),),
                ).fetchall()
            }


def prune_ground_incidents(db: Any, group_id: str) -> int:
    """Retain at most 5,000 events / 16 MiB / 30 days per group and end stale visits."""
    _lock(db, group_id)
    db.execute(
        """UPDATE boxmot_attributes.ground_incidents e
        SET payload=jsonb_set(payload,'{visit_status}','"interrupted"'::jsonb)
        FROM boxmot_attributes.calibration_groups g
        WHERE e.group_id=%s AND g.id=e.group_id AND e.payload->>'visit_status'='active'
        AND ((e.payload->>'visit_last_seen_at_unix_s')::double precision < extract(epoch FROM clock_timestamp())-2
             OR e.payload->>'calibration_version' IS DISTINCT FROM g.active_version
             OR (e.payload->>'calibration_epoch')::bigint IS DISTINCT FROM
                (SELECT max(h.id) FROM boxmot_attributes.calibration_history h WHERE h.group_id=g.id))""",
        (group_id,),
    )
    return db.execute(
        """DELETE FROM boxmot_attributes.ground_incidents WHERE group_id=%s AND id IN (
        SELECT id FROM (SELECT id,created_at,row_number() OVER(ORDER BY created_at DESC,id) AS position,
        sum(size) OVER(ORDER BY created_at DESC,id) AS bytes
        FROM boxmot_attributes.ground_incidents WHERE group_id=%s) q
        WHERE position>5000 OR bytes>16777216 OR created_at<clock_timestamp()-interval '30 days')""",
        (group_id, group_id),
    ).rowcount


class GroundIncidentBatch:
    """Run within the association transaction and its calibration/owner fences."""

    def __init__(self, db: Any, group: dict[str, Any]) -> None:
        self.db, self.group = db, group
        _lock(db, group["id"])
        self.zones = [
            _zone(row)
            for row in db.execute(
                "SELECT * FROM boxmot_attributes.ground_incident_zones WHERE group_id=%s ORDER BY id LIMIT 64",
                (group["id"],),
            ).fetchall()
        ]
        row = db.execute(
            "SELECT state FROM boxmot_attributes.ground_incident_states WHERE group_id=%s", (group["id"],)
        ).fetchone()
        self.active = any(
            zone["enabled"]
            and zone["calibration_version"] == group["active_version"]
            and zone["calibration_epoch"] == group["epoch"]
            for zone in self.zones
        )
        self.now = float(db.execute("SELECT extract(epoch FROM clock_timestamp()) AS now").fetchone()["now"])
        self.events: dict[str, dict[str, Any]] = {}
        self.progress: dict[str, dict[str, Any]] = {}
        self.event_bytes = 0
        self.capacity_limited = False
        self.evaluator = GroundRuleEvaluator(
            group["id"], group["active_version"], group["epoch"], row["state"] if row else None
        )

    def observe(self, state: dict[str, Any], frame: dict[str, Any]) -> None:
        """Evaluate every source frame, coalescing bounded writes until commit."""
        if self.capacity_limited:
            return
        # Queue retention may exceed the live ground window. Old queued
        # observations still help association, but cannot create fresh alerts
        # or bridge a period during which the group had no current evidence.
        if not -0.25 <= self.now - frame["observed_at"] <= MAX_GAP_S:
            self.evaluator.update(self.zones, [], frame["observed_at"])
            for event_id, progress in self.evaluator.progress.items():
                self.progress[event_id] = progress
            self.evaluator.progress.clear()
            if len(self.progress) > MAX_PENDING_PROGRESS:
                self._reset_capacity(frame["observed_at"])
            return
        try:
            self.evaluator.update(
                self.zones, confirmed_ground_points(state, frame["observed_at"]), frame["observed_at"]
            )
            for event in self.evaluator.events:
                self.events[event["id"]] = event
                self.event_bytes += len(json.dumps(event, allow_nan=False, separators=(",", ":")).encode())
            for event_id, progress in self.evaluator.progress.items():
                if self.progress.get(event_id, {}).get("visit_status", "active") == "active":
                    self.progress[event_id] = progress
            if (
                len(self.events) > MAX_PENDING_EVENTS
                or self.event_bytes > 8 * 1024 * 1024
                or len(self.progress) > MAX_PENDING_PROGRESS
            ):
                raise GroundRuleCapacityError("Ground incident batch evidence capacity exceeded.")
        except GroundRuleCapacityError:
            self._reset_capacity(frame["observed_at"])
        self.evaluator.events.clear()
        self.evaluator.progress.clear()

    def _reset_capacity(self, observed_at: float) -> None:
        """Discard partial evidence while allowing association processing to finish."""
        self.capacity_limited = True
        self.events.clear()
        self.progress.clear()
        self.evaluator = GroundRuleEvaluator(self.group["id"], self.group["active_version"], self.group["epoch"])
        self.evaluator.update(self.zones, [], observed_at)
        for rule in self.evaluator.state["rules"].values():
            rule["metrics"].update(count=None, capacity_limited=True)

    def _flush(self) -> None:
        """Write each new incident and each existing progress row at most once."""
        if self.capacity_limited:
            for zone in self.zones:
                _interrupt_events(self.db, self.group["id"], zone["id"])
            return
        for event_id, event in self.events.items():
            value = {**event, **self.progress.get(event_id, {})}
            self.db.execute(
                "INSERT INTO boxmot_attributes.ground_incidents(group_id,id,payload,size) "
                "VALUES(%s,%s,%s,octet_length(%s::jsonb::text)) ON CONFLICT(group_id,id) DO NOTHING",
                (self.group["id"], event_id, _json(value), _json(value)),
            )
        for event_id, progress in self.progress.items():
            if event_id in self.events:
                continue
            self.db.execute(
                "UPDATE boxmot_attributes.ground_incidents SET payload=payload || %s::jsonb,"
                "size=octet_length((payload || %s::jsonb)::text) WHERE group_id=%s AND id=%s "
                "AND payload->>'visit_status'='active'",
                (_json(progress), _json(progress), self.group["id"], event_id),
            )

    def finish(self) -> None:
        """Commit bounded evaluator state in the same transaction as observations."""
        if not self.active:
            self.db.execute(
                "DELETE FROM boxmot_attributes.ground_incident_states WHERE group_id=%s", (self.group["id"],)
            )
            return
        self._flush()
        encoded = json.dumps(self.evaluator.state, allow_nan=False, separators=(",", ":"))
        if len(encoded.encode()) > 8 * 1024 * 1024:
            raise RuntimeError("Ground incident state exceeds its bounded capacity.")
        self.db.execute(
            """INSERT INTO boxmot_attributes.ground_incident_states(group_id,state,analytics)
            VALUES(%s,%s,%s) ON CONFLICT(group_id) DO UPDATE SET state=excluded.state,analytics=excluded.analytics,
            updated_at=clock_timestamp()""",
            (
                self.group["id"],
                _json(self.evaluator.state),
                _json({**self.evaluator.snapshot(), "capacity_limited": self.capacity_limited}),
            ),
        )
        prune_ground_incidents(self.db, self.group["id"])
