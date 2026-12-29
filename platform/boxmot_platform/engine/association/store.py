"""Fenced observation admission and atomic, restartable association batches."""

from __future__ import annotations

import json
import math
from typing import Any
from uuid import uuid4

from boxmot_platform.association.limits import (
    MAX_EMBEDDING_DIMENSIONS,
    MAX_OBSERVATION_BYTES,
    MAX_OBSERVATION_TRACKS,
)
from boxmot_platform.attributes.database import connect, ensure_schema, prune_association
from boxmot_platform.attributes.streams import CameraLease
from boxmot_platform.engine.incidents.ground_store import GroundIncidentBatch, prune_ground_incidents

_LOCK_NAMESPACE = 1095979855
_MAX_STATE_BYTES = 8388608
_ASSIGNMENT_LOCAL_FIELDS = ("group_id", "calibration_epoch", "camera_id", "session_id", "generation", "track_id")
_ASSIGNMENT_FIXED_FIELDS = (
    *_ASSIGNMENT_LOCAL_FIELDS,
    "calibration_version", "global_id", "first_seen", "first_timestamp_s", "confirmed_at", "confirmed_timestamp_s",
)


def _assignment_key(value: dict[str, Any]) -> tuple[Any, ...]:
    """Identify a time-scoped binding without replacing an earlier segment."""
    return tuple(value[name] for name in (*_ASSIGNMENT_LOCAL_FIELDS, "confirmed_timestamp_s"))


def _merge_assignment(previous: dict[str, Any], value: dict[str, Any]) -> dict[str, Any]:
    """Extend an open interval or freeze it; published interval identities are immutable."""
    if any(previous[name] != value[name] for name in _ASSIGNMENT_FIXED_FIELDS):
        raise RuntimeError("Association attempted to replace an already confirmed global identity or interval.")
    if previous["ended_timestamp_s"] is not None:
        if any(previous[name] != value[name] for name in ("last_seen", "last_timestamp_s", "ended_timestamp_s")):
            raise RuntimeError("Association attempted to advance or reopen a closed identity interval.")
        return previous
    if value["ended_timestamp_s"] is not None:
        # A contradiction may withdraw an uncorroborated tail. Its last good
        # observation is explicit; never extend that tail with GREATEST.
        return value
    return {
        **value,
        "last_seen": max(previous["last_seen"], value["last_seen"]),
        "last_timestamp_s": max(previous["last_timestamp_s"], value["last_timestamp_s"]),
    }


def _json(value: Any) -> Any:
    from psycopg.types.json import Jsonb

    return Jsonb(value)


def _validate(payload: dict[str, Any]) -> int:
    """Reject malformed or unbounded messages before entering a transaction."""
    if not isinstance(payload, dict):
        raise ValueError("Association observation must be an object.")
    for key in ("camera_id", "session_id"):
        if not isinstance(payload.get(key), str) or not 1 <= len(payload[key]) <= 128:
            raise ValueError(f"Association {key} must be a bounded identity.")
    for key in ("generation", "sequence", "width", "height"):
        if type(payload.get(key)) is not int or not 0 <= payload[key] <= 2**53:
            raise ValueError(f"Association {key} must be a nonnegative integer.")
    if not 1 <= payload["width"] <= 16384 or not 1 <= payload["height"] <= 16384:
        raise ValueError("Association frame dimensions are outside supported bounds.")
    for key in ("observed_at", "timestamp_s", "timing_uncertainty_s"):
        value = payload.get(key)
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            raise ValueError(f"Association {key} must be finite.")
    if payload["timing_uncertainty_s"] < 0 or payload.get("clock_source") != "decoder_receipt":
        raise ValueError("Association timing metadata is invalid.")
    tracks = payload.get("tracks")
    if not isinstance(tracks, list) or len(tracks) > MAX_OBSERVATION_TRACKS:
        raise ValueError(f"Association observations support at most {MAX_OBSERVATION_TRACKS} tracks.")
    identifiers = set()
    for track in tracks:
        if not isinstance(track, dict) or type(track.get("track_id")) is not int:
            raise ValueError("Association tracks require integer local identities.")
        if track["track_id"] in identifiers or not 0 <= track["track_id"] <= 2**53:
            raise ValueError("Association local identities must be unique and nonnegative.")
        identifiers.add(track["track_id"])
        if type(track.get("class_id")) is not int or not 0 <= track["class_id"] <= 100000:
            raise ValueError("Association tracks require bounded integer class identities.")
        geometry = track.get("geometry")
        expected = {"aabb": 4, "obb": 5}.get(track.get("geometry_mode"))
        if expected is None or not isinstance(geometry, list) or len(geometry) != expected:
            raise ValueError("Association track geometry is invalid.")
        numeric = [*geometry, track.get("confidence")]
        if any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) for v in numeric):
            raise ValueError("Association track measurements must be finite.")
        if not 0 <= track["confidence"] <= 1:
            raise ValueError("Association track confidence must be between zero and one.")
        if "embedding" in track:
            embedding = track["embedding"]
            model = track.get("embedding_model")
            if not isinstance(embedding, list) or not 1 <= len(embedding) <= MAX_EMBEDDING_DIMENSIONS:
                raise ValueError(f"Association appearance vectors must contain 1 to {MAX_EMBEDDING_DIMENSIONS} values.")
            if any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) for v in embedding):
                raise ValueError("Association appearance vectors must be finite.")
            if not isinstance(model, str) or not 1 <= len(model) <= 256:
                raise ValueError("Association appearance vectors require a bounded model identity.")
    size = len(json.dumps(payload, allow_nan=False, separators=(",", ":")).encode())
    if size > MAX_OBSERVATION_BYTES:
        raise ValueError("Association observation exceeds 1 MiB.")
    return size


class AssociationStore:
    """One producer connection, with durable deduplication beyond consumption."""

    def __init__(self, database_url_env: str) -> None:
        self.db = connect(database_url_env)
        try:
            ensure_schema(self.db)
        except BaseException:
            self.db.close()
            raise

    def close(self) -> None:
        """Close the producer connection; committed observations remain queued."""
        self.db.close()

    def publish(self, payload: dict[str, Any], *, ownership: CameraLease, limits: dict[str, Any]) -> dict[str, Any]:
        """Admit one observation without waiting for another camera or worker.

        Admission is bounded and can evict oldest unprocessed messages. A retry
        after a lost commit response never inserts the same sequence twice.
        """
        size = _validate(payload)
        if payload["camera_id"] != ownership.camera_id:
            raise ValueError("Association publisher cannot write for another camera.")
        max_rows, max_bytes = int(limits["max_queue_rows"]), int(limits["max_queue_bytes"])
        max_age = float(limits["max_lag_s"])
        if max_rows < 1 or max_bytes < 1 or not math.isfinite(max_age) or max_age <= 0:
            raise ValueError("Association queue limits must be positive.")
        with self.db.transaction():
            ownership.guard(self.db, payload["session_id"])
            inserted = self.db.execute(
                """INSERT INTO boxmot_attributes.association_publishers AS p
                (camera_id,session_id,generation,sequence) VALUES (%s,%s,%s,%s)
                ON CONFLICT(camera_id,session_id,generation) DO UPDATE
                SET sequence=excluded.sequence,updated_at=clock_timestamp()
                WHERE excluded.sequence>p.sequence RETURNING sequence""",
                tuple(payload[k] for k in ("camera_id", "session_id", "generation", "sequence")),
            ).fetchone()
            if inserted is None:
                return {"queued": 0, "dropped": 0, "reason": "duplicate"}
            now = float(self.db.execute("SELECT extract(epoch FROM clock_timestamp()) AS now").fetchone()["now"])
            if payload["observed_at"] < now - max_age or payload["observed_at"] > now + max_age:
                return {"queued": 0, "dropped": 1, "reason": "invalid_time"}
            if size > max_bytes:
                return {"queued": 0, "dropped": 1, "reason": "queue_size"}
            groups = self.db.execute(
                """SELECT g.id,g.active_version,COALESCE((SELECT max(h.id)
                  FROM boxmot_attributes.calibration_history h WHERE h.group_id=g.id),0) AS epoch
                FROM boxmot_attributes.calibration_groups g WHERE g.active_version IS NOT NULL
                AND g.camera_ids ? %s ORDER BY g.id FOR SHARE OF g""",
                (payload["camera_id"],),
            ).fetchall()
            if len(groups) != 1:
                return {"queued": 0, "dropped": 1, "reason": "no_calibration" if not groups else "ambiguous_group"}
            group = groups[0]
            queued = self.db.execute(
                """INSERT INTO boxmot_attributes.association_observations
                (group_id,calibration_version,calibration_epoch,camera_id,session_id,generation,sequence,
                 observed_at,payload,size)
                VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,octet_length(%s::jsonb::text)) RETURNING id""",
                (
                    group["id"],
                    group["active_version"],
                    group["epoch"],
                    payload["camera_id"],
                    payload["session_id"],
                    payload["generation"],
                    payload["sequence"],
                    payload["observed_at"],
                    _json(payload),
                    _json(payload),
                ),
            ).fetchone()
            removed = self.db.execute(
                """DELETE FROM boxmot_attributes.association_observations WHERE id IN (
                SELECT id FROM (SELECT id,created_at,row_number() OVER(ORDER BY id DESC) AS position,
                  sum(size) OVER(ORDER BY id DESC) AS bytes
                  FROM boxmot_attributes.association_observations WHERE camera_id=%s) q
                WHERE position>%s OR bytes>%s OR created_at<clock_timestamp()-%s*interval '1 second')
                RETURNING id""",
                (payload["camera_id"], max_rows, max_bytes, max_age),
            ).fetchall()
            accepted = queued["id"] not in {row["id"] for row in removed}
            return {"queued": int(accepted), "dropped": len(removed), "reason": "queued" if accepted else "queue_size"}


class AssociationWorker:
    """A session advisory lock fences one active worker across all camera groups.

    Each batch locks the calibration pointer while computing, then commits
    state, assignments and observation deletion together. A crash rolls the
    entire batch back, and the next owner resumes from the previous state.
    """

    def __init__(self, config: Any, *, engine: Any = None) -> None:
        if engine is None:
            from boxmot_platform.association.engine import AssociationEngine

            engine = AssociationEngine(config.algorithm)
        self.engine, self.config = engine, config
        self.owner_id = uuid4().hex
        self.db = connect(config.database_url_env)
        self.owned = False
        self.last_prune = 0.0
        try:
            ensure_schema(self.db)
        except BaseException:
            self.db.close()
            raise

    def close(self) -> None:
        """Release ownership only after all transactions have completed."""
        self.db.close()
        self.owned = False

    def acquire(self) -> bool:
        """Try ownership once; standbys remain healthy and retry later."""
        if not self.owned:
            self.owned = bool(
                self.db.execute("SELECT pg_try_advisory_lock(%s,1) AS owned", (_LOCK_NAMESPACE,)).fetchone()["owned"]
            )
        return self.owned

    def _heartbeat(self, status: str, metrics: dict[str, Any]) -> None:
        policy = {
            name: getattr(self.config, name)
            for name in ("max_lag_s", "retention_days", "max_assignments", "max_assignment_bytes")
        }
        self.db.execute(
            """INSERT INTO boxmot_attributes.association_service(id,owner_id,status,metrics,policy)
            VALUES (1,%s,%s,%s,%s) ON CONFLICT(id) DO UPDATE SET owner_id=excluded.owner_id,
            heartbeat=clock_timestamp(),status=excluded.status,metrics=excluded.metrics,policy=excluded.policy""",
            (self.owner_id, status, _json(metrics), _json(policy)),
        )

    def step(self) -> dict[str, Any]:
        """Process one bounded page per active group and return operational metrics."""
        import time

        if not self.acquire():
            return {"status": "standby", "processed": 0}
        groups = self.db.execute(
            "SELECT id FROM boxmot_attributes.calibration_groups WHERE active_version IS NOT NULL ORDER BY id LIMIT 129"
        ).fetchall()
        metrics: dict[str, Any] = {"processed": 0, "stale_dropped": 0, "groups": min(len(groups), 128)}
        status = "running" if groups else "waiting_for_calibration"
        if len(groups) > 128:
            status = "group_capacity"
        for group in groups[:128]:
            result = self._group(group["id"])
            for key, value in result.items():
                if isinstance(value, (int, float)):
                    metrics[key] = metrics.get(key, 0) + value
        if metrics.get("ambiguous_groups"):
            status = "ambiguous_groups"
        elif metrics.get("invalid_calibration"):
            status = "invalid_calibration"
        elif metrics.get("state_capacity_reset"):
            status = "capacity_limited"
        # Invalidation must remove queued messages even if a group has no active version.
        with self.db.transaction():
            metrics["stale_dropped"] += self.db.execute(
                """DELETE FROM boxmot_attributes.association_observations WHERE id IN (
                SELECT q.id FROM boxmot_attributes.association_observations q
                JOIN boxmot_attributes.calibration_groups g ON g.id=q.group_id
                WHERE g.active_version IS NULL OR q.calibration_version<>g.active_version
                ORDER BY q.id LIMIT 1000)"""
            ).rowcount
            self._heartbeat(status, metrics)
            if time.monotonic() - self.last_prune > 5:
                metrics["retention_deleted"] = prune_association(self.db)
                for row in self.db.execute(
                    "SELECT DISTINCT group_id FROM boxmot_attributes.ground_incidents LIMIT 128"
                ):
                    metrics["retention_deleted"] += prune_ground_incidents(self.db, row["group_id"])
                self.last_prune = time.monotonic()
        return {"status": status, **metrics}

    def _group(self, group_id: str) -> dict[str, Any]:
        with self.db.transaction():
            group = self.db.execute(
                """SELECT g.*,COALESCE((SELECT max(h.id) FROM boxmot_attributes.calibration_history h
                WHERE h.group_id=g.id),0) AS epoch FROM boxmot_attributes.calibration_groups g
                WHERE g.id=%s FOR SHARE OF g""",
                (group_id,),
            ).fetchone()
            if not group or not group["active_version"]:
                return {}
            overlapping = self.db.execute(
                """SELECT count(*) AS count FROM boxmot_attributes.calibration_groups
                WHERE id<>%s AND active_version IS NOT NULL AND camera_ids ?| %s""",
                (group_id, group["camera_ids"]),
            ).fetchone()["count"]
            if overlapping:
                dropped = self.db.execute(
                    "DELETE FROM boxmot_attributes.association_observations WHERE id IN "
                    "(SELECT id FROM boxmot_attributes.association_observations WHERE group_id=%s LIMIT 1000)",
                    (group_id,),
                ).rowcount
                return {"ambiguous_groups": 1, "stale_dropped": dropped}
            version = self.db.execute(
                "SELECT document,report,status FROM boxmot_attributes.calibration_versions WHERE id=%s",
                (group["active_version"],),
            ).fetchone()
            if version["status"] != "valid" or not version["report"] or not version["report"].get("accepted"):
                return {"invalid_calibration": 1}
            now = float(self.db.execute("SELECT extract(epoch FROM clock_timestamp()) AS now").fetchone()["now"])
            dropped = self.db.execute(
                """DELETE FROM boxmot_attributes.association_observations WHERE id IN (
                SELECT id FROM boxmot_attributes.association_observations WHERE group_id=%s AND
                (calibration_epoch<>%s OR calibration_version<>%s OR observed_at<%s OR observed_at>%s) LIMIT 1000)""",
                (
                    group_id,
                    group["epoch"],
                    group["active_version"],
                    now - self.config.max_lag_s,
                    now + self.config.max_lag_s,
                ),
            ).rowcount
            rows = self.db.execute(
                """WITH page AS (SELECT id,observed_at,camera_id,sequence,size
                FROM boxmot_attributes.association_observations WHERE group_id=%s
                AND calibration_epoch=%s AND observed_at<=%s ORDER BY observed_at,camera_id,sequence,id LIMIT %s),
                bounded AS (SELECT id,sum(size) OVER(ORDER BY observed_at,camera_id,sequence,id) AS bytes FROM page)
                SELECT q.id,q.payload FROM bounded b JOIN boxmot_attributes.association_observations q USING(id)
                WHERE b.bytes<=8388608 ORDER BY q.observed_at,q.camera_id,q.sequence,q.id""",
                (group_id, group["epoch"], now - self.config.reorder_delay_s, self.config.batch_size),
            ).fetchall()
            old = self.db.execute(
                "SELECT * FROM boxmot_attributes.association_states WHERE group_id=%s", (group_id,)
            ).fetchone()
            state = old["state"] if old and old["calibration_epoch"] == group["epoch"] else {}
            if not rows and old and old["calibration_epoch"] == group["epoch"]:
                return {"stale_dropped": dropped}
            calibration = {
                "group_id": group_id,
                "version_id": group["active_version"],
                "epoch": group["epoch"],
                "document": version["document"],
                "report": version["report"],
            }
            keys = {
                (
                    row["payload"]["camera_id"],
                    row["payload"]["session_id"],
                    row["payload"]["generation"],
                    track["track_id"],
                )
                for row in rows
                for track in row["payload"]["tracks"]
            }
            if keys:
                calibration["prior_assignments"] = self.db.execute(
                    """SELECT DISTINCT ON(a.camera_id,a.session_id,a.generation,a.track_id) a.*
                    FROM boxmot_attributes.association_assignments a
                    JOIN jsonb_to_recordset(%s) AS k(camera_id text,session_id text,generation bigint,track_id bigint)
                    USING(camera_id,session_id,generation,track_id)
                    WHERE group_id=%s AND calibration_epoch=%s
                    ORDER BY a.camera_id,a.session_id,a.generation,a.track_id,a.confirmed_timestamp_s DESC""",
                    (
                        _json([dict(zip(("camera_id", "session_id", "generation", "track_id"), key)) for key in keys]),
                        group_id,
                        group["epoch"],
                    ),
                ).fetchall()
            ground = GroundIncidentBatch(self.db, group)
            if ground.active:
                state, assignments, metrics = self.engine.process(
                    state, [row["payload"] for row in rows], calibration, observer=ground.observe,
                )
            else:
                state, assignments, metrics = self.engine.process(state, [row["payload"] for row in rows], calibration)
            if len(json.dumps(state, allow_nan=False).encode()) > _MAX_STATE_BYTES:
                # Buffered ground events and partial matches must both be
                # discarded when the association capacity fence rejects a batch.
                state, assignments = {}, []
                metrics = {**metrics, "state_capacity_reset": 1}
                self.db.execute("DELETE FROM boxmot_attributes.ground_incident_states WHERE group_id=%s", (group_id,))
            else:
                ground.finish()
            self._assignments(assignments, group["epoch"])
            self.db.execute(
                """INSERT INTO boxmot_attributes.association_states
                (group_id,calibration_version,calibration_epoch,state,metrics) VALUES (%s,%s,%s,%s,%s)
                ON CONFLICT(group_id) DO UPDATE SET calibration_version=excluded.calibration_version,
                calibration_epoch=excluded.calibration_epoch,state=excluded.state,metrics=excluded.metrics,
                updated_at=clock_timestamp()""",
                (group_id, group["active_version"], group["epoch"], _json(state), _json(metrics)),
            )
            self.db.execute(
                "DELETE FROM boxmot_attributes.association_observations WHERE id=ANY(%s)",
                ([row["id"] for row in rows],),
            )
            return {**metrics, "processed": len(rows), "stale_dropped": dropped}

    def _assignments(self, assignments: list[dict[str, Any]], epoch: int) -> None:
        """Commit disjoint identity intervals atomically, retaining earlier evidence."""
        latest: dict[tuple[Any, ...], dict[str, Any]] = {}
        for assignment in assignments:
            value = {**assignment, "calibration_epoch": epoch}
            times = [value[name] for name in (
                "first_seen", "last_seen", "confirmed_at", "first_timestamp_s", "last_timestamp_s",
                "confirmed_timestamp_s",
            )]
            ended = value["ended_timestamp_s"]
            if ended is not None:
                times.append(ended)
            if (
                not all(type(item) in (float, int) and math.isfinite(item) for item in times)
                or not 0 <= value["first_timestamp_s"] <= value["confirmed_timestamp_s"] <= value["last_timestamp_s"]
                or not value["first_seen"] <= value["confirmed_at"] <= value["last_seen"]
                or (ended is not None and ended <= value["last_timestamp_s"])
            ):
                raise RuntimeError("Association identity interval has invalid time bounds.")
            key = _assignment_key(value)
            latest[key] = _merge_assignment(latest[key], value) if key in latest else value
        if not latest:
            return
        with self.db.transaction():
            # Only intervals that can overlap this batch are read. The worker
            # owns the database association lease; row locks also fence updates
            # to existing intervals throughout validation and both writes.
            existing = self.db.execute(
                """WITH changed AS (
                SELECT group_id,calibration_epoch,camera_id,session_id,generation,track_id,
                       min(confirmed_timestamp_s) AS first_start
                FROM jsonb_to_recordset(%s) AS r(group_id text,calibration_epoch bigint,camera_id text,
                  session_id text,generation bigint,track_id bigint,confirmed_timestamp_s double precision)
                GROUP BY group_id,calibration_epoch,camera_id,session_id,generation,track_id)
                SELECT a.* FROM boxmot_attributes.association_assignments a JOIN changed k
                USING(group_id,calibration_epoch,camera_id,session_id,generation,track_id)
                WHERE a.ended_timestamp_s IS NULL OR a.ended_timestamp_s>=k.first_start FOR UPDATE OF a""",
                (_json(list(latest.values())),),
            ).fetchall()
            combined = {_assignment_key(row): row for row in existing}
            for key, value in latest.items():
                if key in combined:
                    latest[key] = _merge_assignment(combined[key], value)
                combined[key] = latest[key]
            intervals: dict[tuple[Any, ...], list[dict[str, Any]]] = {}
            for key, value in combined.items():
                intervals.setdefault(key[:-1], []).append(value)
            for values in intervals.values():
                ordered = sorted(values, key=lambda value: value["confirmed_timestamp_s"])
                if any(
                    old["ended_timestamp_s"] is None or old["ended_timestamp_s"] > new["confirmed_timestamp_s"]
                    for old, new in zip(ordered, ordered[1:])
                ):
                    raise RuntimeError("Association identity intervals must not overlap.")
            # Close old segments before inserting their replacements so the
            # partial unique index permits exactly one open local binding.
            for closed in (True, False):
                values = [value for value in latest.values() if (value["ended_timestamp_s"] is not None) == closed]
                if not values:
                    continue
                self.db.execute(
                    """INSERT INTO boxmot_attributes.association_assignments AS a
                    (group_id,calibration_version,calibration_epoch,camera_id,session_id,generation,track_id,
                     global_id,first_seen,last_seen,confirmed_at,first_timestamp_s,last_timestamp_s,
                     confirmed_timestamp_s,ended_timestamp_s)
                    SELECT group_id,calibration_version,calibration_epoch,camera_id,session_id,generation,track_id,
                     global_id,first_seen,last_seen,confirmed_at,first_timestamp_s,last_timestamp_s,
                     confirmed_timestamp_s,ended_timestamp_s
                    FROM jsonb_to_recordset(%s) AS r(group_id text,calibration_version text,calibration_epoch bigint,
                     camera_id text,session_id text,generation bigint,track_id bigint,global_id text,
                     first_seen double precision,last_seen double precision,confirmed_at double precision,
                     first_timestamp_s double precision,last_timestamp_s double precision,
                     confirmed_timestamp_s double precision,ended_timestamp_s double precision)
                    ON CONFLICT(group_id,calibration_epoch,camera_id,session_id,generation,track_id,
                                confirmed_timestamp_s) DO UPDATE
                    SET last_seen=excluded.last_seen,last_timestamp_s=excluded.last_timestamp_s,
                        ended_timestamp_s=excluded.ended_timestamp_s""",
                    (_json(values),),
                )


def read_association_status(db: Any, cameras: list[str]) -> dict[str, Any]:
    """Return bounded operational information restricted to monitor cameras."""
    service = db.execute(
        "SELECT status,metrics,extract(epoch FROM clock_timestamp()-heartbeat) AS age_s "
        "FROM boxmot_attributes.association_service WHERE id=1"
    ).fetchone()
    if not service:
        return {"available": False, "status": "not_started", "groups": []}
    groups = db.execute(
        """SELECT g.id,g.name,g.active_version,g.camera_ids,s.calibration_version,s.calibration_epoch,s.metrics,
        extract(epoch FROM clock_timestamp()-s.updated_at) AS age_s,
        (SELECT count(*) FROM boxmot_attributes.association_observations q WHERE q.group_id=g.id) AS queued
        FROM boxmot_attributes.calibration_groups g LEFT JOIN boxmot_attributes.association_states s ON s.group_id=g.id
        WHERE g.camera_ids <@ %s::jsonb ORDER BY g.id LIMIT 128""",
        (_json(cameras),),
    ).fetchall()
    age = float(service["age_s"])
    return {
        "available": age < 30,
        "status": service["status"] if age < 30 else "unavailable",
        "heartbeat_age_s": age,
        "metrics": service["metrics"],
        "groups": [{**row, "age_s": float(row["age_s"]) if row["age_s"] is not None else None} for row in groups],
    }


def read_track_assignments(
    db: Any,
    camera_id: str,
    session_id: str,
    generation: int,
    track_ids: list[int],
    timestamp_s: float | None = None,
    *,
    cameras: list[str] | None = None,
) -> dict[int, dict[str, Any]]:
    """Read historical camera-local mappings without applying a new epoch to old frames."""
    if not track_ids:
        return {}
    rows = db.execute(
        """SELECT DISTINCT ON(a.track_id) a.* FROM boxmot_attributes.association_assignments a
        JOIN boxmot_attributes.calibration_groups g ON g.id=a.group_id
        WHERE a.camera_id=%s AND a.session_id=%s AND a.generation=%s AND a.track_id=ANY(%s)
        AND (%s::double precision IS NULL OR %s BETWEEN confirmed_timestamp_s AND last_timestamp_s)
        AND (%s::double precision IS NULL OR ended_timestamp_s IS NULL OR %s<ended_timestamp_s)
        AND (%s::jsonb IS NULL OR g.camera_ids <@ %s::jsonb)
        AND a.last_seen>=extract(epoch FROM clock_timestamp())-86400*COALESCE(
          (SELECT (policy->>'retention_days')::integer FROM boxmot_attributes.association_service WHERE id=1),7)
        ORDER BY a.track_id,a.confirmed_timestamp_s DESC,a.last_seen DESC LIMIT 256""",
        (
            camera_id,
            session_id,
            generation,
            track_ids[:256],
            timestamp_s,
            timestamp_s,
            timestamp_s,
            timestamp_s,
            _json(cameras) if cameras is not None else None,
            _json(cameras) if cameras is not None else None,
        ),
    ).fetchall()
    return {row["track_id"]: row for row in rows}


def read_live_track_assignments(
    db: Any,
    camera_id: str,
    session_id: str,
    generation: int,
    track_ids: list[int],
    *,
    cameras: list[str] | None = None,
) -> dict[str, Any]:
    """Prove immutable live identities against the currently active calibration.

    Assignment observation times describe motion evidence, not identity expiry:
    a confirmed local track keeps its identity outside the overlap region and
    while the association worker is unavailable. The caller bounds how long an
    active-epoch proof can be cached. Historical evidence intervals stay intact.
    """
    groups = db.execute(
        """SELECT g.id AS group_id,g.active_version AS calibration_version,
        COALESCE((SELECT max(h.id) FROM boxmot_attributes.calibration_history h
          WHERE h.group_id=g.id),0) AS calibration_epoch
        FROM boxmot_attributes.calibration_groups g
        JOIN boxmot_attributes.calibration_versions v ON v.id=g.active_version
        WHERE g.camera_ids ? %s AND g.mode='overlapping'
          AND v.status='valid' AND v.report->>'accepted'='true'
          AND (%s::jsonb IS NULL OR g.camera_ids <@ %s::jsonb)
          AND NOT EXISTS(SELECT 1 FROM boxmot_attributes.calibration_groups other
            WHERE other.id<>g.id AND other.active_version IS NOT NULL AND other.camera_ids ? %s)
        LIMIT 2""",
        (
            camera_id,
            _json(cameras) if cameras is not None else None,
            _json(cameras) if cameras is not None else None,
            camera_id,
        ),
    ).fetchall()
    if len(groups) != 1:
        return {"calibration": None, "assignments": {}}
    calibration = groups[0]
    rows = db.execute(
        """SELECT a.* FROM boxmot_attributes.association_assignments a
        WHERE a.group_id=%s AND a.calibration_version=%s AND a.calibration_epoch=%s
          AND a.camera_id=%s AND a.session_id=%s AND a.generation=%s AND a.track_id=ANY(%s)
          AND a.ended_timestamp_s IS NULL
        LIMIT 256""",
        (
            calibration["group_id"],
            calibration["calibration_version"],
            calibration["calibration_epoch"],
            camera_id,
            session_id,
            generation,
            track_ids[:256],
        ),
    ).fetchall()
    return {"calibration": calibration, "assignments": {row["track_id"]: row for row in rows}}
