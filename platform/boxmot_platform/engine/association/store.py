"""Fenced observation admission and atomic, restartable association batches."""

from __future__ import annotations

import json
import math
from typing import Any
from uuid import uuid4

from boxmot_platform.attributes.database import connect, ensure_schema, prune_association
from boxmot_platform.attributes.streams import CameraLease

_LOCK_NAMESPACE = 1095979855
_MAX_PAYLOAD_BYTES = 262144
_MAX_STATE_BYTES = 8388608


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
    if not isinstance(tracks, list) or len(tracks) > 256:
        raise ValueError("Association observations support at most 256 tracks.")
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
            if not isinstance(embedding, list) or not 1 <= len(embedding) <= 2048:
                raise ValueError("Association appearance vectors must contain 1 to 2048 values.")
            if any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) for v in embedding):
                raise ValueError("Association appearance vectors must be finite.")
            if not isinstance(model, str) or not 1 <= len(model) <= 256:
                raise ValueError("Association appearance vectors require a bounded model identity.")
    size = len(json.dumps(payload, allow_nan=False, separators=(",", ":")).encode())
    if size > _MAX_PAYLOAD_BYTES:
        raise ValueError("Association observation exceeds 256 KiB.")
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
                    """SELECT a.* FROM boxmot_attributes.association_assignments a
                    JOIN jsonb_to_recordset(%s) AS k(camera_id text,session_id text,generation bigint,track_id bigint)
                    USING(camera_id,session_id,generation,track_id)
                    WHERE group_id=%s AND calibration_epoch=%s""",
                    (
                        _json([dict(zip(("camera_id", "session_id", "generation", "track_id"), key)) for key in keys]),
                        group_id,
                        group["epoch"],
                    ),
                ).fetchall()
            state, assignments, metrics = self.engine.process(state, [row["payload"] for row in rows], calibration)
            if len(json.dumps(state, allow_nan=False).encode()) > _MAX_STATE_BYTES:
                # Do not commit partial matches from an over-capacity scene.
                state, assignments = {}, []
                metrics = {**metrics, "state_capacity_reset": 1}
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
        # One row per key within a statement; the engine can update a key several
        # times in one batch as new observations confirm and extend it.
        latest = {}
        for assignment in assignments:
            value = {**assignment, "calibration_epoch": epoch}
            key = tuple(value[k] for k in ("group_id", "camera_id", "session_id", "generation", "track_id"))
            latest[key] = value
        if not latest:
            return
        written = self.db.execute(
            """INSERT INTO boxmot_attributes.association_assignments AS a
            (group_id,calibration_version,calibration_epoch,camera_id,session_id,generation,track_id,
             global_id,first_seen,last_seen,confirmed_at,first_timestamp_s,last_timestamp_s,confirmed_timestamp_s)
            SELECT group_id,calibration_version,calibration_epoch,camera_id,session_id,generation,track_id,
             global_id,first_seen,last_seen,confirmed_at,first_timestamp_s,last_timestamp_s,confirmed_timestamp_s
            FROM jsonb_to_recordset(%s) AS r(group_id text,calibration_version text,calibration_epoch bigint,
             camera_id text,session_id text,generation bigint,track_id bigint,global_id text,
             first_seen double precision,last_seen double precision,confirmed_at double precision,
             first_timestamp_s double precision,last_timestamp_s double precision,
             confirmed_timestamp_s double precision)
            ON CONFLICT(group_id,calibration_epoch,camera_id,session_id,generation,track_id) DO UPDATE
            SET last_seen=GREATEST(a.last_seen,excluded.last_seen),
                last_timestamp_s=GREATEST(a.last_timestamp_s,excluded.last_timestamp_s)
            WHERE a.global_id=excluded.global_id""",
            (_json(list(latest.values())),),
        ).rowcount
        if written != len(latest):
            raise RuntimeError("Association attempted to replace an already confirmed global identity.")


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
        AND (%s::jsonb IS NULL OR g.camera_ids <@ %s::jsonb)
        AND a.last_seen>=extract(epoch FROM clock_timestamp())-86400*COALESCE(
          (SELECT (policy->>'retention_days')::integer FROM boxmot_attributes.association_service WHERE id=1),7)
        ORDER BY a.track_id,a.last_seen DESC LIMIT 256""",
        (
            camera_id,
            session_id,
            generation,
            track_ids[:256],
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
    *,
    cameras: list[str] | None = None,
) -> dict[int, dict[str, Any]]:
    """Read fresh active-epoch identities with an explicit one-second live lead.

    Live metadata arrives ahead of the default 0.3 s association reorder delay,
    0.2 s worker poll and 0.2 s publication interval. A one-second source-time
    lead covers that pipeline without extending historical evidence intervals.
    Both worker heartbeat and assignment age must remain within two seconds;
    callers must enforce the returned absolute expiry while caching results.
    """
    rows = db.execute(
        """SELECT DISTINCT ON(a.track_id) a.*,
        a.last_timestamp_s+1.0 AS live_valid_until_timestamp_s,
        LEAST(a.last_seen+2.0,extract(epoch FROM service.heartbeat)+2.0) AS _live_expires_at
        FROM boxmot_attributes.association_assignments a
        JOIN boxmot_attributes.calibration_groups g ON g.id=a.group_id
        JOIN boxmot_attributes.calibration_versions v ON v.id=g.active_version
        JOIN boxmot_attributes.association_service service ON service.id=1
        WHERE a.camera_id=%s AND a.session_id=%s AND a.generation=%s
          AND g.mode='overlapping' AND a.calibration_version=g.active_version
          AND a.calibration_epoch=COALESCE((SELECT max(h.id)
            FROM boxmot_attributes.calibration_history h WHERE h.group_id=g.id),0)
          AND v.status='valid' AND v.report->>'accepted'='true'
          AND service.status='running'
          AND service.heartbeat BETWEEN clock_timestamp()-interval '2 seconds' AND clock_timestamp()
          AND a.last_seen BETWEEN extract(epoch FROM clock_timestamp())-2.0
            AND extract(epoch FROM clock_timestamp())+0.25
          AND (%s::jsonb IS NULL OR g.camera_ids <@ %s::jsonb)
          AND NOT EXISTS(SELECT 1 FROM boxmot_attributes.calibration_groups other
            WHERE other.id<>g.id AND other.active_version IS NOT NULL AND other.camera_ids ? a.camera_id)
        ORDER BY a.track_id,a.last_seen DESC LIMIT 256""",
        (
            camera_id,
            session_id,
            generation,
            _json(cameras) if cameras is not None else None,
            _json(cameras) if cameras is not None else None,
        ),
    ).fetchall()
    return {row["track_id"]: {**row, "_live_expires_at": float(row["_live_expires_at"])} for row in rows}
