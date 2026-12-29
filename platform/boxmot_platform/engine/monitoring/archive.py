"""Read camera evidence directly from PostgreSQL, independently of workers."""

from __future__ import annotations

import base64
import math
import queue
import re
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any
from urllib.parse import parse_qs, urlsplit

from boxmot_platform.attributes.database import connect


def event_payload(row: dict[str, Any], camera_id: str) -> dict[str, Any]:
    """Expose the canonical result with export identity and safe provenance."""
    payload = {key: value for key, value in row["payload"].items() if key != "error"}
    return {
        **payload,
        "event_id": f"{row['run_id']}:{row['id']}",
        "camera_id": camera_id,
        "session_id": row["run_id"],
        "created_at": row["created_at"].isoformat(),
    }


# Attribute visibility follows the latest source in its batch, never completion
# order. The source-time index resolves each track at the frame's timestamp
# without scanning its retained result history.
_ATTRIBUTE_JOIN = """
LEFT JOIN LATERAL (
    SELECT e.id,e.run_id,e.payload,e.created_at
    FROM boxmot_attributes.events e
    JOIN boxmot_attributes.runs r ON r.run_id=e.run_id
    WHERE e.run_id=f.session AND r.camera_id=f.camera_id
      AND e.payload->>'generation'=f.generation::text
      AND e.payload->>'track_id'=t.track->>'track_id'
      AND boxmot_attributes.event_observed(e.payload)<=f.observed
    ORDER BY boxmot_attributes.event_observed(e.payload) DESC,e.created_at DESC,e.id DESC LIMIT 1
) a ON true
"""


class EvidenceReader:
    """Bounded reusable read connections shared by monitor HTTP handlers.

    Reads perform no schema changes or cleanup. Writers and maintenance enforce
    quotas; reads also exclude expired images when workers are stopped.
    """

    def __init__(
        self,
        database_url_env: str = "BOXMOT_ATTRIBUTES_DATABASE_URL",
        *,
        max_connections: int = 8,
        cameras: list[str] | None = None,
    ) -> None:
        if not 1 <= max_connections <= 16:
            raise ValueError("Evidence reads require between 1 and 16 connections.")
        self.database_url_env = database_url_env
        self.cameras = cameras
        self._idle: queue.LifoQueue = queue.LifoQueue()
        self._slots = threading.BoundedSemaphore(max_connections)
        self._lock = threading.Lock()
        self._closed = False

    @contextmanager
    def connection(self) -> Iterator[Any]:
        """Lease one connection with bounded wait and discard failed sessions."""
        if not self._slots.acquire(timeout=2):
            raise TimeoutError("Evidence reader is busy.")
        db = None
        try:
            with self._lock:
                if self._closed:
                    raise RuntimeError("Evidence reader is closed.")
                try:
                    db = self._idle.get_nowait()
                except queue.Empty:
                    pass
            if db is None or db.closed:
                db = connect(self.database_url_env)
                db.execute("SET default_transaction_read_only = on")
            # A cleanup commit between the image and overlay queries must not
            # return a retained image with its track geometry missing.
            with db.transaction():
                db.execute("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ READ ONLY")
                yield db
        except Exception:
            if db is not None:
                db.close()
            raise
        finally:
            with self._lock:
                if db is not None and not db.closed:
                    if self._closed:
                        db.close()
                    else:
                        self._idle.put_nowait(db)
            self._slots.release()

    def close(self) -> None:
        """Close idle connections; outstanding readers close on return."""
        with self._lock:
            self._closed = True
            while not self._idle.empty():
                self._idle.get_nowait().close()

    def association_status(self, cameras: list[str]) -> dict[str, Any]:
        """Read worker health and calibrated groups within the gateway scope."""
        from boxmot_platform.engine.association.store import read_association_status

        with self.connection() as db:
            return read_association_status(db, cameras)

    def ground_view(self, cameras: list[str], group_id: str) -> dict[str, Any]:
        """Read scoped ground coverage and fresh global tracks without images."""
        from boxmot_platform.engine.monitoring.ground_view import read_ground_view

        scope = [camera for camera in cameras if self.cameras is None or camera in self.cameras]
        with self.connection() as db:
            return read_ground_view(db, scope, group_id)

    def live_assignments(
        self, camera_id: str, session_id: str, generation: int, track_ids: list[int]
    ) -> dict[str, Any]:
        """Read current identities separately from immutable historical intervals."""
        from boxmot_platform.engine.association.store import read_live_track_assignments

        if self.cameras is not None and camera_id not in self.cameras:
            return {"calibration": None, "assignments": {}}
        with self.connection() as db:
            return read_live_track_assignments(db, camera_id, session_id, generation, track_ids, cameras=self.cameras)

    def camera_groups(self, cameras: list[str]) -> dict[str, Any]:
        """List scoped group metadata without a live worker.

        Group definitions belong to the platform independently of whether
        calibration editing or cross-camera association is currently enabled.
        Geometry, captures and editing workflows use the dedicated
        calibration routes.
        """
        from psycopg.types.json import Jsonb

        scope = [camera for camera in cameras if self.cameras is None or camera in self.cameras]
        with self.connection() as db:
            rows = db.execute(
                """SELECT id,name,camera_ids,mode,active_version,invalidated_reason,
                CASE WHEN mode='independent' THEN 'not_required'
                     WHEN active_version IS NOT NULL THEN 'calibrated'
                     WHEN invalidated_reason IS NOT NULL THEN 'invalidated'
                     ELSE 'uncalibrated' END AS status
                FROM boxmot_attributes.calibration_groups WHERE camera_ids <@ %s::jsonb
                ORDER BY name,id LIMIT 128""",
                (Jsonb(scope),),
            ).fetchall()
        return {"groups": rows}

    def association_identity(self, cameras: list[str], global_id: str) -> dict[str, Any]:
        """List retained local sightings and exact available frame links for one identity."""
        if not re.fullmatch(r"[A-Za-z0-9_-]{1,128}", global_id):
            raise ValueError("Invalid global identity.")
        from psycopg.types.json import Jsonb

        with self.connection() as db:
            rows = db.execute(
                """SELECT a.*,f.id AS frame_id,f.seen FROM boxmot_attributes.association_assignments a
                JOIN boxmot_attributes.calibration_groups g ON g.id=a.group_id
                LEFT JOIN LATERAL (
                  SELECT f.id,f.seen FROM boxmot_attributes.frames f
                  LEFT JOIN boxmot_attributes.archive_policies p ON p.camera_id=f.camera_id
                  WHERE f.camera_id=a.camera_id AND f.session=a.session_id AND f.generation=a.generation
                    AND f.observed BETWEEN a.confirmed_timestamp_s AND a.last_timestamp_s
                    AND (a.ended_timestamp_s IS NULL OR f.observed<a.ended_timestamp_s)
                    AND f.seen>=extract(epoch FROM clock_timestamp())-
                      COALESCE((p.config->>'retention_seconds')::float,3600)
                    AND EXISTS(SELECT 1 FROM jsonb_array_elements(f.metadata->'tracks') t
                      WHERE t->>'track_id'=a.track_id::text)
                  ORDER BY f.observed DESC,f.id DESC LIMIT 1
                ) f ON true
                WHERE a.global_id=%s AND a.camera_id=ANY(%s) AND g.camera_ids <@ %s::jsonb
                  AND a.last_seen>=extract(epoch FROM clock_timestamp())-86400*COALESCE(
                    (SELECT (policy->>'retention_days')::float FROM boxmot_attributes.association_service WHERE id=1),7)
                ORDER BY a.last_seen DESC,a.camera_id LIMIT 257""",
                (global_id, cameras, Jsonb(cameras)),
            ).fetchall()
            return {"global_id": global_id, "members": rows[:256], "truncated": len(rows) > 256}

    def _associations(
        self,
        db: Any,
        camera_id: str,
        session_id: str,
        generation: int,
        tracks: list[dict[str, Any]],
        timestamp_s: float,
    ) -> list[dict[str, Any]]:
        """Attach source-time mappings without changing camera-local track keys."""
        from boxmot_platform.engine.association.store import read_track_assignments

        assignments = read_track_assignments(
            db,
            camera_id,
            session_id,
            generation,
            [int(track["track_id"]) for track in tracks],
            timestamp_s,
            cameras=self.cameras,
        )
        return [{**track, "association": assignments.get(int(track["track_id"]))} for track in tracks]

    def read(self, camera_id: str, path: str) -> dict[str, Any]:
        """Read a scoped frame, track history, crop, or storage status."""
        if not re.fullmatch(r"[a-z0-9][a-z0-9-]{0,19}", camera_id):
            raise ValueError("Invalid camera identity.")
        parsed = urlsplit(path)
        params = parse_qs(parsed.query, max_num_fields=12)
        allowed = {
            "at",
            "id",
            "from",
            "to",
            "q",
            "class",
            "session",
            "track",
            "generation",
            "attribute",
            "value",
            "sample",
        }
        if len(parsed.query) > 2048 or set(params) - allowed or any(len(v) != 1 for v in params.values()):
            raise ValueError("Invalid archive query.")

        def number(name: str, default: float) -> float:
            value = float(params.get(name, [default])[0])
            if not math.isfinite(value):
                raise ValueError("Time must be finite.")
            return value

        now = time.time()
        with self.connection() as db:
            policy = db.execute(
                "SELECT config FROM boxmot_attributes.archive_policies WHERE camera_id=%s", (camera_id,)
            ).fetchone()
            config = policy["config"] if policy else {}
            cutoff = now - config.get("retention_seconds", 3600)
            crop_cutoff = now - config.get("crop_retention_seconds", 86400)
            if parsed.path == "/viewer/status":
                row = db.execute(
                    """SELECT min(seen) AS earliest,max(seen) AS latest,count(*) AS frames,
                    COALESCE(sum(size),0) AS bytes FROM boxmot_attributes.frames WHERE camera_id=%s AND seen>=%s""",
                    (camera_id, cutoff),
                ).fetchone()
                crops = db.execute(
                    """SELECT count(*) AS crop_count,COALESCE(sum(size),0) AS crop_bytes
                    FROM boxmot_attributes.retained_crops WHERE camera_id=%s AND retained>=%s""",
                    (camera_id, crop_cutoff),
                ).fetchone()
                return {
                    "camera_id": camera_id,
                    **row,
                    **crops,
                    "bytes": int(row["bytes"]),
                    "crop_bytes": int(crops["crop_bytes"]),
                    "fps": config.get("fps", 1),
                    "crop_retention_seconds": config.get("crop_retention_seconds", 86400),
                    "crop_max_bytes": config.get("crop_max_bytes", 128 * 1024 * 1024),
                }
            if parsed.path == "/viewer/crops":
                required = ("session", "generation", "track", "sample")
                if any(not params.get(name, [""])[0] for name in required):
                    raise ValueError("Crop reads require session, generation, track and sample IDs.")
                session, sample = params["session"][0], params["sample"][0]
                generation, track = int(params["generation"][0]), int(params["track"][0])
                if max(len(session), len(sample)) > 256 or not 0 <= generation < 2**63 or not 0 <= track < 2**63:
                    raise ValueError("Invalid crop identity.")
                row = db.execute(
                    """SELECT metadata,image FROM boxmot_attributes.retained_crops
                    WHERE camera_id=%s AND session=%s AND generation=%s AND track=%s AND sample=%s AND retained>=%s""",
                    (camera_id, session, generation, track, sample, crop_cutoff),
                ).fetchone()
                return {"crops": [{**row["metadata"], "image": self._image(row["image"])}] if row else []}
            if parsed.path == "/viewer/frame":
                identity = params.get("id", [None])[0]
                at = number("at", now)
                row = db.execute(
                    """SELECT id,metadata,image FROM boxmot_attributes.frames
                    WHERE camera_id=%s AND seen>=%s AND """
                    + ("id=%s" if identity else "seen<=%s ORDER BY seen DESC,id DESC LIMIT 1"),
                    (camera_id, cutoff, identity or at),
                ).fetchone()
                if not row:
                    return {"frame": None}
                frame = row["metadata"]
                tracks = db.execute(
                    """SELECT t.track,a.id,a.run_id,a.payload,a.created_at
                    FROM boxmot_attributes.frames f
                    CROSS JOIN LATERAL jsonb_array_elements(f.metadata->'tracks') t(track)
                    """
                    + _ATTRIBUTE_JOIN
                    + " WHERE f.camera_id=%s AND f.id=%s",
                    (camera_id, row["id"]),
                ).fetchall()
                frame["tracks"] = [
                    {**item["track"], "attributes": event_payload(item, camera_id) if item["id"] else None}
                    for item in tracks
                ]
                frame["tracks"] = self._associations(
                    db, camera_id, frame["session_id"], frame["generation"], frame["tracks"], frame["timestamp_s"]
                )
                frame["image"] = self._image(row["image"])
                return {"frame": frame}
            if parsed.path == "/viewer/search":
                start, end = max(cutoff, number("from", cutoff)), number("to", now)
                query, attribute, value = (params.get(key, [""])[0].strip() for key in ("q", "attribute", "value"))
                if max(len(query), len(attribute), len(value)) > 128:
                    raise ValueError("Search terms are limited to 128 characters.")
                filters = ["f.camera_id=%s", "f.seen BETWEEN %s AND %s"]
                args: list[Any] = [camera_id, start, end]
                columns = {
                    "session": "f.session",
                    "generation": "f.generation::text",
                    "track": "t.track->>'track_id'",
                    "class": "t.track->>'class_id'",
                }
                for name, column in columns.items():
                    if name in params:
                        filters.append(f"{column}=%s")
                        args.append(params[name][0])
                if attribute:
                    filters.append("(a.payload->'values') ? %s AND strpos(lower(a.payload->'values'->>%s),lower(%s))>0")
                    args.extend((attribute, attribute, value))
                if query:
                    filters.append(
                        "strpos(lower(concat_ws(' ',t.track->>'class_name',t.track->>'class_id',"
                        "t.track->>'track_id',a.payload->'values')),lower(%s))>0"
                    )
                    args.append(query)
                history = all(name in params for name in ("session", "generation", "track"))
                fields = (
                    "f.id AS frame_id,f.session,f.generation,f.seen,f.metadata,t.track,"
                    "a.id,a.run_id,a.payload,a.created_at"
                )
                sql = (
                    "SELECT "
                    + ("" if history else "DISTINCT ON (f.session,f.generation,t.track->>'track_id') ")
                    + fields
                )
                sql += (
                    " FROM boxmot_attributes.frames f"
                    " CROSS JOIN LATERAL jsonb_array_elements(f.metadata->'tracks') t(track) "
                )
                sql += _ATTRIBUTE_JOIN + " WHERE " + " AND ".join(filters)
                if history:
                    sql += " ORDER BY f.seen DESC,f.id DESC LIMIT 251"
                else:
                    sql += " ORDER BY f.session,f.generation,t.track->>'track_id',f.seen DESC,f.id DESC"
                    sql = "SELECT * FROM (" + sql + ") matches ORDER BY seen DESC,frame_id DESC LIMIT 251"
                rows = db.execute(sql, args).fetchall()
                observations = [
                    {
                        "frame_id": item["frame_id"],
                        "camera_id": camera_id,
                        "session_id": item["session"],
                        "generation": item["generation"],
                        "seen": item["seen"],
                        "timestamp_s": item["metadata"]["timestamp_s"],
                        "sample_id": item["metadata"]["sample_id"],
                        **item["track"],
                        "attributes": event_payload(item, camera_id) if item["id"] else None,
                    }
                    for item in rows[:250]
                ]
                # One query per session/generation keeps history bounded by
                # returned identities rather than issuing a query per frame.
                groups: dict[tuple[str, int], list[dict[str, Any]]] = {}
                for item in observations:
                    groups.setdefault((item["session_id"], item["generation"]), []).append(item)
                for (session, generation), items in groups.items():
                    # Source-time lookup is required when a calibration changed
                    # within one local session; each epoch remains immutable.
                    from psycopg.types.json import Jsonb

                    mapped = db.execute(
                        """SELECT q.index,a.* FROM jsonb_to_recordset(%s::jsonb)
                        q(index integer,track_id bigint,timestamp_s double precision)
                        JOIN LATERAL (
                          SELECT a.* FROM boxmot_attributes.association_assignments a
                          JOIN boxmot_attributes.calibration_groups g ON g.id=a.group_id
                          WHERE a.camera_id=%s AND a.session_id=%s AND a.generation=%s AND a.track_id=q.track_id
                            AND q.timestamp_s BETWEEN a.confirmed_timestamp_s AND a.last_timestamp_s
                            AND (a.ended_timestamp_s IS NULL OR q.timestamp_s<a.ended_timestamp_s)
                            AND (%s::jsonb IS NULL OR g.camera_ids <@ %s::jsonb)
                            AND a.last_seen>=extract(epoch FROM clock_timestamp())-86400*COALESCE(
                              (SELECT (policy->>'retention_days')::float
                               FROM boxmot_attributes.association_service WHERE id=1),7)
                          ORDER BY a.confirmed_timestamp_s DESC,a.last_seen DESC LIMIT 1
                        ) a ON true""",
                        (
                            Jsonb(
                                [
                                    {"index": index, "track_id": item["track_id"], "timestamp_s": item["timestamp_s"]}
                                    for index, item in enumerate(items)
                                ]
                            ),
                            camera_id,
                            session,
                            generation,
                            Jsonb(self.cameras) if self.cameras is not None else None,
                            Jsonb(self.cameras) if self.cameras is not None else None,
                        ),
                    ).fetchall()
                    by_index = {item.pop("index"): item for item in mapped}
                    for index, item in enumerate(items):
                        item["association"] = by_index.get(index)
                return {
                    "observations": observations,
                    "truncated": len(rows) > 250,
                }
        raise ValueError("Unknown archive endpoint.")

    @staticmethod
    def _image(data: bytes) -> str:
        """Encode one bounded JPEG for the existing browser contract."""
        return "data:image/jpeg;base64," + base64.b64encode(data).decode()
