"""Complete frame results, retained independently of sampled camera evidence."""

from __future__ import annotations

import json
import math
import re
import threading
from contextlib import contextmanager
from typing import Any, Iterator

from boxmot_platform.attributes.database import connect

MAX_RUNS_PER_CAMERA = 20
MAX_RESULT_BYTES_PER_CAMERA = 256 * 1024**2
MAX_FRAME_BYTES = 1024**2
MAX_SETTINGS_BYTES = 64 * 1024
MAX_PAGE_FRAMES = 120
MAX_PAGE_BYTES = 8 * 1024**2
_RUN_ID = re.compile(r"[A-Za-z0-9_-]{1,128}\Z")
_CAMERA_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,62}\Z")
_SOURCE_ID = re.compile(r"[a-f0-9]{32}\Z")

# A crashed worker may never finalize its result set. The lease and attribute
# session are authoritative only while processing, never after completion.
_RUN_SELECT = """
SELECT rr.*,
    CASE WHEN rr.state='processing' AND NOT EXISTS (
        SELECT 1 FROM boxmot_attributes.runs r
        JOIN boxmot_attributes.camera_leases l ON l.camera_id=r.camera_id
        WHERE r.run_id=rr.id AND r.camera_id=rr.camera_id AND r.state='active'
          AND l.owner_id=r.owner_id AND l.epoch=r.epoch AND l.expires_at>clock_timestamp()
    ) THEN 'interrupted' ELSE rr.state END AS effective_state
FROM boxmot_attributes.recording_runs rr
"""


def _encoded(value: Any, maximum: int, label: str) -> bytes:
    """Reject non-JSON, nonfinite or oversized data before writing it."""
    try:
        encoded = json.dumps(value, allow_nan=False, separators=(",", ":")).encode()
    except (TypeError, ValueError, RecursionError):
        raise ValueError(f"{label} must contain finite JSON values.") from None
    if len(encoded) > maximum:
        raise ValueError(f"{label} exceeds the saved-result size limit.")
    return encoded


def _identity(value: Any, pattern: re.Pattern, label: str) -> str:
    if not isinstance(value, str) or not pattern.fullmatch(value):
        raise ValueError(f"Invalid {label}.")
    return value


def _number(value: Any, label: str, *, minimum: float = 0, maximum: float = math.inf) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"Invalid {label}.")
    if not minimum <= value <= maximum:
        raise ValueError(f"Invalid {label}.")
    return float(value)


def _lock(db: Any, camera_id: str) -> None:
    db.execute("SELECT pg_advisory_xact_lock(%s,hashtext(%s))", (1380275020, camera_id))


def _prune(db: Any, camera_id: str, *, reserve_bytes: int = 0, reserve_runs: int = 0) -> None:
    """Evict oldest terminal runs whole, retaining all frames of admitted runs."""
    rows = db.execute(
        "SELECT id,state,result_bytes FROM boxmot_attributes.recording_runs "
        "WHERE camera_id=%s ORDER BY created_at,id", (camera_id,),
    ).fetchall()
    count, size = len(rows) + reserve_runs, sum(row["result_bytes"] for row in rows) + reserve_bytes
    for row in rows:
        if count <= MAX_RUNS_PER_CAMERA and size <= MAX_RESULT_BYTES_PER_CAMERA:
            return
        if row["state"] == "processing":
            continue
        db.execute("DELETE FROM boxmot_attributes.recording_runs WHERE id=%s", (row["id"],))
        count -= 1
        size -= row["result_bytes"]
    if count > MAX_RUNS_PER_CAMERA or size > MAX_RESULT_BYTES_PER_CAMERA:
        raise ValueError("This processing run exceeds the 256 MiB saved-result budget for its camera.")


class RecordingResults:
    """Read retained runs; writers use their existing camera-fenced transaction.

    There are no foreign keys into attribute runs or sampled evidence: pruning
    either must not destroy playback. The only cascading relationship is from
    a recording result run to its own frame rows. Limits count serialized JSON
    and fixed frame metadata, excluding PostgreSQL pages, indexes and WAL.
    """

    def __init__(self, database_url_env: str = "BOXMOT_ATTRIBUTES_DATABASE_URL") -> None:
        self.database_url_env = database_url_env
        self._lock = threading.Lock()
        self._db = None
        self._closed = False

    @contextmanager
    def connection(self) -> Iterator[Any]:
        """Use a lazy, bounded reader and a consistent run/frame snapshot."""
        if not self._lock.acquire(timeout=3):
            raise TimeoutError("Saved recording results are busy.")
        try:
            if self._closed:
                raise RuntimeError("Saved recording results are closed.")
            if self._db is None or self._db.closed:
                self._db = connect(self.database_url_env)
            with self._db.transaction():
                self._db.execute("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ READ ONLY")
                yield self._db
        except Exception:
            if self._db is not None:
                self._db.close()
                self._db = None
            raise
        finally:
            self._lock.release()

    def close(self) -> None:
        """Release the lazy read connection."""
        with self._lock:
            self._closed = True
            if self._db is not None:
                self._db.close()

    @staticmethod
    def scheduled(db: Any, scope: str) -> dict[str, dict[str, Any]]:
        """Read exact requested generations and trusted cache bindings for admission.

        Missing generation metadata belongs to the original generation zero.
        Completed results take precedence over a later interrupted duplicate.
        """
        rows = db.execute(
            "SELECT camera.id,camera.processing_generation,run.effective_state AS state,"
            "EXISTS(SELECT 1 FROM boxmot_attributes.materialization_recordings binding "
            "WHERE binding.recording_id=camera.recording_id) AS materialized "
            "FROM boxmot_attributes.camera_registry camera LEFT JOIN LATERAL ("
            + _RUN_SELECT +
            " WHERE rr.camera_id=camera.id AND rr.recording_id=camera.recording_id "
            "AND COALESCE(rr.settings->'processing_generation','0'::jsonb)="
            "to_jsonb(camera.processing_generation) "
            "ORDER BY (rr.state='completed') DESC,rr.created_at DESC,rr.id DESC LIMIT 1"
            ") run ON true WHERE camera.scope=%s AND camera.source_type='recording'",
            (scope,),
        ).fetchall()
        return {row["id"]: {key: value for key, value in row.items() if key != "id"} for row in rows}

    @staticmethod
    def completed(
        db: Any, *, camera_id: str, recording_id: str, processing_generation: int,
    ) -> dict[str, Any] | None:
        """Find a completed requested run before a restarted worker processes again."""
        from psycopg.types.json import Jsonb

        if type(processing_generation) is not int or processing_generation < 0:
            raise ValueError("Processing generation must be a nonnegative integer.")
        row = db.execute(
            "SELECT *,state AS effective_state FROM boxmot_attributes.recording_runs "
            "WHERE camera_id=%s AND recording_id=%s AND state='completed' AND processed_frames=frame_count "
            "AND settings->'processing_generation'=%s "
            "ORDER BY created_at DESC,id DESC LIMIT 1",
            (camera_id, recording_id, Jsonb(processing_generation)),
        ).fetchone()
        return RecordingResults.summary(row) if row is not None else None

    @staticmethod
    def begin(
        db: Any, *, run_id: str, camera_id: str, recording_id: str,
        manifest: dict[str, Any], settings: dict[str, Any],
    ) -> None:
        """Start a distinct processing run inside the caller's fenced transaction."""
        from psycopg.types.json import Jsonb

        _identity(run_id, _RUN_ID, "run ID")
        _identity(camera_id, _CAMERA_ID, "camera ID")
        _identity(recording_id, _SOURCE_ID, "recording ID")
        for field, maximum in (("frame_count", 100000), ("width", 8192), ("height", 8192)):
            if type(manifest.get(field)) is not int or not 1 <= manifest[field] <= maximum:
                raise ValueError(f"Invalid recording {field}.")
        fps = _number(manifest.get("fps"), "frame rate", minimum=0.001, maximum=240)
        duration = _number(manifest.get("duration_s"), "duration", minimum=0.001)
        if not isinstance(settings, dict):
            raise ValueError("Processing settings must be a JSON object.")
        size = len(_encoded(settings, MAX_SETTINGS_BYTES, "Processing settings"))
        _lock(db, camera_id)
        db.execute(
            "UPDATE boxmot_attributes.recording_runs SET state='interrupted',finished_at=clock_timestamp() "
            "WHERE camera_id=%s AND state='processing'", (camera_id,),
        )
        _prune(db, camera_id, reserve_bytes=size, reserve_runs=1)
        db.execute(
            """INSERT INTO boxmot_attributes.recording_runs
            (id,camera_id,recording_id,frame_count,fps,width,height,duration_s,settings,result_bytes)
            VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)""",
            (run_id, camera_id, recording_id, manifest["frame_count"], fps, manifest["width"],
             manifest["height"], duration, Jsonb(settings), size),
        )

    @staticmethod
    def append(
        db: Any, *, run_id: str, frame_index: int, timestamp_s: float,
        captured_at_unix_s: float, tracks: list[dict[str, Any]],
    ) -> None:
        """Commit one complete frame, including empty detections, in source order."""
        from psycopg.types.json import Jsonb

        _identity(run_id, _RUN_ID, "run ID")
        if type(frame_index) is not int or frame_index < 0:
            raise ValueError("Frame index must be a nonnegative integer.")
        timestamp = _number(timestamp_s, "frame time")
        captured = _number(captured_at_unix_s, "capture time")
        if not isinstance(tracks, list) or not all(isinstance(track, dict) for track in tracks):
            raise ValueError("Frame tracks must be JSON objects.")
        size = len(_encoded(tracks, MAX_FRAME_BYTES, "Frame tracks")) + 32
        row = db.execute("SELECT * FROM boxmot_attributes.recording_runs WHERE id=%s", (run_id,)).fetchone()
        if row is None:
            raise KeyError("Unknown recording run.")
        _lock(db, row["camera_id"])
        row = db.execute(
            "SELECT * FROM boxmot_attributes.recording_runs WHERE id=%s FOR UPDATE", (run_id,),
        ).fetchone()
        if row is None or row["state"] != "processing":
            raise ValueError("This recording run is no longer processing.")
        if frame_index != row["processed_frames"] or frame_index >= row["frame_count"]:
            raise ValueError("Recording frames must be saved once in contiguous source order.")
        if not math.isclose(timestamp, frame_index / row["fps"], rel_tol=1e-8, abs_tol=1e-8):
            raise ValueError("Frame time must match its position in the recording.")
        _prune(db, row["camera_id"], reserve_bytes=size)
        db.execute(
            """INSERT INTO boxmot_attributes.recording_frames
            (run_id,frame_index,timestamp_s,captured_at_unix_s,tracks,size) VALUES (%s,%s,%s,%s,%s,%s)""",
            (run_id, frame_index, timestamp, captured, Jsonb(tracks), size),
        )
        db.execute(
            "UPDATE boxmot_attributes.recording_runs SET processed_frames=processed_frames+1,"
            "result_bytes=result_bytes+%s WHERE id=%s", (size, run_id),
        )

    @staticmethod
    def finish(db: Any, *, run_id: str, state: str = "completed", error: str | None = None) -> None:
        """Finalize a run without overwriting an earlier terminal result."""
        if state not in {"completed", "interrupted", "failed"}:
            raise ValueError("Invalid terminal recording run state.")
        if error is not None and (not isinstance(error, str) or len(error) > 256):
            raise ValueError("Run error text must be at most 256 characters.")
        row = db.execute(
            "SELECT state,frame_count,processed_frames FROM boxmot_attributes.recording_runs WHERE id=%s FOR UPDATE",
            (run_id,),
        ).fetchone()
        if row is None:
            raise KeyError("Unknown recording run.")
        if row["state"] != "processing":
            return
        if state == "completed" and row["processed_frames"] != row["frame_count"]:
            raise ValueError("A completed recording run must contain every source frame.")
        db.execute(
            "UPDATE boxmot_attributes.recording_runs SET state=%s,error=%s,finished_at=clock_timestamp() WHERE id=%s",
            (state, error, run_id),
        )

    @staticmethod
    def summary(row: dict[str, Any]) -> dict[str, Any]:
        """Expose run settings and completeness without database implementation fields."""
        keys = ("id", "camera_id", "recording_id", "frame_count", "processed_frames", "fps", "width",
                "height", "duration_s", "settings", "error")
        return {
            **{key: row[key] for key in keys}, "state": row["effective_state"],
            "created_at": row["created_at"].isoformat(),
            "finished_at": row["finished_at"].isoformat() if row["finished_at"] else None,
        }

    def list(self, camera_id: str, recording_id: str) -> dict[str, Any]:
        """List this camera's retained source runs, newest first."""
        with self.connection() as db:
            rows = db.execute(
                _RUN_SELECT + " WHERE rr.camera_id=%s AND rr.recording_id=%s "
                "ORDER BY rr.created_at DESC,rr.id DESC LIMIT %s",
                (camera_id, recording_id, MAX_RUNS_PER_CAMERA),
            ).fetchall()
            return {"runs": [self.summary(row) for row in rows]}

    def frames(
        self, camera_id: str, recording_id: str, run_id: str, *, start: int = 0, limit: int = MAX_PAGE_FRAMES,
    ) -> dict[str, Any]:
        """Read a bounded frame page with matching source image URLs and run status."""
        _identity(run_id, _RUN_ID, "run ID")
        if type(start) is not int or not 0 <= start <= 100000:
            raise ValueError("Invalid starting frame.")
        if type(limit) is not int or not 1 <= limit <= MAX_PAGE_FRAMES:
            raise ValueError("Read between 1 and 120 frames at a time.")
        with self.connection() as db:
            run = db.execute(
                _RUN_SELECT + " WHERE rr.camera_id=%s AND rr.recording_id=%s AND rr.id=%s",
                (camera_id, recording_id, run_id),
            ).fetchone()
            if run is None:
                raise KeyError("Unknown recording run.")
            # Bound response bytes as well as rows for dense detections. The
            # client continues from the last returned frame, not the limit.
            rows = db.execute(
                """SELECT * FROM (
                    SELECT *,sum(size) OVER (ORDER BY frame_index) AS cumulative_bytes
                    FROM boxmot_attributes.recording_frames
                    WHERE run_id=%s AND frame_index>=%s AND frame_index<%s
                ) bounded WHERE cumulative_bytes<=%s ORDER BY frame_index""",
                (run_id, start, start + limit, MAX_PAGE_BYTES),
            ).fetchall()
            return {"run": self.summary(run), "frames": [{
                "id": f"{run_id}:{row['frame_index']}", "camera_id": camera_id, "session_id": run_id,
                "generation": 1, "frame_index": row["frame_index"],
                "sample_id": f"{camera_id}:{run_id}:{row['frame_index']}",
                "timestamp_s": row["timestamp_s"], "timestamp_source": "recording_media",
                "captured_at_unix_s": row["captured_at_unix_s"], "width": run["width"], "height": run["height"],
                "tracks": [{"attributes": None, **track} for track in row["tracks"]], "retained": False,
                "image": f"/api/recordings/{recording_id}/frames/{row['frame_index']}",
            } for row in rows]}
