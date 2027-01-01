"""Durable desired camera configuration with optimistic updates and bounded status."""

from __future__ import annotations

import re
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import datetime, timezone
from typing import Any

from boxmot_platform.attributes.database import connect, ensure_schema
from boxmot_platform.engine.cameras.detectors import validate_camera_detector
from boxmot_platform.engine.config.cameras import dns_label

_LOCK_NAMESPACE = 1128352842
_FIELDS = (
    "id,name,location,source_type,source_secret,recording_id,capture_backend,detector,enabled,"
    "processing_generation,revision,status,created_at,updated_at"
)
_SPEC_FIELDS = frozenset({
    "id", "name", "location", "source_type", "source_secret", "recording_id", "capture_backend", "detector",
    "enabled", "revision",
})
_RESERVED_CAMERA_IDS = frozenset(
    {"monitor", "postgres", "vllm", "maintenance", "association", "camera-registry", "media", "media-udp"}
)


class RegistryConflict(RuntimeError):
    """A camera revision, identity or bounded registry capacity has changed."""


def _json(value: Any) -> Any:
    from psycopg.types.json import Jsonb

    return Jsonb(value)


def _row(value: dict[str, Any]) -> dict[str, Any]:
    """Serialize timestamps while preserving structured status and Secret references."""
    return {key: item.isoformat() if hasattr(item, "isoformat") else item for key, item in value.items()}


def _text(value: Any, name: str, maximum: int, *, empty: bool = False) -> str:
    if (
        not isinstance(value, str)
        or (not empty and not value.strip())
        or len(value) > maximum
        or any(ord(char) < 32 or ord(char) == 127 for char in value)
    ):
        raise ValueError(f"{name} must contain {'0' if empty else '1'} to {maximum} printable characters.")
    return value.strip()


def _spec(body: dict[str, Any], current: dict[str, Any] | None = None) -> dict[str, Any]:
    """Validate complete desired state; stream credentials are never accepted here."""
    if set(body) - _SPEC_FIELDS:
        raise ValueError("Camera configuration contains unsupported fields.")
    data = {**(current or {}), **body}
    if not dns_label(data.get("id"), 20):
        raise ValueError("Camera ID must be a DNS label of 1 to 20 characters.")
    if data["id"] in _RESERVED_CAMERA_IDS:
        raise ValueError("Camera ID is reserved for a platform component; choose another identity.")
    if current and data["id"] != current["id"]:
        raise ValueError("Camera ID cannot be changed.")
    source = data.get("source_secret")
    source_type = data.get("source_type", "network")
    recording_id = data.get("recording_id")
    if source_type not in ("network", "recording"):
        raise ValueError("Source type must be network or recording.")
    if current and source_type != current.get("source_type", "network"):
        raise ValueError("Source type cannot be changed; register a new source.")
    if source_type == "recording":
        if (
            source is not None or not isinstance(recording_id, str)
            or re.fullmatch(r"[a-f0-9]{32}", recording_id) is None
        ):
            raise ValueError("Recorded sources require a recording ID and no network Secret.")
    elif recording_id is not None:
        raise ValueError("Network sources cannot reference a recording.")
    elif (
        not isinstance(source, dict)
        or set(source) != {"name", "key"}
        or not isinstance(source["name"], str)
        or len(source["name"]) > 253
        or any(not dns_label(label, 63) for label in source["name"].split("."))
        or not isinstance(source["key"], str)
        or re.fullmatch(r"[A-Za-z0-9._-]{1,253}", source["key"]) is None
    ):
        raise ValueError("Source requires a Kubernetes Secret name and key reference.")
    enabled = data.get("enabled", False)
    if type(enabled) is not bool:
        raise ValueError("Camera enabled must be a boolean.")
    capture_backend = data.get("capture_backend", "ffmpeg")
    if capture_backend not in ("ffmpeg", "gstreamer"):
        raise ValueError("Camera capture_backend must be 'ffmpeg' or 'gstreamer'.")
    detector = validate_camera_detector(data.get("detector"))
    if source_type != "network" and detector is not None:
        raise ValueError("Only live network cameras support detector selection.")
    return {
        "id": data["id"],
        "name": _text(data.get("name"), "Camera name", 100),
        "location": _text(data.get("location", ""), "Camera location", 200, empty=True),
        "source_type": source_type,
        "recording_id": recording_id,
        "source_secret": source,
        "capture_backend": capture_backend,
        "detector": detector,
        "enabled": enabled,
    }


class RegistryStore:
    """Store desired camera state separately from controller observations."""

    def __init__(self, database_url_env: str, scope: str) -> None:
        if not dns_label(scope, 63):
            raise ValueError("Camera registry scope must be a DNS label of 1 to 63 characters.")
        self.database_url_env = database_url_env
        self.scope = scope
        self._slots = threading.BoundedSemaphore(8)
        self._closed = threading.Event()
        self._recording_lock = threading.Lock()
        self._recording_db: Any | None = None
        with connect(database_url_env) as db:
            ensure_schema(db)

    @contextmanager
    def _connection(self) -> Iterator[Any]:
        if self._closed.is_set():
            raise RuntimeError("Camera registry is closed.")
        if not self._slots.acquire(timeout=2):
            raise RegistryConflict("Camera registry is busy; retry shortly.")
        try:
            with connect(self.database_url_env) as db, db.transaction():
                yield db
        finally:
            self._slots.release()

    def close(self) -> None:
        """Stop accepting requests and close the dedicated source-access reader."""
        self._closed.set()
        with self._recording_lock:
            if self._recording_db is not None:
                self._recording_db.close()
                self._recording_db = None

    def bind(self, namespace: str, resource_prefix: str) -> None:
        """Bind this registry permanently to one Kubernetes namespace and workload prefix."""
        if not dns_label(namespace, 63) or not dns_label(resource_prefix, 24):
            raise ValueError("Registry binding requires a namespace and resource prefix DNS label.")
        with self._connection() as db:
            db.execute(
                "INSERT INTO boxmot_attributes.camera_registry_scopes(scope,namespace,resource_prefix) "
                "VALUES (%s,%s,%s) ON CONFLICT DO NOTHING",
                (self.scope, namespace, resource_prefix),
            )
            row = db.execute(
                "SELECT namespace,resource_prefix FROM boxmot_attributes.camera_registry_scopes WHERE scope=%s",
                (self.scope,),
            ).fetchone()
            if row is None or row != {"namespace": namespace, "resource_prefix": resource_prefix}:
                raise RegistryConflict(
                    "Camera registry scope is already bound to another namespace or resource prefix."
                )

    def list(self) -> list[dict[str, Any]]:
        """Return camera management records belonging to this installation."""
        with self._connection() as db:
            rows = db.execute(
                f"SELECT {_FIELDS} FROM boxmot_attributes.camera_registry WHERE scope=%s ORDER BY name,id LIMIT 64",
                (self.scope,),
            ).fetchall()
        return [_row(row) for row in rows]

    def recording_states(self) -> dict[str, dict[str, Any]]:
        """Read durable generation results and materialization bindings together."""
        from boxmot_platform.recordings.results import RecordingResults

        with self._connection() as db:
            return RecordingResults.scheduled(db, self.scope)

    @contextmanager
    def reconciliation(self, camera_id: str, revision: int) -> Iterator[dict[str, Any] | None]:
        """Fence recording workload writes against concurrent process/cancel requests."""
        with self._connection() as db:
            row = db.execute(
                f"SELECT {_FIELDS} FROM boxmot_attributes.camera_registry "
                "WHERE scope=%s AND id=%s AND revision=%s FOR UPDATE",
                (self.scope, camera_id, revision),
            ).fetchone()
            yield _row(row) if row is not None else None

    def materialization_cameras(self) -> list[dict[str, Any]]:
        """List this scope's cameras bound to exact cached sequence identities."""
        with self._connection() as db:
            return db.execute(
                "SELECT binding.build_id,binding.split,binding.sequence_id,"
                "camera.id AS camera_id,camera.recording_id "
                "FROM boxmot_attributes.camera_registry camera "
                "JOIN boxmot_attributes.materialization_recordings binding ON binding.recording_id=camera.recording_id "
                "WHERE camera.scope=%s AND camera.source_type='recording' "
                "ORDER BY binding.build_id,binding.split,binding.sequence_id,camera.created_at,camera.id LIMIT 64",
                (self.scope,),
            ).fetchall()

    def has_recording(self, recording_id: str) -> bool:
        """Read current source access on one bounded, reusable read-only connection."""
        if self._closed.is_set():
            raise RuntimeError("Camera registry is closed.")
        if not self._recording_lock.acquire(timeout=2):
            raise RegistryConflict("Camera source access is busy; retry shortly.")
        try:
            if self._closed.is_set():
                raise RuntimeError("Camera registry is closed.")
            db = self._recording_db
            if db is None or db.closed:
                db = self._recording_db = connect(self.database_url_env)
                db.execute("SET default_transaction_read_only = on")
            # Autocommit gives every image request a fresh snapshot. Only the
            # connection is reused: source access is never cached between frames.
            return bool(db.execute(
                "SELECT EXISTS(SELECT 1 FROM boxmot_attributes.camera_registry "
                "WHERE scope=%s AND source_type='recording' AND recording_id=%s) AS referenced",
                (self.scope, recording_id),
            ).fetchone()["referenced"])
        except Exception:
            if self._recording_db is not None:
                self._recording_db.close()
                self._recording_db = None
            raise
        finally:
            self._recording_lock.release()

    def request(self, method: str, path: str, payload: dict[str, Any] | None = None) -> dict[str, Any]:
        """Handle registry routes within this installation's scope."""
        prefix = "/api/registry/cameras"
        if not isinstance(path, str) or len(path) > 256 or not (path == prefix or path.startswith(prefix + "/")):
            raise KeyError("Unknown camera registry route.")
        camera_id = path[len(prefix) :].removeprefix("/")
        if camera_id and not dns_label(camera_id, 20):
            raise KeyError("Unknown camera registry route.")
        if method not in {"GET", "POST"}:
            raise ValueError("Camera registry supports GET and POST requests.")
        if method == "POST" and not isinstance(payload, dict):
            raise ValueError("A JSON object is required.")
        if method == "GET" and not camera_id:
            return {"cameras": self.list()}
        with self._connection() as db:
            if not camera_id:
                camera, reused = self._create(db, payload or {})
                return {"camera": camera, "reused": reused}
            row = db.execute(
                f"SELECT {_FIELDS} FROM boxmot_attributes.camera_registry WHERE scope=%s AND id=%s"
                + (" FOR UPDATE" if method == "POST" else ""),
                (self.scope, camera_id),
            ).fetchone()
            if row is None:
                raise KeyError("Camera is not registered in this installation.")
            if method == "GET":
                return {"camera": _row(row)}
            return {"camera": self._update(db, row, payload or {})}

    def _create(self, db: Any, body: dict[str, Any]) -> tuple[dict[str, Any], bool]:
        if "revision" in body:
            raise ValueError("A new camera must not specify a revision.")
        spec = _spec(body)
        # Serialize admission so simultaneous creates cannot exceed the limit.
        db.execute("SELECT pg_advisory_xact_lock(%s,1)", (_LOCK_NAMESPACE,))
        if spec["source_type"] == "recording":
            # Reuse the oldest registered camera for the exact cached sequence,
            # including earlier imports that produced separate recording IDs.
            # Ordinary uploads have no binding and retain independent cameras.
            camera_fields = ",".join(f"camera.{field}" for field in _FIELDS.split(","))
            existing = db.execute(
                f"SELECT {camera_fields} FROM boxmot_attributes.materialization_recordings requested "
                "JOIN boxmot_attributes.materialization_recordings retained "
                "ON (retained.build_id,retained.split,retained.sequence_id)="
                "(requested.build_id,requested.split,requested.sequence_id) "
                "JOIN boxmot_attributes.camera_registry camera ON camera.recording_id=retained.recording_id "
                "WHERE requested.recording_id=%s AND camera.scope=%s AND camera.source_type='recording' "
                "ORDER BY camera.created_at,camera.id LIMIT 1",
                (spec["recording_id"], self.scope),
            ).fetchone()
            if existing is not None:
                return _row(existing), True
        count = db.execute(
            "SELECT count(*) AS n FROM boxmot_attributes.camera_registry WHERE scope=%s", (self.scope,)
        ).fetchone()["n"]
        if count >= 64:
            raise RegistryConflict("This camera registry has reached its 64-camera limit.")
        row = db.execute(
            "INSERT INTO boxmot_attributes.camera_registry"
            "(scope,id,name,location,source_type,source_secret,recording_id,capture_backend,detector,enabled,status) "
            f"VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s) ON CONFLICT DO NOTHING RETURNING {_FIELDS}",
            (
                self.scope,
                spec["id"],
                spec["name"],
                spec["location"],
                spec["source_type"],
                _json(spec["source_secret"]) if spec["source_secret"] is not None else None,
                spec["recording_id"],
                spec["capture_backend"],
                spec["detector"],
                spec["enabled"],
                _json(self._recording_pending(spec, 0, 1) if spec["source_type"] == "recording" else self._pending()),
            ),
        ).fetchone()
        if row is None:
            raise RegistryConflict("A camera with this ID is already registered.")
        return _row(row), False

    @staticmethod
    def _pending() -> dict[str, Any]:
        return {"phase": "pending", "message": "Waiting for the camera controller.", "observed_revision": 0}

    @staticmethod
    def _recording_pending(camera: dict[str, Any], generation: int, revision: int) -> dict[str, Any]:
        """Persist queue arrival before the controller sees a processing request."""
        status = {
            "phase": "queued" if camera["enabled"] else "disabled",
            "message": "Waiting for a recording processing slot." if camera["enabled"] else "Processing is stopped.",
            "observed_revision": revision,
            "processing_generation": generation,
            "requested_at": datetime.now(timezone.utc).isoformat(),
        }
        previous = camera.get("status", {})
        if (previous.get("processing_generation") == generation
                and previous.get("terminal_state") in {"completed", "failed"}):
            status["terminal_state"] = previous["terminal_state"]
        return status

    def _update(self, db: Any, current: dict[str, Any], body: dict[str, Any]) -> dict[str, Any]:
        revision = body.get("revision")
        if type(revision) is not int or revision < 1:
            raise ValueError("Updating a camera requires its current revision.")
        if revision != current["revision"]:
            raise RegistryConflict("Camera configuration changed; reload before saving.")
        if body.get("action") == "process":
            if set(body) != {"action", "revision"}:
                raise ValueError("Processing a recording accepts only action and revision.")
            if current["source_type"] != "recording":
                raise ValueError("Only recorded cameras support processing runs.")
            row = db.execute(
                "UPDATE boxmot_attributes.camera_registry SET enabled=true,"
                "processing_generation=processing_generation+1,revision=revision+1,"
                "status=%s,updated_at=clock_timestamp() WHERE scope=%s AND id=%s "
                f"RETURNING {_FIELDS}",
                (_json(self._recording_pending(
                    {**current, "enabled": True}, current["processing_generation"] + 1, revision + 1,
                )), self.scope, current["id"]),
            ).fetchone()
            return _row(row)
        spec = _spec(body, current)
        if spec["recording_id"] != current["recording_id"]:
            raise RegistryConflict("Register a new source to use a different recording.")
        if spec["capture_backend"] != current["capture_backend"] and current["enabled"]:
            raise RegistryConflict("Stop tracking before changing this camera's capture backend.")
        if spec["source_secret"] != current["source_secret"]:
            groups = db.execute(
                "SELECT active_version FROM boxmot_attributes.calibration_groups WHERE camera_ids @> %s FOR UPDATE",
                (_json([current["id"]]),),
            ).fetchall()
            if any(group["active_version"] is not None for group in groups):
                raise RegistryConflict("Invalidate active calibration before changing this camera's source.")
        pending = self._pending()
        if current["source_type"] == "recording":
            pending = self._recording_pending({**current, **spec}, current["processing_generation"], revision + 1)
            if spec["enabled"] == current["enabled"]:
                pending = {**current["status"], "observed_revision": revision + 1}
        row = db.execute(
            "UPDATE boxmot_attributes.camera_registry SET name=%s,location=%s,source_secret=%s,"
            "capture_backend=%s,detector=%s,enabled=%s,"
            "revision=revision+1,status=%s,updated_at=clock_timestamp() WHERE scope=%s AND id=%s "
            f"RETURNING {_FIELDS}",
            (
                spec["name"],
                spec["location"],
                _json(spec["source_secret"]) if spec["source_secret"] is not None else None,
                spec["capture_backend"],
                spec["detector"],
                spec["enabled"],
                _json(pending),
                self.scope,
                current["id"],
            ),
        ).fetchone()
        return _row(row)

    def set_status(self, camera_id: str, revision: int, status: dict[str, Any]) -> bool:
        """Publish bounded controller status only if its desired revision is still current."""
        if not dns_label(camera_id, 20) or type(revision) is not int or revision < 1:
            raise ValueError("Controller status requires a camera ID and positive revision.")
        if not isinstance(status, dict) or set(status) - {
            "phase",
            "message",
            "observed_revision",
            "available_replicas",
            "code",
            "processing_generation",
            "queue_position",
            "terminal_state",
        }:
            raise ValueError("Controller status contains unsupported fields.")
        value = {
            "phase": _text(status.get("phase"), "Camera phase", 32),
            "message": _text(status.get("message", ""), "Camera status message", 512, empty=True),
            "observed_revision": revision,
        }
        if "available_replicas" in status:
            replicas = status["available_replicas"]
            if type(replicas) is not int or not 0 <= replicas <= 1024:
                raise ValueError("Available camera replicas must be an integer between 0 and 1024.")
            value["available_replicas"] = replicas
        if "code" in status:
            code = status["code"]
            if not isinstance(code, str) or re.fullmatch(r"[a-z][a-z0-9_]{0,63}", code) is None:
                raise ValueError("Camera status code must be a lowercase identifier of at most 64 characters.")
            value["code"] = code
        for field, minimum, maximum in (("processing_generation", 0, 2**63 - 1), ("queue_position", 1, 64)):
            if field in status:
                item = status[field]
                if type(item) is not int or not minimum <= item <= maximum:
                    raise ValueError(f"Camera {field} must be an integer between {minimum} and {maximum}.")
                value[field] = item
        if "terminal_state" in status:
            if status["terminal_state"] not in {"completed", "failed"} or "processing_generation" not in value:
                raise ValueError("Terminal recording status requires a generation and completed/failed state.")
            value["terminal_state"] = status["terminal_state"]
        with self._connection() as db:
            row = db.execute(
                "UPDATE boxmot_attributes.camera_registry SET status="
                "jsonb_strip_nulls(jsonb_build_object('requested_at',status->'requested_at',"
                "'terminal_state',status->'terminal_state')) || %s "
                "WHERE scope=%s AND id=%s AND revision=%s "
                "AND (%s::bigint IS NULL OR processing_generation=%s) RETURNING id",
                (_json(value), self.scope, camera_id, revision,
                 value.get("processing_generation"), value.get("processing_generation")),
            ).fetchone()
        return row is not None
