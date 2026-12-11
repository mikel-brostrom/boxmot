"""Versioned PostgreSQL calibration workflow for the deployed monitor.

One background consumer estimates bounded jobs. A PostgreSQL session lock spans
claim, computation and completion, so another process can recover a validating
job after the owner exits without estimating it concurrently.
"""

from __future__ import annotations

import base64
import binascii
import hashlib
import io
import logging
import re
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any
from uuid import uuid4

from PIL import Image, UnidentifiedImageError

from boxmot_platform.attributes.database import connect, ensure_schema, prune_calibration_captures
from boxmot_platform.calibration.geometry import calibrate_group, dimensions, normalize_camera, thresholds

_LOCK_NAMESPACE = 1128352841
LOGGER = logging.getLogger("boxmot")
_CAMERA_ID = re.compile(r"[a-z0-9][a-z0-9-]{0,19}")
_GROUP_ID = re.compile(r"[a-z0-9][a-z0-9-]{0,63}")
_CAPTURE_FIELDS = "id,camera_id,width,height,encoded_width,encoded_height,sha256,frame_id,created_at,expires_at"


class CalibrationConflict(RuntimeError):
    """A revision, active version or bounded workflow capacity has changed."""


def _json(value: Any) -> Any:
    from psycopg.types.json import Jsonb

    return Jsonb(value)


def _row(value: dict[str, Any]) -> dict[str, Any]:
    """Serialize database timestamps without altering immutable JSON documents."""
    return {key: item.isoformat() if hasattr(item, "isoformat") else item for key, item in value.items()}


def _text(value: Any, name: str, maximum: int = 128) -> str:
    if not isinstance(value, str) or not value.strip() or len(value) > maximum or any(ord(c) < 32 for c in value):
        raise ValueError(f"{name} must contain 1 to {maximum} printable characters.")
    return value.strip()


class CalibrationStore:
    """Bounded calibration jobs, independent capture retention and atomic activation."""

    def __init__(
        self,
        database_url_env: str,
        cameras: list[str],
        capture_retention_seconds: int = 86400,
        capture_max_bytes: int = 67108864,
        *,
        process_jobs: bool = True,
    ) -> None:
        self.set_cameras(cameras)
        if (
            type(capture_retention_seconds) is not int
            or not 1 <= capture_retention_seconds <= 604800
            or type(capture_max_bytes) is not int
            or not 1 <= capture_max_bytes <= 1073741824
        ):
            raise ValueError("Calibration capture retention must be 1 second to 7 days and 1 byte to 1 GiB.")
        self.database_url_env = database_url_env
        self.capture_retention_seconds = float(capture_retention_seconds)
        self.capture_max_bytes = capture_max_bytes
        self._slots = threading.BoundedSemaphore(8)
        self._stop = threading.Event()
        self._wake = threading.Event()
        if not isinstance(process_jobs, bool):
            raise ValueError("process_jobs must be a boolean.")
        with connect(database_url_env) as db:
            ensure_schema(db)
        self._worker = None
        if process_jobs:
            self._worker = threading.Thread(target=self._work, name="boxmot-calibration", daemon=True)
            self._worker.start()

    def set_cameras(self, cameras: list[str]) -> None:
        """Refresh configured camera identities after a registry change."""
        if (
            not isinstance(cameras, list)
            or len(cameras) > 128
            or any(not isinstance(c, str) or not _CAMERA_ID.fullmatch(c) for c in cameras)
            or len(set(cameras)) != len(cameras)
        ):
            raise ValueError("Calibration requires at most 128 distinct configured camera identities.")
        self.cameras = frozenset(cameras)

    @contextmanager
    def _connection(self) -> Iterator[Any]:
        if self._stop.is_set():
            raise RuntimeError("Calibration store is closed.")
        if not self._slots.acquire(timeout=2):
            raise CalibrationConflict("Calibration is busy; retry shortly.")
        try:
            with connect(self.database_url_env) as db, db.transaction():
                yield db
        finally:
            self._slots.release()

    def close(self) -> None:
        """Stop accepting work and let the bounded background task finish."""
        self._stop.set()
        self._wake.set()
        if self._worker is not None:
            self._worker.join(timeout=5)

    def _group(self, db: Any, group_id: str, *, lock: bool = False) -> dict[str, Any]:
        row = db.execute(
            "SELECT * FROM boxmot_attributes.calibration_groups WHERE id=%s" + (" FOR UPDATE" if lock else ""),
            (group_id,),
        ).fetchone()
        if row is None or not set(row["camera_ids"]).issubset(self.cameras):
            raise KeyError("Calibration group was not found for these cameras.")
        return _row(row)

    def _captures(self, db: Any, group_id: str) -> list[dict[str, Any]]:
        rows = db.execute(
            f"SELECT {_CAPTURE_FIELDS} FROM boxmot_attributes.calibration_captures "
            "WHERE group_id=%s AND expires_at>clock_timestamp() "
            "AND created_at>clock_timestamp()-(%s * interval '1 second') ORDER BY created_at DESC,id DESC LIMIT 1000",
            (group_id, self.capture_retention_seconds),
        ).fetchall()
        return [_row(row) for row in rows]

    def request(self, method: str, path: str, payload: dict[str, Any] | None = None) -> dict[str, Any]:
        """Handle calibration routes with bounded inputs and version checks."""
        if not isinstance(path, str) or len(path) > 256 or not path.startswith("/api/calibration/"):
            raise KeyError("Unknown calibration route.")
        parts = path.removeprefix("/api/calibration/").strip("/").split("/")
        if method not in {"GET", "POST"}:
            raise ValueError("Calibration supports GET and POST requests.")
        if method == "POST" and not isinstance(payload, dict):
            raise ValueError("A JSON object is required.")
        body = payload or {}
        with self._connection() as db:
            if parts == ["groups"]:
                if method == "GET":
                    rows = db.execute(
                        "SELECT * FROM boxmot_attributes.calibration_groups ORDER BY name,id LIMIT 128"
                    ).fetchall()
                    return {"groups": [_row(row) for row in rows if set(row["camera_ids"]).issubset(self.cameras)]}
                return self._create_group(db, body)
            if len(parts) == 2 and parts[0] == "captures" and method == "GET":
                row = db.execute(
                    f"SELECT {_CAPTURE_FIELDS},group_id,image FROM boxmot_attributes.calibration_captures "
                    "WHERE id=%s AND expires_at>clock_timestamp() "
                    "AND created_at>clock_timestamp()-(%s * interval '1 second')",
                    (parts[1], self.capture_retention_seconds),
                ).fetchone()
                if row is None:
                    raise KeyError("Calibration capture has expired or was not found.")
                self._group(db, row.pop("group_id"))
                row["image"] = "data:image/jpeg;base64," + base64.b64encode(row["image"]).decode("ascii")
                return {"capture": _row(row)}
            if len(parts) not in {2, 3, 4} or parts[0] != "groups" or not _GROUP_ID.fullmatch(parts[1]):
                raise KeyError("Unknown calibration route.")
            group = self._group(db, parts[1], lock=method == "POST")
            if len(parts) == 4 and parts[2] == "versions" and method == "GET":
                version = db.execute(
                    "SELECT id,label,status,created_at,document,report,error "
                    "FROM boxmot_attributes.calibration_versions WHERE group_id=%s AND id=%s",
                    (group["id"], parts[3]),
                ).fetchone()
                if version is None:
                    raise KeyError("Calibration version was not found in this group.")
                return {"version": _row(version)}
            if len(parts) == 2 and method == "GET":
                versions = db.execute(
                    "SELECT id,label,status,created_at,error "
                    "FROM boxmot_attributes.calibration_versions "
                    "WHERE group_id=%s ORDER BY created_at DESC,id DESC LIMIT 1000",
                    (group["id"],),
                ).fetchall()
                history = db.execute(
                    "SELECT id,version_id,previous_version,action,reason,created_at "
                    "FROM boxmot_attributes.calibration_history "
                    "WHERE group_id=%s ORDER BY id DESC LIMIT 100",
                    (group["id"],),
                ).fetchall()
                return {
                    "group": group,
                    "versions": [_row(row) for row in versions],
                    "captures": self._captures(db, group["id"]),
                    "activation_history": [_row(row) for row in history],
                }
            if method != "POST" or len(parts) != 3:
                raise KeyError("Unknown calibration route.")
            if parts[2] == "mode":
                return self._mode(db, group, body)
            if group["mode"] != "overlapping":
                raise CalibrationConflict(
                    "Independent camera groups do not require calibration; select overlapping mode first."
                )
            if parts[2] == "captures":
                return self._capture(db, group, body)
            if parts[2] == "versions":
                return self._version(db, group, body)
            if parts[2] in {"activate", "invalidate"}:
                return self._activate(db, group, body, invalidate=parts[2] == "invalidate")
            raise KeyError("Unknown calibration route.")

    def _create_group(self, db: Any, body: dict[str, Any]) -> dict[str, Any]:
        group_id, name, camera_ids = body.get("id"), _text(body.get("name"), "Group name"), body.get("camera_ids")
        mode = body.get("mode", "independent")
        if not isinstance(mode, str) or mode not in {"independent", "overlapping"}:
            raise ValueError("Group mode must be independent or overlapping.")
        if not isinstance(group_id, str) or not _GROUP_ID.fullmatch(group_id):
            raise ValueError("Group ID must use 1 to 64 lowercase letters, digits or hyphens.")
        if (
            not isinstance(camera_ids, list)
            or not 1 <= len(camera_ids) <= 16
            or any(not isinstance(camera, str) or camera not in self.cameras for camera in camera_ids)
            or len(set(camera_ids)) != len(camera_ids)
        ):
            raise ValueError("A group requires 1 to 16 distinct configured cameras.")
        db.execute("SELECT pg_advisory_xact_lock(%s,4)", (_LOCK_NAMESPACE,))
        if db.execute("SELECT count(*) AS n FROM boxmot_attributes.calibration_groups").fetchone()["n"] >= 128:
            raise CalibrationConflict("The calibration group limit has been reached.")
        row = db.execute(
            "INSERT INTO boxmot_attributes.calibration_groups(id,name,camera_ids,mode) VALUES (%s,%s,%s,%s) "
            "ON CONFLICT DO NOTHING RETURNING *",
            (group_id, name, _json(camera_ids), mode),
        ).fetchone()
        if row is None:
            raise CalibrationConflict("A calibration group with this ID already exists.")
        return {"group": _row(row)}

    def _mode(self, db: Any, group: dict[str, Any], body: dict[str, Any]) -> dict[str, Any]:
        """Change group purpose without discarding calibration versions or history."""
        mode = body.get("mode")
        if not isinstance(mode, str) or mode not in {"independent", "overlapping"}:
            raise ValueError("Group mode must be independent or overlapping.")
        if body.get("expected_active_version") != group["active_version"]:
            raise CalibrationConflict("The active calibration changed; refresh before applying this action.")
        if group["active_version"] is not None and mode != group["mode"]:
            raise CalibrationConflict("Invalidate the active calibration before changing this group's mode.")
        row = db.execute(
            "UPDATE boxmot_attributes.calibration_groups SET mode=%s WHERE id=%s RETURNING *",
            (mode, group["id"]),
        ).fetchone()
        return {"group": _row(row)}

    def _capture(self, db: Any, group: dict[str, Any], body: dict[str, Any]) -> dict[str, Any]:
        camera = body.get("camera_id")
        if camera not in group["camera_ids"]:
            raise ValueError("Capture camera must belong to this group.")
        width, height = dimensions(body.get("width"), body.get("height"))
        encoded = body.get("image")
        maximum = min(4 * 1024 * 1024, self.capture_max_bytes)
        if (
            not isinstance(encoded, str)
            or not encoded.startswith("data:image/jpeg;base64,")
            or len(encoded) > maximum * 4 // 3 + 64
        ):
            raise ValueError("Capture must be a JPEG data URL within the capture size limit.")
        try:
            raw = base64.b64decode(encoded.split(",", 1)[1], validate=True)
        except (ValueError, binascii.Error):
            raise ValueError("Capture JPEG encoding is invalid.") from None
        if not raw or len(raw) > maximum:
            raise ValueError("Capture exceeds the image or archive size limit.")
        try:
            with Image.open(io.BytesIO(raw)) as image:
                encoded_width, encoded_height = image.size
                if image.getexif().get(274, 1) != 1:
                    raise ValueError(
                        "Capture JPEG must have normal EXIF orientation; rotate and export it before upload."
                    )
                if (
                    image.format != "JPEG"
                    or max(image.size) > 4096
                    or min(image.size) < 2
                    or encoded_width * encoded_height > 8388608
                ):
                    raise ValueError("Encoded JPEG must be at most 4096 pixels per side and 8 megapixels.")
                if abs(encoded_width / width - encoded_height / height) > max(1 / width, 1 / height):
                    raise ValueError("Capture aspect ratio must match the original camera image.")
                image.load()
        except (UnidentifiedImageError, OSError, Image.DecompressionBombError):
            raise ValueError("Capture must contain a valid, bounded JPEG image.") from None
        frame_id = body.get("frame_id")
        if frame_id is not None:
            frame_id = _text(frame_id, "Source frame ID", 256)
        db.execute("SELECT pg_advisory_xact_lock(%s,3)", (_LOCK_NAMESPACE,))
        self._prune(db, group_id=group["id"], incoming=len(raw))
        row = db.execute(
            "INSERT INTO boxmot_attributes.calibration_captures "
            "(id,group_id,camera_id,width,height,encoded_width,encoded_height,sha256,frame_id,expires_at,image,size) "
            "VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,clock_timestamp()+(%s * interval '1 second'),%s,%s) "
            f"RETURNING {_CAPTURE_FIELDS}",
            (
                uuid4().hex,
                group["id"],
                camera,
                width,
                height,
                encoded_width,
                encoded_height,
                hashlib.sha256(raw).hexdigest(),
                frame_id,
                self.capture_retention_seconds,
                raw,
                len(raw),
            ),
        ).fetchone()
        return {"capture": _row(row)}

    def _version(self, db: Any, group: dict[str, Any], body: dict[str, Any]) -> dict[str, Any]:
        label = _text(body.get("label"), "Version label")
        limits = thresholds(body.get("thresholds"))
        cameras = body.get("cameras")
        if not isinstance(cameras, list) or len(cameras) != len(group["camera_ids"]):
            raise ValueError("A version must calibrate every camera in the group together.")
        ids = [camera.get("camera_id") if isinstance(camera, dict) else None for camera in cameras]
        if any(not isinstance(camera, str) for camera in ids) or set(ids) != set(group["camera_ids"]):
            raise ValueError("A version must include each group camera exactly once.")
        document = {
            "coordinate_system": {"kind": "ground_plane", "units": "metres"},
            "thresholds": limits,
            "cameras": [],
        }
        for camera in cameras:
            capture_id = _text(camera.get("capture_id"), "Capture ID", 64)
            row = db.execute(
                f"SELECT {_CAPTURE_FIELDS} FROM boxmot_attributes.calibration_captures "
                "WHERE id=%s AND group_id=%s AND camera_id=%s AND expires_at>clock_timestamp() "
                "AND created_at>clock_timestamp()-(%s * interval '1 second')",
                (capture_id, group["id"], camera["camera_id"], self.capture_retention_seconds),
            ).fetchone()
            if row is None:
                raise ValueError("Every camera requires a retained capture from this group.")
            normalized = normalize_camera(camera, width=row["width"], height=row["height"])
            document["cameras"].append(
                {"camera_id": camera["camera_id"], "capture_id": capture_id, "capture": _row(row), **normalized}
            )
        db.execute("SELECT pg_advisory_xact_lock(%s,2)", (_LOCK_NAMESPACE,))
        pending = db.execute(
            "SELECT count(*) AS n FROM boxmot_attributes.calibration_versions WHERE status IN ('queued','validating')"
        ).fetchone()["n"]
        count = db.execute(
            "SELECT count(*) AS n FROM boxmot_attributes.calibration_versions WHERE group_id=%s", (group["id"],)
        ).fetchone()["n"]
        if pending >= 16 or count >= 1000:
            raise CalibrationConflict("The calibration job or version limit has been reached.")
        row = db.execute(
            "INSERT INTO boxmot_attributes.calibration_versions(id,group_id,label,status,document) "
            "VALUES (%s,%s,%s,'queued',%s) RETURNING id,label,status,created_at,document,report,error",
            (uuid4().hex, group["id"], label, _json(document)),
        ).fetchone()
        self._wake.set()
        return {"version": _row(row)}

    def _activate(self, db: Any, group: dict[str, Any], body: dict[str, Any], *, invalidate: bool) -> dict[str, Any]:
        if "expected_active_version" not in body:
            raise ValueError("expected_active_version is required, including null for an inactive group.")
        if body["expected_active_version"] != group["active_version"]:
            raise CalibrationConflict("The active calibration changed; refresh before applying this action.")
        reason = _text(body.get("reason"), "Invalidation reason", 512) if invalidate else None
        version_id = None if invalidate else _text(body.get("version_id"), "Version ID", 64)
        if not invalidate:
            version = db.execute(
                "SELECT status,document,report FROM boxmot_attributes.calibration_versions WHERE id=%s AND group_id=%s",
                (version_id, group["id"]),
            ).fetchone()
            if version is None:
                raise KeyError("Calibration version was not found in this group.")
            if version["status"] != "valid" or not version["report"] or not version["report"]["accepted"]:
                raise CalibrationConflict("Only a version that passes held-out validation can be activated.")
        elif group["active_version"] is None:
            raise CalibrationConflict("There is no active calibration to invalidate.")
        updated = db.execute(
            "UPDATE boxmot_attributes.calibration_groups SET active_version=%s,invalidated_reason=%s "
            "WHERE id=%s RETURNING *",
            (version_id, reason, group["id"]),
        ).fetchone()
        db.execute(
            "INSERT INTO boxmot_attributes.calibration_history(group_id,version_id,previous_version,action,reason) "
            "VALUES (%s,%s,%s,%s,%s)",
            (
                group["id"],
                version_id if version_id is not None else group["active_version"],
                group["active_version"],
                "invalidate" if invalidate else "activate",
                reason,
            ),
        )
        return {"group": _row(updated)}

    def _prune(self, db: Any, *, group_id: str | None = None, incoming: int = 0) -> int:
        """Delete oldest capture bytes; immutable version documents are independent."""
        deleted = prune_calibration_captures(db)
        groups = (
            [group_id]
            if group_id
            else [
                row["id"]
                for row in db.execute(
                    "SELECT id,camera_ids FROM boxmot_attributes.calibration_groups LIMIT 128"
                ).fetchall()
                if set(row["camera_ids"]).issubset(self.cameras)
            ]
        )
        for group in groups:
            db.execute(
                "UPDATE boxmot_attributes.calibration_captures "
                "SET expires_at=LEAST(expires_at,created_at+(%s * interval '1 second')) WHERE group_id=%s",
                (self.capture_retention_seconds, group),
            )
            rows = db.execute(
                "SELECT id,size FROM boxmot_attributes.calibration_captures WHERE group_id=%s "
                "ORDER BY created_at DESC,id DESC LIMIT 1001",
                (group,),
            ).fetchall()
            total, remove = incoming, []
            for i, row in enumerate(rows):
                total += row["size"]
                if total > self.capture_max_bytes or i >= 1000 - int(incoming > 0):
                    remove.append(row["id"])
            if remove:
                deleted += db.execute(
                    "DELETE FROM boxmot_attributes.calibration_captures WHERE id=ANY(%s)", (remove,)
                ).rowcount
        deleted += prune_calibration_captures(db)
        return deleted

    def prune(self) -> dict[str, int]:
        """Apply capture age and per-group encoded-byte limits outside camera workers."""
        with self._connection() as db:
            db.execute("SELECT pg_advisory_xact_lock(%s,3)", (_LOCK_NAMESPACE,))
            return {"captures_deleted": self._prune(db)}

    def _run_one(self) -> bool:
        with connect(self.database_url_env) as db:
            if not db.execute("SELECT pg_try_advisory_lock(%s,1) AS owned", (_LOCK_NAMESPACE,)).fetchone()["owned"]:
                return False
            # Session close releases this lock even after interruption or a
            # failed transaction. A persisted 'validating' row is recoverable.
            row = db.execute(
                "SELECT id,document FROM boxmot_attributes.calibration_versions "
                "WHERE status IN ('queued','validating') "
                "ORDER BY created_at,id LIMIT 1"
            ).fetchone()
            if row is None:
                return False
            db.execute(
                "UPDATE boxmot_attributes.calibration_versions SET status='validating' WHERE id=%s", (row["id"],)
            )
            try:
                report = calibrate_group(row["document"])
            except ValueError as error:
                db.execute(
                    "UPDATE boxmot_attributes.calibration_versions SET status='failed',error=%s WHERE id=%s",
                    (str(error)[:512], row["id"]),
                )
            except Exception as error:
                LOGGER.warning(f"Calibration estimation failed ({type(error).__name__}).")
                db.execute(
                    "UPDATE boxmot_attributes.calibration_versions "
                    "SET status='failed',error='Calibration estimation failed.' WHERE id=%s",
                    (row["id"],),
                )
            else:
                db.execute(
                    "UPDATE boxmot_attributes.calibration_versions SET status=%s,report=%s,error=NULL WHERE id=%s",
                    ("valid" if report["accepted"] else "rejected", _json(report), row["id"]),
                )
            return True

    def _work(self) -> None:
        next_prune = 0.0
        while not self._stop.is_set():
            self._wake.clear()
            try:
                if time.monotonic() >= next_prune:
                    self.prune()
                    next_prune = time.monotonic() + 60
                if self._run_one():
                    continue
            except Exception as error:
                if not self._stop.is_set():
                    LOGGER.warning(f"Calibration background work unavailable ({type(error).__name__}).")
            self._wake.wait(timeout=1)
