"""Atomic PostgreSQL image evidence and bounded per-camera retention."""

from __future__ import annotations

import json
import math
from typing import Any

from boxmot.attributes.models import AttributeResult

_PAGE_SIZE = 1000


def lock_evidence(db: Any, camera_id: str, *, wait: bool = True) -> bool:
    """Serialize archive writes within the caller's transaction, independently of ownership.

    A caller that also owns a camera lease must lock that lease first. Archive
    readers need neither lock. Maintenance skips busy archives between pages.
    """
    key = "boxmot:evidence:" + camera_id
    if wait:
        db.execute("SELECT pg_advisory_xact_lock(hashtextextended(%s,0))", (key,))
        return True
    return db.execute("SELECT pg_try_advisory_xact_lock(hashtextextended(%s,0)) AS locked", (key,)).fetchone()["locked"]


def _policy(db: Any, camera_id: str) -> dict[str, Any] | None:
    """Read the deployment-owned policy without depending on engine configuration."""
    row = db.execute(
        "SELECT config FROM boxmot_attributes.archive_policies WHERE camera_id=%s", (camera_id,)
    ).fetchone()
    return row["config"] if row is not None else None


def _crop_rows(
    camera_id: str,
    result: AttributeResult | dict[str, Any],
    images: tuple[bytes, ...],
    retained: float,
    max_bytes: int,
) -> list[tuple[Any, ...]]:
    """Validate and detach exact JPEG provenance without copying model output."""
    if isinstance(result, AttributeResult):
        data = {
            "status": result.status,
            "run_id": result.run_id,
            "generation": result.generation,
            "track_id": result.track_id,
            "class_id": result.class_id,
            "model": result.model,
            "samples": [sample.to_dict() for sample in result.samples],
        }
    else:
        data = result
    if data.get("status") != "completed":
        return []
    samples = data.get("samples", ())
    if not 1 <= len(samples) <= 5 or len(samples) != len(images):
        raise ValueError("Crop evidence requires one to five aligned samples and images.")
    session = data.get("run_id", data.get("session_id"))
    generation, track_id = data["generation"], data["track_id"]
    if not isinstance(session, str) or not 1 <= len(session) <= 256:
        raise ValueError("Crop evidence requires a bounded session ID.")
    if data.get("session_id", session) != session:
        raise ValueError("Crop session and run IDs must match.")
    for identity in (generation, track_id):
        if isinstance(identity, bool) or not isinstance(identity, int) or not 0 <= identity <= 2**63 - 1:
            raise ValueError("Crop generation and track must be nonnegative integers.")
    model, class_id = data.get("model"), data.get("class_id")
    if model is not None and (not isinstance(model, str) or len(model) > 1024):
        raise ValueError("Crop model must be a bounded name.")
    if class_id is not None and (isinstance(class_id, bool) or not isinstance(class_id, int)):
        raise ValueError("Crop class must be an integer.")
    rows, sample_ids = [], set()
    for sample, image in zip(samples, images):
        sample_id = sample.get("sample_id")
        if not isinstance(sample_id, str) or not 1 <= len(sample_id) <= 256:
            raise ValueError("Crop evidence requires a bounded source sample ID.")
        if sample_id in sample_ids:
            raise ValueError("Crop evidence requires distinct source sample IDs.")
        sample_ids.add(sample_id)
        frame_index, timestamp = sample.get("frame_index"), sample.get("timestamp_s")
        if frame_index is not None and (
            isinstance(frame_index, bool) or not isinstance(frame_index, int) or not 0 <= frame_index <= 2**63 - 1
        ):
            raise ValueError("Crop frame index must be a nonnegative integer.")
        if timestamp is not None and (
            isinstance(timestamp, bool) or not isinstance(timestamp, (int, float)) or not math.isfinite(timestamp)
        ):
            raise ValueError("Crop source time must be finite.")
        if not isinstance(image, bytes) or not image.startswith(b"\xff\xd8\xff"):
            raise ValueError("Crop evidence must contain encoded JPEG bytes.")
        if len(image) > max_bytes:
            continue
        metadata = {
            "camera_id": camera_id,
            "session_id": session,
            "run_id": session,
            "generation": generation,
            "track_id": track_id,
            "class_id": class_id,
            "model": model,
            "sample_id": sample_id,
            "frame_index": frame_index,
            "timestamp_s": timestamp,
            "retained_at_unix_s": retained,
        }
        payload = json.dumps(metadata, allow_nan=False, separators=(",", ":"))
        size = len(payload.encode()) + len(image)
        if len(payload.encode()) > 16384:
            raise ValueError("Crop evidence metadata exceeds the viewer limit.")
        if size > max_bytes:
            continue
        rows.append((camera_id, session, generation, track_id, sample_id, retained, payload, image, size))
    return rows


def retain_crops(db: Any, camera_id: str, result: AttributeResult | dict[str, Any], images: tuple[bytes, ...]) -> int:
    """Retain successful analysis inputs inside the result's existing transaction.

    Failures propagate so result publication, crop retention, and removal of
    queued work roll back together. Size/age eviction can immediately remove
    inputs that exceed policy or the 4 MiB per-image viewer limit. Finite runs
    never call this camera-owned path.
    """
    policy = _policy(db, camera_id)
    if policy is None or policy.get("enabled") is not True:
        return 0
    lock_evidence(db, camera_id)
    # Re-read after waiting for a policy update or another archive writer.
    policy = _policy(db, camera_id)
    if policy is None or policy.get("enabled") is not True:
        return 0
    retained = float(db.execute("SELECT EXTRACT(EPOCH FROM clock_timestamp()) AS now").fetchone()["now"])
    rows = _crop_rows(camera_id, result, images, retained, min(policy["crop_max_bytes"], 4 * 1024 * 1024))
    if rows:
        with db.cursor() as cursor:
            cursor.executemany(
                """INSERT INTO boxmot_attributes.retained_crops
                (camera_id,session,generation,track,sample,retained,metadata,image,size)
                VALUES (%s,%s,%s,%s,%s,%s,%s::jsonb,%s,%s) ON CONFLICT DO NOTHING""",
                rows,
            )
    _prune_camera(db, camera_id, policy)
    return len(rows)


def _prune_images(
    db: Any,
    camera_id: str,
    *,
    table: str,
    time_column: str,
    order: str,
    retention_seconds: int,
    max_bytes: int,
    max_count: int | None = None,
) -> int:
    """Delete one bounded oldest-first page; SQL identifiers are internal constants."""
    deleted = db.execute(
        f"""DELETE FROM boxmot_attributes.{table} WHERE ctid IN (
        SELECT ctid FROM boxmot_attributes.{table} WHERE camera_id=%s
        AND {time_column}<EXTRACT(EPOCH FROM clock_timestamp())-%s
        ORDER BY {order} LIMIT %s)""",
        (camera_id, retention_seconds, _PAGE_SIZE),
    ).rowcount
    if deleted == _PAGE_SIZE:
        return deleted
    totals = db.execute(
        f"""SELECT count(*) AS count,COALESCE(sum(size),0) AS bytes
        FROM boxmot_attributes.{table} WHERE camera_id=%s""",
        (camera_id,),
    ).fetchone()
    count, size = totals["count"], totals["bytes"]
    if size <= max_bytes and (max_count is None or count <= max_count):
        return deleted
    candidates = db.execute(
        f"""SELECT size FROM boxmot_attributes.{table} WHERE camera_id=%s
        ORDER BY {order} LIMIT %s""",
        (camera_id, _PAGE_SIZE - deleted),
    ).fetchall()
    remove = 0
    for candidate in candidates:
        if size <= max_bytes and (max_count is None or count <= max_count):
            break
        size -= candidate["size"]
        count -= 1
        remove += 1
    if remove:
        deleted += db.execute(
            f"""DELETE FROM boxmot_attributes.{table} WHERE ctid IN (
            SELECT ctid FROM boxmot_attributes.{table} WHERE camera_id=%s ORDER BY {order} LIMIT %s)""",
            (camera_id, remove),
        ).rowcount
    return deleted


def _prune_camera(db: Any, camera_id: str, policy: dict[str, Any]) -> int:
    """Apply persisted policy without importing engine workflow settings."""
    names = ("retention_seconds", "max_frames", "max_bytes", "crop_retention_seconds", "crop_max_bytes")
    for name in names:
        value = policy.get(name)
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError(f"Archive policy {name} must be a positive integer.")
    removed = _prune_images(
        db,
        camera_id,
        table="frames",
        time_column="seen",
        order="seen,id",
        retention_seconds=policy["retention_seconds"],
        max_bytes=policy["max_bytes"],
        max_count=policy["max_frames"],
    )
    return removed + _prune_images(
        db,
        camera_id,
        table="retained_crops",
        time_column="retained",
        order="retained,session,generation,track,sample",
        retention_seconds=policy["crop_retention_seconds"],
        max_bytes=policy["crop_max_bytes"],
    )


def prune_evidence(db: Any, camera_id: str) -> int:
    """Prune one page per image table, skipping concurrently busy cameras.

    Large backlogs after a policy reduction converge across bounded calls, so
    maintenance releases camera archive locks between deletion pages.
    """
    with db.transaction():
        if not lock_evidence(db, camera_id, wait=False):
            return 0
        policy = _policy(db, camera_id)
        return _prune_camera(db, camera_id, policy) if policy is not None else 0
