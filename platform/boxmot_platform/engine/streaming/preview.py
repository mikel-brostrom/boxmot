"""Sample exact tracking frames into PostgreSQL through a bounded work slot."""

from __future__ import annotations

import copy
import json
import queue
import threading
import time
from dataclasses import asdict
from typing import Any
from uuid import uuid4

from boxmot_platform.attributes.database import connect, ensure_schema
from boxmot_platform.attributes.evidence import lock_evidence, prune_evidence
from boxmot_platform.engine.config.monitor import PreviewConfig


def configure_archive(database_url_env: str, config: PreviewConfig, camera_id: str) -> None:
    """Persist policy for atomic crops and maintenance, including stopped cameras."""
    from psycopg.types.json import Jsonb

    with connect(database_url_env) as db, db.transaction():
        ensure_schema(db)
        lock_evidence(db, camera_id)
        db.execute(
            """INSERT INTO boxmot_attributes.archive_policies(camera_id,config) VALUES(%s,%s)
            ON CONFLICT(camera_id) DO UPDATE SET config=EXCLUDED.config""",
            (camera_id, Jsonb(asdict(config))),
        )
        prune_evidence(db, camera_id)


class PreviewArchive:
    """Copy sampled inputs without waiting for image encoding or database I/O."""

    def __init__(self, database_url_env: str, config: PreviewConfig, camera_id: str) -> None:
        self.config, self.camera_id = config, camera_id
        self.database_url_env = database_url_env
        configure_archive(database_url_env, config, camera_id)
        self._db = None
        self._lock = threading.Lock()
        self._frames: queue.Queue = queue.Queue(maxsize=1)
        self._stop = threading.Event()
        self._next = 0.0
        self.committed = self.dropped = self.failures = 0
        self._thread = threading.Thread(target=self._run, name="boxmot-preview", daemon=True)
        self._thread.start()

    def submit(self, image: Any, metadata: dict[str, Any]) -> None:
        """Offer an immutable sample, dropping overload instead of stalling tracking."""
        now = time.monotonic()
        if self._stop.is_set() or now < self._next:
            return
        self._next = now + 1 / self.config.fps
        try:
            self._frames.put_nowait((image.copy(), copy.deepcopy(metadata)))
        except queue.Full:
            self.dropped += 1

    def add_frame(self, metadata: dict[str, Any], image: bytes) -> str | None:
        """Commit one encoded frame and prune its camera in the same transaction."""
        from psycopg.types.json import Jsonb

        if metadata["camera_id"] != self.camera_id:
            raise ValueError("Frame belongs to another camera.")
        identity = uuid4().hex
        data = {**metadata, "id": identity}
        size = len(json.dumps(data, allow_nan=False, separators=(",", ":")).encode()) + len(image)
        if size > min(self.config.max_bytes, 4 * 1024 * 1024):
            self.dropped += 1
            return None
        with self._lock:
            try:
                if self._db is None or self._db.closed:
                    self._db = connect(self.database_url_env)
                with self._db.transaction():
                    lock_evidence(self._db, self.camera_id)
                    self._db.execute(
                        """INSERT INTO boxmot_attributes.frames
                        (id,camera_id,seen,session,generation,observed,metadata,image,size)
                        VALUES(%s,%s,%s,%s,%s,%s,%s,%s,%s)""",
                        (
                            identity,
                            self.camera_id,
                            data["captured_at_unix_s"],
                            data["session_id"],
                            data["generation"],
                            data["timestamp_s"],
                            Jsonb(data),
                            image,
                            size,
                        ),
                    )
                    prune_evidence(self._db, self.camera_id)
                self.committed += 1
            except Exception:
                if self._db is not None:
                    self._db.close()
                    self._db = None
                raise
        return identity

    def _run(self) -> None:
        """Drain the single frame slot; PostgreSQL failures affect samples only."""
        import cv2

        while not self._stop.is_set() or not self._frames.empty():
            try:
                image, metadata = self._frames.get(timeout=0.1)
            except queue.Empty:
                continue
            try:
                height, width = image.shape[:2]
                if width > self.config.width:
                    image = cv2.resize(image, (self.config.width, max(1, round(height * self.config.width / width))))
                ok, encoded = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 75])
                if not ok:
                    raise ValueError("Preview JPEG encoding failed.")
                self.add_frame({**metadata, "width": width, "height": height}, encoded.tobytes())
            except Exception:
                self.failures += 1
            finally:
                self._frames.task_done()

    def flush(self, timeout: float = 5) -> bool:
        """Wait a bounded time for accepted frame writes to complete."""
        deadline = time.monotonic() + timeout
        with self._frames.all_tasks_done:
            while self._frames.unfinished_tasks:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return False
                self._frames.all_tasks_done.wait(remaining)
        return True

    def close(self) -> None:
        """Drain accepted samples within the stream's shutdown budget."""
        self._stop.set()
        self._thread.join(timeout=4)
        if self._thread.is_alive() and self._db is not None:
            self._db.cancel()
            self._thread.join(timeout=1)
        if not self._thread.is_alive():
            with self._lock:
                if self._db is not None:
                    self._db.close()
