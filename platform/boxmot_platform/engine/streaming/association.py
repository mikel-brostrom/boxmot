"""Nonblocking, bounded observation publication independent of sampled imagery."""

from __future__ import annotations

import json
import math
import queue
import threading
import time
from typing import Any

from boxmot.engine.tracking.sinks import _json_tracks
from boxmot_platform.association.limits import (
    MAX_EMBEDDING_DIMENSIONS,
    MAX_OBSERVATION_BYTES,
    MAX_OBSERVATION_TRACKS,
)
from boxmot_platform.attributes.streams import OwnershipLost
from boxmot_platform.engine.config.association import AssociationPublisherConfig


class AssociationPublisher:
    """Retry metadata delivery without placing database waits on local inference."""

    def __init__(self, database_url_env: str, config: AssociationPublisherConfig, ownership: Any) -> None:
        self.database_url_env = database_url_env
        self.config = config
        self.ownership = ownership
        self._queue: queue.Queue = queue.Queue(maxsize=config.queue_size)
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._bytes = 0
        self._next = 0.0
        self._previous_clock: tuple[float, float] | None = None
        self.queued = self.committed = self.dropped = self.failures = self.missing_embeddings = 0
        self.reason = "starting"
        self._thread = threading.Thread(target=self._run, name="boxmot-association-publisher", daemon=True)
        self._thread.start()

    def submit(
        self,
        result: Any,
        *,
        session_id: str,
        generation: int,
        sequence: int,
        timestamp_s: float,
        captured_at: float,
        width: int,
        height: int,
    ) -> None:
        """Copy eligible metadata only, retaining no image or GPU-backed tensors."""
        now = time.monotonic()
        if self._stop.is_set() or now < self._next:
            return
        self._next = now + 1 / self.config.fps
        clock = time.time()
        if self._previous_clock is not None:
            wall, monotonic = self._previous_clock
            if abs((clock - wall) - (now - monotonic)) > max(1, self.config.timing_uncertainty_s * 4):
                self._previous_clock = (clock, now)
                self.dropped += 1
                self.reason = "clock_discontinuity"
                return
        self._previous_clock = (clock, now)
        rows = _json_tracks(result, include_attributes=False)
        if len(rows) > MAX_OBSERVATION_TRACKS:
            self.dropped += 1
            self.reason = "too_many_tracks"
            return
        embeddings = getattr(result.detections, "embeddings", None) if self.config.include_embeddings else None
        tracks = []
        for row in rows:
            # Predicted boxes have no observation in this frame and must not
            # supply independent evidence for a cross-camera confirmation.
            if row["detection_index"] < 0:
                continue
            track = {
                "track_id": row["track_id"],
                "class_id": row["class_id"],
                "confidence": row["score"],
                "geometry_mode": row["geometry_mode"],
                "geometry": row["geometry"],
            }
            index = row["detection_index"]
            if self.config.include_embeddings:
                if embeddings is not None and 0 <= index < len(embeddings):
                    vector = embeddings[index].detach().cpu().tolist()
                    if 1 <= len(vector) <= MAX_EMBEDDING_DIMENSIONS and all(
                        isinstance(x, (int, float)) and math.isfinite(x) for x in vector
                    ):
                        track.update(embedding=vector, embedding_model=self.config.embedding_model)
                    else:
                        self.missing_embeddings += 1
                else:
                    self.missing_embeddings += 1
            tracks.append(track)
        payload = {
            "camera_id": self.ownership.camera_id,
            "session_id": session_id,
            "generation": generation,
            "sequence": sequence,
            "observed_at": captured_at + self.config.time_offset_s,
            "timestamp_s": timestamp_s,
            "timing_uncertainty_s": self.config.timing_uncertainty_s,
            "clock_source": "decoder_receipt",
            "width": width,
            "height": height,
            "tracks": tracks,
        }
        try:
            size = len(json.dumps(payload, allow_nan=False, separators=(",", ":")).encode())
        except (ValueError, TypeError):
            self.dropped += 1
            self.reason = "invalid_metadata"
            return
        if size > MAX_OBSERVATION_BYTES:
            self.dropped += 1
            self.reason = "payload_limit"
            return
        with self._lock:
            if self._bytes + size > self.config.max_queue_bytes:
                self.dropped += 1
                self.reason = "memory_limit"
                return
            try:
                self._queue.put_nowait((payload, size, now))
            except queue.Full:
                self.dropped += 1
                self.reason = "memory_limit"
            else:
                self._bytes += size
                self.queued += 1

    def snapshot(self) -> dict[str, Any]:
        """Expose delivery failures and bounded backlog without a database query."""
        return {
            "committed": self.committed,
            "dropped": self.dropped,
            "failures": self.failures,
            "missing_embeddings": self.missing_embeddings,
            "pending": self._queue.qsize(),
            "pending_bytes": self._bytes,
            "reason": self.reason,
        }

    def _run(self) -> None:
        from boxmot_platform.engine.association.store import AssociationStore

        store = None
        try:
            while not self._stop.is_set():
                try:
                    payload, size, enqueued = self._queue.get(timeout=0.2)
                except queue.Empty:
                    continue
                try:
                    while not self._stop.is_set():
                        if time.monotonic() - enqueued > self.config.max_queue_age_s:
                            self.dropped += 1
                            self.reason = "expired_before_publish"
                            break
                        try:
                            if store is None:
                                store = AssociationStore(self.database_url_env)
                            result = store.publish(
                                payload,
                                ownership=self.ownership,
                                limits={
                                    "max_queue_rows": self.config.max_queue_rows,
                                    "max_queue_bytes": self.config.max_queue_bytes,
                                    "max_lag_s": self.config.max_queue_age_s,
                                },
                            )
                            self.committed += int(bool(result["queued"]))
                            self.dropped += int(result["dropped"])
                            self.reason = result.get("reason", "published")
                            break
                        except OwnershipLost:
                            self.dropped += 1
                            self.reason = "session_ended"
                            break
                        except ValueError:
                            self.dropped += 1
                            self.reason = "invalid_metadata"
                            break
                        except Exception:
                            self.failures += 1
                            self.reason = "storage_unavailable"
                            if store is not None:
                                store.close()
                                store = None
                            self._stop.wait(0.25)
                finally:
                    with self._lock:
                        self._bytes -= size
                    self._queue.task_done()
        finally:
            if store is not None:
                store.close()

    def close(self) -> None:
        """Bound shutdown; committed observations remain durable for the worker."""
        self._stop.set()
        self._thread.join(timeout=5)
