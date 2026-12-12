"""Evaluate every tracked frame and persist bounded incident evidence off-thread."""

from __future__ import annotations

import copy
import queue
import threading
import time
from typing import Any

from boxmot_platform.attributes.streams import CameraLease, OwnershipLost
from boxmot_platform.engine.incidents.store import IncidentStore
from boxmot_platform.incidents.config import IncidentConfig
from boxmot_platform.incidents.evaluator import IncidentEvaluator


class IncidentRecorder:
    """Keep rule evaluation in the tracking thread and database I/O in one worker.

    Rules refresh each second. Failed or stale refreshes suspend evaluation
    and reset visits, preventing an outage from manufacturing elapsed dwell.
    At most two original frames (32 MiB each) await encoding/persistence; queue
    overflow and exhausted retries increment visible counters.
    """

    def __init__(
        self, database_url_env: str, config: IncidentConfig, ownership: CameraLease, *, recording: bool = False
    ) -> None:
        self.config, self.ownership = config, ownership
        self.recording = recording
        self.store = IncidentStore(database_url_env)
        try:
            self.store.configure(ownership.camera_id, config, ownership=ownership)
        except BaseException:
            self.store.close()
            raise
        self._evaluator = IncidentEvaluator(ownership.camera_id, max_gap_s=config.max_gap_s)
        self._lock = threading.Lock()
        self._idle = threading.Condition(self._lock)
        self._zones: list[dict[str, Any]] = []
        self._fresh_until = 0.0
        self._queue: queue.Queue = queue.Queue(maxsize=2)
        self._pending_evidence: set[str] = set()
        self._progress: dict[str, dict[str, Any]] = {}
        self._progress_inflight = False
        self._flush_requested = threading.Event()
        self._stop = threading.Event()
        self._finished = False
        self.committed = self.dropped = self.failures = 0
        self.progress_committed = self.progress_dropped = 0
        self._thread = threading.Thread(target=self._run, name="boxmot-incidents", daemon=True)
        self._thread.start()

    def reset(self) -> None:
        """Discard current visits on disconnect without clearing already accepted events."""
        with self._lock:
            self._evaluator.reset()
            self._collect_progress()
        self._flush_requested.set()

    def finish(self) -> None:
        """Finalize recording visits and retain analytics while the worker remains available."""
        with self._lock:
            self._finished = True
            self._evaluator.finish()
            self._collect_progress()
        self._flush_requested.set()

    def _collect_progress(self) -> None:
        """Coalesce detached observations under the evaluator lock, favouring terminal visits."""
        for update in self._evaluator.drain_progress():
            event_id = update["id"]
            previous = self._progress.get(event_id)
            if previous is not None and previous["visit_status"] != "active":
                continue
            if previous is None and len(self._progress) >= 4096:
                active = next((key for key, value in self._progress.items() if value["visit_status"] == "active"), None)
                self.progress_dropped += 1
                if active is None and update["visit_status"] == "active":
                    continue
                self._progress.pop(active if active is not None else next(iter(self._progress)))
            self._progress[event_id] = update

    def submit(
        self,
        image: Any,
        tracks: list[dict[str, Any]],
        *,
        session_id: str,
        generation: int,
        frame_index: int,
        sample_id: str,
        timestamp_s: float,
        captured_at_unix_s: float,
        observed_monotonic: float,
        timing_source: str = "capture_monotonic",
    ) -> bool:
        """Observe a frame, returning false when a recording must wait for fresh rules."""
        if self._stop.is_set() or self._finished or not self.config.enabled:
            return True
        if image.ndim != 3 or image.shape[2] != 3 or image.nbytes > 32 * 1024 * 1024:
            self.reset()
            self._increment("dropped")
            return True
        metadata = {
            "session_id": session_id,
            "generation": generation,
            "frame_index": frame_index,
            "sample_id": sample_id,
            "timestamp_s": timestamp_s,
            "captured_at_unix_s": captured_at_unix_s,
            "observed_monotonic": observed_monotonic,
            "timing_source": timing_source,
            "width": image.shape[1],
            "height": image.shape[0],
        }
        with self._lock:
            if time.monotonic() > self._fresh_until:
                if not self.recording and not self._finished:
                    self._evaluator.reset()
                    self._collect_progress()
                return False
            events = self._evaluator.update(tracks, self._zones, metadata)
            # Enqueue the original evidence before exposing progress to the writer.
            if events:
                try:
                    self._queue.put_nowait((image.copy(), copy.deepcopy(events)))
                    self._pending_evidence.update(event["id"] for event in events)
                except queue.Full:
                    self.dropped += len(events)
            self._collect_progress()
        return True

    def _increment(self, name: str, amount: int = 1) -> None:
        """Keep counters consistent across the tracking and persistence threads."""
        with self._lock:
            setattr(self, name, getattr(self, name) + amount)

    def snapshot(self) -> dict[str, Any]:
        """Expose bounded rule analytics and health counters without image evidence."""
        with self._lock:
            fresh = time.monotonic() <= self._fresh_until
            zones = sum(zone["enabled"] for zone in self._zones)
            return {
                "enabled": self.config.enabled,
                "rules_ready": fresh,
                "active_zones": zones,
                "queued_frames": self._queue.qsize(),
                "queued_progress": len(self._progress),
                "committed": self.committed,
                "progress_committed": self.progress_committed,
                "progress_dropped": self.progress_dropped + self._evaluator.dropped_progress,
                "dropped": self.dropped + self._evaluator.dropped_events,
                "failures": self.failures,
                "ignored_tracks": self._evaluator.ignored_tracks,
                "analytics": self._evaluator.snapshot(),
            }

    def _refresh(self) -> None:
        try:
            self.ownership.check()
            zones = self.store.list_zones(self.ownership.camera_id)
        except Exception:
            self._increment("failures")
            with self._lock:
                self._fresh_until = 0.0
                if not self.recording and not self._finished:
                    self._evaluator.reset()
                    self._collect_progress()
        else:
            with self._lock:
                self._zones = zones
                self._fresh_until = time.monotonic() + 5.0

    def _persist(self, image: Any, events: list[dict[str, Any]]) -> None:
        """Encode a detached triggering frame once and retry writes with stable IDs."""
        import cv2

        height, width = image.shape[:2]
        if width > self.config.width:
            image = cv2.resize(image, (self.config.width, max(1, round(height * self.config.width / width))))
        ok, encoded = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 80])
        if not ok:
            raise ValueError("Incident JPEG encoding failed.")
        content = encoded.tobytes()
        for event in events:
            event.update(encoded_width=image.shape[1], encoded_height=image.shape[0])
            for attempt in range(3):
                try:
                    accepted = self.store.publish(event, content, ownership=self.ownership)
                except OwnershipLost:
                    self._increment("dropped")
                    break
                except Exception:
                    self._increment("failures")
                    if attempt == 2 or self._stop.is_set():
                        self._increment("dropped")
                        break
                    self._stop.wait(0.25 * (attempt + 1))
                else:
                    if accepted:
                        self._increment("committed")
                    else:
                        self._increment("dropped")
                    break
        self._finish_evidence(events)

    def _finish_evidence(self, events: list[dict[str, Any]]) -> None:
        """Release progress only after the original publication attempt has completed."""
        with self._lock:
            self._pending_evidence.difference_update(event["id"] for event in events)

    def _persist_progress(self) -> None:
        """Write bounded coalesced batches only for events whose evidence has been attempted."""
        with self._idle:
            ready = [event_id for event_id in self._progress if event_id not in self._pending_evidence]
            if not ready:
                return
            sessions: dict[str, list[dict[str, Any]]] = {}
            for event_id in ready:
                update = self._progress.pop(event_id)
                sessions.setdefault(update["session_id"], []).append(update)
            self._progress_inflight = True
        try:
            # A stopped session must not reject another session's valid progress.
            for updates in sessions.values():
                for attempt in range(3):
                    try:
                        committed = self.store.update_progress(updates, ownership=self.ownership)
                    except OwnershipLost:
                        self._increment("progress_dropped", len(updates))
                        break
                    except Exception:
                        self._increment("failures")
                        if attempt == 2:
                            self._increment("progress_dropped", len(updates))
                            break
                        self._stop.wait(0.25 * (attempt + 1))
                    else:
                        self._increment("progress_committed", committed)
                        break
        finally:
            with self._idle:
                self._progress_inflight = False
                self._idle.notify_all()

    def _run(self) -> None:
        next_refresh = 0.0
        next_progress = 0.0
        while True:
            with self._idle:
                if self._stop.is_set() and not self._queue.unfinished_tasks and not self._progress:
                    break
            if not self._stop.is_set() and time.monotonic() >= next_refresh:
                self._refresh()
                next_refresh = time.monotonic() + 1.0
            try:
                image, events = self._queue.get(timeout=0.1)
            except queue.Empty:
                pass
            else:
                try:
                    self._persist(image, events)
                except Exception:
                    self._increment("failures")
                    self._increment("dropped", len(events))
                finally:
                    self._finish_evidence(events)
                    self._queue.task_done()
            if time.monotonic() >= next_progress or self._flush_requested.is_set() or self._stop.is_set():
                self._persist_progress()
                next_progress = time.monotonic() + 1.0
            with self._idle:
                if not self._queue.unfinished_tasks and not self._progress:
                    self._flush_requested.clear()
                self._idle.notify_all()

    def close(self) -> None:
        """Drain accepted evidence within a bounded camera shutdown budget."""
        with self._lock:
            self._stop.set()
            if not self._finished:
                self._evaluator.reset()
            self._collect_progress()
        self._thread.join(timeout=8)
        self.store.close()

    def flush(self, timeout: float = 5.0) -> bool:
        """Wait a bounded time before a reconnect closes the active stream session."""
        deadline = time.monotonic() + timeout
        self._flush_requested.set()
        with self._idle:
            while self._queue.unfinished_tasks or self._progress or self._progress_inflight:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return False
                self._idle.wait(remaining)
        return True
