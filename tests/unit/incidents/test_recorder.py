"""Incident frame capture does not wait on PostgreSQL or keep mutable imagery."""

from __future__ import annotations

import copy
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
from boxmot_platform.engine.incidents import runtime as recorder
from boxmot_platform.incidents.config import IncidentConfig

from tests.unit.incidents.test_evaluator import TRACK, ZONE


class Store:
    def __init__(self, _env):
        self.fail = False
        self.saved = []
        self.progress = []
        self.closed = False

    def configure(self, *_args, **_kwargs):
        pass

    def list_zones(self, _camera):
        if self.fail:
            raise RuntimeError("Database offline")
        return [ZONE]

    def publish(self, event, image, **_kwargs):
        self.saved.append((event, image))
        return True

    def update_progress(self, updates, **_kwargs):
        assert all(update["id"] in {event["id"] for event, _image in self.saved} for update in updates)
        self.progress.extend(copy.deepcopy(updates))
        return len(updates)

    def close(self):
        self.closed = True


@pytest.fixture
def worker(monkeypatch):
    monkeypatch.setattr(recorder, "IncidentStore", Store)
    monkeypatch.setattr(
        recorder.threading, "Thread", lambda **_: SimpleNamespace(start=lambda: None, join=lambda **_: None)
    )
    lease = SimpleNamespace(camera_id="camera", check=lambda: None)
    result = recorder.IncidentRecorder("TEST_ENV", IncidentConfig(enabled=True, width=64), lease)
    result._refresh()
    yield result
    result.close()


def submit(worker, now, image=None, **changes):
    return worker.submit(
        np.full((100, 100, 3), 123, dtype=np.uint8) if image is None else image,
        [TRACK],
        session_id="session",
        generation=1,
        frame_index=int(now),
        sample_id=f"sample-{now}",
        timestamp_s=now,
        captured_at_unix_s=1700000000 + now,
        observed_monotonic=now,
        **changes,
    )


def test_trigger_copies_original_image_and_encodes_dimensions(worker):
    image = np.full((100, 100, 3), 123, dtype=np.uint8)
    submit(worker, 0)
    submit(worker, 1)
    submit(worker, 2, image)
    assert worker.store.saved == []
    image[:] = 0
    original, events = worker._queue.get_nowait()
    worker._persist(original, events)
    event, encoded = worker.store.saved[0]
    assert (event["width"], event["height"], event["encoded_width"], event["encoded_height"]) == (100, 100, 64, 64)
    restored = cv2.imdecode(np.frombuffer(encoded, dtype=np.uint8), cv2.IMREAD_COLOR)
    assert float(restored.mean()) == pytest.approx(123, abs=1)
    assert worker.snapshot()["committed"] == 1


def test_health_exposes_detached_observed_analytics_without_per_frame_storage(worker):
    for now in range(3):
        submit(worker, now)
    snapshot = worker.snapshot()
    analytics = snapshot["analytics"]
    assert analytics["session_id"] == "session" and analytics["generation"] == 1
    assert analytics["captured_at_unix_s"] == 1700000002
    assert analytics["rules"][0]["count"] == 1
    assert analytics["rules"][0]["max_dwell_seconds"] == 2
    assert sum(analytics["heatmap"]["values"]) == pytest.approx(2)
    assert worker.store.saved == worker.store.progress == []
    analytics["rules"][0]["count"] = 999
    analytics["heatmap"]["values"][0] = 999
    unchanged = worker.snapshot()["analytics"]
    assert unchanged["rules"][0]["count"] == 1
    assert sum(unchanged["heatmap"]["values"]) == pytest.approx(2)
    worker.reset()
    reset = worker.snapshot()["analytics"]
    assert reset["session_id"] is None and reset["rules"] == []
    assert sum(reset["heatmap"]["values"]) == 0
    assert worker._queue.qsize() == 1


def test_failed_rule_refresh_resets_elapsed_dwell(worker):
    submit(worker, 0)
    submit(worker, 1)
    worker.store.fail = True
    worker._refresh()
    submit(worker, 2)
    assert worker._queue.empty()
    assert not worker.snapshot()["rules_ready"]
    worker.store.fail = False
    worker._refresh()
    submit(worker, 3)
    submit(worker, 4)
    assert worker._queue.empty()
    submit(worker, 5)
    assert worker._queue.qsize() == 1


def test_recording_waits_for_rule_recovery_without_advancing_or_resetting_media_time(worker):
    worker.recording = True
    assert submit(worker, 0, timing_source="recording_media")
    assert submit(worker, 1, timing_source="recording_media")
    worker.store.fail = True
    worker._refresh()
    assert not submit(worker, 2, timing_source="recording_media")
    assert worker._queue.empty()
    assert worker.snapshot()["analytics"]["rules"][0]["max_dwell_seconds"] == 1
    worker.store.fail = False
    worker._refresh()
    assert submit(worker, 2, timing_source="recording_media")
    image, events = worker._queue.get_nowait()
    worker._persist(image, events)
    worker._queue.task_done()
    worker._persist_progress()
    assert events[0]["dwell_seconds"] == 2 and events[0]["timing_source"] == "recording_media"
    assert worker.flush(timeout=0.01)


def test_recording_completion_persists_terminal_duration_and_preserves_final_counts(worker):
    worker.recording = True
    for now in range(5):
        submit(worker, now, timing_source="recording_media")
    image, events = worker._queue.get_nowait()
    worker._persist(image, events)
    worker._queue.task_done()
    before = worker.snapshot()["analytics"]
    worker.finish()
    worker._persist_progress()
    assert worker.flush(timeout=0.01)
    assert worker.store.progress[-1]["visit_status"] == "completed"
    assert worker.store.progress[-1]["visit_dwell_seconds"] == 4
    assert worker.snapshot()["analytics"] == before
    worker.store.fail = True
    worker._refresh()
    submit(worker, 6, timing_source="recording_media")
    assert worker.snapshot()["analytics"] == before
    assert worker._queue.empty()


def test_retries_preserve_identity_and_count_exhausted_failure(worker):
    submit(worker, 0)
    submit(worker, 1)
    submit(worker, 2)
    image, events = worker._queue.get_nowait()
    calls = []

    def unavailable(event, *_args, **_kwargs):
        calls.append(event["id"])
        raise RuntimeError("Database unavailable")

    worker.store.publish = unavailable
    worker._persist(image, events)
    assert len(calls) == 3 and len(set(calls)) == 1
    assert worker.failures == 3 and worker.dropped == 1


def test_pending_images_are_bounded_and_reset_keeps_accepted_evidence(worker):
    for start in range(0, 9, 3):
        worker.reset()
        submit(worker, start)
        submit(worker, start + 1)
        submit(worker, start + 2)
    assert worker._queue.qsize() == 2
    assert worker.dropped == 1
    worker.reset()
    assert worker._queue.qsize() == 2


def test_flush_has_deadline_and_does_not_discard_queued_evidence(worker):
    submit(worker, 0)
    submit(worker, 1)
    submit(worker, 2)
    assert not worker.flush(timeout=0.01)
    assert worker._queue.qsize() == 1
    image, events = worker._queue.get_nowait()
    worker._persist(image, events)
    worker._queue.task_done()
    worker._persist_progress()
    assert worker.flush(timeout=0.01)


def test_progress_coalesces_after_publication_and_flush_includes_terminal_update(worker):
    for now in range(5):
        submit(worker, now)
    assert worker._queue.qsize() == 1
    assert worker.snapshot()["queued_progress"] == 1
    worker._persist_progress()
    assert worker.store.progress == []
    image, events = worker._queue.get_nowait()
    worker._persist(image, events)
    worker._queue.task_done()
    assert not worker.flush(timeout=0.01)
    worker._persist_progress()
    (progress,) = worker.store.progress
    assert progress["visit_dwell_seconds"] == 4
    assert progress["visit_status"] == "active"
    assert worker.store.saved[0][0]["dwell_seconds"] == 2
    assert worker.store.saved[0][0]["visit_dwell_seconds"] == 2
    assert len(worker.store.saved) == 1
    worker.reset()
    assert not worker.flush(timeout=0.01)
    worker._persist_progress()
    assert worker.store.progress[-1]["visit_status"] == "interrupted"
    assert worker.store.progress[-1]["visit_dwell_seconds"] == 4
    assert worker.flush(timeout=0.01)


def test_progress_retries_are_bounded_and_keep_the_latest_terminal_observation(worker):
    for now in range(4):
        submit(worker, now)
    image, events = worker._queue.get_nowait()
    worker._persist(image, events)
    worker._queue.task_done()
    worker.reset()
    calls = []
    persist = worker.store.update_progress

    def transient(updates, **kwargs):
        calls.append(copy.deepcopy(updates))
        if len(calls) < 3:
            raise RuntimeError("Database offline")
        return persist(updates, **kwargs)

    worker.store.update_progress = transient
    worker._persist_progress()
    assert len(calls) == 3 and calls[0] == calls[1] == calls[2]
    assert worker.store.progress[0]["visit_status"] == "interrupted"
    assert worker.store.progress[0]["visit_dwell_seconds"] == 3
    assert worker.snapshot()["progress_committed"] == 1
    assert worker.failures == 2
    assert worker.flush(timeout=0.01)


def test_progress_capacity_preserves_terminal_updates_over_new_active_visits(worker, monkeypatch):
    terminal = {"id": "terminal", "visit_status": "ended"}
    updates = [terminal, *({"id": str(index), "visit_status": "active"} for index in range(4096))]
    monkeypatch.setattr(worker._evaluator, "drain_progress", lambda: updates)
    with worker._lock:
        worker._collect_progress()
    assert len(worker._progress) == 4096
    assert worker._progress["terminal"] == terminal
    assert worker.progress_dropped == 1
    updates.clear()


def test_queued_new_evidence_does_not_starve_already_published_visit_progress(worker):
    for now in range(3):
        submit(worker, now)
    worker.reset()
    for now in range(3, 6):
        submit(worker, now)
    assert worker._queue.qsize() == 2
    image, events = worker._queue.get_nowait()
    worker._persist(image, events)
    worker._queue.task_done()
    worker._persist_progress()
    assert worker._queue.qsize() == 1
    assert len(worker.store.progress) == 1
    assert worker.store.progress[0]["id"] == events[0]["id"]
    assert worker.store.progress[0]["visit_status"] == "interrupted"
    assert worker.snapshot()["queued_progress"] == 1


def test_stopped_session_does_not_drop_current_session_progress(worker):
    for now in range(3):
        submit(worker, now)
    image, events = worker._queue.get_nowait()
    worker._persist(image, events)
    worker._queue.task_done()
    original = next(iter(worker._progress.values()))
    current = {**original, "id": "current-event", "session_id": "current-session"}
    worker._progress[current["id"]] = current
    worker.store.saved.append(({**events[0], **current}, b"jpeg"))
    persist = worker.store.update_progress

    def reject_stopped_session(updates, **kwargs):
        if updates[0]["session_id"] == "session":
            raise recorder.OwnershipLost("Stream session is no longer active.")
        return persist(updates, **kwargs)

    worker.store.update_progress = reject_stopped_session
    worker._persist_progress()
    assert worker.store.progress == [current]
    assert worker.progress_dropped == 1 and worker.progress_committed == 1
    assert worker.flush(timeout=0.01)
