"""Finite recordings keep ordered frames, media timing and explicit completion."""

from __future__ import annotations

import json
import threading
from contextlib import contextmanager
from io import BytesIO
from types import SimpleNamespace

import pytest
from boxmot_platform.engine.config.recordings import RecordingsConfig
from boxmot_platform.engine.config.streams import StreamConfig
from boxmot_platform.engine.streaming import preview, runtime
from boxmot_platform.engine.streaming.health import StreamHealth
from boxmot_platform.engine.streaming.recordings import CaptureFinished, RecordingCapture
from boxmot_platform.incidents.evaluator import IncidentEvaluator
from boxmot_platform.recordings.store import RecordingStore
from PIL import Image

from boxmot.utils.config import ConfigurationError
from tests.unit.incidents.test_evaluator import TRACK, ZONE

IDENTITY = "a" * 32


def recording(tmp_path, count=5, fps=1):
    """Write a small recording without needing a detector or external dataset."""
    directory = tmp_path / IDENTITY
    directory.mkdir()
    frames = []
    for index in range(count):
        filename = f"{index:06d}.png"
        Image.new("RGB", (100, 100), (index, 20, 200)).save(directory / filename)
        frames.append({"file": filename, "timestamp_s": index / fps})
    manifest = {
        "id": IDENTITY, "name": "Test recording", "fps": fps,
        "frames": frames, "frame_count": count, "duration_s": count / fps,
        "width": 100, "height": 100,
    }
    (directory / "manifest.json").write_text(json.dumps(manifest))
    return directory, manifest


def test_capture_reads_all_frames_in_bgr_order_and_restarts_explicitly(tmp_path):
    recording(tmp_path, count=3, fps=2)
    capture = RecordingCapture(tmp_path, IDENTITY, max_frame_bytes=30000)
    assert capture.frame_count == 3 and capture.duration_s == 1.5
    for index in range(3):
        frame = capture.next()
        assert frame.index == index and frame.timestamp_s == index / 2
        assert tuple(frame.image[0, 0]) == (200, 20, index)
        assert frame.image.flags.c_contiguous
        assert frame.captured_at > 0 and frame.captured_wall_time > 1000000000
    with pytest.raises(CaptureFinished):
        capture.next()
    capture.close()
    with pytest.raises(CaptureFinished):
        capture.next()
    restarted = RecordingCapture(tmp_path, IDENTITY, max_frame_bytes=30000)
    assert restarted.next().index == 0
    restarted.close()


@pytest.mark.parametrize("change", [
    {"id": "b" * 32}, {"frames": []}, {"frame_count": 999}, {"fps": 0}, {"fps": True},
    {"fps": float("nan")}, {"duration_s": float("inf")},
    {"frames": [{"file": "../outside.jpg", "timestamp_s": 0}], "frame_count": 1},
    {"frames": [{"file": "000000.png", "timestamp_s": -1}], "frame_count": 1},
    {"frames": [{"file": "000000.png", "timestamp_s": 0},
                {"file": "000001.png", "timestamp_s": 0}], "frame_count": 2},
])
def test_capture_rejects_malformed_manifests(tmp_path, change):
    directory, manifest = recording(tmp_path)
    (directory / "manifest.json").write_text(json.dumps({**manifest, **change}))
    with pytest.raises(ConfigurationError, match="manifest is invalid"):
        RecordingCapture(tmp_path, IDENTITY, max_frame_bytes=30000)


@pytest.mark.parametrize("damage", ["missing", "invalid", "symlink", "dimensions"])
def test_capture_rejects_unsafe_or_unreadable_frames(tmp_path, damage):
    directory, _ = recording(tmp_path)
    frame = directory / "000000.png"
    if damage == "missing":
        frame.unlink()
    elif damage == "invalid":
        frame.write_bytes(b"not an image")
    elif damage == "symlink":
        frame.unlink()
        frame.symlink_to(directory / "000001.png")
    else:
        Image.new("RGB", (99, 100)).save(frame)
    capture = RecordingCapture(tmp_path, IDENTITY, max_frame_bytes=30000)
    with pytest.raises(ConfigurationError, match="frame 1"):
        capture.next()
    assert capture.index == 0


def test_recording_checks_decoded_capacity_before_model_initialization(tmp_path):
    recording(tmp_path)
    with pytest.raises(ConfigurationError, match="max_frame_bytes budget"):
        RecordingCapture(tmp_path, IDENTITY, max_frame_bytes=29999)


def test_finalized_mot_folder_upload_is_playable_in_manifest_order(tmp_path):
    store = RecordingStore(RecordingsConfig(enabled=True, root=str(tmp_path)))
    files = []
    for number in (2, 1, 3):
        content = BytesIO()
        Image.new("RGB", (100, 100), (number, 20, 200)).save(content, format="PNG")
        files.append((f"MOT17-01/img1/{number:06d}.png", content.getvalue()))
    files.append(("MOT17-01/seqinfo.ini", b"[Sequence]\nframeRate=2\nseqLength=3\nimWidth=100\nimHeight=100\n"))
    upload = store.create({"name": "MOT17 fixture", "files": [
        {"path": path, "size": len(content)} for path, content in files
    ]})
    with pytest.raises(ConfigurationError, match="unavailable"):
        RecordingCapture(tmp_path, upload["id"], max_frame_bytes=30000)
    for index, (_path, content) in enumerate(files):
        store.upload(upload["id"], index, BytesIO(content), len(content))
    summary = store.complete(upload["id"])
    capture = RecordingCapture(tmp_path, summary["id"], max_frame_bytes=30000)
    assert capture.frame_count == 3 and capture.duration_s == 1.5
    for index in range(3):
        frame = capture.next()
        assert frame.timestamp_s == index / 2
        assert tuple(frame.image[0, 0]) == (200, 20, index + 1)
    with pytest.raises(CaptureFinished):
        capture.next()
    capture.close()


def test_capture_requires_a_published_manifest_and_bounded_identity(tmp_path):
    with pytest.raises(ConfigurationError, match="Invalid recording identity"):
        RecordingCapture(tmp_path, "../recording", max_frame_bytes=30000)
    with pytest.raises(ConfigurationError, match="unavailable"):
        RecordingCapture(tmp_path, IDENTITY, max_frame_bytes=30000)
    directory, _ = recording(tmp_path)
    target = tmp_path / ("b" * 32)
    target.symlink_to(directory, target_is_directory=True)
    with pytest.raises(ConfigurationError, match="unavailable"):
        RecordingCapture(tmp_path, "b" * 32, max_frame_bytes=30000)


@pytest.mark.parametrize("extra", [
    {"source_type": "folder"}, {"source_type": "recording"},
    {"source_type": "recording", "recording_id": "../recording"},
    {"recording_id": IDENTITY},
    {"source_type": "recording", "recording_id": IDENTITY, "association": {"enabled": True}},
])
def test_recording_config_rejects_incompatible_sources(extra):
    with pytest.raises(ConfigurationError):
        StreamConfig(camera_id="recording-test", **extra)


def test_completed_source_remains_ready_only_while_owned_and_supervised():
    health = StreamHealth()
    health.source_type = "recording"
    health.source_state = "completed"
    health.initialized = health.owned = True
    assert not health.connected and health.snapshot()["ready"]
    health.ownership_lost = threading.Event()
    health.ownership_lost.set()
    assert not health.snapshot()["ready"]
    health.ownership_lost.clear()
    health.heartbeat -= 61
    assert not health.snapshot()["ready"]


def test_runtime_processes_each_frame_using_media_time_and_stays_finished(monkeypatch, tmp_path):
    """Slow inference, rule refreshes and persistence cannot skip recorded frames."""
    recording(tmp_path)
    clock = [1000.0]
    processed, lifecycle, completions, events, progress = [], [], [], [], []
    state = {}
    evaluator = IncidentEvaluator("recording-test")
    monkeypatch.setattr(runtime.time, "monotonic", lambda: clock[0])

    @contextmanager
    def termination(stop):
        state["stop"] = stop
        yield

    class Lease:
        lost = threading.Event()

        def __init__(self, *_args):
            pass

        def check(self):
            pass

        def close(self):
            lifecycle.append("lease_closed")

    class Journal:
        def __init__(self, *_args):
            pass

        def close(self):
            pass

        def read(self, _limit):
            return []

        def end_session(self, session_id):
            assert session_id == "recording-session" and lifecycle[-1] == "flushed"
            lifecycle.append("session_ended")

    class Enricher:
        run_id = "recording-session"
        queue_metrics = {"pending_batches": 0, "queued_crop_bytes": 0, "oldest_batch_age_s": 0}

        def close(self):
            lifecycle.append("attributes_closed")

    class Pipeline:
        attributes = None

        def reset(self):
            clock[0] += 100  # Session setup must not make the first recording frame stale.

        def step(self, frame):
            processed.append((frame.frame_index, frame.timestamp_s))
            clock[0] += 10  # Real processing time differs substantially from source time.
            return None

    class Incidents:
        ready = False
        retry = True
        backpressure = True

        def __init__(self, *_args, recording):
            assert recording
            state["incidents"] = self

        def snapshot(self):
            return {"rules_ready": self.ready, "analytics": evaluator.snapshot()}

        def submit(self, image, tracks, **metadata):
            if self.retry:
                self.retry = False
                return False
            metadata.update(width=image.shape[1], height=image.shape[0])
            events.extend(evaluator.update(tracks, [ZONE], metadata))
            return True

        def flush(self, *, timeout):
            if self.backpressure:
                self.backpressure = False
                return False
            progress.extend(evaluator.drain_progress())
            lifecycle.append("flushed")
            return True

        def finish(self):
            evaluator.finish()
            lifecycle.append("finished")

        def reset(self):
            pytest.fail("A completed recording must not reset its final analytics")

        def close(self):
            lifecycle.append("incidents_closed")

    def wait(stop, _lease, health, _seconds):
        health.heartbeat = clock[0]
        if health.source_state == "completed":
            completions.append(health.snapshot())
            assert lifecycle[-1] == "session_ended"
            stop.set()
        else:
            assert not processed or processed == [(0, 0.0)]
            state["incidents"].ready = True

    monkeypatch.delenv("BOXMOT_CAMERA_URL", raising=False)
    monkeypatch.setattr(runtime, "termination", termination)
    monkeypatch.setattr(runtime, "_wait", wait)
    monkeypatch.setattr(runtime, "HealthServer", lambda *_args: SimpleNamespace(close=lambda: None))
    monkeypatch.setattr(runtime, "CameraLease", Lease)
    monkeypatch.setattr(runtime, "CameraJournal", Journal)
    monkeypatch.setattr(runtime, "create_stream_attribute_enricher", lambda *_args, **_kwargs: Enricher())
    monkeypatch.setattr(runtime, "export_events", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(runtime, "prune_outputs", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(runtime, "build_tracking_pipeline", lambda *_args, **_kwargs: Pipeline())
    monkeypatch.setattr(runtime, "_json_tracks", lambda *_args, **_kwargs: [TRACK])
    monkeypatch.setattr(preview, "configure_archive", lambda *_args, **_kwargs: None)
    monkeypatch.setattr("boxmot_platform.engine.incidents.runtime.IncidentRecorder", Incidents)
    monkeypatch.setattr(runtime, "validate_capture_backend", lambda *_args: pytest.fail("Network decoder used"))
    config = StreamConfig(
        camera_id="recording-test", source_type="recording", recording_id=IDENTITY,
        recordings_root=tmp_path, output_dir=tmp_path / "outputs", max_frame_age_s=0.01,
        incidents={"enabled": True},
    )
    assert config.timestamp_source == "media"
    runtime.run_stream(config)
    assert processed == [(index, float(index)) for index in range(5)]
    assert len(events) == 1 and events[0]["dwell_seconds"] == 2
    assert events[0]["timing_source"] == "recording_media"
    assert progress[-1]["visit_status"] == "completed" and progress[-1]["visit_dwell_seconds"] == 4
    (completed,) = completions
    assert completed["ready"] and completed["live"] and not completed["connected"]
    assert completed["frames"] == completed["received_frames"] == completed["recording_frame_count"] == 5
    assert completed["recording_position_s"] == 4 and completed["recording_duration_s"] == 5
    assert completed["reconnects"] == completed["dropped_frames"] == completed["stale_frames"] == 0
    assert completed["incidents"]["analytics"]["rules"][0]["count"] == 1
    assert completed["incidents"]["analytics"]["rules"][0]["max_dwell_seconds"] == 4
    records = [json.loads(line) for path in (tmp_path / "outputs").rglob("tracks-*.jsonl")
               for line in path.read_text().splitlines()]
    assert [row["frame_index"] for row in records] == list(range(5))
