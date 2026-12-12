"""Finite recordings keep ordered frames, media timing and explicit completion."""

from __future__ import annotations

import json
import threading
from contextlib import contextmanager
from dataclasses import dataclass, replace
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

from boxmot.datasets.manifest import sha256_file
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
    assert capture.frame_count == 3 and capture.fps == 2 and capture.duration_s == 1.5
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
    {"processing_generation": 0},
    {"source_type": "recording", "recording_id": IDENTITY, "processing_generation": -1},
    {"source_type": "recording", "recording_id": IDENTITY, "processing_generation": True},
    {"source_type": "recording", "recording_id": IDENTITY, "processing_generation": "1"},
    {"source_type": "recording", "recording_id": IDENTITY, "processing_generation": 1.5},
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


@pytest.mark.parametrize("processing_seconds_per_frame", [0, 10])
@pytest.mark.parametrize("materialized", [False, True])
def test_runtime_processes_each_frame_using_media_time_and_stays_finished(
    monkeypatch, tmp_path, processing_seconds_per_frame, materialized,
):
    """Fast inference is unpaced; slow inference and persistence never skip frames."""
    recording(tmp_path)
    clock = [1000.0]
    processed, lifecycle, completions, events, progress = [], [], [], [], []
    saved_frames = []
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

        @contextmanager
        def transaction(self):
            state["fenced"] = True
            try:
                yield self
            finally:
                state["fenced"] = False

        def end_session(self, session_id):
            assert session_id == "recording-session" and lifecycle[-1] == "flushed"
            lifecycle.append("session_ended")

    class Enricher:
        run_id = "recording-session"
        queue_metrics = {"pending_batches": 0, "queued_crop_bytes": 0, "oldest_batch_age_s": 0}

        def close(self):
            lifecycle.append("attributes_closed")

    class Results:
        @staticmethod
        def begin(_db, **metadata):
            assert state["fenced"] and not processed
            assert (metadata["settings"].get("input_mode") == "materialized") is materialized
            assert metadata["manifest"] == {
                "frame_count": 5, "fps": 1, "width": 100, "height": 100, "duration_s": 5,
            }
            assert metadata["run_id"] == "recording-session" and metadata["recording_id"] == IDENTITY
            lifecycle.append("results_started")

        @staticmethod
        def append(_db, **metadata):
            assert state["fenced"]
            saved_frames.append(metadata)

        @staticmethod
        def finish(_db, **metadata):
            assert state["fenced"] and lifecycle[-1] == "session_ended"
            assert metadata["state"] == "completed" and metadata["error"] is None
            lifecycle.append("results_completed")

    class Pipeline:
        attributes = None

        def reset(self):
            clock[0] += 100  # Session setup must not make the first recording frame stale.

        def step(self, frame):
            assert not materialized, "Materialized recordings must not call perception inference"
            return self.process(frame)

        def step_detections(self, frame, detections):
            assert materialized and detections == frame.sample_id
            return self.process(frame)

        def process(self, frame):
            processed.append((frame.frame_index, frame.timestamp_s))
            clock[0] += processing_seconds_per_frame  # Processing need not match the one-FPS source.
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
            assert lifecycle[-1] == "results_completed"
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
    monkeypatch.setattr(runtime, "RecordingResults", Results)
    monkeypatch.setattr(runtime, "create_stream_attribute_enricher", lambda *_args, **_kwargs: Enricher())
    monkeypatch.setattr(runtime, "export_events", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(runtime, "prune_outputs", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(runtime, "build_tracking_pipeline", lambda *_args, **_kwargs: Pipeline())
    if materialized:
        class CachedReplay:
            names = {0: "person"}

            def __init__(self, _root, capture, _args, **_kwargs):
                assert capture.materialization is not None
                self.pipeline = Pipeline()

            def detections(self, frame):
                return frame.sample_id

            def settings(self):
                return {"input_mode": "materialized"}

            def close(self):
                pass

        def capture(*args, **kwargs):
            result = RecordingCapture(*args, **kwargs)
            result.materialization = {"build_id": "fixture"}
            for row in result.frames:
                row["sha256"] = sha256_file(result.directory / row["file"])
            return result

        monkeypatch.setattr(runtime, "RecordingCapture", capture)
        monkeypatch.setattr("boxmot_platform.engine.streaming.materializations.MaterializedReplay", CachedReplay)
        monkeypatch.setattr(runtime, "build_tracking_pipeline", lambda *_args, **_kwargs: pytest.fail("Model loading"))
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
    assert [row["frame_index"] for row in saved_frames] == list(range(5))
    assert [row["timestamp_s"] for row in saved_frames] == [float(index) for index in range(5)]


def test_recording_settings_keep_resolved_parameters_without_credentials_or_paths():
    @dataclass(frozen=True)
    class TrackerConfig:
        track_buffer: int = 30
        match_threshold: float = 0.8

    args = SimpleNamespace(
        detector="https://private:secret@models.example/model.pt?token=hidden",
        tracker="bytetrack", reid="/private/models/encoder.pt", device="cuda:0",
        imgsz=(640, 480), source="rtsp://private:secret@camera/stream", attributes_host="private",
    )
    snapshot = runtime._recording_settings(args, SimpleNamespace(tracker=SimpleNamespace(config=TrackerConfig())))
    assert snapshot == {
        "detector": "model.pt", "tracker": "bytetrack", "reid": "encoder.pt", "device": "cuda:0",
        "imgsz": [640, 480], "tracker_parameters": {"track_buffer": 30, "match_threshold": 0.8},
    }
    assert "private" not in json.dumps(snapshot) and "secret" not in json.dumps(snapshot)


def test_recording_settings_snapshot_effective_component_defaults_and_experiment():
    """Saved settings describe the resolved components, not unset CLI placeholders."""
    from boxmot.detectors.specs import DetectorSpec
    from boxmot.trackers.bytetrack.config import ByteTrackConfig
    from boxmot.trackers.common.motion.kalman_filters.config import KalmanConfig

    args = SimpleNamespace(
        detector={"artifact": {"uri": "https://private:secret@models.example/model.pt"}},
        detector_profile="yolox-x-mot17", detector_checkpoint="ablation",
        reid={"artifact": {"path": "/private/encoder.pt"}}, reid_profile="lmbn-n-duke",
        experiment_id="mot17-ablation-yolox-lmbn", tracker="bytetrack",
        tracker_config="/private/tracker.yaml", conf=None, imgsz=None, classes=None,
        device="cpu", variable_dt=None,
    )
    spec = DetectorSpec(
        backend="yolox", device="cpu",
        options=(("classes", (0,)), ("confidence", 0.01), ("image_size", (800, 1440)), ("iou", 0.7)),
    )
    kalman = KalmanConfig(type="xyah").resolve(tracker_name="bytetrack")
    tracker = SimpleNamespace(config=ByteTrackConfig(), kalman_config=kalman)
    snapshot = runtime._recording_settings(args, SimpleNamespace(detector=SimpleNamespace(spec=spec), tracker=tracker))
    assert snapshot["experiment"] == "mot17-ablation-yolox-lmbn"
    assert snapshot["detector"] == "yolox-x-mot17" and snapshot["detector_checkpoint"] == "ablation"
    assert snapshot["reid"] == "lmbn-n-duke"
    assert snapshot["tracker_config"] == "tracker.yaml"
    assert snapshot["conf"] == 0.01 and snapshot["imgsz"] == [800, 1440]
    assert snapshot["classes"] == [0] and snapshot["iou"] == 0.7
    assert snapshot["variable_dt"] is False and snapshot["kalman"]["type"] == "xyah"
    assert snapshot["tracker_parameters"]["track_thresh"] == 0.6
    assert "private" not in json.dumps(snapshot) and "secret" not in json.dumps(snapshot)


def test_recording_settings_identify_an_explicit_named_detector_checkpoint():
    """An explicit profile/checkpoint selector must not be reduced to 'test'."""
    from boxmot.detectors.specs import DetectorSpec

    args = SimpleNamespace(detector="yolox-x-mot17/test", tracker="bytetrack")
    detector = SimpleNamespace(spec=DetectorSpec(backend="yolox", artifact="/models/yolox_x_MOT17_test.pt"))
    snapshot = runtime._recording_settings(args, SimpleNamespace(detector=detector))
    assert snapshot["detector"] == "yolox_x_MOT17_test.pt"


@pytest.mark.parametrize("outcome", [
    "completed", "completed_generation", "interrupted", "inference_error", "write_error", "cleanup_error",
])
def test_runtime_retains_complete_or_partial_results_after_worker_exit(
    attribute_database, monkeypatch, tmp_path, outcome,
):
    """The actual fenced DB path retains every committed frame and truthful run state."""
    from boxmot_platform.attributes.database import ensure_schema
    from boxmot_platform.attributes.session import create_stream_attribute_enricher
    from boxmot_platform.recordings.results import RecordingResults

    from boxmot.attributes.config import AttributeConfig

    ensure_schema(attribute_database, upgrade=True)
    recording(tmp_path, count=3, fps=2)
    state, sessions, health_states = {}, [], []
    camera_id = "saved-run-fixture"

    @contextmanager
    def termination(stop):
        state["stop"] = stop
        yield

    class Backend:
        async def extract(self, *_args):
            pytest.fail("This fixture does not schedule attribute extraction")

        async def aclose(self):
            pass

    class Pipeline:
        detector = SimpleNamespace(names={0: "person"})
        attributes = None

        def reset(self):
            self.attributes.reset()

        def step(self, frame):
            if frame.frame_index == 1:
                if outcome == "inference_error":
                    raise ValueError("private inference details")
                if outcome == "interrupted":
                    state["stop"].set()
            return frame.frame_index

    def create_enricher(config, **kwargs):
        session = create_stream_attribute_enricher(config, backend=Backend(), **kwargs)
        sessions.append(session.run_id)
        if outcome == "cleanup_error":
            close = session.close

            def failing_close():
                close()
                raise RuntimeError("private cleanup details")

            session.close = failing_close
        return session

    def health_server(health, _port):
        health_states.append(health)
        return SimpleNamespace(close=lambda: None)

    def wait(stop, _lease, health, _seconds):
        assert health.source_state == "completed" or stop.is_set()
        state["health"] = health.snapshot()
        stop.set()

    append = RecordingResults.append

    def append_frame(db, **kwargs):
        if outcome == "write_error" and kwargs["frame_index"] == 1:
            raise RuntimeError("private persistence details")
        append(db, **kwargs)

    monkeypatch.setattr(runtime, "termination", termination)
    monkeypatch.setattr(runtime, "_wait", wait)
    monkeypatch.setattr(runtime, "HealthServer", health_server)
    monkeypatch.setattr(runtime, "build_tracking_pipeline", lambda *_args, **_kwargs: Pipeline())
    monkeypatch.setattr(runtime, "create_stream_attribute_enricher", create_enricher)
    monkeypatch.setattr(runtime, "_json_tracks", lambda index, **_kwargs: [] if index == 1 else [dict(TRACK)])
    monkeypatch.setattr(RecordingResults, "append", append_frame)
    config = StreamConfig(
        camera_id=camera_id, source_type="recording", recording_id=IDENTITY,
        processing_generation=0 if outcome == "completed_generation" else None,
        recordings_root=tmp_path, output_dir=tmp_path / "outputs",
        attributes=AttributeConfig(model="fixture", prompt="Describe", schema={"type": "object"}),
    )
    reader = RecordingResults()
    try:
        if outcome in {"inference_error", "write_error", "cleanup_error"}:
            expected = ValueError if outcome == "inference_error" else RuntimeError
            with pytest.raises(expected):
                runtime.run_stream(config)
        else:
            runtime.run_stream(config)
        runs = reader.list(camera_id, IDENTITY)["runs"]
        assert len(runs) == 1
        run = runs[0]
        expected_count = {"interrupted": 2, "inference_error": 1, "write_error": 1}.get(outcome, 3)
        assert run["processed_frames"] == expected_count and run["frame_count"] == 3
        assert run["state"] == (
            "failed" if outcome.endswith("error") else "completed" if outcome.startswith("completed") else outcome
        )
        assert "private" not in json.dumps(run)
        frames = reader.frames(camera_id, IDENTITY, run["id"])["frames"]
        assert [frame["frame_index"] for frame in frames] == list(range(expected_count))
        assert [frame["timestamp_s"] for frame in frames] == [index / 2 for index in range(expected_count)]
        assert frames[0]["tracks"][0]["class_name"] == "person"
        if expected_count >= 2:
            assert frames[1]["tracks"] == []
        assert all(not health.owned and health.stopping for health in health_states)
        if outcome == "completed_generation":
            assert run["settings"]["processing_generation"] == 0
            attribute_database.execute("DELETE FROM boxmot_attributes.runs WHERE run_id=ANY(%s)", (sessions,))
            monkeypatch.setattr(
                runtime, "build_tracking_pipeline",
                lambda *_args, **_kwargs: pytest.fail("Completed request reprocessed"),
            )
            runtime.run_stream(config)
            assert len(sessions) == len(reader.list(camera_id, IDENTITY)["runs"]) == 1
            assert state["health"]["ready"] and state["health"]["source_state"] == "completed"
            assert state["health"]["frames"] == 3 and state["health"]["recording_position_s"] == 1
            monkeypatch.setattr(runtime, "build_tracking_pipeline", lambda *_args, **_kwargs: Pipeline())
            config = replace(config, processing_generation=1)
        if outcome.startswith("completed"):
            runtime.run_stream(config)
            reruns = reader.list(camera_id, IDENTITY)["runs"]
            assert len(reruns) == 2 and len(set(sessions)) == 2
            assert {run["id"] for run in reruns} == set(sessions)
            assert all(run["state"] == "completed" and run["processed_frames"] == 3 for run in reruns)
            attribute_database.execute("DELETE FROM boxmot_attributes.runs WHERE run_id=ANY(%s)", (sessions,))
            assert reader.frames(camera_id, IDENTITY, sessions[0])["frames"] == frames
    finally:
        reader.close()
        attribute_database.execute("DELETE FROM boxmot_attributes.recording_runs WHERE camera_id=%s", (camera_id,))
        attribute_database.execute("DELETE FROM boxmot_attributes.camera_leases WHERE camera_id=%s", (camera_id,))


def test_recording_cleanup_preserves_original_failure_when_ownership_is_lost(monkeypatch):
    """A failed cleanup/finalization must not replace the error that stopped inference."""
    from boxmot_platform.attributes.streams import OwnershipLost

    class Journal:
        @contextmanager
        def transaction(self):
            raise OwnershipLost("Lease expired")
            yield

    original = ValueError("original processing error")
    with pytest.raises(ValueError, match="original processing error"):
        try:
            raise original
        finally:
            with runtime._recording_finalization(Journal(), "fixture", completed=False, failure=original):
                raise RuntimeError("cleanup also failed")
