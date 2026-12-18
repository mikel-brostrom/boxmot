"""Exercise reconnects and SIGTERM with real embedded PostgreSQL scheduling."""

import asyncio
import json
import os
import signal
import threading
import time
from contextlib import contextmanager
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from boxmot_platform.attributes.session import create_stream_attribute_enricher
from boxmot_platform.engine.config.streams import StreamConfig
from boxmot_platform.engine.streaming import runtime
from boxmot_platform.engine.streaming.capture import CapturedFrame, CaptureDisconnected

from boxmot.attributes.config import AttributeConfig
from boxmot.structures import Boxes, Tracks


@pytest.mark.parametrize("association_enabled", [False, True])
@pytest.mark.parametrize("capture_backend", ["ffmpeg", "gstreamer"])
def test_reconnect_resets_session_and_sigterm_cancels_inference(
    attribute_database, monkeypatch, tmp_path, association_enabled, capture_backend
):
    backends, sessions, captures, health_states = [], [], [], []
    publications = []

    class Publisher:
        def __init__(self, _database_env, config, ownership):
            assert config.enabled and ownership.camera_id == "fixture-runtime"

        def submit(self, result, **metadata):
            publications.append(metadata)

        def close(self):
            pass

        def snapshot(self):
            return {"committed": len(publications)}

    class Backend:
        def __init__(self):
            self.entered = threading.Event()
            self.cancelled = False
            self.closed = False

        async def extract(self, *_args):
            self.entered.set()
            try:
                await asyncio.sleep(60)
            except asyncio.CancelledError:
                self.cancelled = True
                raise

        async def aclose(self):
            self.closed = True

    def enricher(config, **kwargs):
        backend = Backend()
        backends.append(backend)
        session = create_stream_attribute_enricher(config, backend=backend, **kwargs)
        sessions.append(session)
        return session

    class Pipeline:
        attributes = None
        resets = 0

        def reset(self):
            self.resets += 1
            self.attributes.reset()

        def step(self, frame):
            tracks = Tracks(
                Boxes(torch.tensor([[1, 1, 14, 14]], dtype=torch.float32)),
                torch.tensor([1]),
                torch.ones(1),
                torch.zeros(1, dtype=torch.int64),
                torch.zeros(1, dtype=torch.int64),
                frame.sample_id,
            )
            latest = self.attributes.update(frame, tracks)
            assert backends[-1].entered.wait(2)
            return SimpleNamespace(tracks=tracks, attributes=latest)

    class Capture:
        def __init__(self, *_args, **_kwargs):
            assert _kwargs["timestamp_source"] == "capture"
            assert _kwargs["backend"] == capture_backend
            self.index = -1
            self.closed = False
            captures.append(self)

        def next(self):
            self.index += 1
            if self.index == 2:
                if len(captures) == 1:
                    raise CaptureDisconnected()
                os.kill(os.getpid(), signal.SIGTERM)
                return None
            return CapturedFrame(
                np.zeros((16, 16, 3), np.uint8), self.index, self.index / 30, time.monotonic(), time.time()
            )

        def close(self):
            self.closed = True

    pipeline = Pipeline()

    def health_server(state, _port):
        health_states.append(state)
        return SimpleNamespace(close=lambda: None)

    monkeypatch.setenv("BOXMOT_CAMERA_URL", "rtsp://private:secret@camera/stream")
    validated = []
    monkeypatch.setattr(runtime, "validate_capture_backend", validated.append)
    monkeypatch.setattr(runtime, "HealthServer", health_server)
    monkeypatch.setattr(runtime, "NetworkCapture", Capture)
    monkeypatch.setattr(runtime, "create_stream_attribute_enricher", enricher)
    monkeypatch.setattr(runtime, "build_tracking_pipeline", lambda *_args, **_kwargs: pipeline)
    monkeypatch.setattr("boxmot_platform.engine.streaming.association.AssociationPublisher", Publisher)
    config = AttributeConfig(model="fake", prompt="Describe", schema={"type": "object"}, batch_size=1)
    started = time.monotonic()
    runtime.run_stream(
        StreamConfig(
            camera_id="fixture-runtime",
            capture_backend=capture_backend,
            attributes=config,
            output_dir=tmp_path,
            reconnect_max_s=0.01,
            association={"enabled": association_enabled},
        )
    )
    assert time.monotonic() - started < 20
    assert validated == [capture_backend]
    assert len(sessions) == pipeline.resets == len(captures) == 2
    assert sessions[0].run_id != sessions[1].run_id
    assert all(b.cancelled and b.closed for b in backends)
    assert all(c.closed for c in captures)
    records = [json.loads(line) for path in tmp_path.rglob("tracks-*.jsonl") for line in path.read_text().splitlines()]
    assert len(records) == 4
    assert {r["session_id"] for r in records} == {s.run_id for s in sessions}
    assert {r["generation"] for r in records} == {1}
    assert all(r["tracks"][0]["track_id"] == 1 for r in records)
    assert "secret" not in json.dumps(records)
    if association_enabled:
        assert len(publications) == len(records)
        assert {row["session_id"] for row in publications} == {session.run_id for session in sessions}
        assert all(row["width"] == row["height"] == 16 for row in publications)
        assert [row["sequence"] for row in publications] == [0, 1, 0, 1]
    else:
        assert not publications
    outcomes = [
        json.loads(line) for path in tmp_path.rglob("attributes-*.jsonl") for line in path.read_text().splitlines()
    ]
    assert len(outcomes) == 2 and all(e["status"] == "cancelled" and e["event_id"] for e in outcomes)
    health = health_states[0]
    assert health.frames == 4 and health.reconnects == 1 and health.processing_seconds > 0
    assert health.attribute_events["cancelled"] == 2
    assert health.pending_batches == health.queued_crop_bytes == health.oldest_batch_age_s == 0
    attribute_database.execute("DELETE FROM boxmot_attributes.camera_leases WHERE camera_id='fixture-runtime'")


def test_missing_capture_backend_fails_before_database_or_source_access(monkeypatch, tmp_path):
    """An unavailable selected backend produces a useful error before starting work."""
    def unavailable(backend):
        assert backend == "gstreamer"
        raise RuntimeError("GStreamer dependencies are unavailable")

    monkeypatch.setattr(runtime, "validate_capture_backend", unavailable)
    monkeypatch.delenv("BOXMOT_CAMERA_URL", raising=False)
    monkeypatch.delenv("BOXMOT_ATTRIBUTES_DATABASE_URL", raising=False)
    with pytest.raises(RuntimeError, match="GStreamer dependencies"):
        runtime.run_stream(StreamConfig(camera_id="preflight", capture_backend="gstreamer", output_dir=tmp_path))


@pytest.mark.parametrize("slow_conversion", [False, True])
@pytest.mark.parametrize("incidents_enabled", [False, True])
def test_stale_frames_are_skipped_without_reconnect_and_keep_timestamp_gaps(
    monkeypatch, tmp_path, slow_conversion, incidents_enabled,
):
    """An overloaded consumer advances to fresh frames without changing sessions."""
    from boxmot_platform.engine.streaming import preview

    health_states, captures, processed, ended_sessions, incident_frames = [], [], [], [], []
    incident_lifecycle = []
    stop = threading.Event()
    clock = [time.monotonic()]
    monkeypatch.setattr(runtime.time, "monotonic", lambda: clock[0])
    convert = runtime.frame_from_bgr

    def frame_from_bgr(*args, **kwargs):
        frame = convert(*args, **kwargs)
        if slow_conversion and kwargs["frame_index"] == 3:
            clock[0] += 0.6
        return frame

    @contextmanager
    def termination(_stop):
        nonlocal stop
        stop = _stop
        yield

    class Lease:
        lost = threading.Event()

        def __init__(self, *_args):
            pass

        def check(self):
            pass

        def close(self):
            pass

    class Journal:
        def __init__(self, *_args):
            pass

        def close(self):
            pass

        def read(self, _limit):
            return []

        def end_session(self, session_id):
            ended_sessions.append(session_id)
            if incidents_enabled:
                assert incident_lifecycle[-1] == "flush"

    class Enricher:
        run_id = "fixture-session"
        queue_metrics = {"pending_batches": 0, "queued_crop_bytes": 0, "oldest_batch_age_s": 0}

        def __init__(self, *_args, **_kwargs):
            pass

        def close(self):
            pass

    class Capture:
        def __init__(self, *_args, **kwargs):
            assert kwargs["rtsp_transport"] == "tcp"
            assert kwargs["decoder_buffering"] == "low_latency"
            self.frames = iter(((0, True), (3, False), (4, True), (7, False)))
            self.closed = False
            captures.append(self)

        def next(self):
            item = next(self.frames, None)
            if item is None:
                stop.set()
                return None
            index, stale = item
            return CapturedFrame(
                np.zeros((16, 16, 3), np.uint8), index, index / 10,
                time.monotonic() - (1 if stale else 0), time.time(),
            )

        def close(self):
            self.closed = True

    class Pipeline:
        attributes = None

        def reset(self):
            pass

        def step(self, frame):
            processed.append((frame.frame_index, frame.timestamp_s))
            return None

    def health_server(state, _port):
        health_states.append(state)
        return SimpleNamespace(close=lambda: None)

    class Incidents:
        def __init__(self, _database_url_env, config, _lease):
            assert config.enabled

        def submit(self, image, tracks, **metadata):
            assert image.shape == (16, 16, 3) and tracks == []
            incident_frames.append(metadata)

        def reset(self):
            incident_lifecycle.append("reset")

        def flush(self, *, timeout):
            assert timeout == 5.0
            incident_lifecycle.append("flush")

        def close(self):
            incident_lifecycle.append("close")

        def snapshot(self):
            return {"published": len(incident_frames)}

    class DisabledIncidentStore:
        def __init__(self, _env):
            pass

        def configure(self, camera_id, config, *, ownership):
            assert camera_id == "freshness-fixture" and not config.enabled
            assert isinstance(ownership, Lease)

        def close(self):
            pass

    monkeypatch.setattr("boxmot_platform.engine.incidents.runtime.IncidentRecorder", Incidents)
    monkeypatch.setattr("boxmot_platform.engine.incidents.store.IncidentStore", DisabledIncidentStore)

    monkeypatch.setenv("BOXMOT_CAMERA_URL", "rtsp://camera/stream")
    monkeypatch.setattr(runtime, "termination", termination)
    monkeypatch.setattr(runtime, "HealthServer", health_server)
    monkeypatch.setattr(runtime, "CameraLease", Lease)
    monkeypatch.setattr(runtime, "CameraJournal", Journal)
    monkeypatch.setattr(runtime, "NetworkCapture", Capture)
    monkeypatch.setattr(runtime, "create_stream_attribute_enricher", Enricher)
    monkeypatch.setattr(runtime, "export_events", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(runtime, "prune_outputs", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(runtime, "build_tracking_pipeline", lambda *_args, **_kwargs: Pipeline())
    monkeypatch.setattr(runtime, "_json_tracks", lambda *_args, **_kwargs: [])
    monkeypatch.setattr(runtime, "frame_from_bgr", frame_from_bgr)
    monkeypatch.setattr(preview, "configure_archive", lambda *_args, **_kwargs: None)
    runtime.run_stream(StreamConfig(
        camera_id="freshness-fixture", output_dir=tmp_path, max_frame_age_s=0.5,
        rtsp_transport="tcp", decoder_buffering="low_latency",
        incidents={"enabled": incidents_enabled},
    ))
    health = health_states[0]
    assert processed == ([(7, 0.7)] if slow_conversion else [(3, 0.3), (7, 0.7)])
    assert len(captures) == 1 and captures[0].closed
    assert ended_sessions == ["fixture-session"]
    assert health.frames == len(processed) and health.stale_frames == 4 - len(processed) and health.dropped_frames == 4
    assert health.received_frames == 8 and health.reconnects == 0
    assert [item["frame_index"] for item in incident_frames] == (
        [index for index, _timestamp in processed] if incidents_enabled else []
    )
    assert incident_lifecycle == (["reset", "flush", "close"] if incidents_enabled else [])
    assert all(item["session_id"] == "fixture-session" and item["generation"] == 1 for item in incident_frames)
    summary = health.snapshot()["latencies_s"]
    for stage in ("receipt_to_start", "pipeline", "persistence", "receipt_to_result", "receipt_to_completion"):
        assert summary[stage]["count"] == len(processed)
        assert summary[stage]["last"] >= 0
    assert summary["processed_interval"]["count"] == len(processed) - 1
    assert summary["receipt_to_completion"]["last"] >= summary["receipt_to_result"]["last"]
    assert summary["receipt_to_result"]["last"] >= summary["receipt_to_start"]["last"]
