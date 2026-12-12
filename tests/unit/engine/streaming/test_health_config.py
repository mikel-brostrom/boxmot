"""Readiness, bounded profiling, authored stream settings and CLI entrypoints."""

import threading
import time
from collections import deque

import pytest
from boxmot_platform.engine.commands.stream import maintain, maintain_camera_outputs, stream
from boxmot_platform.engine.config.streams import StreamConfig, load_stream_config
from boxmot_platform.engine.streaming.health import StreamHealth
from click.testing import CliRunner

from boxmot.engine.tracking.profiling import RuntimeProfiler
from boxmot.utils.config import ConfigurationError


def test_readiness_separates_outages_from_supervisor_health():
    state = StreamHealth()
    assert state.snapshot()["live"] and not state.snapshot()["ready"]
    state.owned = state.connected = True
    state.last_frame = time.monotonic()
    assert state.snapshot()["ready"]
    state.connected = False
    assert state.snapshot()["live"] and not state.snapshot()["ready"]
    state.connected = True
    state.ownership_lost = threading.Event()
    state.ownership_lost.set()
    assert not state.snapshot()["ready"]
    state.heartbeat -= 61
    assert not state.snapshot()["live"]


def test_long_stream_releases_profiler_samples_with_fixed_timing_window():
    profiler = RuntimeProfiler()
    timings = deque(maxlen=300)
    for index in range(30000):
        sample = str(index)
        profiler.begin_pipeline(sample)
        profiler.end_pipeline(sample)
        profiler.finish_sample(sample, 1.0)
        timings.append(profiler.release_sample(sample))
    assert len(timings) == 300
    assert not profiler._samples
    assert profiler.totals_ms()["overall"] == 30000
    profiler.release_sample("29999")
    assert profiler.totals_ms()["overall"] == 30000


@pytest.mark.parametrize(
    "kwargs",
    [
        {"camera_id": "../camera"},
        {"camera_id": "cam", "database_url_env": "invalid-name"},
        {"camera_id": "cam", "database_url_env": ""},
        {"camera_id": "cam", "max_pending_jobs": 0},
        {"camera_id": "cam", "max_output_bytes": 0},
        {"camera_id": "cam", "capture_timeout_s": float("nan")},
        {"camera_id": "cam", "tracking": {"show": True}},
        {"camera_id": "cam", "timestamp_source": "fps"},
        {"camera_id": "cam", "max_frame_age_s": -1},
        {"camera_id": "cam", "max_frame_age_s": True},
        {"camera_id": "cam", "max_frame_age_s": float("inf")},
        {"camera_id": "cam", "max_frame_age_s": float("nan")},
        {"camera_id": "cam", "rtsp_transport": "http"},
        {"camera_id": "cam", "decoder_buffering": "unbounded"},
        {"camera_id": "cam", "capture_backend": "auto"},
        {"camera_id": "cam", "capture_backend": None},
        {"camera_id": "cam", "live": {"enabled": True, "fps": 0}},
        {"camera_id": "cam", "live": {"unknown": True}},
        {"camera_id": "cam", "media": "not-a-mapping"},
        {"camera_id": "cam", "media": {"unknown": True}},
    ],
)
def test_invalid_stream_config(kwargs):
    with pytest.raises(ConfigurationError):
        StreamConfig(**kwargs)


def test_config_uses_engine_defaults_and_cli_help(tmp_path):
    path = tmp_path / "camera.yaml"
    path.write_text("camera_id: front-door\ntracking:\n  tracker: bytetrack\n")
    config = load_stream_config(path)
    assert config.database_url_env == "BOXMOT_ATTRIBUTES_DATABASE_URL"
    assert config.max_pending_jobs == 1000 and config.max_crop_bytes == 256 * 1024 * 1024
    assert config.timestamp_source == "capture"
    assert config.capture_backend == "ffmpeg"
    assert config.max_frame_age_s == 0
    assert config.rtsp_transport == "auto" and config.decoder_buffering == "default"
    assert not config.live.enabled and not config.media.enabled
    configured = StreamConfig(
        camera_id="cam",
        live={"enabled": True, "fps": 10},
        media={
            "enabled": True,
            "api_url": "http://media:9997",
            "rtsp_url": "rtsp://media:8554",
            "whep_url": "http://media:8889",
        },
    )
    assert configured.live.enabled and configured.live.fps == 10 and configured.media.enabled
    args = config.tracking_args()
    assert args.device == "cpu" and not args.show and args.tracker == "bytetrack"
    assert CliRunner().invoke(stream, ["--help"]).exit_code == 0
    result = CliRunner().invoke(maintain_camera_outputs, ["--camera-id", "front-door"])
    assert result.exit_code == 2 and "Missing option '--output-dir'" in result.output


def test_stream_config_selects_capture_backend_per_camera(tmp_path):
    path = tmp_path / "camera.yaml"
    path.write_text("camera_id: front-door\ncapture_backend: gstreamer\n")
    assert load_stream_config(path).capture_backend == "gstreamer"
    assert StreamConfig(camera_id="other-camera").capture_backend == "ffmpeg"


def test_stream_cli_reports_missing_capture_dependencies(monkeypatch, tmp_path):
    """The CLI must keep an actionable, sanitized preflight error visible."""
    from boxmot_platform.engine.streaming import runtime

    def unavailable(backend):
        assert backend == "gstreamer"
        raise ConfigurationError("Install boxmot-platform[gstreamer] and the native GStreamer plugins.")

    monkeypatch.setattr(runtime, "validate_capture_backend", unavailable)
    path = tmp_path / "camera.yaml"
    path.write_text("camera_id: front-door\ncapture_backend: gstreamer\n")
    result = CliRunner().invoke(stream, ["--config", str(path)])
    assert result.exit_code == 1
    assert "Install boxmot-platform[gstreamer]" in result.output


def test_output_maintenance_does_not_run_global_database_cleanup(monkeypatch, tmp_path):
    from boxmot_platform.attributes import streams
    from boxmot_platform.engine.streaming import maintenance

    database_calls, output_calls = [], []
    monkeypatch.setattr(streams, "maintain_database", lambda *args: database_calls.append(args))
    monkeypatch.setattr(maintenance, "maintain_outputs", lambda *args: output_calls.append(args))
    runner = CliRunner()
    result = runner.invoke(
        maintain_camera_outputs,
        [
            "--camera-id",
            "front-door",
            "--output-dir",
            str(tmp_path),
            "--retention-days",
            "2",
            "--max-output-bytes",
            "2048",
        ],
    )
    assert result.exit_code == 0, result.output
    assert output_calls == [("BOXMOT_ATTRIBUTES_DATABASE_URL", "front-door", tmp_path, 2, 2048)]
    assert database_calls == []
    result = runner.invoke(maintain, ["--retention-days", "7", "--max-history-bytes", "4096"])
    assert result.exit_code == 0, result.output
    assert database_calls == [("BOXMOT_ATTRIBUTES_DATABASE_URL", 7, 4096)]
    assert len(output_calls) == 1
    result = runner.invoke(maintain_camera_outputs, ["--camera-id", "../bad", "--output-dir", str(tmp_path)])
    assert result.exit_code == 2 and "--camera-id" in result.output
    assert len(output_calls) == 1


def test_repeated_termination_signals_do_not_extend_deadline(monkeypatch):
    import signal

    from boxmot_platform.engine.streaming.runtime import termination

    timers = []

    class Timer:
        def __init__(self, interval, callback, args):
            self.interval, self.callback, self.args = interval, callback, args
            self.cancelled = False
            timers.append(self)

        def start(self):
            pass

        def cancel(self):
            self.cancelled = True

    monkeypatch.setattr(threading, "Timer", Timer)
    stop = threading.Event()
    original = signal.getsignal(signal.SIGTERM)
    with termination(stop):
        signal.getsignal(signal.SIGTERM)(signal.SIGTERM, None)
        signal.getsignal(signal.SIGINT)(signal.SIGINT, None)
        assert stop.is_set() and len(timers) == 1 and timers[0].interval == 20
    assert timers[0].cancelled and signal.getsignal(signal.SIGTERM) == original


def test_http_probes_report_startup_readiness_and_camera_outage():
    import json
    from urllib.error import HTTPError
    from urllib.request import urlopen

    from boxmot_platform.engine.streaming.health import HealthServer

    state = StreamHealth()
    server = HealthServer(state, 0)
    endpoint = f"http://127.0.0.1:{server.server.server_port}"
    try:
        with urlopen(endpoint + "/healthz", timeout=2) as response:
            assert response.status == 200 and json.load(response)["live"]
        with pytest.raises(HTTPError) as error:
            urlopen(endpoint + "/startupz", timeout=2)
        assert error.value.code == 503
        state.initialized = state.owned = state.connected = True
        state.last_frame = time.monotonic()
        with urlopen(endpoint + "/readyz", timeout=2) as response:
            assert response.status == 200 and json.load(response)["ready"]
        state.connected = False
        with pytest.raises(HTTPError) as error:
            urlopen(endpoint + "/readyz", timeout=2)
        assert error.value.code == 503
        with urlopen(endpoint + "/healthz", timeout=2) as response:
            assert response.status == 200
        state.frames = 3
        state.dropped_frames = 4
        state.processing_seconds = 1.5
        state.mean_frame_ms = 500
        state.observe_attribute_event({"status": "completed"})
        state.observe_attribute_event({"status": "failed"})
        with urlopen(endpoint + "/metrics", timeout=2) as response:
            assert response.status == 200
            assert response.headers["Content-Type"].startswith("text/plain; version=0.0.4")
            payload = response.read().decode()
        assert "boxmot_stream_frames_total 3\n" in payload
        assert "boxmot_stream_dropped_frames_total 4\n" in payload
        assert "boxmot_stream_ready 0\n" in payload
        assert "boxmot_stream_frame_processing_seconds_total 1.5\n" in payload
        assert "boxmot_stream_frame_processing_mean_seconds 0.5\n" in payload
        assert 'boxmot_stream_attribute_events_exported_total{status="completed"} 1\n' in payload
        assert 'boxmot_stream_attribute_events_exported_total{status="failed"} 1\n' in payload
    finally:
        server.close()


def test_metrics_keep_bounded_labels_and_age_queue_between_supervisor_samples(monkeypatch):
    from boxmot_platform.engine.streaming import health

    clock = [100.0]
    monkeypatch.setattr(health.time, "monotonic", lambda: clock[0])
    state = StreamHealth()
    state.observe_queue({"pending_batches": 2, "queued_crop_bytes": 42, "oldest_batch_age_s": 10})
    clock[0] += 5
    assert state.snapshot()["oldest_batch_age_s"] == 15
    for index in range(1000):
        state.observe_attribute_event({"status": f"unknown-{index}", "session_id": str(index)})
    assert len(state.attribute_events) == 4
    assert b"session_id" not in state.metrics() and b"unknown-" not in state.metrics()
    assert b"boxmot_stream_queue_sample_age_seconds 5.0\n" in state.metrics()
    state.observe_queue({"pending_batches": 0, "queued_crop_bytes": 0, "oldest_batch_age_s": 0})
    clock[0] += 2
    assert state.snapshot()["oldest_batch_age_s"] == 0


def test_latency_summaries_and_histograms_remain_bounded():
    state = StreamHealth()
    assert state.snapshot()["latencies_s"]["pipeline"]["p95"] is None
    for index in range(1000):
        state.observe_latency("receipt_to_start", index / 1000)
    summary = state.snapshot()
    assert summary["latency_origin"] == "decoder_receipt"
    assert summary["latency_window_frames"] == 300
    stage = summary["latencies_s"]["receipt_to_start"]
    assert stage["count"] == 1000 and stage["window_count"] == 300
    assert stage["p50"] == 0.849 and stage["p95"] == 0.984 and stage["p99"] == 0.996
    assert stage["last"] == stage["max"] == 0.999
    assert stage["mean"] == pytest.approx((0.7 + 0.999) / 2)
    metrics = state.metrics().decode()
    assert 'boxmot_stream_receipt_to_start_seconds_bucket{le="0.5"} 501\n' in metrics
    assert 'boxmot_stream_receipt_to_start_seconds_bucket{le="+Inf"} 1000\n' in metrics
    assert "boxmot_stream_receipt_to_start_seconds_count 1000\n" in metrics
    assert "boxmot_stream_receipt_to_start_seconds_sum 499.5\n" in metrics
    assert "boxmot_stream_stale_frames_total 0\n" in metrics
    with pytest.raises(ValueError):
        state.observe_latency("arbitrary-label", 0.1)
    with pytest.raises(ValueError):
        state.observe_latency("pipeline", float("nan"))
    with pytest.raises(ValueError):
        state.observe_latency("pipeline", -1)
