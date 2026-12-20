"""Process isolation and fixed-capacity camera capture contracts."""

import multiprocessing as mp
import time

import numpy as np
import pytest
from boxmot_platform.engine.streaming import capture as capture_module
from boxmot_platform.engine.streaming.capture import (
    CapturedFrame,
    CaptureDisconnected,
    FrameSlot,
    NetworkCapture,
    _ffmpeg_options,
    validate_capture_backend,
)

from boxmot.utils.config import ConfigurationError


def produce(_url, _timeout, slot, stop, _timestamp_source, _rtsp_transport, _decoder_buffering):
    image = np.zeros((16, 16, 3), dtype=np.uint8)
    index = 0
    while not stop.wait(0.002):
        slot.put(CapturedFrame(image, index, index / 30, time.monotonic(), time.time()))
        index += 1


def blocked(_url, _timeout, slot, stop, _timestamp_source, _rtsp_transport, _decoder_buffering):
    # Simulate a decoder killed while holding the shared slot lock.
    slot.lock.acquire()
    while True:
        time.sleep(1)


def test_slot_replaces_pending_frames_without_growing_and_keeps_capture_time():
    slot = FrameSlot(mp.get_context("spawn"), 16 * 16 * 3)
    for index in range(10000):
        slot.put(CapturedFrame(np.full((16, 16, 3), index % 256, np.uint8), index, index / 30, 123.0, 456.0))
    frame = slot.get(-1)
    assert frame.index == 9999 and frame.timestamp_s == 9999 / 30
    assert frame.captured_at == 123 and frame.captured_wall_time == 456
    assert frame.image[0, 0, 0] == 9999 % 256
    assert slot.get(9999) is None
    assert len(slot.pixels) == 768
    with pytest.raises(ValueError, match="capacity"):
        slot.put(CapturedFrame(np.zeros((32, 32, 3), np.uint8), 10000, None, 0))


def test_slow_consumer_gets_recent_frames_and_drops_are_observable():
    capture = NetworkCapture("fixture", target=produce, max_frame_bytes=768)
    try:
        deadline = time.monotonic() + 10
        first = None
        while first is None and time.monotonic() < deadline:
            first = capture.next()
        assert first is not None
        time.sleep(0.1)
        latest = capture.next()
        assert latest.index > first.index + 1
        assert latest.timestamp_s > first.timestamp_s
        assert time.monotonic() - latest.captured_at < 0.1
    finally:
        capture.close()
        capture.close()


def test_stuck_capture_has_bounded_wait_and_can_be_replaced():
    capture = NetworkCapture("fixture", timeout_s=0.1, target=blocked, max_frame_bytes=768)
    started = time.monotonic()
    try:
        with pytest.raises(CaptureDisconnected):
            while True:
                capture.next()
    finally:
        capture.close()
    assert time.monotonic() - started < 5
    replacement = NetworkCapture("fixture", target=produce, max_frame_bytes=768)
    try:
        deadline = time.monotonic() + 10
        frame = None
        while frame is None and time.monotonic() < deadline:
            frame = replacement.next()
        assert frame is not None
    finally:
        replacement.close()


def test_capture_options_are_explicit_and_protocol_specific():
    assert _ffmpeg_options("rtsp://camera", "auto", "default") is None
    assert _ffmpeg_options("rtsp://camera", "tcp", "default") == "rtsp_transport;tcp"
    assert _ffmpeg_options("http://camera", "udp", "default") is None
    assert _ffmpeg_options("https://camera", "auto", "low_latency") == "fflags;nobuffer"
    options = dict(part.split(";") for part in _ffmpeg_options("rtsps://camera", "auto", "low_latency").split("|"))
    assert options == {
        "fflags": "nobuffer", "max_delay": "0", "reorder_queue_size": "0", "rtsp_flags": "prefer_tcp"
    }
    assert "rtsp_transport;udp" in _ffmpeg_options("rtsp://camera", "udp", "low_latency")
    assert "rtsp_flags" not in _ffmpeg_options("rtsp://camera", "udp", "low_latency")
    with pytest.raises(ValueError):
        _ffmpeg_options("rtsp://camera", "tcp|injected;1", "default")


def test_old_pending_frame_does_not_trigger_reconnect():
    """Receipt-age rejection belongs to runtime, not decoder connectivity."""
    capture = NetworkCapture.__new__(NetworkCapture)
    capture._slot = FrameSlot(mp.get_context("spawn"), 768)
    capture._previous_index = -1
    capture.timeout_s = 0.1
    capture._slot.put(CapturedFrame(np.zeros((16, 16, 3), np.uint8), 0, 0, time.monotonic() - 10))
    frame = capture.next()
    assert frame.index == 0
    assert time.monotonic() - frame.captured_at >= 10


@pytest.mark.parametrize("backend", ["auto", "", None, [], {}])
def test_unknown_backend_fails_before_process_allocation(monkeypatch, backend):
    monkeypatch.setattr(capture_module.mp, "get_context", lambda *_: pytest.fail("Allocated a child process"))
    with pytest.raises(ConfigurationError, match="capture_backend"):
        NetworkCapture("rtsp://camera", backend=backend)
    with pytest.raises(ConfigurationError, match="capture_backend"):
        validate_capture_backend(backend)


def test_backend_preflight_is_lazy_and_does_not_fall_back(monkeypatch):
    from boxmot_platform.engine.streaming import gstreamer

    def unavailable():
        raise ConfigurationError("Install boxmot-platform[gstreamer]")

    monkeypatch.setattr(gstreamer, "validate_backend", unavailable)
    validate_capture_backend("ffmpeg")
    monkeypatch.setattr(capture_module.mp, "get_context", lambda *_: pytest.fail("Allocated a child process"))
    with pytest.raises(ConfigurationError, match="Install"):
        NetworkCapture("rtsp://camera", backend="gstreamer")


@pytest.mark.parametrize("backend", ["ffmpeg", "gstreamer"])
def test_backend_selects_worker_and_preserves_spawn_arguments(monkeypatch, backend):
    from types import SimpleNamespace
    from unittest.mock import Mock

    from boxmot_platform.engine.streaming import gstreamer

    process = Mock()
    constructor = Mock(return_value=process)
    context = SimpleNamespace(Event=lambda: "stop-event", Process=constructor)
    monkeypatch.setattr(capture_module.mp, "get_context", lambda mode: context if mode == "spawn" else None)
    monkeypatch.setattr(capture_module, "FrameSlot", lambda *_: "frame-slot")
    monkeypatch.setattr(gstreamer, "validate_backend", lambda: None)
    NetworkCapture(
        "rtsp://camera", 12, backend=backend, timestamp_source="media",
        rtsp_transport="udp", decoder_buffering="low_latency",
    )
    kwargs = constructor.call_args.kwargs
    assert kwargs["target"] is (capture_module._capture if backend == "ffmpeg" else gstreamer.capture)
    assert kwargs["args"] == ("rtsp://camera", 12, "frame-slot", "stop-event", "media", "udp", "low_latency")
    assert kwargs["daemon"] is True
    process.start.assert_called_once_with()
