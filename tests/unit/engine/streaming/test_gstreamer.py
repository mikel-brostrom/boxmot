"""Optional backend preflight, mapped frame ownership, clocks and shutdown."""

from __future__ import annotations

import multiprocessing as mp
import os
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
from boxmot_platform.engine.streaming import gstreamer
from boxmot_platform.engine.streaming.capture import FrameSlot, NetworkCapture

from boxmot.engine.tracking.timestamps import LiveTimestamps
from boxmot.utils.config import ConfigurationError


def fake_gst():
    return SimpleNamespace(
        MSECOND=1_000_000,
        CLOCK_TIME_NONE=(1 << 64) - 1,
        Format=SimpleNamespace(TIME=3),
        MapFlags=SimpleNamespace(READ=1),
        State=SimpleNamespace(PLAYING=4, NULL=1),
        StateChangeReturn=SimpleNamespace(FAILURE=0),
        MessageType=SimpleNamespace(ERROR=2, EOS=1),
    )


def sample_fixture(*, width=5, height=2, stride=20, offset=3, short=False, metadata=True):
    """Use padded rows and an offset so a flat reshape would corrupt pixels."""
    raw = bytearray(offset + height * stride)
    expected = np.arange(height * width * 3, dtype=np.uint8).reshape(height, width, 3)
    view = np.ndarray(expected.shape, np.uint8, buffer=raw, offset=offset, strides=(stride, 3, 1))
    view[:] = expected
    if short:
        raw = raw[: offset + (height - 1) * stride + width * 3 - 1]
    mapped = SimpleNamespace(data=raw, size=len(raw))
    buffer = Mock(pts=1_000_000_000)
    buffer.map.return_value = (True, mapped)
    sample = Mock()
    sample.get_buffer.return_value = buffer
    sample.get_caps.return_value = "BGR caps"
    segment = SimpleNamespace(format=3, to_stream_time=lambda _format, pts: pts + 200_000_000)
    sample.get_segment.return_value = segment
    info = SimpleNamespace(
        width=width, height=height, stride=[stride], offset=[offset], finfo=SimpleNamespace(name="BGR")
    )
    video = SimpleNamespace(
        VideoInfo=SimpleNamespace(new_from_caps=lambda _caps: info),
        buffer_get_video_meta=lambda _buffer: info if metadata else None,
    )
    slot = FrameSlot(mp.get_context("spawn"), width * height * 3)
    return sample, buffer, mapped, video, slot, expected


def test_missing_python_binding_has_actionable_sanitized_error(monkeypatch):
    monkeypatch.setitem(sys.modules, "gi", None)
    with pytest.raises(ConfigurationError, match=r"Install boxmot-platform\[gstreamer\]"):
        gstreamer._bindings()


def test_preflight_names_missing_plugins_and_codec_support(monkeypatch):
    Gst = SimpleNamespace(
        ElementFactory=SimpleNamespace(
            find=lambda name: None if name in {"appsink", *gstreamer._DECODERS["H.265 decoder"]} else object()
        )
    )
    monkeypatch.setattr(gstreamer, "_bindings", lambda: (Gst, None))
    with pytest.raises(ConfigurationError, match="appsink, H.265 decoder"):
        gstreamer.validate_backend()


@pytest.mark.parametrize(
    "url", ["file:///tmp/private", "udp://camera", "rtmp://camera", "rtsp://", "rtsp://user:secret@[bad", [], None, 42]
)
def test_unsupported_sources_are_rejected_without_leaking_values(url):
    with pytest.raises(ConfigurationError) as error:
        gstreamer.validate_source(url, 10, "capture", "tcp", "default")
    assert "secret" not in str(error.value) and "private" not in str(error.value)


@pytest.mark.parametrize(
    "field,value",
    [
        ("timeout", float("nan")),
        ("timeout", -1),
        ("timeout", True),
        ("timestamp", []),
        ("transport", {}),
        ("buffering", []),
    ],
)
def test_invalid_policies_raise_configuration_errors(field, value):
    values = {"timeout": 10, "timestamp": "capture", "transport": "auto", "buffering": "default", field: value}
    with pytest.raises(ConfigurationError):
        gstreamer.validate_source("rtsp://camera", *values.values())


@pytest.mark.parametrize("transport,flags", [("auto", None), ("tcp", 4), ("udp", 1)])
@pytest.mark.parametrize("buffering", ["default", "low_latency"])
def test_rtsp_options_preserve_default_jitter_buffer_unless_requested(transport, flags, buffering):
    source = Mock()
    source.get_factory.return_value.get_name.return_value = "rtspsrc"
    gstreamer._configure_source(source, 2.5, transport, buffering)
    properties = dict(call.args for call in source.set_property.call_args_list)
    assert properties["tcp-timeout"] == 2_500_000
    assert properties.get("protocols") == flags
    assert properties.get("latency") == (0 if buffering == "low_latency" else None)
    assert properties.get("drop-on-latency") == (True if buffering == "low_latency" else None)


@pytest.mark.parametrize("metadata", [True, False])
def test_padded_bgr_rows_copy_before_native_memory_is_released(metadata):
    sample, buffer, mapped, video, slot, expected = sample_fixture(metadata=metadata)
    buffer.unmap.side_effect = lambda _mapped: mapped.data.__setitem__(slice(None), bytes(len(mapped.data)))
    gstreamer.publish_sample(fake_gst(), video, sample, slot, 7, LiveTimestamps())
    frame = slot.get(-1)
    assert frame.index == 7 and frame.timestamp_s == 0
    assert frame.captured_at > 0 and frame.captured_wall_time > 0
    np.testing.assert_array_equal(frame.image, expected)
    buffer.unmap.assert_called_once_with(mapped)


def test_short_buffer_is_rejected_and_unmapped():
    sample, buffer, mapped, video, slot, _ = sample_fixture(short=True)
    with pytest.raises(ValueError, match="shorter"):
        gstreamer.publish_sample(fake_gst(), video, sample, slot, 0, LiveTimestamps())
    buffer.unmap.assert_called_once_with(mapped)
    assert slot.get(-1) is None


def test_capacity_is_checked_before_mapping_native_memory():
    sample, buffer, _, video, _, _ = sample_fixture()
    slot = FrameSlot(mp.get_context("spawn"), 1)
    with pytest.raises(ValueError, match="capacity"):
        gstreamer.publish_sample(fake_gst(), video, sample, slot, 0, LiveTimestamps())
    buffer.map.assert_not_called()


def test_failed_mapping_does_not_unmap_unowned_memory():
    sample, buffer, _, video, slot, _ = sample_fixture()
    buffer.map.return_value = (False, None)
    with pytest.raises(RuntimeError, match="mapped"):
        gstreamer.publish_sample(fake_gst(), video, sample, slot, 0, LiveTimestamps())
    buffer.unmap.assert_not_called()


def test_media_clock_uses_segment_pts_and_rejects_repeated_timestamps():
    sample, buffer, _, video, slot, _ = sample_fixture()
    timestamps = LiveTimestamps("media")
    gstreamer.publish_sample(fake_gst(), video, sample, slot, 0, timestamps)
    assert slot.get(-1).timestamp_s == 0
    buffer.pts += 100_000_000
    gstreamer.publish_sample(fake_gst(), video, sample, slot, 1, timestamps)
    assert slot.get(0).timestamp_s == pytest.approx(0.1)
    with pytest.raises(ValueError, match="increase strictly"):
        gstreamer.publish_sample(fake_gst(), video, sample, slot, 2, timestamps)


@pytest.mark.parametrize("missing", ["pts", "segment", "out_of_segment"])
def test_media_clock_never_falls_back_to_receipt_time(missing):
    sample, buffer, _, video, slot, _ = sample_fixture()
    Gst = fake_gst()
    if missing == "pts":
        buffer.pts = Gst.CLOCK_TIME_NONE
    elif missing == "segment":
        sample.get_segment.return_value = None
    else:
        sample.get_segment.return_value = SimpleNamespace(format=3, to_stream_time=lambda *_: Gst.CLOCK_TIME_NONE)
    with pytest.raises(ValueError, match="timestamp"):
        gstreamer.publish_sample(Gst, video, sample, slot, 0, LiveTimestamps("media"))
    buffer.map.assert_not_called()


@pytest.mark.parametrize("reason", ["eos", "error", "timeout", "state_failure", "setup_failure", "stop", "bad_sample"])
def test_every_exit_restores_null_and_does_not_parse_native_errors(monkeypatch, reason):
    Gst = fake_gst()
    pipeline, sink, bus = Mock(), Mock(), Mock()
    pipeline.set_state.return_value = 0 if reason == "state_failure" else 1
    pipeline.get_bus.return_value = bus
    sink.try_pull_sample.return_value = object() if reason == "bad_sample" else None
    message = Mock()
    bus.pop_filtered.return_value = message if reason in {"eos", "error"} else None
    stop, failed = threading.Event(), threading.Event()
    if reason == "stop":
        stop.set()
    if reason == "setup_failure":
        failed.set()
    if reason == "timeout":
        values = iter([0.0, 2.0])
        monkeypatch.setattr(gstreamer.time, "monotonic", lambda: next(values))
    if reason == "bad_sample":
        monkeypatch.setattr(gstreamer, "publish_sample", Mock(side_effect=ValueError("bad sample")))
    state = gstreamer.CapturePipeline(pipeline, sink, failed)
    if reason == "bad_sample":
        with pytest.raises(ValueError, match="bad sample"):
            gstreamer.consume(Gst, None, state, 1, None, stop, "capture")
    else:
        gstreamer.consume(Gst, None, state, 1, None, stop, "capture")
    assert pipeline.set_state.call_args_list[-1].args == (Gst.State.NULL,)
    message.parse_error.assert_not_called()


def test_worker_disables_inherited_native_debug_files_before_source_setup(monkeypatch):
    monkeypatch.setenv("GST_DEBUG", "*:9")
    monkeypatch.setenv("GST_DEBUG_FILE", "/tmp/private-native-log")
    monkeypatch.setenv("GST_DEBUG_DUMP_DOT_DIR", "/tmp/private-dot-files")
    monkeypatch.setattr(gstreamer.os, "dup2", Mock())
    Gst = Mock()

    def bindings():
        assert os.environ["GST_DEBUG"] == "0"
        assert "GST_DEBUG_FILE" not in os.environ and "GST_DEBUG_DUMP_DOT_DIR" not in os.environ
        return Gst, None

    def build(*_args):
        Gst.debug_set_active.assert_called_once_with(False)
        return "state"

    monkeypatch.setattr(gstreamer, "_bindings", bindings)
    monkeypatch.setattr(gstreamer, "build_pipeline", build)
    consume = Mock()
    monkeypatch.setattr(gstreamer, "consume", consume)
    gstreamer.capture("rtsp://user:secret@camera", 10, None, None, "capture", "tcp", "default")
    consume.assert_called_once()


@pytest.fixture
def native_gst():
    pytest.importorskip("gi", reason="Optional PyGObject native backend is not installed")
    return gstreamer._bindings()


@pytest.mark.parametrize("timestamp_source", ["capture", "media"])
def test_native_padded_bgr_frame_and_eos_cleanup(native_gst, timestamp_source):
    Gst, GstVideo = native_gst
    pipeline = Gst.parse_launch(
        "videotestsrc num-buffers=3 is-live=true pattern=red "
        "! video/x-raw,width=5,height=4,framerate=30/1 "
        "! videoconvert ! video/x-raw,format=BGR "
        "! appsink name=frames sync=false max-buffers=1 drop=true wait-on-eos=false"
    )
    slot = FrameSlot(mp.get_context("spawn"), 5 * 4 * 3)
    state = gstreamer.CapturePipeline(pipeline, pipeline.get_by_name("frames"), threading.Event())
    gstreamer.consume(Gst, GstVideo, state, 3, slot, threading.Event(), timestamp_source)
    frame = slot.get(-1)
    assert frame is not None and frame.index >= 1 and frame.timestamp_s > 0
    np.testing.assert_array_equal(frame.image, np.tile(np.array([0, 0, 255], np.uint8), (4, 5, 1)))
    assert pipeline.get_state(0).state == Gst.State.NULL


def test_native_uri_is_a_literal_property_and_sink_is_bounded(native_gst):
    Gst, _ = native_gst
    uri = 'rtsp://camera/path?query=" ! fakesrc ! "'
    state = gstreamer.build_pipeline(Gst, uri, 10, "tcp", "low_latency")
    try:
        source = state.pipeline.get_by_name("camera-source")
        assert source.get_property("uri") == uri
        assert source.get_property("caps").is_equal(Gst.Caps.from_string("video/x-raw(ANY)"))
        assert state.sink.get_property("max-buffers") == 1
        assert state.sink.get_property("drop") is True
        assert state.sink.get_property("enable-last-sample") is False
        assert state.sink.get_property("wait-on-eos") is False
    finally:
        state.pipeline.set_state(Gst.State.NULL)


def test_native_http_mjpeg_decodes_before_the_source_closes(native_gst):
    """Exercise uridecodebin's real dynamic pads on an indefinite camera stream."""
    import cv2

    image = np.zeros((48, 65, 3), dtype=np.uint8)
    image[..., 2] = 255
    ok, encoded = cv2.imencode(".jpg", image)
    assert ok
    jpeg = encoded.tobytes()
    stop = threading.Event()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_args):
            pass

        def do_GET(self):
            self.send_response(200)
            self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
            self.end_headers()
            while not stop.is_set():
                try:
                    self.wfile.write(
                        b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "
                        + str(len(jpeg)).encode()
                        + b"\r\n\r\n"
                        + jpeg
                        + b"\r\n"
                    )
                    self.wfile.flush()
                except (BrokenPipeError, ConnectionResetError):
                    return
                stop.wait(1 / 30)

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    server.daemon_threads = True
    thread = threading.Thread(target=lambda: server.serve_forever(poll_interval=0.05), daemon=True)
    thread.start()
    capture = None
    try:
        capture = NetworkCapture(
            f"http://127.0.0.1:{server.server_port}/camera.mjpg",
            backend="gstreamer",
            timeout_s=5,
            max_frame_bytes=image.nbytes,
        )
        frames = []
        deadline = time.monotonic() + 8
        while len(frames) < 3 and time.monotonic() < deadline:
            frame = capture.next()
            if frame is not None:
                frames.append(frame)
        assert len(frames) == 3, "An open multipart source must expose decoded video before EOS."
        assert not stop.is_set()
        assert frames[-1].timestamp_s > frames[0].timestamp_s
        assert frames[-1].image.shape == image.shape
        assert frames[-1].image[..., 2].min() > 240
        assert frames[-1].image[..., :2].max() < 15
    finally:
        if capture is not None:
            capture.close()
        stop.set()
        server.shutdown()
        server.server_close()
        thread.join(timeout=1)
