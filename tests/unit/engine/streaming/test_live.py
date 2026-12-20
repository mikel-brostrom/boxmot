"""Transient exact frame publication and bounded viewer fan-out contracts."""

import io
import json
import struct
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
from boxmot_platform.engine.config.live import LiveConfig
from boxmot_platform.engine.monitoring.live import LiveFrames
from boxmot_platform.engine.streaming import live
from boxmot_platform.engine.streaming.live import MAX_METADATA_BYTES, MAX_PACKET_BYTES, LivePreview, unpack_metadata


def wait_for(predicate, timeout=3):
    deadline = time.perf_counter() + timeout
    while not predicate() and time.perf_counter() < deadline:
        time.sleep(0.005)
    assert predicate(), "Live encoder did not reach the expected state."


def envelope(camera="cam-1", identity="fixture", captured=1000.0, **extra):
    metadata = {"camera_id": camera, "id": identity, "captured_at_unix_s": captured, **extra}
    raw = json.dumps(metadata).encode()
    return struct.pack("!I", len(raw)) + raw + b"\xff\xd8fixture\xff\xd9"


class Response(io.BytesIO):
    def __init__(self, body, status=200, headers=None):
        super().__init__(body)
        self.status = status
        self.headers = headers or {}


@pytest.fixture
def scheduled_preview(monkeypatch):
    """Exercise admission timing independently of JPEG encoder thread scheduling."""
    clock = [100.0]
    previews = []
    monkeypatch.setattr(live.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(LivePreview, "_run", lambda _self: None)

    def create(fps: float = 10) -> tuple[LivePreview, list[float]]:
        preview = LivePreview(LiveConfig(enabled=True, fps=fps))
        previews.append(preview)
        return preview, clock

    yield create
    for preview in previews:
        preview.close()


@pytest.mark.parametrize("source_fps", [29.97, 30])
@pytest.mark.parametrize("preview_fps", [5, 10, 15])
@pytest.mark.parametrize("jitter_s", [0, 0.003])
def test_preview_preserves_requested_rate_with_source_cadence_and_jitter(
    scheduled_preview, source_fps, preview_fps, jitter_s
):
    preview, clock = scheduled_preview(preview_fps)
    image = np.zeros((2, 2, 3), np.uint8)
    selected = []
    for index in range(int(source_fps * 20)):
        clock[0] = 100 + index / source_fps + (index % 7) * jitter_s
        preview.read()
        wanted = preview.wants_frame()
        preview.submit(image, {"frame_index": index}, captured_at=clock[0])
        accepted = preview._pending[1]["frame_index"] == index
        assert accepted == wanted
        if accepted:
            selected.append(clock[0])
            assert not preview.wants_frame()
            # A high-rate input must not create more samples than the requested
            # cadence permits, even though its arrival jitter changes the gaps.
            assert len(selected) <= int((clock[0] - 100) * preview_fps) + 2
    expected = int((clock[0] - 100) * preview_fps) + 1
    assert abs(len(selected) - expected) <= 1
    assert max(np.diff(selected)) <= 1 / preview_fps + 1 / source_fps + 6 * jitter_s + 1e-8
    assert preview.replaced == len(selected) - 1


def test_preview_preserves_phase_with_irregular_processing_near_preview_rate(scheduled_preview):
    """Alternating fast and slow inference must not discard every faster frame."""
    preview, clock = scheduled_preview()
    image = np.zeros((2, 2, 3), np.uint8)
    elapsed_ms = 0
    selected = 0
    for index in range(201):
        if index:
            elapsed_ms += 80 if index % 2 else 190
        clock[0] = 100 + elapsed_ms / 1000
        preview.read()
        wanted = preview.wants_frame()
        preview.submit(image, {"frame_index": index}, captured_at=clock[0])
        accepted = preview._pending[1]["frame_index"] == index
        assert accepted == wanted
        selected += int(accepted)
        assert not preview.wants_frame()
        assert selected <= int(elapsed_ms * preview.config.fps / 1000) + 1
    # Source throughput is 7.4 FPS. Resetting the phase on each slow frame
    # reduces previews to 3.7 FPS; preserving phase retains about 6.7 FPS.
    assert 6.4 <= selected / (elapsed_ms / 1000) <= 7.4
    assert preview.replaced == selected - 1


def test_preview_skips_processing_stall_deadlines_without_catch_up(scheduled_preview):
    preview, clock = scheduled_preview()
    image = np.zeros((2, 2, 3), np.uint8)
    preview.read()
    preview.submit(image, {"frame_index": 0}, captured_at=clock[0])
    # Viewers remain interested while tracking stops delivering frames.
    for now in (102, 104):
        clock[0] = now
        preview.read()
    clock[0] = 105.095
    preview.read()
    assert preview.wants_frame()
    preview.submit(image, {"frame_index": 1}, captured_at=clock[0])
    assert preview.replaced == 1
    assert clock[0] < preview._next <= clock[0] + 1 / preview.config.fps
    for offset in (0, 0.001, 0.004):
        clock[0] = 105.095 + offset
        assert not preview.wants_frame()
        preview.submit(image, {"frame_index": 2}, captured_at=clock[0])
        assert preview._pending[1]["frame_index"] == 1
    clock[0] = 105.101
    assert preview.wants_frame()
    preview.submit(image, {"frame_index": 3}, captured_at=clock[0])
    assert preview._pending[1]["frame_index"] == 3
    assert preview.replaced == 2


def test_preview_resumes_on_demand_without_accumulating_inactive_samples(scheduled_preview):
    preview, clock = scheduled_preview()
    image = np.zeros((2, 2, 3), np.uint8)
    preview.read()
    preview.submit(image, {"frame_index": 0}, captured_at=clock[0])
    clock[0] += 30.095
    assert not preview.wants_frame()
    preview.submit(image, {"frame_index": 1}, captured_at=clock[0])
    assert preview._pending[1]["frame_index"] == 0
    preview.read()
    assert preview.wants_frame()
    preview.submit(image, {"frame_index": 2}, captured_at=clock[0])
    clock[0] += 0.01
    assert not preview.wants_frame()
    preview.submit(image, {"frame_index": 3}, captured_at=clock[0])
    assert preview._pending[1]["frame_index"] == 2
    assert preview.replaced == 1


def test_preview_is_demand_driven_with_exact_metadata_and_original_coordinates(monkeypatch):
    clock = [100.0]
    monkeypatch.setattr(live.time, "monotonic", lambda: clock[0])
    preview = LivePreview(LiveConfig(enabled=True, fps=10, width=160, max_age_s=0.5))
    try:
        image = np.full((200, 320, 3), (10, 100, 200), np.uint8)
        metadata = {"camera_id": "cam-1", "frame_index": 42, "tracks": [{"box": [10, 20, 100, 150]}]}
        preview.submit(image, metadata, captured_at=clock[0])
        assert preview.snapshot()["encoded"] == 0 and preview._pending is None
        assert preview.read() is None
        preview.submit(image, metadata, captured_at=clock[0])
        image[:] = 0
        metadata["tracks"][0]["box"][0] = 999
        wait_for(lambda: preview.encoded == 1)
        packet = preview.read()
        info = unpack_metadata(packet)
        assert info["frame_index"] == 42 and info["tracks"][0]["box"] == [10, 20, 100, 150]
        assert info["width"] == 320 and info["height"] == 200 and not info["retained"]
        assert info["latency_origin"] == "decoder_receipt" and len(info["id"]) == 32
        length = struct.unpack_from("!I", packet)[0]
        decoded = cv2.imdecode(np.frombuffer(packet[4 + length:], np.uint8), cv2.IMREAD_COLOR)
        assert decoded.shape == (100, 160, 3)
        assert np.allclose(decoded.mean(axis=(0, 1)), (10, 100, 200), atol=3)
        assert preview.read() is packet
        clock[0] += 0.6
        assert preview.read() is None
        preview.submit(image, metadata, captured_at=clock[0] - 1)
        assert preview.expired == 1
        clock[0] += 4
        preview.submit(image, metadata, captured_at=clock[0])
        assert not preview.snapshot()["active"] and preview._pending is None
        assert preview.encoded == 1
    finally:
        preview.close()


def test_slow_encoder_replaces_pending_frames_and_never_queues_them(monkeypatch):
    clock, entered, release = [100.0], threading.Event(), threading.Event()
    monkeypatch.setattr(live.time, "monotonic", lambda: clock[0])
    original_encode = cv2.imencode
    calls = []

    def encode(*args):
        calls.append(1)
        if len(calls) == 1:
            entered.set()
            assert release.wait(3)
        return original_encode(*args)

    monkeypatch.setattr(cv2, "imencode", encode)
    preview = LivePreview(LiveConfig(enabled=True, fps=10))
    try:
        preview.read()
        image = np.zeros((16, 16, 3), np.uint8)
        preview.submit(image, {"frame_index": 1}, captured_at=clock[0])
        assert entered.wait(3)
        for index in range(2, 102):
            clock[0] += 0.11
            preview.read()
            preview.submit(image, {"frame_index": index}, captured_at=clock[0])
        assert preview.replaced == 99
        assert preview._pending[1]["frame_index"] == 101
        release.set()
        wait_for(lambda: preview.encoded == 1 and preview.expired == 1)
        assert len(calls) == 2
        assert unpack_metadata(preview.read())["frame_index"] == 101
    finally:
        release.set()
        preview.close()


def test_close_discards_an_inflight_encoding(monkeypatch):
    entered, release = threading.Event(), threading.Event()
    original_encode = cv2.imencode

    def encode(*args):
        entered.set()
        assert release.wait(3)
        return original_encode(*args)

    monkeypatch.setattr(cv2, "imencode", encode)
    preview = LivePreview(LiveConfig(enabled=True))
    preview.read()
    preview.submit(np.zeros((16, 16, 3), np.uint8), {}, captured_at=time.monotonic())
    assert entered.wait(3)
    closer = threading.Thread(target=preview.close)
    closer.start()
    try:
        wait_for(lambda: preview._closed)
        release.set()
        closer.join(3)
        assert not closer.is_alive() and not preview._thread.is_alive()
        assert preview.read() is None and preview._packet is None
    finally:
        release.set()
        closer.join(3)
        preview.close()


@pytest.mark.parametrize("metadata", [{"nan": float("nan")}, {"large": "x" * MAX_METADATA_BYTES}])
def test_invalid_or_oversized_metadata_never_replaces_a_live_packet(metadata):
    preview = LivePreview(LiveConfig(enabled=True))
    try:
        preview.read()
        preview.submit(np.zeros((16, 16, 3), np.uint8), metadata, captured_at=time.monotonic())
        wait_for(lambda: preview.failures == 1)
        assert preview.read() is None
    finally:
        preview.close()


@pytest.mark.parametrize("packet", [
    b"", b"x" * (MAX_PACKET_BYTES + 1), struct.pack("!I", MAX_METADATA_BYTES + 1) + b"xxxx",
    struct.pack("!I", 2) + b"[]\xff\xd8", struct.pack("!I", 2) + b"{}\xff\xd8",
    struct.pack("!I", 10) + b'{"id":"x"}xx',
])
def test_live_envelope_rejects_malformed_or_oversized_packets(packet):
    with pytest.raises(ValueError):
        unpack_metadata(packet)


def test_fanout_coalesces_twenty_viewers_per_camera_without_database(monkeypatch):
    from boxmot_platform.engine.monitoring import live as monitoring_live

    monkeypatch.setattr(monitoring_live.time, "monotonic", lambda: 100.0)
    monkeypatch.setattr(monitoring_live.time, "time", lambda: 1000.0)
    frames = LiveFrames(LiveConfig(enabled=True, fps=5))
    packet, calls, barrier = envelope(), [], threading.Barrier(20)

    def open_frame(url, timeout):
        calls.append((url, timeout))
        return Response(packet)

    frames._opener = SimpleNamespace(open=open_frame)

    def viewer(_index):
        barrier.wait(3)
        return frames.read("cam-1", "http://worker")

    with ThreadPoolExecutor(max_workers=20) as executor:
        results = list(executor.map(viewer, range(20)))
    assert len(calls) == 1 and calls[0] == ("http://worker/live", 1)
    assert all(value is packet for value in results)
    assert frames.read("cam-1", "http://worker", after="fixture") is None
    assert len(calls) == 1


def test_live_fanout_expires_cached_frames_and_keeps_cameras_independent(monkeypatch):
    from boxmot_platform.engine.monitoring import live as monitoring_live

    clock = [1000.0]
    monkeypatch.setattr(monitoring_live.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(monitoring_live.time, "time", lambda: clock[0])
    frames = LiveFrames(LiveConfig(enabled=True, fps=5, max_age_s=1))
    fail = [False]
    calls = []

    def open_frame(url, timeout):
        calls.append(url)
        if fail[0] and "cam-1" in url:
            raise RuntimeError("credentialed upstream details")
        return Response(envelope(camera="cam-1" if "cam-1" in url else "cam-2", captured=clock[0]))

    frames._opener = SimpleNamespace(open=open_frame)
    first = frames.read("cam-1", "http://cam-1")
    fail[0] = True
    clock[0] += 0.3
    assert frames.read("cam-1", "http://cam-1") == first
    clock[0] += 1
    with pytest.raises(ConnectionError, match="Camera live preview is unavailable"):
        frames.read("cam-1", "http://cam-1")
    assert unpack_metadata(frames.read("cam-2", "http://cam-2"))["camera_id"] == "cam-2"
    assert len(calls) == 4


@pytest.mark.parametrize("packet", [
    envelope(camera="different"), envelope(captured=float("nan")), envelope(captured=1006),
    envelope(captured="1000"), b"not an envelope",
])
def test_live_fanout_rejects_wrong_camera_and_invalid_timing(monkeypatch, packet):
    from boxmot_platform.engine.monitoring import live as monitoring_live

    monkeypatch.setattr(monitoring_live.time, "time", lambda: 1000.0)
    frames = LiveFrames(LiveConfig(enabled=True))
    frames._opener = SimpleNamespace(open=lambda *_args, **_kwargs: Response(packet))
    with pytest.raises(ConnectionError, match="Camera live preview is unavailable"):
        frames.read("cam-1", "http://worker")


def test_live_fanout_204_clears_previous_packet_and_camera_cache_is_bounded(monkeypatch):
    from boxmot_platform.engine.monitoring import live as monitoring_live

    clock = [1000.0]
    monkeypatch.setattr(monitoring_live.time, "time", lambda: clock[0])
    monkeypatch.setattr(monitoring_live.time, "monotonic", lambda: clock[0])
    frames = LiveFrames(LiveConfig(enabled=True))
    frames._opener = SimpleNamespace(open=lambda *_args, **_kwargs: Response(envelope()))
    assert frames.read("cam-1", "http://worker")
    clock[0] += 0.3
    frames._opener = SimpleNamespace(open=lambda *_args, **_kwargs: Response(b"", status=204))
    assert frames.read("cam-1", "http://worker") is None
    assert frames._cameras["cam-1"].packet is None
    for index in range(2, 65):
        assert frames.read(f"cam-{index}", "http://worker") is None
    with pytest.raises(ValueError, match="capacity"):
        frames.read("cam-65", "http://worker")
