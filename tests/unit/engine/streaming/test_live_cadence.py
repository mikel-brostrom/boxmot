"""Near-boundary live polls keep their cadence without bypassing fan-out limits."""

import io
import json
import struct
import threading
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pytest
from boxmot_platform.engine.config.live import LiveConfig
from boxmot_platform.engine.monitoring import live
from boxmot_platform.engine.streaming.live import unpack_metadata


class Clock:
    """Advance only through explicit test steps and requested bounded waits."""

    def __init__(self) -> None:
        self.now = 1000.0
        self.waits: list[float] = []

    def monotonic(self) -> float:
        return self.now

    def time(self) -> float:
        return self.now

    def sleep(self, duration: float) -> None:
        self.waits.append(duration)
        self.now += duration


class Response(io.BytesIO):
    """Expose the subset of an upstream response used by the fan-out cache."""

    status = 200


@pytest.fixture
def fanout(monkeypatch):
    """Provide independent fake clocks and fresh worker packets on each fetch."""
    clock = Clock()
    monkeypatch.setattr(live, "time", clock)
    frames = live.LiveFrames(LiveConfig(enabled=True, fps=5))
    calls = []

    def fetch(url: str, timeout: float) -> Response:
        camera = url.split("/")[2]
        calls.append((camera, clock.now))
        metadata = json.dumps({
            "camera_id": camera, "id": str(len(calls)), "captured_at_unix_s": clock.now,
        }).encode()
        return Response(struct.pack("!I", len(metadata)) + metadata + b"\xff\xd8image\xff\xd9")

    frames._opener = SimpleNamespace(open=fetch)
    return frames, clock, calls


def test_199ms_polls_receive_each_refresh_without_halving_five_fps(fanout):
    frames, clock, calls = fanout
    previous = unpack_metadata(frames.read("cam-1", "http://cam-1"))["id"]
    for _ in range(25):
        clock.now += 0.199
        packet = frames.read("cam-1", "http://cam-1", after=previous)
        assert packet is not None
        current = unpack_metadata(packet)["id"]
        assert current != previous
        previous = current
    assert len(calls) == 26
    assert clock.waits == pytest.approx([0.001] * 25)
    assert [right[1] - left[1] for left, right in zip(calls, calls[1:])] == pytest.approx([0.2] * 25)


@pytest.mark.parametrize("elapsed,after", [(0.1, "1"), (0.199, ""), (0.199, "older")])
def test_only_current_viewers_just_before_refresh_wait(fanout, elapsed, after):
    frames, clock, calls = fanout
    initial = frames.read("cam-1", "http://cam-1")
    clock.now += elapsed
    result = frames.read("cam-1", "http://cam-1", after=after)
    assert result == (None if after == "1" else initial)
    assert len(calls) == 1
    assert clock.waits == []


def test_missing_packet_does_not_wait_on_a_previous_identity(fanout):
    frames, clock, calls = fanout
    frames.read("cam-1", "http://cam-1")
    response = Response(b"")
    response.status = 204
    frames._opener = SimpleNamespace(open=lambda *_args, **_kwargs: response)
    clock.now += 0.2
    assert frames.read("cam-1", "http://cam-1", after="1") is None
    clock.now += 0.199
    assert frames.read("cam-1", "http://cam-1", after="1") is None
    assert clock.waits == []
    assert len(calls) == 1


def test_nonadvancing_wait_returns_without_retrying_or_fetching_early(fanout):
    frames, clock, calls = fanout
    frames.read("cam-1", "http://cam-1")
    clock.now += 0.199
    clock.sleep = clock.waits.append
    assert frames.read("cam-1", "http://cam-1", after="1") is None
    assert clock.waits == pytest.approx([0.001])
    assert len(calls) == 1


def test_concurrent_near_boundary_viewers_share_one_wait_and_refresh(fanout):
    frames, clock, calls = fanout
    frames.read("cam-1", "http://cam-1")
    clock.now += 0.199
    barrier = threading.Barrier(20)

    def read(_index):
        barrier.wait(3)
        return frames.read("cam-1", "http://cam-1", after="1")

    with ThreadPoolExecutor(max_workers=20) as executor:
        packets = list(executor.map(read, range(20)))
    assert len(calls) == 2
    assert clock.waits == pytest.approx([0.001])
    assert all(packet is packets[0] for packet in packets)
    assert unpack_metadata(packets[0])["id"] == "2"


def test_waiting_camera_does_not_hold_global_fanout_lock(fanout):
    frames, clock, calls = fanout
    frames.read("cam-1", "http://cam-1")
    clock.now += 0.199
    entered, release = threading.Event(), threading.Event()
    advance = clock.sleep

    def wait(duration):
        entered.set()
        assert release.wait(3)
        advance(duration)

    clock.sleep = wait
    with ThreadPoolExecutor(max_workers=2) as executor:
        waiting = executor.submit(frames.read, "cam-1", "http://cam-1", "1")
        try:
            assert entered.wait(3)
            independent = executor.submit(frames.read, "cam-2", "http://cam-2")
            assert unpack_metadata(independent.result(timeout=1))["camera_id"] == "cam-2"
            assert not waiting.done()
        finally:
            release.set()
        assert unpack_metadata(waiting.result(timeout=1))["camera_id"] == "cam-1"
    assert len(calls) == 3


@pytest.mark.parametrize("fps", [0.1, 5, 15])
def test_wait_budget_is_bounded_by_ten_ms_and_tenth_of_interval(fanout, fps):
    frames, clock, calls = fanout
    policy = LiveConfig(enabled=True, fps=fps)
    frames.read("cam-1", "http://cam-1", policy=policy)
    limit = min(0.01, 0.1 / fps)
    clock.now += 1 / fps - limit * 0.9
    assert frames.read("cam-1", "http://cam-1", after="1", policy=policy) is not None
    assert len(calls) == 2
    assert len(clock.waits) == 1
    assert 0 < clock.waits[0] <= limit
