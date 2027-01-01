"""Live polls keep their cadence despite timing skew and shared fan-out limits."""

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


@pytest.mark.parametrize("elapsed", [0, 0.18, 0.199])
def test_early_polls_receive_each_refresh_without_halving_five_fps(fanout, elapsed):
    frames, clock, calls = fanout
    previous = unpack_metadata(frames.read("cam-1", "http://cam-1"))["id"]
    for _ in range(25):
        clock.now += elapsed
        packet = frames.read("cam-1", "http://cam-1", after=previous)
        assert packet is not None
        current = unpack_metadata(packet)["id"]
        assert current != previous
        previous = current
    assert len(calls) == 26
    assert clock.waits == pytest.approx([0.2 - elapsed] * 25)
    assert [right[1] - left[1] for left, right in zip(calls, calls[1:])] == pytest.approx([0.2] * 25)


@pytest.mark.parametrize("elapsed,after", [(0, ""), (0.1, "older"), (0.199, ""), (0.199, "older")])
def test_new_viewers_and_viewers_without_current_frame_do_not_wait(fanout, elapsed, after):
    frames, clock, calls = fanout
    initial = frames.read("cam-1", "http://cam-1")
    clock.now += elapsed
    result = frames.read("cam-1", "http://cam-1", after=after)
    assert result == initial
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


def test_concurrent_waiting_viewers_share_one_upstream_refresh(fanout):
    frames, clock, calls = fanout
    frames.read("cam-1", "http://cam-1")
    clock.now += 0.199
    barrier = threading.Barrier(20)
    sleeping = threading.Barrier(20)
    due = calls[-1][1] + 0.2

    def wait(duration):
        clock.waits.append(duration)
        sleeping.wait(3)
        clock.now = due

    clock.sleep = wait

    def read(_index):
        barrier.wait(3)
        return frames.read("cam-1", "http://cam-1", after="1")

    with ThreadPoolExecutor(max_workers=20) as executor:
        packets = list(executor.map(read, range(20)))
    assert len(calls) == 2
    assert clock.waits == pytest.approx([0.001] * 20)
    assert all(packet is packets[0] for packet in packets)
    assert unpack_metadata(packets[0])["id"] == "2"


def test_skewed_viewer_cadences_share_refreshes_without_halving_fps(fanout):
    frames, clock, calls = fanout
    previous = unpack_metadata(frames.read("cam-1", "http://cam-1"))["id"]
    received = [[], []]
    for step in range(25):
        # Alternate which viewer approaches the next refresh first. The other
        # viewer joins 80 ms later and consumes that same immutable packet.
        first = step % 2
        clock.now = calls[-1][1] + 0.18
        packet = frames.read("cam-1", "http://cam-1", after=previous)
        current = unpack_metadata(packet)["id"]
        received[first].append(current)
        clock.now += 0.08
        shared = frames.read("cam-1", "http://cam-1", after=previous)
        assert shared is packet
        received[1 - first].append(unpack_metadata(shared)["id"])
        previous = current
    assert received[0] == received[1]
    assert len(set(received[0])) == 25
    assert len(calls) == 26
    assert clock.waits == pytest.approx([0.02] * 25)
    assert [right[1] - left[1] for left, right in zip(calls, calls[1:])] == pytest.approx([0.2] * 25)


def test_waiting_viewer_does_not_block_a_new_viewer_of_the_same_camera(fanout):
    frames, clock, calls = fanout
    original = frames.read("cam-1", "http://cam-1")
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
            newcomer = executor.submit(frames.read, "cam-1", "http://cam-1")
            assert newcomer.result(timeout=1) is original
            assert not waiting.done()
        finally:
            release.set()
        assert unpack_metadata(waiting.result(timeout=1))["id"] == "2"
    assert len(calls) == 2
    assert clock.waits == pytest.approx([0.2])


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
def test_wait_budget_is_bounded_by_250ms_and_sample_interval(fanout, fps):
    frames, clock, calls = fanout
    policy = LiveConfig(enabled=True, fps=fps)
    frames.read("cam-1", "http://cam-1", policy=policy)
    limit = min(0.25, 1 / fps)
    clock.now += 1 / fps - limit * 0.9
    assert frames.read("cam-1", "http://cam-1", after="1", policy=policy) is not None
    assert len(calls) == 2
    assert len(clock.waits) == 1
    assert 0 < clock.waits[0] <= limit


@pytest.mark.parametrize("remaining", [0.251, 1, 10])
def test_slow_sampling_does_not_wait_when_refresh_exceeds_250ms(fanout, remaining):
    frames, clock, calls = fanout
    policy = LiveConfig(enabled=True, fps=0.1)
    frames.read("cam-1", "http://cam-1", policy=policy)
    clock.now += 10 - remaining
    assert frames.read("cam-1", "http://cam-1", after="1", policy=policy) is None
    assert len(calls) == 1
    assert clock.waits == []
