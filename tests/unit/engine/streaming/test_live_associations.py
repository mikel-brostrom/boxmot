"""Live-only identities are fresh, exact-key, bounded and independent of video."""

from __future__ import annotations

import copy
import json
import struct
import threading
import time
from concurrent.futures import Future, ThreadPoolExecutor
from types import SimpleNamespace

import pytest
from boxmot_platform.engine.monitoring import live_associations
from boxmot_platform.engine.monitoring.live_associations import LiveAssociations
from boxmot_platform.engine.streaming.live import unpack_metadata


def packet(**changes) -> bytes:
    metadata = {
        "id": "frame-1",
        "camera_id": "north",
        "session_id": "session-a",
        "generation": 3,
        "timestamp_s": 20.5,
        "captured_at_unix_s": 1000,
        "tracks": [{"track_id": 42, "geometry": [1, 2, 3, 4]}],
        **changes,
    }
    raw = json.dumps(metadata).encode()
    return struct.pack("!I", len(raw)) + raw + b"\xff\xd8jpeg-pixels"


def assignment(**changes) -> dict:
    return {
        "camera_id": "north",
        "session_id": "session-a",
        "generation": 3,
        "track_id": 42,
        "global_id": "global-one",
        "group_id": "floor",
        "calibration_version": "version-one",
        "calibration_epoch": 9,
        "confirmed_timestamp_s": 10.0,
        "last_timestamp_s": 20.0,
        "live_valid_until_timestamp_s": 21.0,
        "_live_expires_at": 1002,
        **changes,
    }


class ImmediateExecutor:
    """Complete refreshes deterministically without changing cache scheduling."""

    def __init__(self):
        self.calls = 0

    def submit(self, function, *args):
        self.calls += 1
        future = Future()
        try:
            future.set_result(function(*args))
        except Exception as error:
            future.set_exception(error)
        return future


@pytest.fixture
def cache(monkeypatch):
    clock = SimpleNamespace(monotonic_value=0, wall_value=1000)
    monkeypatch.setattr(
        live_associations,
        "time",
        SimpleNamespace(
            monotonic=lambda: clock.monotonic_value,
            time=lambda: clock.wall_value,
        ),
    )
    values = {42: assignment()}
    reader = SimpleNamespace(live_assignments=lambda *_: copy.deepcopy(values))
    executor = ImmediateExecutor()
    return LiveAssociations(reader, executor), values, executor, clock


def enrich(cache, value=None, *, cameras=None):
    service = cache[0]
    return service.enrich("north", packet() if value is None else value, cameras=cameras or ["north", "south"])


def test_live_lead_preserves_durable_interval_and_image_bytes_with_shared_cache(cache):
    source = packet()
    assert enrich(cache, source) == source
    result = enrich(cache, source)
    metadata = unpack_metadata(result)
    match = metadata["tracks"][0]["association"]
    assert match["global_id"] == "global-one"
    assert match["last_timestamp_s"] == 20
    assert match["live_valid_until_timestamp_s"] == 21
    assert "_live_expires_at" not in match
    assert result.endswith(b"\xff\xd8jpeg-pixels")
    for timestamp in (20.6, 20.7, 20.8):
        assert "association" in unpack_metadata(enrich(cache, packet(timestamp_s=timestamp)))["tracks"][0]
    assert cache[2].calls == 1


@pytest.mark.parametrize(
    "changes",
    [
        {"timestamp_s": 21.01},
        {"timestamp_s": 9.99},
        {"session_id": "reconnected"},
        {"generation": 4},
        {"tracks": [{"track_id": 43}]},
        {"camera_id": "south"},
        {"captured_at_unix_s": 997},
        {"captured_at_unix_s": 1001},
    ],
)
def test_only_confirmed_fresh_exact_local_identity_receives_live_extension(cache, changes):
    enrich(cache)
    enrich(cache)
    result = enrich(cache, packet(**changes))
    assert all("association" not in track for track in unpack_metadata(result)["tracks"])


def test_cache_honors_absolute_expiry_and_discards_previous_epoch_on_refresh(cache):
    enrich(cache)
    enrich(cache)
    cache[3].wall_value = 1002.1
    assert "association" not in unpack_metadata(enrich(cache, packet(captured_at_unix_s=1002.1)))["tracks"][0]
    cache[3].wall_value = 1000
    cache[3].monotonic_value = 0.21
    cache[1].clear()
    enrich(cache)
    assert "association" not in unpack_metadata(enrich(cache))["tracks"][0]
    assert cache[2].calls == 2


def test_refresh_starts_before_expiry_between_video_sampling_intervals(cache):
    enrich(cache)
    enrich(cache)
    for now in (0.062, 0.128, 0.195, 0.262):
        cache[3].monotonic_value = now
        assert "association" in unpack_metadata(enrich(cache))["tracks"][0]
    assert cache[2].calls == 2


def test_scope_changes_and_untrusted_worker_associations_do_not_leak_cached_ids(cache):
    enrich(cache)
    enrich(cache)
    assert "association" not in unpack_metadata(enrich(cache, cameras=["north"]))["tracks"][0]
    forged = packet(generation=4, tracks=[{"track_id": 42, "association": assignment(global_id="forged")}])
    assert "association" not in unpack_metadata(enrich(cache, forged))["tracks"][0]


def test_stalled_or_failed_lookup_does_not_block_live_video(monkeypatch):
    release, entered = threading.Event(), threading.Event()

    def read(*_):
        entered.set()
        assert release.wait(5)
        raise ConnectionError("Database offline")

    monkeypatch.setattr(live_associations, "time", SimpleNamespace(monotonic=time.monotonic, time=lambda: 1000))
    with ThreadPoolExecutor(max_workers=1) as executor:
        service = LiveAssociations(SimpleNamespace(live_assignments=read), executor)
        source = packet()
        try:
            started = time.monotonic()
            assert service.enrich("north", source, cameras=["north"]) == source
            assert time.monotonic() - started < 0.2
            assert entered.wait(1)
            for _ in range(10):
                assert service.enrich("north", source, cameras=["north"]) == source
        finally:
            release.set()


def test_replacing_registered_cameras_prunes_cache_and_cancels_pending_refreshes(cache):
    service = cache[0]
    old_cameras = [f"camera-{index}" for index in range(64)]
    pending = []

    def submit(*_):
        future = Future()
        pending.append(future)
        return future

    service._executor = SimpleNamespace(submit=submit)
    for camera in old_cameras:
        service.enrich(camera, packet(camera_id=camera), cameras=old_cameras)
    assert len(service._cameras) == 64
    service._executor = cache[2]
    service.enrich("north", packet(), cameras=["north"])
    result = service.enrich("north", packet(), cameras=["north"])
    assert all(future.cancelled() for future in pending)
    assert list(service._cameras) == ["north"]
    assert unpack_metadata(result)["tracks"][0]["association"]["global_id"] == "global-one"
