"""Live identities survive motion gaps while active calibration proofs expire."""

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
    values = {
        "calibration": {"group_id": "floor", "calibration_version": "version-one", "calibration_epoch": 9},
        "assignments": {42: assignment()},
    }

    def read(_camera, _session, _generation, tracks):
        snapshot = copy.deepcopy(values)
        snapshot["assignments"] = {key: value for key, value in snapshot["assignments"].items() if key in tracks}
        return snapshot

    reader = SimpleNamespace(live_assignments=read)
    executor = ImmediateExecutor()
    return LiveAssociations(reader, executor), values, executor, clock


def enrich(cache, value=None, *, cameras=None):
    service = cache[0]
    return service.enrich("north", packet() if value is None else value, cameras=cameras or ["north", "south"])


def test_live_identity_preserves_durable_interval_and_image_bytes_with_shared_cache(cache):
    source = packet()
    assert enrich(cache, source) == source
    result = enrich(cache, source)
    metadata = unpack_metadata(result)
    match = metadata["tracks"][0]["association"]
    assert match["global_id"] == "global-one"
    assert match["last_timestamp_s"] == 20
    assert match["live_identity_confirmed"] is True
    assert "live_identity_confirmed" not in cache[1]["assignments"][42]
    assert result.endswith(b"\xff\xd8jpeg-pixels")
    # The same local track retains its identity well beyond the last projected
    # motion observation, including when it leaves the overlap region.
    for timestamp in (20.6, 21.1, 200):
        assert "association" in unpack_metadata(enrich(cache, packet(timestamp_s=timestamp)))["tracks"][0]
    assert cache[2].calls == 1


@pytest.mark.parametrize(
    "changes",
    [
        {"timestamp_s": 9.99},
        {"session_id": "reconnected"},
        {"generation": 4},
        {"tracks": [{"track_id": 43}]},
        {"camera_id": "south"},
        {"captured_at_unix_s": 997},
        {"captured_at_unix_s": 1001},
    ],
)
def test_only_confirmed_fresh_exact_local_identity_receives_live_proof(cache, changes):
    enrich(cache)
    enrich(cache)
    result = enrich(cache, packet(**changes))
    assert all("association" not in track for track in unpack_metadata(result)["tracks"])


@pytest.mark.parametrize("invalidation", ["inactive", "epoch", "assignment"])
def test_authoritative_invalidation_discards_cached_identity_immediately(cache, invalidation):
    enrich(cache)
    enrich(cache)
    if invalidation == "inactive":
        cache[1]["calibration"] = None
    elif invalidation == "epoch":
        cache[1]["calibration"]["calibration_epoch"] += 1
    else:
        cache[1]["assignments"].clear()
    cache[3].monotonic_value = 0.21
    assert "association" in unpack_metadata(enrich(cache))["tracks"][0]
    assert "association" not in unpack_metadata(enrich(cache))["tracks"][0]
    assert cache[2].calls == 2


def test_refresh_has_no_flicker_between_normal_video_samples(cache):
    enrich(cache)
    enrich(cache)
    for now in (0.062, 0.128, 0.195, 0.262, 0.325, 0.39):
        cache[3].monotonic_value = now
        assert "association" in unpack_metadata(enrich(cache))["tracks"][0]
    assert cache[2].calls == 2


@pytest.mark.parametrize("failure", ["pending", "error"])
def test_refresh_delays_preserve_identity_for_bounded_validation_lease(cache, failure):
    enrich(cache)
    enrich(cache)
    pending = Future()
    if failure == "error":
        pending.set_exception(ConnectionError("Database offline"))
    cache[0]._executor = SimpleNamespace(submit=lambda *_: pending)
    for now in (0.21, 0.27, 0.6, 1.99):
        cache[3].monotonic_value = now
        assert "association" in unpack_metadata(enrich(cache))["tracks"][0]
    cache[3].monotonic_value = 2.01
    assert "association" not in unpack_metadata(enrich(cache))["tracks"][0]


def test_slow_query_cannot_extend_proof_lease_by_its_completion_time(cache):
    source = packet()
    enrich(cache)
    # The initial query started at zero. Consume its completed result only
    # after the two-second proof has expired; never relabel from stale proof.
    cache[3].monotonic_value = 2.1
    assert enrich(cache, source) == source


def test_old_pending_result_does_not_restore_identity_after_session_change(cache):
    enrich(cache)
    # The pending result belongs to session-a, not the current reconnect.
    changed = packet(session_id="session-b")
    assert "association" not in unpack_metadata(enrich(cache, changed))["tracks"][0]
    assert "association" not in unpack_metadata(enrich(cache, changed))["tracks"][0]


def test_query_empty_for_other_visible_track_preserves_recent_unqueried_identity(cache):
    enrich(cache)
    enrich(cache)
    cache[3].monotonic_value = 0.21
    fragmented = packet(tracks=[{"track_id": 43}])
    enrich(cache, fragmented)
    result = enrich(cache, fragmented)
    assert "association" not in unpack_metadata(result)["tracks"][0]
    assert "association" in unpack_metadata(enrich(cache))["tracks"][0]


def test_conflicting_visible_aliases_remain_local_but_sequential_alias_is_valid(cache):
    cache[1]["assignments"][43] = assignment(track_id=43)
    source = packet(tracks=[{"track_id": 42}, {"track_id": 43}])
    enrich(cache, source)
    result = enrich(cache, source)
    assert all("association" not in track for track in unpack_metadata(result)["tracks"])
    result = enrich(cache, packet(tracks=[{"track_id": 43}]))
    assert unpack_metadata(result)["tracks"][0]["association"]["global_id"] == "global-one"


def test_visible_ids_bound_queries_and_cached_aliases(cache):
    cache[1]["assignments"] = {track: assignment(track_id=track, global_id=str(track)) for track in range(600)}
    source = packet(tracks=[{"track_id": track} for track in range(300)])
    enrich(cache, source)
    result = unpack_metadata(enrich(cache, source))
    assert sum("association" in track for track in result["tracks"]) == 256
    cache[3].monotonic_value = 0.21
    source = packet(tracks=[{"track_id": track} for track in range(300, 600)])
    enrich(cache, source)
    result = unpack_metadata(enrich(cache, source))
    assert sum("association" in track for track in result["tracks"]) == 256
    assert len(cache[0]._cameras["north"].rows) == 256
    assert min(cache[0]._cameras["north"].rows) == 300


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
