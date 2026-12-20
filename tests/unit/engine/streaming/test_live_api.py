"""Exercise the complete worker-to-viewer live path without any database reads."""

import json
import threading
import time
from contextlib import ExitStack
from types import SimpleNamespace
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import numpy as np
import pytest
from boxmot_platform.engine.config.live import LiveConfig
from boxmot_platform.engine.monitoring.server import MonitorGateway, create_server
from boxmot_platform.engine.streaming.health import HealthServer, StreamHealth
from boxmot_platform.engine.streaming.live import LivePreview, unpack_metadata


class NoEvidence:
    def read(self, *_args):
        raise AssertionError("Live preview must not read PostgreSQL evidence.")

    def close(self):
        pass


@pytest.fixture
def live_server(tmp_path):
    with ExitStack() as cleanup:
        config = LiveConfig(enabled=True, fps=15, width=320, max_age_s=1)
        preview = LivePreview(config)
        cleanup.callback(preview.close)
        state = StreamHealth()
        state.live_preview = preview
        worker = HealthServer(state, 0)
        cleanup.callback(worker.close)
        gateway = MonitorGateway(
            {"north": f"http://127.0.0.1:{worker.server.server_port}"}, live=config, reader=NoEvidence(),
        )
        cleanup.callback(gateway.close)
        server = create_server(gateway, "127.0.0.1", 0, tmp_path)
        cleanup.callback(server.server_close)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        cleanup.callback(server.shutdown)
        yield f"http://127.0.0.1:{server.server_port}", preview, state, gateway


def test_exact_live_packet_crosses_worker_and_gateway_without_evidence(live_server):
    origin, preview, state, gateway = live_server
    with urlopen(origin + "/api/cameras/north/live") as response:
        assert response.status == 204
    preview.submit(np.zeros((180, 320, 3), dtype=np.uint8), {
        "camera_id": "north", "captured_at_unix_s": time.time(),
        "session_id": "session-a", "frame_index": 42, "tracks": [{"track_id": 9}],
    }, captured_at=time.monotonic())
    deadline = time.monotonic() + 2
    packet = b""
    while time.monotonic() < deadline:
        with urlopen(origin + "/api/cameras/north/live") as response:
            packet = response.read()
            assert response.headers["Cache-Control"] == "no-store"
            assert "blob:" in response.headers["Content-Security-Policy"]
        if packet:
            break
        time.sleep(0.02)
    metadata = unpack_metadata(packet)
    assert metadata["frame_index"] == 42 and metadata["tracks"] == [{"track_id": 9}]
    assert metadata["retained"] is False
    with urlopen(origin + "/api/cameras/north/live?after=" + metadata["id"]) as response:
        assert response.status == 204
    state.ownership_lost = threading.Event()
    state.ownership_lost.set()
    with urlopen(gateway.cameras["north"] + "/live") as response:
        assert response.status == 204


def test_live_packet_receives_confirmed_global_identity_without_changing_pixels(live_server):
    origin, preview, _, gateway = live_server
    requests = []

    def assignments(camera, session, generation, tracks):
        requests.append((camera, session, generation, tracks))
        return {"calibration": {
            "group_id": "floor", "calibration_version": "version-one", "calibration_epoch": 9,
        }, "assignments": {9: {
            "camera_id": "north", "session_id": "session-a", "generation": 3, "track_id": 9,
            "global_id": "global-one", "group_id": "floor", "calibration_version": "version-one",
            "calibration_epoch": 9, "confirmed_timestamp_s": 10.0, "last_timestamp_s": 20.0,
        }}}

    gateway._live_associations._reader = SimpleNamespace(live_assignments=assignments)
    with urlopen(origin + "/api/cameras/north/live") as response:
        assert response.status == 204
    preview.submit(np.zeros((180, 320, 3), dtype=np.uint8), {
        "camera_id": "north", "captured_at_unix_s": time.time(),
        "session_id": "session-a", "generation": 3, "timestamp_s": 200.0, "tracks": [{"track_id": 9}],
    }, captured_at=time.monotonic())
    deadline = time.monotonic() + 2
    match = None
    while time.monotonic() < deadline:
        with urlopen(origin + "/api/cameras/north/live") as response:
            value = response.read()
        if value:
            match = unpack_metadata(value)["tracks"][0].get("association")
        if match is not None:
            break
        time.sleep(0.02)
    assert match["global_id"] == "global-one"
    assert match["last_timestamp_s"] == 20.0
    assert match["live_identity_confirmed"] is True
    assert requests == [("north", "session-a", 3, [9])]


@pytest.mark.parametrize("path,code", [
    ("/api/cameras/unknown/live", 404), ("/api/cameras/north/live?url=http://secret", 400),
    ("/api/cameras/north/live?after=x&after=y", 400),
])
def test_live_route_scope_and_query_validation(live_server, path, code):
    with pytest.raises(HTTPError) as error:
        urlopen(live_server[0] + path)
    assert error.value.code == code


def test_whep_http_signaling_never_passes_relay_credentials(live_server):
    origin, _, _, gateway = live_server
    calls = []

    class Proxy:
        def create(self, camera, offer):
            calls.append((camera, offer))
            return b"v=0\r\nanswer", "/api/cameras/north/whep/" + "a" * 32

        def delete(self, camera, identity):
            calls.append((camera, identity))

        def close(self):
            pass

    gateway._media = Proxy()
    request = Request(origin + "/api/cameras/north/whep", b"v=0\r\noffer", {
        "Content-Type": "application/sdp", "Origin": origin,
    })
    with urlopen(request) as response:
        assert response.status == 201 and response.read() == b"v=0\r\nanswer"
        location = response.headers["Location"]
        assert location.startswith("/api/cameras/north/whep/")
    with urlopen(Request(origin + location, method="DELETE")) as response:
        assert response.status == 204
    assert calls == [("north", b"v=0\r\noffer"), ("north", "a" * 32)]
    request.add_header("Origin", "https://unrelated.example")
    with pytest.raises(HTTPError) as error:
        urlopen(request)
    assert error.value.code == 403
    assert "secret" not in json.loads(error.value.read())["error"]


def test_grid_discovery_does_not_wait_for_health_and_reuses_pending_jobs():
    gateway = MonitorGateway(
        {"north": "http://north:8080", "south": "http://south:8080"},
        live=LiveConfig(enabled=True), reader=NoEvidence(),
    )
    release = threading.Event()
    entered = threading.Event()
    calls = []

    def status(camera):
        calls.append(camera)
        if camera == "north":
            entered.set()
            assert release.wait(5)
        return {"id": camera, "status": "live", "health": {"frames": 10}, "archive": None}

    gateway._status = status
    try:
        cameras = gateway.read("/api/cameras")["cameras"]
        assert [camera["id"] for camera in cameras] == ["north", "south"]
        assert cameras[0]["status"] == "connecting"
        assert entered.wait(1)
        for _ in range(10):
            gateway.read("/api/cameras")
        assert calls.count("north") == 1
        assert calls.count("south") <= 1
    finally:
        release.set()
        gateway.close()


def test_worker_live_policy_controls_per_camera_sampling_and_archive_fallback():
    gateway = MonitorGateway(
        {"north": "http://north:8080"}, live=LiveConfig(enabled=True), reader=NoEvidence(),
    )
    health = {"ready": True, "initialized": True, "connected": True, "live_preview": None}
    gateway.fetch = lambda *_args: health
    try:
        assert gateway._status("north")["live"]["enabled"] is False
        with pytest.raises(KeyError, match="disabled"):
            gateway.live_frame("/api/cameras/north/live")
        health["live_preview"] = {"enabled": True, "fps": 10, "width": 960, "max_age_s": 0.5}
        assert gateway._status("north")["live"] == health["live_preview"]
        observed = []

        def read(camera, origin, after, *, policy):
            observed.append(policy)

        gateway._live_frames.read = read
        gateway.live_frame("/api/cameras/north/live")
        assert observed == [LiveConfig(enabled=True, fps=10, width=960, max_age_s=0.5)]
    finally:
        gateway.close()
