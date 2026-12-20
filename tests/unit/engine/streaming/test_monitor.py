"""Gateway input boundaries and archive access without camera workers."""

import json
import threading
from contextlib import ExitStack
from urllib.error import HTTPError
from urllib.request import urlopen

import pytest
from boxmot_platform.engine.monitoring.server import MonitorGateway, create_server

from boxmot.utils.config import ConfigurationError


class Reader:
    """Small injected store so gateway boundary tests need no database."""

    def __init__(self, unavailable=()):
        self.unavailable = unavailable
        self.closed = False

    def read(self, camera, path):
        if camera in self.unavailable:
            raise ConfigurationError("postgresql://secret@private-database")
        if path == "/viewer/status":
            return {"frames": 1, "fps": 1}
        if path.startswith("/viewer/frame"):
            return {"frame": {"camera_id": camera, "id": "retained-frame"}}
        return {"observations": [{"seen": 100, "camera_id": camera}]}

    def close(self):
        self.closed = True


@pytest.mark.parametrize(
    "endpoint", ["https://camera", "http://user:pass@camera", "http://camera/path", "file:///etc/passwd"]
)
def test_gateway_rejects_origins_with_paths_or_credentials(endpoint):
    with pytest.raises(ValueError):
        MonitorGateway({"north": endpoint})


def test_partial_camera_failure_is_explicit_and_never_exposes_url():
    reader = Reader()
    gateway = MonitorGateway({"north": "http://north:8080", "south": "http://south:8080"}, reader=reader)

    def fetch(camera, route, query=""):
        if camera == "south":
            raise RuntimeError("credentialed upstream details")
        assert route == "healthz" and not query
        return {"ready": True, "initialized": True, "connected": True, "preview": {"dropped": 2}}

    gateway.fetch = fetch
    try:
        status = gateway.read("/api/cameras")
        assert [camera["status"] for camera in status["cameras"]] == ["live", "offline"]
        assert status["cameras"][0]["archive"]["dropped"] == 2
        assert status["cameras"][1]["archive"] == {"frames": 1, "fps": 1}
        assert gateway.read("/api/cameras/south/frame") == {"frame": {"camera_id": "south", "id": "retained-frame"}}
        results = gateway.read("/api/search?q=blue")
        assert results["unavailable"] == []
        assert {row["camera_id"] for row in results["observations"]} == {"north", "south"}
        assert "credentialed" not in str(status)
    finally:
        gateway.close()
    assert reader.closed


@pytest.mark.parametrize(
    "path",
    [
        "/api/search?camera=unknown",
        "/api/search?url=http://elsewhere",
        "/api/search?q=x&q=y",
        "/api/cameras/north/../../healthz",
        "/api/cameras/unconfigured/frame",
    ],
)
def test_gateway_rejects_unconfigured_routes(path):
    gateway = MonitorGateway({"north": "http://north:8080"}, reader=Reader())
    try:
        with pytest.raises(ValueError):
            gateway.read(path)
    finally:
        gateway.close()


def test_gateway_never_uses_worker_archive_routes():
    gateway = MonitorGateway({"north": "http://north:8080"}, reader=Reader())
    try:
        with pytest.raises(ValueError, match="Unknown camera or route"):
            gateway.fetch("north", "viewer/frame")
    finally:
        gateway.close()


@pytest.mark.parametrize("path", ["/api/cameras", "/api/search?q=blue", "/api/cameras/north/frame"])
def test_database_outage_is_sanitized_as_503(path, tmp_path):
    with ExitStack() as resources:
        gateway = MonitorGateway({"north": "http://north:8080"}, reader=Reader(unavailable={"north"}))
        resources.callback(gateway.close)
        gateway.fetch = lambda *_args: {"ready": True, "initialized": True, "connected": True}
        server = create_server(gateway, "127.0.0.1", 0, tmp_path)
        resources.callback(server.server_close)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        resources.callback(server.shutdown)
        with pytest.raises(HTTPError) as raised:
            urlopen(f"http://127.0.0.1:{server.server_port}{path}", timeout=5)
        assert raised.value.code == 503
        assert json.loads(raised.value.read()) == {"error": "Observation storage unavailable"}


def test_partial_archive_failure_does_not_hide_other_camera_results():
    gateway = MonitorGateway(
        {"north": "http://north:8080", "south": "http://south:8080"}, reader=Reader(unavailable={"south"})
    )
    try:
        result = gateway.read("/api/search?q=blue")
        assert result["unavailable"] == ["south"]
        assert result["observations"] == [{"seen": 100, "camera_id": "north"}]
    finally:
        gateway.close()
