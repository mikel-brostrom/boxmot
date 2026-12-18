"""Open calibration APIs, bounded writes and retained-camera capture contracts."""

import json
import threading
from contextlib import ExitStack
from http.client import HTTPConnection

import pytest
from boxmot_platform.engine.calibration.site_store import CalibrationConflict
from boxmot_platform.engine.config.monitor import CalibrationConfig
from boxmot_platform.engine.monitoring.server import MonitorGateway, create_server

from boxmot.utils.config import ConfigurationError


class Reader:
    """Provide one archived source image with distinct encoded dimensions."""

    def read(self, camera, path):
        if path.endswith("id=expired"):
            return {"frame": None}
        return {"frame": {"id": "frame-1", "width": 1920, "height": 1080, "image": "data:image/jpeg;base64,fixture"}}

    def close(self):
        pass


class Store:
    """Observe whether requests reached the persistence boundary."""

    def __init__(self):
        self.calls = []
        self.error = None

    def request(self, method, path, payload):
        self.calls.append((method, path, payload))
        if self.error:
            raise self.error
        return {"groups": []}

    def close(self):
        pass


@pytest.fixture
def api(tmp_path):
    """Run the real HTTP handler with injected storage only."""
    with ExitStack() as resources:
        store = Store()
        gateway = MonitorGateway(
            {"north": "http://north:8080"},
            reader=Reader(),
            calibration=CalibrationConfig(enabled=True),
            calibration_store=store,
        )
        resources.callback(gateway.close)
        server = create_server(gateway, "127.0.0.1", 0, tmp_path)
        resources.callback(server.server_close)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        resources.callback(server.shutdown)

        def request(method, path, body=None, headers=None):
            client = HTTPConnection("127.0.0.1", server.server_port, timeout=5)
            selected = {"Content-Type": "application/json"}
            selected.update(headers or {})
            try:
                client.request(method, path, body=body, headers=selected)
                response = client.getresponse()
                return response.status, json.loads(response.read())
            finally:
                client.close()

        yield request, store, gateway


def test_group_reads_and_writes_work_without_credentials(api):
    request, store, _ = api
    assert request("GET", "/api/calibration/status") == (200, {"enabled": True})
    for method in ("GET", "POST"):
        assert request(method, "/api/calibration/groups", body="{}" if method == "POST" else None)[0] == 200
    assert store.calls == [("GET", "/api/calibration/groups", None), ("POST", "/api/calibration/groups", {})]
    assert request("POST", "/api/cameras", body="{}")[0] == 405


@pytest.mark.parametrize(
    ("body", "headers"),
    [
        ("[]", {}),
        ("{broken", {}),
        ("{}", {"Content-Type": "text/plain"}),
        ("{}", {"Content-Length": str(7 * 1024 * 1024)}),
        ("{}", {"Transfer-Encoding": "chunked"}),
    ],
)
def test_invalid_or_oversized_json_never_reaches_store(api, body, headers):
    request, store, _ = api
    assert request("POST", "/api/calibration/groups", body=body, headers=headers)[0] == 400
    assert store.calls == []


def test_retained_capture_is_scoped_and_preserves_original_coordinates(api):
    request, store, _ = api
    path = "/api/calibration/groups/floor/captures"
    assert request("POST", path, body=json.dumps({"camera_id": "north", "frame_id": "frame-1"}))[0] == 200
    assert store.calls[-1][2] == {
        "camera_id": "north",
        "frame_id": "frame-1",
        "width": 1920,
        "height": 1080,
        "image": "data:image/jpeg;base64,fixture",
    }
    assert request("POST", path, body=json.dumps({"camera_id": "other", "frame_id": "frame-1"}))[0] == 400
    assert request("POST", path, body=json.dumps({"camera_id": "north", "frame_id": "expired"}))[0] == 404
    assert len(store.calls) == 1


def test_conflict_is_explicit_and_unexpected_storage_errors_are_sanitized(api):
    request, store, _ = api
    store.error = CalibrationConflict("Active version changed; reload.")
    assert request("POST", "/api/calibration/groups/floor/activate", body="{}")[0] == 409
    for error in (RuntimeError, ConfigurationError):
        store.error = error("postgresql://private-token@internal-host")
        status, body = request("GET", "/api/calibration/groups")
        assert status == 503
        assert "private-token" not in str(body)


def test_disabled_calibration_has_no_management_routes(api):
    request, _, gateway = api
    gateway._calibration = None
    assert request("GET", "/api/calibration/status") == (200, {"enabled": False})
    assert request("GET", "/api/calibration/groups")[0] == 404
    assert request("POST", "/api/calibration/groups", body="{}")[0] == 404


@pytest.mark.parametrize("settings", [{"enabled": "true"}, {"capture_retention_seconds": 0}, {"capture_max_bytes": 0}])
def test_calibration_config_preserves_feature_and_budget_validation(settings):
    with pytest.raises(ConfigurationError):
        CalibrationConfig(**settings)
