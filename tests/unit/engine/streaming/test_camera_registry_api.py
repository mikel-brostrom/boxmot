"""Camera management boundaries and dynamic discovery without worker restarts."""

from __future__ import annotations

import copy
import json
import threading
from contextlib import ExitStack
from http.client import HTTPConnection
from uuid import uuid4

import pytest
from boxmot_platform.engine.cameras.store import RegistryConflict
from boxmot_platform.engine.config.cameras import RegistryConfig
from boxmot_platform.engine.monitoring.server import MonitorGateway, create_server


class Registry:
    """Record mutations at the persistence boundary."""

    def __init__(self):
        self.records = []
        self.calls = []
        self.error = None

    def list(self):
        return copy.deepcopy(self.records)

    def request(self, method, path, payload):
        self.calls.append((method, path, payload))
        if self.error:
            raise self.error
        return {"cameras": self.list()}

    def close(self):
        pass


class Reader:
    """Provide independent archive reads for newly discovered cameras."""

    def read(self, camera, path):
        return {"frames": 0} if path == "/viewer/status" else {"frame": {"camera_id": camera}}

    def close(self):
        pass


class Groups:
    """Observe group scope refresh and prevent accidental calibration dispatch."""

    def __init__(self):
        self.calls = []
        self.cameras = []

    def set_cameras(self, cameras):
        self.cameras = cameras

    def request(self, method, path, payload):
        self.calls.append((method, path, payload))
        return {"groups": []}

    def close(self):
        pass


@pytest.fixture
def api(tmp_path):
    """Exercise open HTTP management APIs with calibration disabled."""
    with ExitStack() as resources:
        registry, groups = Registry(), Groups()
        gateway = MonitorGateway(
            {}, reader=Reader(), registry_store=registry, calibration_store=groups,
            registry=RegistryConfig(enabled=True, scope="trial", resource_prefix="trial"),
        )
        resources.callback(gateway.close)
        gateway.fetch = lambda *_args: {"ready": True, "initialized": True, "connected": True}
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

        yield request, registry, groups, gateway


def camera_record():
    """One Secret reference with no raw stream credentials."""
    return {
        "id": "north", "name": "North entrance", "location": "Ground floor",
        "source_secret": {"name": "private-camera-secret", "key": "stream-url"},
        "enabled": False, "revision": 1,
        "status": {"phase": "disabled", "message": "", "observed_revision": 0},
    }


def test_empty_registry_bootstraps_without_calibration(api):
    request, _, groups, _ = api
    assert request("GET", "/api/registry/status") == (200, {"enabled": True})
    assert request("GET", "/api/calibration/status") == (200, {"enabled": False})
    assert request("GET", "/api/cameras") == (200, {"cameras": []})
    assert request("GET", "/api/calibration/groups")[0] == 404
    assert request("POST", "/api/registry/groups", body='{"mode":"independent"}')[0] == 200
    assert groups.calls == [("POST", "/api/calibration/groups", {"mode": "independent"})]


def test_dynamic_discovery_and_public_responses_hide_secret_references(api):
    request, registry, groups, gateway = api
    registry.records.append(camera_record())
    status, payload = request("GET", "/api/cameras")
    assert status == 200
    assert payload["cameras"][0]["name"] == "North entrance"
    assert payload["cameras"][0]["provisioning"]["phase"] == "disabled"
    assert "private-camera-secret" not in json.dumps(payload)
    assert "source_secret" not in json.dumps(payload)
    assert groups.cameras == ["north"]
    assert gateway.cameras == {"north": "http://trial-north:8080"}
    assert request("GET", "/api/cameras/north/frame")[0] == 200
    assert request("GET", "/api/registry/cameras")[1]["cameras"][0]["source_secret"] == camera_record()["source_secret"]


@pytest.mark.parametrize("path", ["/api/registry/cameras", "/api/registry/cameras/north", "/api/registry/groups"])
def test_malformed_body_never_reaches_storage(api, path):
    request, registry, groups, _ = api
    assert request("POST", path, body="not JSON")[0] == 400
    assert registry.calls == groups.calls == []


@pytest.mark.parametrize("method", ["GET", "POST"])
def test_camera_management_works_without_credentials(api, method):
    request, registry, _, _ = api
    assert request(method, "/api/registry/cameras", body="{}" if method == "POST" else None)[0] == 200
    assert registry.calls == [(method, "/api/registry/cameras", {} if method == "POST" else None)]


def test_disabled_registration_has_no_management_routes(api):
    request, _, _, gateway = api
    gateway._registry = None
    assert request("GET", "/api/registry/status") == (200, {"enabled": False})
    assert request("GET", "/api/registry/cameras")[0] == 404
    assert request("POST", "/api/registry/cameras", body="{}")[0] == 404
    assert request("GET", "/api/registry/detectors")[0] == 404


def test_detector_catalog_is_metadata_only_and_read_only(api):
    """List authored selections without touching registry storage or model artifacts."""
    request, registry, _, _ = api
    status, payload = request("GET", "/api/registry/detectors")
    assert status == 200
    candidates = {item["id"]: item for item in payload["detectors"]}
    assert candidates["yolo26n/default"]["image_size"] == [640, 640]
    assert candidates["yolo26n/default"]["classes"]["0"] == "person"
    assert candidates["yolo26n/default"]["confidence_threshold"] == 0.25
    assert "config_path" not in json.dumps(payload)
    assert "uri" not in json.dumps(payload)
    assert request("POST", "/api/registry/detectors", body="{}")[0] == 404
    assert request("GET", "/api/registry/detectors?path=/tmp/model.yaml")[0] == 400
    assert registry.calls == []


def test_detector_update_targets_only_the_selected_camera(api):
    """Carry optimistic revision and the canonical selection to the existing store."""
    request, registry, _, _ = api
    body = {"revision": 4, "detector": "yolo26n/default"}
    assert request("POST", "/api/registry/cameras/north", body=json.dumps(body))[0] == 200
    assert registry.calls == [("POST", "/api/registry/cameras/north", body)]


@pytest.mark.parametrize("headers", [
    {"Content-Type": "text/plain"}, {"Content-Length": "65537"}, {"Transfer-Encoding": "chunked"},
])
def test_bounded_json_never_reaches_store(api, headers):
    request, registry, _, _ = api
    assert request("POST", "/api/registry/cameras", body="{}", headers=headers)[0] == 400
    assert registry.calls == []


def test_conflicts_and_storage_errors_have_safe_responses(api):
    request, registry, _, _ = api
    registry.error = RegistryConflict("Camera changed; reload before saving.")
    assert request("POST", "/api/registry/cameras/north", body="{}")[0] == 409
    registry.error = RuntimeError("postgresql://private-password@database")
    status, body = request("GET", "/api/registry/cameras")
    assert status == 503
    assert "private-password" not in json.dumps(body)


def test_query_and_geometry_routes_cannot_reach_group_store(api):
    request, _, groups, _ = api
    assert request("GET", "/api/registry/groups?camera=north")[0] == 400
    assert request("POST", "/api/registry/groups/floor/activate", body="{}")[0] == 404
    assert groups.calls == []


def test_static_and_registry_ownership_cannot_overlap():
    with pytest.raises(ValueError, match="mutually exclusive"):
        MonitorGateway(
            {"north": "http://north:8080"}, reader=Reader(),
            registry=RegistryConfig(enabled=True, scope="trial", resource_prefix="trial"),
        )


def test_real_registration_and_independent_groups_need_no_calibration(attribute_database):
    """Follow registration through dynamic scope into persisted public group metadata."""
    from boxmot_platform.attributes.database import ensure_schema
    from boxmot_platform.engine.cameras.store import RegistryStore

    db = attribute_database
    ensure_schema(db)
    suffix = uuid4().hex[:8]
    scope, camera_id, group_id = "test-" + suffix, "cam-" + suffix, "group-" + suffix
    store = RegistryStore("BOXMOT_ATTRIBUTES_DATABASE_URL", scope)
    gateway = MonitorGateway(
        {}, registry_store=store,
        registry=RegistryConfig(enabled=True, scope=scope, resource_prefix="test"),
    )
    gateway.fetch = lambda *_args: {"ready": False, "initialized": False, "connected": False}
    try:
        assert gateway.read("/api/cameras") == {"cameras": []}
        registered = gateway.registry_request("POST", "/api/registry/cameras", {
            "id": camera_id, "name": "Test entrance",
            "source_secret": {"name": "camera-stream", "key": "url"},
        })["camera"]
        assert registered["enabled"] is False
        group = gateway.registry_request("POST", "/api/registry/groups", {
            "id": group_id, "name": "Independent area", "camera_ids": [camera_id],
        })["group"]
        assert group["mode"] == "independent"
        assert gateway.calibration_request("GET", "/api/calibration/status") == {"enabled": False}
        public = gateway.read("/api/camera-groups")["groups"]
        assert [(item["id"], item["status"]) for item in public] == [(group_id, "not_required")]
        assert gateway.read("/api/cameras")["cameras"][0]["id"] == camera_id
        with pytest.raises(KeyError):
            gateway.calibration_request("POST", f"/api/calibration/groups/{group_id}/versions", {})
    finally:
        gateway.close()
        db.execute("DELETE FROM boxmot_attributes.calibration_groups WHERE id=%s", (group_id,))
        db.execute("DELETE FROM boxmot_attributes.camera_registry WHERE scope=%s", (scope,))
