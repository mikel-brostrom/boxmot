"""Folder import HTTP boundaries, camera registration and preview lifecycle."""

from __future__ import annotations

import copy
import io
import json
import threading
from contextlib import ExitStack
from http.client import HTTPConnection

import pytest
from boxmot_platform.engine.config.cameras import RegistryConfig
from boxmot_platform.engine.config.recordings import RecordingsConfig
from boxmot_platform.engine.monitoring.server import MonitorGateway, create_server
from PIL import Image


class Registry:
    def __init__(self):
        self.records = []

    def list(self):
        return copy.deepcopy(self.records)

    def request(self, method, path, payload):
        if method == "POST":
            record = {**payload, "status": {}, "revision": 1, "location": ""}
            self.records.append(record)
            return {"camera": record}
        return {"cameras": self.list()}

    def close(self):
        pass


class Groups:
    def set_cameras(self, cameras):
        pass

    def close(self):
        pass


class Reader:
    def read(self, camera, path):
        return {"frame": None} if path == "/viewer/frame" else {}

    def close(self):
        pass


class Auth:
    enabled = True

    def __init__(self):
        self.denied = 0
        self.methods = []

    def authorize(self, cookie, *, method, csrf_token, origin):
        self.methods.append(method)
        return self.denied


@pytest.fixture
def api(tmp_path):
    with ExitStack() as stack:
        registry, auth = Registry(), Auth()
        gateway = MonitorGateway(
            {},
            reader=Reader(),
            calibration_store=Groups(),
            registry_store=registry,
            registry=RegistryConfig(enabled=True, resource_prefix="test"),
            recordings=RecordingsConfig(enabled=True, root=str(tmp_path / "recordings")),
        )
        stack.callback(gateway.close)
        server = create_server(gateway, "127.0.0.1", 0, tmp_path, auth=auth)
        stack.callback(server.server_close)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        stack.callback(server.shutdown)

        def request(method, path, body=None, headers=None):
            selected = {"Content-Type": "application/json"}
            if isinstance(body, dict):
                body = json.dumps(body)
            selected.update(headers or {})
            client = HTTPConnection("127.0.0.1", server.server_port, timeout=5)
            try:
                client.request(method, path, body=body, headers=selected)
                response = client.getresponse()
                raw = response.read()
                result = json.loads(raw) if response.getheader("Content-Type") == "application/json" else raw
                return response.status, result
            finally:
                client.close()

        yield request, gateway, registry, auth


def manifest_body():
    image = io.BytesIO()
    Image.new("RGB", (12, 9), color="blue").save(image, format="JPEG")
    data = image.getvalue()
    return {
        "name": "MOT17 fixture",
        "fps": 30,
        "files": [{"path": "sequence/img1/000001.jpg", "size": len(data)}],
    }, data


def test_upload_camera_preview_and_reference_protection(api):
    request, gateway, registry, _ = api
    status, config = request("GET", "/api/recordings/status")
    assert status == 200 and config["enabled"] is True
    assert "root" not in config and config["max_frames"] == 10000
    body, data = manifest_body()
    status, created = request("POST", "/api/recordings", body)
    assert status == 200
    identity = created["recording"]["id"]
    camera = {"id": "mot17", "name": "MOT17", "source_type": "recording", "recording_id": identity, "enabled": False}
    assert request("POST", "/api/registry/cameras", camera)[0] == 409
    assert registry.records == []
    assert request("POST", f"/api/recordings/{identity}/complete", {})[0] == 409
    assert request("GET", f"/api/recordings/{identity}/preview")[0] == 409
    assert (
        request("POST", f"/api/recordings/{identity}/files/0", data, {"Content-Type": "application/octet-stream"})[0]
        == 200
    )
    status, completed = request("POST", f"/api/recordings/{identity}/complete", {})
    assert status == 200 and completed["recording"]["state"] == "ready"
    # A browser can close after finalization and before registration; the retained
    # source must remain discoverable as unused so the user can reclaim storage.
    status, listed = request("GET", "/api/recordings")
    assert status == 200
    assert listed["recordings"] == [{**completed["recording"], "referenced": False}]
    assert request("GET", f"/api/recordings/{identity}/preview") == (200, data)
    assert request("POST", "/api/registry/cameras", camera)[0] == 200
    assert request("GET", "/api/recordings")[1]["recordings"][0]["referenced"] is True
    status, preview = request("GET", "/api/cameras/mot17/frame")
    assert status == 200
    assert preview["frame"]["timestamp_source"] == "recording_preview"
    assert preview["frame"]["width"] == 12 and preview["frame"]["height"] == 9
    assert preview["frame"]["image"] == f"/api/recordings/{identity}/preview"
    assert request("DELETE", f"/api/recordings/{identity}")[0] == 409
    registry.records.clear()
    assert request("DELETE", f"/api/recordings/{identity}") == (200, {"deleted": True})
    assert request("GET", "/api/recordings") == (200, {"recordings": []})
    assert gateway._recordings.list() == []


@pytest.mark.parametrize(
    "method,path,body",
    [
        ("GET", "/api/recordings/status", None),
        ("GET", "/api/recordings", None),
        ("POST", "/api/recordings", {}),
        ("POST", "/api/recordings/" + "a" * 32 + "/files/0", b"x"),
        ("POST", "/api/recordings/" + "a" * 32 + "/complete", {}),
        ("GET", "/api/recordings/" + "a" * 32 + "/preview", None),
        ("DELETE", "/api/recordings/" + "a" * 32, None),
    ],
)
@pytest.mark.parametrize("denied", [401, 403])
def test_every_recording_route_uses_existing_auth_boundary(api, method, path, body, denied):
    request, gateway, _, auth = api
    auth.denied = denied
    assert request(method, path, body)[0] == denied
    assert auth.methods == [method]
    assert gateway._recordings.list() == []


@pytest.mark.parametrize(
    "body,headers",
    [
        ("not json", {}),
        ("[]", {}),
        ("{}", {"Content-Type": "text/plain"}),
        ("{}", {"Transfer-Encoding": "chunked"}),
        ("{}", {"Content-Length": "4194305"}),
    ],
)
def test_invalid_manifest_is_rejected_without_storage_allocation(api, body, headers):
    request, gateway, _, _ = api
    assert request("POST", "/api/recordings", body, headers)[0] == 400
    assert gateway._recordings.list() == []


def test_file_length_type_queries_unknown_ids_and_safe_storage_errors(api, monkeypatch):
    request, gateway, _, _ = api
    body, data = manifest_body()
    identity = request("POST", "/api/recordings", body)[1]["recording"]["id"]
    path = f"/api/recordings/{identity}/files/0"
    assert request("POST", path, data)[0] == 400
    assert request("POST", path, b"x", {"Content-Type": "application/octet-stream"})[0] == 400
    assert request("GET", "/api/recordings?path=/etc/passwd")[0] == 400
    assert request("DELETE", "/api/recordings/" + "f" * 32)[0] == 404

    def fail():
        raise OSError("private mount path /storage/password")

    monkeypatch.setattr(gateway._recordings, "list", fail)
    status, response = request("GET", "/api/recordings")
    assert status == 503 and "password" not in str(response)


def test_recording_uploads_disabled_by_default(api):
    request, gateway, _, _ = api
    gateway._recordings = None
    gateway._recordings_config = RecordingsConfig()
    assert request("GET", "/api/recordings/status")[1]["enabled"] is False
    assert request("POST", "/api/recordings", manifest_body()[0])[0] == 404
    assert request("GET", "/api/recordings")[0] == 404


def test_completed_source_remains_completed_when_network_connection_is_closed(api):
    _, gateway, registry, _ = api
    registry.records.append(
        {"id": "mot17", "name": "MOT17", "location": "", "enabled": True, "revision": 1, "status": {},
         "source_type": "recording", "recording_id": "a" * 32}
    )
    gateway._refresh_registry()
    gateway.fetch = lambda *_args: {"ready": True, "initialized": True, "connected": False, "source_state": "completed"}
    result = gateway._status("mot17")
    assert result["status"] == "completed"
    assert result["source_type"] == "recording" and result["recording_id"] == "a" * 32
