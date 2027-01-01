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
        self.materialized = []

    def list(self):
        return copy.deepcopy(self.records)

    def has_recording(self, recording_id):
        return any(record.get("source_type") == "recording" and record.get("recording_id") == recording_id
                   for record in self.records)

    def materialization_cameras(self):
        return copy.deepcopy(self.materialized)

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


def test_materialization_selection_is_authenticated_and_path_free(api):
    request, gateway, registry, auth = api
    assert request("GET", "/api/materializations")[0] == 404

    class Materializations:
        def __init__(self):
            self.imports = []

        def list(self):
            return [{"build_id": "a" * 64, "sequences": [{"sequence_id": "MOT17-02", "split": "train"}]}]

        def import_sequence(self, build_id, *, sequence_id, split):
            self.imports.append((build_id, sequence_id, split))
            return {"id": "b" * 32, "state": "ready"}

        def close(self):
            pass

    materializations = gateway._materializations = Materializations()
    status, config = request("GET", "/api/recordings/status")
    assert status == 200 and config["materializations_enabled"]
    assert not {"root", "materializations_root", "materialization_data_root"} & set(config)
    listed = request("GET", "/api/materializations")[1]["builds"]
    assert listed[0]["sequences"][0]["camera_ids"] == []
    assert materializations.list()[0]["sequences"][0] == {"sequence_id": "MOT17-02", "split": "train"}
    route = f"/api/materializations/{'a' * 64}/recordings"
    payload = {"sequence_id": "MOT17-02", "split": "train"}
    auth.denied = 403
    assert request("POST", route, payload)[0] == 403
    assert materializations.imports == []
    auth.denied = 0
    assert request("POST", route, {**payload, "path": "/tmp/private"})[0] == 400
    assert request("POST", route, {"sequence_id": {}, "split": "train"})[0] == 400
    assert request("GET", "/api/materializations?root=/tmp")[0] == 400
    assert request("POST", "/api/materializations/../../etc/recordings", payload)[0] == 404
    assert request("POST", route, payload) == (200, {"recording": {"id": "b" * 32, "state": "ready"}})
    assert materializations.imports == [("a" * 64, "MOT17-02", "train")]
    assert registry.records == []  # Import never starts processing or silently registers a camera.


def test_materialization_picker_matches_registered_cameras_by_full_selection(api):
    """Existing duplicate source IDs do not hide the registered canonical sequence."""
    request, gateway, registry, _ = api

    class Materializations:
        def list(self):
            return [
                {"build_id": build, "sequences": [
                    {"sequence_id": "same-name", "split": split, "recording_id": "r" * 32}
                    for split in ("train", "test")
                ]}
                for build in ("a" * 64, "b" * 64)
            ]

        def close(self):
            pass

    gateway._materializations = Materializations()
    registry.materialized = [
        {"build_id": "a" * 64, "sequence_id": "same-name", "split": "train",
         "camera_id": name, "recording_id": identity * 32}
        for name, identity in (("cached", "c"), ("older-copy", "d"))
    ]
    status, result = request("GET", "/api/materializations")
    assert status == 200
    selections = {
        (build["build_id"], sequence["split"]): sequence["camera_ids"]
        for build in result["builds"] for sequence in build["sequences"]
    }
    assert selections == {
        ("a" * 64, "train"): ["cached", "older-copy"], ("a" * 64, "test"): [],
        ("b" * 64, "train"): [], ("b" * 64, "test"): [],
    }
    assert registry.records == []


def test_materialization_statistics_are_authenticated_read_only_and_path_free(api):
    request, gateway, registry, auth = api
    route = f"/api/materializations/{'a' * 64}/statistics"
    assert request("GET", route)[0] == 404

    class Materializations:
        def __init__(self):
            self.reads = []

        def statistics(self, build_id):
            self.reads.append(build_id)
            if build_id == "b" * 64:
                raise KeyError("Unknown materialization")
            if build_id == "c" * 64:
                raise ValueError("Invalid materialization metadata")
            return {"build_id": build_id, "frame_count": 4, "detection_count": 3, "embedding_count": 0}

        def close(self):
            pass

    materializations = gateway._materializations = Materializations()
    auth.denied = 403
    assert request("GET", route)[0] == 403
    assert materializations.reads == []
    auth.denied = 0
    assert request("GET", route) == (200, {"statistics": {
        "build_id": "a" * 64, "frame_count": 4, "detection_count": 3, "embedding_count": 0,
    }})
    assert request("GET", route + "?root=/tmp")[0] == 400
    assert request("POST", route, {})[0] == 404
    assert request("GET", "/api/materializations/../../etc/statistics")[0] == 404
    assert request("GET", route.replace("a" * 64, "b" * 64))[0] == 404
    assert request("GET", route.replace("a" * 64, "c" * 64)) == (
        400, {"error": "Invalid materialization metadata"},
    )
    assert auth.methods[-1] == "GET"
    assert registry.records == []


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
        ("GET", "/api/recordings/" + "a" * 32 + "/frames/0", None),
        ("GET", "/api/cameras/mot17/recording-runs", None),
        ("GET", "/api/cameras/mot17/recording-runs/run/frames", None),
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


def test_completed_source_remains_completed_without_a_worker(api, monkeypatch):
    _, gateway, registry, _ = api
    registry.records.append(
        {"id": "mot17", "name": "MOT17", "location": "", "enabled": True, "revision": 1,
         "status": {"phase": "completed", "processing_generation": 1}, "processing_generation": 1,
         "source_type": "recording", "recording_id": "a" * 32}
    )
    gateway._refresh_registry()
    monkeypatch.setattr(gateway._recording_results, "list", lambda *_: {
        "runs": [{"state": "completed", "settings": {"processing_generation": 1}}],
    })
    gateway.fetch = lambda *_args: pytest.fail("Completed recordings have no worker")
    result = gateway._status("mot17")
    assert result["status"] == "completed"
    assert result["health"] is None
    assert result["source_type"] == "recording" and result["recording_id"] == "a" * 32


def test_original_frame_access_requires_a_scoped_registered_source(api, monkeypatch):
    request, gateway, registry, _auth = api
    body, data = manifest_body()
    identity = request("POST", "/api/recordings", body)[1]["recording"]["id"]
    request("POST", f"/api/recordings/{identity}/files/0", data, {"Content-Type": "application/octet-stream"})
    request("POST", f"/api/recordings/{identity}/complete", {})
    frame_path = f"/api/recordings/{identity}/frames/0"
    assert request("GET", frame_path)[0] == 404
    registry.records.append({"id": "mot17", "source_type": "recording", "recording_id": identity})
    monkeypatch.setattr(registry, "list", lambda: pytest.fail("Frame reads must not load all camera records"))
    assert request("GET", frame_path) == (200, data)
    assert request("GET", f"/api/recordings/{identity}/frames/1")[0] == 404
    assert request("GET", frame_path + "?path=../../../etc/passwd")[0] == 400
    assert request("GET", "/api/recordings/" + "b" * 32 + "/frames/0")[0] == 404
    registry.records[0]["source_type"] = "network"
    assert request("GET", frame_path)[0] == 404
    assert gateway._recordings.list()[0]["id"] == identity


def test_saved_result_routes_are_scoped_bounded_and_do_not_contact_worker(api, monkeypatch):
    request, gateway, registry, _auth = api
    source, calls = "a" * 32, []

    class Results:
        def list(self, camera, recording):
            calls.append((camera, recording))
            return {"runs": [{"id": "run", "state": "completed", "processed_frames": 3}]}

        def frames(self, camera, recording, run, *, start, limit):
            calls.append((camera, recording, run, start, limit))
            if run != "run":
                raise KeyError("Unknown recording run")
            return {"run": {"id": run, "state": "completed"}, "frames": [{"frame_index": start, "tracks": []}]}

        def close(self):
            pass

    monkeypatch.setattr(gateway, "_recording_results", Results())
    monkeypatch.setattr(gateway, "fetch", lambda *_: pytest.fail("Playback must not contact a camera worker"))
    registry.records.extend([
        {"id": "mot17", "source_type": "recording", "recording_id": source},
        {"id": "live", "source_type": "network", "recording_id": None},
    ])
    assert request("GET", "/api/cameras/mot17/recording-runs")[1]["runs"][0]["state"] == "completed"
    path = "/api/cameras/mot17/recording-runs/run/frames"
    assert request("GET", path + "?start=1&limit=2")[1]["frames"] == [{"frame_index": 1, "tracks": []}]
    assert calls == [("mot17", source), ("mot17", source, "run", 1, 2)]
    for query in ("start=-1", "start=100001", "limit=121", "limit=0", "start=", "start=1&start=2", "path=secret"):
        assert request("GET", path + "?" + query)[0] == 400
    assert request("GET", "/api/cameras/mot17/recording-runs?limit=1")[0] == 400
    assert request("GET", "/api/cameras/mot17/recording-runs/unknown/frames")[0] == 404
    for camera in ("missing", "live"):
        assert request("GET", f"/api/cameras/{camera}/recording-runs")[0] == 404
        assert request("GET", f"/api/cameras/{camera}/recording-runs/run/frames")[0] == 404


def test_saved_result_storage_errors_are_sanitized(api, monkeypatch):
    request, gateway, registry, _auth = api
    registry.records.append({"id": "mot17", "source_type": "recording", "recording_id": "a" * 32})

    def fail(*_args):
        raise RuntimeError("postgresql://password@private-db")

    monkeypatch.setattr(gateway._recording_results, "list", fail)
    status, response = request("GET", "/api/cameras/mot17/recording-runs")
    assert status == 503 and "password" not in str(response) and "private-db" not in str(response)
