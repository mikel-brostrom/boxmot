"""Public group metadata and scoped investigation remain independent of workers."""

from __future__ import annotations

import json
import threading
from contextlib import ExitStack
from http.client import HTTPConnection
from urllib.parse import parse_qs, urlsplit
from uuid import uuid4

import pytest
from boxmot_platform.attributes.database import ensure_schema
from boxmot_platform.engine.monitoring.archive import EvidenceReader
from boxmot_platform.engine.monitoring.server import MonitorGateway, create_server

from boxmot.utils.config import ConfigurationError


class GroupReader:
    """Record searched cameras without requiring camera services or PostgreSQL."""

    def __init__(self) -> None:
        self.groups = [
            {
                "id": "yard",
                "name": "Yard",
                "camera_ids": ["north", "south"],
                "active_version": None,
                "invalidated_reason": None,
                "status": "uncalibrated",
            }
        ]
        self.reads = []
        self.outage = False
        self.results = {
            camera: [{"camera_id": camera, "seen": index}] for index, camera in enumerate(("north", "south", "spare"))
        }

    def camera_groups(self, cameras):
        if self.outage:
            raise ConfigurationError("postgresql://private-password@internal-database")
        return {"groups": [group for group in self.groups if set(group["camera_ids"]).issubset(cameras)]}

    def read(self, camera, path):
        self.reads.append((camera, path))
        return {"observations": self.results[camera]}

    def close(self):
        pass


@pytest.fixture
def gateway():
    reader = GroupReader()
    instance = MonitorGateway({camera: "http://127.0.0.1:1" for camera in reader.results}, reader=reader)
    yield instance, reader
    instance.close()


@pytest.fixture
def api(gateway, tmp_path):
    instance, reader = gateway
    with ExitStack() as resources:
        server = create_server(instance, "127.0.0.1", 0, tmp_path)
        resources.callback(server.server_close)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        resources.callback(server.shutdown)

        def request(method, path):
            connection = HTTPConnection("127.0.0.1", server.server_port, timeout=5)
            try:
                connection.request(method, path)
                response = connection.getresponse()
                return response.status, json.loads(response.read())
            finally:
                connection.close()

        yield request, reader


def test_group_metadata_is_public_with_calibration_and_workers_disabled(api):
    request, reader = api
    assert request("GET", "/api/calibration/status") == (200, {"enabled": False})
    assert request("GET", "/api/camera-groups") == (200, {"groups": reader.groups})
    assert request("GET", "/api/calibration/groups")[0] == 404
    assert request("POST", "/api/camera-groups")[0] == 405
    assert reader.reads == []


def test_group_database_outage_is_sanitized(api):
    request, reader = api
    reader.outage = True
    assert request("GET", "/api/camera-groups") == (503, {"error": "Observation storage unavailable"})
    assert request("GET", "/api/search?group=yard") == (503, {"error": "Observation storage unavailable"})
    assert reader.reads == []


def test_group_search_scopes_cameras_before_global_result_limit(gateway):
    instance, reader = gateway
    # These newer out-of-group rows would otherwise consume the global page.
    reader.results["spare"] = [{"camera_id": "spare", "seen": 1000 + index} for index in range(600)]
    result = instance.read("/api/search?group=yard&q=blue")
    assert {item["camera_id"] for item in result["observations"]} == {"north", "south"}
    assert not result["truncated"]
    assert {camera for camera, _path in reader.reads} == {"north", "south"}
    assert all(parse_qs(urlsplit(path).query) == {"q": ["blue"]} for _camera, path in reader.reads)


def test_group_search_can_select_one_member_camera(gateway):
    instance, reader = gateway
    result = instance.read("/api/search?group=yard&camera=south")
    assert [item["camera_id"] for item in result["observations"]] == ["south"]
    assert [camera for camera, _path in reader.reads] == ["south"]


def test_ungrouped_search_and_empty_scope_never_fall_back_to_all_cameras(gateway):
    instance, reader = gateway
    result = instance.read("/api/search?ungrouped=1")
    assert [item["camera_id"] for item in result["observations"]] == ["spare"]
    reader.groups[0]["camera_ids"].append("spare")
    reader.reads.clear()
    assert instance.read("/api/search?ungrouped=1") == {"observations": [], "truncated": False, "unavailable": []}
    assert reader.reads == []


@pytest.mark.parametrize(
    "path",
    [
        "/api/search?group=missing",
        "/api/search?group=",
        "/api/search?group=yard&group=yard",
        "/api/search?group=yard&camera=spare",
        "/api/search?ungrouped=1&camera=north",
        "/api/search?group=yard&ungrouped=1",
        "/api/search?ungrouped=",
        "/api/search?ungrouped=0",
        "/api/camera-groups?camera=",
        "/api/camera-groups?q=test",
        "/api/cameras?group=yard",
    ],
)
def test_invalid_group_filters_fail_closed_before_any_camera_read(gateway, path):
    instance, reader = gateway
    with pytest.raises(ValueError):
        instance.read(path)
    assert reader.reads == []


@pytest.fixture
def group_database(attribute_database):
    from psycopg.types.json import Jsonb

    db = attribute_database
    ensure_schema(db)
    suffix = uuid4().hex[:8]
    north, south, foreign = ["cg-" + name + "-" + suffix for name in ("n", "s", "x")]
    groups = []
    descriptions = [
        ("uncalibrated", [north], None),
        ("calibrated", [north, south], None),
        ("invalidated", [north], "Camera moved"),
        ("mixed-foreign", [north, foreign], None),
        ("foreign", [foreign], None),
    ]
    try:
        for name, cameras, reason in descriptions:
            identity = name + "-" + suffix
            groups.append(identity)
            db.execute(
                "INSERT INTO boxmot_attributes.calibration_groups(id,name,camera_ids,invalidated_reason) "
                "VALUES (%s,%s,%s,%s)",
                (identity, name, Jsonb(cameras), reason),
            )
            if name == "calibrated":
                version = "version-" + suffix
                db.execute(
                    "INSERT INTO boxmot_attributes.calibration_versions(id,group_id,label,status,document,report) "
                    "VALUES (%s,%s,'private operator detail','valid',%s,%s)",
                    (version, identity, Jsonb({"private_geometry": True}), Jsonb({"private_validation": True})),
                )
                db.execute(
                    "UPDATE boxmot_attributes.calibration_groups SET active_version=%s WHERE id=%s", (version, identity)
                )
        yield db, [north, south], foreign, groups
    finally:
        db.execute("DELETE FROM boxmot_attributes.calibration_groups WHERE id=ANY(%s)", (groups,))


def test_real_group_metadata_without_association_service_is_scoped_and_minimal(group_database):
    db, cameras, foreign, groups = group_database
    assert db.execute("SELECT count(*) AS n FROM boxmot_attributes.association_service").fetchone()["n"] == 0
    reader = EvidenceReader(cameras=cameras)
    gateway = MonitorGateway({camera: "http://127.0.0.1:1" for camera in cameras}, reader=reader)
    try:
        result = gateway.read("/api/camera-groups")["groups"]
        assert [group["name"] for group in result] == ["calibrated", "invalidated", "uncalibrated"]
        assert {group["status"] for group in result} == {"calibrated", "invalidated", "uncalibrated"}
        assert result[0]["active_version"] is not None
        assert result[1]["invalidated_reason"] == "Camera moved"
        assert all(
            set(group) == {"id", "name", "camera_ids", "mode", "active_version", "invalidated_reason", "status"}
            for group in result
        )
        assert foreign not in json.dumps(result)
        with pytest.raises(ValueError, match="Unknown camera group"):
            gateway.read("/api/search?group=" + groups[3])
        assert db.execute("SELECT count(*) AS n FROM boxmot_attributes.association_service").fetchone()["n"] == 0
    finally:
        gateway.close()


def test_reader_camera_scope_cannot_be_broadened_by_caller(group_database):
    _db, cameras, foreign, _groups = group_database
    reader = EvidenceReader(cameras=cameras[:1])
    try:
        result = reader.camera_groups([*cameras, foreign])["groups"]
        assert {group["name"] for group in result} == {"invalidated", "uncalibrated"}
        assert all(group["camera_ids"] == cameras[:1] for group in result)
    finally:
        reader.close()
