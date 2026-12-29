"""Ground views expose fresh, scoped identities and calibrated metre geometry."""

from __future__ import annotations

import copy
import json
import time
from contextlib import contextmanager
from uuid import uuid4

import pytest
from boxmot_platform.attributes.database import ensure_schema
from boxmot_platform.engine.monitoring.archive import EvidenceReader
from boxmot_platform.engine.monitoring.ground_view import ground_view_snapshot, read_ground_view
from boxmot_platform.engine.monitoring.server import MonitorGateway

from boxmot.utils.config import ConfigurationError


def key(*parts):
    return json.dumps(parts, separators=(",", ":"))


@pytest.fixture
def snapshot():
    """Two current views share a global track; descriptors stay private."""
    now = 100.0
    cameras = ["north", "south"]
    state = {
        "format": 2, "group_id": "yard", "calibration_version": "v1", "calibration_epoch": 7,
        "locals": {}, "streams": {},
        "world_motion": {"global-one": {"mean": [2.5, 3.5, 0.1, 0.2], "observed_at": now - 0.4}},
    }
    for camera in cameras:
        state["streams"][key(camera, "session", 1)] = {"observed_at": now - 0.4, "sequence": 10}
        state["locals"][key(camera, "session", 1, 42)] = {
            "camera_id": camera, "session_id": "session", "generation": 1, "track_id": 42,
            "sequence": 10, "last_seen": now - 0.4, "global_id": "global-one", "embedding": [0.12, 0.77],
        }
    return {
        "id": "yard", "mode": "overlapping", "camera_ids": cameras, "active_version": "v1",
        "calibration_epoch": 7, "version_status": "valid", "generated_at": now,
        "heartbeat_at": now - 0.1, "service_status": "running",
        "updated_at": now - 0.2, "state": state, "ambiguous": False,
        "document": {"cameras": [
            {"camera_id": camera, "capture": {"width": 100, "height": 100},
             "region": [[0, 0], [99, 0], [99, 99], [0, 99]], "lens": None}
            for camera in cameras
        ]},
        "report": {"accepted": True, "cameras": [
            {"camera_id": camera, "accepted": True,
             "image_to_ground": [[0.1, 0, index], [0, 0.1, 0], [0, 0, 1]]}
            for index, camera in enumerate(cameras)
        ]},
    }


def test_shared_id_is_one_world_filter_point_with_no_internal_state(snapshot):
    before = copy.deepcopy(snapshot)
    result = ground_view_snapshot(snapshot)
    assert result["status"] == "ready"
    assert result["generated_at"] == 100
    assert result["max_age_s"] == 2
    assert len(result["tracks"]) == 1
    assert result["tracks"][0]["position"] == [2.5, 3.5]
    assert result["tracks"][0]["camera_ids"] == ["north", "south"]
    assert result["cameras"][0]["region"] == [[0, 0], [9.9, 0], [9.9, 9.9], [0, 9.9]]
    assert result["cameras"][1]["region"][0] == [1, 0]
    assert "embedding" not in json.dumps(result)
    assert "covariance" not in json.dumps(result)
    assert snapshot == before


def test_lens_corrected_coverage_samples_edges(snapshot):
    camera = snapshot["document"]["cameras"][0]
    camera["lens"] = {"width": 100, "height": 100,
                      "camera_matrix": [[100, 0, 50], [0, 100, 50], [0, 0, 1]],
                      "distortion": [0.15, 0, 0, 0, 0]}
    result = ground_view_snapshot(snapshot)
    assert result["status"] == "ready"
    assert len(result["cameras"][0]["region"]) == 64
    assert 0 < result["cameras"][0]["region"][0][0] < 0.5


@pytest.mark.parametrize("field,value,status", [
    ("active_version", None, "uncalibrated"),
    ("mode", "independent", "uncalibrated"),
    ("version_status", "failed", "uncalibrated"),
    ("report", {"accepted": False}, "uncalibrated"),
    ("ambiguous", True, "unavailable"),
    ("state", None, "unavailable"),
    ("heartbeat_at", None, "unavailable"),
    ("heartbeat_at", 60, "unavailable"),
    ("service_status", "failed", "unavailable"),
    ("service_status", "waiting_for_calibration", "unavailable"),
    ("updated_at", 97, "stale"),
])
def test_unready_states_never_return_tracks(snapshot, field, value, status):
    snapshot[field] = value
    result = ground_view_snapshot(snapshot)
    assert result["status"] == status
    assert result["tracks"] == []


@pytest.mark.parametrize("field,value", [("group_id", "other"), ("calibration_version", "v0"),
                                       ("calibration_epoch", 6), ("format", 1), ("locals", []),
                                       ("world_motion", {str(n): {} for n in range(2001)})])
def test_mismatched_or_invalid_state_is_unavailable(snapshot, field, value):
    snapshot["state"][field] = value
    assert ground_view_snapshot(snapshot)["status"] == "unavailable"


@pytest.mark.parametrize("age", [2.01, -0.26])
def test_stale_and_future_world_positions_are_not_extrapolated(snapshot, age):
    snapshot["state"]["world_motion"]["global-one"]["observed_at"] = 100 - age
    result = ground_view_snapshot(snapshot)
    assert result["status"] == "ready"
    assert result["tracks"] == []


@pytest.mark.parametrize("mean", [[float("nan"), 0, 0, 0], [0, float("inf"), 0, 0], [1, 2], [True, 1, 2, 3]])
def test_invalid_motion_is_omitted(snapshot, mean):
    snapshot["state"]["world_motion"]["global-one"]["mean"] = mean
    assert ground_view_snapshot(snapshot)["tracks"] == []


def test_empty_latest_frames_remove_ghosts_and_old_sessions(snapshot):
    streams = snapshot["state"]["streams"]
    streams[key("north", "session", 1)] = {"sequence": 11, "observed_at": 99.8}
    result = ground_view_snapshot(snapshot)
    assert result["tracks"][0]["camera_ids"] == ["south"]
    streams[key("south", "new-session", 2)] = {"sequence": 1, "observed_at": 99.9}
    assert ground_view_snapshot(snapshot)["tracks"] == []


def test_retained_state_without_fresh_camera_frames_is_stale(snapshot):
    for stream in snapshot["state"]["streams"].values():
        stream["observed_at"] = 97
    result = ground_view_snapshot(snapshot)
    assert result["status"] == "stale"
    assert result["tracks"] == []
    assert len(result["cameras"]) == 2


def test_pending_and_conflicting_locals_do_not_become_global_points(snapshot):
    locals_ = snapshot["state"]["locals"]
    locals_[key("north", "session", 1, 42)]["global_id"] = None
    result = ground_view_snapshot(snapshot)
    assert result["pending_count"] == 1
    assert result["tracks"][0]["camera_ids"] == ["south"]
    other = {**locals_[key("south", "session", 1, 42)], "track_id": 99}
    locals_[key("south", "session", 1, 99)] = other
    assert ground_view_snapshot(snapshot)["tracks"] == []


def test_invalid_geometry_is_not_reported_as_coverage(snapshot):
    snapshot["report"]["cameras"][0]["image_to_ground"] = [[float("nan")]]
    result = ground_view_snapshot(snapshot)
    assert result["status"] == "unavailable"
    assert result["cameras"] == []


def test_reader_intersects_camera_scope(monkeypatch):
    calls = []
    reader = EvidenceReader(cameras=["north"])

    @contextmanager
    def connection():
        yield object()

    monkeypatch.setattr(reader, "connection", connection)
    monkeypatch.setattr("boxmot_platform.engine.monitoring.ground_view.read_ground_view",
                        lambda db, cameras, group: calls.append((cameras, group)) or {})
    assert reader.ground_view(["north", "south"], "yard") == {}
    assert calls == [(["north"], "yard")]
    reader.close()


def test_gateway_ground_view_is_read_only_without_calibration_editor():
    class Reader:
        def ground_view(self, cameras, group):
            if group == "outage":
                raise ConfigurationError("postgresql://password@private-db")
            return {"group_id": group, "cameras": cameras}

        def close(self):
            pass

    gateway = MonitorGateway({"north": "http://127.0.0.1:1"}, reader=Reader())
    try:
        assert gateway.calibration_request("GET", "/api/calibration/status") == {"enabled": False}
        assert gateway.read("/api/association/groups/yard/ground-view") == {"group_id": "yard", "cameras": ["north"]}
        with pytest.raises(ValueError):
            gateway.read("/api/association/groups/yard/ground-view?camera=north")
        with pytest.raises(ConnectionError, match="Ground view storage is unavailable"):
            gateway.read("/api/association/groups/outage/ground-view")
    finally:
        gateway.close()


def test_database_snapshot_scopes_and_fences_calibration_epochs(attribute_database, snapshot):
    from psycopg.types.json import Jsonb

    db = attribute_database
    ensure_schema(db)
    suffix = uuid4().hex[:8]
    group, version = f"ground-{suffix}", f"v-{suffix}"
    cameras = [f"north-{suffix}", f"south-{suffix}"]
    now = time.time()
    # Roll back fixture rows and the temporary singleton heartbeat together.
    with db.transaction(force_rollback=True):
        db.execute("INSERT INTO boxmot_attributes.calibration_groups(id,name,camera_ids,mode) "
                   "VALUES(%s,'Ground',%s,'overlapping')", (group, Jsonb(cameras)))
        for item, camera in zip(snapshot["document"]["cameras"], cameras):
            item["camera_id"] = camera
        for item, camera in zip(snapshot["report"]["cameras"], cameras):
            item["camera_id"] = camera
        db.execute("INSERT INTO boxmot_attributes.calibration_versions(id,group_id,label,status,document,report) "
                   "VALUES(%s,%s,'Test','valid',%s,%s)",
                   (version, group, Jsonb(snapshot["document"]), Jsonb(snapshot["report"])))
        db.execute("UPDATE boxmot_attributes.calibration_groups SET active_version=%s WHERE id=%s", (version, group))
        epoch = db.execute("INSERT INTO boxmot_attributes.calibration_history(group_id,version_id,action) "
                           "VALUES(%s,%s,'activate') RETURNING id", (group, version)).fetchone()["id"]
        state = {"format": 2, "group_id": group, "calibration_version": version, "calibration_epoch": epoch,
                 "streams": {key(cameras[0], "s", 1): {"sequence": 1, "observed_at": now}},
                 "locals": {}, "world_motion": {}}
        db.execute("INSERT INTO boxmot_attributes.association_states "
                   "(group_id,calibration_version,calibration_epoch,state) "
                   "VALUES(%s,%s,%s,%s)", (group, version, epoch, Jsonb(state)))
        db.execute("INSERT INTO boxmot_attributes.association_service(id,owner_id,status) "
                   "VALUES(1,'ground-test','running') "
                   "ON CONFLICT(id) DO UPDATE SET heartbeat=clock_timestamp()")
        assert read_ground_view(db, cameras, group)["status"] == "ready"
        with pytest.raises(KeyError):
            read_ground_view(db, cameras[:1], group)
        db.execute("INSERT INTO boxmot_attributes.calibration_history(group_id,version_id,action) "
                   "VALUES(%s,%s,'activate')", (group, version))
        result = read_ground_view(db, cameras, group)
        assert result["status"] == "unavailable"
        assert result["tracks"] == []
        db.execute("UPDATE boxmot_attributes.calibration_groups SET active_version=NULL WHERE id=%s", (group,))
        assert read_ground_view(db, cameras, group)["status"] == "uncalibrated"
