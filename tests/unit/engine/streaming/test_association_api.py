"""Historical identities remain scoped, source-time correct and useful offline."""

import time
from uuid import uuid4

import pytest
from boxmot_platform.attributes.database import ensure_schema
from boxmot_platform.engine.monitoring.archive import EvidenceReader
from boxmot_platform.engine.monitoring.server import MonitorGateway


@pytest.fixture
def identity_db(attribute_database):
    from psycopg.types.json import Jsonb

    db = attribute_database
    ensure_schema(db)
    suffix = uuid4().hex[:10]
    cameras = ["as-a-" + suffix, "as-b-" + suffix]
    group, version = "api-" + suffix, "ver-" + suffix
    identity = "global-" + suffix
    now = time.time()
    db.execute(
        "INSERT INTO boxmot_attributes.calibration_groups(id,name,camera_ids) VALUES(%s,'test',%s)",
        (group, Jsonb(cameras)),
    )
    db.execute(
        """INSERT INTO boxmot_attributes.calibration_versions(id,group_id,label,status,document,report)
                  VALUES(%s,%s,'test','valid','{}','{}')""",
        (version, group),
    )
    for camera in cameras:
        db.execute(
            """INSERT INTO boxmot_attributes.association_assignments
                   (group_id,calibration_version,calibration_epoch,camera_id,session_id,generation,track_id,
                    global_id,first_seen,last_seen,confirmed_at,first_timestamp_s,last_timestamp_s,confirmed_timestamp_s)
                   VALUES(%s,%s,1,%s,%s,1,42,%s,%s,%s,%s,0,20,10)""",
            (group, version, camera, camera + "-s", identity, now - 20, now, now - 10),
        )
        for timestamp in (5, 15):
            track = {"track_id": 42, "class_id": 0, "geometry_mode": "aabb", "geometry": [1, 2, 3, 4], "score": 0.9}
            metadata = {
                "id": f"{camera}-{timestamp}",
                "camera_id": camera,
                "session_id": camera + "-s",
                "generation": 1,
                "timestamp_s": timestamp,
                "sample_id": f"sample-{timestamp}",
                "captured_at_unix_s": now - 20 + timestamp,
                "tracks": [track],
            }
            db.execute(
                """INSERT INTO boxmot_attributes.frames
                       (id,camera_id,seen,session,generation,observed,metadata,image,size)
                       VALUES(%s,%s,%s,%s,1,%s,%s,%s,4)""",
                (
                    metadata["id"],
                    camera,
                    metadata["captured_at_unix_s"],
                    camera + "-s",
                    timestamp,
                    Jsonb(metadata),
                    b"jpeg",
                ),
            )
    reader = EvidenceReader()
    yield reader, cameras, identity, now
    reader.close()
    db.execute("DELETE FROM boxmot_attributes.frames WHERE camera_id=ANY(%s)", (cameras,))
    db.execute("DELETE FROM boxmot_attributes.calibration_groups WHERE id=%s", (group,))


def test_frame_and_search_mappings_start_at_confirmation(identity_db):
    reader, cameras, identity, _ = identity_db
    early = reader.read(cameras[0], f"/viewer/frame?id={cameras[0]}-5")
    later = reader.read(cameras[0], f"/viewer/frame?id={cameras[0]}-15")
    assert early["frame"]["tracks"][0]["association"] is None
    assert later["frame"]["tracks"][0]["association"]["global_id"] == identity
    history = reader.read(cameras[0], f"/viewer/search?session={cameras[0]}-s&generation=1&track=42")
    assert history["observations"][0]["association"]["global_id"] == identity
    assert history["observations"][1]["association"] is None


def test_global_identity_scope_and_retained_frame_links(identity_db):
    reader, cameras, identity, _ = identity_db
    assert reader.association_identity(cameras[:1], identity)["members"] == []
    result = reader.association_identity(cameras, identity)
    assert len(result["members"]) == 2
    assert {row["frame_id"] for row in result["members"]} == {camera + "-15" for camera in cameras}
    gateway = MonitorGateway({camera: "http://127.0.0.1:1" for camera in cameras}, reader=reader)
    try:
        assert len(gateway.read(f"/api/association/identities/{identity}")["members"]) == 2
        assert isinstance(gateway.read("/api/association/status")["available"], bool)
        with pytest.raises(ValueError):
            gateway.read(f"/api/association/identities/{identity}?camera={cameras[0]}")
    finally:
        gateway.close()


def test_frames_and_history_hide_groups_outside_monitor_scope(identity_db):
    _, cameras, _, _ = identity_db
    reader = EvidenceReader(cameras=cameras[:1])
    try:
        frame = reader.read(cameras[0], f"/viewer/frame?id={cameras[0]}-15")["frame"]
        assert frame["tracks"][0]["association"] is None
        history = reader.read(cameras[0], f"/viewer/search?session={cameras[0]}-s&generation=1&track=42")
        assert all(item["association"] is None for item in history["observations"])
    finally:
        reader.close()


@pytest.fixture
def live_identity(identity_db, attribute_database):
    """Activate the fixture's calibration and publish a fresh worker heartbeat."""
    reader, cameras, identity, _ = identity_db
    db = attribute_database
    record = db.execute(
        "SELECT group_id,calibration_version FROM boxmot_attributes.association_assignments WHERE camera_id=%s",
        (cameras[0],),
    ).fetchone()
    group, version = record["group_id"], record["calibration_version"]
    db.execute("UPDATE boxmot_attributes.calibration_groups SET active_version=%s WHERE id=%s", (version, group))
    db.execute("UPDATE boxmot_attributes.calibration_versions SET report='{\"accepted\":true}' WHERE id=%s", (version,))
    epoch = db.execute(
        "INSERT INTO boxmot_attributes.calibration_history(group_id,version_id,action) "
        "VALUES(%s,%s,'activate') RETURNING id",
        (group, version),
    ).fetchone()["id"]
    db.execute(
        "UPDATE boxmot_attributes.association_assignments SET calibration_epoch=%s WHERE group_id=%s", (epoch, group)
    )
    db.execute(
        """INSERT INTO boxmot_attributes.association_service(id,owner_id,status) VALUES(1,%s,'running')
        ON CONFLICT(id) DO UPDATE SET owner_id=excluded.owner_id,status='running',heartbeat=clock_timestamp()""",
        (identity,),
    )
    try:
        yield reader, cameras, identity, group, version
    finally:
        db.execute("DELETE FROM boxmot_attributes.association_service WHERE owner_id=%s", (identity,))


def test_live_assignment_has_bounded_lead_without_changing_historical_frames(live_identity):
    reader, cameras, identity, _, _ = live_identity
    rows = reader.live_assignments(cameras[0], cameras[0] + "-s", 1)
    assert rows[42]["global_id"] == identity
    assert rows[42]["last_timestamp_s"] == 20
    assert rows[42]["live_valid_until_timestamp_s"] == 21
    assert rows[42]["_live_expires_at"] <= time.time() + 2.0
    later = reader.read(cameras[0], f"/viewer/frame?id={cameras[0]}-15")
    assert "live_valid_until_timestamp_s" not in later["frame"]["tracks"][0]["association"]
    assert reader.live_assignments(cameras[0], "different-session", 1) == {}
    assert reader.live_assignments(cameras[0], cameras[0] + "-s", 2) == {}
    reader.cameras = cameras[:1]
    assert reader.live_assignments(cameras[0], cameras[0] + "-s", 1) == {}


@pytest.mark.parametrize(
    "change", ["stale_assignment", "future_assignment", "stale_worker", "worker_stopped", "inactive", "epoch"]
)
def test_live_assignment_excludes_stale_workers_and_inactive_epochs(live_identity, attribute_database, change):
    reader, cameras, identity, group, version = live_identity
    db = attribute_database
    if change in {"stale_assignment", "future_assignment"}:
        db.execute(
            "UPDATE boxmot_attributes.association_assignments SET last_seen=%s WHERE group_id=%s",
            (time.time() + (1 if change == "future_assignment" else -3), group),
        )
    elif change == "stale_worker":
        db.execute("UPDATE boxmot_attributes.association_service SET heartbeat=clock_timestamp()-interval '3 seconds'")
    elif change == "worker_stopped":
        db.execute("UPDATE boxmot_attributes.association_service SET status='standby'")
    elif change == "inactive":
        db.execute("UPDATE boxmot_attributes.calibration_groups SET active_version=NULL WHERE id=%s", (group,))
    else:
        db.execute(
            "INSERT INTO boxmot_attributes.calibration_history(group_id,version_id,action) VALUES(%s,%s,'activate')",
            (group, version),
        )
    assert reader.live_assignments(cameras[0], cameras[0] + "-s", 1) == {}
    # Historical evidence remains available after deactivation or epoch change.
    later = reader.read(cameras[0], f"/viewer/frame?id={cameras[0]}-15")
    assert later["frame"]["tracks"][0]["association"]["global_id"] == identity
