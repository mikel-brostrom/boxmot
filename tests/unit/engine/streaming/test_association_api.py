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
