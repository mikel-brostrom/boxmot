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


def test_live_identity_proof_keeps_historical_intervals_unchanged(live_identity, attribute_database):
    from boxmot_platform.engine.association.store import read_track_assignments

    reader, cameras, identity, _, _ = live_identity
    snapshot = reader.live_assignments(cameras[0], cameras[0] + "-s", 1, [42])
    assert snapshot["calibration"] is not None
    rows = snapshot["assignments"]
    assert rows[42]["global_id"] == identity
    assert rows[42]["last_timestamp_s"] == 20
    assert "live_identity_confirmed" not in rows[42]
    later = reader.read(cameras[0], f"/viewer/frame?id={cameras[0]}-15")
    assert "live_identity_confirmed" not in later["frame"]["tracks"][0]["association"]
    assert read_track_assignments(attribute_database, cameras[0], cameras[0] + "-s", 1, [42], 21) == {}
    assert reader.live_assignments(cameras[0], "different-session", 1, [42])["assignments"] == {}
    assert reader.live_assignments(cameras[0], cameras[0] + "-s", 2, [42])["assignments"] == {}
    assert reader.live_assignments(cameras[0], cameras[0] + "-s", 1, [43])["assignments"] == {}
    reader.cameras = cameras[:1]
    assert reader.live_assignments(cameras[0], cameras[0] + "-s", 1, [42])["calibration"] is None
    assert reader.live_assignments(cameras[1], cameras[1] + "-s", 1, [42])["calibration"] is None


@pytest.mark.parametrize(
    "change", ["old_assignment", "future_assignment", "stale_worker", "worker_stopped", "no_worker"]
)
def test_live_identity_is_independent_of_motion_and_worker_health(live_identity, attribute_database, change):
    reader, cameras, identity, group, _ = live_identity
    db = attribute_database
    if change in {"old_assignment", "future_assignment"}:
        db.execute(
            "UPDATE boxmot_attributes.association_assignments SET last_seen=%s WHERE group_id=%s",
            (time.time() + (1 if change == "future_assignment" else -300), group),
        )
    elif change == "stale_worker":
        db.execute("UPDATE boxmot_attributes.association_service SET heartbeat=clock_timestamp()-interval '3 seconds'")
    elif change == "worker_stopped":
        db.execute("UPDATE boxmot_attributes.association_service SET status='standby'")
    else:
        db.execute("DELETE FROM boxmot_attributes.association_service WHERE id=1")
    rows = reader.live_assignments(cameras[0], cameras[0] + "-s", 1, [42])["assignments"]
    assert rows[42]["global_id"] == identity


@pytest.mark.parametrize("change", ["inactive", "epoch", "camera_removed", "invalid_report"])
def test_live_identity_excludes_inactive_or_changed_calibrations(live_identity, attribute_database, change):
    from psycopg.types.json import Jsonb

    reader, cameras, identity, group, version = live_identity
    db = attribute_database
    if change == "inactive":
        db.execute("UPDATE boxmot_attributes.calibration_groups SET active_version=NULL WHERE id=%s", (group,))
    elif change == "epoch":
        db.execute(
            "INSERT INTO boxmot_attributes.calibration_history(group_id,version_id,action) VALUES(%s,%s,'activate')",
            (group, version),
        )
    elif change == "camera_removed":
        db.execute(
            "UPDATE boxmot_attributes.calibration_groups SET camera_ids=%s WHERE id=%s", (Jsonb(cameras[1:]), group)
        )
    else:
        db.execute("UPDATE boxmot_attributes.calibration_versions SET report='{}' WHERE id=%s", (version,))
    snapshot = reader.live_assignments(cameras[0], cameras[0] + "-s", 1, [42])
    assert snapshot["assignments"] == {}
    if change != "epoch":
        assert snapshot["calibration"] is None
    # Historical evidence remains available after deactivation or epoch change.
    later = reader.read(cameras[0], f"/viewer/frame?id={cameras[0]}-15")
    assert later["frame"]["tracks"][0]["association"]["global_id"] == identity


def test_live_identity_queries_visible_ids_after_many_previous_tracks(live_identity, attribute_database):
    reader, cameras, _, group, _ = live_identity
    attribute_database.execute(
        """INSERT INTO boxmot_attributes.association_assignments
        (group_id,calibration_version,calibration_epoch,camera_id,session_id,generation,track_id,
         global_id,first_seen,last_seen,confirmed_at,first_timestamp_s,last_timestamp_s,confirmed_timestamp_s)
        SELECT group_id,calibration_version,calibration_epoch,camera_id,session_id,generation,new_track,
         'later-' || new_track,first_seen,last_seen,confirmed_at,
         first_timestamp_s,last_timestamp_s,confirmed_timestamp_s
        FROM boxmot_attributes.association_assignments CROSS JOIN generate_series(100,400) AS new_track
        WHERE group_id=%s AND camera_id=%s AND track_id=42""",
        (group, cameras[0]),
    )
    rows = reader.live_assignments(cameras[0], cameras[0] + "-s", 1, [400])["assignments"]
    assert list(rows) == [400]
    assert rows[400]["global_id"] == "later-400"


@pytest.mark.parametrize("same_global", [False, True])
def test_closed_and_rebound_local_track_keep_source_time_history_and_only_open_live_identity(
    live_identity, attribute_database, same_global
):
    """One local ID can describe separate people without rewriting its old evidence."""
    from psycopg.types.json import Jsonb

    reader, cameras, original, group, _ = live_identity
    db = attribute_database
    replacement = original if same_global else "replacement-" + original
    db.execute(
        "UPDATE boxmot_attributes.association_assignments SET ended_timestamp_s=20,last_timestamp_s=19 "
        "WHERE group_id=%s AND camera_id=%s", (group, cameras[0]),
    )
    assert reader.live_assignments(cameras[0], cameras[0] + "-s", 1, [42])["assignments"] == {}
    db.execute(
        """INSERT INTO boxmot_attributes.association_assignments
        (group_id,calibration_version,calibration_epoch,camera_id,session_id,generation,track_id,
         global_id,first_seen,last_seen,confirmed_at,first_timestamp_s,last_timestamp_s,confirmed_timestamp_s)
        SELECT group_id,calibration_version,calibration_epoch,camera_id,session_id,generation,track_id,
         %s,last_seen,last_seen,last_seen,20,30,25 FROM boxmot_attributes.association_assignments
        WHERE group_id=%s AND camera_id=%s""", (replacement, group, cameras[0]),
    )
    saved = db.execute("SELECT metadata FROM boxmot_attributes.frames WHERE id=%s", (cameras[0] + "-15",)).fetchone()
    for timestamp in (20, 24, 25, 30):
        metadata = {**saved["metadata"], "id": f"{cameras[0]}-{timestamp}", "timestamp_s": timestamp}
        db.execute(
            """INSERT INTO boxmot_attributes.frames(id,camera_id,seen,session,generation,observed,metadata,image,size)
            VALUES(%s,%s,%s,%s,1,%s,%s,%s,4)""",
            (metadata["id"], cameras[0], time.time(), cameras[0] + "-s", timestamp, Jsonb(metadata), b"jpeg"),
        )
    live = reader.live_assignments(cameras[0], cameras[0] + "-s", 1, [42])["assignments"][42]
    assert live["global_id"] == replacement and live["confirmed_timestamp_s"] == 25
    assert live["ended_timestamp_s"] is None
    expected = {5: None, 15: (original, 10), 20: None, 24: None, 25: (replacement, 25), 30: (replacement, 25)}
    for timestamp, identity in expected.items():
        frame = reader.read(cameras[0], f"/viewer/frame?id={cameras[0]}-{timestamp}")["frame"]
        assignment = frame["tracks"][0]["association"]
        assert ((assignment["global_id"], assignment["confirmed_timestamp_s"]) if assignment else None) == identity
    history = reader.read(cameras[0], f"/viewer/search?session={cameras[0]}-s&generation=1&track=42")["observations"]
    assert len(history) == len(expected)
    for observation in history:
        assignment = observation["association"]
        assert ((assignment["global_id"], assignment["confirmed_timestamp_s"]) if assignment else None) == expected[
            observation["timestamp_s"]
        ]
    members = reader.association_identity(cameras, replacement)["members"]
    own = [member for member in members if member["camera_id"] == cameras[0]]
    assert {(member["confirmed_timestamp_s"], member["frame_id"]) for member in own} == (
        {(10, cameras[0] + "-15"), (25, cameras[0] + "-30")} if same_global else {(25, cameras[0] + "-30")}
    )
