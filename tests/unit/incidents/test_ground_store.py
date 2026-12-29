"""PostgreSQL scope, revision, restart and atomic worker contracts for ground rules."""

from __future__ import annotations

import json
import time
from uuid import uuid4

import pytest
from boxmot_platform.attributes.database import ensure_schema
from boxmot_platform.engine.incidents.ground_api import ground_incident_request
from boxmot_platform.engine.incidents.ground_store import (
    GroundIncidentBatch,
    GroundIncidentStore,
)
from boxmot_platform.engine.incidents.store import IncidentConflict, IncidentStore

from tests.unit.incidents.test_ground import zone


@pytest.fixture
def ground_workspace(attribute_database):
    from psycopg.types.json import Jsonb

    db = attribute_database
    ensure_schema(db)
    suffix = uuid4().hex[:8]
    group_id, version = f"ground-{suffix}", f"v-{suffix}"
    cameras = [f"north-{suffix}", f"south-{suffix}"]
    db.execute(
        "INSERT INTO boxmot_attributes.calibration_groups(id,name,camera_ids,mode) "
        "VALUES(%s,'Ground',%s,'overlapping')",
        (group_id, Jsonb(cameras)),
    )
    db.execute(
        "INSERT INTO boxmot_attributes.calibration_versions(id,group_id,label,status,document,report) "
        "VALUES(%s,%s,'Test','valid',%s,%s)",
        (version, group_id, Jsonb({}), Jsonb({"accepted": True})),
    )
    db.execute("UPDATE boxmot_attributes.calibration_groups SET active_version=%s WHERE id=%s", (version, group_id))
    epoch = db.execute(
        "INSERT INTO boxmot_attributes.calibration_history(group_id,version_id,action) "
        "VALUES(%s,%s,'activate') RETURNING id",
        (group_id, version),
    ).fetchone()["id"]
    incident_store = IncidentStore("BOXMOT_ATTRIBUTES_DATABASE_URL")
    store = GroundIncidentStore(incident_store)
    group = {"id": group_id, "active_version": version, "epoch": epoch}
    try:
        yield db, incident_store, store, group, cameras
    finally:
        incident_store.close()
        db.execute("DELETE FROM boxmot_attributes.calibration_groups WHERE id=%s", (group_id,))


def body(group, kind="dwell", **changes):
    result = zone(kind, **changes)
    for key in ("group_id", "revision"):
        result.pop(key)
    return {**result, "calibration_version": group["active_version"], "calibration_epoch": group["epoch"]}


def observed(group, cameras, at, x=0):
    def key(*parts):
        return json.dumps(parts, separators=(",", ":"))

    return {
        "format": 2,
        "group_id": group["id"],
        "calibration_version": group["active_version"],
        "calibration_epoch": group["epoch"],
        "watermark": at,
        "streams": {key(camera, "s", 1): {"observed_at": at, "sequence": int(at * 100)} for camera in cameras},
        "locals": {
            key(camera, "s", 1, 1): {
                "camera_id": camera,
                "session_id": "s",
                "generation": 1,
                "track_id": 1,
                "sequence": int(at * 100),
                "last_seen": at,
                "global_id": "global-one",
            }
            for camera in cameras
        },
        "world_motion": {"global-one": {"mean": [x, 0, 0, 0], "observed_at": at}},
    }


def test_scope_revision_calibration_and_persistence(ground_workspace):
    db, incident, store, group, cameras = ground_workspace
    original = store.save_zone(group["id"], cameras, body(group))
    assert original["polygon"][0] == [-2, -2]
    assert GroundIncidentStore(incident).list_zones(group["id"], cameras) == [original]
    with pytest.raises(KeyError):
        store.list_zones(group["id"], cameras[:1])
    with pytest.raises(IncidentConflict):
        store.save_zone(group["id"], cameras, body(group))
    updated = store.save_zone(
        group["id"], cameras, {**body(group), "revision": original["revision"], "name": "Changed"}
    )
    assert updated["revision"] > original["revision"]
    with pytest.raises(IncidentConflict):
        store.delete_zone(group["id"], cameras, original["id"], original["revision"])
    db.execute(
        "INSERT INTO boxmot_attributes.calibration_history(group_id,version_id,action) VALUES(%s,%s,'activate')",
        (group["id"], group["active_version"]),
    )
    with pytest.raises(IncidentConflict, match="calibration"):
        store.save_zone(group["id"], cameras, {**body(group), "revision": updated["revision"]})
    assert store.list_zones(group["id"], cameras)[0]["calibration_epoch"] == original["calibration_epoch"]
    store.delete_zone(group["id"], cameras, updated["id"], updated["revision"])
    assert store.list_zones(group["id"], cameras) == []


def test_worker_restart_progress_and_acknowledgement_are_durable(ground_workspace):
    db, incident, store, group, cameras = ground_workspace
    saved = store.save_zone(group["id"], cameras, body(group))
    now = time.time() - 1.1
    for at in (now, now + 1):
        with db.transaction():
            batch = GroundIncidentBatch(db, group)
            batch.observe(observed(group, cameras, at), {"observed_at": at})
            batch.finish()
    (event,) = store.list_events(group["id"], cameras)
    assert event["global_id"] == "global-one"
    assert event["camera_ids"] == cameras
    assert event["visit_dwell_seconds"] == 1
    with db.transaction():
        batch = GroundIncidentBatch(db, group)
        batch.observe(observed(group, cameras, now + 1.1, x=1), {"observed_at": now + 1.1})
        batch.finish()
    updated = store.event(group["id"], cameras, event["id"])
    assert updated["support_point"] == [0, 0]
    assert updated["visit_dwell_seconds"] == pytest.approx(1.1)
    assert updated["zone"] == saved
    assert store.needs_review_counts(cameras) == {group["id"]: 1}
    assert store.needs_review_counts(cameras[:1]) == {}
    with pytest.raises(KeyError):
        store.event(group["id"], cameras[:1], event["id"], acknowledge=True)
    acknowledged = store.event(group["id"], cameras, event["id"], acknowledge=True)
    assert acknowledged["acknowledged_at"]
    assert store.event(group["id"], cameras, event["id"], acknowledge=True) == acknowledged
    assert store.list_events(group["id"], cameras) == []
    assert len(store.list_events(group["id"], cameras, state="reviewed", incident_type="dwell")) == 1
    assert store.analytics(group["id"], cameras)["rules"][0]["count"] == 1
    store.save_zone(group["id"], cameras, {**body(group), "revision": saved["revision"], "enabled": False})
    assert store.event(group["id"], cameras, event["id"])["visit_status"] == "interrupted"
    assert store.analytics(group["id"], cameras)["rules"] == []


def test_transaction_rollback_drops_events_and_state_together(ground_workspace):
    db, incident, store, group, cameras = ground_workspace
    store.save_zone(group["id"], cameras, body(group, "region_entry"))
    now = time.time() - 1
    with db.transaction(force_rollback=True):
        batch = GroundIncidentBatch(db, group)
        batch.observe(observed(group, cameras, now, x=3), {"observed_at": now})
        batch.observe(observed(group, cameras, now + 1), {"observed_at": now + 1})
        batch.finish()
        assert (
            db.execute(
                "SELECT count(*) AS n FROM boxmot_attributes.ground_incidents WHERE group_id=%s", (group["id"],)
            ).fetchone()["n"]
            == 1
        )
    assert store.list_events(group["id"], cameras) == []
    assert store.analytics(group["id"], cameras)["observed_at"] is None


def test_route_validation_and_real_scoped_crud(ground_workspace):
    _db, incident, _store, group, cameras = ground_workspace
    request = lambda method, path, payload=None: ground_incident_request(incident, cameras, method, path, payload)
    path = "/api/incidents/ground-zones"
    created = request("POST", path, {"group_id": group["id"], **body(group)})["zone"]
    assert request("GET", path + "?group=" + group["id"]) == {"zones": [created]}
    for suffix in ("?camera=north", "?group=a&group=b", "?group=" + group["id"] + "&x=1"):
        with pytest.raises(ValueError):
            request("GET", path + suffix)
    with pytest.raises(ValueError):
        request("POST", path + "?group=" + group["id"], body(group))
    assert request("POST", path + "/door/delete", {"group_id": group["id"], "revision": created["revision"]}) == {
        "deleted": True
    }


def test_real_association_worker_evaluates_every_frame_and_commits_one_global_event(ground_workspace):
    from boxmot_platform.engine.association.store import AssociationWorker
    from boxmot_platform.engine.config.association import AssociationConfig
    from psycopg.types.json import Jsonb

    from tests.unit.association.test_engine import calibration, frame

    db, _incident, store, group, cameras = ground_workspace
    calibrated = calibration()
    for index, camera in enumerate(cameras):
        calibrated["document"]["cameras"][index]["camera_id"] = camera
        calibrated["report"]["cameras"][index]["camera_id"] = camera
    db.execute(
        "UPDATE boxmot_attributes.calibration_versions SET document=%s,report=%s WHERE id=%s",
        (Jsonb(calibrated["document"]), Jsonb(calibrated["report"]), group["active_version"]),
    )
    store.save_zone(group["id"], cameras, body(group, polygon=[[0, 0], [10, 0], [10, 10], [0, 10]]))
    start = time.time() - 2.5
    for sequence in range(13):
        for camera in cameras:
            item = frame(camera, sequence, observed_at=start + sequence * 0.2)
            db.execute(
                """INSERT INTO boxmot_attributes.association_observations
                       (group_id,calibration_version,calibration_epoch,camera_id,session_id,generation,sequence,
                        observed_at,payload,size) VALUES(%s,%s,%s,%s,%s,1,%s,%s,%s,1024)""",
                (
                    group["id"],
                    group["active_version"],
                    group["epoch"],
                    camera,
                    item["session_id"],
                    sequence,
                    item["observed_at"],
                    Jsonb(item),
                ),
            )
    worker = AssociationWorker(AssociationConfig(reorder_delay_s=0))
    try:
        assert worker.step()["processed"] == 26
    finally:
        worker.close()
    events = store.list_events(group["id"], cameras)
    assert len(events) == 1
    assert events[0]["camera_ids"] == cameras
    assert events[0]["dwell_seconds"] >= 1
    analytics = store.analytics(group["id"], cameras)
    assert analytics["status"] == "ready"
    assert analytics["rules"][0]["count"] == 1
    worker = AssociationWorker(AssociationConfig(reorder_delay_s=0))
    try:
        assert worker.step()["processed"] == 0
    finally:
        worker.close()
    assert store.list_events(group["id"], cameras) == events
    db.execute("DELETE FROM boxmot_attributes.association_service")


def test_retention_and_stale_visit_cleanup_do_not_change_evidence(ground_workspace):
    from boxmot_platform.engine.incidents.ground_store import prune_ground_incidents
    from psycopg.types.json import Jsonb

    db, _incident, store, group, cameras = ground_workspace
    payload = {
        "id": "old",
        "type": "dwell",
        "calibration_version": group["active_version"],
        "calibration_epoch": group["epoch"],
        "support_point": [2, 3],
        "visit_status": "active",
        "visit_last_seen_at_unix_s": time.time() - 3,
        "visit_dwell_seconds": 4,
    }
    db.execute(
        "INSERT INTO boxmot_attributes.ground_incidents(group_id,id,payload,size) VALUES(%s,'old',%s,100)",
        (group["id"], Jsonb(payload)),
    )
    with db.transaction():
        prune_ground_incidents(db, group["id"])
    event = store.event(group["id"], cameras, "old")
    assert event["visit_status"] == "interrupted"
    assert event["visit_dwell_seconds"] == 4
    assert event["support_point"] == [2, 3]
    db.execute(
        "UPDATE boxmot_attributes.ground_incidents SET created_at=clock_timestamp()-interval '31 days' "
        "WHERE group_id=%s",
        (group["id"],),
    )
    with db.transaction():
        assert prune_ground_incidents(db, group["id"]) == 1
    assert store.list_events(group["id"], cameras) == []
    db.execute(
        """INSERT INTO boxmot_attributes.ground_incidents(group_id,id,payload,size)
               SELECT %s,n::text,'{}'::jsonb,100 FROM generate_series(1,5002) n""",
        (group["id"],),
    )
    with db.transaction():
        assert prune_ground_incidents(db, group["id"]) == 2
    db.execute("UPDATE boxmot_attributes.ground_incidents SET size=16777217 WHERE group_id=%s", (group["id"],))
    with db.transaction():
        assert prune_ground_incidents(db, group["id"]) == 5000


def test_existing_schema_13_upgrade_preserves_camera_and_ground_independent_data(ground_workspace):
    db, _incident, store, group, cameras = ground_workspace
    with db.transaction(force_rollback=True):
        db.execute(
            "DROP TABLE boxmot_attributes.ground_incidents,boxmot_attributes.ground_incident_states,"
            "boxmot_attributes.ground_incident_zones"
        )
        db.execute("COMMENT ON SCHEMA boxmot_attributes IS 'boxmot_attributes:13'")
        ensure_schema(db, upgrade=True)
        assert (
            db.execute("SELECT id FROM boxmot_attributes.calibration_groups WHERE id=%s", (group["id"],)).fetchone()[
                "id"
            ]
            == group["id"]
        )
        assert db.execute("SELECT count(*) AS n FROM boxmot_attributes.ground_incident_zones").fetchone()["n"] == 0
    assert store.list_zones(group["id"], cameras) == []


def test_multiple_source_frames_coalesce_to_one_event_write(ground_workspace):
    db, _incident, store, group, cameras = ground_workspace
    store.save_zone(group["id"], cameras, body(group))

    class CountWrites:
        def __init__(self):
            self.inserts = 0

        def execute(self, query, values=None):
            self.inserts += query.startswith("INSERT INTO boxmot_attributes.ground_incidents(")
            return db.execute(query, values)

    writes = CountWrites()
    now = time.time() - 1.8
    with db.transaction():
        batch = GroundIncidentBatch(writes, group)
        for index in range(10):
            at = now + index * 0.2
            batch.observe(observed(group, cameras, at), {"observed_at": at})
        assert writes.inserts == 0
        batch.finish()
        assert writes.inserts == 1
    (event,) = store.list_events(group["id"], cameras)
    assert event["dwell_seconds"] == pytest.approx(1.0)
    assert event["visit_dwell_seconds"] == pytest.approx(1.8)


def test_over_capacity_ground_batch_publishes_no_partial_alerts(ground_workspace, monkeypatch):
    from boxmot_platform.engine.incidents import ground_store

    db, _incident, store, group, cameras = ground_workspace
    store.save_zone(group["id"], cameras, body(group))
    store.save_zone(group["id"], cameras, {**body(group), "id": "second"})
    monkeypatch.setattr(ground_store, "MAX_PENDING_EVENTS", 1)
    now = time.time() - 1
    with db.transaction():
        batch = GroundIncidentBatch(db, group)
        batch.observe(observed(group, cameras, now), {"observed_at": now})
        batch.observe(observed(group, cameras, now + 1), {"observed_at": now + 1})
        batch.finish()
    assert store.list_events(group["id"], cameras) == []
    analytics = store.analytics(group["id"], cameras)
    assert analytics["status"] == "capacity_limited"
    assert all(rule["count"] is None and rule["capacity_limited"] for rule in analytics["rules"])


def test_concurrent_rule_replacements_only_accept_one_reviewed_revision(ground_workspace):
    from concurrent.futures import ThreadPoolExecutor

    _db, _incident, store, group, cameras = ground_workspace
    saved = store.save_zone(group["id"], cameras, body(group))

    def replace(name):
        try:
            return store.save_zone(group["id"], cameras, {**body(group), "revision": saved["revision"], "name": name})
        except IncidentConflict:
            return None

    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(replace, ["First", "Second"]))
    assert len([result for result in results if result is not None]) == 1
    assert store.list_zones(group["id"], cameras)[0]["name"] in {"First", "Second"}


def test_old_queued_sources_cannot_manufacture_current_alerts(ground_workspace):
    db, _incident, store, group, cameras = ground_workspace
    store.save_zone(group["id"], cameras, body(group))
    now = time.time()
    with db.transaction():
        batch = GroundIncidentBatch(db, group)
        for at in (now - 5, now - 4, now - 3, now):
            batch.observe(observed(group, cameras, at), {"observed_at": at})
        batch.finish()
    assert store.list_events(group["id"], cameras) == []
    metrics = store.analytics(group["id"], cameras)
    assert metrics["status"] == "ready"
    assert metrics["rules"][0]["max_dwell_seconds"] == 0


def test_stale_interruptions_share_the_progress_buffer_bound(ground_workspace, monkeypatch):
    from boxmot_platform.engine.incidents import ground_store

    db, _incident, store, group, cameras = ground_workspace
    store.save_zone(group["id"], cameras, body(group))
    store.save_zone(group["id"], cameras, {**body(group), "id": "second"})
    now = time.time() - 1
    with db.transaction():
        batch = GroundIncidentBatch(db, group)
        batch.observe(observed(group, cameras, now), {"observed_at": now})
        batch.observe(observed(group, cameras, now + 1), {"observed_at": now + 1})
        batch.finish()
    assert len(store.list_events(group["id"], cameras)) == 2
    monkeypatch.setattr(ground_store, "MAX_PENDING_PROGRESS", 1)
    with db.transaction():
        batch = GroundIncidentBatch(db, group)
        batch.now += 3  # Model a paused consumer resuming an old source queue.
        batch.observe(observed(group, cameras, now + 1.1), {"observed_at": now + 1.1})
        assert batch.capacity_limited
        assert batch.progress == {}
        batch.finish()
    assert all(event["visit_status"] == "interrupted" for event in store.list_events(group["id"], cameras))
