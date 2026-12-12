"""Real PostgreSQL queue fencing, atomic replay, calibration epochs and retention."""

from __future__ import annotations

import time
from uuid import uuid4

import pytest
from boxmot_platform.attributes.database import ensure_schema, prune_association
from boxmot_platform.attributes.streams import CameraLease, OwnershipLost
from boxmot_platform.engine.association.store import (
    AssociationStore,
    AssociationWorker,
    read_association_status,
    read_track_assignments,
)
from boxmot_platform.engine.config.association import AssociationConfig


class RecordingEngine:
    """Deterministic association substitute to isolate database contracts."""

    def process(self, state, observations, calibration):
        count = state.get("count", 0) + len(observations)
        assignments = []
        for item in observations:
            for track in item["tracks"]:
                assignments.append(
                    {
                        "group_id": calibration["group_id"],
                        "calibration_version": calibration["version_id"],
                        "camera_id": item["camera_id"],
                        "session_id": item["session_id"],
                        "generation": item["generation"],
                        "track_id": track["track_id"],
                        "global_id": "global-" + str(calibration["epoch"]),
                        "first_seen": item["observed_at"],
                        "last_seen": item["observed_at"],
                        "confirmed_at": item["observed_at"],
                        "first_timestamp_s": item["timestamp_s"],
                        "last_timestamp_s": item["timestamp_s"],
                        "confirmed_timestamp_s": item["timestamp_s"],
                    }
                )
        return {"count": count}, assignments, {"assignments": len(assignments)}


@pytest.fixture
def setup(attribute_database):
    db = attribute_database
    ensure_schema(db)
    camera, session, group, version = ["test-" + uuid4().hex for _ in range(4)]
    lease = CameraLease(camera, "BOXMOT_ATTRIBUTES_DATABASE_URL")
    db.execute(
        "INSERT INTO boxmot_attributes.runs(run_id,model,backend,camera_id,owner_id,epoch) "
        "VALUES (%s,'fake','vllm',%s,%s,%s)",
        (session, camera, lease.owner_id, lease.epoch),
    )
    db.execute(
        "INSERT INTO boxmot_attributes.calibration_groups(id,name,camera_ids) "
        "VALUES (%s,'test',jsonb_build_array(%s::text))",
        (group, camera),
    )
    db.execute(
        "INSERT INTO boxmot_attributes.calibration_versions(id,group_id,label,status,document,report) "
        "VALUES (%s,%s,'test','valid','{}','{\"accepted\":true}')",
        (version, group),
    )
    db.execute("UPDATE boxmot_attributes.calibration_groups SET active_version=%s WHERE id=%s", (version, group))
    db.execute(
        "INSERT INTO boxmot_attributes.calibration_history(group_id,version_id,action) VALUES (%s,%s,'activate')",
        (group, version),
    )
    store = AssociationStore("BOXMOT_ATTRIBUTES_DATABASE_URL")
    workers = []
    config = AssociationConfig(reorder_delay_s=0, max_lag_s=30)

    def worker(**kwargs):
        obj = AssociationWorker(config, engine=kwargs.pop("engine", RecordingEngine()))
        workers.append(obj)
        return obj

    def observation(sequence=1, **changes):
        return {
            "camera_id": camera,
            "session_id": session,
            "generation": 1,
            "sequence": sequence,
            "observed_at": time.time() - 0.1,
            "timestamp_s": float(sequence),
            "timing_uncertainty_s": 0.1,
            "clock_source": "decoder_receipt",
            "width": 640,
            "height": 480,
            "tracks": [
                {"track_id": 1, "class_id": 0, "confidence": 0.9, "geometry": [10, 10, 20, 20], "geometry_mode": "aabb"}
            ],
            **changes,
        }

    def publish(sequence=1, limits=None, **changes):
        return store.publish(
            observation(sequence, **changes),
            ownership=lease,
            limits=limits or {"max_queue_rows": 100, "max_queue_bytes": 100000, "max_lag_s": 30},
        )

    yield {
        "db": db,
        "camera": camera,
        "session": session,
        "group": group,
        "version": version,
        "lease": lease,
        "store": store,
        "worker": worker,
        "observation": observation,
        "publish": publish,
    }
    for item in workers:
        item.close()
    store.close()
    lease.close()
    db.execute("DELETE FROM boxmot_attributes.calibration_groups WHERE id=%s", (group,))
    db.execute("DELETE FROM boxmot_attributes.runs WHERE run_id=%s", (session,))
    db.execute("DELETE FROM boxmot_attributes.camera_leases WHERE camera_id=%s", (camera,))
    db.execute("DELETE FROM boxmot_attributes.association_service")


def count(setup, table):
    return setup["db"].execute(f"SELECT count(*) AS n FROM boxmot_attributes.{table}").fetchone()["n"]


def test_queue_deduplication_survives_consumption_and_worker_restart(setup):
    assert setup["publish"]()["queued"] == 1
    worker = setup["worker"]()
    assert worker.step()["processed"] == 1
    assert setup["publish"]()["reason"] == "duplicate"
    assert count(setup, "association_observations") == 0
    worker.close()
    assert setup["publish"](2)["queued"] == 1
    assert setup["worker"]().step()["processed"] == 1
    state = (
        setup["db"]
        .execute("SELECT state FROM boxmot_attributes.association_states WHERE group_id=%s", (setup["group"],))
        .fetchone()["state"]
    )
    assert state["count"] == 2
    assert count(setup, "association_assignments") == 1


def test_crash_after_assignment_rolls_back_state_and_ack(setup, monkeypatch):
    setup["publish"]()
    worker = setup["worker"]()
    original = worker._assignments

    def fail(assignments, epoch):
        original(assignments, epoch)
        raise RuntimeError("injected crash before commit")

    monkeypatch.setattr(worker, "_assignments", fail)
    with pytest.raises(RuntimeError, match="injected crash"):
        worker.step()
    assert count(setup, "association_observations") == 1
    assert count(setup, "association_assignments") == 0
    assert count(setup, "association_states") == 0
    worker.close()
    assert setup["worker"]().step()["processed"] == 1
    assert count(setup, "association_assignments") == 1


def test_standby_cannot_process_until_owner_connection_closes(setup):
    leader, standby = setup["worker"](), setup["worker"]()
    assert leader.acquire()
    setup["publish"]()
    assert standby.step()["status"] == "standby"
    assert count(setup, "association_observations") == 1
    leader.close()
    deadline = time.monotonic() + 3
    while not standby.acquire() and time.monotonic() < deadline:
        time.sleep(0.02)
    assert standby.step()["processed"] == 1


def test_publish_fences_expired_camera_and_ended_session(setup):
    setup["db"].execute("UPDATE boxmot_attributes.runs SET state='stopped' WHERE run_id=%s", (setup["session"],))
    with pytest.raises(OwnershipLost, match="session"):
        setup["publish"]()
    setup["db"].execute("UPDATE boxmot_attributes.runs SET state='active' WHERE run_id=%s", (setup["session"],))
    setup["db"].execute(
        "UPDATE boxmot_attributes.camera_leases SET epoch=epoch+1 WHERE camera_id=%s", (setup["camera"],)
    )
    with pytest.raises(OwnershipLost, match="ownership"):
        setup["publish"]()
    assert count(setup, "association_observations") == 0


def test_queue_limits_evict_oldest_and_disclose_drops(setup):
    limits = {"max_queue_rows": 2, "max_queue_bytes": 100000, "max_lag_s": 30}
    for index in range(1, 4):
        result = setup["publish"](index, limits=limits)
    assert result == {"queued": 1, "dropped": 1, "reason": "queued"}
    assert [
        r["sequence"]
        for r in setup["db"].execute("SELECT sequence FROM boxmot_attributes.association_observations ORDER BY id")
    ] == [2, 3]
    limits["max_queue_bytes"] = 1
    assert setup["publish"](4, limits=limits)["reason"] == "queue_size"
    assert count(setup, "association_observations") == 2
    assert setup["publish"](5, observed_at=time.time() - 100)["reason"] == "invalid_time"


def test_calibration_reactivation_resets_state_preserves_history_and_drops_old_queue(setup):
    worker = setup["worker"]()
    setup["publish"]()
    worker.step()
    first = read_track_assignments(setup["db"], setup["camera"], setup["session"], 1, [1], 1)[1]
    setup["publish"](2)
    setup["db"].execute(
        "INSERT INTO boxmot_attributes.calibration_history(group_id,version_id,action) VALUES (%s,%s,'activate')",
        (setup["group"], setup["version"]),
    )
    setup["publish"](3)
    result = worker.step()
    assert result["stale_dropped"] == 1 and result["processed"] == 1
    assert count(setup, "association_assignments") == 2
    later = read_track_assignments(setup["db"], setup["camera"], setup["session"], 1, [1], 3)[1]
    assert first["global_id"] != later["global_id"]
    assert read_track_assignments(setup["db"], setup["camera"], setup["session"], 1, [1], 2) == {}
    state = (
        setup["db"]
        .execute("SELECT state FROM boxmot_attributes.association_states WHERE group_id=%s", (setup["group"],))
        .fetchone()["state"]
    )
    assert state["count"] == 1


def test_invalidation_stops_consumption_and_publication(setup):
    setup["publish"]()
    setup["db"].execute(
        "UPDATE boxmot_attributes.calibration_groups SET active_version=NULL WHERE id=%s", (setup["group"],)
    )
    assert setup["worker"]().step()["status"] == "waiting_for_calibration"
    assert count(setup, "association_observations") == 0
    assert setup["publish"](2)["reason"] == "no_calibration"


def test_reorder_window_waits_without_acknowledging_early(setup):
    worker = setup["worker"]()
    # Use a controlled future boundary so slow shared CI databases cannot
    # consume the short real-time window while opening worker connections.
    worker.config = AssociationConfig(reorder_delay_s=10, max_lag_s=30)
    setup["publish"](observed_at=time.time() + 20)
    assert worker.step()["processed"] == 0
    assert count(setup, "association_observations") == 1
    setup["db"].execute(
        "UPDATE boxmot_attributes.association_observations "
        "SET observed_at=extract(epoch FROM clock_timestamp())-20"
    )
    assert worker.step()["processed"] == 1


def test_prior_assignments_and_original_confirmation_are_preserved(setup):
    setup["publish"]()
    worker = setup["worker"]()
    worker.step()
    first = read_track_assignments(setup["db"], setup["camera"], setup["session"], 1, [1])[1]
    engine = RecordingEngine()
    seen = []
    original = engine.process

    def process(state, observations, calibration):
        seen.extend(calibration["prior_assignments"])
        return original(state, observations, calibration)

    engine.process = process
    worker.engine = engine
    setup["publish"](2)
    worker.step()
    last = read_track_assignments(setup["db"], setup["camera"], setup["session"], 1, [1], 2)[1]
    assert seen[0]["global_id"] == first["global_id"]
    assert last["first_timestamp_s"] == 1 and last["last_timestamp_s"] == 2
    assert last["confirmed_timestamp_s"] == first["confirmed_timestamp_s"] == 1
    assert last["confirmed_at"] == first["confirmed_at"]


def test_status_is_scoped_and_marks_stopped_worker_unavailable(setup):
    setup["worker"]().step()
    assert read_association_status(setup["db"], [setup["camera"]])["groups"][0]["id"] == setup["group"]
    assert read_association_status(setup["db"], ["unrelated"])["groups"] == []
    setup["db"].execute(
        "UPDATE boxmot_attributes.association_service SET heartbeat=clock_timestamp()-interval '1 minute'"
    )
    assert read_association_status(setup["db"], [setup["camera"]])["status"] == "unavailable"


def test_assignment_retention_by_time_and_size(setup):
    setup["publish"]()
    worker = setup["worker"]()
    worker.step()
    setup["db"].execute("UPDATE boxmot_attributes.association_assignments SET last_seen=last_seen-86400*8")
    with setup["db"].transaction():
        assert prune_association(setup["db"]) == 1
    setup["publish"](2)
    worker.step()
    setup["db"].execute(
        "UPDATE boxmot_attributes.association_service SET policy=policy||'{\"max_assignment_bytes\":1}'::jsonb"
    )
    with setup["db"].transaction():
        assert prune_association(setup["db"]) == 1
    assert count(setup, "association_assignments") == 0


def test_history_scope_expiry_and_confirmation_time(setup):
    setup["publish"]()
    setup["worker"]().step()
    db = setup["db"]
    args = (db, setup["camera"], setup["session"], 1, [1])
    assert read_track_assignments(*args, 1, cameras=[setup["camera"]])
    assert read_track_assignments(*args, 1, cameras=["unrelated"]) == {}
    db.execute("UPDATE boxmot_attributes.association_assignments SET first_timestamp_s=0,confirmed_timestamp_s=0.5")
    assert read_track_assignments(*args, 0.25) == {}
    assert read_track_assignments(*args, 0.5)
    db.execute("UPDATE boxmot_attributes.association_assignments SET last_seen=last_seen-86400*8")
    assert read_track_assignments(*args, 1) == {}


def test_conflicting_active_groups_are_not_associated(setup):
    db, group = setup["db"], "test-" + uuid4().hex
    version = "test-" + uuid4().hex
    db.execute(
        "INSERT INTO boxmot_attributes.calibration_groups(id,name,camera_ids) "
        "VALUES (%s,'conflict',jsonb_build_array(%s::text))",
        (group, setup["camera"]),
    )
    try:
        db.execute(
            "INSERT INTO boxmot_attributes.calibration_versions(id,group_id,label,status,document,report) "
            "VALUES (%s,%s,'conflict','valid','{}','{\"accepted\":true}')",
            (version, group),
        )
        setup["publish"]()
        db.execute("UPDATE boxmot_attributes.calibration_groups SET active_version=%s WHERE id=%s", (version, group))
        assert setup["publish"](2)["reason"] == "ambiguous_group"
        assert setup["worker"]().step()["ambiguous_groups"] == 2
        assert count(setup, "association_observations") == 0
        assert count(setup, "association_assignments") == 0
    finally:
        db.execute("DELETE FROM boxmot_attributes.calibration_groups WHERE id=%s", (group,))


def test_stale_queue_is_pruned_without_running_worker(setup):
    setup["publish"]()
    setup["db"].execute(
        "UPDATE boxmot_attributes.association_observations SET created_at=clock_timestamp()-interval '1 minute'"
    )
    with setup["db"].transaction():
        assert prune_association(setup["db"]) == 1
    assert count(setup, "association_observations") == 0


def test_idle_state_retention_does_not_remove_calibration(setup):
    setup["worker"]().step()
    setup["db"].execute(
        "UPDATE boxmot_attributes.association_states SET updated_at=clock_timestamp()-interval '8 days'"
    )
    with setup["db"].transaction():
        assert prune_association(setup["db"]) == 1
    assert count(setup, "association_states") == 0
    assert count(setup, "calibration_groups") == 1


def test_conflicting_confirmed_identity_cannot_commit_or_ack(setup):
    setup["publish"]()
    worker = setup["worker"]()
    worker.step()
    original = worker.engine.process

    def conflict(state, observations, calibration):
        state, assignments, metrics = original(state, observations, calibration)
        for assignment in assignments:
            assignment["global_id"] = "forbidden-replacement"
        return state, assignments, metrics

    worker.engine.process = conflict
    setup["publish"](2)
    with pytest.raises(RuntimeError, match="already confirmed"):
        worker.step()
    assert count(setup, "association_observations") == 1
    row = (
        setup["db"]
        .execute("SELECT last_timestamp_s,global_id FROM boxmot_attributes.association_assignments")
        .fetchone()
    )
    assert row["last_timestamp_s"] == 1 and row["global_id"] != "forbidden-replacement"


@pytest.mark.parametrize(
    "change",
    [{"observed_at": float("nan")}, {"width": 0}, {"clock_source": "unknown"}, {"sequence": True}, {"tracks": [{}]}],
)
def test_invalid_observations_do_not_advance_watermark(setup, change):
    with pytest.raises(ValueError):
        setup["publish"](**change)
    assert setup["publish"]()["queued"] == 1
