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
        prior = {
            tuple(value[name] for name in ("camera_id", "session_id", "generation", "track_id")): value
            for value in calibration.get("prior_assignments", [])
            if value["ended_timestamp_s"] is None
        }
        for item in observations:
            for track in item["tracks"]:
                key = (item["camera_id"], item["session_id"], item["generation"], track["track_id"])
                value = {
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
                        "ended_timestamp_s": None,
                    }
                if key in prior:
                    for name in ("first_seen", "first_timestamp_s", "confirmed_at", "confirmed_timestamp_s"):
                        value[name] = prior[key][name]
                prior[key] = value
                assignments.append(value)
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


def test_full_lmbn_descriptors_are_persisted_and_durable_queue_bytes_stay_bounded(setup):
    import torch
    from boxmot_platform.association.limits import MAX_OBSERVATION_BYTES
    from boxmot_platform.engine.association.store import _validate

    vector = torch.linspace(-1, 1, 3584).tolist()
    template = setup["observation"]()["tracks"][0]
    tracks = [
        {**template, "track_id": index, "embedding": vector, "embedding_model": "lmbn-n-cuhk03-d/default"}
        for index in range(6)
    ]
    assert 256 * 1024 < _validate(setup["observation"](tracks=tracks)) <= MAX_OBSERVATION_BYTES
    limits = {"max_queue_rows": 100, "max_queue_bytes": MAX_OBSERVATION_BYTES, "max_lag_s": 30}
    for sequence in range(1, 4):
        result = setup["publish"](sequence, tracks=tracks, limits=limits)
        assert result["queued"] == 1
    assert result["dropped"] > 0
    rows = setup["db"].execute(
        "SELECT sequence,payload,size FROM boxmot_attributes.association_observations ORDER BY sequence"
    ).fetchall()
    assert sum(row["size"] for row in rows) <= limits["max_queue_bytes"]
    assert rows[-1]["sequence"] == 3
    assert all(track["embedding"] == vector for row in rows for track in row["payload"]["tracks"])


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


def _saved_assignment(setup):
    """Publish one canonical interval for storage boundary tests."""
    setup["publish"]()
    worker = setup["worker"]()
    worker.step()
    row = setup["db"].execute("SELECT * FROM boxmot_attributes.association_assignments").fetchone()
    return worker, row


def _next_interval(previous, *, start=3.0, identity="replacement"):
    """Create a separately confirmed binding after an explicit unresolved gap."""
    return {
        **previous,
        "global_id": identity,
        "first_seen": previous["last_seen"] + start,
        "last_seen": previous["last_seen"] + start,
        "confirmed_at": previous["last_seen"] + start,
        "first_timestamp_s": start,
        "last_timestamp_s": start,
        "confirmed_timestamp_s": start,
        "ended_timestamp_s": None,
    }


def test_interval_close_and_replacement_are_atomic_and_history_keeps_both_ids(setup):
    worker, original = _saved_assignment(setup)
    closed = {**original, "ended_timestamp_s": 2.0}
    replacement = _next_interval(original)
    # Input order does not expose two open rows or overwrite the old identity.
    worker._assignments([replacement, closed], original["calibration_epoch"])
    worker._assignments([closed, replacement], original["calibration_epoch"])
    assert count(setup, "association_assignments") == 2
    key = (setup["db"], setup["camera"], setup["session"], 1, [1])
    assert read_track_assignments(*key, 1)[1]["global_id"] == original["global_id"]
    assert read_track_assignments(*key, 2) == {}
    assert read_track_assignments(*key, 2.9) == {}
    assert read_track_assignments(*key, 3)[1]["global_id"] == "replacement"


@pytest.mark.parametrize("change", ["identity", "reopen", "extend", "end"])
def test_closed_intervals_cannot_change_identity_reopen_or_advance(setup, change):
    worker, original = _saved_assignment(setup)
    closed = {**original, "ended_timestamp_s": 2.0}
    worker._assignments([closed], original["calibration_epoch"])
    changed = {
        "identity": {**closed, "global_id": "rewritten"},
        "reopen": {**closed, "ended_timestamp_s": None},
        "extend": {**closed, "last_timestamp_s": 1.5},
        "end": {**closed, "ended_timestamp_s": 2.5},
    }[change]
    with pytest.raises(RuntimeError, match="already confirmed|closed"):
        worker._assignments([changed], original["calibration_epoch"])
    assert setup["db"].execute("SELECT * FROM boxmot_attributes.association_assignments").fetchone() == closed


@pytest.mark.parametrize("new_start", [1.5, 2.0])
def test_overlapping_intervals_reject_whole_batch_without_closing_old_binding(setup, new_start):
    worker, original = _saved_assignment(setup)
    closed = {**original, "ended_timestamp_s": 2.5}
    with pytest.raises(RuntimeError, match="overlap"):
        worker._assignments([closed, _next_interval(original, start=new_start)], original["calibration_epoch"])
    assert setup["db"].execute("SELECT * FROM boxmot_attributes.association_assignments").fetchone() == original


def test_closure_withdraws_only_uncorroborated_tail_and_preserves_interval_start(setup):
    worker, original = _saved_assignment(setup)
    extended = {**original, "last_timestamp_s": 5.0, "last_seen": original["last_seen"] + 4}
    worker._assignments([extended], original["calibration_epoch"])
    closed = {**original, "ended_timestamp_s": 2.0}
    worker._assignments([closed], original["calibration_epoch"])
    assert setup["db"].execute("SELECT * FROM boxmot_attributes.association_assignments").fetchone() == closed
    assert read_track_assignments(setup["db"], setup["camera"], setup["session"], 1, [1], 4) == {}


def test_restart_prior_lookup_returns_latest_closed_interval_not_earlier_identity(setup):
    worker, original = _saved_assignment(setup)
    later = {**_next_interval(original), "ended_timestamp_s": 4.0}
    worker._assignments([{**original, "ended_timestamp_s": 2.0}, later], original["calibration_epoch"])
    worker.close()
    observed = []

    class ClosedPriorEngine:
        def process(self, state, observations, calibration):
            observed.extend(calibration["prior_assignments"])
            return state, [], {}

    setup["publish"](5)
    assert setup["worker"](engine=ClosedPriorEngine()).step()["processed"] == 1
    assert observed == [later]


def test_real_engine_switch_intervals_persist_without_merging_or_rewriting_history(setup):
    from boxmot_platform.association.engine import AssociationEngine

    from tests.unit.association.test_engine import calibration, crossing_frames

    worker = setup["worker"]()
    epoch = setup["db"].execute(
        "SELECT max(id) AS epoch FROM boxmot_attributes.calibration_history WHERE group_id=%s", (setup["group"],)
    ).fetchone()["epoch"]
    scene = {**calibration(), "group_id": setup["group"], "version_id": setup["version"], "epoch": epoch}
    engine, state = AssociationEngine(), {}
    clock = time.time() - 10
    original = None
    for first, last in ((0, 11), (11, 24)):
        observations = [
            {**frame, "observed_at": clock + frame["timestamp_s"]}
            for sequence in range(first, last) for frame in crossing_frames(sequence)
        ]
        state, updates, _ = engine.process(state, observations, scene)
        worker._assignments(updates, epoch)
        if original is None:
            original = next(row for row in updates if row["camera_id"] == "b")
    intervals = setup["db"].execute(
        "SELECT * FROM boxmot_attributes.association_assignments WHERE group_id=%s AND camera_id='b' "
        "ORDER BY confirmed_timestamp_s", (setup["group"],),
    ).fetchall()
    assert len(intervals) == 2
    old, new = intervals
    assert old["global_id"] == original["global_id"] != new["global_id"]
    assert old["last_timestamp_s"] < old["ended_timestamp_s"] < new["confirmed_timestamp_s"]
    key = (setup["db"], "b", "session-b", 1, [10])
    assert read_track_assignments(*key, old["confirmed_timestamp_s"])[10]["global_id"] == old["global_id"]
    assert read_track_assignments(*key, old["ended_timestamp_s"]) == {}
    assert read_track_assignments(*key, new["confirmed_timestamp_s"])[10]["global_id"] == new["global_id"]


@pytest.mark.parametrize("restart_while_quarantined", [False, True])
def test_real_engine_reciprocal_switch_persists_both_disjoint_interval_pairs(setup, restart_while_quarantined):
    import json

    from boxmot_platform.association.engine import AssociationEngine

    from tests.unit.association.test_engine import calibration, pair_crossing_frames

    worker = setup["worker"]()
    epoch = setup["db"].execute(
        "SELECT max(id) AS epoch FROM boxmot_attributes.calibration_history WHERE group_id=%s", (setup["group"],)
    ).fetchone()["epoch"]
    scene = {**calibration(), "group_id": setup["group"], "version_id": setup["version"], "epoch": epoch}
    engine, state = AssociationEngine(), {}
    clock = time.time() - 10
    batches = ((0, 12), (12, 13), (13, 25)) if restart_while_quarantined else ((0, 12), (12, 25))
    original = {}
    for first, last in batches:
        observations = [
            {**frame, "observed_at": clock + frame["timestamp_s"]}
            for sequence in range(first, last) for frame in pair_crossing_frames(sequence)
        ]
        state, updates, _ = engine.process(state, observations, scene)
        worker._assignments(updates, epoch)
        if first == 0:
            original = {(row["camera_id"], row["track_id"]): row for row in updates}
        if restart_while_quarantined and first == 12:
            assert read_track_assignments(setup["db"], "b", "session-b", 1, [10, 20], 2.4) == {}
            assert all(local["global_id"] is None for local in state["locals"].values() if local["camera_id"] == "b")
            state = json.loads(json.dumps(state))
            engine = AssociationEngine()
            worker.close()
            worker = setup["worker"]()
    rows = setup["db"].execute(
        "SELECT * FROM boxmot_attributes.association_assignments WHERE group_id=%s "
        "ORDER BY camera_id,track_id,confirmed_timestamp_s", (setup["group"],),
    ).fetchall()
    assert len(rows) == 6
    for anchor in (row for row in rows if row["camera_id"] == "a"):
        assert anchor["global_id"] == original["a", anchor["track_id"]]["global_id"]
        assert anchor["ended_timestamp_s"] is None
    for identity, expected_anchor in ((10, 2), (20, 1)):
        old, new = [row for row in rows if row["camera_id"] == "b" and row["track_id"] == identity]
        before = original["b", identity]
        for field in ("global_id", "first_seen", "first_timestamp_s", "confirmed_at", "confirmed_timestamp_s"):
            assert old[field] == before[field]
        assert old["global_id"] != new["global_id"] == original["a", expected_anchor]["global_id"]
        assert old["last_timestamp_s"] < old["ended_timestamp_s"] < new["confirmed_timestamp_s"]
        assert new["ended_timestamp_s"] is None
        key = (setup["db"], "b", "session-b", 1, [identity])
        assert read_track_assignments(*key, old["confirmed_timestamp_s"])[identity]["global_id"] == old["global_id"]
        assert read_track_assignments(*key, old["ended_timestamp_s"]) == {}
        assert read_track_assignments(*key, new["confirmed_timestamp_s"])[identity]["global_id"] == new["global_id"]


@pytest.mark.parametrize("restart_while_confirming", [False, True])
def test_real_engine_singleton_rebinding_keeps_history_and_same_batch_closure(setup, restart_while_confirming):
    import json

    from boxmot_platform.association.engine import AssociationEngine
    from psycopg.types.json import Jsonb

    from tests.unit.association.test_engine import calibration, singleton_frames

    worker = setup["worker"]()
    db = setup["db"]
    epoch = db.execute(
        "SELECT max(id) AS epoch FROM boxmot_attributes.calibration_history WHERE group_id=%s", (setup["group"],)
    ).fetchone()["epoch"]
    scene = {**calibration(), "group_id": setup["group"], "version_id": setup["version"], "epoch": epoch}
    engine, state = AssociationEngine(), {}
    clock = time.time() - 10

    def observations(first, last):
        return [
            {**frame, "observed_at": clock + frame["timestamp_s"]}
            for sequence in range(first, last) for frame in singleton_frames(sequence)
        ]

    state, original, _ = engine.process(state, observations(0, 10), scene)
    worker._assignments(original, epoch)
    anchor = min(item["global_id"] for item in original)
    before = next(item for item in original if item["global_id"] != anchor)
    first = 10
    if restart_while_confirming:
        for sequence in range(10, 18):
            state, updates, metrics = engine.process(state, observations(sequence, sequence + 1), scene)
            worker._assignments(updates, epoch)
            assert not metrics["singleton_rebound_tracks"]
            evidence = [
                local["singleton_candidate"] for local in state["locals"].values() if "singleton_candidate" in local
            ]
            if evidence and evidence[0]["count"] >= 2:
                first = sequence + 1
                break
        else:
            pytest.fail("Expected repeated singleton evidence before confirmation")
        db.execute(
            "INSERT INTO boxmot_attributes.association_states "
            "(group_id,calibration_version,calibration_epoch,state,metrics) VALUES (%s,%s,%s,%s,'{}')",
            (setup["group"], setup["version"], epoch, Jsonb(json.loads(json.dumps(state, allow_nan=False)))),
        )
        worker.close()
        worker = setup["worker"]()
        engine = AssociationEngine()
        state = db.execute(
            "SELECT state FROM boxmot_attributes.association_states WHERE group_id=%s", (setup["group"],)
        ).fetchone()["state"]
    # This single process call emits old-identity updates before confirmation,
    # then its closure and the new interval. The closure must survive merging.
    state, updates, metrics = engine.process(state, observations(first, 28), scene)
    assert metrics["singleton_rebound_tracks"] == 1
    worker._assignments(updates, epoch)
    rows = db.execute(
        "SELECT * FROM boxmot_attributes.association_assignments WHERE group_id=%s "
        "ORDER BY camera_id,track_id,confirmed_timestamp_s", (setup["group"],),
    ).fetchall()
    assert len(rows) == 3
    old, new = [row for row in rows if row["camera_id"] == before["camera_id"]]
    for field in ("global_id", "first_seen", "first_timestamp_s", "confirmed_at", "confirmed_timestamp_s"):
        assert old[field] == before[field]
    assert old["last_timestamp_s"] > before["last_timestamp_s"]
    assert old["last_timestamp_s"] < old["ended_timestamp_s"] == new["confirmed_timestamp_s"]
    assert new["first_timestamp_s"] == new["confirmed_timestamp_s"]
    assert new["global_id"] == anchor
    assert new["ended_timestamp_s"] is None
    key = (db, before["camera_id"], before["session_id"], before["generation"], [before["track_id"]])
    identity = before["track_id"]
    assert read_track_assignments(*key, old["confirmed_timestamp_s"])[identity]["global_id"] == old["global_id"]
    assert read_track_assignments(*key, old["last_timestamp_s"])[identity]["global_id"] == old["global_id"]
    assert read_track_assignments(*key, new["confirmed_timestamp_s"])[identity]["global_id"] == anchor
    assert {local["global_id"] for local in state["locals"].values()} == {anchor}


def test_real_joint_matching_survives_pending_and_published_worker_restarts(setup) -> None:
    """Queue replay preserves joint evidence, camera ownership and saved history."""
    from boxmot_platform.association.engine import AssociationEngine
    from psycopg.types.json import Jsonb

    from tests.unit.association.test_engine import calibration, frame, track

    db = setup["db"]
    second_camera, second_session = ["joint-" + uuid4().hex for _ in range(2)]
    second_lease = CameraLease(second_camera, "BOXMOT_ATTRIBUTES_DATABASE_URL")
    db.execute(
        "INSERT INTO boxmot_attributes.runs(run_id,model,backend,camera_id,owner_id,epoch) "
        "VALUES (%s,'fake','vllm',%s,%s,%s)",
        (second_session, second_camera, second_lease.owner_id, second_lease.epoch),
    )
    try:
        scene = calibration()
        cameras = {"a": setup["camera"], "b": second_camera}
        for item in scene["document"]["cameras"] + scene["report"]["cameras"]:
            item["camera_id"] = cameras[item["camera_id"]]
        db.execute(
            "UPDATE boxmot_attributes.calibration_groups SET camera_ids=%s WHERE id=%s",
            (Jsonb(list(cameras.values())), setup["group"]),
        )
        db.execute(
            "UPDATE boxmot_attributes.calibration_versions SET document=%s,report=%s WHERE id=%s",
            (Jsonb(scene["document"]), Jsonb(scene["report"]), setup["version"]),
        )
        config = {"ambiguity_margin_m": 0.05, "position_noise_m": 0.3}
        worker = setup["worker"](engine=AssociationEngine(config))
        clock = time.time() - 10

        def publish(camera: str, sequence: int, *, reverse: bool = False) -> None:
            """Publish known competing boxes under the fixture's real leases."""
            boxes = [track(1, x=2), track(2, x=2.4)] if camera == "a" else [track(10, x=2.1), track(11, x=1.7)]
            if reverse:
                boxes.reverse()
            observation = frame(
                cameras[camera], sequence, tracks=boxes,
                session_id=setup["session"] if camera == "a" else second_session,
                observed_at=clock + sequence * 0.2,
            )
            result = setup["store"].publish(
                observation,
                ownership=setup["lease"] if camera == "a" else second_lease,
                limits={"max_queue_rows": 100, "max_queue_bytes": 100000, "max_lag_s": 30},
            )
            assert result["queued"] == 1

        def saved() -> list[dict]:
            """Read only this fixture's durable published intervals."""
            return db.execute(
                "SELECT * FROM boxmot_attributes.association_assignments WHERE group_id=%s "
                "ORDER BY camera_id,track_id,confirmed_timestamp_s", (setup["group"],),
            ).fetchall()

        for sequence in range(6):
            publish("a", sequence)
        assert worker.step()["processed"] == 6
        anchors = {item["track_id"]: item["global_id"] for item in saved()}
        assert len(set(anchors.values())) == 2
        for sequence in (6, 7):
            for camera in ("a", "b"):
                publish(camera, sequence)
            assert worker.step()["processed"] == 2
        pending = db.execute(
            "SELECT state FROM boxmot_attributes.association_states WHERE group_id=%s", (setup["group"],),
        ).fetchone()["state"]
        targets = [local for local in pending["locals"].values() if local["camera_id"] == second_camera]
        assert len(targets) == 2
        assert all(local["global_id"] is None and local["candidate_count"] == 2 for local in targets)
        worker.close()
        worker = setup["worker"](engine=AssociationEngine(config))
        for camera in ("a", "b"):
            publish(camera, 8, reverse=True)
        assert worker.step()["processed"] == 2
        before = {(item["camera_id"], item["track_id"]): item for item in saved()}
        assert len(before) == 4
        assert before[second_camera, 10]["global_id"] == anchors[2]
        assert before[second_camera, 11]["global_id"] == anchors[1]
        worker.close()
        worker = setup["worker"](engine=AssociationEngine(config))
        for sequence in (9, 10):
            for camera in ("a", "b"):
                publish(camera, sequence)
            assert worker.step()["processed"] == 2
        after = saved()
        assert len(after) == 4
        for item in after:
            original = before[item["camera_id"], item["track_id"]]
            for field in ("global_id", "first_seen", "first_timestamp_s", "confirmed_at", "confirmed_timestamp_s"):
                assert item[field] == original[field]
            assert item["ended_timestamp_s"] is None
            assert item["last_timestamp_s"] > original["last_timestamp_s"]
        assert len({(item["camera_id"], item["global_id"]) for item in after}) == 4
        assert read_track_assignments(db, second_camera, second_session, 1, [10, 11], 1.4) == {}
        historical = read_track_assignments(db, second_camera, second_session, 1, [10, 11], 1.6)
        assert {identity: item["global_id"] for identity, item in historical.items()} == {
            10: anchors[2], 11: anchors[1],
        }
        assert count(setup, "association_observations") == 0
    finally:
        second_lease.close()
        db.execute("DELETE FROM boxmot_attributes.runs WHERE run_id=%s", (second_session,))
        db.execute("DELETE FROM boxmot_attributes.camera_leases WHERE camera_id=%s", (second_camera,))


def test_schema_twelve_upgrade_preserves_existing_identity_and_requires_explicit_upgrade(setup):
    from boxmot_platform.attributes.database import SCHEMA_VERSION
    from psycopg import errors

    from boxmot.utils.config import ConfigurationError

    _, original = _saved_assignment(setup)
    db = setup["db"]
    with db.transaction(force_rollback=True):
        db.execute("DROP INDEX boxmot_attributes.association_assignment_open")
        db.execute("ALTER TABLE boxmot_attributes.association_assignments DROP CONSTRAINT association_assignments_pkey")
        db.execute("ALTER TABLE boxmot_attributes.association_assignments DROP COLUMN ended_timestamp_s")
        db.execute("ALTER TABLE boxmot_attributes.association_assignments ADD PRIMARY KEY "
                   "(group_id,calibration_epoch,camera_id,session_id,generation,track_id)")
        db.execute("COMMENT ON SCHEMA boxmot_attributes IS 'boxmot_attributes:12'")
        before = db.execute("SELECT * FROM boxmot_attributes.association_assignments").fetchone()
        with pytest.raises(ConfigurationError, match="upgrade"):
            ensure_schema(db)
        ensure_schema(db, upgrade=True)
        ensure_schema(db, upgrade=True)
        assert db.execute("SELECT * FROM boxmot_attributes.association_assignments").fetchone() == {
            **before, "ended_timestamp_s": None,
        } == original
        assert db.execute("SELECT obj_description(oid,'pg_namespace') AS version FROM pg_namespace "
                          "WHERE nspname='boxmot_attributes'").fetchone()["version"] == SCHEMA_VERSION
        # A second open interval for this exact local key is also fenced by PostgreSQL.
        with pytest.raises(errors.UniqueViolation), db.transaction():
            db.execute("INSERT INTO boxmot_attributes.association_assignments SELECT "
                       "group_id,calibration_version,calibration_epoch,camera_id,session_id,generation,track_id,"
                       "'other',first_seen,last_seen+3,confirmed_at,first_timestamp_s,last_timestamp_s+3,"
                       "confirmed_timestamp_s+3,NULL FROM boxmot_attributes.association_assignments")
