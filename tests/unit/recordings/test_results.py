"""Complete persisted recording runs, independent of evidence retention."""

from __future__ import annotations

from contextlib import ExitStack
from uuid import uuid4

import pytest
from boxmot_platform.attributes.database import SCHEMA_VERSION, ensure_schema
from boxmot_platform.attributes.spool import AttributeSpool
from boxmot_platform.attributes.streams import CameraLease
from boxmot_platform.recordings import results
from boxmot_platform.recordings.results import RecordingResults

from boxmot.attributes.config import AttributeConfig
from boxmot.utils.config import ConfigurationError

MANIFEST = {"frame_count": 3, "fps": 2.0, "width": 100, "height": 80, "duration_s": 1.5}
TRACK = {"track_id": 4, "class_id": 0, "class_name": "person", "geometry_mode": "aabb",
         "geometry": [10, 20, 40, 60], "score": 0.9, "attributes": None}


@pytest.fixture
def workspace(attribute_database):
    db = attribute_database
    ensure_schema(db)
    camera, source = "record-" + uuid4().hex[:12], uuid4().hex
    with ExitStack() as stack:
        lease = CameraLease(camera, "BOXMOT_ATTRIBUTES_DATABASE_URL", renew_s=60)
        stack.callback(lease.close)
        spool = AttributeSpool(
            AttributeConfig(model="fake", prompt="Describe", schema={"type": "object"}),
            uuid4().hex, ownership=lease,
        )
        stack.callback(spool.close)
        reader = RecordingResults()
        stack.callback(reader.close)
        try:
            yield db, reader, camera, source, spool, lease
        finally:
            db.execute("DELETE FROM boxmot_attributes.recording_runs WHERE camera_id=%s", (camera,))
    db.execute("DELETE FROM boxmot_attributes.camera_leases WHERE camera_id=%s", (camera,))


def begin(workspace, *, run_id=None, manifest=None):
    db, _reader, camera, source, spool, _lease = workspace
    identity = run_id or spool.run_id
    with db.transaction():
        RecordingResults.begin(
            db, run_id=identity, camera_id=camera, recording_id=source,
            manifest=manifest or MANIFEST, settings={"detector": "fixture.pt", "tracker": "bytetrack"},
        )
    return identity


def append(workspace, index, *, run_id=None, tracks=None, timestamp=None):
    db, _reader, _camera, _source, spool, _lease = workspace
    with db.transaction():
        RecordingResults.append(
            db, run_id=run_id or spool.run_id, frame_index=index,
            timestamp_s=index / MANIFEST["fps"] if timestamp is None else timestamp,
            captured_at_unix_s=1700000000 + index,
            tracks=[TRACK] if tracks is None else tracks,
        )


def finish(workspace, state="completed", *, run_id=None):
    db, _reader, _camera, _source, spool, _lease = workspace
    with db.transaction():
        RecordingResults.finish(db, run_id=run_id or spool.run_id, state=state)


def test_complete_frames_empty_detections_pagination_and_independent_retention(workspace):
    db, reader, camera, source, spool, _lease = workspace
    identity = begin(workspace)
    assert reader.list(camera, source)["runs"][0]["state"] == "processing"
    append(workspace, 0, tracks=[{key: value for key, value in TRACK.items() if key != "attributes"}])
    append(workspace, 1, tracks=[])
    attributes = {"status": "ready", "values": {"coat": "blue"}, "samples": [], "model": "fixture"}
    append(workspace, 2, tracks=[{**TRACK, "attributes": attributes}])
    finish(workspace)
    finish(workspace, "failed")
    db.execute("DELETE FROM boxmot_attributes.runs WHERE run_id=%s", (spool.run_id,))
    (run,) = reader.list(camera, source)["runs"]
    assert run["id"] == identity and run["state"] == "completed"
    assert run["processed_frames"] == 3 and run["frame_count"] == 3
    assert run["finished_at"] and run["settings"]["tracker"] == "bytetrack"
    page = reader.frames(camera, source, identity, start=1, limit=1)
    assert page["run"] == run and len(page["frames"]) == 1
    frame = page["frames"][0]
    assert frame["frame_index"] == 1 and frame["tracks"] == []
    assert frame["timestamp_s"] == 0.5 and frame["timestamp_source"] == "recording_media"
    assert frame["image"] == f"/api/recordings/{source}/frames/1"
    assert frame["session_id"] == identity and frame["retained"] is False
    assert frame["sample_id"] == f"{camera}:{identity}:1"
    frames = reader.frames(camera, source, identity)["frames"]
    assert frames[0]["tracks"][0]["attributes"] is None
    assert frames[2]["tracks"][0]["attributes"] == attributes
    assert reader.frames(camera, source, identity, start=3)["frames"] == []


def test_noncontiguous_duplicate_and_mismatched_times_do_not_change_progress(workspace):
    _db, reader, camera, source, _spool, _lease = workspace
    begin(workspace)
    with pytest.raises(ValueError, match="contiguous"):
        append(workspace, 1)
    with pytest.raises(ValueError, match="position"):
        append(workspace, 0, timestamp=0.1)
    append(workspace, 0)
    with pytest.raises(ValueError, match="contiguous"):
        append(workspace, 0)
    with pytest.raises(ValueError, match="every source frame"):
        finish(workspace)
    assert reader.list(camera, source)["runs"][0]["processed_frames"] == 1
    finish(workspace, "interrupted")
    with pytest.raises(ValueError, match="no longer processing"):
        append(workspace, 1)


def test_camera_and_source_isolation_and_bounded_reads(workspace):
    _db, reader, camera, source, _spool, _lease = workspace
    identity = begin(workspace)
    append(workspace, 0)
    assert reader.list("other-camera", source) == {"runs": []}
    assert reader.list(camera, "b" * 32) == {"runs": []}
    for selected_camera, selected_source in (("other-camera", source), (camera, "b" * 32)):
        with pytest.raises(KeyError):
            reader.frames(selected_camera, selected_source, identity)
    for start, limit in ((-1, 1), (100001, 1), (0, 0), (0, 121), (True, 1)):
        with pytest.raises(ValueError):
            reader.frames(camera, source, identity, start=start, limit=limit)


@pytest.mark.parametrize("stale", ["expired", "replaced", "stopped", "missing"])
def test_abandoned_processing_is_reported_interrupted_without_new_worker(workspace, stale):
    db, reader, camera, source, spool, _lease = workspace
    begin(workspace)
    append(workspace, 0)
    if stale == "expired":
        db.execute("UPDATE boxmot_attributes.camera_leases SET expires_at=clock_timestamp() WHERE camera_id=%s",
                   (camera,))
    elif stale == "replaced":
        db.execute("UPDATE boxmot_attributes.camera_leases SET epoch=epoch+1 WHERE camera_id=%s", (camera,))
    elif stale == "stopped":
        db.execute("UPDATE boxmot_attributes.runs SET state='stopped' WHERE run_id=%s", (spool.run_id,))
    else:
        db.execute("DELETE FROM boxmot_attributes.runs WHERE run_id=%s", (spool.run_id,))
    run = reader.list(camera, source)["runs"][0]
    assert run["state"] == "interrupted" and run["processed_frames"] == 1
    assert reader.frames(camera, source, spool.run_id)["frames"][0]["tracks"] == [TRACK]


def test_rerun_retains_prior_result_set_and_oldest_runs_evict_as_a_unit(workspace, monkeypatch):
    db, reader, camera, source, _spool, _lease = workspace
    monkeypatch.setattr(results, "MAX_RUNS_PER_CAMERA", 2)
    first = begin(workspace)
    append(workspace, 0)
    second = begin(workspace, run_id=uuid4().hex)
    append(workspace, 0, run_id=second)
    runs = reader.list(camera, source)["runs"]
    assert {run["id"] for run in runs} == {first, second}
    assert next(run for run in runs if run["id"] == first)["state"] == "interrupted"
    third = begin(workspace, run_id=uuid4().hex)
    assert {run["id"] for run in reader.list(camera, source)["runs"]} == {second, third}
    assert db.execute("SELECT 1 FROM boxmot_attributes.recording_frames WHERE run_id=%s", (first,)).fetchone() is None


def test_byte_budget_failure_keeps_saved_frames_and_does_not_claim_completed(workspace, monkeypatch):
    db, reader, camera, source, spool, _lease = workspace
    begin(workspace)
    append(workspace, 0)
    size = db.execute("SELECT result_bytes FROM boxmot_attributes.recording_runs WHERE id=%s",
                      (spool.run_id,)).fetchone()["result_bytes"]
    monkeypatch.setattr(results, "MAX_RESULT_BYTES_PER_CAMERA", size)
    with pytest.raises(ValueError, match="budget"):
        append(workspace, 1)
    finish(workspace, "failed")
    page = reader.frames(camera, source, spool.run_id)
    assert page["run"]["state"] == "failed" and page["run"]["processed_frames"] == 1
    assert len(page["frames"]) == 1


def test_per_frame_and_response_byte_limits(workspace, monkeypatch):
    db, reader, camera, source, spool, _lease = workspace
    begin(workspace)
    with pytest.raises(ValueError, match="finite"):
        append(workspace, 0, tracks=[{**TRACK, "score": float("nan")}])
    monkeypatch.setattr(results, "MAX_FRAME_BYTES", 16)
    with pytest.raises(ValueError, match="size limit"):
        append(workspace, 0)
    monkeypatch.setattr(results, "MAX_FRAME_BYTES", 1024**2)
    append(workspace, 0)
    append(workspace, 1)
    first_size = db.execute("SELECT size FROM boxmot_attributes.recording_frames WHERE run_id=%s AND frame_index=0",
                            (spool.run_id,)).fetchone()["size"]
    monkeypatch.setattr(results, "MAX_PAGE_BYTES", first_size)
    assert len(reader.frames(camera, source, spool.run_id)["frames"]) == 1
    assert reader.frames(camera, source, spool.run_id, start=1)["frames"][0]["frame_index"] == 1


def test_completed_generation_guard_matches_only_complete_camera_source_and_request(workspace):
    db, _reader, camera, source, spool, _lease = workspace
    with db.transaction():
        RecordingResults.begin(
            db, run_id=spool.run_id, camera_id=camera, recording_id=source, manifest=MANIFEST,
            settings={"processing_generation": 7},
        )
    lookup = {"camera_id": camera, "recording_id": source, "processing_generation": 7}
    assert RecordingResults.completed(db, **lookup) is None
    for index in range(3):
        append(workspace, index)
    assert RecordingResults.completed(db, **lookup) is None
    finish(workspace)
    assert RecordingResults.completed(db, **lookup)["id"] == spool.run_id
    for key, value in (("camera_id", "another"), ("recording_id", "b" * 32), ("processing_generation", 8)):
        assert RecordingResults.completed(db, **{**lookup, key: value}) is None
    for generation in (-1, True, 2.5):
        with pytest.raises(ValueError):
            RecordingResults.completed(db, **{**lookup, "processing_generation": generation})


def test_direct_cli_camera_identity_uses_stream_config_contract(attribute_database):
    db = attribute_database
    ensure_schema(db)
    camera = "MOT17_" + "x" * 57
    identity, source = uuid4().hex, uuid4().hex
    with db.transaction(force_rollback=True):
        RecordingResults.begin(
            db, run_id=identity, camera_id=camera, recording_id=source, manifest=MANIFEST, settings={},
        )
        assert db.execute("SELECT camera_id FROM boxmot_attributes.recording_runs WHERE id=%s",
                          (identity,)).fetchone()["camera_id"] == camera
        for invalid in (camera + "x", "_leading", "../camera", "camera name"):
            with pytest.raises(ValueError, match="camera ID"):
                RecordingResults.begin(
                    db, run_id=uuid4().hex, camera_id=invalid, recording_id=source, manifest=MANIFEST, settings={},
                )


def test_upgrade_version_nine_preserves_registered_recordings_and_existing_results(attribute_database):
    db = attribute_database
    ensure_schema(db)
    with db.transaction(force_rollback=True):
        db.execute("DROP TABLE boxmot_attributes.recording_frames")
        db.execute("DROP TABLE boxmot_attributes.recording_runs")
        db.execute("ALTER TABLE boxmot_attributes.camera_registry DROP COLUMN processing_generation")
        db.execute("ALTER TABLE boxmot_attributes.camera_registry DROP COLUMN detector")
        # These tables did not exist in the simulated historical schema.
        for table in ("ground_incident_states", "ground_incidents", "ground_incident_zones"):
            db.execute(f"DROP TABLE boxmot_attributes.{table}")
        db.execute("COMMENT ON SCHEMA boxmot_attributes IS 'boxmot_attributes:9'")
        # A schema-9 installation has recording cameras and sampled evidence.
        db.execute(
            """INSERT INTO boxmot_attributes.camera_registry
            (scope,id,name,source_secret,source_type,recording_id) VALUES (%s,%s,%s,NULL,'recording',%s)""",
            ("migration-playback", "recorded", "Saved sequence", "a" * 32),
        )
        with pytest.raises(ConfigurationError, match="upgrade"):
            ensure_schema(db)
        ensure_schema(db, upgrade=True)
        ensure_schema(db, upgrade=True)
        row = db.execute(
            "SELECT name,recording_id,processing_generation FROM boxmot_attributes.camera_registry "
            "WHERE scope='migration-playback' AND id='recorded'",
        ).fetchone()
        assert row == {"name": "Saved sequence", "recording_id": "a" * 32, "processing_generation": 0}
        assert db.execute(
            "SELECT obj_description(oid,'pg_namespace') AS version FROM pg_namespace WHERE nspname='boxmot_attributes'",
        ).fetchone()["version"] == SCHEMA_VERSION
