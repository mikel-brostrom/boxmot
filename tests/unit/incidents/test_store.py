"""PostgreSQL contracts for scoped rules, fenced publication and retention."""

from __future__ import annotations

import json
import time
from contextlib import ExitStack
from dataclasses import replace
from uuid import uuid4

import cv2
import numpy as np
import pytest
from boxmot_platform.attributes.database import ensure_schema
from boxmot_platform.attributes.spool import AttributeSpool
from boxmot_platform.attributes.streams import CameraLease, OwnershipLost, maintain_database
from boxmot_platform.engine.incidents.runtime import IncidentRecorder
from boxmot_platform.engine.incidents.store import IncidentConflict, IncidentStore
from boxmot_platform.incidents.config import IncidentConfig
from boxmot_platform.incidents.evaluator import IncidentEvaluator
from boxmot_platform.incidents.rules import INCIDENT_TYPES

from boxmot.attributes.config import AttributeConfig
from tests.unit.incidents.test_evaluator import TRACK

SPEC = {"id": "loading", "name": "Loading area", "polygon": [[0, 0], [1, 0], [1, 1], [0, 1]], "dwell_seconds": 1}
JPEG = b"\xff\xd8retained-original-jpeg"


@pytest.fixture
def workspace(attribute_database):
    camera = "incidents-" + uuid4().hex
    ensure_schema(attribute_database)
    with ExitStack() as resources:
        ownership = CameraLease(camera, "BOXMOT_ATTRIBUTES_DATABASE_URL", renew_s=60)
        resources.callback(ownership.close)
        spool = AttributeSpool(
            AttributeConfig(model="fake", prompt="Describe", schema={"type": "object"}),
            uuid4().hex,
            ownership=ownership,
        )
        resources.callback(spool.close)
        store = IncidentStore("BOXMOT_ATTRIBUTES_DATABASE_URL")
        resources.callback(store.close)
        config = IncidentConfig(enabled=True)
        store.configure(camera, config, ownership=ownership)
        try:
            yield store, ownership, spool, config
        finally:
            for table in ("incidents", "incident_zones", "incident_policies"):
                attribute_database.execute(f"DELETE FROM boxmot_attributes.{table} WHERE camera_id=%s", (camera,))
    attribute_database.execute("DELETE FROM boxmot_attributes.camera_leases WHERE camera_id=%s", (camera,))


def trigger(ownership, spool, zone, *, track_id=7):
    evaluator = IncidentEvaluator(ownership.camera_id)
    metadata = {
        "session_id": spool.run_id,
        "generation": 1,
        "frame_index": 0,
        "sample_id": "frame-0",
        "timestamp_s": 0.0,
        "captured_at_unix_s": 1700000000.0,
        "width": 100,
        "height": 100,
        "observed_monotonic": 0.0,
    }
    evaluator.update([{**TRACK, "track_id": track_id}], [zone], metadata)
    (event,) = evaluator.update(
        [{**TRACK, "track_id": track_id}],
        [zone],
        {
            **metadata,
            "frame_index": 1,
            "sample_id": "frame-1",
            "observed_monotonic": 1.0,
            "captured_at_unix_s": 1700000001.0,
            "timestamp_s": 1.0,
        },
    )
    return {**event, "encoded_width": 100, "encoded_height": 100}


def progress(event, *, elapsed=10.0, status="active", **changes):
    """Produce a later observed visit without copying immutable trigger fields."""
    return {
        **{name: event[name] for name in ("camera_id", "id", "session_id", "generation")},
        "visit_dwell_seconds": elapsed,
        "visit_last_seen_at_unix_s": event["captured_at_unix_s"] + elapsed - event["dwell_seconds"],
        "visit_status": status,
        **changes,
    }


def method_scenario(kind: str) -> tuple[dict, list[list[dict]]]:
    """Produce observations that trigger each supported method exactly once."""
    spec = {
        **SPEC,
        "type": kind,
        "polygon": [[0.2, 0.2], [0.8, 0.2], [0.8, 0.8], [0.2, 0.8]],
        "dwell_seconds": 1 if kind in {"dwell", "occupancy"} else 0,
    }

    def at(x: float, track_id: int = 7) -> dict:
        """Place an observed box's centroid at x, halfway down the frame."""
        return {**TRACK, "track_id": track_id, "geometry": [100 * x - 5, 40, 100 * x + 5, 60]}

    if kind == "region_entry":
        frames = [[at(0.1)], [at(0.5)]]
    elif kind == "region_exit":
        frames = [[at(0.5)], [at(0.1)]]
    elif kind == "line_crossing":
        spec.update(polygon=[[0.5, 0.2], [0.5, 0.8]], direction="both")
        frames = [[at(0.3)], [at(0.7)]]
    elif kind == "occupancy":
        spec["count_threshold"] = 2
        frames = [[at(0.4), at(0.6, 8)], [at(0.4), at(0.6, 8)]]
    else:
        frames = [[at(0.5)], [at(0.5)]]
    return spec, frames


def method_event(lease, spool, zone, frames):
    """Evaluate real tracking observations without writing to storage."""
    evaluator = IncidentEvaluator(lease.camera_id)
    events = []
    for index, tracks in enumerate(frames):
        events.extend(
            evaluator.update(
                tracks,
                [zone],
                {
                    "session_id": spool.run_id,
                    "generation": 1,
                    "frame_index": index,
                    "sample_id": f"method-{index}",
                    "timestamp_s": float(index),
                    "captured_at_unix_s": 1700000000.0 + index,
                    "width": 100,
                    "height": 100,
                    "observed_monotonic": float(index),
                },
            )
        )
    (event,) = events
    return {**event, "encoded_width": 100, "encoded_height": 100}


def test_zone_optimistic_update_camera_scope_and_delete_recreate_aba(workspace):
    store, lease, _spool, _config = workspace
    first = store.save_zone(lease.camera_id, SPEC)
    assert store.list_zones("another-camera") == []
    with pytest.raises(IncidentConflict):
        store.save_zone(lease.camera_id, {**SPEC, "name": "Changed"})
    updated = store.save_zone(lease.camera_id, {**SPEC, "name": "Changed", "revision": first["revision"]})
    assert updated["revision"] > first["revision"]
    with pytest.raises(IncidentConflict):
        store.delete_zone(lease.camera_id, first["id"], first["revision"])
    with pytest.raises(IncidentConflict):
        store.delete_zone("another-camera", updated["id"], updated["revision"])
    store.delete_zone(lease.camera_id, updated["id"], updated["revision"])
    recreated = store.save_zone(lease.camera_id, SPEC)
    assert recreated["revision"] > updated["revision"]


def test_count_only_rule_cannot_publish_forged_incident_evidence(workspace):
    """A valid saved counting rule still cannot act as an incident event type."""
    store, lease, spool, _config = workspace
    original = store.save_zone(lease.camera_id, SPEC)
    event = trigger(lease, spool, original)
    counting = store.save_zone(
        lease.camera_id, {**SPEC, "type": "region_count", "dwell_seconds": 0, "revision": original["revision"]},
    )
    forged = {
        **{key: value for key, value in event.items() if not key.startswith("visit_")},
        "type": "region_count", "zone": counting, "zone_revision": counting["revision"],
        "dwell_seconds": 0, "started_at_unix_s": event["captured_at_unix_s"],
    }
    with pytest.raises(ValueError, match="Incident type"):
        store.publish(forged, JPEG, ownership=lease)
    assert store.list_events(lease.camera_id, state="all") == []


def test_existing_zone_defaults_to_silent_and_sound_edits_preserve_incident_snapshot(workspace, attribute_database):
    store, lease, spool, _config = workspace
    saved = store.save_zone(lease.camera_id, SPEC)
    assert saved["notification_sound"] is False
    # Existing JSON specifications predate the optional preference and need no migration.
    attribute_database.execute(
        "UPDATE boxmot_attributes.incident_zones SET spec=spec-'notification_sound' WHERE camera_id=%s AND id=%s",
        (lease.camera_id, saved["id"]),
    )
    (original,) = store.list_zones(lease.camera_id)
    assert original == saved
    event = trigger(lease, spool, original)
    assert store.publish(event, JPEG, ownership=lease)
    updated = store.save_zone(lease.camera_id, {**SPEC, "notification_sound": True, "revision": original["revision"]})
    assert updated["notification_sound"] is True
    assert store.list_zones(lease.camera_id) == [updated]
    _image, historical = store.evidence(lease.camera_id, event["id"])
    assert historical["zone"] == original
    assert historical["zone"]["notification_sound"] is False
    next_event = trigger(lease, spool, updated)
    assert store.publish(next_event, JPEG, ownership=lease)
    assert store.get_event(lease.camera_id, next_event["id"])["zone"]["notification_sound"] is True


@pytest.mark.parametrize("zone_id", ["loading", "_loading"])
def test_event_retries_acknowledgement_and_evidence_survive_rule_deletion(workspace, zone_id):
    store, lease, spool, _config = workspace
    zone = store.save_zone(lease.camera_id, {**SPEC, "id": zone_id})
    event = trigger(lease, spool, zone)
    assert store.publish(event, JPEG, ownership=lease)
    assert not store.publish(event, JPEG, ownership=lease)
    assert len(store.list_events(lease.camera_id)) == 1
    with pytest.raises(KeyError):
        store.evidence("another-camera", event["id"])
    store.delete_zone(lease.camera_id, zone["id"], zone["revision"])
    image, metadata = store.evidence(lease.camera_id, event["id"])
    assert image == JPEG and metadata["zone"] == zone
    acknowledged = store.acknowledge(lease.camera_id, event["id"])
    assert acknowledged["acknowledged_at"]
    assert store.acknowledge(lease.camera_id, event["id"]) == acknowledged
    assert store.list_events(lease.camera_id) == []
    assert store.list_events(lease.camera_id, state="all") == [acknowledged]


def test_review_counts_and_filters_include_events_beyond_the_inbox_limit(workspace, attribute_database):
    """Older unreviewed alerts count even behind a full page of reviewed alerts."""
    store, lease, spool, _config = workspace
    zone = store.save_zone(lease.camera_id, SPEC)
    event = trigger(lease, spool, zone)
    attribute_database.execute(
        """INSERT INTO boxmot_attributes.incidents(camera_id,id,payload,image,size,created_at,acknowledged_at)
        SELECT %s,'event-'||n,%s::jsonb||jsonb_build_object(
            'id','event-'||n,'type',CASE WHEN n<105 THEN 'dwell' ELSE 'region_entry' END),%s,%s,
            clock_timestamp()-(206-n)*interval '1 second',
            CASE WHEN n>=105 THEN clock_timestamp() END
        FROM generate_series(0,205) AS n""",
        (lease.camera_id, json.dumps(event), JPEG, len(json.dumps(event)) + len(JPEG)),
    )
    assert store.needs_review_counts([]) == {}
    assert store.needs_review_counts(["empty-camera"]) == {"empty-camera": 0}
    assert store.needs_review_counts([lease.camera_id, "empty-camera"]) == {
        lease.camera_id: 105, "empty-camera": 0,
    }
    latest = store.list_events(lease.camera_id, state="all")
    assert len(latest) == 100 and all(item["acknowledged_at"] for item in latest)
    older = store.list_events(lease.camera_id, incident_type="dwell")
    assert len(older) == 100 and all(not item["acknowledged_at"] for item in older)
    assert len(store.list_events(lease.camera_id, state="all", incident_type="dwell")) == 100
    assert store.list_events(lease.camera_id, state="reviewed", incident_type="dwell") == []
    reviewed = store.acknowledge(lease.camera_id, "event-0")
    assert store.needs_review_counts([lease.camera_id]) == {lease.camera_id: 104}
    assert store.list_events(lease.camera_id, state="reviewed", incident_type="dwell") == [reviewed]
    assert "image" not in reviewed
    assert len(store.list_events(lease.camera_id, state="reviewed", incident_type="region_entry")) == 100
    assert store.list_events(lease.camera_id, incident_type="region_entry") == []


@pytest.mark.parametrize("policy", [
    {"max_events": 1}, {"max_bytes": 1}, {"retention_seconds": 1},
])
def test_review_summary_applies_current_retention_without_an_inbox_read(workspace, attribute_database, policy):
    """Counting prunes expired or excess evidence even when no camera worker runs."""
    store, lease, spool, _config = workspace
    zone = store.save_zone(lease.camera_id, SPEC)
    for track_id in range(2):
        assert store.publish(trigger(lease, spool, zone, track_id=track_id), JPEG, ownership=lease)
    assert store.needs_review_counts([lease.camera_id]) == {lease.camera_id: 2}
    # Change persisted policy directly so summary must enforce it itself.
    attribute_database.execute(
        "UPDATE boxmot_attributes.incident_policies SET config=config||%s::jsonb WHERE camera_id=%s",
        (json.dumps(policy), lease.camera_id),
    )
    if "retention_seconds" in policy:
        attribute_database.execute(
            "UPDATE boxmot_attributes.incidents SET created_at=clock_timestamp()-interval '2 seconds' "
            "WHERE camera_id=%s",
            (lease.camera_id,),
        )
    expected = 1 if "max_events" in policy else 0
    assert store.needs_review_counts([lease.camera_id]) == {lease.camera_id: expected}
    assert attribute_database.execute(
        "SELECT count(*) AS count FROM boxmot_attributes.incidents WHERE camera_id=%s", (lease.camera_id,),
    ).fetchone()["count"] == expected


@pytest.mark.parametrize("filters", [
    {"state": "unknown"}, {"state": ""}, {"incident_type": "region_count"},
    {"incident_type": "unknown"}, {"incident_type": ""}, {"limit": 0}, {"limit": 101},
])
def test_invalid_event_filters_fail_before_reading_storage(filters):
    """List validation is independent of the database connection."""
    store = object.__new__(IncidentStore)
    with pytest.raises(ValueError):
        store.list_events("north", **filters)


def test_changed_rule_and_expired_worker_cannot_publish(workspace, attribute_database):
    store, lease, spool, _config = workspace
    zone = store.save_zone(lease.camera_id, SPEC)
    event = trigger(lease, spool, zone)
    changed = store.save_zone(lease.camera_id, {**SPEC, "revision": zone["revision"], "enabled": False})
    assert not store.publish(event, JPEG, ownership=lease)
    assert changed["revision"] != event["zone_revision"]
    attribute_database.execute(
        "UPDATE boxmot_attributes.camera_leases SET expires_at=clock_timestamp()-interval '1 second' "
        "WHERE camera_id=%s",
        (lease.camera_id,),
    )
    with pytest.raises(OwnershipLost):
        store.publish(event, JPEG, ownership=lease)
    assert store.list_events(lease.camera_id) == []


@pytest.mark.parametrize("terminal", ["ended", "interrupted", "completed"])
def test_visit_progress_preserves_trigger_image_and_acknowledgement_and_cannot_regress(
    workspace, attribute_database, terminal,
):
    store, lease, spool, _config = workspace
    zone = store.save_zone(lease.camera_id, SPEC)
    event = trigger(lease, spool, zone)
    assert store.publish(event, JPEG, ownership=lease)
    acknowledged = store.acknowledge(lease.camera_id, event["id"])
    store.delete_zone(lease.camera_id, zone["id"], zone["revision"])
    update = progress(event)
    assert store.update_progress([update], ownership=lease) == 1
    assert store.update_progress([update], ownership=lease) == 0
    assert store.update_progress([progress(event, elapsed=9)], ownership=lease) == 0
    assert (
        store.update_progress(
            [progress(event, elapsed=10, visit_last_seen_at_unix_s=event["captured_at_unix_s"])], ownership=lease
        )
        == 0
    )
    assert store.update_progress([progress(event, elapsed=11, generation=2)], ownership=lease) == 0
    image, current = store.evidence(lease.camera_id, event["id"])
    assert image == JPEG
    assert current["acknowledged_at"] == acknowledged["acknowledged_at"]
    mutable = {"visit_dwell_seconds", "visit_last_seen_at_unix_s", "visit_status"}
    assert {key: current[key] for key in event if key not in mutable} == {
        key: value for key, value in event.items() if key not in mutable
    }
    assert current["visit_dwell_seconds"] == 10 and current["dwell_seconds"] == 1
    row = attribute_database.execute(
        "SELECT size,payload FROM boxmot_attributes.incidents WHERE camera_id=%s AND id=%s",
        (lease.camera_id, event["id"]),
    ).fetchone()
    assert row["size"] == len(JPEG) + len(json.dumps(row["payload"], separators=(",", ":")).encode())
    assert store.update_progress([progress(event, status=terminal)], ownership=lease) == 1
    assert store.update_progress([progress(event, elapsed=20)], ownership=lease) == 0
    assert store.update_progress([progress(event, elapsed=20, status="interrupted")], ownership=lease) == 0
    assert store.get_event(lease.camera_id, event["id"])["visit_status"] == terminal
    assert len(store.list_events(lease.camera_id, state="all")) == 1


def test_visit_progress_uses_monotonic_dwell_when_capture_utc_moves_backward(workspace):
    store, lease, spool, _config = workspace
    zone = store.save_zone(lease.camera_id, SPEC)
    event = trigger(lease, spool, zone)
    assert store.publish(event, JPEG, ownership=lease)
    assert store.update_progress([progress(event, visit_last_seen_at_unix_s=100)], ownership=lease) == 1
    assert (
        store.update_progress([progress(event, status="interrupted", visit_last_seen_at_unix_s=99)], ownership=lease)
        == 1
    )
    retained = store.get_event(lease.camera_id, event["id"])
    assert retained["visit_dwell_seconds"] == 10
    assert retained["visit_last_seen_at_unix_s"] == 99
    assert retained["visit_status"] == "interrupted"
    assert retained["captured_at_unix_s"] == event["captured_at_unix_s"]


def test_old_payloads_and_missing_events_are_not_backfilled_by_progress(workspace, attribute_database):
    store, lease, spool, _config = workspace
    zone = store.save_zone(lease.camera_id, SPEC)
    original = trigger(lease, spool, zone)
    assert store.update_progress([progress(original)], ownership=lease) == 0
    assert store.publish(original, JPEG, ownership=lease)
    attribute_database.execute(
        "UPDATE boxmot_attributes.incidents SET payload=payload-"
        "ARRAY['visit_dwell_seconds','visit_last_seen_at_unix_s','visit_status']::text[] WHERE camera_id=%s",
        (lease.camera_id,),
    )
    assert store.update_progress([progress(original)], ownership=lease) == 0
    retained = store.get_event(lease.camera_id, original["id"])
    assert not any(key.startswith("visit_") for key in retained)


@pytest.mark.parametrize("expired", ["session", "ownership"])
def test_visit_progress_requires_the_original_active_writer(workspace, attribute_database, expired):
    store, lease, spool, _config = workspace
    zone = store.save_zone(lease.camera_id, SPEC)
    event = trigger(lease, spool, zone)
    assert store.publish(event, JPEG, ownership=lease)
    if expired == "session":
        attribute_database.execute("UPDATE boxmot_attributes.runs SET state='stopped' WHERE run_id=%s", (spool.run_id,))
    else:
        attribute_database.execute(
            "UPDATE boxmot_attributes.camera_leases SET expires_at=clock_timestamp()-interval '1 second' "
            "WHERE camera_id=%s",
            (lease.camera_id,),
        )
    with pytest.raises(OwnershipLost):
        store.update_progress([progress(event)], ownership=lease)
    assert store.get_event(lease.camera_id, event["id"])["visit_dwell_seconds"] == event["dwell_seconds"]


def test_growing_progress_payload_obeys_the_retention_byte_budget(workspace, attribute_database):
    store, lease, spool, config = workspace
    zone = store.save_zone(lease.camera_id, SPEC)
    event = trigger(lease, spool, zone)
    assert store.publish(event, JPEG, ownership=lease)
    size = attribute_database.execute(
        "SELECT size FROM boxmot_attributes.incidents WHERE camera_id=%s AND id=%s",
        (lease.camera_id, event["id"]),
    ).fetchone()["size"]
    store.configure(lease.camera_id, replace(config, max_bytes=size), ownership=lease)
    assert store.update_progress([progress(event, elapsed=1000000000.0)], ownership=lease) == 1
    assert (
        attribute_database.execute(
            "SELECT count(*) AS n FROM boxmot_attributes.incidents WHERE camera_id=%s",
            (lease.camera_id,),
        ).fetchone()["n"]
        == 0
    )


def test_count_bytes_and_age_limits_apply_to_acknowledged_and_open_events(workspace, attribute_database):
    store, lease, spool, config = workspace
    zone = store.save_zone(lease.camera_id, SPEC)
    store.configure(lease.camera_id, replace(config, max_events=2), ownership=lease)
    for track_id in range(3):
        assert store.publish(trigger(lease, spool, zone, track_id=track_id), JPEG, ownership=lease)
    retained = store.list_events(lease.camera_id, state="all")
    assert len(retained) == 2 and {event["track_id"] for event in retained} == {1, 2}
    store.acknowledge(lease.camera_id, retained[0]["id"])
    attribute_database.execute(
        "UPDATE boxmot_attributes.incidents SET created_at=clock_timestamp()-interval '8 days' WHERE camera_id=%s",
        (lease.camera_id,),
    )
    assert store.list_events(lease.camera_id, state="all") == []
    store.configure(lease.camera_id, replace(config, max_bytes=1), ownership=lease)
    assert not store.publish(trigger(lease, spool, zone, track_id=4), JPEG, ownership=lease)
    assert store.list_events(lease.camera_id, state="all") == []


def test_zone_capacity_serialized_and_old_session_cannot_write(workspace, attribute_database):
    store, lease, spool, _config = workspace
    zone = store.save_zone(lease.camera_id, SPEC)
    for number in range(63):
        store.save_zone(lease.camera_id, {**SPEC, "id": f"zone-{number}"})
    with pytest.raises(IncidentConflict, match="64-zone"):
        store.save_zone(lease.camera_id, {**SPEC, "id": "overflow"})
    attribute_database.execute("UPDATE boxmot_attributes.runs SET state='stopped' WHERE run_id=%s", (spool.run_id,))
    with pytest.raises(OwnershipLost, match="session"):
        store.publish(trigger(lease, spool, zone), JPEG, ownership=lease)


def test_stopped_camera_retention_is_enforced_by_maintenance(workspace, attribute_database):
    store, lease, spool, _config = workspace
    zone = store.save_zone(lease.camera_id, SPEC)
    assert store.publish(trigger(lease, spool, zone), JPEG, ownership=lease)
    attribute_database.execute(
        "UPDATE boxmot_attributes.incidents SET created_at=clock_timestamp()-interval '8 days' WHERE camera_id=%s",
        (lease.camera_id,),
    )
    lease.close()
    maintain_database("BOXMOT_ATTRIBUTES_DATABASE_URL")
    # Query storage directly; a list API also prunes and would hide a missing sweep.
    assert (
        attribute_database.execute(
            "SELECT count(*) AS n FROM boxmot_attributes.incidents WHERE camera_id=%s", (lease.camera_id,)
        ).fetchone()["n"]
        == 0
    )


def test_disabled_policy_stops_publication_and_applies_smaller_retention_budget(workspace, attribute_database):
    store, lease, spool, config = workspace
    zone = store.save_zone(lease.camera_id, SPEC)
    for track_id in range(3):
        assert store.publish(trigger(lease, spool, zone, track_id=track_id), JPEG, ownership=lease)
    store.configure(lease.camera_id, replace(config, enabled=False, max_events=1), ownership=lease)
    assert (
        attribute_database.execute(
            "SELECT count(*) AS n FROM boxmot_attributes.incidents WHERE camera_id=%s", (lease.camera_id,)
        ).fetchone()["n"]
        == 1
    )
    assert not store.publish(trigger(lease, spool, zone, track_id=99), JPEG, ownership=lease)


@pytest.mark.parametrize("kind", sorted(INCIDENT_TYPES))
def test_background_recorder_commits_every_method_with_original_evidence_and_real_ownership(workspace, kind):
    store, lease, spool, config = workspace
    spec, frames = method_scenario(kind)
    zone = store.save_zone(lease.camera_id, spec)
    recorder = IncidentRecorder("BOXMOT_ATTRIBUTES_DATABASE_URL", config, lease)
    try:
        deadline = time.monotonic() + 5
        while not recorder.snapshot()["rules_ready"] and time.monotonic() < deadline:
            time.sleep(0.01)
        assert recorder.snapshot()["rules_ready"]
        image = np.full((100, 100, 3), 123, dtype=np.uint8)
        observed = time.monotonic()
        captured = time.time()
        for index, tracks in enumerate([*frames, frames[-1], frames[-1]]):
            recorder.submit(
                image,
                tracks,
                session_id=spool.run_id,
                generation=1,
                frame_index=index,
                sample_id=f"sample-{index}",
                timestamp_s=float(index),
                captured_at_unix_s=captured + index,
                observed_monotonic=observed + index,
            )
        image[:] = 0
        assert recorder.flush(timeout=5)
        (event,) = store.list_events(lease.camera_id)
        assert event["zone"] == zone
        assert event["type"] == kind
        assert event["session_id"] == spool.run_id and event["sample_id"] == "sample-1"
        if kind in {"dwell", "occupancy"}:
            assert event["visit_dwell_seconds"] == 3 and event["dwell_seconds"] == 1
        else:
            assert event["dwell_seconds"] == 0
            assert not any(key.startswith("visit_") for key in event)
        if kind == "occupancy":
            assert event["count"] == event["count_threshold"] == len(event["tracks"]) == 2
            assert event["track"] is None and not event["evidence_truncated"]
        encoded, metadata = store.evidence(lease.camera_id, event["id"])
        restored = cv2.imdecode(np.frombuffer(encoded, dtype=np.uint8), cv2.IMREAD_COLOR)
        assert float(restored.mean()) == pytest.approx(123, abs=1)
        assert metadata["encoded_width"] == metadata["width"] == 100
        assert store.acknowledge(lease.camera_id, event["id"])["acknowledged_at"]
        recorder.reset()
        assert recorder.flush(timeout=5)
        retained = store.get_event(lease.camera_id, event["id"])
        if kind in {"dwell", "occupancy"}:
            assert retained["visit_status"] == "interrupted"
            assert retained["visit_dwell_seconds"] == 3
        else:
            assert not any(key.startswith("visit_") for key in retained)
        assert retained["acknowledged_at"]
        assert recorder.snapshot()["committed"] == 1
    finally:
        recorder.close()


@pytest.mark.parametrize("kind", sorted(INCIDENT_TYPES))
def test_every_method_preserves_evidence_after_rule_revision_and_deletion(workspace, kind):
    store, lease, spool, _config = workspace
    spec, frames = method_scenario(kind)
    zone = store.save_zone(lease.camera_id, spec)
    event = method_event(lease, spool, zone, frames)
    assert store.publish(event, JPEG, ownership=lease)
    assert not store.publish(event, JPEG, ownership=lease)
    updated = store.save_zone(lease.camera_id, {**spec, "revision": zone["revision"], "name": "Renamed rule"})
    store.delete_zone(lease.camera_id, updated["id"], updated["revision"])
    image, historical = store.evidence(lease.camera_id, event["id"])
    assert image == JPEG and historical["zone"] == zone
    assert historical["type"] == kind
    assert store.acknowledge(lease.camera_id, event["id"])["acknowledged_at"]
    assert store.list_events(lease.camera_id) == []
    if kind in {"dwell", "occupancy"}:
        assert store.update_progress([progress(event)], ownership=lease) == 1
        image, current = store.evidence(lease.camera_id, event["id"])
        assert image == JPEG and current["zone"] == zone and current["dwell_seconds"] == event["dwell_seconds"]
        if kind == "occupancy":
            assert current["count"] == event["count"] and current["tracks"] == event["tracks"]
    else:
        assert store.update_progress([progress(event)], ownership=lease) == 0


@pytest.mark.parametrize("kind", sorted(INCIDENT_TYPES))
@pytest.mark.parametrize("failure", ["revision", "camera", "session", "ownership"])
def test_every_method_rejects_stale_rules_and_unowned_publication(workspace, attribute_database, kind, failure):
    store, lease, spool, _config = workspace
    spec, frames = method_scenario(kind)
    zone = store.save_zone(lease.camera_id, spec)
    event = method_event(lease, spool, zone, frames)
    if failure == "revision":
        store.save_zone(lease.camera_id, {**spec, "revision": zone["revision"], "enabled": False})
        assert not store.publish(event, JPEG, ownership=lease)
    elif failure == "camera":
        with pytest.raises(ValueError, match="another camera"):
            store.publish({**event, "camera_id": "another-camera"}, JPEG, ownership=lease)
    else:
        if failure == "session":
            attribute_database.execute(
                "UPDATE boxmot_attributes.runs SET state='stopped' WHERE run_id=%s", (spool.run_id,),
            )
        else:
            attribute_database.execute(
                "UPDATE boxmot_attributes.camera_leases SET expires_at=clock_timestamp()-interval '1 second' "
                "WHERE camera_id=%s", (lease.camera_id,),
            )
        with pytest.raises(OwnershipLost):
            store.publish(event, JPEG, ownership=lease)
    assert store.list_events(lease.camera_id, state="all") == []


def test_all_methods_share_camera_retention_limits(workspace):
    store, lease, spool, config = workspace
    store.configure(lease.camera_id, replace(config, max_events=3), ownership=lease)
    event_ids = []
    for kind in sorted(INCIDENT_TYPES):
        spec, frames = method_scenario(kind)
        zone = store.save_zone(lease.camera_id, {**spec, "id": kind})
        event = method_event(lease, spool, zone, frames)
        assert store.publish(event, JPEG, ownership=lease)
        event_ids.append(event["id"])
        store.acknowledge(lease.camera_id, event["id"])
    assert {event["id"] for event in store.list_events(lease.camera_id, state="all")} == set(event_ids[-3:])
    store.configure(lease.camera_id, replace(config, max_bytes=1), ownership=lease)
    assert store.list_events(lease.camera_id, state="all") == []


@pytest.mark.parametrize("kind,change", [
    ("dwell", {"type": "unknown"}),
    ("dwell", {"type": []}),
    ("dwell", {"type": {}}),
    ("dwell", {"type": "occupancy"}),
    ("dwell", {"timestamp_s": float("nan")}),
    ("dwell", {"dwell_seconds": -1}),
    ("dwell", {"generation": 0}),
    ("dwell", {"visit_status": "ended"}),
    ("dwell", {"visit_dwell_seconds": 2}),
    ("dwell", {"visit_last_seen_at_unix_s": 0}),
    ("region_entry", {"visit_status": "active"}),
    ("region_exit", {"dwell_seconds": 1}),
    ("region_exit", {"track_id": 999}),
    ("region_entry", {"support_point": [float("inf"), 0.5]}),
    ("line_crossing", {"direction": "both"}),
    ("line_crossing", {"direction": []}),
    ("line_crossing", {"direction": {}}),
    ("occupancy", {"track_id": 7}),
    ("occupancy", {"count": 1}),
    ("occupancy", {"count_threshold": 1}),
    ("occupancy", {"tracks": []}),
    ("occupancy", {"evidence_truncated": True}),
])
def test_malformed_method_evidence_is_rejected_before_publication(workspace, kind, change):
    store, lease, spool, _config = workspace
    spec, frames = method_scenario(kind)
    zone = store.save_zone(lease.camera_id, spec)
    event = method_event(lease, spool, zone, frames)
    with pytest.raises(ValueError):
        store.publish({**event, **change}, JPEG, ownership=lease)
    assert store.list_events(lease.camera_id, state="all") == []


def test_large_occupancy_evidence_keeps_the_count_and_bounded_object_sample(workspace):
    store, lease, spool, _config = workspace
    spec, frames = method_scenario("occupancy")
    zone = store.save_zone(lease.camera_id, {**spec, "count_threshold": 40})
    crowd = [{**frames[0][0], "track_id": identity} for identity in range(40)]
    event = method_event(lease, spool, zone, [crowd, crowd])
    assert store.publish(event, JPEG, ownership=lease)
    encoded, retained = store.evidence(lease.camera_id, event["id"])
    assert encoded == JPEG and retained["count"] == retained["count_threshold"] == 40
    assert len(retained["tracks"]) == 32 and retained["evidence_truncated"]
    assert len({track["track_id"] for track in retained["tracks"]}) == 32


def test_line_evidence_cannot_claim_a_direction_excluded_by_its_rule(workspace):
    store, lease, spool, _config = workspace
    spec, frames = method_scenario("line_crossing")
    zone = store.save_zone(lease.camera_id, spec)
    event = method_event(lease, spool, zone, frames)
    opposite = "a_to_b" if event["direction"] == "b_to_a" else "b_to_a"
    event["zone"] = {**event["zone"], "direction": opposite}
    with pytest.raises(ValueError, match="direction must match"):
        store.publish(event, JPEG, ownership=lease)


def test_default_dwell_type_does_not_rewrite_historical_snapshots(workspace, attribute_database):
    store, lease, spool, _config = workspace
    zone = store.save_zone(lease.camera_id, SPEC)
    event = trigger(lease, spool, zone)
    assert store.publish(event, JPEG, ownership=lease)
    attribute_database.execute(
        "UPDATE boxmot_attributes.incident_zones SET spec=spec-'type' WHERE camera_id=%s", (lease.camera_id,),
    )
    attribute_database.execute(
        "UPDATE boxmot_attributes.incidents SET payload=jsonb_set(payload,'{zone}',(payload->'zone')-'type') "
        "WHERE camera_id=%s", (lease.camera_id,),
    )
    assert store.list_zones(lease.camera_id)[0]["type"] == "dwell"
    _image, historical = store.evidence(lease.camera_id, event["id"])
    assert "type" not in historical["zone"]


def test_schema_v6_requires_explicit_upgrade_and_preserves_existing_cameras(attribute_database):
    from boxmot_platform.attributes.database import (
        _ASSOCIATION_UPGRADE_SQL,
        _CALIBRATION_UPGRADE_SQL,
        _CAMERA_REGISTRY_UPGRADE_SQL,
        _EVIDENCE_UPGRADE_SQL,
        _SCHEMA_SQL,
        _UPGRADE_SQL,
        SCHEMA_VERSION,
    )
    from psycopg import Rollback, sql

    from boxmot.utils.config import ConfigurationError

    ensure_schema(attribute_database)
    with attribute_database.transaction():
        attribute_database.execute(
            sql.SQL("ALTER SCHEMA boxmot_attributes RENAME TO {}").format(sql.Identifier("saved_" + uuid4().hex))
        )
        for statement in (
            _SCHEMA_SQL,
            _UPGRADE_SQL,
            _EVIDENCE_UPGRADE_SQL,
            _CALIBRATION_UPGRADE_SQL,
            _ASSOCIATION_UPGRADE_SQL,
            _CAMERA_REGISTRY_UPGRADE_SQL,
        ):
            attribute_database.execute(statement, prepare=False)
        attribute_database.execute(
            "INSERT INTO boxmot_attributes.camera_registry(scope,id,name,source_secret) "
            "VALUES('scope','camera','Camera','{}')"
        )
        with pytest.raises(ConfigurationError, match="upgrade"):
            ensure_schema(attribute_database)
        ensure_schema(attribute_database, upgrade=True)
        assert (
            attribute_database.execute("SELECT name FROM boxmot_attributes.camera_registry").fetchone()["name"]
            == "Camera"
        )
        assert (
            attribute_database.execute(
                "SELECT obj_description(oid,'pg_namespace') AS version FROM pg_namespace "
                "WHERE nspname='boxmot_attributes'"
            ).fetchone()["version"]
            == SCHEMA_VERSION
        )
        for table in ("incident_zones", "incident_policies", "incidents"):
            assert (
                attribute_database.execute(f"SELECT count(*) AS n FROM boxmot_attributes.{table}").fetchone()["n"] == 0
            )
        raise Rollback()
