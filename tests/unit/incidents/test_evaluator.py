"""Dwell is continuous observed presence, not a tracker prediction or outage."""

from __future__ import annotations

import copy
import math

import pytest
from boxmot_platform.incidents.config import IncidentConfig
from boxmot_platform.incidents.evaluator import IncidentEvaluator
from boxmot_platform.incidents.geometry import box_centroid, contains, validate_polygon
from boxmot_platform.incidents.rules import zone_spec

ZONE = {
    **zone_spec(
        {
            "id": "loading",
            "name": "Loading area",
            "polygon": [[0, 0], [1, 0], [1, 1], [0, 1]],
            "dwell_seconds": 2,
        }
    ),
    "camera_id": "camera",
    "revision": 1,
}
TRACK = {
    "geometry_mode": "aabb",
    "geometry": [10, 10, 30, 50],
    "track_id": 7,
    "class_id": 0,
    "detection_index": 0,
    "score": 0.9,
}


def observe(evaluator, now, tracks=None, zones=None, **changes):
    return evaluator.update(
        [copy.deepcopy(TRACK)] if tracks is None else tracks,
        [ZONE] if zones is None else zones,
        {
            "observed_monotonic": float(now),
            "captured_at_unix_s": 1700000000.0 + now,
            "timestamp_s": float(now),
            "session_id": "session",
            "generation": 1,
            "width": 100,
            "height": 100,
            "frame_index": int(now),
            "sample_id": f"frame-{now}",
            **changes,
        },
    )


def test_one_event_per_visit_and_original_rule_and_track_are_detached():
    evaluator = IncidentEvaluator("camera")
    assert observe(evaluator, 0) == observe(evaluator, 1) == []
    (event,) = observe(evaluator, 2)
    assert event["dwell_seconds"] == 2
    assert event["started_at_unix_s"] == 1700000000
    assert event["track_id"] == 7
    assert event["zone"] == ZONE
    assert observe(evaluator, 3) == observe(evaluator, 4) == []
    event["track"]["geometry"][0] = 900
    event["zone"]["polygon"][0][0] = 0.5
    assert TRACK["geometry"][0] == 10 and ZONE["polygon"][0][0] == 0
    observe(evaluator, 5, tracks=[])
    assert observe(evaluator, 6) == observe(evaluator, 7) == []
    (next_event,) = observe(evaluator, 8)
    assert next_event["id"] != event["id"]


def test_sound_preference_is_snapshotted_without_repeating_alerts():
    evaluator = IncidentEvaluator("camera")
    zone = {**copy.deepcopy(ZONE), "notification_sound": True}
    assert observe(evaluator, 0, zones=[zone]) == observe(evaluator, 1, zones=[zone]) == []
    (event,) = observe(evaluator, 2, zones=[zone])
    assert event["zone"]["notification_sound"] is True
    assert observe(evaluator, 3, zones=[zone]) == []
    zone["notification_sound"] = False
    assert event["zone"]["notification_sound"] is True


def test_visit_progress_coalesces_observations_without_changing_or_repeating_trigger():
    evaluator = IncidentEvaluator("camera")
    observe(evaluator, 0)
    observe(evaluator, 1)
    assert evaluator.drain_progress() == []
    (event,) = observe(evaluator, 2)
    assert event["visit_dwell_seconds"] == event["dwell_seconds"] == 2
    assert event["visit_status"] == "active"
    # Acknowledging the delivered event does not alter the observed visit.
    event["acknowledged_at"] = "2026-12-11T12:00:00+00:00"
    assert observe(evaluator, 3) == observe(evaluator, 4) == []
    assert evaluator.drain_progress() == [{
        "id": event["id"],
        "camera_id": "camera",
        "session_id": "session",
        "generation": 1,
        "visit_dwell_seconds": 4.0,
        "visit_last_seen_at_unix_s": 1700000004.0,
        "visit_status": "active",
    }]
    assert event["visit_dwell_seconds"] == event["dwell_seconds"] == 2
    assert event["visit_last_seen_at_unix_s"] == 1700000002
    # Reading progress never advances a timer in the absence of another observation.
    assert evaluator.drain_progress() == []
    assert observe(evaluator, 5, captured_at_unix_s=100, timestamp_s=-500) == []
    (latest,) = evaluator.drain_progress()
    assert latest["visit_dwell_seconds"] == 5
    assert latest["visit_last_seen_at_unix_s"] == 100


def test_observed_centroid_exit_ends_at_last_inside_observation_and_reentry_is_a_new_visit():
    evaluator = IncidentEvaluator("camera")
    observe(evaluator, 0)
    observe(evaluator, 1)
    (event,) = observe(evaluator, 2)
    observe(evaluator, 3)
    assert observe(evaluator, 4, tracks=[{**TRACK, "geometry": [110, 0, 130, 50]}]) == []
    (ended,) = evaluator.drain_progress()
    assert ended["id"] == event["id"]
    assert ended["visit_status"] == "ended"
    assert ended["visit_dwell_seconds"] == 3
    assert ended["visit_last_seen_at_unix_s"] == 1700000003
    observe(evaluator, 5)
    observe(evaluator, 6)
    (next_event,) = observe(evaluator, 7)
    assert next_event["id"] != event["id"]
    (progress,) = evaluator.drain_progress()
    assert progress["id"] == next_event["id"] and progress["visit_status"] == "active"


@pytest.mark.parametrize("now,changes", [
    (4, {"tracks": []}),
    (4, {"tracks": [{**TRACK, "detection_index": -1}]}),
    (4, {"tracks": [{**TRACK, "geometry": [30, 0, 10, 50]}]}),
    (4, {"tracks": [{**TRACK, "class_id": 2}]}),
    (4, {"zones": []}),
    (4, {"zones": [{**ZONE, "revision": 2}]}),
    (4, {"zones": [{**ZONE, "enabled": False}]}),
    (4, {"session_id": "reconnected"}),
    (4, {"generation": 2}),
    (4, {"width": 200}),
    (4, {"observed_monotonic": float("nan")}),
    (10, {}),
    (2, {}),
])
def test_uncertain_continuity_interrupts_and_freezes_last_observed_progress(now, changes):
    evaluator = IncidentEvaluator("camera")
    observe(evaluator, 0)
    observe(evaluator, 1)
    (event,) = observe(evaluator, 2)
    observe(evaluator, 3)
    assert observe(evaluator, now, **changes) == []
    (progress,) = evaluator.drain_progress()
    assert progress["id"] == event["id"]
    assert progress["session_id"] == "session" and progress["generation"] == 1
    assert progress["visit_status"] == "interrupted"
    assert progress["visit_dwell_seconds"] == 3
    assert progress["visit_last_seen_at_unix_s"] == 1700000003
    assert evaluator.drain_progress() == []


def test_reset_preserves_terminal_progress_until_drained_and_drain_returns_detached_updates():
    evaluator = IncidentEvaluator("camera")
    observe(evaluator, 0)
    observe(evaluator, 1)
    (event,) = observe(evaluator, 2)
    (trigger_progress,) = evaluator.drain_progress()
    trigger_progress["visit_dwell_seconds"] = 999
    assert observe(evaluator, 3) == observe(evaluator, 4) == []
    evaluator.reset()
    evaluator.reset()
    assert evaluator.drain_progress() == [{
        "id": event["id"],
        "camera_id": "camera",
        "session_id": "session",
        "generation": 1,
        "visit_dwell_seconds": 4.0,
        "visit_last_seen_at_unix_s": 1700000004.0,
        "visit_status": "interrupted",
    }]
    assert evaluator.drain_progress() == []


def test_pending_progress_is_bounded_and_preserves_terminal_updates_over_new_active_visits():
    evaluator = IncidentEvaluator("camera")
    all_events = []
    for batch in range(33):
        tracks = [{**TRACK, "track_id": batch * 128 + index} for index in range(128)]
        start = batch * 3
        observe(evaluator, start, tracks=tracks)
        observe(evaluator, start + 1, tracks=tracks)
        events = observe(evaluator, start + 2, tracks=tracks)
        assert len(events) == 128
        all_events.extend(events)
    updates = evaluator.drain_progress()
    assert len(updates) == 4096
    assert {update["id"] for update in updates} == {event["id"] for event in all_events[:4096]}
    assert all(update["visit_status"] == "interrupted" for update in updates)
    assert evaluator.dropped_progress == 128
    assert all(set(update) == {
        "camera_id", "id", "session_id", "generation",
        "visit_dwell_seconds", "visit_last_seen_at_unix_s", "visit_status",
    } for update in updates)
    evaluator.reset()
    assert {update["id"] for update in evaluator.drain_progress()} == {event["id"] for event in events}


@pytest.mark.parametrize(
    "interruption",
    [
        [],
        [{**TRACK, "detection_index": -1}],
        [{**TRACK, "class_id": 2}],
        [{**TRACK, "geometry": [110, 0, 130, 50]}],
    ],
)
def test_missing_prediction_wrong_class_and_exit_restart_dwell(interruption):
    evaluator = IncidentEvaluator("camera")
    observe(evaluator, 0)
    observe(evaluator, 1, tracks=interruption)
    assert observe(evaluator, 2) == observe(evaluator, 3) == []
    assert len(observe(evaluator, 4)) == 1


@pytest.mark.parametrize("change", [{"session_id": "reconnected"}, {"generation": 2}, {"width": 200}])
def test_new_session_generation_or_resolution_does_not_inherit_presence(change):
    evaluator = IncidentEvaluator("camera")
    observe(evaluator, 0)
    observe(evaluator, 1)
    assert observe(evaluator, 2, **change) == []
    assert observe(evaluator, 3, **change) == []
    assert len(observe(evaluator, 4, **change)) == 1


def test_gap_backward_clock_and_explicit_reset_discard_elapsed_presence():
    evaluator = IncidentEvaluator("camera")
    observe(evaluator, 0)
    observe(evaluator, 1)
    assert observe(evaluator, 10) == []
    assert observe(evaluator, 9) == []
    assert observe(evaluator, 10) == []
    evaluator.reset()
    assert observe(evaluator, 11) == observe(evaluator, 12) == []
    assert len(observe(evaluator, 13)) == 1


def test_source_timestamp_jump_does_not_change_monotonic_dwell():
    evaluator = IncidentEvaluator("camera")
    observe(evaluator, 0, timestamp_s=5000.0)
    observe(evaluator, 1, timestamp_s=-9000.0)
    (event,) = observe(evaluator, 2, timestamp_s=0.0)
    assert event["dwell_seconds"] == 2 and event["timestamp_s"] == 0


def test_large_crowd_bounds_event_payloads_and_reports_capacity_omissions():
    evaluator = IncidentEvaluator("camera")
    tracks = [{**TRACK, "track_id": index} for index in range(4097)]
    assert observe(evaluator, 0, tracks=tracks) == []
    assert observe(evaluator, 1, tracks=tracks) == []
    events = observe(evaluator, 2, tracks=tracks)
    assert len(events) == 128
    assert evaluator.ignored_tracks == 3
    assert evaluator.dropped_events == 4096 - 128
    assert observe(evaluator, 3, tracks=tracks) == []
    assert {update["id"] for update in evaluator.drain_progress()} == {event["id"] for event in events}


def test_rule_revision_and_disabling_restart_only_affected_visits():
    evaluator = IncidentEvaluator("camera")
    observe(evaluator, 0)
    observe(evaluator, 1)
    revised = {**ZONE, "revision": 2}
    assert observe(evaluator, 2, zones=[revised]) == []
    assert observe(evaluator, 3, zones=[revised]) == []
    assert len(observe(evaluator, 4, zones=[revised])) == 1
    observe(evaluator, 5, zones=[{**revised, "enabled": False}])
    assert observe(evaluator, 6, zones=[revised]) == []
    assert observe(evaluator, 7, zones=[revised]) == []
    assert len(observe(evaluator, 8, zones=[revised])) == 1


@pytest.mark.parametrize("angle", [0, math.pi / 4, math.pi / 2, math.pi])
def test_centroid_is_normalized_and_obb_rotation_does_not_move_it(angle):
    """Both box formats use their centre even on a non-square frame."""
    assert box_centroid(TRACK, 200, 100) == pytest.approx((0.1, 0.3))
    track = {**TRACK, "geometry_mode": "obb", "geometry": [20, 30, 20, 40, angle]}
    assert box_centroid(track, 200, 100) == pytest.approx((0.1, 0.3))


@pytest.mark.parametrize(
    "track",
    [
        TRACK,
        {**TRACK, "geometry_mode": "obb", "geometry": [20, 30, 20, 40, math.pi / 4]},
    ],
)
@pytest.mark.parametrize("top,bottom,expected", [(0.2, 0.4, True), (0.45, 0.55, False), (0.3, 0.4, True)])
def test_dwell_uses_centroid_even_when_box_extends_outside_region(track, top, bottom, expected):
    """Centroid membership, including the boundary, controls dwell eligibility."""
    zone = {**ZONE, "polygon": [[0.1, top], [0.3, top], [0.3, bottom], [0.1, bottom]]}
    evaluator = IncidentEvaluator("camera")
    assert observe(evaluator, 0, tracks=[track], zones=[zone]) == []
    assert observe(evaluator, 1, tracks=[track], zones=[zone]) == []
    events = observe(evaluator, 2, tracks=[track], zones=[zone])
    assert len(events) == int(expected)
    if expected:
        assert events[0]["support_point"] == pytest.approx([0.2, 0.3])


def test_centroid_exit_restarts_dwell_while_box_still_overlaps_region():
    """A box edge remaining inside cannot preserve an exited centroid's visit."""
    zone = {**ZONE, "polygon": [[0.1, 0.2], [0.3, 0.2], [0.3, 0.4], [0.1, 0.4]]}
    evaluator = IncidentEvaluator("camera")
    observe(evaluator, 0, zones=[zone])
    observe(evaluator, 1, zones=[zone])
    assert observe(evaluator, 2, zones=[zone], tracks=[{**TRACK, "geometry": [10, 0, 30, 30]}]) == []
    assert observe(evaluator, 3, zones=[zone]) == observe(evaluator, 4, zones=[zone]) == []
    assert len(observe(evaluator, 5, zones=[zone])) == 1


def test_concave_zone_boundaries():
    polygon = validate_polygon([[0, 0], [1, 0], [1, 0.25], [0.25, 0.25], [0.25, 1], [0, 1]])
    assert contains(polygon, (0.25, 0.25)) and contains(polygon, (0.1, 0.9))
    assert not contains(polygon, (0.8, 0.8))
    assert contains(polygon[::-1], (0.25, 0.25))


@pytest.mark.parametrize(
    "polygon",
    [
        [[0, 0], [0.5, 0.5], [1, 1]],
        [[0, 0], [1, 1], [0, 1], [1, 0]],
        [[0, 0], [1, 0], [1, 1], [0, 0]],
        [[0, 0], [True, 0], [0, 1]],
        [[0, 0], [float("nan"), 0], [0, 1]],
        [[0, 0], [1.01, 0], [0, 1]],
    ],
)
def test_invalid_polygons_are_rejected(polygon):
    with pytest.raises(ValueError):
        validate_polygon(polygon)


@pytest.mark.parametrize(
    "change",
    [
        {"enabled": 1},
        {"notification_sound": 1},
        {"notification_sound": "true"},
        {"notification_sound": None},
        {"dwell_seconds": True},
        {"dwell_seconds": float("inf")},
        {"dwell_seconds": 10**400},
        {"class_ids": [0, 0]},
        {"class_ids": []},
        {"class_ids": [False]},
        {"name": "\nCamera"},
        {"id": "../camera"},
        {"revision": 0},
        {"unexpected": 1},
    ],
)
def test_zone_validation_rejects_malformed_operator_input(change):
    with pytest.raises(ValueError):
        zone_spec({"id": "zone", "name": "Area", "polygon": [[0, 0], [1, 0], [0, 1]], "dwell_seconds": 2, **change})


def test_zone_sound_is_opt_in():
    body = {"name": "Area", "polygon": [[0, 0], [1, 0], [0, 1]], "dwell_seconds": 2}
    assert zone_spec(body)["notification_sound"] is False
    assert zone_spec({**body, "notification_sound": False})["notification_sound"] is False
    assert zone_spec({**body, "notification_sound": True})["notification_sound"] is True


@pytest.mark.parametrize(
    "change",
    [
        {"enabled": "true"},
        {"max_gap_s": 0},
        {"max_gap_s": float("nan")},
        {"max_gap_s": True},
        {"retention_seconds": 604801},
        {"max_events": 100001},
        {"max_bytes": 0},
        {"width": 63},
        {"width": 1921},
    ],
)
def test_worker_policy_limits(change):
    with pytest.raises(ValueError):
        IncidentConfig(**change)
