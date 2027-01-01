"""Observed transition, count and finite-line contracts for platform rules."""

from __future__ import annotations

import copy
import math

import pytest
from boxmot_platform.incidents.evaluator import IncidentEvaluator
from boxmot_platform.incidents.geometry import crossing_direction, line_side, validate_line, within_line_extent
from boxmot_platform.incidents.rules import INCIDENT_TYPES, RULE_TYPES, zone_spec

POLYGON = [[0.25, 0.25], [0.75, 0.25], [0.75, 0.75], [0.25, 0.75]]
LINE = [[0.25, 0.5], [0.75, 0.5]]


def rule(kind, **changes):
    body = {
        "id": kind,
        "name": kind.replace("_", " "),
        "type": kind,
        "polygon": LINE if kind == "line_crossing" else POLYGON,
        "dwell_seconds": 2 if kind == "dwell" else 0,
    }
    if kind == "occupancy":
        body["count_threshold"] = 2
    return {**zone_spec({**body, **changes}), "revision": 1, "camera_id": "camera"}


def track(x=0.5, y=0.5, identity=1, **changes):
    return {
        "track_id": identity,
        "class_id": 0,
        "detection_index": 0,
        "geometry_mode": "aabb",
        "geometry": [x * 100 - 5, y * 100 - 5, x * 100 + 5, y * 100 + 5],
        "score": 0.9,
        **changes,
    }


def frame(evaluator, now, tracks, rules, **changes):
    return evaluator.update(
        tracks,
        rules,
        {
            "observed_monotonic": float(now),
            "captured_at_unix_s": 1700000000 + now,
            "timestamp_s": now,
            "session_id": "session",
            "generation": 1,
            "width": 100,
            "height": 100,
            "frame_index": int(now),
            "sample_id": f"frame-{now}",
            **changes,
        },
    )


def test_all_rule_types_have_canonical_specs_and_type_specific_fields():
    assert INCIDENT_TYPES == {"dwell", "region_entry", "region_exit", "line_crossing", "occupancy"}
    assert RULE_TYPES == INCIDENT_TYPES | {"region_count"}
    for kind in RULE_TYPES:
        spec = rule(kind)
        assert spec["type"] == kind
        assert ("direction" in spec) == (kind == "line_crossing")
        assert ("count_threshold" in spec) == (kind == "occupancy")
    assert rule("line_crossing")["direction"] == "both"
    assert rule("occupancy", dwell_seconds=0)["dwell_seconds"] == 0
    assert rule("occupancy", dwell_seconds=86400)["dwell_seconds"] == 86400
    assert zone_spec({"name": "Area", "polygon": POLYGON, "dwell_seconds": 3})["type"] == "dwell"
    assert zone_spec({"name": "Entry", "polygon": POLYGON, "type": "region_entry"})["dwell_seconds"] == 0
    count = zone_spec({"name": "Count", "polygon": POLYGON, "type": "region_count"})
    assert count["dwell_seconds"] == 0 and count["notification_sound"] is False


@pytest.mark.parametrize(
    "kind,changes",
    [
        ("region_entry", {"dwell_seconds": 1}),
        ("region_exit", {"dwell_seconds": -1}),
        ("region_count", {"dwell_seconds": 1}),
        ("region_count", {"notification_sound": True}),
        ("region_count", {"direction": "both"}),
        ("region_count", {"count_threshold": 2}),
        ("region_count", {"polygon": LINE}),
        ("line_crossing", {"direction": "left"}),
        ("line_crossing", {"direction": []}),
        ("line_crossing", {"polygon": POLYGON}),
        ("region_entry", {"polygon": LINE}),
        ("occupancy", {"count_threshold": 0}),
        ("occupancy", {"count_threshold": 4097}),
        ("occupancy", {"count_threshold": True}),
        ("occupancy", {"count_threshold": 1.5}),
        ("occupancy", {"dwell_seconds": -1}),
        ("occupancy", {"dwell_seconds": float("nan")}),
        ("occupancy", {"dwell_seconds": True}),
        ("dwell", {"direction": "both"}),
        ("line_crossing", {"count_threshold": 1}),
        ("dwell", {"type": "unknown"}),
        ("dwell", {"type": []}),
    ],
)
def test_type_specific_rule_validation_rejects_invalid_inputs(kind, changes):
    with pytest.raises(ValueError):
        rule(kind, **changes)


def test_occupancy_requires_count_threshold():
    with pytest.raises(ValueError, match="count_threshold"):
        zone_spec({"name": "Queue", "polygon": POLYGON, "type": "occupancy"})


@pytest.mark.parametrize("geometry_mode", ["aabb", "obb"])
def test_count_only_tracks_observed_centroids_without_alerts_or_progress(geometry_mode):
    """Count current visitors and transitions without creating alert episodes."""
    evaluator = IncidentEvaluator("camera")
    spec = rule("region_count")

    def person(x=0.5, identity=1, **changes):
        item = track(x=x, identity=identity, **changes)
        if geometry_mode == "obb":
            item.update(geometry_mode="obb", geometry=[x * 100, 50, 20, 40, 0.8])
        return item

    frames = [
        [person(0.1)],
        [person(0.25), person(identity=2)],  # Boundary centroid counts inside.
        [person(), person(identity=2), person(identity=2), person(identity=3, class_id=2)],
        [person(), person(0.9, identity=2), person(identity=4, detection_index=-1)],
    ]
    for now, tracks in enumerate(frames):
        assert frame(evaluator, now, tracks, [spec]) == []
        assert evaluator.drain_progress() == []
    metrics = evaluator.snapshot()["rules"][0]
    assert metrics["type"] == "region_count"
    assert (metrics["count"], metrics["peak_count"], metrics["entries"], metrics["exits"]) == (1, 2, 1, 1)
    assert metrics["mean_dwell_seconds"] == metrics["max_dwell_seconds"] == 2
    assert metrics["condition_dwell_seconds"] == 0 and not metrics["threshold_active"]
    assert frame(evaluator, 4, [], [spec]) == []
    assert evaluator.snapshot()["rules"][0]["exits"] == 1  # Track loss is not an observed exit.
    evaluator.reset()
    assert evaluator.snapshot()["rules"] == [] and evaluator.drain_progress() == []


def test_counting_same_rule_and_track_ids_on_two_cameras_is_independent():
    """A camera's visits, counters and resets cannot affect another camera."""
    north, south = IncidentEvaluator("north"), IncidentEvaluator("south")
    spec = rule("region_count", id="entrance")
    north_rule, south_rule = {**spec, "camera_id": "north"}, {**spec, "camera_id": "south"}
    assert frame(north, 0, [track(x=0.1)], [north_rule]) == []
    assert frame(south, 0, [track()], [south_rule]) == []
    assert frame(north, 1, [track(), track(identity=2)], [north_rule]) == []
    assert frame(south, 1, [track(x=0.9)], [south_rule]) == []
    north_metrics, south_metrics = north.snapshot()["rules"][0], south.snapshot()["rules"][0]
    assert (north_metrics["count"], north_metrics["entries"], north_metrics["exits"]) == (2, 1, 0)
    assert (south_metrics["count"], south_metrics["entries"], south_metrics["exits"]) == (0, 0, 1)
    assert frame(north, 2, [track()], [{**north_rule, "revision": 2}]) == []
    assert north.snapshot()["rules"][0]["peak_count"] == 1
    assert south.snapshot()["rules"][0] == south_metrics
    north.reset()
    assert south.snapshot()["rules"][0] == south_metrics
    assert north.drain_progress() == south.drain_progress() == []


@pytest.mark.parametrize(
    "line",
    [
        None,
        [],
        [[0, 0]],
        [[0, 0], [1, 0], [0, 1]],
        [[0, 0], [0, 0]],
        [[False, 0], [1, 0]],
        [[0, 0], [math.inf, 0]],
        [[0, 0], [1.01, 0]],
        [[0, 0], [1, 0, 0]],
        [[0, 0], [1e-10, 0]],
    ],
)
def test_invalid_finite_lines_are_rejected(line):
    with pytest.raises(ValueError):
        validate_line(line)


def test_line_geometry_defines_a_b_deadband_and_finite_segment():
    line = validate_line(LINE)
    assert line == LINE and line is not LINE
    assert line_side(line, (0.5, 0.4)) == -1
    assert line_side(line, (0.5, 0.6)) == 1
    assert line_side(line, (0.5, 0.502)) == 0
    assert line_side(line, (0.5, 0.505)) == line_side(line, (0.5, 0.495)) == 0
    assert crossing_direction(line, (0.5, 0.4), (0.5, 0.6)) == "a_to_b"
    assert crossing_direction(line, (0.5, 0.6), (0.5, 0.4)) == "b_to_a"
    assert crossing_direction(line, (0.2, 0.4), (0.2, 0.6)) is None
    assert crossing_direction(line, (0.25, 0.4), (0.25, 0.6)) == "a_to_b"
    assert crossing_direction(line, (0.5, 0.4), (0.5, 0.45)) is None
    assert crossing_direction(line, (0.5, 0.4), (0.5, 0.5)) is None
    assert within_line_extent(line, (0.5, 0.503))
    assert within_line_extent(line, (0.25, 0.5))
    assert not within_line_extent(line, (0.2, 0.5))


@pytest.mark.parametrize("geometry_mode", ["aabb", "obb"])
def test_entry_exit_require_observed_transition_and_boundary_counts_inside(geometry_mode):
    evaluator = IncidentEvaluator("camera")
    rules = [rule("region_entry"), rule("region_exit")]

    def person(x):
        return (
            track(x=x) if geometry_mode == "aabb" else track(geometry_mode="obb", geometry=[x * 100, 50, 20, 40, 0.7])
        )

    assert frame(evaluator, 0, [person(0.5)], rules) == []
    (exit_event,) = frame(evaluator, 1, [person(0.8)], rules)
    assert exit_event["type"] == "region_exit"
    (entry_event,) = frame(evaluator, 2, [person(0.75)], rules)
    assert entry_event["type"] == "region_entry"
    assert entry_event["dwell_seconds"] == 0
    assert entry_event["started_at_unix_s"] == entry_event["captured_at_unix_s"]
    assert not any(name.startswith("visit_") for name in entry_event)
    assert frame(evaluator, 3, [person(0.5)], rules) == []
    assert frame(evaluator, 4, [], rules) == []
    assert frame(evaluator, 5, [person(0.8)], rules) == []
    assert evaluator.drain_progress() == []
    for metrics in evaluator.snapshot()["rules"]:
        assert metrics["entries"] == 1 and metrics["exits"] == 1


@pytest.mark.parametrize("kind", ["region_entry", "region_exit", "line_crossing"])
@pytest.mark.parametrize(
    "interruption",
    [
        "missing",
        "prediction",
        "invalid",
        "class",
        "session",
        "generation",
        "resolution",
        "gap",
        "revision",
        "disabled",
        "reset",
    ],
)
def test_instant_rules_do_not_bridge_interrupted_observations(kind, interruption):
    evaluator = IncidentEvaluator("camera")
    spec = rule(kind, class_ids=[0, 1])
    before = track(y=0.1 if kind != "region_exit" else 0.5)
    after = track(y=0.7 if kind != "region_exit" else 0.9)
    frame(evaluator, 0, [before], [spec])
    changes = {}
    if interruption in {"missing", "prediction", "invalid", "disabled"}:
        tracks = (
            []
            if interruption == "missing"
            else [{**before, "detection_index": -1}]
            if interruption == "prediction"
            else [{**before, "geometry": [0, 0, 0, 0]}]
            if interruption == "invalid"
            else [before]
        )
        frame(evaluator, 1, tracks, [{**spec, "enabled": False}] if interruption == "disabled" else [spec])
    elif interruption == "class":
        after["class_id"] = 1
    elif interruption == "session":
        changes["session_id"] = "new"
    elif interruption == "generation":
        changes["generation"] = 2
    elif interruption == "resolution":
        changes["width"] = 101
    elif interruption == "revision":
        spec = {**spec, "revision": 2}
    elif interruption == "reset":
        evaluator.reset()
    assert frame(evaluator, 10 if interruption == "gap" else 2, [after], [spec], **changes) == []


@pytest.mark.parametrize("geometry_mode", ["aabb", "obb"])
@pytest.mark.parametrize(
    "direction,expected", [("both", ["a_to_b", "b_to_a"]), ("a_to_b", ["a_to_b"]), ("b_to_a", ["b_to_a"])]
)
def test_directional_line_events_and_totals_are_independent(direction, expected, geometry_mode):
    evaluator = IncidentEvaluator("camera")
    spec = rule("line_crossing", direction=direction)
    all_events = []
    for now, y in enumerate([0.3, 0.499, 0.501, 0.7, 0.7, 0.5, 0.3]):
        person = (
            track(y=y) if geometry_mode == "aabb" else track(geometry_mode="obb", geometry=[50, y * 100, 20, 40, 0.8])
        )
        all_events.extend(frame(evaluator, now, [person], [spec]))
    assert [event["direction"] for event in all_events] == expected
    assert len({event["id"] for event in all_events}) == len(expected)
    metrics = evaluator.snapshot()["rules"][0]
    assert metrics["crossings_a_to_b"] == metrics["crossings_b_to_a"] == 1
    assert metrics["count"] is None


def test_line_extension_and_deadband_jitter_do_not_count():
    evaluator = IncidentEvaluator("camera")
    spec = rule("line_crossing")
    for now, (x, y) in enumerate([(0.1, 0.3), (0.1, 0.7), (0.5, 0.7), (0.5, 0.501), (0.5, 0.499), (0.5, 0.7)]):
        assert frame(evaluator, now, [track(x=x, y=y)], [spec]) == []
    metrics = evaluator.snapshot()["rules"][0]
    assert metrics["crossings_a_to_b"] == metrics["crossings_b_to_a"] == 0


@pytest.mark.parametrize("geometry_mode", ["aabb", "obb"])
def test_occupancy_hold_progress_and_rearm_preserve_aggregate_evidence(geometry_mode):
    evaluator = IncidentEvaluator("camera")
    spec = rule("occupancy", dwell_seconds=2)
    people = [track(identity=1), track(identity=2)]
    if geometry_mode == "obb":
        people = [{**person, "geometry_mode": "obb", "geometry": [50, 50, 20, 40, 0.8]} for person in people]
    assert frame(evaluator, 0, people, [spec]) == frame(evaluator, 1, people, [spec]) == []
    (event,) = frame(evaluator, 2, people, [spec])
    assert event["count"] == event["count_threshold"] == 2
    assert all(event[name] is None for name in ("track", "track_id", "class_id", "support_point"))
    assert event["tracks"] == people and event["evidence_truncated"] is False
    assert event["dwell_seconds"] == event["visit_dwell_seconds"] == 2
    original = copy.deepcopy(event)
    assert frame(evaluator, 3, people + [track(identity=3)], [spec]) == []
    (progress,) = evaluator.drain_progress()
    assert progress["visit_dwell_seconds"] == 3 and progress["visit_status"] == "active"
    assert frame(evaluator, 4, people[:1], [spec]) == []
    (progress,) = evaluator.drain_progress()
    assert progress["visit_status"] == "ended" and progress["visit_dwell_seconds"] == 3
    assert event == original
    frame(evaluator, 5, people, [spec])
    frame(evaluator, 6, people, [spec])
    (next_event,) = frame(evaluator, 7, people, [spec])
    assert next_event["id"] != event["id"]
    evaluator.reset()
    assert evaluator.drain_progress()[0]["visit_status"] == "interrupted"
    assert evaluator.snapshot()["rules"] == []
    assert evaluator.snapshot()["session_id"] is None


def test_counts_use_unique_observed_matching_ids_and_zero_hold_can_fire_immediately():
    evaluator = IncidentEvaluator("camera")
    spec = rule("occupancy")
    people = [
        track(),
        track(),
        track(identity=2, detection_index=-1),
        track(identity=3, class_id=1),
        track(identity=4, geometry=[0, 0, 0, 0]),
        track(identity=5, x=0.9),
    ]
    assert frame(evaluator, 0, people, [spec]) == []
    assert evaluator.snapshot()["rules"][0]["count"] == 1
    people.append(track(identity=2))
    (event,) = frame(evaluator, 1, people, [spec])
    assert event["count"] == 2 and event["dwell_seconds"] == 0
    assert [person["track_id"] for person in event["tracks"]] == [1, 2]


def test_occupancy_evidence_has_bounded_detached_tracks():
    evaluator = IncidentEvaluator("camera")
    people = [track(identity=index) for index in range(40)]
    spec = rule("occupancy", count_threshold=30)
    (event,) = frame(evaluator, 0, people, [spec])
    assert event["count"] == 40 and len(event["tracks"]) == 32 and event["evidence_truncated"] is True
    people[0]["geometry"][0] = 900
    spec["polygon"][0][0] = 0
    assert event["tracks"][0]["geometry"][0] == 45
    assert event["zone"]["polygon"][0][0] == 0.25


@pytest.mark.parametrize(
    "change", [{"session_id": "new"}, {"generation": 2}, {"width": 101}, {"observed_monotonic": 10.0}]
)
def test_occupancy_context_interrupts_and_restarts_hold(change):
    evaluator = IncidentEvaluator("camera")
    spec = rule("occupancy", dwell_seconds=1)
    people = [track(identity=1), track(identity=2)]
    frame(evaluator, 0, people, [spec])
    (event,) = frame(evaluator, 1, people, [spec])
    assert frame(evaluator, 2, people, [spec], **change) == []
    (progress,) = evaluator.drain_progress()
    assert progress["id"] == event["id"] and progress["visit_status"] == "interrupted"
    assert evaluator.snapshot()["rules"][0]["condition_dwell_seconds"] == 0


def test_live_metrics_describe_current_occupants_and_reset_only_changed_rule():
    evaluator = IncidentEvaluator("camera")
    rules = [rule("occupancy", dwell_seconds=10), rule("region_entry")]
    frame(evaluator, 0, [track()], rules)
    frame(evaluator, 1, [track(), track(identity=2)], rules)
    frame(evaluator, 2, [track(), track(identity=2)], rules)
    snapshot = evaluator.snapshot()
    assert snapshot["session_id"] == "session" and snapshot["generation"] == 1
    assert snapshot["started_at_unix_s"] == 1700000000 and snapshot["captured_at_unix_s"] == 1700000002
    occupancy = snapshot["rules"][0]
    assert occupancy["count"] == occupancy["peak_count"] == 2
    assert occupancy["max_dwell_seconds"] == 2 and occupancy["mean_dwell_seconds"] == 1.5
    assert occupancy["threshold_active"] is True and occupancy["condition_dwell_seconds"] == 1
    snapshot["rules"][0]["count"] = 999
    snapshot["heatmap"]["values"][0] = 999
    assert evaluator.snapshot()["rules"][0]["count"] == 2
    assert evaluator.snapshot()["heatmap"]["values"][0] == 0
    frame(evaluator, 3, [track()], [{**rules[0], "revision": 2}, rules[1]])
    changed, unchanged = evaluator.snapshot()["rules"]
    assert changed["peak_count"] == 1 and changed["max_dwell_seconds"] == 0
    assert unchanged["peak_count"] == 2 and unchanged["max_dwell_seconds"] == 3
    frame(evaluator, 4, [], [])
    assert evaluator.snapshot()["rules"] == []


def test_dwell_class_changes_do_not_inherit_presence_when_both_classes_match():
    evaluator = IncidentEvaluator("camera")
    spec = rule("dwell", class_ids=[0, 1], dwell_seconds=1)
    frame(evaluator, 0, [track()], [spec])
    (event,) = frame(evaluator, 1, [track()], [spec])
    assert frame(evaluator, 2, [track(class_id=1)], [spec]) == []
    (progress,) = evaluator.drain_progress()
    assert progress["id"] == event["id"] and progress["visit_status"] == "interrupted"
    (next_event,) = frame(evaluator, 3, [track(class_id=1)], [spec])
    assert next_event["class_id"] == 1 and next_event["dwell_seconds"] == 1


def test_heatmap_is_independent_of_rule_filters_but_resets_with_camera_context():
    evaluator = IncidentEvaluator("camera")
    people = [track(class_id=5), track(identity=2, class_id=6)]
    frame(evaluator, 0, people, [])
    frame(evaluator, 1, people, [])
    assert sum(evaluator.snapshot()["heatmap"]["values"]) == 2
    assert evaluator.snapshot()["rules"] == []
    frame(evaluator, 2, people, [], generation=2)
    assert sum(evaluator.snapshot()["heatmap"]["values"]) == 0


def test_path_through_deadband_beyond_endpoint_does_not_invent_crossing():
    evaluator = IncidentEvaluator("camera")
    spec = rule("line_crossing", polygon=[[0.5, 0.2], [0.5, 0.8]])
    for now, (x, y) in enumerate([(0.8, 0.5), (0.5, 0.9), (0.2, 0.5)]):
        assert frame(evaluator, now, [track(x=x, y=y)], [spec]) == []
    metrics = evaluator.snapshot()["rules"][0]
    assert metrics["crossings_a_to_b"] == metrics["crossings_b_to_a"] == 0
