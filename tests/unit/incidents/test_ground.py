"""Ground rules consume real metric observations without duplicated cameras or clocks."""

from __future__ import annotations

import copy
import json

import pytest
from boxmot_platform.incidents.ground import GroundRuleEvaluator, confirmed_ground_points, ground_zone_spec


def zone(kind="dwell", **changes):
    body = {
        "id": "door",
        "name": "Door",
        "type": kind,
        "polygon": [[-2, -2], [2, -2], [2, 2], [-2, 2]],
        "dwell_seconds": 1 if kind in {"dwell", "occupancy"} else 0,
        "calibration_version": "v1",
        "calibration_epoch": 1,
    }
    if kind == "line_crossing":
        body.update(polygon=[[0, -2], [0, 2]], direction="both")
    if kind == "occupancy":
        body["count_threshold"] = 2
    return {**ground_zone_spec({**body, **changes}), "group_id": "yard", "revision": 1}


def point(at=100.0, x=0.0, y=0.0, global_id="g1", cameras=("north", "south")):
    return {
        "global_id": global_id,
        "class_id": 0,
        "position": [x, y],
        "observed_at": at,
        "camera_ids": list(cameras),
        "members": [
            {"camera_id": camera, "session_id": "s", "generation": 1, "track_id": index}
            for index, camera in enumerate(cameras)
        ],
    }


@pytest.mark.parametrize("kind", ["region_count", "dwell", "region_entry", "region_exit", "line_crossing", "occupancy"])
def test_all_methods_use_ground_positions_and_global_identity(kind):
    evaluator, rule = GroundRuleEvaluator("yard", "v1", 1), zone(kind)
    if kind == "occupancy":
        frames = [[point(100), point(100, global_id="g2")], [point(101), point(101, global_id="g2")]]
    elif kind == "region_entry":
        frames = [[point(100, x=3)], [point(101)]]
    elif kind == "region_exit":
        frames = [[point(100)], [point(101, x=3)]]
    elif kind == "line_crossing":
        frames = [[point(100, x=1)], [point(101, x=-1)]]
    else:
        frames = [[point(100)], [point(101)]]
    for index, points in enumerate(frames):
        evaluator.update([rule], points, 100 + index)
    if kind == "region_count":
        assert evaluator.events == []
        assert evaluator.snapshot()["rules"][0]["count"] == 1
    else:
        (event,) = evaluator.events
        assert event["type"] == kind
        assert event["evidence_kind"] == "ground"
        assert event["coordinate_space"] == "ground_m"
        assert event["camera_ids"] == ["north", "south"]
        assert event["global_id"] == (None if kind == "occupancy" else "g1")
        assert "camera_id" not in event and "image" not in event
        if kind == "occupancy":
            assert event["count"] == 2
        elif kind == "line_crossing":
            assert event["direction"] == "a_to_b"


def test_held_observation_and_snapshot_reads_do_not_advance_dwell():
    evaluator, rule = GroundRuleEvaluator("yard", "v1", 1), zone()
    evaluator.update([rule], [point(100)], 100)
    for at in (100.3, 100.9, 101.8):
        evaluator.update([rule], [point(100)], at)
        assert evaluator.snapshot()["rules"][0]["max_dwell_seconds"] == 0
    assert evaluator.events == []
    evaluator.update([rule], [point(101.9)], 101.9)
    assert evaluator.events[0]["dwell_seconds"] == pytest.approx(1.9)


def test_gaps_losses_and_calibration_epochs_break_continuity():
    rule = zone()
    evaluator = GroundRuleEvaluator("yard", "v1", 1)
    evaluator.update([rule], [point(100)], 100)
    evaluator.update([rule], [point(103)], 103)
    assert evaluator.events == []
    evaluator.update([rule], [point(104)], 104)
    event = evaluator.events[0]
    evaluator.update([rule], [], 104.1)
    assert evaluator.progress[event["id"]]["visit_status"] == "interrupted"
    evaluator.update([rule], [point(104.2)], 104.2)
    assert len(evaluator.events) == 1
    after = GroundRuleEvaluator("yard", "v1", 2, evaluator.state)
    after.update([rule], [point(105)], 105)
    assert after.snapshot()["rules"] == []


def test_restart_does_not_duplicate_event_and_progress_keeps_original_evidence():
    evaluator, rule = GroundRuleEvaluator("yard", "v1", 1), zone()
    evaluator.update([rule], [point(100)], 100)
    evaluator.update([rule], [point(101)], 101)
    event = copy.deepcopy(evaluator.events[0])
    resumed = GroundRuleEvaluator("yard", "v1", 1, json.loads(json.dumps(evaluator.state)))
    resumed.update([rule], [point(102, x=1)], 102)
    assert resumed.events == []
    assert resumed.progress[event["id"]]["visit_dwell_seconds"] == 2
    assert event["support_point"] == [0, 0]
    resumed.update([{**rule, "revision": 2}], [point(102.1)], 102.1)
    assert resumed.progress[event["id"]]["visit_status"] == "interrupted"


def test_line_crossing_deadband_finite_extent_and_direction_filter():
    evaluator, rule = GroundRuleEvaluator("yard", "v1", 1), zone("line_crossing", direction="a_to_b")
    for at, x, y in [
        (100, 1, 0),
        (100.1, 0.01, 0),
        (100.2, -0.01, 0),
        (100.3, -1, 0),
        (100.4, 1, 0),
        (100.5, 1, 3),
        (100.6, -1, 3),
    ]:
        evaluator.update([rule], [point(at, x, y)], at)
    assert len(evaluator.events) == 1
    metrics = evaluator.snapshot()["rules"][0]
    assert metrics["crossings_a_to_b"] == metrics["crossings_b_to_a"] == 1


def test_disappearance_does_not_fabricate_region_exit():
    evaluator, rule = GroundRuleEvaluator("yard", "v1", 1), zone("region_exit")
    evaluator.update([rule], [point(100)], 100)
    evaluator.update([rule], [], 101)
    assert evaluator.events == []
    assert evaluator.snapshot()["rules"][0]["exits"] == 0


def test_occupancy_waits_for_every_counted_observation():
    evaluator, rule = GroundRuleEvaluator("yard", "v1", 1), zone("occupancy")
    evaluator.update([rule], [point(100), point(100, global_id="g2")], 100)
    evaluator.update([rule], [point(101), point(100, global_id="g2")], 101)
    assert evaluator.events == []
    evaluator.update([rule], [point(101), point(101, global_id="g2")], 101)
    assert evaluator.events[0]["dwell_seconds"] == 1


def test_capacity_is_explicit_and_never_raises_partial_count_alert():
    evaluator, rule = GroundRuleEvaluator("yard", "v1", 1), zone("occupancy", dwell_seconds=0)
    evaluator.update([rule], [point(global_id=f"g{i}") for i in range(257)], 100)
    assert evaluator.events == []
    assert evaluator.snapshot()["rules"][0]["count"] is None
    assert evaluator.snapshot()["rules"][0]["capacity_limited"]


@pytest.mark.parametrize(
    "changes",
    [
        {"polygon": [[float("nan"), 0], [1, 0], [1, 1]]},
        {"calibration_epoch": True},
        {"calibration_epoch": 0},
        {"calibration_version": None},
        {"class_ids": [1]},
        {"coordinate_space": "image"},
        {"polygon": [[0, 0], [200000, 0], [1, 1]]},
    ],
)
def test_ground_spec_rejects_invalid_coordinates_and_scope(changes):
    with pytest.raises(ValueError):
        zone(**changes)


def test_confirmed_points_deduplicate_cameras_and_omit_conflicts_stale_or_missing():
    def key(*parts):
        return json.dumps(parts, separators=(",", ":"))

    state = {"streams": {}, "locals": {}, "world_motion": {"g1": {"mean": [2, 3, 0, 0], "observed_at": 100}}}
    for camera in ("north", "south"):
        state["streams"][key(camera, "s", 1)] = {"sequence": 1, "observed_at": 100}
        state["locals"][key(camera, "s", 1, 1)] = {
            "camera_id": camera,
            "session_id": "s",
            "generation": 1,
            "track_id": 1,
            "sequence": 1,
            "last_seen": 100,
            "global_id": "g1",
        }
    assert len(confirmed_ground_points(state, 100)) == 1
    state["streams"][key("north", "s", 1)] = {"sequence": 2, "observed_at": 100.1}
    assert confirmed_ground_points(state, 100.1)[0]["camera_ids"] == ["south"]
    state["locals"][key("south", "s", 1, 2)] = {**state["locals"][key("south", "s", 1, 1)], "track_id": 2}
    assert confirmed_ground_points(state, 100.1) == []
    assert confirmed_ground_points(state, 103) == []


def test_occupancy_support_loss_interrupts_instead_of_inventing_exit():
    evaluator, rule = GroundRuleEvaluator("yard", "v1", 1), zone("occupancy")
    evaluator.update([rule], [point(100), point(100, global_id="g2")], 100)
    evaluator.update([rule], [point(101), point(101, global_id="g2")], 101)
    event_id = evaluator.events[0]["id"]
    evaluator.update([rule], [point(101.2)], 101.2)
    assert evaluator.progress[event_id]["visit_status"] == "interrupted"
    assert evaluator.snapshot()["rules"][0]["count"] == 1


def test_association_observer_does_not_change_matches_and_receives_every_accepted_frame():
    from boxmot_platform.association.engine import AssociationEngine

    from tests.unit.association.test_engine import calibration, frame, seed

    engine = AssociationEngine()
    initial, _ = seed(engine)
    observations = [frame("a", i) for i in range(6, 9)]
    observations.insert(1, observations[0])  # Repeated source frames do not evaluate rules twice.
    snapshots = []
    expected = engine.process(initial, observations, calibration())
    actual = engine.process(
        initial,
        observations,
        calibration(),
        observer=lambda state, item: snapshots.append((copy.deepcopy(state), item["sequence"])),
    )
    assert actual == expected
    assert [sequence for _state, sequence in snapshots] == [6, 7, 8]
    assert all(len(confirmed_ground_points(state, state["watermark"])) == 1 for state, _sequence in snapshots)


def test_occupancy_held_track_then_observation_gap_cannot_extend_episode():
    evaluator, rule = GroundRuleEvaluator("yard", "v1", 1), zone("occupancy", count_threshold=1, dwell_seconds=2)
    evaluator.update([rule], [point(100)], 100)
    evaluator.update([rule], [point(100)], 101.9)
    evaluator.update([rule], [point(102.1)], 102.1)
    assert evaluator.events == []
    assert evaluator.snapshot()["rules"][0]["condition_dwell_seconds"] == 0
