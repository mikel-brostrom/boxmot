"""Joint overlap matching consumes complete frames and independent evidence."""

from __future__ import annotations

import json

import pytest
from boxmot_platform.association.engine import AssociationEngine

from tests.unit.association.test_engine import (
    calibration,
    frame,
    seed,
    three_camera_calibration,
    track,
)


def _engine() -> AssociationEngine:
    """Keep the synthetic geometry observable without imposing appearance."""
    return AssociationEngine({"ambiguity_margin_m": 0.05, "position_noise_m": 0.3})


def _local(state: dict, camera: str, identity: int) -> dict:
    """Locate a local identity independently of the serialized state key."""
    return next(
        value for value in state["locals"].values()
        if value["camera_id"] == camera and value["track_id"] == identity
    )


@pytest.mark.parametrize("reverse_boxes", [False, True])
@pytest.mark.parametrize("restart", [False, True])
def test_joint_assignment_resolves_competing_nearest_neighbors(reverse_boxes: bool, restart: bool) -> None:
    """The globally best two pairs differ from first-come nearest allocation."""
    engine = _engine()
    anchors = [track(1, x=2), track(2, x=2.4)]
    state, published = seed(engine, tracks=anchors)
    identities = {item["track_id"]: item["global_id"] for item in published}
    for sequence in range(6, 12):
        targets = [track(10, x=2.1), track(11, x=1.7)]
        if reverse_boxes:
            targets.reverse()
        state, _, _ = engine.process(
            state,
            [frame("a", sequence, tracks=anchors), frame("b", sequence, tracks=targets)],
            calibration(),
        )
        if restart:
            state = json.loads(json.dumps(state, allow_nan=False))
            engine = _engine()
    assert _local(state, "b", 10)["global_id"] == identities[2]
    assert _local(state, "b", 11)["global_id"] == identities[1]
    assert _local(state, "a", 1)["global_id"] == identities[1]
    assert _local(state, "a", 2)["global_id"] == identities[2]


@pytest.mark.parametrize("reverse_boxes", [False, True])
def test_same_foreign_identity_cannot_choose_between_two_current_rows_by_box_order(reverse_boxes: bool) -> None:
    """Disagreeing views of one ID cannot award it to the first target box."""
    engine, state, group = _engine(), {}, three_camera_calibration()
    for sequence in range(10):
        state, _, _ = engine.process(
            state,
            [frame("b", sequence), frame("c", sequence)],
            group,
        )
    identity = _local(state, "b", 1)["global_id"]
    assert identity is not None
    assert _local(state, "c", 1)["global_id"] == identity
    # A local identity can drift onto a different person. Retain the published
    # intervals while independent evidence has not established a correction.
    for sequence in range(10, 20):
        state, _, _ = engine.process(
            state,
            [
                frame("b", sequence),
                frame("c", sequence, tracks=[track(1, x=2 + 0.1 * (sequence - 9))]),
            ],
            group,
        )
    for sequence in range(20, 25):
        targets = [track(10, x=2), track(11, x=3)]
        if reverse_boxes:
            targets.reverse()
        state, _, _ = engine.process(
            state,
            [
                frame("b", sequence),
                frame("c", sequence, tracks=[track(1, x=3)]),
                frame("a", sequence, time=sequence * 0.2 + 0.01, tracks=targets),
            ],
            group,
        )
        assert _local(state, "b", 1)["global_id"] == identity
        assert _local(state, "c", 1)["global_id"] == identity
        for track_id in (10, 11):
            assert _local(state, "a", track_id)["global_id"] is None
            assert _local(state, "a", track_id)["candidate_count"] == 0


def test_box_absent_from_latest_reference_frame_cannot_compete_with_visible_box() -> None:
    """A recently missing track must not block a match present in both frames."""
    engine = _engine()
    state, published = seed(engine, tracks=[track(1, x=2), track(2, x=2.4)])
    identity = next(item["global_id"] for item in published if item["track_id"] == 2)
    for sequence in range(6, 9):
        state, updates, _ = engine.process(
            state,
            [
                frame("a", sequence, tracks=[track(2, x=2.4)]),
                frame("b", sequence, tracks=[track(10, x=2.1)]),
            ],
            calibration(),
        )
    target = next(item for item in updates if item["camera_id"] == "b")
    assert target["global_id"] == identity
    assert target["confirmed_timestamp_s"] == pytest.approx(1.6)


@pytest.mark.parametrize("distance,should_match", [(0.6, True), (0.8, False)])
def test_isolated_joint_pair_preserves_configured_distance_boundary(distance: float, should_match: bool) -> None:
    """The ambiguity margin must not silently shrink a lone pair's radius."""
    engine = AssociationEngine({"position_noise_m": 0.3})
    state, published = seed(engine)
    identity = published[0]["global_id"]
    for sequence in range(6, 9):
        state, _, _ = engine.process(
            state,
            [frame("a", sequence), frame("b", sequence, tracks=[track(10, x=2 + distance)])],
            calibration(),
        )
    assert (_local(state, "b", 10)["global_id"] == identity) is should_match


def test_ambiguous_neighbor_does_not_suppress_a_confident_joint_pair() -> None:
    """A distant unresolved pair cannot veto another uniquely supported pair."""
    engine = AssociationEngine({"position_noise_m": 0.3})
    anchors = [track(1, x=2), track(2, x=3.54)]
    state, published = seed(engine, tracks=anchors)
    identity = next(item["global_id"] for item in published if item["track_id"] == 2)
    for sequence in range(6, 9):
        state, _, _ = engine.process(
            state,
            [
                frame("a", sequence, tracks=anchors),
                frame("b", sequence, tracks=[track(10, x=2.8), track(11, x=3.59)]),
            ],
            calibration(),
        )
    assert _local(state, "b", 11)["global_id"] == identity
    assert _local(state, "b", 10)["global_id"] is None


@pytest.mark.parametrize("ambiguity_margin,ambiguous", [(0.05, False), (0.2, True)])
def test_unselected_compatible_identity_vetoes_switch_without_corroborating(
    ambiguity_margin: float, ambiguous: bool,
) -> None:
    """Compatible geometry may protect an ID without proving its latest tail."""
    engine = AssociationEngine({"ambiguity_margin_m": ambiguity_margin, "position_noise_m": 0.3})

    def person(identity: int, x: float) -> dict:
        return track(identity, x=x, embedding=[1, 0], embedding_model="model")

    state = {}
    for sequence in range(10):
        state, _, _ = engine.process(
            state,
            [
                frame("a", sequence, tracks=[person(1, 2), person(2, 2.4)]),
                frame("b", sequence, tracks=[person(10, 2), person(20, 2.4)]),
            ],
            calibration(),
        )
    before = _local(state, "a", 1)
    assert before["global_id"] == _local(state, "b", 10)["global_id"]
    assert before["global_id"] != _local(state, "b", 20)["global_id"]
    # Let the previous same-camera owner of the alternative identity go stale.
    # It must not be the ownership veto that protects the existing interval.
    state, _, _ = engine.process(
        state, [frame("b", 12, tracks=[person(10, 2), person(20, 2.4)])], calibration()
    )
    state, updates, metrics = engine.process(
        state, [frame("a", 12, tracks=[person(1, 2.4), person(3, 2.3)])], calibration()
    )
    assert metrics["joint_matched_pairs"] == (0 if ambiguous else 2)
    assert metrics["joint_ambiguous_pairs"] == (2 if ambiguous else 0)
    after = _local(state, "a", 1)
    for name in ("global_id", "corroborated_at", "corroborated_timestamp_s"):
        assert after[name] == before[name]
    assert not after["identity_suspended"]
    assert all(item["ended_timestamp_s"] is None for item in updates)


@pytest.mark.parametrize("unusable", ["empty", "wrong_resolution", "outside_region"])
def test_latest_reference_frame_without_usable_boxes_invalidates_previous_boxes(unusable: str) -> None:
    """A consumed empty or unusable frame does not replay its previous boxes."""
    engine = _engine()
    state, _ = seed(engine)
    current = frame("a", 6, tracks=[])
    if unusable == "wrong_resolution":
        current = frame("a", 6, width=999)
    elif unusable == "outside_region":
        current = frame("a", 6, tracks=[track(x=20)])
    state, _, _ = engine.process(state, [current, frame("b", 6, tracks=[track(10)])], calibration())
    target = _local(state, "b", 10)
    assert target["global_id"] is None
    assert target["candidate_count"] == 0


def test_new_reference_session_excludes_recent_old_session_boxes() -> None:
    """A restarted camera has exactly one current frame for overlap matching."""
    engine = _engine()
    state, _ = seed(engine)
    state, _, _ = engine.process(
        state,
        [
            frame("a", 0, time=1.2, session_id="new-session", generation=2, tracks=[track(2, x=4)]),
            frame("b", 6, tracks=[track(10, x=2)]),
        ],
        calibration(),
    )
    target = _local(state, "b", 10)
    assert target["global_id"] is None
    assert target["candidate_count"] == 0


def test_superseded_incoming_session_cannot_accumulate_joint_identity_evidence() -> None:
    """Delayed old-session frames cannot relink or invent IDs after a restart."""
    engine = _engine()
    state, published, _ = engine.process(
        {}, [frame("b", sequence) for sequence in range(6)], calibration()
    )
    identity = published[0]["global_id"]
    for sequence in range(6, 13):
        state, _, _ = engine.process(
            state,
            [
                frame("b", sequence),
                frame(
                    "a", sequence, time=sequence * 0.2 + 0.1,
                    session_id="new-session", generation=2, tracks=[track(2, x=4)],
                ),
            ],
            calibration(),
        )
        state, updates, _ = engine.process(state, [frame("a", sequence)], calibration())
        old = _local(state, "a", 1)
        assert old["global_id"] is None
        assert old["candidate_count"] == 0
        assert updates == []
        state = json.loads(json.dumps(state, allow_nan=False))
        engine = _engine()
    assert _local(state, "b", 1)["global_id"] == identity
    assert _local(state, "a", 2)["global_id"] not in (None, identity)


def test_replaying_one_foreign_frame_cannot_confirm_joint_match_after_restart() -> None:
    """Faster camera updates cannot manufacture independent cross-view proof."""
    engine = _engine()
    state, _ = seed(engine)
    state, _, _ = engine.process(state, [frame("b", 6)], calibration())
    assert _local(state, "b", 1)["candidate_count"] == 1
    for sequence in range(7, 11):
        state = json.loads(json.dumps(state, allow_nan=False))
        engine = _engine()
        state, updates, _ = engine.process(
            state, [frame("b", sequence, time=1.2 + (sequence - 6) * 0.05)], calibration()
        )
        assert updates == []
        assert _local(state, "b", 1)["global_id"] is None
        assert _local(state, "b", 1)["candidate_count"] == 1


def test_agreeing_velocity_does_not_count_repeated_fresh_foreign_frame() -> None:
    """Moving-handoff support cannot bypass fresh-both evidence in overlap."""
    engine = AssociationEngine({"confirmation_observations": 10})
    state, _, _ = engine.process(
        {},
        [frame("a", sequence, tracks=[track(1, x=2 + 0.3 * sequence * 0.2)]) for sequence in range(16)],
        calibration(),
    )
    for sequence in range(10):
        timestamp = 3 + sequence * 0.05
        state, updates, _ = engine.process(
            state,
            [frame("b", sequence, time=timestamp, tracks=[track(10, x=2 + 0.3 * timestamp)])],
            calibration(),
        )
        assert updates == []
        assert _local(state, "b", 10)["candidate_count"] == 1
        assert _local(state, "b", 10)["global_id"] is None
        state = json.loads(json.dumps(state, allow_nan=False))
        engine = AssociationEngine({"confirmation_observations": 10})


def test_stationary_reference_outside_pair_time_window_is_not_overlap_evidence() -> None:
    """A stale stationary box supplies neither overlap nor moving-handoff proof."""
    engine = _engine()
    state, _ = seed(engine)
    state, updates, _ = engine.process(state, [frame("b", 8)], calibration())
    assert updates == []
    assert _local(state, "b", 1)["candidate_count"] == 0


def test_equal_cost_joint_assignments_remain_unresolved() -> None:
    """A deterministic optimizer tie does not establish a physical identity."""
    engine = _engine()
    anchors = [track(1, x=2), track(2, x=2.4)]
    state, _ = seed(engine, tracks=anchors)
    for sequence in range(6, 15):
        state, updates, _ = engine.process(
            state,
            [
                frame("a", sequence, tracks=anchors),
                frame("b", sequence, tracks=[track(10, x=2.2), track(11, x=2.2)]),
            ],
            calibration(),
        )
        assert all(item["camera_id"] == "a" for item in updates)
    assert _local(state, "b", 10)["global_id"] is None
    assert _local(state, "b", 11)["global_id"] is None


def test_oversized_camera_pair_abstains_instead_of_falling_back_to_greedy_ids() -> None:
    """Dense-frame resource bounds must survive through identity publication."""
    engine = AssociationEngine({"new_identity_delay_s": 0.0})
    state = {}
    for sequence in range(3):
        state, updates, metrics = engine.process(
            state,
            [
                frame("a", sequence, tracks=[track(identity) for identity in range(257)]),
                frame("b", sequence, tracks=[track(identity) for identity in range(257)]),
            ],
            calibration(),
        )
        assert updates == []
        assert metrics["joint_oversized_components"] >= 1
    assert all(local["global_id"] is None for local in state["locals"].values())


def test_dense_component_abstains_before_pairwise_motion_work(monkeypatch: pytest.MonkeyPatch) -> None:
    """A crowd below the matrix budget still bounds costly motion comparisons."""
    engine = AssociationEngine()
    boxes = [track(identity) for identity in range(33)]
    state, _, _ = engine.process({}, [frame("a", 0, tracks=boxes)], calibration())
    comparisons = []

    def compare(*args: object) -> None:
        comparisons.append(args)

    monkeypatch.setattr(engine, "_motion_comparison", compare)
    state, updates, metrics = engine.process(state, [frame("b", 0, tracks=boxes)], calibration())
    assert comparisons == []
    assert metrics["joint_oversized_components"] == 1
    assert updates == []
    assert all(local["global_id"] is None for local in state["locals"].values())


def test_conflicting_joint_proposals_from_two_foreign_cameras_do_not_choose_one() -> None:
    """Pairwise matches cannot silently choose between two published people."""
    engine = _engine()
    group = three_camera_calibration()
    state = {}
    for sequence in range(6):
        state, _, _ = engine.process(
            state,
            [frame("a", sequence, tracks=[track(1, x=2)]), frame("c", sequence, tracks=[track(20, x=3.1)])],
            group,
        )
    assert _local(state, "a", 1)["global_id"] != _local(state, "c", 20)["global_id"]
    for sequence in range(6, 15):
        state, updates, _ = engine.process(
            state,
            [
                frame("a", sequence, tracks=[track(1, x=2)]),
                frame("b", sequence, tracks=[track(10, x=2.6)]),
                frame("c", sequence, tracks=[track(20, x=3.1)]),
            ],
            group,
        )
        assert all(item["camera_id"] != "b" for item in updates)
    assert _local(state, "b", 10)["global_id"] is None
