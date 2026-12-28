"""Ground truth checks for conservative, restartable overlapping-camera IDs."""

from __future__ import annotations

import copy
import json

import numpy as np
import pytest
from boxmot_platform.association.engine import DEFAULTS, AssociationEngine
from boxmot_platform.calibration.geometry import project_ground_point, project_world_motion
from boxmot_platform.engine.config.association import AssociationConfig


def calibration(*, version: str = "v1", epoch: int = 1) -> dict:
    """Two co-located camera floor maps with a known centimetre pixel scale."""
    cameras = [
        {
            "camera_id": name,
            "capture": {"width": 1000, "height": 1000},
            "region": [[0, 0], [999, 0], [999, 999], [0, 999]],
            "lens": None,
        }
        for name in ("a", "b")
    ]
    reports = [
        {"camera_id": name, "accepted": True, "image_to_ground": [[0.01, 0, 0], [0, 0.01, 0], [0, 0, 1]]}
        for name in ("a", "b")
    ]
    return {
        "group_id": "floor",
        "version_id": version,
        "epoch": epoch,
        "document": {"cameras": cameras},
        "report": {"accepted": True, "cameras": reports},
    }


def track(identity: int = 1, x: float = 2, y: float = 5, **kwargs) -> dict:
    """Create a person box whose bottom centre has a known world position."""
    return {
        "track_id": identity,
        "class_id": 0,
        "confidence": 0.9,
        "geometry": [x * 100 - 10, y * 100 - 50, x * 100 + 10, y * 100],
        "geometry_mode": "aabb",
        **kwargs,
    }


def frame(camera: str = "a", sequence: int = 0, *, time: float | None = None, tracks=None, **kwargs) -> dict:
    """Build a strictly increasing decoder-receipt observation."""
    relative = sequence * 0.2 if time is None else time
    return {
        "camera_id": camera,
        "session_id": f"session-{camera}",
        "generation": 1,
        "sequence": sequence,
        "observed_at": 1000 + relative,
        "timestamp_s": relative,
        "timing_uncertainty_s": 0.01,
        "clock_source": "decoder_receipt",
        "width": 1000,
        "height": 1000,
        "tracks": [track()] if tracks is None else tracks,
        **kwargs,
    }


def seed(engine: AssociationEngine, *, tracks=None) -> tuple[dict, list[dict]]:
    """Publish one camera's stable identities before a second camera arrives."""
    state, assignments, _ = engine.process({}, [frame(sequence=i, tracks=tracks) for i in range(6)], calibration())
    return state, assignments


def test_two_simultaneous_tracks_share_id_only_after_independent_confirmation():
    engine = AssociationEngine()
    state = {}
    emitted = {}
    for i in range(10):
        state, assignments, _ = engine.process(state, [frame("a", i), frame("b", i)], calibration())
        emitted.update({item["camera_id"]: item for item in assignments})
        if i < 5:
            assert emitted == {}
        if i < 7:
            assert "b" not in emitted
    assert emitted["a"]["global_id"] == emitted["b"]["global_id"]
    assert emitted["b"]["confirmed_timestamp_s"] >= 1.4
    assert emitted["b"]["first_timestamp_s"] == 0
    assert emitted["b"]["last_timestamp_s"] == 1.8


@pytest.mark.parametrize("shared_fit", ["missing", "drifted", "uncertain"])
def test_fresh_overlap_uses_independent_camera_motion_despite_shared_fit_error(shared_fit):
    """A historical fused fit cannot veto fresh agreement between two views."""
    engine = AssociationEngine()
    state, anchors = seed(engine)
    identity = anchors[0]["global_id"]
    for sequence in range(6, 9):
        state, _, _ = engine.process(state, [frame("a", sequence)], calibration())
        if shared_fit == "missing":
            state["world_motion"].pop(identity)
        elif shared_fit == "drifted":
            state["world_motion"][identity]["mean"][0] += 2
        else:
            state["world_motion"][identity]["covariance"] = (np.eye(4) * 1e6).tolist()
        state, updates, _ = engine.process(state, [frame("b", sequence, tracks=[track(10)])], calibration())
        if sequence < 8:
            assert updates == []
    assert len(updates) == 1
    assert updates[0]["camera_id"] == "b"
    assert updates[0]["global_id"] == identity
    assert updates[0]["confirmed_timestamp_s"] == pytest.approx(1.6)


def test_shared_fit_cannot_override_disagreeing_fresh_camera_motion():
    """A tempting fused position is insufficient when the independent view disagrees."""
    engine = AssociationEngine()
    state, anchors = seed(engine, tracks=[track(x=2.6)])
    identity = anchors[0]["global_id"]
    for sequence in range(6, 9):
        state, _, _ = engine.process(state, [frame("a", sequence, tracks=[track(x=2.6)])], calibration())
        state["world_motion"][identity]["mean"][0] = 2
        state["world_motion"][identity]["mean"][2:] = [0, 0]
        state["world_motion"][identity]["covariance"] = (np.eye(4) * 1e-4).tolist()
        state, updates, _ = engine.process(state, [frame("b", sequence, tracks=[track(10, x=2)])], calibration())
        assert updates == []
    target = next(local for local in state["locals"].values() if local["camera_id"] == "b")
    assert target["global_id"] is None
    assert target["candidate_count"] == 0


def test_duplicates_and_reusing_one_reference_do_not_accumulate_confirmation():
    engine = AssociationEngine()
    state, anchors = seed(engine)
    state, assignments, _ = engine.process(state, [frame("b", 5)], calibration())
    assert assignments == []
    state, _, metrics = engine.process(state, [frame("b", 5), frame("b", 6)], calibration())
    assert metrics["duplicate_or_reordered_frames"] == 1
    pending = next(local for local in state["locals"].values() if local["camera_id"] == "b")
    assert pending["candidate_count"] == 1
    for i in (7, 8):
        state, assignments, _ = engine.process(state, [frame("a", i), frame("b", i)], calibration())
    assert len(assignments) == 2
    assert {item["global_id"] for item in assignments} == {anchors[0]["global_id"]}


def test_ambiguous_crossing_remains_pending_until_positions_separate():
    engine = AssociationEngine()
    state, anchors = seed(engine, tracks=[track(1, 2), track(2, 2.4)])
    for i in range(6, 12):
        state, assignments, metrics = engine.process(
            state,
            [
                frame("a", i, tracks=[track(1, 2), track(2, 2.4)]),
                frame("b", i, tracks=[track(10, 2.2)]),
            ],
            calibration(),
        )
        assert metrics["ambiguous_tracks"] == 1
        assert all(item["camera_id"] == "a" for item in assignments)
    for i in range(12, 16):
        state, assignments, _ = engine.process(
            state,
            [
                frame("a", i, tracks=[track(1, 2), track(2, 3.5)]),
                frame("b", i, tracks=[track(10, 2)]),
            ],
            calibration(),
        )
    result = next(item for item in assignments if item["camera_id"] == "b")
    assert result["global_id"] == next(item["global_id"] for item in anchors if item["track_id"] == 1)


def test_same_camera_overlapping_tracks_cannot_share_one_global_id():
    engine = AssociationEngine()
    state, _ = seed(engine)
    emitted = {}
    for i in range(6, 15):
        state, assignments, _ = engine.process(
            state,
            [
                frame("a", i),
                frame("b", i, tracks=[track(10, 2), track(11, 2.1)]),
            ],
            calibration(),
        )
        emitted.update({(item["camera_id"], item["track_id"]): item["global_id"] for item in assignments})
    # Neither competing box has enough evidence to claim the foreign ID.
    assert set(emitted) == {("a", 1)}
    for i in range(15, 30):
        state, assignments, _ = engine.process(
            state,
            [
                frame("a", i),
                frame("b", i, tracks=[track(10, 2), track(11, min(5, 2.1 + (i - 14) * 0.3))]),
            ],
            calibration(),
        )
        emitted.update({(item["camera_id"], item["track_id"]): item["global_id"] for item in assignments})
    assert emitted[("a", 1)] == emitted[("b", 10)]
    assert emitted[("b", 10)] != emitted[("b", 11)]


def test_returning_old_local_cannot_overlap_a_published_same_camera_handoff():
    engine = AssociationEngine()
    state, _ = seed(engine)
    for i in range(6, 9):
        state, _, _ = engine.process(state, [frame("a", i), frame("b", i)], calibration())
    for i in range(9, 12):
        state, _, _ = engine.process(state, [frame("b", i)], calibration())
    for i in range(12, 15):
        state, assignments, _ = engine.process(state, [frame("b", i), frame("a", i, tracks=[track(2)])], calibration())
    assert len({item["global_id"] for item in assignments}) == 1
    state, assignments, metrics = engine.process(
        state, [frame("b", 15), frame("a", 15, tracks=[track(1), track(2)])], calibration()
    )
    assert metrics["identity_conflict_tracks"] == 1
    assert [(item["camera_id"], item["track_id"]) for item in assignments] == [("a", 2), ("b", 1)]


def test_published_distinct_ids_are_never_merged_when_paths_converge():
    engine = AssociationEngine()
    state, emitted, _ = engine.process(
        {}, [item for i in range(6) for item in (frame("a", i), frame("b", i, tracks=[track(1, 8)]))], calibration()
    )
    original = {item["camera_id"]: item["global_id"] for item in emitted}
    assert original["a"] != original["b"]
    for i in range(6, 22):
        state, assignments, _ = engine.process(
            state, [frame("a", i), frame("b", i, tracks=[track(1, max(2, 8 - 0.4 * (i - 5)))])], calibration()
        )
        assert {item["camera_id"]: item["global_id"] for item in assignments} == original


def test_bad_timing_resolution_and_unsupported_tracks_are_explicitly_counted():
    engine = AssociationEngine()
    state, assignments, metrics = engine.process(
        {},
        [
            frame("a", 0, timing_uncertainty_s=0.3),
            frame("a", 1, width=640),
            frame("a", 2, tracks=[track(class_id=2), track(2, geometry_mode="obb")]),
            frame("a", 3, clock_source="camera_exposure"),
        ],
        calibration(),
    )
    assert assignments == []
    assert metrics["uncertain_frames"] == 1
    assert metrics["resolution_mismatch_frames"] == 1
    assert metrics["unsupported_tracks"] == 2
    assert metrics["invalid_frames"] == 1
    state, _, metrics = engine.process(state, [frame("b", 0, time=0.01)], calibration())
    # A small permitted reorder is valid; observations beyond the time window
    # are dropped instead of moving the engine's clock backwards.
    state, _, _ = engine.process(state, [frame("a", 20)], calibration())
    _, assignments, metrics = engine.process(state, [frame("b", 1)], calibration())
    assert assignments == []
    assert metrics["late_frames"] == 1


def test_motion_appearance_and_model_identity_gate_matches():
    engine = AssociationEngine()
    state, _ = seed(engine, tracks=[track(embedding=[1, 0], embedding_model="model-v1")])
    state, _, metrics = engine.process(
        state, [frame("b", 6, tracks=[track(embedding=[0, 1], embedding_model="model-v1")])], calibration()
    )
    assert metrics["appearance_rejected_candidates"] == 1
    state, _, metrics = engine.process(
        state, [frame("b", 7, tracks=[track(embedding=[1, 0], embedding_model="model-v2")])], calibration()
    )
    assert metrics["incompatible_embeddings"] == 1
    _, assignments, metrics = engine.process(state, [frame("a", 8, tracks=[track(x=9)])], calibration())
    assert assignments == []
    assert metrics["motion_rejected_tracks"] == 1


def test_compatible_appearance_resolves_geometrically_ambiguous_candidates():
    engine = AssociationEngine()
    anchors = [
        track(1, 2, embedding=[1, 0], embedding_model="v1"),
        track(2, 2.4, embedding=[0, 1], embedding_model="v1"),
    ]
    state, original = seed(engine, tracks=anchors)
    for i in range(6, 9):
        state, assignments, _ = engine.process(
            state,
            [
                frame("a", i, tracks=anchors),
                frame("b", i, tracks=[track(10, 2.2, embedding=[1, 0], embedding_model="v1")]),
            ],
            calibration(),
        )
    result = next(item for item in assignments if item["camera_id"] == "b")
    assert result["global_id"] == next(item["global_id"] for item in original if item["track_id"] == 1)


def appearance_frames(sequence: int, *, target: dict | None = None, occupied: bool = False) -> list[dict]:
    """Keep two nearby people separable by current appearance in both views."""
    anchors = [
        track(1, 2, embedding=[1, 0], embedding_model="v1"),
        track(2, 2.4, embedding=[0, 1], embedding_model="v1"),
    ]
    targets = [track(10, 2, embedding=[1, 0], embedding_model="v1") if target is None else target]
    if occupied:
        targets.append(track(20, 2.4, embedding=[0, 1], embedding_model="v1"))
    return [frame("a", sequence, tracks=anchors), frame("b", sequence, tracks=targets)]


@pytest.mark.parametrize(
    ("descriptor", "corroborated"),
    [
        ({"embedding": [1, 0], "embedding_model": "v1"}, True),
        ({}, False),
        ({"embedding": [1, 0], "embedding_model": "v2"}, False),
        ({"embedding": [1, 0, 0], "embedding_model": "v1"}, False),
    ],
)
def test_current_appearance_corroboration_requires_comparable_descriptors(descriptor, corroborated):
    engine = AssociationEngine()
    state, _, _ = engine.process(
        {}, [item for i in range(10) for item in appearance_frames(i)], calibration()
    )
    original = next(local for local in state["locals"].values() if local["camera_id"] == "b")
    state, updates, metrics = engine.process(
        state, appearance_frames(10, target=track(10, 2.2, **descriptor)), calibration()
    )
    target = next(local for local in state["locals"].values() if local["camera_id"] == "b")
    assert target["global_id"] == original["global_id"]
    assert not metrics.get("identity_suspended_tracks")
    assert all(item["ended_timestamp_s"] is None for item in updates)
    assert target["corroborated_timestamp_s"] == (2 if corroborated else original["corroborated_timestamp_s"])
    assert target["embedding"] == descriptor.get("embedding")
    assert target["embedding_model"] == descriptor.get("embedding_model")


def test_appearance_switch_at_crossing_quarantines_then_rebinds_after_repeated_confirmation():
    engine = AssociationEngine()
    state, original, _ = engine.process(
        {}, [item for i in range(10) for item in appearance_frames(i)], calibration()
    )
    anchors = {item["track_id"]: item["global_id"] for item in original if item["camera_id"] == "a"}
    changed = track(10, 2.2, embedding=[0, 1], embedding_model="v1")
    state, updates, metrics = engine.process(state, appearance_frames(10, target=changed), calibration())
    closed = next(item for item in updates if item["camera_id"] == "b")
    assert closed["global_id"] == anchors[1]
    assert closed["last_timestamp_s"] == 1.8
    assert closed["ended_timestamp_s"] == 2
    assert metrics["identity_suspended_tracks"] == 1
    assert next(local for local in state["locals"].values() if local["camera_id"] == "b")["global_id"] is None
    snapshot = json.loads(json.dumps(state))
    observations = [item for i in range(11, 17) for item in appearance_frames(i, target=changed)]
    resumed = engine.process(snapshot, observations, calibration())
    assert resumed == engine.process(state, observations, calibration())
    _, updates, metrics = resumed
    reopened = next(item for item in updates if item["camera_id"] == "b")
    assert reopened["global_id"] == anchors[2]
    assert reopened["confirmed_timestamp_s"] >= 3
    assert reopened["ended_timestamp_s"] is None
    assert metrics["identity_rebound_tracks"] == 1
    assert {item["track_id"]: item["global_id"] for item in updates if item["camera_id"] == "a"} == anchors


def test_single_bad_descriptor_cannot_rebind_and_original_identity_can_recover():
    engine = AssociationEngine()
    state, original, _ = engine.process(
        {}, [item for i in range(10) for item in appearance_frames(i)], calibration()
    )
    identity = next(item["global_id"] for item in original if item["camera_id"] == "b")
    state, _, _ = engine.process(
        state, appearance_frames(10, target=track(10, 2.2, embedding=[0, 1], embedding_model="v1")), calibration()
    )
    state, updates, _ = engine.process(
        state, [item for i in range(11, 17) for item in appearance_frames(i)], calibration()
    )
    reopened = next(item for item in updates if item["camera_id"] == "b")
    assert reopened["global_id"] == identity
    assert reopened["confirmed_timestamp_s"] >= 3


@pytest.mark.parametrize("alternative_descriptor", [{}, {"embedding": [0, 1], "embedding_model": "v2"}])
def test_missing_or_incompatible_alternative_cannot_prove_appearance_switch(alternative_descriptor):
    engine = AssociationEngine()
    state, _, _ = engine.process(
        {}, [item for i in range(10) for item in appearance_frames(i)], calibration()
    )
    observations = appearance_frames(10, target=track(10, 2.2, embedding=[0, 1], embedding_model="v1"))
    observations[0]["tracks"][1] = track(2, 2.4, **alternative_descriptor)
    _, updates, metrics = engine.process(state, observations, calibration())
    assert not metrics.get("identity_suspended_tracks")
    assert all(item["ended_timestamp_s"] is None for item in updates)


def test_current_appearance_does_not_override_same_camera_occupancy():
    engine = AssociationEngine()
    state, _, _ = engine.process(
        {}, [item for i in range(10) for item in appearance_frames(i, occupied=True)], calibration()
    )
    _, updates, metrics = engine.process(
        state,
        appearance_frames(10, target=track(10, 2.2, embedding=[0, 1], embedding_model="v1"), occupied=True),
        calibration(),
    )
    assert not metrics.get("identity_suspended_tracks")
    assert len({item["global_id"] for item in updates if item["camera_id"] == "b"}) == 2


def test_zero_timing_uncertainty_and_publication_delay_are_supported():
    engine = AssociationEngine({"max_timing_uncertainty_s": 0, "new_identity_delay_s": 0})
    _, assignments, _ = engine.process({}, [frame(sequence=i, timing_uncertainty_s=0) for i in range(3)], calibration())
    assert len(assignments) == 1


def test_json_restart_is_identical_and_inputs_are_immutable():
    engine = AssociationEngine()
    state, _ = seed(engine)
    before = copy.deepcopy(state)
    observations = [item for i in range(6, 10) for item in (frame("a", i), frame("b", i))]
    uninterrupted = engine.process(state, observations, calibration())
    restarted = AssociationEngine().process(json.loads(json.dumps(state)), observations, calibration())
    assert uninterrupted == restarted
    assert state == before
    json.dumps(uninterrupted, allow_nan=False)


@pytest.mark.parametrize(("version", "epoch"), [("v2", 2), ("v1", 2)])
def test_calibration_activation_epoch_never_resurrects_previous_ids(version, epoch):
    engine = AssociationEngine()
    state, old = seed(engine)
    state, assignments, metrics = engine.process(
        state, [frame(sequence=i) for i in range(6, 12)], calibration(version=version, epoch=epoch)
    )
    assert metrics["state_resets"] == 1
    assert assignments[0]["global_id"] != old[0]["global_id"]
    assert assignments[0]["first_timestamp_s"] == pytest.approx(1.2)
    assert state["calibration_epoch"] == epoch


def test_ttl_and_capacity_bound_state_and_durable_assignment_restores_identity():
    engine = AssociationEngine({"max_tracks": 2, "local_ttl_s": 2})
    state, old = seed(engine)
    state, _, metrics = engine.process(state, [frame("a", 6, tracks=[track(1), track(2), track(3)])], calibration())
    assert len(state["locals"]) == 2
    assert metrics["capacity_dropped_tracks"] == 1
    state, _, metrics = engine.process(state, [frame("a", 20, tracks=[])], calibration())
    assert state["locals"] == {}
    assert metrics["expired_locals"] == 2
    restored_calibration = {**calibration(), "prior_assignments": old}
    state, assignments, _ = engine.process(state, [frame("a", 21)], restored_calibration)
    assert assignments[0]["global_id"] == old[0]["global_id"]
    assert assignments[0]["confirmed_at"] == old[0]["confirmed_at"]
    assert assignments[0]["first_timestamp_s"] == old[0]["first_timestamp_s"]
    for i in range(22, 30):
        state, _, _ = engine.process(state, [frame("a", i, tracks=[], session_id=f"reconnect-{i}")], calibration())
    assert len(state["streams"]) <= 4


def test_projection_applies_original_pixel_roi_lens_and_resolution_contract():
    value = calibration()
    camera, report = value["document"]["cameras"][0], value["report"]["cameras"][0]
    assert project_ground_point(camera, report, [200, 500], width=1000, height=1000) == (2, 5)
    assert project_ground_point(camera, report, [-1, 500], width=1000, height=1000) is None
    camera["region"] = [[100, 100], [800, 100], [800, 800], [100, 800]]
    assert project_ground_point(camera, report, [50, 500], width=1000, height=1000) is None
    with pytest.raises(ValueError, match="dimensions"):
        project_ground_point(camera, report, [200, 500], width=500, height=500)
    camera["lens"] = {
        "camera_matrix": [[500, 0, 500], [0, 500, 500], [0, 0, 1]],
        "distortion": [0.1, 0, 0, 0, 0],
        "width": 1000,
        "height": 1000,
    }
    # A known normalized point x=.4, y=0 distorts to .4*(1+.1*.4**2).
    distorted_x = 500 + 500 * 0.4 * (1 + 0.1 * 0.4**2)
    assert project_ground_point(camera, report, [distorted_x, 500], width=1000, height=1000) == pytest.approx((7, 5))


def test_batch_projection_preserves_valid_peers_when_one_box_is_bad_or_outside():
    engine = AssociationEngine()
    _, assignments, metrics = engine.process(
        {},
        [
            frame(
                sequence=i,
                tracks=[
                    track(1, x=-0.1),
                    track(2),
                    track(3, geometry=[float("nan"), 1, 2, 3]),
                ],
            )
            for i in range(6)
        ],
        calibration(),
    )
    assert [item["track_id"] for item in assignments] == [2]
    assert metrics["outside_region_tracks"] == 6
    assert metrics["invalid_tracks"] == 6


@pytest.mark.parametrize(
    "config",
    [
        {"max_tracks": True},
        {"confirmation_observations": 1},
        {"max_tracks": 0},
        {"max_distance_m": float("nan")},
        {"local_ttl_s": 0.5},
        {"max_handoff_s": 0},
        {"position_noise_m": 2},
        {"acceleration_noise_m_s2": float("inf")},
        {"max_position_std_m": 0.01},
        {"handoff_min_speed_m_s": 4},
        {"mahalanobis_limit": True},
        {"unknown": 1},
    ],
)
def test_invalid_config_rejected(config):
    with pytest.raises(ValueError):
        AssociationEngine(config)


def test_moving_handoff_keeps_shared_world_kf_when_destination_image_direction_reverses():
    engine = AssociationEngine()
    scene = calibration()
    # Camera b looks from the opposite side: world +x is image -x at twice
    # camera a's scale. Reusing the source image velocity would point backwards.
    scene["report"]["cameras"][1]["image_to_ground"] = [[-0.005, 0, 5], [0, 0.01, 0], [0, 0, 1]]
    state, anchors, _ = engine.process({}, [frame("a", i, tracks=[track(x=1 + 0.12 * i)]) for i in range(11)], scene)
    identity = anchors[0]["global_id"]
    source_motion = copy.deepcopy(state["world_motion"][identity])
    emitted = []
    for i, time in enumerate((2.6, 2.8, 3.0, 3.2, 3.4)):
        world_x = 1 + 0.6 * time
        destination_x = (5 - world_x) * 2
        state, updates, _ = engine.process(
            state,
            [frame("a", 20 + i, time=time, tracks=[]), frame("b", i, time=time, tracks=[track(40, destination_x)])],
            scene,
        )
        emitted.extend(updates)
        if i < 3:
            assert updates == []
    assert {item["global_id"] for item in emitted} == {identity}
    motion = state["world_motion"][identity]
    assert motion["observations"] > source_motion["observations"]
    assert motion["first_observed_at"] == source_motion["first_observed_at"]
    assert motion["mean"] == pytest.approx([3.04, 5, 0.6, 0], abs=0.04)
    projected = project_world_motion(
        scene["document"]["cameras"][1],
        scene["report"]["cameras"][1],
        motion["mean"],
        motion["covariance"],
        width=1000,
        height=1000,
    )
    assert projected["mean"][2] == pytest.approx(-120, abs=5)


def test_stationary_stale_source_cannot_confirm_from_repeated_target_frames():
    engine = AssociationEngine()
    state, anchors = seed(engine)
    original = anchors[0]["global_id"]
    emitted = []
    for i in range(6, 17):
        state, updates, _ = engine.process(state, [frame("b", i)], calibration())
        emitted.extend(updates)
    assert all(item["global_id"] != original for item in emitted)


def test_moving_handoff_is_bounded_by_prediction_horizon():
    engine = AssociationEngine({"max_handoff_s": 0.6})
    state, anchors, _ = engine.process(
        {}, [frame("a", i, tracks=[track(x=1 + 0.12 * i)]) for i in range(11)], calibration()
    )
    updates = []
    for i in range(20, 27):
        state, emitted, _ = engine.process(state, [frame("b", i, tracks=[track(x=1 + 0.12 * i)])], calibration())
        updates.extend(emitted)
    assert updates
    assert all(item["global_id"] != anchors[0]["global_id"] for item in updates)


def test_reordered_confirmed_camera_does_not_move_world_filter_backwards():
    engine = AssociationEngine()
    state = {}
    for i in range(10):
        state, _, _ = engine.process(state, [frame("a", i), frame("b", i)], calibration())
    state, _, _ = engine.process(state, [frame("a", 10, time=2)], calibration())
    motion = copy.deepcopy(state["world_motion"])
    state, assignments, metrics = engine.process(state, [frame("b", 10, time=1.9)], calibration())
    assert metrics["reordered_world_observations"] == 1
    assert state["world_motion"] == motion
    assert assignments[0]["camera_id"] == "b"


@pytest.mark.parametrize("speed", [0, 0.3])
@pytest.mark.parametrize("batched", [False, True])
def test_small_cross_camera_reorder_links_identically_across_queue_batches(speed, batched):
    engine = AssociationEngine()

    def observation(camera: str, sequence: int, timestamp: float) -> dict:
        return frame(camera, sequence, time=timestamp, tracks=[track(x=2 + speed * timestamp)])

    state, emitted, _ = engine.process(
        {}, [observation("a", i, i * 0.2) for i in range(6)], calibration()
    )
    identity = emitted[0]["global_id"]
    for i in range(6, 16):
        pair = [observation("a", i, i * 0.2), observation("b", i, i * 0.2 - 0.05)]
        for chunk in ([pair] if batched else [[pair[0]], [pair[1]]]):
            state, updates, metrics = engine.process(state, chunk, calibration())
            emitted.extend(updates)
            assert metrics.get("new_global_tracks", 0) == 0
        assert state["world_motion"][identity]["observed_at"] == pytest.approx(1000 + i * 0.2)
    assert {item["camera_id"] for item in emitted} == {"a", "b"}
    assert {item["global_id"] for item in emitted} == {identity}


def test_comparison_includes_newer_shared_world_observation_from_third_camera():
    engine = AssociationEngine()
    group = calibration()
    group["document"]["cameras"].append({**copy.deepcopy(group["document"]["cameras"][0]), "camera_id": "c"})
    group["report"]["cameras"].append({**copy.deepcopy(group["report"]["cameras"][0]), "camera_id": "c"})
    state = {}
    for i in range(10):
        state, _, _ = engine.process(state, [frame("a", i), frame("b", i)], group)
    identity = next(iter(state["world_motion"]))
    emitted = []
    for i in range(10, 20):
        for camera, offset in (("a", 0), ("b", 0.1), ("c", 0.05)):
            state, updates, metrics = engine.process(state, [frame(camera, i, time=i * 0.2 + offset)], group)
            emitted.extend(updates)
            assert metrics.get("new_global_tracks", 0) == 0
        assert state["world_motion"][identity]["observed_at"] == pytest.approx(1000 + i * 0.2 + 0.1)
    assert {item["camera_id"] for item in emitted} == {"a", "b", "c"}
    assert {item["global_id"] for item in emitted} == {identity}


def test_reordered_target_still_requires_fresh_independent_confirmation():
    engine = AssociationEngine()
    state, _ = seed(engine)
    for i, timestamp in enumerate((0.7, 0.8, 0.9)):
        state, updates, _ = engine.process(state, [frame("b", i, time=timestamp)], calibration())
        assert updates == []
    target = next(local for local in state["locals"].values() if local["camera_id"] == "b")
    assert target["candidate_count"] == 1


def test_reordered_target_keeps_ambiguity_and_lateness_gates():
    engine = AssociationEngine()
    state, _ = seed(engine, tracks=[track(1, 2), track(2, 2.4)])
    for i in range(6, 15):
        state, _, _ = engine.process(state, [frame("a", i, tracks=[track(1, 2), track(2, 2.4)])], calibration())
        state, updates, metrics = engine.process(
            state, [frame("b", i, time=i * 0.2 - 0.05, tracks=[track(10, 2.2)])], calibration()
        )
        assert updates == []
        assert metrics["ambiguous_tracks"] == 1
    _, updates, metrics = engine.process(state, [frame("b", 15, time=2.2)], calibration())
    assert updates == []
    assert metrics["late_frames"] == 1


def crossing_frames(sequence: int, *, switched: bool = True) -> list[dict]:
    """Two people cross; camera b may incorrectly retain its local ID."""
    elapsed = sequence * 0.2
    first, second = 2 + elapsed, 6 - elapsed
    target = second if switched and elapsed > 2 else first
    return [
        frame("a", sequence, tracks=[track(1, first), track(2, second)]),
        frame("b", sequence, tracks=[track(10, target)]),
    ]


def pair_crossing_frames(sequence: int, *, switched_camera: str | None = "b") -> list[dict]:
    """Both cameras observe two people; one may swap both locals at the crossing."""
    first, second = 2 + sequence * 0.2, 6 - sequence * 0.2
    result = []
    for camera, identities in (("a", (1, 2)), ("b", (10, 20))):
        left, right = (second, first) if camera == switched_camera and sequence > 10 else (first, second)
        result.append(frame(camera, sequence, tracks=[track(identities[0], left), track(identities[1], right)]))
    return result


@pytest.mark.parametrize("switched_camera", ["a", "b"])
@pytest.mark.parametrize("reverse_tracks", [False, True])
@pytest.mark.parametrize("separate_reversed_batches", [False, True])
def test_reciprocal_local_switches_close_together_and_recover_without_changing_reliable_view(
    switched_camera, reverse_tracks, separate_reversed_batches
):
    engine, state, original, closures, reopenings = AssociationEngine(), {}, {}, [], []
    for sequence in range(25):
        observations = pair_crossing_frames(sequence, switched_camera=switched_camera)
        if reverse_tracks:
            for observation in observations:
                observation["tracks"].reverse()
        batches = (
            [[observation] for observation in reversed(observations)] if separate_reversed_batches else [observations]
        )
        for batch in batches:
            state, updates, metrics = engine.process(state, batch, calibration())
            if sequence == 9:
                original.update({(item["camera_id"], item["track_id"]): item["global_id"] for item in updates})
            closed = [item for item in updates if item["ended_timestamp_s"] is not None]
            if closed:
                assert len(closed) == metrics["identity_suspended_tracks"] == 2
                assert {item["camera_id"] for item in closed} == {switched_camera}
                assert len({item["ended_timestamp_s"] for item in closed}) == 1
                assert all(item["last_timestamp_s"] < item["ended_timestamp_s"] for item in closed)
                assert all(
                    local["global_id"] is None
                    for local in state["locals"].values()
                    if local["camera_id"] == switched_camera
                )
                closures.extend(closed)
            if closures:
                reopenings.extend(
                    item for item in updates
                    if item["camera_id"] == switched_camera and item["ended_timestamp_s"] is None
                )
        # JSON restart must retain both quarantines and independent confirmation.
        state = json.loads(json.dumps(state))
    assert len(closures) == 2
    current = {(item["camera_id"], item["track_id"]): item["global_id"] for item in state["locals"].values()}
    assert current["a", 1] == current["b", 20]
    assert current["a", 2] == current["b", 10]
    assert current["a", 1] != current["a", 2]
    assert all(current[key] == identity for key, identity in original.items() if key[0] != switched_camera)
    assert reopenings
    assert min(item["confirmed_timestamp_s"] for item in reopenings) >= (
        closures[0]["ended_timestamp_s"] + engine.config["new_identity_delay_s"] - 1e-8
    )


def test_two_correctly_tracked_people_cross_without_closing_either_view():
    engine, state, original = AssociationEngine(), {}, {}
    for sequence in range(25):
        observations = pair_crossing_frames(sequence, switched_camera=None)
        for target in observations[1]["tracks"]:
            target["geometry"][0] += 3 * (-1) ** sequence
            target["geometry"][2] += 3 * (-1) ** sequence
        state, updates, metrics = engine.process(state, observations, calibration())
        assert not metrics.get("identity_suspended_tracks")
        for item in updates:
            key = item["camera_id"], item["track_id"]
            assert item["global_id"] == original.setdefault(key, item["global_id"])
    assert len(set(original.values())) == 2


@pytest.mark.parametrize("invalid_motion", ["missing", "uncertain"])
def test_reciprocal_disagreement_requires_supported_world_motion(invalid_motion):
    engine = AssociationEngine()
    state, _, _ = engine.process(
        {}, [item for sequence in range(12) for item in pair_crossing_frames(sequence)], calibration()
    )
    first, second = pair_crossing_frames(12)
    state, _, _ = engine.process(state, [first], calibration())
    if invalid_motion == "missing":
        state["world_motion"].clear()
    else:
        for motion in state["world_motion"].values():
            motion["covariance"] = (np.eye(4) * 1e6).tolist()
    before = copy.deepcopy(state)
    _, updates, metrics = engine.process(state, [second], calibration())
    assert state == before
    assert not metrics.get("identity_suspended_tracks")
    assert all(item["ended_timestamp_s"] is None for item in updates)


def test_transient_pair_switch_cannot_rebind_and_both_original_identities_can_recover():
    engine = AssociationEngine()
    state, original, _ = engine.process(
        {}, [item for sequence in range(12) for item in pair_crossing_frames(sequence)], calibration()
    )
    identities = {item["track_id"]: item["global_id"] for item in original if item["camera_id"] == "b"}
    state, updates, metrics = engine.process(state, pair_crossing_frames(12), calibration())
    assert metrics["identity_suspended_tracks"] == 2
    assert all(item["ended_timestamp_s"] is not None for item in updates if item["camera_id"] == "b")
    state, updates, _ = engine.process(
        state,
        [item for sequence in range(13, 25) for item in pair_crossing_frames(sequence, switched_camera=None)],
        calibration(),
    )
    recovered = [item for item in updates if item["camera_id"] == "b"]
    assert {item["track_id"]: item["global_id"] for item in recovered} == identities
    assert all(item["confirmed_timestamp_s"] >= 3.4 - 1e-8 for item in recovered)


def test_local_id_switch_creates_disjoint_intervals_without_merging_people():
    engine = AssociationEngine()
    state, original, _ = engine.process(
        {}, [item for i in range(11) for item in crossing_frames(i)], calibration()
    )
    anchors = {item["track_id"]: item["global_id"] for item in original if item["camera_id"] == "a"}
    assert len(set(anchors.values())) == 2
    state, updates, metrics = engine.process(
        state, [item for i in range(11, 24) for item in crossing_frames(i)], calibration()
    )
    intervals = [item for item in updates if item["camera_id"] == "b"]
    assert len(intervals) == 2  # Both closures and confirmations survive one batch.
    old, new = sorted(intervals, key=lambda item: item["confirmed_timestamp_s"])
    assert old["global_id"] == anchors[1]
    assert new["global_id"] == anchors[2]
    assert old["last_timestamp_s"] < old["ended_timestamp_s"] < new["confirmed_timestamp_s"]
    assert new["ended_timestamp_s"] is None
    assert new["confirmed_timestamp_s"] - old["ended_timestamp_s"] >= engine.config["new_identity_delay_s"] - 1e-8
    assert metrics["identity_suspended_tracks"] == metrics["identity_rebound_tracks"] == 1
    assert set(state["world_motion"]) == set(anchors.values())
    assert {item["track_id"]: item["global_id"] for item in updates if item["camera_id"] == "a"} == anchors


def test_correctly_tracked_crossing_and_small_box_jitter_do_not_close_intervals():
    engine = AssociationEngine()
    state, emitted = {}, []
    for i in range(24):
        observations = crossing_frames(i, switched=False)
        observations[1]["tracks"][0]["geometry"][0] += 5 * (-1) ** i
        observations[1]["tracks"][0]["geometry"][2] += 5 * (-1) ** i
        state, updates, metrics = engine.process(state, observations, calibration())
        emitted.extend(updates)
        assert not metrics.get("identity_suspended_tracks")
    assert all(item["ended_timestamp_s"] is None for item in emitted)
    assert len({item["global_id"] for item in emitted if item["camera_id"] == "b"}) == 1


def test_one_contradictory_box_cannot_reassign_identity_and_original_can_recover():
    engine = AssociationEngine()
    state, emitted = {}, []

    def observations(sequence: int, target: float = 2) -> list[dict]:
        return [
            frame("a", sequence, tracks=[track(1, 2), track(2, 3.2)]),
            frame("b", sequence, tracks=[track(10, target)]),
        ]

    for i in range(10):
        state, updates, _ = engine.process(state, observations(i), calibration())
        emitted.extend(updates)
    original = next(item["global_id"] for item in emitted if item["camera_id"] == "b")
    state, updates, metrics = engine.process(state, observations(10, target=3.2), calibration())
    closed = next(item for item in updates if item["camera_id"] == "b")
    assert closed["global_id"] == original
    assert closed["ended_timestamp_s"] == 2
    assert metrics["identity_suspended_tracks"] == 1
    reopened = []
    for i in range(11, 20):
        state, updates, _ = engine.process(state, observations(i), calibration())
        reopened.extend(item for item in updates if item["camera_id"] == "b")
    assert reopened
    assert {item["global_id"] for item in reopened} == {original}
    assert all(item["ended_timestamp_s"] is None for item in reopened)
    assert reopened[0]["confirmed_timestamp_s"] >= 3


def test_suspended_identity_waits_for_independent_evidence_and_survives_restart():
    engine = AssociationEngine()
    state, updates, _ = engine.process(
        {}, [item for i in range(13) for item in crossing_frames(i)], calibration()
    )
    closed = next(item for item in updates if item["camera_id"] == "b")
    assert closed["ended_timestamp_s"] is not None
    snapshot = json.loads(json.dumps(state))
    for i in range(13, 30):
        state, updates, _ = engine.process(state, [crossing_frames(i)[1]], calibration())
        assert updates == []
    # A worker restart preserves the quarantine and repeated-evidence counter.
    state, updates, metrics = engine.process(
        snapshot, [item for i in range(13, 24) for item in crossing_frames(i)], calibration()
    )
    rebound = next(item for item in updates if item["camera_id"] == "b")
    assert rebound["global_id"] != closed["global_id"]
    assert rebound["ended_timestamp_s"] is None
    assert metrics["identity_rebound_tracks"] == 1


def test_latest_closed_durable_interval_is_not_restored_after_state_eviction():
    engine = AssociationEngine()
    _, assignments, _ = engine.process(
        {}, [item for i in range(13) for item in crossing_frames(i)], calibration()
    )
    group = calibration()
    group["prior_assignments"] = assignments
    state, updates, _ = engine.process({}, crossing_frames(13), group)
    assert all(item["camera_id"] == "a" for item in updates)
    target = next(local for local in state["locals"].values() if local["camera_id"] == "b")
    assert target["global_id"] is None and target["identity_suspended"]
    for i in range(14, 24):
        state, updates, _ = engine.process(state, crossing_frames(i), group)
    target_assignment = next(item for item in updates if item["camera_id"] == "b")
    assert target_assignment["global_id"] == next(
        item["global_id"] for item in updates if item["camera_id"] == "a" and item["track_id"] == 2
    )
    assert target_assignment["confirmed_timestamp_s"] > 2.4


def test_ambiguous_alternative_or_occupied_identity_cannot_rebind_published_local():
    engine = AssociationEngine()
    state = {}
    for i in range(10):
        state, _, _ = engine.process(
            state,
            [frame("a", i, tracks=[track(1, 2), track(2, 4), track(3, 4.3)]), frame("b", i, tracks=[track(10, 2)])],
            calibration(),
        )
    before = next(local["global_id"] for local in state["locals"].values() if local["camera_id"] == "b")
    # The long but permitted interval allows the local box to move plausibly;
    # equally close people in the other camera do not justify a reassignment.
    state, updates, metrics = engine.process(
        state,
        [frame("a", 15, tracks=[track(1, 2), track(2, 4), track(3, 4.3)]), frame("b", 15, tracks=[track(10, 4.15)])],
        calibration(),
    )
    assert not metrics.get("identity_suspended_tracks")
    assert next(item["global_id"] for item in updates if item["camera_id"] == "b") == before
    # A second local already owns the otherwise uniquely matching alternative.
    other = copy.deepcopy(
        next(local for local in state["locals"].values() if local["camera_id"] == "a" and local["track_id"] == 2)
    )
    other.update(camera_id="b", session_id="session-b", track_id=20, position=[4.15, 5])
    state["locals"][json.dumps(["b", "session-b", 1, 20], separators=(",", ":"))] = other
    state, _, metrics = engine.process(
        state,
        [
            frame("a", 16, tracks=[track(1, 2), track(2, 4.15)]),
            frame("b", 16, tracks=[track(10, 4.15), track(20, 4.15)]),
        ],
        calibration(),
    )
    assert not metrics.get("identity_rebound_tracks")
    assert not metrics.get("identity_suspended_tracks")


def test_pruning_bounds_global_motion_state_and_covariance_is_finite():
    engine = AssociationEngine({"local_ttl_s": 2})
    state, _ = seed(engine)
    assert len(state["world_motion"]) == 1
    covariance = np.asarray(next(iter(state["world_motion"].values()))["covariance"])
    assert np.linalg.eigvalsh(covariance).min() > 0
    state, _, _ = engine.process(state, [frame("a", 20, tracks=[])], calibration())
    assert state["world_motion"] == {}


def test_worker_and_engine_share_motion_defaults_and_validation():
    assert AssociationConfig().algorithm == DEFAULTS
    for settings in ({"position_noise_m": 2}, {"handoff_min_speed_m_s": 4}):
        with pytest.raises(ValueError):
            AssociationConfig(algorithm=settings)


def test_ambiguous_moving_handoff_does_not_confirm_or_invent_identity():
    engine = AssociationEngine()
    state, _, _ = engine.process(
        {},
        [frame("a", i, tracks=[track(1, 1 + 0.12 * i), track(2, 1.4 + 0.12 * i)]) for i in range(11)],
        calibration(),
    )
    for i, time in enumerate((2.2, 2.4, 2.6, 2.8, 3.0)):
        state, updates, metrics = engine.process(
            state, [frame("b", i, time=time, tracks=[track(40, 1.2 + 0.6 * time)])], calibration()
        )
        assert updates == []
        assert metrics["ambiguous_tracks"] == 1


def test_lower_publication_rate_still_fits_world_velocity_from_measurements():
    engine = AssociationEngine()
    state, assignments, _ = engine.process(
        {}, [frame("a", i, time=i, tracks=[track(x=1 + 0.6 * i)]) for i in range(6)], calibration()
    )
    motion = state["world_motion"][assignments[0]["global_id"]]
    assert motion["mean"] == pytest.approx([4, 5, 0.6, 0], abs=0.03)
    assert motion["first_observed_at"] == 1000


@pytest.mark.parametrize("interval", [0.5, 0.75, 1.0])
def test_slow_uncertain_receipt_clock_keeps_fusing_both_camera_measurements(interval):
    engine, state = AssociationEngine(), {}
    for sequence in range(10):
        timestamp = sequence * 0.2
        state, _, _ = engine.process(
            state,
            [
                frame(camera, sequence, tracks=[track(x=1 + 0.6 * timestamp + offset)])
                for camera, offset in (("a", 0.1), ("b", -0.1))
            ],
            calibration(),
        )
    identity, initial = next(iter(state["world_motion"].items()))
    for sequence in range(10, 20):
        timestamp = 1.8 + (sequence - 9) * interval
        state, _, metrics = engine.process(
            state,
            [
                frame(
                    camera, sequence, time=timestamp,
                    tracks=[track(x=1 + 0.6 * timestamp + offset)], timing_uncertainty_s=0.25,
                )
                for camera, offset in (("a", 0.1), ("b", -0.1))
            ],
            calibration(),
        )
        assert not metrics.get("world_motion_resets")
        assert not metrics.get("world_motion_rejected_observations")
    motion = state["world_motion"][identity]
    assert motion["observations"] == initial["observations"] + 20
    assert motion["mean"] == pytest.approx([1 + 0.6 * timestamp, 5, 0.6, 0], abs=0.04)
    assert np.linalg.eigvalsh(np.asarray(motion["covariance"])).min() > 0
    # A broad prior may be corrected by actual measurements but cannot supply
    # an unobserved, overconfident identity handoff.
    assert engine._predict_motion(motion, motion["observed_at"] + 1.5) is None


def test_uncertain_shared_prediction_still_rejects_an_incompatible_measurement():
    engine, state = AssociationEngine(), {}
    for sequence in range(10):
        state, _, _ = engine.process(
            state, [frame(sequence=sequence, tracks=[track(x=1)], timing_uncertainty_s=0.25)], calibration()
        )
    before = copy.deepcopy(state["world_motion"])
    state, _, metrics = engine.process(
        state, [frame(sequence=10, time=2.8, tracks=[track(x=4)], timing_uncertainty_s=0.25)], calibration()
    )
    assert metrics["world_motion_rejected_observations"] == 1
    assert not metrics.get("world_motion_resets")
    assert state["world_motion"] == before


def test_handoff_requires_target_velocity_confidence_and_initial_clock_uncertainty():
    engine = AssociationEngine()
    state, _, _ = engine.process({}, [frame("a", i, tracks=[track(x=1 + 0.12 * i)]) for i in range(11)], calibration())
    for i, time in enumerate((2.2, 2.4, 2.6)):
        state, updates, _ = engine.process(
            state,
            [frame("b", i, time=time, tracks=[track(40, 1 + 0.6 * time)], timing_uncertainty_s=0.25)],
            calibration(),
        )
        target = next(local for local in state["locals"].values() if local["camera_id"] == "b")
        covariance = np.asarray(target["motion"]["covariance"])
        assert updates == []
        assert target["candidate_count"] <= 1
        if i == 0:
            assert covariance[0, 0] == pytest.approx(0.15**2 + (3 * 0.25) ** 2)
        assert np.linalg.eigvalsh(covariance[2:, 2:])[-1] > 3**2 / 4


def seed_singletons(engine: AssociationEngine) -> tuple[dict, dict]:
    """Keep both local identities separately born before their views overlap."""
    state, updates, _ = engine.process(
        {}, [item for sequence in range(10) for item in (
            frame("a", sequence, tracks=[track(1, x=2, embedding=[1, 0], embedding_model="model")]),
            frame("b", sequence, tracks=[track(10, x=4, embedding=[1, 0], embedding_model="model")]),
        )], calibration(),
    )
    originals = {item["camera_id"]: item for item in updates}
    assert len({item["global_id"] for item in originals.values()}) == 2
    return state, originals


def singleton_frames(sequence: int) -> list[dict]:
    """Bring camera b's independently numbered track into the shared ground area."""
    return [
        frame("a", sequence, tracks=[track(1, x=2, embedding=[1, 0], embedding_model="model")]),
        frame("b", sequence, tracks=[track(10, x=4 if sequence < 10 else max(2, 4 - .4 * (sequence - 9)),
                                               embedding=[1, 0], embedding_model="model")]),
    ]


@pytest.mark.parametrize("separate_reversed_batches", [False, True])
def test_singletons_rebind_only_prospectively_after_fresh_reciprocal_evidence(separate_reversed_batches):
    engine = AssociationEngine()
    state, originals = seed_singletons(engine)
    anchor = min(item["global_id"] for item in originals.values())
    changed_camera = next(camera for camera, item in originals.items() if item["global_id"] != anchor)
    closed, opened = [], []
    for sequence in range(10, 28):
        pair = singleton_frames(sequence)
        batches = [[item] for item in reversed(pair)] if separate_reversed_batches else [pair]
        for batch in batches:
            before = copy.deepcopy(state)
            state, updates, metrics = engine.process(state, batch, calibration())
            assert before != state
            for item in updates:
                if item["ended_timestamp_s"] is not None:
                    assert item["camera_id"] == changed_camera
                    assert item["global_id"] == originals[changed_camera]["global_id"]
                    for field in ("confirmed_at", "confirmed_timestamp_s", "first_seen", "first_timestamp_s"):
                        assert item[field] == originals[changed_camera][field]
                    key = next(key for key, local in before["locals"].items() if local["camera_id"] == changed_camera)
                    assert item["last_timestamp_s"] == before["locals"][key]["last_timestamp_s"]
                    closed.append(item)
                elif item["camera_id"] == changed_camera and item["global_id"] == anchor:
                    opened.append(item)
        state = json.loads(json.dumps(state, allow_nan=False))
        engine = AssociationEngine()
    assert len(closed) == 1
    assert opened
    assert opened[0]["confirmed_timestamp_s"] == closed[0]["ended_timestamp_s"]
    assert closed[0]["last_timestamp_s"] < opened[0]["first_timestamp_s"] == opened[0]["confirmed_timestamp_s"]
    assert {local["global_id"] for local in state["locals"].values()} == {anchor}


@pytest.mark.parametrize("appearance", ["missing", "conflict", "different_model"])
def test_singletons_require_positive_compatible_appearance(appearance):
    engine = AssociationEngine()
    state, original = seed_singletons(engine)
    for sequence in range(10, 28):
        pair = singleton_frames(sequence)
        target = pair[1]["tracks"][0]
        if appearance == "missing":
            target.pop("embedding")
        elif appearance == "conflict":
            target["embedding"] = [0, 1]
        else:
            target["embedding_model"] = "other"
        state, updates, metrics = engine.process(state, pair, calibration())
        assert not metrics["singleton_rebound_tracks"]
        assert all(item["ended_timestamp_s"] is None for item in updates)
    assert {local["camera_id"]: local["global_id"] for local in state["locals"].values()} == {
        camera: item["global_id"] for camera, item in original.items()
    }


def test_one_repeated_reference_cannot_satisfy_singleton_confirmation():
    engine = AssociationEngine({"max_time_skew_s": 2.0})
    state, _ = seed_singletons(engine)
    for sequence in range(10, 14):
        state, _, _ = engine.process(state, singleton_frames(sequence), calibration())
    target = max(state["locals"].values(), key=lambda local: local["global_id"])
    camera, identity = target["camera_id"], target["track_id"]
    for sequence in range(14, 20):
        state, updates, metrics = engine.process(
            state, [frame(camera, sequence, tracks=[track(identity, x=2, embedding=[1, 0], embedding_model="model")])],
            calibration(),
        )
        assert not metrics["singleton_rebound_tracks"]
        assert all(item["ended_timestamp_s"] is None for item in updates)


def test_direct_distance_bound_does_not_expand_with_clock_uncertainty():
    engine = AssociationEngine()
    state, _ = seed_singletons(engine)
    for sequence in range(10, 25):
        pair = singleton_frames(sequence)
        pair[1]["tracks"][0] = track(10, x=2.8, embedding=[1, 0], embedding_model="model")
        for item in pair:
            item["timing_uncertainty_s"] = .25
        state, updates, metrics = engine.process(state, pair, calibration())
        assert not metrics["singleton_rebound_tracks"]
    assert len({local["global_id"] for local in state["locals"].values()}) == 2


def three_camera_calibration() -> dict:
    """Extend the deterministic ground map without changing its projection."""
    group = calibration()
    group["document"]["cameras"].append({**copy.deepcopy(group["document"]["cameras"][0]), "camera_id": "c"})
    group["report"]["cameras"].append({**copy.deepcopy(group["report"]["cameras"][0]), "camera_id": "c"})
    return group


@pytest.mark.parametrize("owner_camera", ["b", "c"])
def test_rebinding_cannot_take_an_identity_with_another_fresh_owner(owner_camera):
    engine, state = AssociationEngine(), {}
    group = three_camera_calibration()
    original = {}
    for sequence in range(28):
        target_x = 4 if sequence < 10 else max(2, 4 - .4 * (sequence - 9))
        pair = [
            frame("a", sequence, tracks=[track(1, x=2, embedding=[1, 0], embedding_model="model")]),
            frame("b", sequence, tracks=[track(10, x=target_x, embedding=[1, 0], embedding_model="model")]),
        ]
        owner = track(20, x=2, embedding=[1, 0], embedding_model="model")
        if owner_camera == "b":
            pair[1]["tracks"].append(owner)
        else:
            pair.append(frame("c", sequence, tracks=[owner]))
        state, updates, metrics = engine.process(state, pair, group)
        if sequence == 9:
            original = {
                (local["camera_id"], local["track_id"]): local["global_id"] for local in state["locals"].values()
            }
            assert original["a", 1] == original[owner_camera, 20] != original["b", 10]
        if sequence >= 10:
            assert not metrics["singleton_rebound_tracks"]
            assert all(item["ended_timestamp_s"] is None for item in updates)
    assert {
        (local["camera_id"], local["track_id"]): local["global_id"] for local in state["locals"].values()
    } == original


def test_three_ambiguous_singletons_cannot_collapse_into_one_person():
    engine, state, group = AssociationEngine(), {}, three_camera_calibration()
    original = {}
    for sequence in range(30):
        rows = []
        for camera, identity, start, step in (("a", 1, 2, 0), ("b", 10, 4, .4), ("c", 20, 6, .8)):
            position = start if sequence < 10 else max(2, start - step * (sequence - 9))
            rows.append(frame(
                camera, sequence, tracks=[track(identity, x=position, embedding=[1, 0], embedding_model="model")]
            ))
        state, updates, metrics = engine.process(state, rows, group)
        if sequence == 9:
            original = {local["camera_id"]: local["global_id"] for local in state["locals"].values()}
            assert len(set(original.values())) == 3
        assert not metrics["singleton_rebound_tracks"]
        assert all(item["ended_timestamp_s"] is None for item in updates)
    assert {local["camera_id"]: local["global_id"] for local in state["locals"].values()} == original
