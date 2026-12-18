"""Ground truth checks for conservative, restartable overlapping-camera IDs."""

from __future__ import annotations

import copy
import json

import pytest
from boxmot_platform.association.engine import AssociationEngine
from boxmot_platform.calibration.geometry import project_ground_point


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
        {"unknown": 1},
    ],
)
def test_invalid_config_rejected(config):
    with pytest.raises(ValueError):
        AssociationEngine(config)
