"""Per-camera detector metadata and compatibility without models or Kubernetes."""

from __future__ import annotations

from copy import deepcopy

import pytest
from boxmot_platform.engine.cameras.detectors import (
    CameraDetectorError,
    apply_camera_detector,
    camera_detector_catalog,
    validate_camera_detector,
)
from boxmot_platform.engine.config.streams import StreamConfig
from boxmot_platform.engine.config.tracking import resolve_stream_tracking


def test_catalog_is_metadata_only_and_callers_cannot_mutate_it(monkeypatch):
    """Catalog and compatibility checks never resolve weights or build models."""
    from boxmot.detectors import config

    def forbidden(*args, **kwargs):
        raise AssertionError("Detector selection must not resolve model artifacts.")

    monkeypatch.setattr(config, "resolve_artifact", forbidden)
    monkeypatch.setattr(config, "resolve_detector_spec", forbidden)
    catalog = {entry["id"]: entry for entry in camera_detector_catalog()}
    yolo = catalog["yolo26n/default"]
    assert yolo == {
        "id": "yolo26n/default", "label": "yolo26n · default", "geometry": "aabb",
        "classes": yolo["classes"], "image_size": [640, 640], "confidence_threshold": 0.25,
    }
    assert yolo["classes"][0] == "person" and len(yolo["classes"]) == 80
    assert catalog["yolox-x-mot17/ablation"]["classes"] == {0: "person"}
    assert catalog["yolo11l-mmot-obb/default"]["geometry"] == "obb"
    assert apply_camera_detector({}, "yolo26n/default")["detector"] == "yolo26n/default"
    yolo["classes"][0] = "mutated"
    yolo["image_size"][0] = 1
    fresh = {entry["id"]: entry for entry in camera_detector_catalog()}
    assert fresh["yolo26n/default"]["classes"][0] == "person"
    assert fresh["yolo26n/default"]["image_size"] == [640, 640]


@pytest.mark.parametrize("value", [None, "yolo26n/default", "yolox-x-mot17/ablation"])
def test_exact_catalog_selector_or_deployment_default_is_accepted(value):
    assert validate_camera_detector(value) == value


@pytest.mark.parametrize("value", [
    "", "yolo26n", "yolo26n.pt", "yolo26n/default ", " yolo26n/default",
    "YOLO26N/default", "yolo26n/unknown", "../yolo26n/default", "/tmp/model.pt",
    "https://example.test/model.pt", [], {}, True, 12,
])
def test_unlisted_detector_references_are_rejected(value):
    with pytest.raises(CameraDetectorError, match="listed profile/checkpoint"):
        validate_camera_detector(value)


def test_null_preserves_deployment_defaults_without_requiring_known_metadata():
    tracking = {"experiment": None, "detector": "/private/custom.pt", "classes": [0]}
    selected = apply_camera_detector(tracking, None)
    assert selected == tracking and selected is not tracking
    selected["classes"].append(1)
    assert tracking["classes"] == [0]


def test_default_experiment_keeps_tracker_reid_and_class_policy():
    original = resolve_stream_tracking({})
    selected = apply_camera_detector({}, "yolo26n/default")
    assert selected == {
        "detector": "yolo26n/default", "conf": 0.25, "imgsz": [640, 640], "geometry": "aabb",
    }
    effective = resolve_stream_tracking(selected)
    for key in ("experiment", "tracker", "reid", "reid_profile", "classes", "device"):
        assert effective[key] == original[key]
    # Keep authored stream fields only; resolved-only keys would fail this validation.
    assert StreamConfig(camera_id="door", tracking=selected).tracking_args().detector == "yolo26n/default"


@pytest.mark.parametrize("base", ["yolo26n", "yolo26n/default", "models/yolo26n.pt"])
def test_candidate_replaces_only_detector_preprocessing_and_clears_stale_metadata(base):
    tracking = {
        "experiment": None, "detector": base, "classes": [0], "conf": 0.8, "imgsz": [320, 320],
        "tracker": "botsort", "reid": "osnet-x0-25-msmt17", "tracker_backend": "python",
        "device": "cpu", "half": False, "iou": 0.6, "per_class": False, "variable_dt": True,
        "tracker_config": {"max_age": 42}, "detector_profile": "stale", "detector_checkpoint": "stale",
    }
    before = deepcopy(tracking)
    selected = apply_camera_detector(tracking, "yolox-x-mot17/ablation")
    assert tracking == before
    assert selected["detector"] == "yolox-x-mot17/ablation"
    assert selected["conf"] == 0.01 and selected["imgsz"] == [800, 1440]
    assert selected["geometry"] == "aabb"
    assert "detector_profile" not in selected and "detector_checkpoint" not in selected
    for key in set(tracking) - {"detector", "conf", "imgsz", "detector_profile", "detector_checkpoint"}:
        assert selected[key] == tracking[key]
    selected["tracker_config"]["max_age"] = 1
    assert tracking["tracker_config"]["max_age"] == 42


@pytest.mark.parametrize("classes", [0, "0", "0, 0", [0], (0,)])
def test_configured_class_filter_forms_are_compared(classes):
    selected = apply_camera_detector(
        {"experiment": None, "detector": "yolo26n", "classes": classes}, "yolox-x-mot17/ablation",
    )
    assert selected["classes"] == classes


@pytest.mark.parametrize(("tracking", "candidate", "message"), [
    ({"detector": "yolo26n", "classes": [2]}, "yolox-x-mot17/ablation", "active class ID 2"),
    ({"detector": "yolo26n", "classes": None}, "yolox-x-mot17/ablation", "active class ID 1"),
    ({"detector": "yolo26n", "classes": [999]}, "yolo26n/default", "no metadata for active class ID 999"),
    ({"detector": "yolox-x-visdrone/default", "classes": [0]}, "yolo26n/default", "active class ID 0"),
    ({"detector": "yolo26n", "classes": [0]}, "yolo11l-mmot-obb/default", "different box geometry"),
    ({"detector": "yolo26n", "geometry": "obb"}, "yolo26n/default", "deployment geometry"),
    ({"detector": "/private/unrecognized.pt"}, "yolo26n/default", "Cannot verify"),
    ({"detector": "yolo26n", "experiment": "/private/missing.yaml"}, "yolo26n/default", "Cannot verify"),
])
def test_incompatible_or_unverifiable_metadata_is_rejected(tracking, candidate, message):
    with pytest.raises(CameraDetectorError, match=message) as error:
        apply_camera_detector({"experiment": None, **tracking}, candidate)
    assert "/private/" not in str(error.value)
    assert len(str(error.value)) <= 240


@pytest.mark.parametrize("classes", [True, -1, [1.1], [True], {0: "person"}, "-1", [2**40]])
def test_invalid_class_policy_is_rejected_before_switching(classes):
    with pytest.raises(CameraDetectorError, match="class filter"):
        apply_camera_detector({"experiment": None, "classes": classes}, "yolo26n/default")


@pytest.mark.parametrize("class_filter", [{}, {"classes": None}])
def test_unfiltered_deployment_keeps_its_class_set_when_candidate_has_more_classes(class_filter):
    selected = apply_camera_detector(
        {"experiment": None, "detector": "yolox-x-mot17/ablation", **class_filter}, "yolo26n/default",
    )
    assert selected["classes"] == [0]
