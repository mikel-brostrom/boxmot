"""Camera tracking inherits authored experiments without loading model weights."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path

import pytest
import yaml
from boxmot_platform.engine.config.streams import StreamConfig, load_stream_config

from boxmot.components.artifacts import ResolvedArtifact
from boxmot.configs import CONFIG_ROOT
from boxmot.detectors.config import load_detector_profile
from boxmot.engine.config.experiments import resolve_experiment_config
from boxmot.engine.config.trackers import resolve_tracker_options
from boxmot.reid.config import resolve_reid_spec
from boxmot.structures import GeometryKind
from boxmot.trackers.common.config import get_tracker_config_class
from boxmot.trackers.common.registry import TRACKER_DEFINITIONS
from boxmot.trackers.common.specs import TrackerFamily
from boxmot.utils.config import ConfigurationError


@pytest.mark.parametrize("tracking", [{}, {"experiment": "mot17/ablation-yolox-lmbn"}])
def test_camera_defaults_resolve_the_authored_mot17_experiment(tracking: dict) -> None:
    args = StreamConfig(camera_id="cam", tracking=tracking).tracking_args()

    assert args.experiment_id == "mot17-ablation-yolox-lmbn"
    assert args.detector == "yolox-x-mot17/ablation"
    detector = load_detector_profile(args.detector)
    assert detector["checkpoint"] == "ablation"
    assert Path(detector["model"]).name == "yolox_x_MOT17_ablation.pt"
    assert args.imgsz == [800, 1440]
    assert args.conf == 0.01
    assert args.classes == [0]
    assert args.geometry == "aabb"
    assert args.reid_profile == "lmbn-n-duke"
    assert Path(args.reid["artifact"]["path"]).name == "lmbn_n_duke.pt"
    assert args.reid["artifact"]["uri"].endswith("/lmbn_n_duke.pt")
    assert args.reid["preprocessing"] == "resize"
    assert tuple(args.reid["options"]["image_size"]) == (384, 128)
    assert args.device == "cpu"
    assert not args.show and not args.save and not args.save_json and not args.save_txt


def test_experiment_selection_preserves_the_authored_checkpoint() -> None:
    args = StreamConfig(camera_id="cam", tracking={"experiment": "mot17/test-yolox-lmbn"}).tracking_args()

    assert args.detector == "yolox-x-mot17/test"
    assert Path(load_detector_profile(args.detector)["model"]).name == "yolox_x_MOT17_test.pt"


def test_experiment_path_is_accepted_in_a_stream_yaml(tmp_path: Path) -> None:
    experiment = CONFIG_ROOT / "experiments/mot17/ablation-yolox-osnet.yaml"
    path = tmp_path / "camera.yaml"
    path.write_text(f"camera_id: cam\ntracking:\n  experiment: {experiment}\n", encoding="utf-8")

    args = load_stream_config(path).tracking_args()

    assert args.experiment_id == "mot17-ablation-yolox-osnet"
    assert args.reid_profile == "osnet-x0-25-msmt17"
    assert Path(args.reid["artifact"]["path"]).name == "osnet_x0_25_msmt17.pt"


def test_non_mot17_experiment_supplies_its_own_geometry_classes_and_resolution() -> None:
    args = StreamConfig(camera_id="cam", tracking={"experiment": "mmot-obb-mini/train-yolo11l-lmbn"}).tracking_args()

    assert args.detector == "yolo11l-mmot-obb/default"
    assert args.geometry == "obb"
    assert args.imgsz == [1280, 1280]
    assert args.conf == 0.2
    assert args.classes == list(range(8))


def test_explicit_camera_options_override_experiment_defaults_without_mutation() -> None:
    tracking = {
        "experiment": "mot17/ablation-yolox-lmbn",
        "detector": "yolo26n",
        "tracker": "ocsort",
        "reid": "osnet-x0-25-msmt17",
        "imgsz": [320, 640],
        "conf": 0.3,
        "iou": 0.5,
        "classes": [1, 2],
        "geometry": "aabb",
        "device": "cpu",
        "half": False,
        "variable_dt": True,
        "per_class": True,
    }
    original = deepcopy(tracking)
    config = StreamConfig(camera_id="cam", tracking=tracking)
    args = config.tracking_args()

    for key, value in original.items():
        if key != "experiment":
            assert getattr(args, key) == value, key
    assert args.detector_explicit and args.reid_explicit and args.tracker_explicit
    assert args.device_explicit and args.half_explicit
    args.imgsz.append(999)
    args.classes.append(999)
    assert tracking == original
    assert config.tracking_args().imgsz == [320, 640]
    assert config.tracking_args().classes == [1, 2]


def test_resolving_one_camera_does_not_change_other_experiment_defaults() -> None:
    first = StreamConfig(camera_id="first").tracking_args()
    first.imgsz[0] = 123
    first.classes.append(42)
    first.reid["artifact"]["path"] = "changed.pt"

    second = StreamConfig(camera_id="second").tracking_args()

    assert second.imgsz == [800, 1440]
    assert second.classes == [0]
    assert Path(second.reid["artifact"]["path"]).name == "lmbn_n_duke.pt"


def test_explicit_null_values_do_not_reintroduce_experiment_overrides() -> None:
    args = StreamConfig(camera_id="cam", tracking={"reid": None, "classes": None, "conf": None}).tracking_args()

    assert args.reid is None
    assert args.classes is None
    assert args.conf is None


def test_explicit_null_experiment_uses_direct_tracking_defaults() -> None:
    args = StreamConfig(camera_id="cam", tracking={"experiment": None}).tracking_args()

    assert args.detector == "yolo26n"
    assert args.tracker == "bytetrack"
    assert args.device == "cpu"
    assert getattr(args, "experiment_id", None) is None
    assert args.conf is None


@pytest.mark.parametrize(
    "tracker",
    sorted(
        name
        for name, definition in TRACKER_DEFINITIONS.items()
        if definition.capabilities.family == TrackerFamily.BOX
        and GeometryKind.AABB in definition.capabilities.geometry_kinds
        and not definition.capabilities.requires_masks
        and not definition.capabilities.requires_camera
        and not definition.capabilities.requires_detections_3d
    ),
)
def test_selected_tracker_retains_its_own_canonical_parameters(tracker: str) -> None:
    args = StreamConfig(camera_id="cam", tracking={"tracker": tracker}).tracking_args()

    options = resolve_tracker_options(args, include_defaults=True)
    canonical = get_tracker_config_class(tracker)().to_dict()

    assert args.tracker == tracker
    assert {name: options[name] for name in canonical} == canonical
    assert args.detector == "yolox-x-mot17/ablation"


def test_explicit_tracker_preset_overrides_that_trackers_parameters() -> None:
    args = StreamConfig(
        camera_id="cam", tracking={"tracker": "botsort", "tracker_config": "botsort-mot17-ablation"}
    ).tracking_args()

    options = resolve_tracker_options(args, include_defaults=True)

    assert options["cmc_method"] == "ecc"
    assert options["track_high_thresh"] == 0.6296854875023994
    assert options["max_lost_frames"] == 40


@pytest.mark.parametrize("experiment", ["", True, 17, {}, ["mot17/ablation-yolox-lmbn"], "missing-platform-experiment"])
def test_invalid_experiment_is_rejected_before_startup(experiment: object) -> None:
    with pytest.raises(ConfigurationError):
        StreamConfig(camera_id="cam", tracking={"experiment": experiment})


@pytest.mark.parametrize("experiment", ["kitti-mots/2d", "kitti-mots/full"])
def test_saved_input_experiment_cannot_be_used_as_a_camera_profile(experiment: str) -> None:
    with pytest.raises(ConfigurationError, match="saved.*inputs|saved 2D detections"):
        StreamConfig(camera_id="cam", tracking={"experiment": experiment})


def test_segmentor_experiment_is_rejected_instead_of_silently_ignoring_segmentation() -> None:
    with pytest.raises(ConfigurationError, match="segmentor"):
        StreamConfig(camera_id="cam", tracking={"experiment": "mot17/ablation-yolox-edgetam-lmbn"})


def test_association_can_use_the_experiment_reid_encoder() -> None:
    config = StreamConfig(
        camera_id="cam",
        association={"enabled": True, "include_embeddings": True, "embedding_model": "lmbn-n-duke"},
    )

    assert config.tracking_args().reid_profile == "lmbn-n-duke"


def test_association_rejects_an_explicitly_disabled_experiment_encoder() -> None:
    with pytest.raises(ConfigurationError, match="reid"):
        StreamConfig(
            camera_id="cam",
            tracking={"reid": None},
            association={"enabled": True, "include_embeddings": True, "embedding_model": "lmbn-n-duke"},
        )


def test_experiment_reid_mapping_is_consumed_by_the_canonical_component_resolver(tmp_path: Path) -> None:
    args = StreamConfig(camera_id="cam").tracking_args()
    artifact = tmp_path / "lmbn_n_duke.pt"
    artifact.write_bytes(b"stub weights; model loading is not part of this test")
    requests = []

    def resolve_local(
        path: str | Path,
        *,
        source_uri: str | None = None,
        expected_sha256: str | None = None,
        allow_download: bool = False,
    ) -> ResolvedArtifact:
        requests.append((Path(path), source_uri, expected_sha256, allow_download))
        return ResolvedArtifact(path=artifact, sha256="0" * 64, source_uri=source_uri)

    spec, provenance = resolve_reid_spec(args.reid, allow_download=False, artifact_resolver=resolve_local)

    assert requests == [(Path("models/lmbn_n_duke.pt"), args.reid["artifact"]["uri"], None, False)]
    assert spec.backend == "pytorch"
    assert spec.artifact == str(artifact)
    assert spec.preprocessing == "resize"
    assert spec.option_values()["image_size"] == (384, 128)
    assert spec.precision == "fp16"
    assert provenance["artifact"]["sha256"] == "0" * 64


def test_external_reid_profile_keeps_its_relative_artifact_and_preprocessing(tmp_path: Path) -> None:
    profile_dir = tmp_path / "encoder"
    profile_dir.mkdir()
    artifact = profile_dir / "weights.pt"
    artifact.write_bytes(b"fixture model contents")
    profile = profile_dir / "lmbn-n-duke.yaml"
    profile.write_text(
        yaml.safe_dump(
            {
                "id": "lmbn-n-duke",
                "weights": {"path": "weights.pt"},
                "runtime": {"device": "cpu", "precision": "fp32"},
                "preprocessing": {"mode": "resize", "image_size": [96, 48]},
            }
        ),
        encoding="utf-8",
    )
    experiment = tmp_path / "custom-camera.yaml"
    experiment.write_text(
        yaml.safe_dump(
            {
                "dataset": {"ref": "mot17", "split": "ablation"},
                "detector": {"ref": "yolox-x-mot17", "checkpoint": "ablation"},
                "reid": {"ref": str(profile)},
                "evaluation": {"class_map": {"pedestrian": "person"}},
            }
        ),
        encoding="utf-8",
    )
    args = StreamConfig(camera_id="cam", tracking={"experiment": experiment}).tracking_args()

    spec, _ = resolve_reid_spec(args.reid, allow_download=False)

    assert args.reid_profile == "lmbn-n-duke"
    assert spec.artifact == str(artifact)
    assert spec.option_values()["image_size"] == (96, 48)
    assert spec.precision == "fp32"


def test_experiment_component_paths_are_opt_in_without_changing_resolved_values() -> None:
    reference = "mot17/ablation-yolox-lmbn"
    original = resolve_experiment_config(reference, mode="track")
    with_paths = resolve_experiment_config(reference, mode="track", include_component_paths=True)

    assert "config_path" not in original["detector"]
    assert "config_path" not in original["reid"]
    assert with_paths["detector"].pop("config_path") == CONFIG_ROOT / "detectors/yolox-x-mot17.yaml"
    assert with_paths["reid"].pop("config_path") == CONFIG_ROOT / "reid/lmbn-n-duke.yaml"
    assert with_paths == original
