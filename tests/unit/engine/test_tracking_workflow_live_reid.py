from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from boxmot import ByteTrack
from boxmot.detectors import DetectorCapabilities, DetectorSpec
from boxmot.engine.tracking import workflow
from boxmot.engine.tracking.sinks import NullSink
from boxmot.pipelines import PipelineOutputs
from boxmot.reid import EncoderRequirements, ReIDEncoderSpec
from boxmot.segmentors import SegmentorSpec
from boxmot.structures import Boxes, Detections, Frame, GeometryKind
from boxmot.trackers import TrackerCapabilities, TrackerFamily, TrackerRequirements


@pytest.fixture(autouse=True)
def _simulate_visible_cuda_devices(monkeypatch: pytest.MonkeyPatch) -> None:
    """The fake components exercise selectors without requiring real GPUs."""
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 3)


class _EmptySource:
    def __init__(self) -> None:
        self.closed = False

    def __iter__(self):
        return iter(())

    def close(self) -> None:
        self.closed = True


class _Detector:
    capabilities = DetectorCapabilities()

    def predict(self, frames):  # pragma: no cover - the source is deliberately empty
        raise AssertionError(f"Unexpected detector call for {len(frames)} frame(s).")


class _EmbeddingDetector(_Detector):
    capabilities = DetectorCapabilities(provides_embeddings=True)


class _Tracker:
    name = "botsort"
    supports_obb = True
    supports_variable_dt = False
    variable_dt = False
    capabilities = TrackerCapabilities(
        family=TrackerFamily.BOX,
        geometry_kinds=frozenset({GeometryKind.AABB, GeometryKind.OBB}),
        accepts_embeddings=True,
        accepts_frame=True,
    )

    def __init__(self, *, generates_embeddings: bool) -> None:
        self.generates_embeddings = generates_embeddings
        self.requirements = TrackerRequirements(embeddings=True)
        self.configured_reid_specs: list[ReIDEncoderSpec] = []

    def configure_reid(self, spec: ReIDEncoderSpec) -> None:
        self.configured_reid_specs.append(spec)

    def validate_timing(
        self, frame=None, *, timestamp_s: float | None = None
    ) -> float | None:  # pragma: no cover - the source is deliberately empty
        raise AssertionError("Unexpected tracker timing call.")

    def update(
        self, detections, frame=None, *, timestamp_s: float | None = None
    ):  # pragma: no cover - the source is deliberately empty
        raise AssertionError("Unexpected tracker call.")

    def reset(self) -> None:
        return None


class _Encoder:
    embedding_dim = 4
    requirements = EncoderRequirements()

    def encode(self, frames, detections):  # pragma: no cover - the source is deliberately empty
        raise AssertionError("Unexpected encoder call.")


_PYTHON_REID_TRACKERS = (
    "boosttrack",
    "botsort",
    "deepocsort",
    "hybridsort",
    "occluboost",
    "strongsort",
)
_NATIVE_REID_TRACKERS = ("botsort", "occluboost")


def _args(*, tracker: str = "botsort", tracker_backend: str = "python") -> SimpleNamespace:
    return SimpleNamespace(
        geometry="aabb",
        tracker=tracker,
        tracker_backend=tracker_backend,
        reid="fixture-reid",
        device="cuda:2",
        half=True,
        per_class=False,
        classes=None,
        asso_func=None,
        segmentor=None,
    )


def test_live_device_is_validated_before_loading_components(monkeypatch) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(workflow, "create_detector", lambda *args: pytest.fail("Unexpected model construction"))
    args = _args()
    args.device = "2"

    with pytest.raises(RuntimeError, match="cuda:2 is unavailable"):
        workflow.run_track(args)


@pytest.mark.parametrize("authored", ["2", "cuda:02", "auto"])
def test_authored_live_component_devices_are_resolved_without_a_command_override(monkeypatch, authored: str) -> None:
    detector = DetectorSpec("fixture", device=authored)
    reid = ReIDEncoderSpec("fixture", device=authored)
    monkeypatch.setattr(workflow, "resolve_detector_spec", lambda *args, **kwargs: (detector, {}))
    monkeypatch.setattr(workflow, "resolve_reid_spec", lambda *args, **kwargs: (reid, {}))
    args = SimpleNamespace(detector="fixture", reid="fixture", device=None)
    expected = "cpu" if authored == "auto" else "cuda:2"

    assert workflow._detector_spec(args, "aabb").device == expected
    assert workflow._reid_spec(args).device == expected


def test_live_segmentor_uses_the_same_canonical_device_as_detector_and_reid(monkeypatch) -> None:
    detector = DetectorSpec("fixture", device="auto")
    reid = ReIDEncoderSpec("fixture", device="auto")
    segmentor = SegmentorSpec("fixture", device="auto")
    monkeypatch.setattr(workflow, "resolve_detector_spec", lambda *args, **kwargs: (detector, {}))
    monkeypatch.setattr(workflow, "resolve_reid_spec", lambda *args, **kwargs: (reid, {}))
    monkeypatch.setattr(workflow, "resolve_segmentor_spec", lambda *args, **kwargs: (segmentor, {}))
    args = _args()
    args.device = "2"
    args.detector = "fixture"
    args.segmentor = "fixture"
    assert workflow._detector_spec(args, "aabb").device == "cuda:2"
    assert workflow._reid_spec(args).device == "cuda:2"
    selected = []

    class SelectedSegmentor(Exception):
        pass

    def create_segmentor(spec):
        selected.append(spec)
        raise SelectedSegmentor

    monkeypatch.setattr(workflow, "create_segmentor", create_segmentor)

    with pytest.raises(SelectedSegmentor):
        workflow.run_track(args, detector=_Detector(), tracker=_Tracker(generates_embeddings=False), encoder=_Encoder())

    assert selected[0].device == "cuda:2"


@pytest.mark.parametrize("tracker_name", _PYTHON_REID_TRACKERS)
def test_run_track_gives_python_reid_tracker_ownership_of_the_model(monkeypatch, tracker_name: str) -> None:
    source = _EmptySource()
    created_tracker_specs = []
    created_trackers: list[_Tracker] = []
    resolved_reid_spec = ReIDEncoderSpec(
        "onnx",
        artifact="models/fixture.onnx",
        artifact_sha256="a" * 64,
        device="cuda:2",
        precision="fp16",
        options=(("batch_size", 7), ("embedding_dim", 13), ("image_size", (192, 96))),
        preprocessing="letterbox",
    )

    monkeypatch.setattr(workflow, "_reid_spec", lambda _args: resolved_reid_spec)

    def create_tracker(spec):
        created_tracker_specs.append(spec)
        tracker = _Tracker(generates_embeddings=True)
        created_trackers.append(tracker)
        return tracker

    monkeypatch.setattr(workflow, "create_tracker", create_tracker)

    def reject_external_encoder(_spec):
        raise AssertionError("Python trackers must generate missing embeddings internally.")

    monkeypatch.setattr(workflow, "create_reid_encoder", reject_external_encoder)

    run = workflow.run_track(
        _args(tracker=tracker_name),
        detector=_Detector(),
        source=source,
        sinks=(NullSink(),),
    )

    assert run.summary.frames == 0
    assert source.closed
    assert len(created_tracker_specs) == 1
    assert created_tracker_specs[0].name == tracker_name
    assert created_tracker_specs[0].backend == "python"
    assert created_tracker_specs[0].option_dict == {}
    assert created_trackers[0].configured_reid_specs == [resolved_reid_spec]
    assert run.summary.startup_timings_ms["reid_load"] == 0.0


@pytest.mark.parametrize("tracker_name", _NATIVE_REID_TRACKERS)
def test_run_track_gives_native_reid_tracker_ownership_of_the_model(monkeypatch, tracker_name: str) -> None:
    source = _EmptySource()
    created_tracker_specs = []
    created_trackers: list[_Tracker] = []
    resolved_reid_spec = ReIDEncoderSpec(
        "onnx",
        artifact="models/fixture.onnx",
        device="cpu",
        precision="fp32",
    )

    monkeypatch.setattr(workflow, "_reid_spec", lambda _args: resolved_reid_spec)

    def create_tracker(spec):
        created_tracker_specs.append(spec)
        tracker = _Tracker(generates_embeddings=True)
        created_trackers.append(tracker)
        return tracker

    monkeypatch.setattr(workflow, "create_tracker", create_tracker)

    def reject_external_encoder(_spec):
        raise AssertionError("Native tracker adapters must generate missing embeddings internally.")

    monkeypatch.setattr(workflow, "create_reid_encoder", reject_external_encoder)

    run = workflow.run_track(
        _args(tracker=tracker_name, tracker_backend="cpp"),
        detector=_Detector(),
        source=source,
        sinks=(NullSink(),),
    )

    assert run.summary.frames == 0
    assert source.closed
    assert len(created_tracker_specs) == 1
    assert created_tracker_specs[0].name == tracker_name
    assert created_tracker_specs[0].backend == "cpp"
    assert created_tracker_specs[0].option_dict == {}
    assert created_trackers[0].configured_reid_specs == [resolved_reid_spec]
    assert run.summary.startup_timings_ms["reid_load"] == 0.0


def test_run_track_keeps_native_reid_owned_by_a_python_tracker(monkeypatch) -> None:
    source = _EmptySource()
    created_tracker_specs = []
    created_trackers: list[_Tracker] = []
    resolved_reid_spec = ReIDEncoderSpec(
        "native",
        artifact="models/fixture.onnx",
        device="cpu",
        precision="fp32",
    )

    monkeypatch.setattr(workflow, "_reid_spec", lambda _args: resolved_reid_spec)

    def create_tracker(spec):
        created_tracker_specs.append(spec)
        tracker = _Tracker(generates_embeddings=True)
        created_trackers.append(tracker)
        return tracker

    monkeypatch.setattr(workflow, "create_tracker", create_tracker)

    def reject_external_encoder(_spec):
        raise AssertionError("Python trackers must own native ReID fallback too.")

    monkeypatch.setattr(workflow, "create_reid_encoder", reject_external_encoder)

    workflow.run_track(
        _args(),
        detector=_Detector(),
        source=source,
        sinks=(NullSink(),),
    )

    assert len(created_tracker_specs) == 1
    assert created_tracker_specs[0].option_dict == {}
    assert created_trackers[0].configured_reid_specs == [resolved_reid_spec]


def test_run_track_keeps_reid_upstream_for_a_caller_owned_tracker(monkeypatch) -> None:
    source = _EmptySource()
    tracker = _Tracker(generates_embeddings=True)
    resolved_reid_spec = ReIDEncoderSpec(
        "onnx",
        artifact="models/fixture.onnx",
        device="cpu",
        precision="fp32",
    )
    created_encoder_specs: list[ReIDEncoderSpec] = []

    monkeypatch.setattr(workflow, "_reid_spec", lambda _args: resolved_reid_spec)
    monkeypatch.setattr(
        workflow,
        "create_reid_encoder",
        lambda spec: created_encoder_specs.append(spec) or _Encoder(),
    )

    workflow.run_track(
        _args(),
        detector=_Detector(),
        tracker=tracker,
        source=source,
        sinks=(NullSink(),),
    )

    assert tracker.configured_reid_specs == []
    assert created_encoder_specs == [resolved_reid_spec]


@pytest.mark.parametrize(
    ("tracker_backend", "generates_embeddings"),
    (("python", True), ("cpp", True)),
)
def test_run_track_does_not_resolve_reid_when_detector_provides_embeddings(
    monkeypatch,
    tracker_backend: str,
    generates_embeddings: bool,
) -> None:
    source = _EmptySource()
    created_tracker_specs = []
    created_trackers: list[_Tracker] = []

    def reject_reid_resolution(_args):
        raise AssertionError("Precomputed detector embeddings must bypass ReID resolution.")

    monkeypatch.setattr(workflow, "_reid_spec", reject_reid_resolution)

    def create_tracker(spec):
        created_tracker_specs.append(spec)
        tracker = _Tracker(generates_embeddings=generates_embeddings)
        created_trackers.append(tracker)
        return tracker

    monkeypatch.setattr(workflow, "create_tracker", create_tracker)

    workflow.run_track(
        _args(tracker_backend=tracker_backend),
        detector=_EmbeddingDetector(),
        source=source,
        sinks=(NullSink(),),
    )

    assert len(created_tracker_specs) == 1
    assert created_tracker_specs[0].option_dict == {}
    assert created_trackers[0].configured_reid_specs == []


@pytest.mark.parametrize("generates_embeddings", [False, True])
def test_requested_embeddings_are_upstream_without_loading_a_second_internal_encoder(
    monkeypatch, generates_embeddings: bool
) -> None:
    tracker = _Tracker(generates_embeddings=generates_embeddings)
    spec = ReIDEncoderSpec("onnx", artifact="fixture.onnx", device="cpu")
    resolved = []
    monkeypatch.setattr(workflow, "create_tracker", lambda _spec: tracker)
    monkeypatch.setattr(workflow, "_reid_spec", lambda _args: spec)
    monkeypatch.setattr(workflow, "create_reid_encoder", lambda selected: resolved.append(selected) or _Encoder())
    pipeline = workflow.build_tracking_pipeline(_args(), detector=_Detector(), outputs=PipelineOutputs(embeddings=True))
    assert pipeline.outputs.embeddings
    assert resolved == [spec]
    assert tracker.configured_reid_specs == []


def test_box_only_tracker_returns_requested_canonical_embeddings(monkeypatch) -> None:
    """A real ByteTrack step retains vectors for independent downstream consumers."""
    frame = Frame(torch.zeros((3, 24, 32), dtype=torch.uint8), "sample", frame_index=1)

    class Detector(_Detector):
        def predict(self, frames):
            return [
                Detections(
                    geometry=Boxes(torch.tensor([[1.0, 1.0, 10.0, 20.0]])),
                    scores=torch.tensor([0.9]),
                    class_ids=torch.tensor([0], dtype=torch.int64),
                    sample_id=item.sample_id,
                )
                for item in frames
            ]

    class Encoder(_Encoder):
        def encode(self, frames, detections):
            return [torch.tensor([[1.0, 2.0, 3.0, 4.0]]) for _item in detections]

    monkeypatch.setattr(workflow, "_reid_spec", lambda _args: ReIDEncoderSpec("onnx", artifact="fixture.onnx"))
    monkeypatch.setattr(workflow, "create_reid_encoder", lambda _spec: Encoder())
    args = _args()
    args.device = "cpu"
    tracker = ByteTrack()
    assert not tracker.requirements.embeddings
    pipeline = workflow.build_tracking_pipeline(
        args, detector=Detector(), tracker=tracker, outputs=PipelineOutputs(embeddings=True)
    )
    result = pipeline.step(frame)
    assert torch.equal(result.detections.embeddings, torch.tensor([[1.0, 2.0, 3.0, 4.0]]))
    assert result.tracks.detection_indices.tolist() == [0]


def test_requested_embeddings_reuse_detector_outputs_and_preserve_authored_masks(monkeypatch) -> None:
    class Detector(_EmbeddingDetector):
        capabilities = DetectorCapabilities(provides_embeddings=True, provides_masks=True)

    monkeypatch.setattr(workflow, "_reid_spec", lambda _args: pytest.fail("Unexpected appearance model load"))
    args = _args()
    args.segmentor = "authored-mask-profile"
    pipeline = workflow.build_tracking_pipeline(
        args, detector=Detector(), tracker=_Tracker(generates_embeddings=True), outputs=PipelineOutputs(embeddings=True)
    )
    assert pipeline.outputs == PipelineOutputs(masks=True, embeddings=True)


def test_requested_embeddings_require_an_explicit_encoder_selector() -> None:
    args = _args()
    args.reid = None
    tracker = _Tracker(generates_embeddings=False)
    tracker.requirements = TrackerRequirements()
    with pytest.raises(ValueError, match="Requested pipeline embeddings require"):
        workflow.build_tracking_pipeline(
            args, detector=_Detector(), tracker=tracker, outputs=PipelineOutputs(embeddings=True)
        )
