"""Run platform trackers against immutable, already materialized perception."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import replace
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import torch

from boxmot.components.resolution import component_options
from boxmot.datasets import CachedVisionDataset, DatasetManifest
from boxmot.datasets.manifest import sha256_file
from boxmot.datasets.schema import MANIFEST_FILENAME
from boxmot.datasets.validation import validate_published_build
from boxmot.engine.config.trackers import edgetam_checkpoint, resolve_tracker_options
from boxmot.engine.tracking.profiling import RuntimeProfiler, profile_components
from boxmot.pipelines import PipelineOutputs, TrackingPipeline
from boxmot.structures import Detections, Frame
from boxmot.trackers import TrackerSpec, create_tracker
from boxmot.utils.config import ConfigurationError
from boxmot_platform.engine.streaming.recordings import RecordingCapture


def _public_component(component: Mapping[str, Any]) -> dict[str, Any]:
    """Keep exact model provenance while removing machine paths and URL secrets."""
    spec = component.get("spec", {})
    artifact = component.get("artifact", {})
    reference = str(spec.get("artifact") or artifact.get("path") or artifact.get("uri") or "")
    result = {
        key: spec[key]
        for key in ("backend", "device", "precision", "preprocessing", "geometry_mode")
        if key in spec
    }
    result["artifact"] = Path(urlsplit(reference).path if "://" in reference else reference).name
    result["artifact_sha256"] = artifact.get("sha256") or spec.get("artifact_sha256")
    result["options"] = dict(spec.get("options", ()))
    return result


class MaterializedReplay:
    """Own one bounded cache reader and its tracker without loading perception models."""

    def __init__(
        self,
        root: Path | None,
        capture: RecordingCapture,
        args: Any,
        *,
        profiler: RuntimeProfiler,
        outputs: PipelineOutputs | None = None,
    ) -> None:
        if root is None:
            raise ConfigurationError("Materialized recording requires materializations_root storage.")
        self.capture = capture
        binding = capture.materialization
        if binding is None:
            raise ConfigurationError("Recording has no materialization binding.")
        self.build = Path(root) / binding["build_id"]
        try:
            if self.build.is_symlink() or self.build.resolve().parent != Path(root).resolve():
                raise ValueError("Invalid materialization build directory.")
            manifest_path = self.build / MANIFEST_FILENAME
            if manifest_path.is_symlink() or manifest_path.stat().st_size > 4 * 1024 * 1024:
                raise ValueError("Invalid materialization manifest.")
            if sha256_file(manifest_path) != binding["manifest_sha256"]:
                raise ValueError("Materialization manifest changed after import.")
            self.manifest = DatasetManifest.load(self.build)
            if self.manifest.build_id != binding["build_id"]:
                raise ValueError("Materialization build identity differs from the recording.")
            if self.manifest.metadata.get("source_catalog_digest") != binding["source_catalog_digest"]:
                raise ValueError("Materialization source catalog differs from the recording.")
            validate_published_build(self.build, manifest=self.manifest)
            if sha256_file(manifest_path) != binding["manifest_sha256"]:
                raise ValueError("Materialization manifest changed during validation.")
        except (OSError, ValueError, TypeError) as error:
            raise ConfigurationError(f"Materialized recording is unavailable: {error}") from error

        geometry = self.manifest.box_type
        requested_geometry = getattr(args, "geometry", "auto")
        if requested_geometry not in (None, "auto", geometry):
            raise ConfigurationError("Tracker geometry conflicts with the selected materialization.")
        args.geometry = geometry
        if edgetam_checkpoint(args) is not None:
            raise ConfigurationError("Materialized recordings do not support additional mask-guidance inference.")
        options = resolve_tracker_options(args)
        classes = getattr(args, "classes", None)
        self.classes = None if classes is None else tuple(int(value) for value in classes)
        spec = TrackerSpec(
            name=args.tracker,
            backend=getattr(args, "tracker_backend", "python"),
            geometry=geometry,
            per_class=bool(getattr(args, "per_class", False) or options.get("per_class", False)),
            class_ids=self.classes,
            options=component_options(options),
        )
        tracker = create_tracker(spec)
        requested = outputs or PipelineOutputs()
        self.load_embeddings = tracker.requirements.embeddings or requested.embeddings
        self.load_masks = tracker.requirements.masks or requested.masks
        if self.load_embeddings and not self.manifest.publish.embeddings:
            raise ConfigurationError(
                "This tracker requires embeddings; select a materialization containing embeddings."
            )
        if self.load_masks and not self.manifest.publish.masks:
            raise ConfigurationError("This tracker requires masks; select a materialization containing masks.")
        self.stream = CachedVisionDataset.stream_sequence(
            self.build, sequence_id=binding["sequence_id"], split=binding["split"],
            load_masks=self.load_masks, load_embeddings=self.load_embeddings,
        )
        if len(self.stream) != capture.frame_count:
            raise ConfigurationError("Materialization frame count differs from the imported recording.")
        if self.stream.sample_ids != tuple(row["sample_id"] for row in capture.frames):
            raise ConfigurationError("Materialization sample order differs from the imported recording.")
        self.iterator = iter(self.stream)
        self.index = 0
        self.class_map: dict[int, int] = {}
        self.names: dict[int, str] = {}
        for item in self.manifest.metadata.get("class_bridge", ()):
            source, target = item["dataset_id"], item["detector_id"]
            if type(source) is not int or type(target) is not int or min(source, target) < 0:
                raise ConfigurationError("Materialization has an invalid class bridge.")
            if source in self.class_map and self.class_map[source] != target:
                raise ConfigurationError("Materialization class bridge is not reversible.")
            self.class_map[source] = target
            self.names[target] = str(item.get("detector_name") or item["name"])
        self.has_class_bridge = bool(self.manifest.metadata.get("class_bridge"))
        _, _, _, tracker = profile_components(profiler, detector=None, segmentor=None, reid=None, tracker=tracker)
        self.pipeline = TrackingPipeline(
            detector=None, tracker=tracker,
            outputs=PipelineOutputs(masks=self.load_masks, embeddings=self.load_embeddings),
        )

    def detections(self, frame: Frame) -> Detections:
        """Pair one exact source sample with the platform session's frame identity."""
        if frame.frame_index != self.index or self.index >= self.capture.frame_count:
            raise ConfigurationError("Materialized recording frames must be consumed once, in order.")
        if not self.stream.source_is_current():
            raise ConfigurationError("Materialization artifacts changed during processing.")
        row = self.capture.frames[self.index]
        try:
            sample = next(self.iterator)
        except StopIteration:
            raise ConfigurationError("Materialization ended before the recording.") from None
        if (
            sample.sample_id != row["sample_id"]
            or sample.frame_index != row["source_frame_index"]
            or sample.timestamp_s != row["source_timestamp_s"]
            or sample.image_size != frame.image_size
            or not math.isclose(float(frame.timestamp_s), row["timestamp_s"], abs_tol=1e-9)
            or not math.isclose(
                row["timestamp_s"], sample.timestamp_s - self.capture.frames[0]["source_timestamp_s"], abs_tol=1e-9
            )
        ):
            raise ConfigurationError("Materialization sample does not match the recorded frame.")
        detections = sample.detections
        if self.load_embeddings and detections.embeddings is None:
            raise ConfigurationError("Cached embeddings are missing; perception inference is disabled for this input.")
        if self.load_masks and detections.masks is None:
            raise ConfigurationError("Cached masks are missing; perception inference is disabled for this input.")
        class_ids = detections.class_ids
        if self.has_class_bridge:
            values = class_ids.tolist()
            if any(value not in self.class_map for value in values):
                raise ConfigurationError("Materialization contains classes without a detector class mapping.")
            class_ids = torch.tensor([self.class_map[value] for value in values], dtype=torch.int64)
        detections = replace(detections, sample_id=frame.sample_id, class_ids=class_ids)
        if self.classes is not None:
            keep = torch.tensor([value in self.classes for value in class_ids.tolist()], dtype=torch.bool)
            detections = detections.select(keep.nonzero(as_tuple=True)[0])
        self.index += 1
        if self.index == self.capture.frame_count:
            if next(self.iterator, None) is not None:
                raise ConfigurationError("Materialization contains unexpected additional frames.")
            if not self.stream.source_is_current():
                raise ConfigurationError("Materialization artifacts changed during processing.")
        return detections

    def settings(self) -> dict[str, Any]:
        """Return the cached inference provenance, separate from tracker execution."""
        components = self.manifest.metadata.get("components", {})
        detector = _public_component(components.get("detector") or {})
        reid = _public_component(components.get("reid") or {}) if self.load_embeddings else None
        options = detector["options"]
        return {
            "input_mode": "materialized",
            "experiment": self.manifest.metadata.get("experiment_id"),
            "detector": detector["artifact"] or None,
            "reid": reid["artifact"] if reid else None,
            "conf": options.get("confidence"),
            "iou": options.get("iou"),
            "imgsz": options.get("image_size"),
            "materialization": {
                **self.capture.materialization,
                "detector": detector,
                "reid": reid,
                "embeddings_reused": self.load_embeddings,
                "masks_reused": self.load_masks,
                "class_mapping": "dataset_to_detector" if self.has_class_bridge else "identity",
            },
        }

    def close(self) -> None:
        """Release lazily opened Parquet readers after completion or interruption."""
        self.iterator.close()
