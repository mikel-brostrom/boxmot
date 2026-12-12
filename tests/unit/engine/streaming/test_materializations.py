"""Cached platform runs preserve exact frame identity without perception inference."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from boxmot_platform.engine.streaming.materializations import MaterializedReplay
from boxmot_platform.engine.streaming.recordings import CaptureFinished, RecordingCapture
from PIL import Image

from boxmot.datasets.manifest import sha256_file
from boxmot.datasets.schema import EMBEDDINGS_ARTIFACT, INSTANCES_ARTIFACT, SAMPLES_ARTIFACT
from boxmot.datasets.storage import ParquetShardWriter
from boxmot.engine.materialization import BuildPlan, PublishOptions, StagePlan, finalize_build, fingerprint
from boxmot.engine.tracking.profiling import RuntimeProfiler
from boxmot.engine.tracking.sources import frame_from_bgr
from boxmot.utils.config import ConfigurationError


def build_recording(tmp_path: Path, *, embeddings: bool = True):
    """Publish two frames, including one empty detection batch, with aligned embeddings."""
    digest = "c" * 64
    detector = {
        "artifact": {"path": "/private/model.pt", "sha256": "d" * 64},
        "spec": {"artifact": "/private/model.pt", "backend": "fixture", "device": "cuda:0",
                 "precision": "fp32", "options": [["confidence", 0.01], ["image_size", [32, 32]]]},
    }
    plan = BuildPlan.create(
        build_root=tmp_path / "builds", dataset_name="fixture", box_type="aabb",
        source_fingerprint=digest, publish=PublishOptions(image_references=True, embeddings=embeddings),
        stages=(StagePlan.create("detect", component=detector), StagePlan.create("finalize")),
        metadata={"source_catalog_digest": digest,
                  "class_bridge": [{"dataset_id": 1, "detector_id": 0, "detector_name": "person"}],
                  "components": {"detector": detector, "reid": detector}},
    )
    plan.staging_root.mkdir(parents=True)
    writer = ParquetShardWriter(plan.staging_root, box_type="aabb")
    rows = [{"sample_id": f"sample-{index}", "split": "train", "sequence_id": "seq",
             "frame_index": index + 10, "timestamp_s": 4 + index / 2,
             "image_ref": f"{index}.png", "height": 32, "width": 32} for index in range(2)]
    writer.write(SAMPLES_ARTIFACT, rows, shard_index=0)
    instance_id = f"{plan.build_id}:sample-0:0"
    writer.write(INSTANCES_ARTIFACT, [{
        "sample_id": "sample-0", "instance_id": instance_id, "detection_index": 0,
        "x1": 1.0, "y1": 1.0, "x2": 20.0, "y2": 30.0, "score": 0.9, "class_id": 1,
    }], shard_index=0)
    metadata = None
    if embeddings:
        metadata = {"encoder_fingerprint": fingerprint("fixture"), "dim": 3}
        writer.write(EMBEDDINGS_ARTIFACT, [{
            "sample_id": "sample-0", "instance_id": instance_id, **metadata, "values": [1.0, 0.0, 0.0],
        }], shard_index=0, embedding_dim=3)
    build = finalize_build(plan, embedding_metadata=metadata)
    directory = tmp_path / "recordings" / ("a" * 32)
    directory.mkdir(parents=True)
    frames = []
    for index, row in enumerate(rows):
        filename = f"{index:06d}.png"
        Image.new("RGB", (32, 32), (index, 20, 200)).save(directory / filename)
        frames.append({"file": filename, "timestamp_s": index / 2, "sample_id": row["sample_id"],
                       "sha256": sha256_file(directory / filename), "source_frame_index": row["frame_index"],
                       "source_timestamp_s": row["timestamp_s"]})
    manifest = {
        "id": directory.name, "name": "Cached sequence", "fps": 2, "frames": frames,
        "frame_count": 2, "duration_s": 1, "width": 32, "height": 32,
        "materialization": {"build_id": build.name, "sequence_id": "seq", "split": "train",
                            "manifest_sha256": sha256_file(build / "manifest.json"),
                            "source_catalog_digest": digest},
    }
    (directory / "manifest.json").write_text(json.dumps(manifest))
    return build, directory, manifest


def args(tracker="bytetrack"):
    """Use experiment-like perception settings deliberately unrelated to fixture cache."""
    return SimpleNamespace(
        tracker=tracker, tracker_backend="python", geometry="aabb", classes=[0], per_class=False,
        device="cpu", detector="should-not-load", reid="should-not-load", conf=0.8, imgsz=[320, 320],
    )


def open_replay(build, directory, *, tracker="bytetrack"):
    capture = RecordingCapture(directory.parent, directory.name, max_frame_bytes=32 * 32 * 3)
    replay = MaterializedReplay(build.parent, capture, args(tracker), profiler=RuntimeProfiler())
    return capture, replay


def next_frame(capture):
    captured = capture.next()
    return frame_from_bgr(
        captured.image, sample_id=f"session:{captured.index}", sequence_id="session",
        frame_index=captured.index, timestamp_s=captured.timestamp_s, source_uri="recording:fixture",
    )


@pytest.mark.parametrize("tracker", ["bytetrack", "botsort"])
def test_cached_sequence_tracks_empty_frames_and_maps_classes_without_loading_models(tmp_path, monkeypatch, tracker):
    build, directory, _ = build_recording(tmp_path)
    for target in (
        "boxmot.engine.tracking.workflow.create_detector", "boxmot.engine.tracking.workflow.create_reid_encoder",
        "boxmot.reid.create_reid_encoder", "boxmot.detectors.create_detector",
    ):
        monkeypatch.setattr(target, lambda *_args, **_kwargs: pytest.fail("Perception model loaded for cached input"))
    capture, replay = open_replay(build, directory, tracker=tracker)
    assert replay.pipeline.detector is replay.pipeline.reid is None
    assert replay.names == {0: "person"}
    frame = next_frame(capture)
    detections = replay.detections(frame)
    assert detections.sample_id == "session:0" and detections.class_ids.tolist() == [0]
    assert detections.instance_ids == (f"{build.name}:sample-0:0",)
    if tracker == "botsort":
        assert torch.equal(detections.embeddings, torch.tensor([[1.0, 0.0, 0.0]]))
    else:
        assert detections.embeddings is None
    result = replay.pipeline.step_detections(frame, detections)
    assert len(result.tracks) == 1 and result.tracks.class_ids.tolist() == [0]
    frame = next_frame(capture)
    detections = replay.detections(frame)
    assert len(detections) == 0
    replay.pipeline.step_detections(frame, detections)
    with pytest.raises(CaptureFinished):
        capture.next()
    provenance = replay.settings()
    assert provenance["input_mode"] == "materialized"
    assert provenance["detector"] == "model.pt" and provenance["conf"] == 0.01
    assert provenance["imgsz"] == (32, 32)
    assert provenance["materialization"]["detector"]["device"] == "cuda:0"
    assert provenance["materialization"]["embeddings_reused"] == (tracker == "botsort")
    assert "/private" not in json.dumps(provenance)
    replay.close()


def test_detection_only_build_runs_bytetrack_but_refuses_missing_required_embeddings(tmp_path):
    build, directory, _ = build_recording(tmp_path, embeddings=False)
    capture, replay = open_replay(build, directory)
    frame = next_frame(capture)
    assert len(replay.pipeline.step_detections(frame, replay.detections(frame)).tracks) == 1
    replay.close()
    with pytest.raises(ConfigurationError, match="requires embeddings"):
        open_replay(build, directory, tracker="botsort")


@pytest.mark.parametrize("damage", ["manifest", "artifact", "sample_order", "source_catalog"])
def test_replay_rejects_changed_build_or_binding_before_tracking(tmp_path, damage):
    build, directory, manifest = build_recording(tmp_path)
    if damage == "manifest":
        with (build / "manifest.json").open("a") as stream:
            stream.write(" ")
    elif damage == "artifact":
        shard = next((build / "instances").rglob("*.parquet"))
        with shard.open("ab") as stream:
            stream.write(b"changed")
    elif damage == "sample_order":
        manifest["frames"][0]["sample_id"] = "unexpected-sample"
    else:
        manifest["materialization"]["source_catalog_digest"] = "b" * 64
    (directory / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(ConfigurationError):
        open_replay(build, directory)


@pytest.mark.parametrize("field,value", [("source_frame_index", 99), ("source_timestamp_s", 9.0)])
def test_replay_rejects_frame_identity_or_timing_mismatch(tmp_path, field, value):
    build, directory, manifest = build_recording(tmp_path)
    manifest["frames"][0][field] = value
    (directory / "manifest.json").write_text(json.dumps(manifest))
    capture, replay = open_replay(build, directory)
    with pytest.raises(ConfigurationError, match="does not match"):
        replay.detections(next_frame(capture))
    replay.close()


def test_replay_rejects_source_image_replacement_and_artifact_changes_mid_run(tmp_path):
    build, directory, _ = build_recording(tmp_path)
    capture, replay = open_replay(build, directory)
    frame = next_frame(capture)
    replay.pipeline.step_detections(frame, replay.detections(frame))
    Image.new("RGB", (32, 32), (0, 0, 0)).save(directory / "000001.png")
    with pytest.raises(ConfigurationError, match="frame 2"):
        capture.next()
    shard = next((build / "instances").rglob("*.parquet"))
    shard.touch()
    frame = replace(frame, sample_id="session:1", frame_index=1, timestamp_s=0.5)
    with pytest.raises(ConfigurationError, match="artifacts changed"):
        replay.detections(frame)
    replay.close()
