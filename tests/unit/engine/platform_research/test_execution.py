"""Research adapters exercise real catalog, materialization, replay and metrics."""

from __future__ import annotations

import copy
import json
from dataclasses import asdict
from pathlib import Path

import cv2
import numpy as np
import pytest
import torch
import yaml
from boxmot_platform.engine.research.execution import contained_path, execute_job, prepare_inputs


@pytest.fixture
def research_case(tmp_path: Path):
    root = tmp_path / "research"
    dataset_id = "a" * 64
    path = root / "datasets" / dataset_id
    sequence = path / "train" / "sequence"
    (sequence / "img1").mkdir(parents=True)
    (sequence / "gt").mkdir()
    for frame in range(1, 7):
        assert cv2.imwrite(str(sequence / "img1" / f"{frame:06d}.png"), np.zeros((32, 48, 3), dtype=np.uint8))
    (sequence / "gt" / "gt.txt").write_text(
        "".join(f"{frame},1,2,3,10,20,1,1,1\n" for frame in range(1, 7)),
        encoding="utf-8",
    )
    (sequence / "seqinfo.ini").write_text(
        "[Sequence]\nname=sequence\nimDir=img1\nframeRate=10\nseqLength=6\nimWidth=48\nimHeight=32\nimExt=.png\n",
        encoding="utf-8",
    )
    experiment = tmp_path / "test-experiment.yaml"
    experiment.write_text(
        yaml.safe_dump(
            {
                "dataset": {"ref": "mot17", "split": "train"},
                "detector": {"ref": "yolo26n", "checkpoint": "default"},
                "evaluation": {"class_map": {"pedestrian": "person"}},
            }
        ),
        encoding="utf-8",
    )
    manifest = {
        "id": dataset_id,
        "name": "fixture",
        "splits": ["train"],
        "sequences": [{"name": "sequence", "split": "train", "frame_count": 6, "ground_truth_sha256": "b" * 64}],
    }
    dataset = {"id": dataset_id, "name": "fixture", "path": str(path), "manifest": manifest}
    job = {
        "id": "c" * 32,
        "dataset_id": dataset_id,
        "kind": "materialize",
        "state": "running",
        "settings": {"experiment": str(experiment), "tracker": "bytetrack", "split": "train", "seed": 0},
    }
    return root, dataset, job


def test_snapshot_preserves_authored_perception_and_contains_dataset(research_case):
    from boxmot.datasets.config import resolve_dataset_storage_root
    from boxmot.engine.config.experiments import resolve_experiment_config

    root, dataset, job = research_case
    directory, path = prepare_inputs(job, dataset, root)
    resolved = resolve_experiment_config(path)
    assert resolved["detector"]["ref"] == "yolo26n"
    assert resolved["detector"]["image_size"] == [640, 640]
    assert resolve_dataset_storage_root(resolved["dataset"], root / "datasets") == Path(dataset["path"])
    assert json.loads((directory / "dataset-manifest.json").read_text()) == dataset["manifest"]


@pytest.mark.parametrize("kind", ["evaluate", "tune"])
def test_missing_annotations_rejected_before_execution(research_case, kind):
    root, dataset, job = research_case
    job["kind"] = kind
    dataset["manifest"]["sequences"][0]["ground_truth_sha256"] = None
    with pytest.raises(ValueError, match="ground truth"):
        prepare_inputs(job, dataset, root)


@pytest.mark.parametrize("path", ["../escape", "/etc/passwd", ""])
def test_artifact_paths_are_contained(tmp_path, path):
    with pytest.raises(ValueError):
        contained_path(tmp_path, path)


def test_materialize_reuse_and_real_bytetrack_evaluation(research_case, monkeypatch):
    from boxmot.detectors import DetectorCapabilities, DetectorSpec
    from boxmot.engine.eval import catalog_cache, evaluator, motmetrics
    from boxmot.engine.materialization import workflow
    from boxmot.engine.materialization.stages import detect
    from boxmot.structures import Boxes, Detections

    root, dataset, job = research_case
    calls = []

    class Detector:
        capabilities = DetectorCapabilities()

        def predict(self, frames):
            calls.extend(frame.sample_id for frame in frames)
            return [
                Detections(
                    sample_id=frame.sample_id,
                    geometry=Boxes(torch.tensor([[2.0, 3.0, 12.0, 23.0]])),
                    scores=torch.tensor([0.95]),
                    class_ids=torch.tensor([0]),
                )
                for frame in frames
            ]

    spec = DetectorSpec("fixture", device="cpu")
    provenance = {"spec": asdict(spec)}
    for module in (workflow, evaluator):
        monkeypatch.setattr(module, "resolve_detector_spec", lambda *a, **k: (spec, provenance))
    for module in (workflow, catalog_cache):
        monkeypatch.setattr(module, "default_source_metadata_cache_path", lambda _: root / "source-cache.json")
    monkeypatch.setattr(workflow, "detector_capabilities", lambda _: DetectorCapabilities())
    monkeypatch.setattr(detect, "create_detector", lambda _: Detector())
    monkeypatch.setattr(detect, "_WORKER_DETECTORS", {})
    monkeypatch.setattr(motmetrics, "_metric_worker_count", lambda _: 1)
    first = execute_job(job, dataset, root=root, config={"device": "cpu"})
    assert len(calls) == 6
    assert first["reused"] is False
    again = {**job, "id": "d" * 32}
    second = execute_job(again, dataset, root=root, config={"device": "cpu"})
    assert second["build_id"] == first["build_id"]
    assert second["reused"] is True
    assert len(calls) == 6
    evaluation = {**job, "id": "e" * 32, "kind": "evaluate"}
    dependency = {**job, "state": "succeeded", "result": first}
    result = execute_job(evaluation, dataset, root=root, config={"device": "cpu"}, dependency=dependency)
    assert result["metrics"]["HOTA"] == pytest.approx(100)
    assert result["metrics"]["IDF1"] == pytest.approx(100)
    assert result["profile"]["tracker"] == "bytetrack"
    assert result["profile"]["imgsz"] == [640, 640]
    assert result["profile"]["tracker_parameters"]["track_thresh"] == 0.6
    assert result["build_id"] == first["build_id"]
    wrong = copy.deepcopy(dependency)
    wrong["settings"]["split"] = "val"
    with pytest.raises(ValueError, match="exact dataset"):
        execute_job(evaluation, dataset, root=root, config={}, dependency=wrong)
