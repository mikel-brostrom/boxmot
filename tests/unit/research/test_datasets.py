"""MOT annotation validation and immutable recording-backed dataset assembly."""

from __future__ import annotations

from io import BytesIO

import pytest
from boxmot_platform.engine.config.recordings import RecordingsConfig
from boxmot_platform.engine.config.research import ResearchConfig
from boxmot_platform.recordings.store import RecordingStore
from boxmot_platform.research.datasets import ground_truth, prepare_dataset
from PIL import Image

from boxmot.utils.config import ConfigurationError


def recording(store: RecordingStore, *, name: str = "sequence", color: str = "red") -> dict:
    """Finalize two tiny source frames through the ordinary upload contract."""
    image = BytesIO()
    Image.new("RGB", (12, 16), color).save(image, format="JPEG")
    payload = image.getvalue()
    value = store.create({"name": name, "fps": 25, "files": [
        {"path": f"img1/{number:06d}.jpg", "size": len(payload)} for number in (1, 2)
    ]})
    for number in (0, 1):
        store.upload(value["id"], number, BytesIO(payload), len(payload))
    return store.complete(value["id"])


@pytest.fixture
def recordings(tmp_path):
    return RecordingStore(RecordingsConfig(enabled=True, root=str(tmp_path / "recordings")))


def dataset_body(recording_id, **sequence):
    return {"name": "MOT17", "sequences": [
        {"recording_id": recording_id, "name": "MOT17-01", "split": "train", **sequence},
    ]}


def test_gt_canonical_sorting_and_empty_annotation_set():
    value, count = ground_truth("2,2,1,2,3,4,1,1,1\n1,1,0,0,3,4,1,1,0.5", frame_count=2, maximum=1000)
    assert value == "1,1,0,0,3,4,1,1,0.5\n2,2,1,2,3,4,1,1,1\n"
    assert count == 2
    assert ground_truth("", frame_count=2, maximum=1000) == ("", 0)
    assert ground_truth(None, frame_count=2, maximum=1000) == (None, 0)


@pytest.mark.parametrize("value", [
    "1,1,0,0,3,4,1,1", "1,1,nan,0,3,4,1,1,1", "1,1,inf,0,3,4,1,1,1",
    "0,1,0,0,3,4,1,1,1", "3,1,0,0,3,4,1,1,1", "1.5,1,0,0,3,4,1,1,1",
    "1,0,0,0,3,4,1,1,1", "1,1,0,0,-1,4,1,1,1", "1,1,0,0,3,0,1,1,1",
    "1,1,0,0,3,4,2,1,1", "1,1,0,0,3,4,1,14,1", "1,1,0,0,3,4,1,1,1.1",
    "1,1,0,0,3,4,1,1,1\n1,1,0,0,3,4,1,1,1", "invalid", {},
])
def test_invalid_gt_rejected(value):
    with pytest.raises(ValueError):
        ground_truth(value, frame_count=2, maximum=1000)


def test_dataset_frames_are_hardlinks_and_gt_has_canonical_mot_layout(recordings, tmp_path):
    source = recording(recordings)
    staging = tmp_path / "dataset"
    staging.mkdir()
    manifest = prepare_dataset(dataset_body(source["id"], ground_truth="1,1,1,2,3,4,1,1,1"),
                               ResearchConfig(), recordings, staging)
    original = recordings.root / source["id"] / recordings.ready(source["id"])["frames"][0]["file"]
    linked = staging / "train/MOT17-01/img1/000001.jpg"
    assert original.stat().st_ino == linked.stat().st_ino
    assert not linked.is_symlink()
    assert (staging / "train/MOT17-01/gt/gt.txt").read_text() == "1,1,1,2,3,4,1,1,1\n"
    assert "frameRate=25" in (staging / "train/MOT17-01/seqinfo.ini").read_text()
    assert manifest["frame_count"] == 2
    assert manifest["sequences"][0]["has_ground_truth"] is True
    assert len(manifest["id"]) == 64
    assert manifest["id"] in str(manifest)


def test_identity_uses_content_annotations_and_splits_not_upload_ids(recordings, tmp_path):
    first, second = recording(recordings), recording(recordings)
    versions = []
    for index, (identity, gt) in enumerate(((first["id"], None), (second["id"], None), (second["id"], ""))):
        staging = tmp_path / f"dataset-{index}"
        staging.mkdir()
        versions.append(prepare_dataset(dataset_body(identity, ground_truth=gt), ResearchConfig(), recordings, staging))
    assert versions[0]["id"] == versions[1]["id"]
    assert versions[1]["id"] != versions[2]["id"]


@pytest.mark.parametrize("sequence", [
    {"name": "../../escape"}, {"name": "../"}, {"split": {}}, {"split": "../train"},
    {"recording_id": []}, {"recording_id": "../recording"}, {"extra": True},
])
def test_untrusted_sequence_paths_and_fields_are_rejected(recordings, tmp_path, sequence):
    source = recording(recordings)
    staging = tmp_path / "dataset"
    staging.mkdir()
    with pytest.raises(ValueError):
        body = dataset_body(source["id"])
        body["sequences"][0].update(sequence)
        prepare_dataset(body, ResearchConfig(), recordings, staging)


def test_source_symlink_rejected(recordings, tmp_path):
    source = recording(recordings)
    frame = recordings.root / source["id"] / recordings.ready(source["id"])["frames"][0]["file"]
    retained = tmp_path / "outside.jpg"
    frame.rename(retained)
    frame.symlink_to(retained)
    staging = tmp_path / "dataset"
    staging.mkdir()
    with pytest.raises(ValueError, match="unavailable"):
        prepare_dataset(dataset_body(source["id"]), ResearchConfig(), recordings, staging)


def test_dataset_bounds_apply_before_processing(recordings, tmp_path):
    source = recording(recordings)
    staging = tmp_path / "dataset"
    staging.mkdir()
    with pytest.raises(ValueError, match="frame count"):
        prepare_dataset(dataset_body(source["id"]), ResearchConfig(max_frames=1), recordings, staging)
    with pytest.raises(ValueError, match="total byte"):
        prepare_dataset(dataset_body(source["id"], ground_truth=" " * 20),
                        ResearchConfig(max_ground_truth_bytes=10), recordings, staging)


@pytest.mark.parametrize("kwargs", [
    {"enabled": "true"}, {"device": "0,1"}, {"inference_threads": True}, {"max_jobs": 0},
    {"max_jobs": 1}, {"max_trials": 1001}, {"allowed_experiments": ["../../file"]},
    {"mlflow_tracking_uri": "file:///tmp/mlflow"}, {"mlflow_tracking_uri": "https://user:secret@example.com"},
    {"mlflow_public_url": "https://example.com"}, {"mlflow_timeout_seconds": float("nan")},
    {"mlflow_token_env": "token-value"},
])
def test_research_config_rejects_unsafe_or_unbounded_settings(kwargs):
    with pytest.raises(ConfigurationError):
        ResearchConfig(**kwargs)


def test_research_config_is_opt_in_and_accepts_explicit_remote_mlflow():
    assert ResearchConfig().enabled is False
    config = ResearchConfig(allowed_experiments=["mot17/ablation-yolox-lmbn"],
                            mlflow_tracking_uri="http://mlflow:5000", mlflow_public_url="https://example.com/mlflow")
    assert config.allowed_experiments == ("mot17/ablation-yolox-lmbn",)
