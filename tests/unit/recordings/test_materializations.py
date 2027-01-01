"""Mounted caches become recorded inputs only after source and artifact verification."""

from __future__ import annotations

import json
import shutil
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, nullcontext
from dataclasses import replace
from pathlib import Path
from threading import Event
from uuid import uuid4

import pytest
from boxmot_platform.attributes.database import SCHEMA_VERSION, ensure_schema
from boxmot_platform.engine.config.recordings import RecordingsConfig
from boxmot_platform.recordings.materializations import MaterializationStore
from boxmot_platform.recordings.store import RecordingConflict, RecordingStore, _write_json
from PIL import Image

from boxmot.datasets.manifest import DatasetManifest, sha256_file
from boxmot.datasets.schema import (
    EMBEDDINGS_ARTIFACT,
    INSTANCES_ARTIFACT,
    INSTANCES_PATH,
    SAMPLES_ARTIFACT,
    SAMPLES_PATH,
)
from boxmot.datasets.storage import ParquetShardWriter, artifact_files
from boxmot.engine.config.experiments import resolve_experiment_config
from boxmot.engine.materialization import BuildPlan, PublishOptions, StagePlan, finalize_build
from boxmot.engine.materialization.catalog import catalog_mot_dataset
from boxmot.utils.config import ConfigurationError


@pytest.fixture(autouse=True)
def optional_import_database_lock(request, monkeypatch):
    """Keep pure fixture imports local; PostgreSQL tests exercise the real session fence."""
    if "attribute_database" not in request.fixturenames:
        monkeypatch.setattr(MaterializationStore, "_import_lock", lambda *_args: nullcontext())


def build_fixture(
    tmp_path: Path, *, alter_sample: bool = False, timestamps: tuple[float, ...] = (5., 5.5),
    irregular_second: bool = False, embeddings: bool = False, detection_counts: tuple[int, ...] | None = None,
) -> tuple[Path, Path, Path]:
    """Publish real tiny Parquet artifacts against a real authored MOT catalog."""
    data = tmp_path / "datasets"
    for sequence in ("demo-a", "demo-b"):
        sequence_timestamps = (
            (*timestamps[:-1], timestamps[-1] + .2)
            if irregular_second and sequence == "demo-b" else timestamps
        )
        root = data / "MOT17" / "ablation" / sequence
        (root / "img1").mkdir(parents=True)
        (root / "seqinfo.ini").write_text(
            f"[Sequence]\nframeRate=2\nseqLength={len(timestamps)}\nimWidth=8\nimHeight=6\n",
        )
        (root / "timestamps.csv").write_text("frame_id,timestamp_s\n" + "".join(
            f"{index},{timestamp:g}\n" for index, timestamp in enumerate(sequence_timestamps, start=1)
        ))
        for index in range(1, len(timestamps) + 1):
            color = "red" if index == 1 else "blue"
            Image.new("RGB", (8, 6), color=color).save(root / "img1" / f"{index:06d}.jpg")
    experiment = resolve_experiment_config("mot17/ablation-yolox-lmbn")
    catalog = catalog_mot_dataset(experiment["dataset"], data_root=data)
    detect = StagePlan.create("detect", component={"id": "fixture"})
    stages = [detect]
    if embeddings:
        stages.append(StagePlan.create("embed", depends_on=("detect",), upstream_fingerprints=(detect.fingerprint,)))
    dependency = stages[-1]
    stages.append(StagePlan.create("finalize", depends_on=(dependency.name,),
                                  upstream_fingerprints=(dependency.fingerprint,)))
    plan = BuildPlan.create(
        build_root=tmp_path / "builds", dataset_name="mot17", box_type="aabb",
        source_fingerprint=catalog.fingerprint, publish=PublishOptions(image_references=True, embeddings=embeddings),
        stages=tuple(stages), metadata={
            **catalog.metadata, "experiment_id": "mot17-ablation-yolox-lmbn",
            "components": {
                "detector": {"artifact": {"path": "/private/models/fixture-detector.pt"}},
                "reid": {"artifact": {"path": "/private/models/fixture-encoder.pt"}} if embeddings else None,
            },
        },
    )
    plan.staging_root.mkdir(parents=True)
    writer = ParquetShardWriter(plan.staging_root, box_type="aabb")
    rows = [{"sample_id": sample.sample_id, "split": sample.split, "sequence_id": sample.sequence_id,
             "frame_index": sample.frame_index, "timestamp_s": sample.timestamp_s,
             "image_ref": sample.image_ref, "height": sample.image_size[0], "width": sample.image_size[1]}
            for sample in catalog.samples]
    if alter_sample:
        rows[0]["timestamp_s"] = 4.75
    writer.write(SAMPLES_ARTIFACT, rows, shard_index=0)
    instances = [
        {"instance_id": f"{plan.build_id}:{sample.sample_id}:{index}", "sample_id": sample.sample_id,
         "detection_index": index, "x1": 0., "y1": 0., "x2": 4., "y2": 5., "score": .9, "class_id": 1}
        for position, sample in enumerate(catalog.samples)
        for index in range(detection_counts[position] if detection_counts is not None else 1)
    ]
    writer.write(INSTANCES_ARTIFACT, instances, shard_index=0)
    embedding_metadata = {"encoder_fingerprint": "e" * 64, "dim": 3} if embeddings else None
    if embeddings:
        writer.write(EMBEDDINGS_ARTIFACT, [
            {"sample_id": row["sample_id"], "instance_id": row["instance_id"],
             "encoder_fingerprint": "e" * 64, "dim": 3, "values": [1., 0., 0.]} for row in instances
        ], shard_index=0, embedding_dim=3, encoder_fingerprint="e" * 64)
    output = finalize_build(plan, embedding_metadata=embedding_metadata)
    return output, data, data / "MOT17" / "ablation" / "demo-a" / "img1" / "000001.jpg"


@pytest.fixture
def workspace(tmp_path, monkeypatch):
    build, data, source = build_fixture(tmp_path)
    config = RecordingsConfig(enabled=True, root=str(tmp_path / "recordings"),
                              materializations_root=str(build.parent), materialization_data_root=str(data))
    recordings = RecordingStore(config)
    store = MaterializationStore(config, recordings)
    bindings = []

    def save_binding(self, manifest, value, _db):
        bindings.append((manifest.build_id, value["materialization"]))
        _write_json(self.recordings.root / value["id"] / "manifest.json", value)

    monkeypatch.setattr(MaterializationStore, "_save_binding", save_binding)
    return store, recordings, build, source, bindings


def test_list_does_not_hash_sources_and_import_preserves_exact_cached_identity(workspace, monkeypatch):
    store, recordings, build, source, bindings = workspace
    with monkeypatch.context() as patch:
        patch.setattr(store, "_catalog", lambda *_: pytest.fail("Listing must not hash original sources."))
        listed = store.list()
    assert listed[0]["build_id"] == build.name
    assert listed[0]["has_embeddings"] is False
    assert listed[0]["sequences"] == [
        {"sequence_id": name, "split": "ablation", "frame_count": 2, "fps": 2., "width": 8, "height": 6,
         "available": True, "recording_id": None}
        for name in ("demo-a", "demo-b")
    ]
    result = store.import_sequence(build.name, "demo-a", "ablation")
    value = recordings.ready(result["id"])
    assert value["fps"] == 2
    assert value["duration_s"] == 1
    assert value["frames"][0] == {
        "file": "000000.jpg", "timestamp_s": 0., "source_timestamp_s": 5., "source_frame_index": 0,
        "sample_id": "ablation:demo-a:0", "sha256": sha256_file(source),
    }
    assert value["frames"][1]["timestamp_s"] == .5
    assert value["materialization"]["manifest_sha256"] == sha256_file(build / "manifest.json")
    assert bindings[0][0] == build.name
    source.unlink()
    assert recordings.frame(result["id"], 0)[1] == "image/jpeg"
    assert len(recordings.list()) == 1
    store.close()


def test_repeated_import_reuses_ready_source_without_hashing_or_copying(workspace, monkeypatch):
    from boxmot_platform.recordings import materializations

    store, recordings, build, source, _bindings = workspace
    first = store.import_sequence(build.name, "demo-a", "ablation")
    original = recordings.frame(first["id"], 0)
    source.unlink()
    monkeypatch.setattr(store, "_catalog", lambda *_: pytest.fail("Reuse must not inspect original source data."))
    monkeypatch.setattr(recordings, "create", lambda *_: pytest.fail("Reuse must not reserve another image copy."))
    monkeypatch.setattr(materializations, "validate_published_build",
                        lambda *_a, **_kw: pytest.fail("No payload hashes."))
    second = store.import_sequence(build.name, "demo-a", "ablation")
    assert first == second
    assert recordings.frame(second["id"], 0) == original
    assert len(recordings.list()) == 1


def test_reopened_store_reuses_existing_recording_at_full_capacity(workspace, monkeypatch):
    store, recordings, build, source, _bindings = workspace
    first = store.import_sequence(build.name, "demo-a", "ablation")
    store.close()
    source.unlink()
    config = replace(store.config, max_recordings=1)
    reopened = MaterializationStore(config, RecordingStore(config))
    monkeypatch.setattr(reopened, "_catalog", lambda *_: pytest.fail("Reopening must retain imported identity."))
    assert reopened.import_sequence(build.name, "demo-a", "ablation") == first
    assert len(recordings.list()) == 1


def test_deleted_unused_materialization_can_be_imported_again(workspace):
    store, recordings, build, _source, _bindings = workspace
    first = store.import_sequence(build.name, "demo-a", "ablation")
    recordings.delete(first["id"])
    assert all(sequence["recording_id"] is None for sequence in store.list()[0]["sequences"])
    second = store.import_sequence(build.name, "demo-a", "ablation")
    assert first["id"] != second["id"]
    assert len(recordings.list()) == 1


def test_existing_duplicate_sources_remain_intact_and_oldest_is_reused(workspace):
    store, recordings, build, _source, _bindings = workspace
    first = store.import_sequence(build.name, "demo-a", "ablation")
    value = recordings.ready(first["id"])
    duplicate = uuid4().hex
    shutil.copytree(recordings.root / first["id"], recordings.root / duplicate)
    value.update(id=duplicate, created_at_unix_s=value["created_at_unix_s"] - 1)
    _write_json(recordings.root / duplicate / "manifest.json", value)
    assert store.import_sequence(build.name, "demo-a", "ablation")["id"] == duplicate
    assert store.list()[0]["sequences"][0]["recording_id"] == duplicate
    assert {item["id"] for item in recordings.list()} == {first["id"], duplicate}
    # Equal creation times use the immutable recording ID as a stable tiebreaker.
    value["created_at_unix_s"] = first["created_at_unix_s"]
    _write_json(recordings.root / duplicate / "manifest.json", value)
    assert store.import_sequence(build.name, "demo-a", "ablation")["id"] == min(first["id"], duplicate)


def test_reuse_identity_includes_sequence_split_and_build(workspace, tmp_path):
    store, recordings, build, _source, _bindings = workspace
    first = store.import_sequence(build.name, "demo-a", "ablation")
    other_sequence = store.import_sequence(build.name, "demo-b", "ablation")
    assert other_sequence["id"] != first["id"]
    with pytest.raises(KeyError, match="Unknown materialization sequence"):
        store.import_sequence(build.name, "demo-a", "another-split")
    other_build, _data, _image = build_fixture(tmp_path / "other-build", embeddings=True)
    shutil.copytree(other_build, build.parent / other_build.name)
    different_perception = store.import_sequence(other_build.name, "demo-a", "ablation")
    assert different_perception["id"] not in {first["id"], other_sequence["id"]}
    assert len(recordings.list()) == 3


def test_listing_scans_ready_recordings_once_and_only_hashes_small_manifests(workspace, monkeypatch):
    from boxmot_platform.recordings import materializations

    store, recordings, build, _source, _bindings = workspace
    first = store.import_sequence(build.name, "demo-a", "ablation")
    scan, scans, hashes = store._retained_materializations, [], []

    def retained():
        scans.append(True)
        return scan()

    def metadata_hash(path):
        assert path.name == "manifest.json"
        hashes.append(path)
        return sha256_file(path)

    monkeypatch.setattr(store, "_retained_materializations", retained)
    monkeypatch.setattr(materializations, "sha256_file", metadata_hash)
    monkeypatch.setattr(store, "_catalog", lambda *_: pytest.fail("Listing must not hash source images."))
    sequences = store.list()[0]["sequences"]
    assert len(scans) == len(hashes) == 1
    assert [sequence["recording_id"] for sequence in sequences] == [first["id"], None]
    assert len(recordings.list()) == 1


@pytest.mark.parametrize("changed", ["build", "binding"])
def test_reuse_rejects_changed_immutable_manifest_without_creating_another_copy(workspace, changed):
    store, recordings, build, _source, _bindings = workspace
    first = store.import_sequence(build.name, "demo-a", "ablation")
    if changed == "build":
        path = build / "manifest.json"
        value = json.loads(path.read_text())
        value["metadata"]["changed"] = True
    else:
        path = recordings.root / first["id"] / "manifest.json"
        value = recordings.ready(first["id"])
        value["materialization"]["manifest_sha256"] = "f" * 64
    _write_json(path, value)
    with pytest.raises(ValueError, match="immutable builds"):
        store.import_sequence(build.name, "demo-a", "ablation")
    assert len(recordings.list()) == 1
    assert store.list()[0]["sequences"][0]["recording_id"] is None


def test_source_changed_same_names_and_dimensions_is_rejected(workspace):
    store, recordings, build, source, bindings = workspace
    Image.new("RGB", (8, 6), color="green").save(source)
    with pytest.raises(ValueError, match="dataset has changed"):
        store.import_sequence(build.name, "demo-a", "ablation")
    assert not recordings.list()
    assert not bindings


def test_source_change_after_catalog_validation_is_rejected(workspace, monkeypatch):
    store, recordings, build, source, bindings = workspace
    original = store._catalog

    def catalog_then_change(manifest):
        result = original(manifest)
        Image.new("RGB", (8, 6), color="green").save(source)
        return result

    monkeypatch.setattr(store, "_catalog", catalog_then_change)
    with pytest.raises(ValueError, match="source frame changed"):
        store.import_sequence(build.name, "demo-a", "ablation")
    assert not recordings.list()
    assert not bindings


def test_corrupt_artifact_is_rejected_before_copying_or_catalog_write(workspace):
    store, recordings, build, _source, bindings = workspace
    shard = artifact_files(build / INSTANCES_PATH)[0]
    with shard.open("ab") as stream:
        stream.write(b"corrupt")
    with pytest.raises(ValueError):
        store.import_sequence(build.name, "demo-a", "ablation")
    assert not recordings.list()
    assert not bindings


def test_canonical_samples_must_match_source_catalog(tmp_path, monkeypatch):
    build, data, _ = build_fixture(tmp_path, alter_sample=True)
    config = RecordingsConfig(enabled=True, root=str(tmp_path / "recordings"),
                              materializations_root=str(build.parent), materialization_data_root=str(data))
    recordings = RecordingStore(config)
    store = MaterializationStore(config, recordings)
    monkeypatch.setattr(store, "_save_binding", lambda *_: pytest.fail("Unverified samples must not be cataloged."))
    with pytest.raises(ValueError, match="samples no longer match"):
        store.import_sequence(build.name, "demo-a", "ablation")
    assert not recordings.list()


def test_nonuniform_capture_timestamps_are_rejected_before_import(tmp_path):
    build, data, _ = build_fixture(tmp_path, timestamps=(5., 5.5, 6.2))
    config = RecordingsConfig(enabled=True, root=str(tmp_path / "recordings"),
                              materializations_root=str(build.parent), materialization_data_root=str(data))
    recordings = RecordingStore(config)
    store = MaterializationStore(config, recordings)
    assert store.list()[0]["available"] is False
    assert store.list()[0]["sequences"][0]["error"] == (
        "Platform playback requires uniformly spaced materialized frame timestamps."
    )
    with pytest.raises(ValueError, match="uniformly spaced"):
        store.import_sequence(build.name, "demo-a", "ablation")
    assert not recordings.list()


def test_unsupported_sequence_does_not_hide_runnable_sequences(tmp_path):
    build, data, _ = build_fixture(tmp_path, timestamps=(5., 5.5, 6.), irregular_second=True)
    config = RecordingsConfig(enabled=True, root=str(tmp_path / "recordings"),
                              materializations_root=str(build.parent), materialization_data_root=str(data))
    store = MaterializationStore(config, RecordingStore(config))
    result = store.list()[0]
    assert result["available"] is True
    assert result["sequences"][0]["available"] is True
    assert result["sequences"][0]["fps"] == 2
    assert result["sequences"][1]["available"] is False
    assert result["sequences"][1]["fps"] is None
    assert "uniformly spaced" in result["sequences"][1]["error"]


@pytest.mark.parametrize("where", ["build", "artifact", "source"])
def test_symlink_sources_or_artifacts_are_rejected(workspace, where):
    store, recordings, build, source, _ = workspace
    selected = build if where == "build" else build / SAMPLES_PATH if where == "artifact" else source
    renamed = selected.with_name(selected.name + "-original")
    selected.rename(renamed)
    selected.symlink_to(renamed)
    with pytest.raises(ValueError, match="symbolic links"):
        store.import_sequence(build.name, "demo-a", "ablation")
    assert not recordings.list()


def test_db_failure_before_publication_removes_copied_files_and_releases_capacity(workspace, monkeypatch):
    store, recordings, build, _source, _ = workspace

    def failed_binding(_manifest, value, _db):
        assert (recordings.root / value["id"] / "000000.jpg").is_file()
        assert not (recordings.root / value["id"] / "manifest.json").exists()
        raise RuntimeError("database unavailable")

    monkeypatch.setattr(store, "_save_binding", failed_binding)
    with pytest.raises(RuntimeError, match="database unavailable"):
        store.import_sequence(build.name, "demo-a", "ablation")
    assert not list(recordings.root.iterdir())
    assert store._imports.acquire(blocking=False)
    store._imports.release()


def test_import_respects_existing_upload_and_storage_budgets(workspace):
    store, recordings, build, _source, _ = workspace
    recordings.config = replace(recordings.config, max_recordings=1)
    store.import_sequence(build.name, "demo-a", "ablation")
    with pytest.raises(RecordingConflict, match="storage is full"):
        store.import_sequence(build.name, "demo-b", "ablation")
    assert len(recordings.list()) == 1


@pytest.mark.parametrize("identity", ["../escape", "/etc/passwd", "a" * 63, None])
def test_no_http_supplied_paths(workspace, identity):
    with pytest.raises(ValueError, match="build ID"):
        workspace[0].import_sequence(identity, "demo-a", "ablation")


def test_invalid_builds_have_bounded_unavailable_listing(workspace):
    store, _recordings, build, _source, _ = workspace
    (build / "manifest.json").write_text("{broken")
    assert store.list() == [{"build_id": build.name, "sequences": [], "available": False,
                             "error": "Build metadata is unavailable or invalid (ManifestError)."}]


def statistics_workspace(tmp_path, **options):
    build, data, _source = build_fixture(tmp_path, **options)
    config = RecordingsConfig(enabled=True, root=str(tmp_path / "recordings"),
                              materializations_root=str(build.parent), materialization_data_root=str(data))
    return MaterializationStore(config, RecordingStore(config)), build


@pytest.mark.parametrize("embeddings", [False, True])
def test_statistics_count_empty_frames_sequences_and_metadata_without_vectors(tmp_path, monkeypatch, embeddings):
    import pyarrow.parquet as pq
    from boxmot_platform.recordings import materializations

    store, build = statistics_workspace(tmp_path, embeddings=embeddings, detection_counts=(0, 2, 1, 0))
    original = pq.ParquetFile.iter_batches
    scanned = []

    def projected_batches(parquet, *args, **kwargs):
        assert "values" not in parquet.schema_arrow.names, "Statistics must never scan embedding values."
        if "instance_id" in parquet.schema_arrow.names:
            assert kwargs["columns"] == ["sample_id"]
        assert kwargs["batch_size"] <= 4096
        scanned.append(tuple(kwargs["columns"]))
        yield from original(parquet, *args, **kwargs)

    monkeypatch.setattr(pq.ParquetFile, "iter_batches", projected_batches)
    monkeypatch.setattr(pq.ParquetFile, "read", lambda *_a, **_kw: pytest.fail("Use projected bounded batches."))
    monkeypatch.setattr(materializations, "sha256_file", lambda *_a: pytest.fail("Statistics must not hash payloads."))
    monkeypatch.setattr(store, "_catalog", lambda *_a: pytest.fail("Statistics must not read original sources."))
    value = store.statistics(build.name)
    manifest = DatasetManifest.load(build)
    assert value["build_id"] == build.name
    assert value["created_at"] == manifest.created_at
    assert (value["frame_count"], value["detection_count"], value["empty_frame_count"],
            value["max_detections_per_frame"], value["mean_detections_per_frame"]) == (4, 3, 2, 2, .75)
    assert value["embedding_count"] == (3 if embeddings else 0)
    assert value["embedding_dimension"] == (3 if embeddings else None)
    assert value["artifact_sizes"]["masks"] == 0
    assert value["artifact_sizes"]["embeddings"] == (manifest.artifact("embeddings").size_bytes if embeddings else 0)
    assert value["artifact_sizes"]["detections"] == manifest.artifact("instances").size_bytes
    assert value["cache_size_bytes"] == sum(artifact.size_bytes for artifact in manifest.artifacts)
    assert value["detector"] == "fixture-detector.pt"
    assert value["reid"] == ("fixture-encoder.pt" if embeddings else None)
    assert "/private" not in json.dumps(value)
    first, second = value["sequences"]
    assert (first["sequence_id"], first["split"], first["frame_count"], first["detection_count"],
            first["mean_detections_per_frame"], first["empty_frame_count"], first["max_detections_per_frame"],
            first["duration_s"], first["fps"], first["width"], first["height"], first["available"]) == (
                "demo-a", "ablation", 2, 2, 1., 1, 2, 1., 2., 8, 6, True,
            )
    assert (second["detection_count"], second["mean_detections_per_frame"],
            second["empty_frame_count"], second["max_detections_per_frame"]) == (1, .5, 1, 1)
    assert scanned


def test_statistics_keep_nonuniform_sequences_with_counts_but_no_playback_duration(tmp_path):
    store, build = statistics_workspace(tmp_path, timestamps=(5., 5.5, 6.), irregular_second=True)
    value = store.statistics(build.name)
    assert value["frame_count"] == 6
    assert value["sequences"][0]["available"] is True
    unsupported = value["sequences"][1]
    assert unsupported["available"] is False
    assert unsupported["duration_s"] is None and unsupported["fps"] is None
    assert unsupported["detection_count"] == 3
    assert "uniformly spaced" in unsupported["error"]


def test_statistics_handle_sequences_with_no_detections(tmp_path):
    store, build = statistics_workspace(tmp_path, detection_counts=(0, 0, 0, 0))
    value = store.statistics(build.name)
    assert (value["frame_count"], value["detection_count"], value["empty_frame_count"],
            value["max_detections_per_frame"], value["mean_detections_per_frame"]) == (4, 0, 4, 0, 0.)
    assert all(sequence["detection_count"] == 0 for sequence in value["sequences"])


def test_statistics_reuse_cache_invalidate_changed_artifacts_and_do_not_leak_mutable_results(workspace, monkeypatch):
    from boxmot_platform.recordings import statistics as statistics_module

    store, _recordings, build, _source, _bindings = workspace
    original, scans = statistics_module.compute_materialization_statistics, []

    def counted(*args, **kwargs):
        scans.append(1)
        return original(*args, **kwargs)

    monkeypatch.setattr(statistics_module, "compute_materialization_statistics", counted)
    first = store.statistics(build.name)
    first["sequences"].clear()
    assert store.statistics(build.name)["sequences"]
    assert len(scans) == 1
    artifact_files(build / INSTANCES_PATH)[0].touch()
    assert store.statistics(build.name)["detection_count"] == 4
    assert len(scans) == 2
    payload = json.loads((build / "manifest.json").read_text())
    payload["created_at"] = "2026-12-01T10:00:00Z"
    (build / "manifest.json").write_text(json.dumps(payload))
    assert store.statistics(build.name)["created_at"] == payload["created_at"]
    assert len(scans) == 3
    store.close()
    assert not store._statistics_cache


def test_statistics_concurrent_requests_scan_once(workspace, monkeypatch):
    from boxmot_platform.recordings import statistics as statistics_module

    store, _recordings, build, _source, _bindings = workspace
    original, scans = statistics_module.compute_materialization_statistics, []

    def counted(*args, **kwargs):
        scans.append(1)
        return original(*args, **kwargs)

    monkeypatch.setattr(statistics_module, "compute_materialization_statistics", counted)
    with ThreadPoolExecutor(max_workers=4) as executor:
        values = list(executor.map(lambda _: store.statistics(build.name), range(4)))
    assert all(value == values[0] for value in values)
    assert len(scans) == 1


def test_statistics_do_not_publish_or_cache_a_build_changed_during_scan(workspace, monkeypatch):
    from boxmot_platform.recordings import statistics as statistics_module

    store, _recordings, build, _source, _bindings = workspace
    original = statistics_module.compute_materialization_statistics

    def change_during_scan(*args, **kwargs):
        value = original(*args, **kwargs)
        artifact_files(build / INSTANCES_PATH)[0].touch()
        return value

    monkeypatch.setattr(statistics_module, "compute_materialization_statistics", change_during_scan)
    with pytest.raises(RecordingConflict, match="changed while"):
        store.statistics(build.name)
    assert not store._statistics_cache


def rewrite_fixture_artifact(build, name, mutate):
    """Change tiny test rows while retaining valid publication metadata and schemas."""
    import pyarrow.parquet as pq

    manifest = DatasetManifest.load(build)
    rows = pq.read_table(build / manifest.artifact(name).path).to_pylist()
    mutate(rows)
    writer = ParquetShardWriter(build, box_type=manifest.box_type)
    writer.write(name, rows, shard_index=0)
    artifact = writer.describe(name)
    payload = manifest.to_dict()
    payload["artifacts"] = [artifact.to_dict() if item["name"] == name else item for item in payload["artifacts"]]
    payload["counts"][name] = artifact.rows
    (build / "manifest.json").write_text(json.dumps(payload))


def test_statistics_keep_same_sequence_names_in_different_splits_separate(workspace):
    store, _recordings, build, _source, _bindings = workspace

    def separate_splits(rows):
        for row in rows:
            if row["sequence_id"] == "demo-b":
                row.update(sequence_id="demo-a", split="validation")

    rewrite_fixture_artifact(build, SAMPLES_ARTIFACT, separate_splits)
    sequences = store.statistics(build.name)["sequences"]
    assert [(row["sequence_id"], row["split"], row["detection_count"]) for row in sequences] == [
        ("demo-a", "ablation", 2), ("demo-a", "validation", 2),
    ]


@pytest.mark.parametrize("corruption,match", [
    ("unknown", "unknown materialization sample"),
    ("duplicate", "sample IDs must be unique"),
    ("dimensions", "inconsistent image dimensions"),
    ("footer", "shard row count"),
    ("bytes", "shard size"),
])
def test_statistics_reject_invalid_publications(workspace, corruption, match):
    store, _recordings, build, _source, _bindings = workspace
    if corruption == "unknown":
        rewrite_fixture_artifact(build, INSTANCES_ARTIFACT, lambda rows: rows[0].update(sample_id="not-a-sample"))
    elif corruption == "duplicate":
        rewrite_fixture_artifact(build, SAMPLES_ARTIFACT, lambda rows: rows[1].update(sample_id=rows[0]["sample_id"]))
    elif corruption == "dimensions":
        rewrite_fixture_artifact(build, SAMPLES_ARTIFACT, lambda rows: rows[0].update(width=7))
    elif corruption == "footer":
        payload = json.loads((build / "manifest.json").read_text())
        artifact = next(item for item in payload["artifacts"] if item["name"] == INSTANCES_ARTIFACT)
        artifact["rows"] += 1
        artifact["shards"][0]["rows"] += 1
        payload["counts"][INSTANCES_ARTIFACT] += 1
        (build / "manifest.json").write_text(json.dumps(payload))
    else:
        with artifact_files(build / INSTANCES_PATH)[0].open("ab") as stream:
            stream.write(b"corrupt")
    with pytest.raises(ValueError, match=match):
        store.statistics(build.name)
    assert not store._statistics_cache


def test_statistics_missing_and_malformed_builds_fail_explicitly(workspace):
    store, _recordings, build, _source, _bindings = workspace
    with pytest.raises(KeyError, match="Unknown materialization"):
        store.statistics("b" * 64)
    with pytest.raises(ValueError, match="build ID"):
        store.statistics("../../private")
    (build / "manifest.json").write_text("{broken")
    with pytest.raises(ValueError, match="manifest is not valid JSON"):
        store.statistics(build.name)


@pytest.fixture
def postgres_materializations(attribute_database, tmp_path):
    """Share one real recording volume across separately constructed import stores."""
    db = attribute_database
    ensure_schema(db)
    build, data, source = build_fixture(tmp_path)
    config = RecordingsConfig(enabled=True, root=str(tmp_path / "recordings"),
                              materializations_root=str(build.parent), materialization_data_root=str(data))
    stores = []

    def create():
        store = MaterializationStore(config, RecordingStore(config))
        stores.append(store)
        return store

    try:
        yield create, build, source, db
    finally:
        for store in stores:
            store.close()
        db.execute("DELETE FROM boxmot_attributes.materialization_recordings WHERE build_id=%s", (build.name,))
        db.execute("DELETE FROM boxmot_attributes.materializations WHERE build_id=%s", (build.name,))


def test_concurrent_store_instances_import_once_and_release_session_lock(postgres_materializations, monkeypatch):
    create, build, _source, db = postgres_materializations
    first, second = create(), create()
    entered, finish = Event(), Event()
    catalog = first._catalog

    def slow_catalog(manifest):
        entered.set()
        assert finish.wait(timeout=10), "Concurrent import did not release its fixture gate."
        return catalog(manifest)

    monkeypatch.setattr(first, "_catalog", slow_catalog)
    with ThreadPoolExecutor(max_workers=1) as executor:
        active = executor.submit(first.import_sequence, build.name, "demo-a", "ablation")
        try:
            assert entered.wait(timeout=10)
            with pytest.raises(RecordingConflict, match="already being imported"):
                second.import_sequence(build.name, "demo-a", "ablation")
            assert not second.recordings.list()
        finally:
            finish.set()
        original = active.result(timeout=10)
    monkeypatch.setattr(second, "_catalog", lambda *_: pytest.fail("Retry must reuse the first publication."))
    assert second.import_sequence(build.name, "demo-a", "ablation") == original
    assert len(second.recordings.list()) == 1
    assert db.execute(
        "SELECT count(*) AS total FROM boxmot_attributes.materialization_recordings WHERE build_id=%s", (build.name,),
    ).fetchone()["total"] == 1


@pytest.mark.parametrize("phase", ["catalog", "before_publication", "publication"])
def test_lost_import_session_cannot_publish_or_delete_recovered_source(
    postgres_materializations, monkeypatch, phase,
):
    from boxmot_platform.recordings import materializations
    from psycopg import Error

    create, build, _source, db = postgres_materializations
    first, second = create(), create()
    entered, finish = Event(), Event()
    session = {}
    original_lock, original_catalog = first._import_lock, first._catalog
    original_write = materializations._write_json

    @contextmanager
    def captured_lock(*args):
        with original_lock(*args) as connection:
            session["pid"] = connection.info.backend_pid
            yield connection

    def pause():
        entered.set()
        assert finish.wait(timeout=10), "Lost-session fixture did not release its import gate."

    def paused_catalog(manifest):
        pause()
        return original_catalog(manifest)

    def paused_publication(path, value):
        if phase == "before_publication" and not entered.is_set():
            session["recording_id"] = value["id"]
            pause()
        original_write(path, value)
        if phase == "publication" and not entered.is_set():
            session["recording_id"] = value["id"]
            pause()

    monkeypatch.setattr(first, "_import_lock", captured_lock)
    if phase == "catalog":
        monkeypatch.setattr(first, "_catalog", paused_catalog)
    else:
        monkeypatch.setattr(materializations, "_write_json", paused_publication)
        monkeypatch.setattr(second, "_catalog", lambda *_: pytest.fail("Recover the already published images."))
    with ThreadPoolExecutor(max_workers=1) as executor:
        active = executor.submit(first.import_sequence, build.name, "demo-a", "ablation")
        try:
            assert entered.wait(timeout=10)
            assert db.execute("SELECT pg_terminate_backend(%s) AS stopped", (session["pid"],)).fetchone()["stopped"]
            with pytest.raises(RecordingConflict, match="already being imported"):
                second.import_sequence(build.name, "demo-a", "ablation")
        finally:
            finish.set()
        with pytest.raises(Error):
            active.result(timeout=10)
    recovered = second.import_sequence(build.name, "demo-a", "ablation")
    if phase != "catalog":
        assert recovered["id"] == session["recording_id"]
    assert [row["id"] for row in second.recordings.list()] == [recovered["id"]]
    assert second.recordings.frame(recovered["id"], 0)[1] == "image/jpeg"
    assert not (second.recordings.root / recovered["id"] / "upload.json").exists()
    assert first._imports.acquire(blocking=False)
    first._imports.release()
    assert db.execute(
        "SELECT recording_id FROM boxmot_attributes.materialization_recordings WHERE build_id=%s", (build.name,),
    ).fetchall() == [{"recording_id": recovered["id"]}]


def test_import_failure_releases_database_and_process_locks(postgres_materializations, monkeypatch):
    create, build, _source, _db = postgres_materializations
    first, second = create(), create()

    def failure(_manifest):
        raise ValueError("Source fixture is unavailable.")

    monkeypatch.setattr(first, "_catalog", failure)
    with pytest.raises(ValueError, match="Source fixture"):
        first.import_sequence(build.name, "demo-a", "ablation")
    assert first._imports.acquire(blocking=False)
    first._imports.release()
    assert second.import_sequence(build.name, "demo-a", "ablation")["state"] == "ready"
    assert len(second.recordings.list()) == 1


def test_ready_manifest_repairs_lost_binding_and_deleted_sources_can_be_reimported(postgres_materializations):
    create, build, source, db = postgres_materializations
    first = create()
    original = first.import_sequence(build.name, "demo-a", "ablation")
    db.execute("DELETE FROM boxmot_attributes.materialization_recordings WHERE recording_id=%s", (original["id"],))
    db.execute("DELETE FROM boxmot_attributes.materializations WHERE build_id=%s", (build.name,))
    image = source.read_bytes()
    source.unlink()
    reopened = create()
    assert reopened.import_sequence(build.name, "demo-a", "ablation") == original
    assert db.execute(
        "SELECT recording_id FROM boxmot_attributes.materialization_recordings WHERE build_id=%s", (build.name,),
    ).fetchone()["recording_id"] == original["id"]
    source.write_bytes(image)
    reopened.recordings.delete(original["id"])
    restored = reopened.import_sequence(build.name, "demo-a", "ablation")
    assert restored["id"] != original["id"]
    assert len(reopened.recordings.list()) == 1
    assert db.execute(
        "SELECT count(*) AS total FROM boxmot_attributes.materialization_recordings WHERE build_id=%s", (build.name,),
    ).fetchone()["total"] == 2  # Deleted-source provenance remains historical, not an active import index.


@pytest.mark.parametrize("corruption", ["binding", "catalog_digest"])
def test_reuse_preserves_database_binding_and_manifest_invariants(postgres_materializations, corruption):
    create, build, _source, db = postgres_materializations
    store = create()
    original = store.import_sequence(build.name, "demo-a", "ablation")
    manifest_path = store.recordings.root / original["id"] / "manifest.json"
    saved = manifest_path.read_bytes()
    if corruption == "binding":
        db.execute("UPDATE boxmot_attributes.materialization_recordings SET sequence_id='demo-b' WHERE recording_id=%s",
                   (original["id"],))
        error = "bound to another materialization"
    else:
        db.execute("UPDATE boxmot_attributes.materializations SET manifest_sha256=%s WHERE build_id=%s",
                   ("f" * 64, build.name))
        error = "immutable builds"
    with pytest.raises(ValueError, match=error):
        store.import_sequence(build.name, "demo-a", "ablation")
    assert manifest_path.read_bytes() == saved
    assert len(store.recordings.list()) == 1


def test_schema_ten_upgrade_preserves_recording_tables_and_catalogs_import(attribute_database, tmp_path):
    db = attribute_database
    ensure_schema(db)
    with db.transaction():
        db.execute("DROP TABLE boxmot_attributes.materialization_recordings")
        db.execute("DROP TABLE boxmot_attributes.materializations")
        db.execute("ALTER TABLE boxmot_attributes.camera_registry DROP COLUMN detector")
        # These tables did not exist in the simulated historical schema.
        for table in ("ground_incident_states", "ground_incidents", "ground_incident_zones"):
            db.execute(f"DROP TABLE boxmot_attributes.{table}")
        db.execute("COMMENT ON SCHEMA boxmot_attributes IS 'boxmot_attributes:10'")
        with pytest.raises(ConfigurationError, match="schema version"):
            ensure_schema(db)
        ensure_schema(db, upgrade=True)
        assert db.execute("SELECT to_regclass('boxmot_attributes.recording_frames') AS name").fetchone()["name"]
        assert db.execute("SELECT obj_description(oid,'pg_namespace') AS version FROM pg_namespace "
                          "WHERE nspname='boxmot_attributes'").fetchone()["version"] == SCHEMA_VERSION
    build, data, _ = build_fixture(tmp_path)
    config = RecordingsConfig(enabled=True, root=str(tmp_path / "recordings"),
                              materializations_root=str(build.parent), materialization_data_root=str(data))
    recordings = RecordingStore(config)
    store = MaterializationStore(config, recordings)
    try:
        result = store.import_sequence(build.name, "demo-a", "ablation")
        row = db.execute("SELECT * FROM boxmot_attributes.materializations WHERE build_id=%s", (build.name,)).fetchone()
        assert row["manifest_sha256"] == sha256_file(build / "manifest.json")
        assert row["metadata"] == DatasetManifest.load(build).to_dict()
        binding = db.execute("SELECT * FROM boxmot_attributes.materialization_recordings WHERE recording_id=%s",
                             (result["id"],)).fetchone()
        assert (binding["build_id"], binding["sequence_id"], binding["split"]) == (build.name, "demo-a", "ablation")
        assert recordings.ready(result["id"])["materialization"]["build_id"] == build.name
    finally:
        db.execute("DELETE FROM boxmot_attributes.materialization_recordings WHERE build_id=%s", (build.name,))
        db.execute("DELETE FROM boxmot_attributes.materializations WHERE build_id=%s", (build.name,))
