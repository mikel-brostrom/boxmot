"""Mounted caches become recorded inputs only after source and artifact verification."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest
from boxmot_platform.attributes.database import SCHEMA_VERSION, ensure_schema
from boxmot_platform.engine.config.recordings import RecordingsConfig
from boxmot_platform.recordings.materializations import MaterializationStore
from boxmot_platform.recordings.store import RecordingConflict, RecordingStore, _write_json
from PIL import Image

from boxmot.datasets.manifest import DatasetManifest, sha256_file
from boxmot.datasets.schema import INSTANCES_ARTIFACT, INSTANCES_PATH, SAMPLES_ARTIFACT, SAMPLES_PATH
from boxmot.datasets.storage import ParquetShardWriter, artifact_files
from boxmot.engine.config.experiments import resolve_experiment_config
from boxmot.engine.materialization import BuildPlan, PublishOptions, StagePlan, finalize_build
from boxmot.engine.materialization.catalog import catalog_mot_dataset
from boxmot.utils.config import ConfigurationError


def build_fixture(
    tmp_path: Path, *, alter_sample: bool = False, timestamps: tuple[float, ...] = (5., 5.5),
    irregular_second: bool = False,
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
    finalize = StagePlan.create("finalize", depends_on=("detect",), upstream_fingerprints=(detect.fingerprint,))
    plan = BuildPlan.create(
        build_root=tmp_path / "builds", dataset_name="mot17", box_type="aabb",
        source_fingerprint=catalog.fingerprint, publish=PublishOptions(image_references=True),
        stages=(detect, finalize), metadata={**catalog.metadata, "experiment_id": "mot17-ablation-yolox-lmbn"},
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
    writer.write(INSTANCES_ARTIFACT, [
        {"instance_id": f"{plan.build_id}:{sample.sample_id}:0", "sample_id": sample.sample_id,
         "detection_index": 0, "x1": 0., "y1": 0., "x2": 4., "y2": 5., "score": .9, "class_id": 1}
        for sample in catalog.samples
    ], shard_index=0)
    output = finalize_build(plan)
    return output, data, data / "MOT17" / "ablation" / "demo-a" / "img1" / "000001.jpg"


@pytest.fixture
def workspace(tmp_path, monkeypatch):
    build, data, source = build_fixture(tmp_path)
    config = RecordingsConfig(enabled=True, root=str(tmp_path / "recordings"),
                              materializations_root=str(build.parent), materialization_data_root=str(data))
    recordings = RecordingStore(config)
    store = MaterializationStore(config, recordings)
    bindings = []

    def save_binding(manifest, value):
        bindings.append((manifest.build_id, value["materialization"]))
        _write_json(recordings.root / value["id"] / "manifest.json", value)

    monkeypatch.setattr(store, "_save_binding", save_binding)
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
         "available": True}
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


def test_repeated_import_creates_independent_recording_without_overwriting(workspace):
    store, recordings, build, _source, _bindings = workspace
    first = store.import_sequence(build.name, "demo-a", "ablation")
    second = store.import_sequence(build.name, "demo-a", "ablation")
    assert first["id"] != second["id"]
    assert recordings.frame(first["id"], 0) == recordings.frame(second["id"], 0)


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


def test_db_failure_removes_copied_files_and_releases_capacity(workspace, monkeypatch):
    store, recordings, build, _source, _ = workspace

    def failed_binding(_manifest, value):
        _write_json(recordings.root / value["id"] / "manifest.json", value)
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


def test_schema_ten_upgrade_preserves_recording_tables_and_catalogs_import(attribute_database, tmp_path):
    db = attribute_database
    ensure_schema(db)
    with db.transaction():
        db.execute("DROP TABLE boxmot_attributes.materialization_recordings")
        db.execute("DROP TABLE boxmot_attributes.materializations")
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
