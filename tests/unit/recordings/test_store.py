"""Bounded durable recording uploads without datasets or model downloads."""

from __future__ import annotations

import io
import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace

import pytest
from boxmot_platform.engine.config.recordings import RecordingsConfig
from boxmot_platform.recordings import store as recordings
from boxmot_platform.recordings.store import RecordingConflict, RecordingStore
from PIL import Image

from boxmot.utils.config import ConfigurationError


def encoded_image(size=(8, 6), format="JPEG"):
    stream = io.BytesIO()
    Image.new("RGB", size, color="red").save(stream, format=format)
    return stream.getvalue()


@pytest.fixture
def store(tmp_path):
    return RecordingStore(RecordingsConfig(enabled=True, root=str(tmp_path)))


def create_upload(store, paths=None, *, fps=2, images=None):
    paths = paths or ["demo/img1/000001.jpg", "demo/img1/000002.jpg"]
    images = images or [encoded_image() for _ in paths]
    value = store.create(
        {
            "name": "Test sequence",
            "fps": fps,
            "files": [{"path": path, "size": len(image)} for path, image in zip(paths, images)],
        }
    )
    return value["id"], images


def test_finalize_sorted_frames_persists_and_publishes_only_complete_sources(store):
    identity, images = create_upload(store, ["demo/img1/000002.jpg", "demo/img1/000001.jpg"])
    directory = store.root / identity
    assert not (directory / "manifest.json").exists()
    with pytest.raises(RecordingConflict, match="Finish uploading"):
        store.ready(identity)
    store.upload(identity, 0, io.BytesIO(images[0]), len(images[0]))
    with pytest.raises(RecordingConflict, match="every file"):
        store.complete(identity)
    store.upload(identity, 1, io.BytesIO(images[1]), len(images[1]))
    result = store.complete(identity)
    assert result["state"] == "ready"
    assert result["duration_s"] == 1
    assert (result["width"], result["height"]) == (8, 6)
    assert not (directory / "upload.json").exists()
    manifest = store.ready(identity)
    assert manifest["frames"] == [
        {"file": "000001.jpg", "timestamp_s": 0},
        {"file": "000000.jpg", "timestamp_s": 0.5},
    ]
    reopened = RecordingStore(store.config)
    assert reopened.complete(identity) == result
    assert reopened.list() == [result]
    assert reopened.preview(identity) == (images[1], "image/jpeg")
    assert reopened.frame(identity, 0) == (images[1], "image/jpeg")
    assert reopened.frame(identity, 1) == (images[0], "image/jpeg")
    for index in (-1, 2, True):
        with pytest.raises(KeyError):
            reopened.frame(identity, index)
    with pytest.raises(RecordingConflict, match="already ready"):
        store.upload(identity, 0, io.BytesIO(images[0]), len(images[0]))


@pytest.mark.parametrize("filename,section", [("seqinfo.ini", "Sequence"), ("SEQINFO.INI", "sequence")])
def test_mot_metadata_selects_fps_and_validates_geometry(store, filename, section):
    ini = f"[{section}]\nframeRate=14\nseqLength=2\nimWidth=8\nimHeight=6\nimDir=img1\n".encode()
    identity, images = create_upload(
        store,
        ["MOT17-05/img1/000001.jpg", "MOT17-05/img1/000002.png", f"MOT17-05/{filename}"],
        fps=None,
        images=[encoded_image(), encoded_image(format="PNG"), ini],
    )
    for index, content in enumerate(images):
        store.upload(identity, index, io.BytesIO(content), len(content))
    assert store.complete(identity)["fps"] == 14
    assert store.ready(identity)["frames"][1]["file"] == "000001.png"
    assert store.frame(identity, 1) == (images[1], "image/png")


def test_case_variant_metadata_sections_are_rejected_as_ambiguous(store):
    ini = b"[Sequence]\nframeRate=14\n[sequence]\nframeRate=30\n"
    identity, _ = create_upload(store, ["demo/img1/1.jpg", "demo/seqinfo.ini"],
                                fps=None, images=[encoded_image(), ini])
    with pytest.raises(ValueError, match="valid.*Sequence"):
        store.upload(identity, 1, io.BytesIO(ini), len(ini))


def test_partial_file_retries_preserve_manifest_and_cleanup_temporary_bytes(store):
    identity, images = create_upload(store)
    with pytest.raises(ValueError, match="Incomplete"):
        store.upload(identity, 0, io.BytesIO(images[0][:20]), len(images[0]))
    assert store.list()[0]["uploaded_files"] == 0
    assert list((store.root / identity).glob("*.part")) == []
    with pytest.raises(ValueError, match="declared"):
        store.upload(identity, 0, io.BytesIO(images[0]), 1)
    assert store.upload(identity, 0, io.BytesIO(images[0]), len(images[0]))["uploaded_files"] == 1
    # Retrying the same indexed request neither doubles quota nor changes file order.
    assert store.upload(identity, 0, io.BytesIO(images[0]), len(images[0]))["uploaded_files"] == 1
    store.delete(identity)
    assert store.list() == []


def test_missing_persisted_file_prevents_publication_and_can_be_reuploaded(store):
    identity, images = create_upload(store)
    for index, content in enumerate(images):
        store.upload(identity, index, io.BytesIO(content), len(content))
    (store.root / identity / "000000.jpg").unlink()
    with pytest.raises(RecordingConflict, match="missing"):
        store.complete(identity)
    assert not (store.root / identity / "manifest.json").exists()
    store.upload(identity, 0, io.BytesIO(images[0]), len(images[0]))
    assert store.complete(identity)["state"] == "ready"


def test_image_extension_must_match_encoded_format(store):
    content = encoded_image(format="PNG")
    identity, _ = create_upload(store, ["wrong.jpg"], images=[content])
    with pytest.raises(ValueError, match="filename extension"):
        store.upload(identity, 0, io.BytesIO(content), len(content))


def test_slow_stream_stops_at_total_upload_deadline(store, monkeypatch):
    identity, images = create_upload(store)
    ticks = iter([1.0, 62.0])
    monkeypatch.setattr("boxmot_platform.recordings.store.time.monotonic", lambda: next(ticks))
    with pytest.raises(ValueError, match="timed out"):
        store.upload(identity, 0, io.BytesIO(images[0]), len(images[0]))
    assert list((store.root / identity).glob("*.part")) == []


@pytest.mark.parametrize(
    "paths",
    [
        ["../000001.jpg"],
        ["/000001.jpg"],
        ["a//1.jpg"],
        ["a/./1.jpg"],
        ["a\\1.jpg"],
        ["a\x00/1.jpg"],
        ["a/1.jpg", "a/1.jpg"],
        ["a/1.jpg", "b/2.jpg"],
        ["a/1.jpg", "b/seqinfo.ini"],
        ["a/1.jpg", "a/unknown.txt"],
    ],
)
def test_invalid_manifest_paths_do_not_allocate_storage(store, paths):
    with pytest.raises(ValueError):
        create_upload(store, paths)
    assert list(store.root.iterdir()) == []


@pytest.mark.parametrize("fps", [True, 0, -1, 241, float("nan"), float("inf"), "30"])
def test_frame_rate_is_bounded_and_finite(store, fps):
    with pytest.raises(ValueError, match="Frame rate"):
        create_upload(store, fps=fps)


def test_source_requires_fps_or_metadata(store):
    with pytest.raises(ValueError, match="frame rate"):
        create_upload(store, fps=None)


@pytest.mark.parametrize("invalid", ["gap", "dimensions", "fps", "metadata_count"])
def test_final_validation_keeps_invalid_recordings_unpublished(store, invalid):
    paths = ["demo/img1/1.jpg", "demo/img1/3.jpg" if invalid == "gap" else "demo/img1/2.jpg"]
    images = [encoded_image(), encoded_image(size=(9, 6) if invalid == "dimensions" else (8, 6))]
    if invalid in {"fps", "metadata_count"}:
        paths.append("demo/seqinfo.ini")
        images.append(
            (f"[Sequence]\nframeRate={3 if invalid == 'fps' else 2}\n"
             f"seqLength={3 if invalid == 'metadata_count' else 2}").encode()
        )
    identity, images = create_upload(store, paths, images=images)
    for index, content in enumerate(images):
        store.upload(identity, index, io.BytesIO(content), len(content))
    with pytest.raises(ValueError):
        store.complete(identity)
    assert not (store.root / identity / "manifest.json").exists()


def test_storage_reservations_bound_incomplete_uploads_and_deletion_releases_capacity(tmp_path):
    image = encoded_image()
    config = RecordingsConfig(
        enabled=True,
        root=str(tmp_path),
        max_recordings=1,
        max_upload_bytes=len(image) * 2,
        max_total_bytes=len(image) * 2,
    )
    store = RecordingStore(config)
    identity, _ = create_upload(store)
    with pytest.raises(RecordingConflict, match="full"):
        create_upload(store)
    store.delete(identity)
    create_upload(store)


def test_corrupt_image_and_oversize_header_rejected_before_publication(store, monkeypatch):
    identity, images = create_upload(store)
    with pytest.raises(ValueError, match="valid"):
        store.upload(identity, 0, io.BytesIO(b"x" * len(images[0])), len(images[0]))
    called = []
    original = Image.open

    def oversized(*args, **kwargs):
        image = original(*args, **kwargs)
        image._size = (9000, 9000)
        image.verify = lambda: called.append("verify")
        return image

    monkeypatch.setattr(Image, "open", oversized)
    with pytest.raises(ValueError, match="8192"):
        store.upload(identity, 0, io.BytesIO(images[0]), len(images[0]))
    assert called == []
    assert store.list()[0]["uploaded_files"] == 0


def test_concurrent_upload_budget_rejects_without_reading(store):
    identity, images = create_upload(store)
    for _ in range(4):
        assert store._uploads.acquire(blocking=False)
    try:
        with pytest.raises(RecordingConflict, match="concurrent"):
            store.upload(identity, 0, io.BytesIO(images[0]), len(images[0]))
    finally:
        for _ in range(4):
            store._uploads.release()


def test_ids_and_symlink_directories_cannot_escape_storage(store, tmp_path):
    outside = tmp_path / "outside"
    outside.mkdir()
    identity = "a" * 32
    (store.root / identity).symlink_to(outside, target_is_directory=True)
    for selected in (identity, "../outside", "not-an-id"):
        with pytest.raises(KeyError):
            store.delete(selected)
    assert outside.exists()


@pytest.mark.parametrize(
    "field,value",
    [
        ("enabled", 1),
        ("root", "relative"),
        ("max_frames", True),
        ("max_frames", 100001),
        ("max_file_bytes", 0),
        ("max_upload_bytes", 11 * 1024**3),
    ],
)
def test_recording_config_limits(field, value):
    with pytest.raises(ConfigurationError):
        replace(RecordingsConfig(), **{field: value})


def test_frame_catalog_is_reused_and_invalidated_without_caching_image_bytes(store, monkeypatch):
    """Repeated playback avoids full JSON parsing while still validating changed files."""
    identity, images = create_upload(store)
    for index, content in enumerate(images):
        store.upload(identity, index, io.BytesIO(content), len(content))
    store.complete(identity)
    reads = []
    read_json = recordings._read_json

    def read(path):
        reads.append(path)
        return read_json(path)

    monkeypatch.setattr(recordings, "_read_json", read)
    assert store.frame(identity, 0) == (images[0], "image/jpeg")
    assert store.frame(identity, 1) == (images[1], "image/jpeg")
    assert len(reads) == 1
    updated = encoded_image(size=(9, 6))
    (store.root / identity / "000000.jpg").write_bytes(updated)
    assert store.frame(identity, 0)[0] == updated
    assert len(reads) == 1
    manifest_path = store.root / identity / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["frames"][0]["file"] = "../outside.jpg"
    manifest_path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="frame path"):
        store.frame(identity, 0)
    assert len(reads) == 2
    assert store._frame_catalog_entries == 0


def test_frame_cache_preserves_symlink_and_deletion_checks(store):
    identity, images = create_upload(store)
    for index, content in enumerate(images):
        store.upload(identity, index, io.BytesIO(content), len(content))
    store.complete(identity)
    store.frame(identity, 0)
    directory = store.root / identity
    (directory / "000000.jpg").unlink()
    (directory / "000000.jpg").symlink_to(directory / "000001.jpg")
    with pytest.raises(ValueError, match="unavailable"):
        store.frame(identity, 0)
    manifest_path = directory / "manifest.json"
    manifest_path.rename(directory / "original.json")
    manifest_path.symlink_to(directory / "original.json")
    with pytest.raises(ValueError, match="metadata"):
        store.frame(identity, 1)
    store.delete(identity)
    assert store._frame_catalog_entries == 0
    with pytest.raises(KeyError):
        store.frame(identity, 0)


@pytest.mark.parametrize("limit", ["recordings", "entries"])
def test_frame_catalog_cache_has_bounded_lru_eviction(store, monkeypatch, limit):
    if limit == "recordings":
        monkeypatch.setattr(recordings, "_FRAME_CATALOG_MAX_RECORDINGS", 1)
    else:
        monkeypatch.setattr(recordings, "_FRAME_CATALOG_MAX_ENTRIES", 3)
    identities = []
    for _ in range(2):
        identity, images = create_upload(store)
        for index, content in enumerate(images):
            store.upload(identity, index, io.BytesIO(content), len(content))
        store.complete(identity)
        identities.append(identity)
    for identity in identities:
        assert store.frame(identity, 0)[0] == images[0]
        assert list(store._frame_catalogs) == [identity]
        assert store._frame_catalog_entries == 2
    assert store.frame(identities[0], 1)[0] == images[1]
    assert list(store._frame_catalogs) == [identities[0]]


def test_recording_playback_is_not_blocked_by_an_unrelated_upload(store):
    """A slow upload holds the mutation lock, but ready frames stay readable."""
    identity, images = create_upload(store)
    for index, content in enumerate(images):
        store.upload(identity, index, io.BytesIO(content), len(content))
    store.complete(identity)
    with ThreadPoolExecutor(max_workers=1) as pool:
        with store.lock:
            result = pool.submit(store.frame, identity, 0).result(timeout=2)
    assert result == (images[0], "image/jpeg")
