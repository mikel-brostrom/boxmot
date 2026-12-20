"""Import verified, mounted materializations as immutable recorded inputs."""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import shutil
import statistics
import threading
from collections import OrderedDict, defaultdict
from collections.abc import Iterator
from contextlib import contextmanager
from copy import deepcopy
from pathlib import Path
from typing import Any

from filelock import FileLock, Timeout

from boxmot.datasets.manifest import DatasetManifest, sha256_file
from boxmot.datasets.schema import INSTANCES_ARTIFACT, SAMPLES_ARTIFACT, SAMPLES_PATH, SCHEMA_ID, SUCCESS_FILENAME
from boxmot.datasets.storage import artifact_files, read_parquet_artifact
from boxmot.datasets.validation import validate_published_build
from boxmot.engine.config.experiments import EXPERIMENT_CONFIGS_DIR, resolve_experiment_config
from boxmot.engine.materialization.catalog import SourceCatalog, catalog_mot_dataset, inspect_catalog_file
from boxmot_platform.attributes.database import connect
from boxmot_platform.engine.config.recordings import RecordingsConfig
from boxmot_platform.recordings.store import (
    MANIFEST_MAX_BYTES,
    RecordingConflict,
    RecordingStore,
    _write_json,
    verify_image,
)

_BUILD_ID = re.compile(r"[a-f0-9]{64}\Z")
_MAX_BUILD_SAMPLES = 200000
_MAX_BUILDS = 128
_STATISTICS_CACHE_ENTRIES = 8
_MAX_STATISTICS_BYTES = 2 * 1024 * 1024
_MAX_STATISTICS_DETECTIONS = 100000000
_IMPORT_LOCK_NAMESPACE = 1296127043


class MaterializationTimelineError(ValueError):
    """A valid cached sequence cannot use the current constant-rate player."""


def _contained(path: Path, root: Path) -> Path:
    """Reject symlinks, including intermediate directories, below a mount."""
    relative = path.relative_to(root)
    current = root
    for part in relative.parts:
        current = current / part
        if current.is_symlink():
            raise ValueError("Materialization sources and artifacts must not contain symbolic links.")
    path.resolve().relative_to(root.resolve())
    return path


def _timeline(rows: list[dict[str, Any]], *, fallback_fps: float | None = None) -> tuple[float, float]:
    """Derive a playback rate while preserving the original sample timestamps."""
    if not rows:
        raise MaterializationTimelineError("The materialization sequence contains no frames.")
    timestamps = [row["timestamp_s"] for row in rows]
    if any(isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value)
           for value in timestamps):
        raise MaterializationTimelineError("Materialized recording frames require finite capture timestamps.")
    differences = [right - left for left, right in zip(timestamps, timestamps[1:])]
    if any(value <= 0 for value in differences):
        raise MaterializationTimelineError("Materialized recording timestamps must increase strictly.")
    fps = 1 / statistics.median(differences) if differences else fallback_fps
    if fps is None or not math.isfinite(fps) or not 0 < fps <= 240.000001:
        raise MaterializationTimelineError("Materialized recordings require a frame rate between 0 and 240 FPS.")
    fps = min(float(fps), 240.0)
    if any(not math.isclose(timestamp - timestamps[0], index / fps, rel_tol=1e-8, abs_tol=1e-8)
           for index, timestamp in enumerate(timestamps)):
        raise MaterializationTimelineError("Platform playback requires uniformly spaced materialized frame timestamps.")
    return fps, float(timestamps[0])


class MaterializationStore:
    """Discover immutable builds and catalog validated recording bindings in PostgreSQL.

    Artifact arrays remain on the configured read-only volume. Imported images
    are copied into recording storage so playback survives source removal. DB
    bindings are retained as provenance when an unused recording is deleted;
    a binding alone never grants access to source images or cached detections.
    Import deduplication covers stores sharing the same recording volume and
    database. Persistent lock files fence local publication across DB reconnects.
    """

    def __init__(
        self, config: RecordingsConfig, recordings: RecordingStore,
        database_url_env: str = "BOXMOT_ATTRIBUTES_DATABASE_URL",
    ) -> None:
        self.config = config
        self.recordings = recordings
        self.database_url_env = database_url_env
        self.root = Path(config.materializations_root) if config.materializations_root else None
        self.data_root = Path(config.materialization_data_root) if config.materialization_data_root else None
        self._imports = threading.BoundedSemaphore(1)
        self._statistics_lock = threading.Lock()
        self._statistics_cache: OrderedDict[str, tuple[tuple[Any, ...], dict[str, Any]]] = OrderedDict()

    def close(self) -> None:
        """No persistent database connection or open artifact readers are retained."""
        with self._statistics_lock:
            self._statistics_cache.clear()

    @contextmanager
    def _import_lock(self, build_id: str, sequence_id: str, split: str) -> Iterator[Any]:
        """Fence one import across processes without an idle transaction during file copies."""
        key = json.dumps([build_id, split, sequence_id], separators=(",", ":"))
        lock_root = _contained(self.recordings.root / ".materialization-locks", self.recordings.root)
        lock_root.mkdir(exist_ok=True)
        lock_path = _contained(lock_root / f"{hashlib.sha256(key.encode()).hexdigest()}.lock", self.recordings.root)
        lock = FileLock(lock_path, timeout=0)
        try:
            lock.acquire()
        except Timeout:
            raise RecordingConflict("This materialization sequence is already being imported; retry shortly.") from None
        try:
            with connect(self.database_url_env) as db:
                acquired = db.execute(
                    "SELECT pg_try_advisory_lock(%s,hashtext(%s)) AS acquired", (_IMPORT_LOCK_NAMESPACE, key),
                ).fetchone()["acquired"]
                if not acquired:
                    raise RecordingConflict("This materialization sequence is already being imported; retry shortly.")
                # The filesystem fence outlives a lost DB session, so no second
                # importer can publish until this one finishes or exits. Keep
                # publication on this session; closing it releases the DB lock.
                yield db
        finally:
            # Never unlink the sentinel: waiting processes must share its inode.
            lock.release()

    def _retained_materializations(self) -> dict[tuple[str, str, str], dict[str, Any]]:
        """Scan ready manifests once, retaining only bounded identity metadata per source."""
        result: dict[tuple[str, str, str], dict[str, Any]] = {}
        with self.recordings.lock:
            for directory in sorted(self.recordings.root.iterdir()):
                if (re.fullmatch(r"[a-f0-9]{32}", directory.name) is None or directory.is_symlink()
                        or not directory.is_dir() or not (directory / "manifest.json").is_file()):
                    continue
                try:
                    value = self.recordings.ready(directory.name)
                except (OSError, ValueError, KeyError, RecordingConflict):
                    continue
                binding = value.get("materialization")
                if (not isinstance(binding, dict) or not isinstance(value.get("frames"), list)
                        or not value["frames"] or value.get("id") != directory.name
                        or value.get("frame_count") != len(value["frames"])):
                    continue
                key = tuple(binding.get(name) for name in ("build_id", "split", "sequence_id"))
                if (not all(isinstance(item, str) and item for item in key)
                        or not _BUILD_ID.fullmatch(key[0])):
                    continue
                created = value.get("created_at_unix_s")
                if type(created) not in (int, float) or not math.isfinite(created):
                    continue
                candidate = {"id": directory.name, "created_at_unix_s": created, "materialization": binding}
                previous = result.get(key)
                if previous is None or (created, directory.name) < (previous["created_at_unix_s"], previous["id"]):
                    result[key] = candidate
        return result

    @staticmethod
    def _statistics_signature(path: Path, manifest: DatasetManifest) -> tuple[Any, ...]:
        """Notice changed publications without rereading large cache payloads."""
        paths = [path / "manifest.json", path / SUCCESS_FILENAME]
        for artifact in manifest.artifacts:
            paths.append(path / artifact.path)
            paths.extend(artifact_files(path / artifact.path))
        files = []
        for file in paths:
            stat = file.stat()
            files.append((file.relative_to(path).as_posix(), stat.st_dev, stat.st_ino, stat.st_size,
                          stat.st_mtime_ns, stat.st_ctime_ns))
        manifest_key = hashlib.sha256(json.dumps(manifest.to_dict(), sort_keys=True).encode()).hexdigest()
        return manifest_key, tuple(files)

    def statistics(self, build_id: str) -> dict[str, Any]:
        """Return cached observation counts with one bounded scan active at a time."""
        from boxmot_platform.recordings.statistics import compute_materialization_statistics

        if not self._statistics_lock.acquire(timeout=3):
            raise RecordingConflict("Materialization statistics are busy; retry shortly.")
        try:
            path, manifest = self._build(build_id)
            if manifest.counts[INSTANCES_ARTIFACT] > _MAX_STATISTICS_DETECTIONS:
                raise ValueError("Materialization statistics support at most 100 million cached detections.")
            signature = self._statistics_signature(path, manifest)
            cached = self._statistics_cache.get(build_id)
            if cached is not None and cached[0] == signature:
                self._statistics_cache.move_to_end(build_id)
                return deepcopy(cached[1])
            self._statistics_cache.pop(build_id, None)
            value = compute_materialization_statistics(
                path, manifest, timeline=lambda rows: _timeline(rows, fallback_fps=manifest.metadata.get("fps")),
            )
            after_path, after_manifest = self._build(build_id)
            if self._statistics_signature(after_path, after_manifest) != signature:
                raise RecordingConflict("The materialization changed while its statistics were being read; retry.")
            if len(json.dumps(value, allow_nan=False, separators=(",", ":")).encode()) > _MAX_STATISTICS_BYTES:
                raise ValueError("The materialization statistics exceed the response size limit.")
            self._statistics_cache[build_id] = signature, value
            while len(self._statistics_cache) > _STATISTICS_CACHE_ENTRIES:
                self._statistics_cache.popitem(last=False)
            return deepcopy(value)
        finally:
            self._statistics_lock.release()

    def _build(self, build_id: str) -> tuple[Path, DatasetManifest]:
        if self.root is None or not self.root.is_dir() or self.root.is_symlink():
            raise RecordingConflict("The materialization volume is not configured or available.")
        if not isinstance(build_id, str) or not _BUILD_ID.fullmatch(build_id):
            raise ValueError("Select a valid materialization build ID.")
        path = _contained(self.root / build_id, self.root)
        if not path.is_dir():
            raise KeyError("Unknown materialization.")
        manifest_path = _contained(path / "manifest.json", self.root)
        marker_path = _contained(path / SUCCESS_FILENAME, self.root)
        if (not manifest_path.is_file() or manifest_path.stat().st_size > MANIFEST_MAX_BYTES
                or not marker_path.is_file() or marker_path.stat().st_size > 1024):
            raise ValueError("The materialization is incomplete or its metadata exceeds the size limit.")
        manifest = DatasetManifest.load(manifest_path)
        if (manifest.build_id != build_id
                or json.loads(marker_path.read_text()) != {"schema": SCHEMA_ID, "build_id": build_id}):
            raise ValueError("The materialization publication identity does not match its directory.")
        if not manifest.publish.image_references:
            raise ValueError("The materialization must include image references for platform playback.")
        if not 1 <= manifest.counts.get("samples", 0) <= _MAX_BUILD_SAMPLES:
            raise ValueError("The materialization exceeds the platform sample catalog limit.")
        # Directory traversal is bounded by the immutable artifact manifest;
        # reject links before any Arrow reader or hash verifier follows them.
        for artifact in manifest.artifacts:
            artifact_path = _contained(path / artifact.path, self.root)
            for child in artifact_path.rglob("*") if artifact_path.is_dir() else ():
                _contained(child, self.root)
        return path, manifest

    @staticmethod
    def _rows(path: Path, manifest: DatasetManifest) -> dict[tuple[str, str], list[dict[str, Any]]]:
        import pyarrow.parquet as pq

        count = sum(pq.read_metadata(file).num_rows for file in artifact_files(path / SAMPLES_PATH))
        if count != manifest.counts["samples"] or count > _MAX_BUILD_SAMPLES:
            raise ValueError("The materialization sample count differs from its manifest.")
        table = read_parquet_artifact(path / SAMPLES_PATH, artifact_name=SAMPLES_ARTIFACT)
        if table.num_rows != manifest.counts["samples"]:
            raise ValueError("The materialization sample count differs from its manifest.")
        grouped: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
        for row in table.to_pylist():
            if not isinstance(row["sequence_id"], str) or not isinstance(row["split"], str):
                raise ValueError("Materialized recordings require named sequences and splits.")
            grouped[(row["split"], row["sequence_id"])].append(row)
        for rows in grouped.values():
            rows.sort(key=lambda row: row["frame_index"])
        return grouped

    def list(self) -> list[dict[str, Any]]:
        """List available builds without hashing large artifacts or decoding images."""
        if self.root is None:
            return []
        if not self.root.is_dir() or self.root.is_symlink():
            raise RecordingConflict("The materialization volume is not available.")
        paths = sorted(path for path in self.root.iterdir() if _BUILD_ID.fullmatch(path.name))
        if len(paths) > _MAX_BUILDS:
            raise ValueError("The mounted materialization catalog exceeds 128 builds.")
        retained = self._retained_materializations()
        results = []
        for path in paths:
            if path.is_symlink() or not path.is_dir():
                continue
            try:
                path, manifest = self._build(path.name)
                digest = sha256_file(path / "manifest.json")
                sequences = []
                for (split, sequence), rows in self._rows(path, manifest).items():
                    summary = {"sequence_id": sequence, "split": split, "frame_count": len(rows),
                               "fps": None, "width": rows[0]["width"], "height": rows[0]["height"],
                               "recording_id": None}
                    existing = retained.get((manifest.build_id, split, sequence))
                    if existing is not None and existing["materialization"].get("manifest_sha256") == digest:
                        summary["recording_id"] = existing["id"]
                    try:
                        summary["fps"], _origin = _timeline(rows, fallback_fps=manifest.metadata.get("fps"))
                        summary["available"] = True
                    except MaterializationTimelineError as exc:
                        summary.update(available=False, error=str(exc))
                    sequences.append(summary)
                results.append({"build_id": manifest.build_id, "experiment": manifest.metadata.get("experiment_id"),
                                "dataset": manifest.metadata.get("dataset_id"),
                                "has_embeddings": manifest.publish.embeddings,
                                "sequences": sequences, "available": any(item["available"] for item in sequences),
                                **({"error": "No sequences have uniformly spaced playback timestamps."}
                                   if not any(item["available"] for item in sequences) else {})})
            except (OSError, ValueError, KeyError) as exc:
                results.append({"build_id": path.name, "sequences": [], "available": False,
                                "error": f"Build metadata is unavailable or invalid ({type(exc).__name__})."})
        return results

    def _catalog(self, manifest: DatasetManifest) -> SourceCatalog:
        if self.data_root is None or not self.data_root.is_dir() or self.data_root.is_symlink():
            raise RecordingConflict("Mount the original dataset to validate this materialization before importing.")
        if manifest.metadata.get("source_kind") != "dataset":
            raise ValueError("Platform imports currently require a materialization of an authored dataset experiment.")
        identity = manifest.metadata.get("experiment_id")
        candidates = [path for path in EXPERIMENT_CONFIGS_DIR.rglob("*.yaml")
                      if "-".join(path.relative_to(EXPERIMENT_CONFIGS_DIR).with_suffix("").parts) == identity]
        if len(candidates) != 1:
            raise ValueError("The materialization's authored experiment is not installed in the platform.")
        experiment = resolve_experiment_config(candidates[0], split=manifest.metadata.get("split"))

        source_count = 0

        def metadata(path: Path, image: bool) -> Any:
            nonlocal source_count
            _contained(path, self.data_root)
            source_count += int(image)
            if source_count > _MAX_BUILD_SAMPLES:
                raise ValueError("The original dataset exceeds the platform source catalog limit.")
            if image and path.stat().st_size > self.config.max_file_bytes:
                raise ValueError("A source frame exceeds the recording file size limit.")
            return inspect_catalog_file(path, image)

        catalog = catalog_mot_dataset(
            experiment["dataset"], split=manifest.metadata.get("split"), data_root=self.data_root,
            fps=manifest.metadata.get("fps"), metadata_resolver=metadata,
        )
        if (catalog.fingerprint != manifest.metadata.get("source_catalog_digest")
                or len(catalog.samples) != manifest.metadata.get("source_count")
                or catalog.fingerprint != manifest.metadata.get("source_fingerprint")):
            raise ValueError("The original dataset has changed since this materialization was built; rebuild it first.")
        return catalog

    def _save_binding(self, manifest: DatasetManifest, value: dict[str, Any], db: Any) -> None:
        """Persist provenance only after all image copies have been validated."""
        from psycopg.types.json import Jsonb

        binding = value["materialization"]
        # The complete manifest is small provenance; it contains no frame rows,
        # boxes or embedding arrays. Bound it to the same metadata limit.
        metadata = manifest.to_dict()
        with db.transaction():
            db.execute("SELECT pg_advisory_xact_lock(%s,hashtext(%s))", (1296127042, manifest.build_id))
            row = db.execute(
                "SELECT manifest_sha256 FROM boxmot_attributes.materializations WHERE build_id=%s FOR UPDATE",
                (manifest.build_id,),
            ).fetchone()
            if row is not None and row["manifest_sha256"] != binding["manifest_sha256"]:
                raise ValueError("The cataloged materialization has changed; immutable builds must not be overwritten.")
            db.execute(
                "INSERT INTO boxmot_attributes.materializations(build_id,manifest_sha256,metadata) VALUES (%s,%s,%s) "
                "ON CONFLICT(build_id) DO UPDATE SET validated_at=clock_timestamp()",
                (manifest.build_id, binding["manifest_sha256"], Jsonb(metadata)),
            )
            db.execute(
                "INSERT INTO boxmot_attributes.materialization_recordings(recording_id,build_id,sequence_id,split) "
                "VALUES (%s,%s,%s,%s) ON CONFLICT(recording_id) DO NOTHING",
                (value["id"], manifest.build_id, binding["sequence_id"], binding["split"]),
            )
            saved = db.execute(
                "SELECT build_id,sequence_id,split FROM boxmot_attributes.materialization_recordings "
                "WHERE recording_id=%s", (value["id"],),
            ).fetchone()
            expected = {"build_id": manifest.build_id, "sequence_id": binding["sequence_id"], "split": binding["split"]}
            if saved != expected:
                raise ValueError("This recording is already bound to another materialization sequence.")
            _write_json(self.recordings.root / value["id"] / "manifest.json", value)

    def import_sequence(self, build_id: str, sequence_id: str, split: str) -> dict[str, Any]:
        """Reuse a retained sequence or verify and publish its first imported recording."""
        if not isinstance(build_id, str) or not _BUILD_ID.fullmatch(build_id):
            raise ValueError("Select a valid materialization build ID.")
        if any(not isinstance(value, str) or not 1 <= len(value) <= 256 for value in (sequence_id, split)):
            raise ValueError("Select a materialization sequence and split.")
        if not self._imports.acquire(blocking=False):
            raise RecordingConflict("Another materialization is being imported; retry when it finishes.")
        try:
            with self._import_lock(build_id, sequence_id, split) as db:
                return self._import_sequence(build_id, sequence_id, split, db)
        finally:
            self._imports.release()

    def _import_sequence(self, build_id: str, sequence_id: str, split: str, db: Any) -> dict[str, Any]:
        """Hold the import fence throughout lookup, validation, copying and publication."""
        directory = None
        try:
            path, manifest = self._build(build_id)
            digest = sha256_file(path / "manifest.json")
            with self.recordings.lock:
                existing = self._retained_materializations().get((build_id, split, sequence_id))
                if existing is not None:
                    value = self.recordings.ready(existing["id"])
                    if value["materialization"].get("manifest_sha256") != digest:
                        raise ValueError(
                            "The imported materialization has changed; immutable builds must not be overwritten."
                        )
                    # The manifest is the durable publication marker. Repair its
                    # provenance row if a process exited before the DB commit.
                    self._save_binding(manifest, value, db)
                    (self.recordings.root / value["id"] / "upload.json").unlink(missing_ok=True)
                    return {**self.recordings.summary(value), "materialization": value["materialization"]}
            validate_published_build(path, manifest=manifest)
            rows = self._rows(path, manifest).get((split, sequence_id))
            if not rows:
                raise KeyError("Unknown materialization sequence.")
            if len(rows) > self.config.max_frames:
                raise ValueError("The sequence exceeds the recording frame count limit.")
            catalog = self._catalog(manifest)
            sources = {sample.sample_id: sample for sample in catalog.samples}
            fps, origin = _timeline(rows, fallback_fps=manifest.metadata.get("fps"))
            files, selected = [], []
            for index, row in enumerate(rows):
                sample = sources.get(row["sample_id"])
                if sample is None or any(row[key] != getattr(sample, key) for key in (
                    "split", "sequence_id", "frame_index", "timestamp_s", "image_ref",
                )) or sample.image_size != (row["height"], row["width"]):
                    raise ValueError("Materialized samples no longer match their validated source catalog.")
                source = _contained(catalog.source_root / sample.image_ref, self.data_root)
                if source.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
                    raise ValueError("Platform materialization playback requires JPEG or PNG source frames.")
                files.append({"path": f"frames/{index:06d}{source.suffix.lower()}", "size": source.stat().st_size})
                selected.append((sample, source))
            value = self.recordings.create({"name": sequence_id[:100], "fps": fps, "files": files})
            directory = self.recordings.root / value["id"]
            frames, dimensions = [], set()
            for index, (sample, source) in enumerate(selected):
                suffix = ".png" if source.suffix.lower() == ".png" else ".jpg"
                target = directory / f"{index:06d}{suffix}"
                total, checksum = 0, hashlib.sha256()
                with source.open("rb") as incoming, target.open("xb") as outgoing:
                    for chunk in iter(lambda: incoming.read(1024 * 1024), b""):
                        total += len(chunk)
                        if total > files[index]["size"]:
                            raise ValueError("A source frame changed while it was being imported.")
                        checksum.update(chunk)
                        outgoing.write(chunk)
                    outgoing.flush()
                    os.fsync(outgoing.fileno())
                if total != files[index]["size"] or checksum.hexdigest() != sample.source_sha256:
                    raise ValueError("A source frame changed while it was being imported.")
                size = verify_image(target, expected_format="PNG" if suffix == ".png" else "JPEG")
                if size != (sample.image_size[1], sample.image_size[0]):
                    raise ValueError("A source frame's dimensions do not match its materialized detections.")
                dimensions.add(size)
                frames.append({"file": target.name, "timestamp_s": sample.timestamp_s - origin,
                               "sample_id": sample.sample_id, "sha256": sample.source_sha256,
                               "source_frame_index": sample.frame_index, "source_timestamp_s": sample.timestamp_s})
            if len(dimensions) != 1:
                raise ValueError("All frames in a recorded sequence must have the same dimensions.")
            if sha256_file(path / "manifest.json") != digest:
                raise ValueError("The materialization changed while it was being imported.")
            width, height = dimensions.pop()
            value.update(frames=frames, frame_count=len(frames), width=width, height=height,
                         duration_s=frames[-1]["timestamp_s"] + 1 / fps,
                         materialization={"build_id": build_id, "sequence_id": sequence_id, "split": split,
                                          "manifest_sha256": digest,
                                          "source_catalog_digest": catalog.fingerprint})
            value.pop("state", None)
            value.pop("file_count", None)
            value.pop("uploaded_files", None)
            with self.recordings.lock:
                self._save_binding(manifest, value, db)
                (directory / "upload.json").unlink(missing_ok=True)
            directory = None
            return {**self.recordings.summary(value), "materialization": value["materialization"]}
        except BaseException:
            if directory is not None:
                with self.recordings.lock:
                    # A published manifest can already be recovered by another
                    # importer after a lost connection rolls back this commit.
                    if not (directory / "manifest.json").is_file():
                        shutil.rmtree(directory, ignore_errors=True)
            raise
