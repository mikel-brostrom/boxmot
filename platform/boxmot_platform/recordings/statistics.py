"""Bounded materialization summaries without decoding cached vectors or masks."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

from boxmot.datasets.manifest import DatasetManifest
from boxmot.datasets.schema import (
    ARTIFACT_SCHEMAS,
    EMBEDDINGS_ARTIFACT,
    INSTANCES_ARTIFACT,
    MASKS_ARTIFACT,
    SAMPLES_ARTIFACT,
    embeddings_schema,
    instances_schema,
)
from boxmot.datasets.storage import ENCODER_FINGERPRINT_METADATA_KEY, artifact_files

_BATCH_ROWS = 4096
_MAX_SEQUENCES = 1024
_SAMPLE_COLUMNS = ["sample_id", "split", "sequence_id", "frame_index", "timestamp_s", "height", "width"]


def _validated_files(path: Path, manifest: DatasetManifest) -> dict[str, tuple[Path, ...]]:
    """Check declared schemas, byte sizes and footer counts without reading payloads."""
    import pyarrow.parquet as pq

    result = {}
    for artifact in manifest.artifacts:
        files = artifact_files(path / artifact.path)
        if tuple(file.relative_to(path).as_posix() for file in files) != tuple(s.path for s in artifact.shards):
            raise ValueError(f"The {artifact.name} shard list differs from the materialization manifest.")
        expected = (
            instances_schema(manifest.box_type) if artifact.name == INSTANCES_ARTIFACT
            else embeddings_schema(artifact.metadata["dim"]) if artifact.name == EMBEDDINGS_ARTIFACT
            else ARTIFACT_SCHEMAS[artifact.name]()
        )
        rows, size = 0, 0
        for file, shard in zip(files, artifact.shards):
            actual_size = file.stat().st_size
            if actual_size != shard.size_bytes:
                raise ValueError(f"The {artifact.name} shard size differs from the materialization manifest.")
            with pq.ParquetFile(file) as parquet:
                if not parquet.schema_arrow.equals(expected, check_metadata=False):
                    raise ValueError(f"The {artifact.name} Parquet schema is invalid.")
                if parquet.metadata.num_rows != shard.rows:
                    raise ValueError(f"The {artifact.name} shard row count differs from the materialization manifest.")
                for index in range(parquet.metadata.num_row_groups):
                    group = parquet.metadata.row_group(index)
                    if any(group.column(column).compression.upper() != "ZSTD"
                           for column in range(group.num_columns)):
                        raise ValueError(f"The {artifact.name} Parquet compression is invalid.")
                if artifact.name == EMBEDDINGS_ARTIFACT:
                    actual_encoder = (parquet.schema_arrow.metadata or {}).get(ENCODER_FINGERPRINT_METADATA_KEY)
                    if actual_encoder != artifact.metadata["encoder_fingerprint"].encode("ascii"):
                        raise ValueError("The embedding encoder differs from the materialization manifest.")
                rows += parquet.metadata.num_rows
            size += actual_size
        if rows != artifact.rows or rows != manifest.counts[artifact.name] or size != artifact.size_bytes:
            raise ValueError(f"The {artifact.name} totals differ from the materialization manifest.")
        result[artifact.name] = files
    for name in (EMBEDDINGS_ARTIFACT, MASKS_ARTIFACT):
        if name in result and manifest.counts[name] != manifest.counts[INSTANCES_ARTIFACT]:
            raise ValueError(f"The {name} row count does not match the cached detection count.")
    return result


def _model_name(manifest: DatasetManifest, component: str) -> str | None:
    """Return a model filename while keeping machine-local artifact paths private."""
    components = manifest.metadata.get("components")
    item = components.get(component) if isinstance(components, Mapping) else None
    if not isinstance(item, Mapping):
        stage_name = "detect" if component == "detector" else "embed"
        item = next((stage.component for stage in manifest.stages if stage.name == stage_name), None)
    if not isinstance(item, Mapping):
        return None
    artifact = item.get("artifact")
    reference = artifact.get("path") if isinstance(artifact, Mapping) else None
    spec = item.get("spec")
    if not isinstance(reference, str) and isinstance(spec, Mapping):
        reference = spec.get("artifact")
    if not isinstance(reference, str):
        return None
    return reference.replace("\\", "/").rsplit("/", 1)[-1] or None


def compute_materialization_statistics(
    path: Path, manifest: DatasetManifest, *,
    timeline: Callable[[list[dict[str, Any]]], tuple[float, float]],
) -> dict[str, Any]:
    """Count frame observations by streaming sample keys, never embedding values."""
    import pyarrow.parquet as pq

    files = _validated_files(path, manifest)
    samples: dict[str, dict[str, Any]] = {}
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    frame_keys: set[tuple[str, str, int]] = set()
    for file in files[SAMPLES_ARTIFACT]:
        with pq.ParquetFile(file) as parquet:
            for batch in parquet.iter_batches(batch_size=_BATCH_ROWS, columns=_SAMPLE_COLUMNS):
                for row in batch.to_pylist():
                    sample_id, split, sequence = row["sample_id"], row["split"], row["sequence_id"]
                    if any(not isinstance(value, str) or not value for value in (sample_id, split, sequence)):
                        raise ValueError("Materialization samples require nonempty sample, split and sequence IDs.")
                    if sample_id in samples:
                        raise ValueError("Materialization sample IDs must be unique.")
                    if (type(row["frame_index"]) is not int or row["frame_index"] < 0
                            or type(row["height"]) is not int or type(row["width"]) is not int
                            or row["height"] <= 0 or row["width"] <= 0):
                        raise ValueError("Materialization samples have invalid frame indices or image dimensions.")
                    key = (split, sequence, row["frame_index"])
                    if key in frame_keys:
                        raise ValueError("Materialization sequences require unique frame indices.")
                    frame_keys.add(key)
                    samples[sample_id] = row
                    grouped[(split, sequence)].append(row)
                    if len(samples) > manifest.counts[SAMPLES_ARTIFACT] or len(grouped) > _MAX_SEQUENCES:
                        raise ValueError("The materialization exceeds the bounded statistics catalog.")
    if len(samples) != manifest.counts[SAMPLES_ARTIFACT]:
        raise ValueError("The materialization sample count differs from its manifest.")
    counts = dict.fromkeys(samples, 0)
    detection_count = 0
    for file in files[INSTANCES_ARTIFACT]:
        with pq.ParquetFile(file) as parquet:
            for batch in parquet.iter_batches(batch_size=_BATCH_ROWS, columns=["sample_id"]):
                for sample_id in batch.column(0).to_pylist():
                    if sample_id not in counts:
                        raise ValueError("A cached detection references an unknown materialization sample.")
                    counts[sample_id] += 1
                    detection_count += 1
    if detection_count != manifest.counts[INSTANCES_ARTIFACT]:
        raise ValueError("The detection count differs from the materialization manifest.")
    sequences = []
    for (split, sequence), rows in sorted(grouped.items()):
        rows.sort(key=lambda row: row["frame_index"])
        if len({(row["width"], row["height"]) for row in rows}) != 1:
            raise ValueError("Materialization sequence frames have inconsistent image dimensions.")
        per_frame = [counts[row["sample_id"]] for row in rows]
        sequence_count = sum(per_frame)
        summary = {"sequence_id": sequence, "split": split, "frame_count": len(rows),
                   "detection_count": sequence_count, "mean_detections_per_frame": sequence_count / len(rows),
                   "empty_frame_count": per_frame.count(0), "max_detections_per_frame": max(per_frame),
                   "duration_s": None, "fps": None, "width": rows[0]["width"], "height": rows[0]["height"]}
        try:
            fps, origin = timeline(rows)
            summary.update(fps=fps, duration_s=rows[-1]["timestamp_s"] - origin + 1 / fps, available=True)
        except ValueError as exc:
            summary.update(available=False, error=str(exc))
        sequences.append(summary)
    artifact_sizes = {"samples": 0, "detections": 0, "embeddings": 0, "masks": 0}
    for artifact in manifest.artifacts:
        artifact_sizes["detections" if artifact.name == INSTANCES_ARTIFACT else artifact.name] = artifact.size_bytes
    return {
        "build_id": manifest.build_id, "created_at": manifest.created_at,
        "frame_count": len(samples), "detection_count": detection_count,
        "embedding_count": manifest.counts.get(EMBEDDINGS_ARTIFACT, 0),
        "embedding_dimension": manifest.artifact(EMBEDDINGS_ARTIFACT).metadata["dim"]
        if manifest.publish.embeddings else None,
        "cache_size_bytes": sum(artifact_sizes.values()), "artifact_sizes": artifact_sizes,
        "mean_detections_per_frame": detection_count / len(samples),
        "empty_frame_count": sum(count == 0 for count in counts.values()),
        "max_detections_per_frame": max(counts.values()),
        "detector": _model_name(manifest, "detector"), "reid": _model_name(manifest, "reid"),
        "sequences": sequences,
    }
