"""Immutable MOT datasets assembled from validated recording uploads."""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
from pathlib import Path
from typing import Any

from boxmot_platform.engine.config.research import ResearchConfig
from boxmot_platform.recordings.store import RecordingStore

_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,99}\Z")
_SPLITS = frozenset({"train", "val", "test"})


def canonical_json(value: Any) -> bytes:
    """Encode stable, finite JSON for dataset and request identities."""
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")


def digest(value: Any) -> str:
    """Identify a canonical manifest without relying on mutable display names."""
    return hashlib.sha256(canonical_json(value)).hexdigest()


def text(value: Any, name: str, maximum: int = 100) -> str:
    """Validate display text without accepting control characters."""
    if (
        not isinstance(value, str) or not 1 <= len(value.strip()) <= maximum
        or any(ord(char) < 32 or ord(char) == 127 for char in value)
    ):
        raise ValueError(f"{name} must contain 1 to {maximum} printable characters.")
    return value.strip()


def ground_truth(value: Any, *, frame_count: int, maximum: int) -> tuple[str | None, int]:
    """Validate MOT17 ground truth and return a canonical nine-column file.

    MOT annotations use one-based frames, positive track identities, pixel XYWH,
    inclusion flag, class ID and visibility. Duplicate frame/identity pairs and
    nonfinite values are rejected before anything reaches an evaluation worker.
    """
    if value is None:
        return None, 0
    if not isinstance(value, str) or len(value.encode("utf-8")) > maximum:
        raise ValueError("Ground truth must be bounded UTF-8 MOT text.")
    rows: dict[tuple[int, int], str] = {}
    for number, line in enumerate(value.splitlines(), start=1):
        if not line.strip():
            continue
        columns = line.split(",")
        if len(columns) != 9:
            raise ValueError(f"Ground truth line {number} requires nine MOT17 columns.")
        try:
            values = [float(column) for column in columns]
        except ValueError:
            raise ValueError(f"Ground truth line {number} contains nonnumeric values.") from None
        if not all(math.isfinite(item) for item in values):
            raise ValueError(f"Ground truth line {number} contains nonfinite values.")
        frame, track, x, y, width, height, include, class_id, visibility = values
        if (
            frame != int(frame) or not 1 <= frame <= frame_count
            or track != int(track) or not 1 <= track <= 2**31 - 1
            or not 0 < width <= 100000 or not 0 < height <= 100000
            or abs(x) > 100000 or abs(y) > 100000
            or include not in (0, 1) or class_id != int(class_id) or not 1 <= class_id <= 13
            or not 0 <= visibility <= 1
        ):
            raise ValueError(f"Ground truth line {number} has invalid MOT17 fields or frame bounds.")
        key = (int(frame), int(track))
        if key in rows:
            raise ValueError(f"Ground truth repeats frame {key[0]} and track {key[1]}.")
        rows[key] = ",".join(format(item, ".15g") for item in values)
    # An explicitly empty file represents a reviewed sequence with no objects.
    return "".join(rows[key] + "\n" for key in sorted(rows)), len(rows)


def prepare_dataset(
    body: dict[str, Any], config: ResearchConfig, recordings: RecordingStore, staging: Path,
) -> dict[str, Any]:
    """Hardlink source images and write validated annotations into a MOT layout.

    The caller holds the recording-store lock and the research catalog lock.
    Source images are never rewritten, transformed, or duplicated in storage.
    """
    if not isinstance(body, dict) or set(body) - {"name", "sequences", "request_id"}:
        raise ValueError("Dataset registration requires name and sequences.")
    name = text(body.get("name"), "Dataset name")
    entries = body.get("sequences")
    if not isinstance(entries, list) or not 1 <= len(entries) <= config.max_sequences:
        raise ValueError(f"Select between 1 and {config.max_sequences} recording sequences.")
    names, recordings_seen = set(), set()
    sequences = []
    total_frames = total_gt_bytes = total_raw_gt_bytes = 0
    for entry in entries:
        if not isinstance(entry, dict) or set(entry) - {"recording_id", "name", "split", "ground_truth"}:
            raise ValueError("Each sequence requires recording_id, name, split and optional ground_truth.")
        sequence_name, split = entry.get("name"), entry.get("split")
        if not isinstance(sequence_name, str) or _NAME.fullmatch(sequence_name) is None:
            raise ValueError("Sequence names require 1 to 100 letters, digits, underscores or hyphens.")
        if not isinstance(split, str) or split not in _SPLITS:
            raise ValueError("Assign each sequence to train, val or test.")
        recording_id = entry.get("recording_id")
        if not isinstance(recording_id, str) or re.fullmatch(r"[a-f0-9]{32}", recording_id) is None:
            raise ValueError("Each sequence requires an uploaded recording identity.")
        if sequence_name.casefold() in names or recording_id in recordings_seen:
            raise ValueError("A dataset cannot repeat a sequence name or recording across splits.")
        manifest = recordings.ready(entry.get("recording_id"))
        names.add(sequence_name.casefold())
        recordings_seen.add(manifest["id"])
        total_frames += manifest["frame_count"]
        if total_frames > config.max_frames:
            raise ValueError("The dataset exceeds its frame count budget.")
        raw_gt = entry.get("ground_truth")
        total_raw_gt_bytes += len(raw_gt.encode("utf-8")) if isinstance(raw_gt, str) else 0
        if total_raw_gt_bytes > config.max_ground_truth_bytes:
            raise ValueError("Dataset ground truth exceeds its total byte budget.")
        gt, gt_rows = ground_truth(
            entry.get("ground_truth"), frame_count=manifest["frame_count"], maximum=config.max_ground_truth_bytes,
        )
        total_gt_bytes += len(gt.encode("utf-8")) if gt is not None else 0
        if total_gt_bytes > config.max_ground_truth_bytes:
            raise ValueError("Dataset ground truth exceeds its total byte budget.")
        directory = staging / split / sequence_name
        (directory / "img1").mkdir(parents=True)
        frames = manifest["frames"]
        suffixes = {Path(frame["file"]).suffix for frame in frames}
        if len(suffixes) != 1 or not suffixes <= {".jpg", ".png"}:
            raise ValueError("Research sequences require a consistent JPEG or PNG frame encoding.")
        suffix = suffixes.pop()
        sequence_hash = hashlib.sha256()
        for index, frame in enumerate(frames, start=1):
            filename = frame["file"]
            if not isinstance(filename, str) or re.fullmatch(r"[0-9]{6}\.(jpg|png)", filename) is None:
                raise ValueError("Invalid recording frame path.")
            source = recordings.root / manifest["id"] / filename
            if (source.is_symlink() or not source.is_file()
                or source.stat().st_size > recordings.config.max_file_bytes):
                raise ValueError("A recording frame is unavailable.")
            target = directory / "img1" / f"{index:06d}{suffix}"
            os.link(source, target, follow_symlinks=False)
            if target.is_symlink():
                raise ValueError("A recording frame changed during registration.")
            frame_hash = hashlib.sha256()
            with target.open("rb") as stream:
                for block in iter(lambda: stream.read(1024 * 1024), b""):
                    frame_hash.update(block)
            sequence_hash.update(frame_hash.digest())
        if gt is not None:
            (directory / "gt").mkdir()
            (directory / "gt" / "gt.txt").write_text(gt, encoding="utf-8")
        (directory / "seqinfo.ini").write_text(
            f"[Sequence]\nname={sequence_name}\nimDir=img1\nframeRate={manifest['fps']:g}\n"
            f"seqLength={manifest['frame_count']}\nimWidth={manifest['width']}\n"
            f"imHeight={manifest['height']}\nimExt={suffix}\n", encoding="utf-8",
        )
        sequences.append({
            "recording_id": manifest["id"], "name": sequence_name, "split": split,
            "frame_count": manifest["frame_count"], "fps": manifest["fps"],
            "width": manifest["width"], "height": manifest["height"], "image_suffix": suffix,
            "has_ground_truth": gt is not None, "ground_truth_rows": gt_rows,
            "ground_truth_sha256": hashlib.sha256(gt.encode("utf-8")).hexdigest() if gt is not None else None,
            "content_id": sequence_hash.hexdigest(),
        })
    sequences.sort(key=lambda item: (item["split"], item["name"]))
    # Uploaded recording IDs identify provenance, not image content. Identical
    # frames with the same names/splits/annotations produce one dataset version.
    identity = digest([{key: value for key, value in item.items() if key != "recording_id"} for item in sequences])
    result = {
        "id": identity, "name": name, "sequences": sequences,
        "splits": sorted({item["split"] for item in sequences}),
        "frame_count": total_frames, "ground_truth_bytes": total_gt_bytes,
    }
    (staging / "manifest.json").write_bytes(canonical_json(result))
    return result
