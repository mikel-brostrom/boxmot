"""Atomic, bounded folder uploads; only finalized manifests are playable."""

from __future__ import annotations

import configparser
import json
import math
import os
import re
import shutil
import threading
import time
from collections import OrderedDict
from pathlib import Path, PurePosixPath
from typing import Any, BinaryIO
from uuid import uuid4

from boxmot_platform.engine.config.recordings import RecordingsConfig

MANIFEST_MAX_BYTES = 4 * 1024 * 1024
_ID = re.compile(r"[a-f0-9]{32}\Z")
_IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}
_FRAME_CATALOG_MAX_RECORDINGS = 16
_FRAME_CATALOG_MAX_ENTRIES = 200000


class RecordingConflict(RuntimeError):
    """The upload is busy, incomplete, already finalized, or exceeds capacity."""


def verify_image(path: Path, *, expected_format: str | None = None) -> tuple[int, int]:
    """Check encoded image dimensions before decoding any pixels."""
    from PIL import Image, UnidentifiedImageError

    try:
        with Image.open(path) as image:
            width, height = image.size
            if image.format not in {"JPEG", "PNG"} or not 1 <= width <= 8192 or not 1 <= height <= 8192:
                raise ValueError("Frames must be JPEG or PNG images of at most 8192 pixels per side.")
            if expected_format is not None and image.format != expected_format:
                raise ValueError("The image encoding must match its JPEG or PNG filename extension.")
            if width * height * 3 > 32 * 1024**2:
                raise ValueError("Decoded frames must fit the 32 MiB camera frame budget.")
            image.verify()
        with Image.open(path) as image:
            if getattr(image, "n_frames", 1) != 1:
                raise ValueError("Each uploaded file must contain one still image.")
            if image.getexif().get(274, 1) != 1:
                raise ValueError("Rotate and export frames with normal image orientation before uploading.")
            image.load()
        return width, height
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError):
        raise ValueError("The uploaded frame is not a valid, bounded JPEG or PNG image.") from None


def _fps(value: Any) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        or not 0 < value <= 240
    ):
        raise ValueError("Frame rate must be a finite number greater than 0 and at most 240.")
    return float(value)


def _write_json(path: Path, value: dict[str, Any]) -> None:
    """Publish metadata atomically after its bytes reach persistent storage."""
    temporary = path.with_suffix(".tmp")
    try:
        with temporary.open("w", encoding="utf-8") as stream:
            json.dump(value, stream, allow_nan=False, separators=(",", ":"))
            stream.flush()
            if stream.tell() > MANIFEST_MAX_BYTES:
                raise ValueError("The recording manifest exceeds the 4 MiB limit.")
            os.fsync(stream.fileno())
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def _read_json(path: Path) -> dict[str, Any]:
    if path.is_symlink() or path.stat().st_size > MANIFEST_MAX_BYTES:
        raise ValueError("Invalid recording metadata.")
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError("Invalid recording metadata.")
    return value


class RecordingStore:
    """Own one installation's recording volume through its single monitor process."""

    def __init__(self, config: RecordingsConfig) -> None:
        self.config = config
        self.root = Path(config.root).resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self.lock = threading.RLock()
        self._uploads = threading.BoundedSemaphore(4)
        self._frame_lock = threading.Lock()
        self._frame_catalogs: OrderedDict[str, tuple[tuple[int, ...], tuple[str, ...]]] = OrderedDict()
        self._frame_catalog_entries = 0

    def _directory(self, identity: str) -> Path:
        if not isinstance(identity, str) or not _ID.fullmatch(identity):
            raise KeyError("Unknown recording.")
        directory = self.root / identity
        if directory.is_symlink() or not directory.is_dir():
            raise KeyError("Unknown recording.")
        return directory

    def _upload(self, identity: str) -> tuple[Path, dict[str, Any]]:
        directory = self._directory(identity)
        if (directory / "manifest.json").exists():
            raise RecordingConflict("This recording is already ready.")
        return directory, _read_json(directory / "upload.json")

    def ready(self, identity: str) -> dict[str, Any]:
        """Return only a finalized, immutable recording manifest."""
        with self.lock:
            directory = self._directory(identity)
            if not (directory / "manifest.json").is_file():
                raise RecordingConflict("Finish uploading the image sequence before using it as a camera.")
            return _read_json(directory / "manifest.json")

    @staticmethod
    def summary(value: dict[str, Any]) -> dict[str, Any]:
        """Expose bounded UI metadata without internal paths or a frame catalog."""
        keys = ("id", "name", "fps", "frame_count", "duration_s", "width", "height", "created_at_unix_s", "total_bytes")
        result = {key: value[key] for key in keys if key in value}
        result["state"] = "ready" if "frames" in value else "uploading"
        if "files" in value:
            result.update(file_count=len(value["files"]), uploaded_files=len(value.get("uploaded", {})))
        return result

    def list(self) -> list[dict[str, Any]]:
        """List retained sources and incomplete uploads within this storage root."""
        with self.lock:
            result = []
            for directory in sorted(self.root.iterdir()):
                if not _ID.fullmatch(directory.name) or directory.is_symlink() or not directory.is_dir():
                    continue
                manifest = directory / "manifest.json"
                metadata = manifest if manifest.is_file() else directory / "upload.json"
                if metadata.is_file():
                    result.append(self.summary(_read_json(metadata)))
            return result

    def create(self, body: dict[str, Any]) -> dict[str, Any]:
        """Reserve capacity before receiving any image bytes."""
        if not isinstance(body, dict) or set(body) - {"name", "fps", "files"}:
            raise ValueError("Upload metadata requires name, files and optional fps.")
        name = body.get("name")
        if not isinstance(name, str) or not 1 <= len(name.strip()) <= 100 or any(ord(char) < 32 for char in name):
            raise ValueError("Recording name must contain 1 to 100 printable characters.")
        fps = _fps(body["fps"]) if body.get("fps") is not None else None
        files = body.get("files")
        if not isinstance(files, list) or not 1 <= len(files) <= self.config.max_frames + 1:
            raise ValueError("Select one bounded image sequence folder.")
        entries, paths, parents, metadata_paths = [], set(), set(), []
        total = 0
        for index, item in enumerate(files):
            if not isinstance(item, dict) or set(item) != {"path", "size"}:
                raise ValueError("Each file requires only path and size.")
            path, size = item["path"], item["size"]
            if (
                not isinstance(path, str)
                or not 1 <= len(path) <= 512
                or "\\" in path
                or any(ord(char) < 32 or ord(char) == 127 for char in path)
                or any(part in {"", ".", ".."} or len(part) > 255 for part in path.split("/"))
                or path in paths
                or PurePosixPath(path).is_absolute()
            ):
                raise ValueError("Files require unique relative folder paths without traversal components.")
            paths.add(path)
            source = PurePosixPath(path)
            metadata = source.name.casefold() == "seqinfo.ini"
            if not metadata and source.suffix.lower() not in _IMAGE_SUFFIXES:
                raise ValueError("Select JPEG/PNG frames and optional seqinfo.ini only.")
            maximum = 64 * 1024 if metadata else self.config.max_file_bytes
            if type(size) is not int or not 1 <= size <= maximum:
                raise ValueError("A file is empty or exceeds the upload file size limit.")
            if metadata:
                metadata_paths.append(source)
            else:
                parents.add(source.parent)
            suffix = ".png" if source.suffix.lower() == ".png" else ".jpg"
            entries.append({"path": path, "size": size, "file": "seqinfo.ini" if metadata else f"{index:06d}{suffix}"})
            total += size
        if len(parents) != 1 or len(metadata_paths) > 1:
            raise ValueError("Select one image sequence, not a folder containing several sequences.")
        parent = next(iter(parents))
        if metadata_paths and metadata_paths[0].parent not in {
            parent,
            parent.parent if parent.name == "img1" else parent,
        }:
            raise ValueError("seqinfo.ini must belong to the selected image sequence.")
        if len(entries) - len(metadata_paths) > self.config.max_frames:
            raise ValueError("The sequence exceeds the frame count limit.")
        if fps is None and not metadata_paths:
            raise ValueError("Enter a frame rate when the folder does not include seqinfo.ini.")
        if total > self.config.max_upload_bytes:
            raise ValueError("The sequence exceeds the upload size limit.")
        with self.lock:
            retained = self.list()
            if (
                len(retained) >= self.config.max_recordings
                or sum(item["total_bytes"] for item in retained) + total > self.config.max_total_bytes
            ):
                raise RecordingConflict("Recording storage is full; remove an unused upload or recording.")
            identity = uuid4().hex
            value = {
                "id": identity,
                "name": name.strip(),
                "fps": fps,
                "files": entries,
                "uploaded": {},
                "total_bytes": total,
                "created_at_unix_s": time.time(),
            }
            directory = self.root / identity
            directory.mkdir()
            try:
                _write_json(directory / "upload.json", value)
            except BaseException:
                shutil.rmtree(directory)
                raise
            return self.summary(value)

    def upload(self, identity: str, index: int, stream: BinaryIO, length: int) -> dict[str, Any]:
        """Receive one file with bounded memory and synchronous backpressure."""
        if not self._uploads.acquire(blocking=False):
            raise RecordingConflict("Too many concurrent uploads; retry shortly.")
        temporary = None
        try:
            with self.lock:
                directory, value = self._upload(identity)
                if type(index) is not int or not 0 <= index < len(value["files"]):
                    raise KeyError("Unknown upload file.")
                entry = value["files"][index]
                if length != entry["size"]:
                    raise ValueError("Upload length does not match the declared file size.")
                temporary = directory / f"{index:06d}.part"
                with temporary.open("wb") as target:
                    remaining = length
                    deadline = time.monotonic() + 60
                    while remaining:
                        if time.monotonic() > deadline:
                            raise ValueError("File upload timed out; retry this file.")
                        chunk = stream.read(min(64 * 1024, remaining))
                        if not chunk:
                            raise ValueError("Incomplete file upload; retry this file.")
                        target.write(chunk)
                        remaining -= len(chunk)
                    target.flush()
                    os.fsync(target.fileno())
                if entry["file"] != "seqinfo.ini":
                    width, height = verify_image(
                        temporary, expected_format="PNG" if entry["file"].endswith(".png") else "JPEG"
                    )
                    value["uploaded"][str(index)] = {"width": width, "height": height}
                else:
                    self._sequence_info(temporary)
                    value["uploaded"][str(index)] = {}
                temporary.replace(directory / entry["file"])
                _write_json(directory / "upload.json", value)
                return self.summary(value)
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)
            self._uploads.release()

    @staticmethod
    def _sequence_info(path: Path) -> dict[str, Any]:
        """Read only sequence metadata, never file locations from the INI file."""
        parser = configparser.ConfigParser(interpolation=None)
        try:
            parser.read_string(path.read_text(encoding="utf-8-sig"))
            sections = [name for name in parser.sections() if name.casefold() == "sequence"]
            if len(sections) != 1:
                raise ValueError("Select one unambiguous Sequence section.")
            section = parser[sections[0]]
            result = {"fps": _fps(float(section["frameRate"]))}
            for key, field in (("seqLength", "frame_count"), ("imWidth", "width"), ("imHeight", "height")):
                if key in section:
                    result[field] = int(section[key])
                    if result[field] < 1:
                        raise ValueError("Invalid sequence size.")
            return result
        except (UnicodeError, configparser.Error, KeyError, ValueError):
            raise ValueError(
                "seqinfo.ini requires a valid [Sequence] frameRate and positive sequence dimensions."
            ) from None

    def complete(self, identity: str) -> dict[str, Any]:
        """Validate the complete sequence before publishing its playback manifest."""
        with self.lock:
            directory = self._directory(identity)
            if (directory / "manifest.json").is_file():
                return self.summary(self.ready(identity))
            _, upload = self._upload(identity)
            if len(upload["uploaded"]) != len(upload["files"]):
                raise RecordingConflict("Upload every file before finishing this recording.")
            for entry in upload["files"]:
                path = directory / entry["file"]
                if path.is_symlink() or not path.is_file() or path.stat().st_size != entry["size"]:
                    raise RecordingConflict("An uploaded file is missing or incomplete; upload it again.")
            frames = [(index, item) for index, item in enumerate(upload["files"]) if item["file"] != "seqinfo.ini"]
            dimensions = {
                (upload["uploaded"][str(index)]["width"], upload["uploaded"][str(index)]["height"])
                for index, _ in frames
            }
            if len(dimensions) != 1:
                raise ValueError("All frames must have the same dimensions.")
            width, height = dimensions.pop()
            names = [PurePosixPath(item["path"]).stem for _, item in frames]
            if all(name.isdecimal() for name in names):
                numbers = sorted(int(name) for name in names)
                if numbers != list(range(numbers[0], numbers[0] + len(numbers))):
                    raise ValueError("Numbered frames must have unique, consecutive frame numbers.")
            frames.sort(
                key=lambda pair: [
                    int(part) if part.isdecimal() else part.lower() for part in re.split(r"(\d+)", pair[1]["path"])
                ]
            )
            info = self._sequence_info(directory / "seqinfo.ini") if (directory / "seqinfo.ini").is_file() else {}
            fps = info.get("fps", upload["fps"])
            if (
                upload["fps"] is not None
                and info.get("fps") is not None
                and not math.isclose(upload["fps"], info["fps"])
            ):
                raise ValueError("The entered frame rate differs from seqinfo.ini.")
            for key, actual in (("frame_count", len(frames)), ("width", width), ("height", height)):
                if key in info and info[key] != actual:
                    raise ValueError(f"seqinfo.ini {key} does not match the uploaded frames.")
            value = {
                "id": identity,
                "name": upload["name"],
                "fps": fps,
                "frames": [
                    {"file": item["file"], "timestamp_s": position / fps} for position, (_, item) in enumerate(frames)
                ],
                "frame_count": len(frames),
                "duration_s": len(frames) / fps,
                "width": width,
                "height": height,
                "total_bytes": upload["total_bytes"],
                "created_at_unix_s": upload["created_at_unix_s"],
            }
            _write_json(directory / "manifest.json", value)
            (directory / "upload.json").unlink(missing_ok=True)
            return self.summary(value)

    def preview(self, identity: str) -> tuple[bytes, str]:
        """Read the first validated image for source setup before playback starts."""
        return self.frame(identity, 0)

    def frame(self, identity: str, index: int) -> tuple[bytes, str]:
        """Read an original source image by its immutable zero-based frame index."""
        directory = self._directory(identity)
        # Finalized files are immutable. Do not serialize playback behind uploads
        # or reparse a potentially 100,000-frame manifest for every image.
        with self._frame_lock:
            manifest_path = directory / "manifest.json"
            if not manifest_path.is_file():
                raise RecordingConflict("Finish uploading the image sequence before using it as a camera.")
            info = manifest_path.stat(follow_symlinks=False)
            if manifest_path.is_symlink() or info.st_size > MANIFEST_MAX_BYTES:
                raise ValueError("Invalid recording metadata.")
            signature = (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns)
            cached = self._frame_catalogs.get(identity)
            if cached is None or cached[0] != signature:
                if cached is not None:
                    self._frame_catalog_entries -= len(self._frame_catalogs.pop(identity)[1])
                manifest = _read_json(manifest_path)
                frames = manifest.get("frames")
                if not isinstance(frames, list) or not 1 <= len(frames) <= self.config.max_frames:
                    raise ValueError("Invalid recording frame catalog.")
                if any(
                    not isinstance(frame, dict) or not isinstance(frame.get("file"), str)
                    or not re.fullmatch(r"[0-9]{6}\.(jpg|png)", frame["file"])
                    for frame in frames
                ):
                    raise ValueError("Invalid recording frame path.")
                filenames = tuple(frame["file"] for frame in frames)
                while self._frame_catalogs and (
                    len(self._frame_catalogs) >= _FRAME_CATALOG_MAX_RECORDINGS
                    or self._frame_catalog_entries + len(filenames) > _FRAME_CATALOG_MAX_ENTRIES
                ):
                    self._frame_catalog_entries -= len(self._frame_catalogs.popitem(last=False)[1][1])
                self._frame_catalogs[identity] = (signature, filenames)
                self._frame_catalog_entries += len(filenames)
            else:
                filenames = cached[1]
                self._frame_catalogs.move_to_end(identity)
            if type(index) is not int or not 0 <= index < len(filenames):
                raise KeyError("Unknown recording frame.")
            path = directory / filenames[index]
        if path.is_symlink() or not path.is_file() or path.stat().st_size > self.config.max_file_bytes:
            raise ValueError("Recording frame is unavailable.")
        with path.open("rb") as stream:
            data = stream.read(self.config.max_file_bytes + 1)
        if len(data) > self.config.max_file_bytes:
            raise ValueError("Recording frame is unavailable.")
        return data, "image/png" if path.suffix == ".png" else "image/jpeg"

    def delete(self, identity: str) -> None:
        """Remove an upload or unused recording after the gateway checks references."""
        with self.lock:
            shutil.rmtree(self._directory(identity))
            with self._frame_lock:
                cached = self._frame_catalogs.pop(identity, None)
                if cached is not None:
                    self._frame_catalog_entries -= len(cached[1])
