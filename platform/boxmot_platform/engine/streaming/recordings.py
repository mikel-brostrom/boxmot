"""Sequential, bounded image decoding for uploaded recordings."""

from __future__ import annotations

import json
import math
import re
import time
from pathlib import Path
from typing import Any

import numpy as np

from boxmot.utils.config import ConfigurationError
from boxmot_platform.engine.streaming.capture import CapturedFrame


class CaptureFinished(Exception):
    """The last frame of a finite recording has been consumed successfully."""


class RecordingCapture:
    """Pull one frame at a time; inference speed never discards recorded frames."""

    def __init__(self, root: Path, recording_id: str, *, max_frame_bytes: int) -> None:
        if not isinstance(recording_id, str) or not re.fullmatch(r"[a-f0-9]{32}", recording_id):
            raise ConfigurationError("Invalid recording identity.")
        self.directory = Path(root) / recording_id
        self.max_frame_bytes = max_frame_bytes
        self.index = 0
        self.closed = False
        manifest_path = self.directory / "manifest.json"
        try:
            if self.directory.is_symlink() or self.directory.resolve().parent != Path(root).resolve():
                raise ValueError("Invalid recording directory.")
            if manifest_path.is_symlink() or manifest_path.stat().st_size > 4 * 1024 * 1024:
                raise ValueError("Invalid recording manifest.")
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            self._validate_manifest(manifest, recording_id)
        except (OSError, ValueError, TypeError, KeyError):
            raise ConfigurationError("Recording is unavailable or its manifest is invalid.") from None
        self.frames: list[dict[str, Any]] = manifest["frames"]
        self.width, self.height = manifest["width"], manifest["height"]
        if self.width * self.height * 3 > max_frame_bytes:
            raise ConfigurationError("Recording frames exceed the configured max_frame_bytes budget.")
        self.frame_count = len(self.frames)
        self.fps = float(manifest["fps"])
        self.duration_s = float(manifest["duration_s"])
        self.name = manifest["name"]

    @staticmethod
    def _validate_manifest(manifest: Any, recording_id: str) -> None:
        """Require bounded, ordered frame metadata without arbitrary filesystem paths."""
        if not isinstance(manifest, dict) or manifest.get("id") != recording_id:
            raise ValueError("Recording manifest identity does not match.")
        frames = manifest["frames"]
        if not isinstance(frames, list) or not 1 <= len(frames) <= 100000:
            raise ValueError("Invalid recording frame count.")
        if type(manifest["frame_count"]) is not int or manifest["frame_count"] != len(frames):
            raise ValueError("Recording frame count does not match.")
        for field in ("fps", "duration_s"):
            value = manifest[field]
            if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
                raise ValueError("Invalid recording timing.")
        if not isinstance(manifest["name"], str) or not manifest["name"].strip():
            raise ValueError("Recording requires a name.")
        if any(type(manifest[dimension]) is not int or not 1 <= manifest[dimension] <= 8192
               for dimension in ("width", "height")):
            raise ValueError("Invalid recording dimensions.")
        previous = -1.0
        names = set()
        for frame in frames:
            name, timestamp = frame["file"], frame["timestamp_s"]
            if not isinstance(name, str) or not re.fullmatch(r"[0-9]{6,9}\.(jpg|png)", name) or name in names:
                raise ValueError("Invalid recording frame name.")
            if (
                type(timestamp) not in (int, float)
                or not math.isfinite(timestamp)
                or timestamp < 0
                or timestamp <= previous
                or timestamp >= manifest["duration_s"]
            ):
                raise ValueError("Recording timestamps must increase.")
            names.add(name)
            previous = timestamp

    def next(self) -> CapturedFrame:
        """Decode the next bounded image and retain its authored media timestamp."""
        from PIL import Image, UnidentifiedImageError

        if self.closed or self.index == self.frame_count:
            raise CaptureFinished()
        frame = self.frames[self.index]
        path = self.directory / frame["file"]
        try:
            if path.is_symlink() or not path.is_file() or path.stat().st_size > 64 * 1024 * 1024:
                raise ValueError("Invalid recording frame.")
            with Image.open(path) as image:
                width, height = image.size
                if (
                    image.format not in {"JPEG", "PNG"}
                    or not 1 <= width <= 8192
                    or not 1 <= height <= 8192
                    or width * height * 3 > self.max_frame_bytes
                    or (width, height) != (self.width, self.height)
                    or getattr(image, "n_frames", 1) != 1
                    or image.getexif().get(274, 1) != 1
                ):
                    raise ValueError("Recording frame exceeds the configured image bounds.")
                pixels = np.asarray(image.convert("RGB"))[:, :, ::-1].copy()
        except (OSError, ValueError, UnidentifiedImageError, Image.DecompressionBombError):
            raise ConfigurationError(f"Cannot decode recording frame {self.index + 1}.") from None
        result = CapturedFrame(pixels, self.index, float(frame["timestamp_s"]), time.monotonic(), time.time())
        self.index += 1
        return result

    def close(self) -> None:
        """Stop future decoding; individual frame files are closed after each read."""
        self.closed = True
