"""Bounded, opt-in storage for uploaded image sequences."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from boxmot.utils.config import ConfigurationError


@dataclass(frozen=True, slots=True)
class RecordingsConfig:
    """Administrator-owned recording storage and upload budgets."""

    enabled: bool = False
    root: str = "/recordings"
    materializations_root: str | None = None
    materialization_data_root: str | None = None
    max_frames: int = 10000
    max_file_bytes: int = 16 * 1024 * 1024
    max_upload_bytes: int = 2 * 1024**3
    max_total_bytes: int = 10 * 1024**3
    max_recordings: int = 64

    def __post_init__(self) -> None:
        if type(self.enabled) is not bool:
            raise ConfigurationError("recordings.enabled must be a boolean.")
        if not isinstance(self.root, str) or not Path(self.root).is_absolute() or "\x00" in self.root:
            raise ConfigurationError("recordings.root must be an absolute storage directory.")
        for field in ("materializations_root", "materialization_data_root"):
            value = getattr(self, field)
            if value is not None and (
                not isinstance(value, str) or "\x00" in value
                or not Path(value).is_absolute() or ".." in Path(value).parts
            ):
                raise ConfigurationError(f"recordings.{field} must be an absolute directory or null.")
        if (self.materializations_root is None) != (self.materialization_data_root is None):
            raise ConfigurationError("Materializations require both build and source data directories.")
        if self.materializations_root is not None and not self.enabled:
            raise ConfigurationError("Materializations require recordings.enabled.")
        for field, maximum in (
            ("max_frames", 100000),
            ("max_file_bytes", 64 * 1024**2),
            ("max_upload_bytes", 100 * 1024**3),
            ("max_total_bytes", 1024**4),
            ("max_recordings", 1024),
        ):
            value = getattr(self, field)
            if type(value) is not int or not 1 <= value <= maximum:
                raise ConfigurationError(f"recordings.{field} must be an integer between 1 and {maximum}.")
        if self.max_upload_bytes > self.max_total_bytes:
            raise ConfigurationError("recordings.max_upload_bytes cannot exceed max_total_bytes.")
