"""Validated settings for the Helm observation viewer and its bounded archive."""

from __future__ import annotations

import math
from dataclasses import dataclass

from boxmot.utils.config import ConfigurationError


@dataclass(frozen=True, slots=True)
class IncidentMonitorConfig:
    """Enable zone rules and incident evidence in the monitor."""

    enabled: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.enabled, bool):
            raise ConfigurationError("incidents.enabled must be a boolean.")


@dataclass(frozen=True, slots=True)
class CalibrationConfig:
    """Enable calibration with separate snapshot budgets."""

    enabled: bool = False
    capture_retention_seconds: int = 86400
    capture_max_bytes: int = 64 * 1024 * 1024

    def __post_init__(self) -> None:
        if not isinstance(self.enabled, bool):
            raise ConfigurationError("calibration.enabled must be a boolean.")
        for name, maximum in (("capture_retention_seconds", 604800), ("capture_max_bytes", 1024 * 1024 * 1024)):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or not 1 <= value <= maximum:
                raise ConfigurationError(f"calibration.{name} must be an integer between 1 and {maximum}.")


@dataclass(frozen=True, slots=True)
class PreviewConfig:
    """Opt-in sampled imagery; limits apply independently to each camera."""

    enabled: bool = False
    fps: float = 1.0
    retention_seconds: int = 3600
    max_frames: int = 1800
    max_bytes: int = 128 * 1024 * 1024
    width: int = 1280
    crop_retention_seconds: int = 86400
    crop_max_bytes: int = 128 * 1024 * 1024

    def __post_init__(self) -> None:
        if not isinstance(self.enabled, bool):
            raise ConfigurationError("preview.enabled must be a boolean.")
        if isinstance(self.fps, bool) or not isinstance(self.fps, (int, float)) or not math.isfinite(self.fps):
            raise ConfigurationError("preview.fps must be finite.")
        if not 0.1 <= self.fps <= 5:
            raise ConfigurationError("preview.fps must be between 0.1 and 5.")
        for name, maximum in (
            ("retention_seconds", 604800),
            ("max_frames", 10000),
            ("max_bytes", 1024 * 1024 * 1024),
            ("width", 1920),
            ("crop_retention_seconds", 604800),
            ("crop_max_bytes", 1024 * 1024 * 1024),
        ):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or not 1 <= value <= maximum:
                raise ConfigurationError(f"preview.{name} must be an integer between 1 and {maximum}.")
