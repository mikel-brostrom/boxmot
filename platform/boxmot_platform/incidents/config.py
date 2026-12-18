"""Bounded camera incident processing and evidence retention settings."""

from __future__ import annotations

import math
from dataclasses import dataclass

from boxmot.utils.config import ConfigurationError


@dataclass(frozen=True, slots=True)
class IncidentConfig:
    """Opt-in dwell processing with independent per-camera evidence limits."""

    enabled: bool = False
    max_gap_s: float = 2.0
    retention_seconds: int = 604800
    max_events: int = 1000
    max_bytes: int = 134217728
    width: int = 1280

    def __post_init__(self) -> None:
        if type(self.enabled) is not bool:
            raise ConfigurationError("incidents.enabled must be a boolean.")
        if (
            type(self.max_gap_s) not in (int, float)
            or not 0 < self.max_gap_s <= 60
            or not math.isfinite(self.max_gap_s)
        ):
            raise ConfigurationError("incidents.max_gap_s must be positive and at most 60 seconds.")
        for name, maximum in (
            ("retention_seconds", 604800),
            ("max_events", 100000),
            ("max_bytes", 1073741824),
            ("width", 1920),
        ):
            minimum = 64 if name == "width" else 1
            if type(getattr(self, name)) is not int or not minimum <= getattr(self, name) <= maximum:
                raise ConfigurationError(f"incidents.{name} must be an integer between {minimum} and {maximum}.")
