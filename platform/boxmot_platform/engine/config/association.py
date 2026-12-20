"""Bounded metadata exchange and conservative cross-camera association settings."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from boxmot.utils.config import ConfigurationError, load_yaml_mapping


def _number(name: str, value: Any, minimum: float, maximum: float, *, integer: bool = False) -> None:
    """Reject nonfinite values and booleans before settings reach queues or SQL."""
    kind = int if integer else (int, float)
    if (
        isinstance(value, bool)
        or not isinstance(value, kind)
        or not math.isfinite(value)
        or not minimum <= value <= maximum
    ):
        raise ConfigurationError(f"association.{name} must be between {minimum} and {maximum}.")


@dataclass(frozen=True, slots=True)
class AssociationPublisherConfig:
    """Per-camera publication policy; time offsets are added to decoder receipt time."""

    enabled: bool = False
    fps: float = 5
    queue_size: int = 64
    max_queue_rows: int = 10000
    max_queue_bytes: int = 16 * 1024 * 1024
    max_queue_age_s: float = 30
    time_offset_s: float = 0
    timing_uncertainty_s: float = 0.25
    include_embeddings: bool = False
    embedding_model: str = ""

    def __post_init__(self) -> None:
        for name in ("enabled", "include_embeddings"):
            if not isinstance(getattr(self, name), bool):
                raise ConfigurationError(f"association.{name} must be boolean.")
        for name, low, high in (
            ("fps", 0.1, 60),
            ("max_queue_age_s", 0.1, 3600),
            ("time_offset_s", -3600, 3600),
            ("timing_uncertainty_s", 0, 60),
        ):
            _number(name, getattr(self, name), low, high)
        for name, high in (("queue_size", 1024), ("max_queue_rows", 100000), ("max_queue_bytes", 256 * 1024 * 1024)):
            _number(name, getattr(self, name), 1, high, integer=True)
        if not isinstance(self.embedding_model, str) or len(self.embedding_model) > 128:
            raise ConfigurationError("association.embedding_model must be a string of at most 128 characters.")
        if self.include_embeddings and not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._:/-]{0,127}", self.embedding_model):
            raise ConfigurationError("Embedding publication requires a canonical encoder/version identifier.")


ALGORITHM_DEFAULTS: dict[str, int | float] = {
    "max_distance_m": 0.75,
    "max_speed_m_s": 3.0,
    "max_time_skew_s": 0.5,
    "max_timing_uncertainty_s": 0.25,
    "confirmation_observations": 3,
    "new_identity_delay_s": 1.0,
    "ambiguity_margin_m": 0.25,
    "max_cosine_distance": 0.3,
    "local_ttl_s": 10.0,
    "max_tracks": 2000,
    "max_handoff_s": 2.0,
    "position_noise_m": 0.15,
    "acceleration_noise_m_s2": 1.0,
    "max_position_std_m": 1.0,
    "mahalanobis_limit": 9.21,
    "handoff_min_speed_m_s": 0.2,
}


@dataclass(frozen=True, slots=True)
class AssociationConfig:
    """One active worker owns all discovered, disjoint calibration groups."""

    database_url_env: str = "BOXMOT_ATTRIBUTES_DATABASE_URL"
    poll_interval_s: float = 0.2
    batch_size: int = 128
    reorder_delay_s: float = 0.3
    max_lag_s: float = 5
    retention_days: int = 7
    max_assignments: int = 100000
    max_assignment_bytes: int = 64 * 1024 * 1024
    health_port: int = 8080
    algorithm: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.database_url_env, str) or not re.fullmatch(
            r"[A-Za-z_][A-Za-z0-9_]{0,127}", self.database_url_env
        ):
            raise ConfigurationError("association.database_url_env must name an environment variable.")
        for name, low, high in (("poll_interval_s", 0.01, 10), ("reorder_delay_s", 0, 10), ("max_lag_s", 0.1, 3600)):
            _number(name, getattr(self, name), low, high)
        if self.reorder_delay_s >= self.max_lag_s:
            raise ConfigurationError("association.reorder_delay_s must be less than max_lag_s.")
        for name, high in (
            ("batch_size", 4096),
            ("retention_days", 365),
            ("max_assignments", 1000000),
            ("max_assignment_bytes", 1024 * 1024 * 1024),
            ("health_port", 65535),
        ):
            _number(name, getattr(self, name), 1, high, integer=True)
        if not isinstance(self.algorithm, dict) or set(self.algorithm) - ALGORITHM_DEFAULTS.keys():
            raise ConfigurationError("Unsupported association algorithm settings.")
        algorithm = {**ALGORITHM_DEFAULTS, **self.algorithm}
        for name, value in algorithm.items():
            if name in ("confirmation_observations", "max_tracks"):
                _number(
                    name,
                    value,
                    2 if name == "confirmation_observations" else 1,
                    30 if name == "confirmation_observations" else 10000,
                    integer=True,
                )
            else:
                _number(
                    name,
                    value,
                    0 if name in ("max_timing_uncertainty_s", "new_identity_delay_s") else 0.001,
                    2 if name == "max_cosine_distance" else 3600,
                )
        if algorithm["local_ttl_s"] <= max(algorithm["new_identity_delay_s"], algorithm["max_time_skew_s"]):
            raise ConfigurationError("association.local_ttl_s must exceed new_identity_delay_s and max_time_skew_s.")
        if algorithm["max_position_std_m"] < algorithm["position_noise_m"]:
            raise ConfigurationError("association.max_position_std_m must be at least position_noise_m.")
        if algorithm["handoff_min_speed_m_s"] > algorithm["max_speed_m_s"]:
            raise ConfigurationError("association.handoff_min_speed_m_s must not exceed max_speed_m_s.")
        object.__setattr__(self, "algorithm", algorithm)


def load_association_config(path: str | Path) -> AssociationConfig:
    """Load strict YAML settings without connection credentials."""
    try:
        return AssociationConfig(**load_yaml_mapping(Path(path)))
    except TypeError:
        raise ConfigurationError("Unsupported association configuration fields.") from None
