"""Administrator-owned budgets for the optional research workspace."""

from __future__ import annotations

import ipaddress
import math
import re
from dataclasses import dataclass
from urllib.parse import urlsplit

from boxmot.utils.config import ConfigurationError


@dataclass(frozen=True, slots=True)
class ResearchConfig:
    """Keep research jobs bounded and independent of production camera workers."""

    enabled: bool = False
    allowed_experiments: tuple[str, ...] = ("mot17/ablation-yolox-lmbn",)
    device: str = "cpu"
    inference_threads: int = 1
    max_datasets: int = 64
    max_jobs: int = 256
    max_sequences: int = 64
    max_frames: int = 100000
    max_ground_truth_bytes: int = 16 * 1024**2
    max_pending_jobs: int = 16
    max_trials: int = 100
    job_timeout_seconds: int = 3600
    heartbeat_timeout_seconds: int = 120
    max_artifact_bytes: int = 10 * 1024**3
    mlflow_tracking_uri: str | None = None
    mlflow_public_url: str | None = None
    mlflow_experiment_name: str = "boxmot-research"
    mlflow_token_env: str | None = None
    mlflow_timeout_seconds: float = 5.0

    def __post_init__(self) -> None:
        if type(self.enabled) is not bool:
            raise ConfigurationError("research.enabled must be a boolean.")
        if (
            not isinstance(self.allowed_experiments, (list, tuple)) or not 1 <= len(self.allowed_experiments) <= 64
            or any(not isinstance(value, str) or re.fullmatch(r"[a-z0-9][a-z0-9-]*/[a-z0-9][a-z0-9-]*", value) is None
                   for value in self.allowed_experiments)
        ):
            raise ConfigurationError("research.allowed_experiments requires bounded catalog experiment IDs.")
        object.__setattr__(self, "allowed_experiments", tuple(dict.fromkeys(self.allowed_experiments)))
        if not isinstance(self.device, str) or re.fullmatch(r"cpu|[0-9]{1,2}", self.device) is None:
            raise ConfigurationError("research.device must be cpu or one GPU device index.")
        for name, maximum in (
            ("inference_threads", 64), ("max_datasets", 1024), ("max_jobs", 10000),
            ("max_sequences", 1024), ("max_frames", 1000000),
            ("max_ground_truth_bytes", 128 * 1024**2), ("max_pending_jobs", 256),
            ("max_trials", 1000), ("job_timeout_seconds", 604800),
            ("heartbeat_timeout_seconds", 3600), ("max_artifact_bytes", 1024**4),
        ):
            value = getattr(self, name)
            if type(value) is not int or not 1 <= value <= maximum:
                raise ConfigurationError(f"research.{name} must be an integer between 1 and {maximum}.")
        if self.max_pending_jobs > self.max_jobs:
            raise ConfigurationError("research.max_pending_jobs cannot exceed max_jobs.")
        for name in ("mlflow_tracking_uri", "mlflow_public_url"):
            value = getattr(self, name)
            if value is None:
                continue
            if not isinstance(value, str) or len(value) > 2048 or any(ord(char) < 33 for char in value):
                raise ConfigurationError(f"research.{name} must be an HTTP(S) URL without credentials.")
            try:
                parsed = urlsplit(value)
                port = parsed.port
                hostname = parsed.hostname or ""
                if ":" in hostname:
                    ipaddress.IPv6Address(hostname)
                elif re.fullmatch(r"[A-Za-z0-9](?:[A-Za-z0-9.-]{0,251}[A-Za-z0-9])?", hostname) is None:
                    raise ValueError("Invalid hostname")
                if port is not None and not 1 <= port <= 65535:
                    raise ValueError("Invalid port")
            except ValueError:
                raise ConfigurationError(f"research.{name} requires a valid HTTP(S) host and port.") from None
            if (
                parsed.scheme not in {"http", "https"} or not parsed.hostname
                or parsed.username or parsed.password or parsed.query or parsed.fragment
            ):
                raise ConfigurationError(f"research.{name} must be an HTTP(S) URL without credentials.")
        if self.mlflow_public_url and not self.mlflow_tracking_uri:
            raise ConfigurationError("research.mlflow_public_url requires mlflow_tracking_uri.")
        if (
            not isinstance(self.mlflow_experiment_name, str)
            or not 1 <= len(self.mlflow_experiment_name.strip()) <= 128
            or any(ord(char) < 32 for char in self.mlflow_experiment_name)
        ):
            raise ConfigurationError("research.mlflow_experiment_name must contain 1 to 128 printable characters.")
        if self.mlflow_token_env is not None and (
            not isinstance(self.mlflow_token_env, str)
            or re.fullmatch(r"[A-Z_][A-Z0-9_]{0,127}", self.mlflow_token_env) is None
        ):
            raise ConfigurationError("research.mlflow_token_env must name an environment variable.")
        if (
            type(self.mlflow_timeout_seconds) not in (int, float)
            or not math.isfinite(self.mlflow_timeout_seconds) or not 0.1 <= self.mlflow_timeout_seconds <= 60
        ):
            raise ConfigurationError("research.mlflow_timeout_seconds must be between 0.1 and 60.")
