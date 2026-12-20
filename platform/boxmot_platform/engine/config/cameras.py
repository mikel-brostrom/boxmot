"""Validated settings for camera registration and workload reconciliation."""

from __future__ import annotations

import re
from dataclasses import dataclass

from boxmot.utils.config import ConfigurationError


def dns_label(value: object, maximum: int) -> bool:
    """Return whether a value is a bounded Kubernetes DNS label."""
    return (
        isinstance(value, str)
        and 1 <= len(value) <= maximum
        and re.fullmatch(r"[a-z0-9](?:[a-z0-9-]*[a-z0-9])?", value) is not None
    )


@dataclass(frozen=True, slots=True)
class RegistryConfig:
    """Enable camera registration within a scope and workload prefix."""

    enabled: bool = False
    scope: str = "default"
    resource_prefix: str = ""

    def __post_init__(self) -> None:
        if not isinstance(self.enabled, bool):
            raise ConfigurationError("registry.enabled must be a boolean.")
        if not dns_label(self.scope, 63):
            raise ConfigurationError("registry.scope must be a DNS label of 1 to 63 characters.")
        if (self.enabled or self.resource_prefix != "") and not dns_label(self.resource_prefix, 24):
            raise ConfigurationError("registry.resource_prefix must be a DNS label of 1 to 24 characters.")
