"""Strict, camera-scoped analytics and incident rule specifications."""

from __future__ import annotations

import math
import re
from typing import Any
from uuid import uuid4

from boxmot_platform.incidents.geometry import validate_line, validate_polygon

INCIDENT_TYPES = frozenset({"dwell", "region_entry", "region_exit", "line_crossing", "occupancy"})
RULE_TYPES = INCIDENT_TYPES | {"region_count"}


def identity(value: Any, label: str = "Identity") -> str:
    """Validate bounded identifiers safe to embed in an application route."""
    if not isinstance(value, str) or re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}", value) is None:
        raise ValueError(f"{label} must contain 1 to 128 letters, digits, dots, hyphens or underscores.")
    return value


def zone_identity(value: Any) -> str:
    """Use the same bounded slug contract for rule writes and URL lookups."""
    if not isinstance(value, str) or re.fullmatch(r"[a-z0-9_-]{1,64}", value) is None:
        raise ValueError("Zone ID must contain 1 to 64 lowercase letters, digits, hyphens or underscores.")
    return value


def zone_spec(body: Any, *, coordinate_limit: float | None = None) -> dict[str, Any]:
    """Validate complete rule inputs, leaving optimistic revisions to storage."""
    if not isinstance(body, dict) or set(body) - {
        "id",
        "name",
        "polygon",
        "dwell_seconds",
        "class_ids",
        "enabled",
        "notification_sound",
        "revision",
        "type",
        "direction",
        "count_threshold",
    }:
        raise ValueError("Zone configuration contains unsupported fields.")
    name = body.get("name")
    if (
        not isinstance(name, str)
        or not 1 <= len(name.strip()) <= 100
        or any(ord(v) < 32 or ord(v) == 127 for v in name)
    ):
        raise ValueError("Zone name must contain 1 to 100 printable characters.")
    kind = body.get("type", "dwell")
    if not isinstance(kind, str) or kind not in RULE_TYPES:
        raise ValueError(
            "Zone type must be region_count, dwell, region_entry, region_exit, line_crossing or occupancy."
        )
    duration = body.get("dwell_seconds", 0 if kind != "dwell" else None)
    minimum, maximum = (1, 86400) if kind == "dwell" else (0, 86400) if kind == "occupancy" else (0, 0)
    if type(duration) not in (float, int) or not minimum <= duration <= maximum or not math.isfinite(duration):
        raise ValueError(f"Zone dwell_seconds must be between {minimum} and {maximum}.")
    extra: dict[str, Any] = {}
    if kind == "line_crossing":
        direction = body.get("direction", "both")
        if not isinstance(direction, str) or direction not in {"both", "a_to_b", "b_to_a"}:
            raise ValueError("Line direction must be both, a_to_b or b_to_a.")
        extra["direction"] = direction
    elif "direction" in body:
        raise ValueError("Only line crossing rules accept direction.")
    if kind == "occupancy":
        threshold = body.get("count_threshold")
        if type(threshold) is not int or not 1 <= threshold <= 4096:
            raise ValueError("Occupancy count_threshold must be between 1 and 4096.")
        extra["count_threshold"] = threshold
    elif "count_threshold" in body:
        raise ValueError("Only occupancy rules accept count_threshold.")
    classes = body.get("class_ids", [0])
    if (
        not isinstance(classes, list)
        or not 1 <= len(classes) <= 32
        or any(type(v) is not int or not 0 <= v <= 100000 for v in classes)
        or len(set(classes)) != len(classes)
    ):
        raise ValueError("Zone class_ids must contain 1 to 32 distinct nonnegative integers.")
    enabled = body.get("enabled", True)
    if type(enabled) is not bool:
        raise ValueError("Zone enabled must be a boolean.")
    notification_sound = body.get("notification_sound", False)
    if type(notification_sound) is not bool:
        raise ValueError("Zone notification_sound must be a boolean.")
    if kind == "region_count" and notification_sound:
        raise ValueError("Region counting rules do not emit alerts or notification sounds.")
    if "revision" in body and (type(body["revision"]) is not int or not 1 <= body["revision"] < 2**63):
        raise ValueError("Zone revision must be a positive integer.")
    zone_id = zone_identity(body.get("id", uuid4().hex))
    return {
        "id": zone_id,
        "type": kind,
        "name": name.strip(),
        "polygon": (validate_line if kind == "line_crossing" else validate_polygon)(
            body.get("polygon"), coordinate_limit=coordinate_limit
        ),
        "dwell_seconds": float(duration),
        "class_ids": sorted(classes),
        "enabled": enabled,
        "notification_sound": notification_sound,
        **extra,
    }
