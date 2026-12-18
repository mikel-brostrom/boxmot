"""Metadata-only detector choices and compatibility checks for live cameras."""

from __future__ import annotations

from collections.abc import Mapping
from copy import deepcopy
from functools import lru_cache
from pathlib import Path
from typing import Any

from boxmot.detectors.config import (
    iter_detector_config_paths,
    load_detector_artifact_profile,
    load_detector_config,
    load_detector_profile,
)
from boxmot_platform.engine.config.tracking import resolve_stream_tracking


class CameraDetectorError(ValueError):
    """Safe, bounded explanation of a refused camera detector change."""

    def __init__(self, message: str) -> None:
        super().__init__(message[:240])


@lru_cache(maxsize=1)
def _catalog() -> dict[str, dict[str, Any]]:
    """Read shipped profiles without resolving or constructing their models."""
    entries = {}
    for path in iter_detector_config_paths():
        profile = load_detector_config(path)
        for checkpoint in sorted(profile["checkpoints"]):
            selection = f'{profile["id"]}/{checkpoint}'
            entries[selection] = {
                "id": selection,
                "label": f'{profile["id"]} · {checkpoint}',
                "geometry": profile["box_type"],
                "classes": dict(profile["classes"]),
                "image_size": list(profile["image_size"]),
                "confidence_threshold": profile["confidence_threshold"],
            }
    return entries


def camera_detector_catalog() -> list[dict[str, Any]]:
    """Return built-in profile/checkpoint choices without artifact locations."""
    return deepcopy(list(_catalog().values()))


def validate_camera_detector(value: Any) -> str | None:
    """Accept only an exact catalog selector, or null for deployment defaults."""
    if value is None:
        return None
    if not isinstance(value, str) or value not in _catalog():
        raise CameraDetectorError("Detector must be a listed profile/checkpoint or null for deployment defaults.")
    return value


def _base_profile(reference: Any) -> dict[str, Any]:
    """Resolve class metadata for a configured profile or known checkpoint file."""
    if isinstance(reference, Mapping):
        artifact = reference.get("artifact")
        reference = artifact.get("path") if isinstance(artifact, Mapping) else artifact
        if not isinstance(reference, (str, Path)):
            return {}
        return load_detector_artifact_profile(reference)
    if not isinstance(reference, (str, Path)):
        return {}
    try:
        return load_detector_profile(reference)
    except FileNotFoundError:
        return load_detector_artifact_profile(reference)


def _active_classes(value: Any, base_classes: Mapping[int, str]) -> list[int]:
    """Normalize the stream's supported class filter forms without model imports."""
    if value is None:
        return sorted(base_classes)
    if isinstance(value, str):
        value = value.replace(",", " ").split()
    elif type(value) is int:
        value = [value]
    if not isinstance(value, (list, tuple)):
        raise CameraDetectorError("The deployment class filter must contain nonnegative class IDs.")
    result = []
    for item in value:
        if isinstance(item, str) and item.isascii() and item.isdecimal() and len(item) <= 10:
            item = int(item)
        if type(item) is not int or not 0 <= item <= 2**31 - 1:
            raise CameraDetectorError("The deployment class filter must contain nonnegative class IDs.")
        result.append(item)
    return result


def apply_camera_detector(tracking: Mapping[str, Any], selection: Any) -> dict[str, Any]:
    """Apply a compatible live-camera choice while preserving tracking policy.

    The deployment detector defines geometry and class meanings. A camera may
    replace it only when the selected profile preserves every active class ID.
    Profile confidence and image size replace the old detector's preprocessing;
    experiment, tracker, ReID and device remain authored values. An unfiltered
    deployment keeps its existing class set when the candidate adds classes.
    No weights are opened, downloaded or instantiated during this check.
    """
    if not isinstance(tracking, Mapping):
        raise CameraDetectorError("The deployment tracking configuration must be a mapping.")
    result = deepcopy(dict(tracking))
    selection = validate_camera_detector(selection)
    if selection is None:
        return result
    candidate = _catalog()[selection]
    try:
        effective = resolve_stream_tracking(tracking)
        base = _base_profile(effective["detector"])
    except (OSError, ValueError, TypeError, KeyError):
        raise CameraDetectorError(
            "Cannot verify the deployment detector's class and geometry metadata. "
            "Ask an administrator to configure a known detector profile."
        ) from None
    if not base:
        raise CameraDetectorError(
            "Cannot verify the deployment detector's class and geometry metadata. "
            "Ask an administrator to configure a known detector profile."
        )
    geometry = effective.get("geometry")
    if geometry not in (None, "auto", base["box_type"]):
        raise CameraDetectorError("The deployment geometry does not match its detector profile.")
    if candidate["geometry"] != base["box_type"]:
        raise CameraDetectorError(
            "The selected detector uses a different box geometry. Choose a detector matching the deployment."
        )
    active_classes = _active_classes(effective.get("classes"), base["classes"])
    for class_id in active_classes:
        if class_id not in base["classes"]:
            raise CameraDetectorError(f"The deployment detector has no metadata for active class ID {class_id}.")
        if candidate["classes"].get(class_id) != base["classes"][class_id]:
            raise CameraDetectorError(
                f"The selected detector changes or omits active class ID {class_id}. "
                "Choose a detector with matching classes."
            )
    result.pop("detector_profile", None)
    result.pop("detector_checkpoint", None)
    if effective.get("classes") is None:
        result["classes"] = active_classes
    result.update(
        detector=selection,
        conf=candidate["confidence_threshold"],
        imgsz=list(candidate["image_size"]),
        geometry=candidate["geometry"],
    )
    return result
