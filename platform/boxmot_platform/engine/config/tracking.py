"""Compose camera tracking from authored perception experiments and overrides."""

from __future__ import annotations

from collections.abc import Mapping
from copy import deepcopy
from pathlib import Path
from typing import Any

from boxmot.engine.config.experiments import resolve_experiment_config
from boxmot.utils.config import ConfigurationError

DEFAULT_STREAM_EXPERIMENT = "mot17/ablation-yolox-lmbn"


def resolve_stream_tracking(tracking: Mapping[str, Any]) -> dict[str, Any]:
    """Resolve experiment defaults without loading models or dataset images.

    Experiments select perception models, image preprocessing and target classes.
    The selected tracker retains its canonical algorithm defaults or an explicit
    ``tracker_config`` preset. Device and precision remain deployment controls.
    Explicit tracking values take precedence; ``experiment: null`` selects direct
    model configuration without an experiment.
    """
    overrides = deepcopy(dict(tracking))
    reference = overrides.get("experiment", DEFAULT_STREAM_EXPERIMENT)
    values: dict[str, Any] = {
        "detector": "yolo26n",
        "tracker": "bytetrack",
        "device": "cpu",
        "experiment": reference,
    }
    if reference is not None:
        if not isinstance(reference, (str, Path)) or not str(reference).strip():
            raise ConfigurationError("tracking.experiment must name an experiment or be null.")
        try:
            experiment = resolve_experiment_config(reference, mode="track", include_component_paths=True)
        except FileNotFoundError as error:
            raise ConfigurationError(str(error)) from error
        if experiment.get("segmentor") is not None:
            raise ConfigurationError("Camera tracking does not support experiments with a segmentor.")
        detector = experiment.get("detector")
        if detector is None:
            raise ConfigurationError("Camera tracking requires an experiment with a detector.")
        values.update(
            experiment_id=experiment["id"],
            detector=f'{detector["ref"]}/{detector["checkpoint"]}',
            conf=detector["confidence_threshold"],
            imgsz=deepcopy(detector["image_size"]),
            geometry=experiment["dataset"]["box_type"],
            classes=sorted({item["detector_id"] for item in experiment["evaluation"]["classes"]}),
            reid=None,
        )
        if "detector" not in overrides:
            values["detector_profile"] = detector["id"]
            values["detector_checkpoint"] = detector["checkpoint"]
        reid = experiment.get("reid")
        if reid is not None:
            # Keep custom profile artifacts and preprocessing intact: resolving
            # its id again could select an unrelated built-in profile.
            model_path = Path(reid["model"]).expanduser()
            profile_path = Path(reid["config_path"])
            if not model_path.is_absolute() and "boxmot/configs" not in profile_path.as_posix():
                model_path = profile_path.parent / model_path
            values["reid"] = {
                "artifact": {"path": str(model_path), "uri": reid.get("uri")},
                "device": "cpu" if reid.get("device") in (None, "", "auto") else reid["device"],
                "precision": reid.get("precision") or "fp32",
                "preprocessing": reid.get("preprocess") or "default",
                "options": {"image_size": tuple(reid["image_size"])},
            }
            if "reid" not in overrides:
                values["reid_profile"] = reid["id"]
    values.update(overrides)
    return values
