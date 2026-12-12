"""Resolution and validation for authored experiment configurations."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

from boxmot.configs import CONFIG_ROOT
from boxmot.datasets.config import MODALITY_ROLES, dataset_modalities, load_dataset_config, normalize_modalities
from boxmot.detectors.config import load_detector_config
from boxmot.engine.config.datasets import is_saved_2d_dataset, is_sensor_dataset, validate_perception_dataset_inputs
from boxmot.reid.config import load_reid_config
from boxmot.utils.config import CONFIG_ID_PATTERN, ConfigurationError, iter_config_paths, load_yaml_mapping

EXPERIMENT_CONFIGS_DIR = CONFIG_ROOT / "experiments"
_EXPERIMENT_KEYS = frozenset({"mode", "dataset", "detector", "segmentor", "reid", "evaluation"})


@dataclass(frozen=True, slots=True)
class _ResolvedExperiment:
    """Validated semantics and the source identities needed for selector matching."""

    config: dict[str, Any]
    dataset_path: Path
    detector_path: Path | None
    reid_path: Path | None


def resolve_experiment_path(reference: str | Path) -> Path:
    """Resolve an experiment by explicit path or catalog filename."""

    reference_text = str(reference).strip()
    if not reference_text:
        raise FileNotFoundError("Experiment config reference must not be empty.")

    path = Path(reference_text)
    yaml_suffixes = {".yaml", ".yml"}
    if path.suffix.lower() in yaml_suffixes and path.is_file():
        return path.resolve()

    if path.suffix.lower() in yaml_suffixes:
        relative_candidates = (path,)
    elif path.suffix:
        relative_candidates = ()
    else:
        relative_candidates = (path.with_suffix(".yaml"), path.with_suffix(".yml"))
    catalog_root = EXPERIMENT_CONFIGS_DIR.resolve()
    exact_matches: list[Path] = []
    if not path.is_absolute():
        for relative in relative_candidates:
            candidate = (catalog_root / relative).resolve()
            try:
                candidate.relative_to(catalog_root)
            except ValueError:
                continue
            if candidate.is_file():
                exact_matches.append(candidate)
    exact_matches = list(dict.fromkeys(exact_matches))
    if len(exact_matches) == 1:
        return exact_matches[0]
    if len(exact_matches) > 1:
        choices = "\n  - ".join(str(candidate.relative_to(catalog_root)) for candidate in exact_matches)
        raise ConfigurationError(f'Ambiguous experiment reference "{reference}":\n  - {choices}')

    if path.is_absolute() or path.parent != Path("."):
        raise FileNotFoundError(f'Experiment config path does not exist: "{path}"')

    if path.suffix.lower() in yaml_suffixes:
        matches = [candidate.resolve() for candidate in iter_config_paths(catalog_root) if candidate.name == path.name]
    elif path.suffix:
        matches = []
    else:
        matches = [candidate.resolve() for candidate in iter_config_paths(catalog_root) if candidate.stem == path.name]
    matches = list(dict.fromkeys(matches))
    if len(matches) == 1:
        return matches[0]
    if len(matches) > 1:
        choices = "\n  - ".join(str(candidate.relative_to(catalog_root)) for candidate in matches)
        raise ConfigurationError(
            f'Ambiguous experiment filename "{reference}". Use a catalog-relative path:\n  - {choices}'
        )
    raise FileNotFoundError(f'Experiment config not found for filename "{reference}" in {catalog_root}')


def _experiment_identity(source_path: Path) -> str:
    """Derive stable experiment identity from its filename or catalog path."""

    catalog_root = EXPERIMENT_CONFIGS_DIR.resolve()
    try:
        relative = source_path.resolve().relative_to(catalog_root).with_suffix("")
        identity = "-".join(relative.parts)
        requirement = "catalog directory and filename components"
    except ValueError:
        identity = source_path.stem
        requirement = "filename stem"
    if CONFIG_ID_PATTERN.fullmatch(identity) is None:
        raise ConfigurationError(
            f'Experiment config "{source_path}" has invalid {requirement}; use lowercase kebab-case names.'
        )
    return identity


def _required_mapping(payload: Mapping[str, Any], key: str, context: str) -> dict[str, Any]:
    value = payload.get(key)
    if not isinstance(value, dict):
        raise ConfigurationError(f'{context} must define a "{key}" mapping.')
    return dict(value)


def _required_text(payload: Mapping[str, Any], key: str, context: str) -> str:
    value = payload.get(key)
    if value in (None, ""):
        raise ConfigurationError(f'{context} must define "{key}".')
    return str(value)


def _resolve_experiment_dataset(reference: str, source_path: Path) -> dict[str, Any]:
    """Resolve authored dataset paths beside the experiment, then use the catalog."""
    path = Path(reference).expanduser()
    if path.is_absolute():
        return load_dataset_config(path)
    local = source_path.parent / path
    if local.exists() or local.is_symlink() or "/" in reference or "\\" in reference or reference in {".", ".."}:
        return load_dataset_config(local)
    # A catalog filename must not be replaced by a same-named file in cwd.
    if path.suffix.lower() in {".yaml", ".yml"}:
        catalog_path = CONFIG_ROOT / "datasets" / path
        if catalog_path.is_file():
            return load_dataset_config(catalog_path)
    return load_dataset_config(reference)


def _resolve_detector_checkpoint(
    detector_ref: str,
    checkpoint_name: str,
    dataset: Mapping[str, Any],
) -> tuple[dict[str, Any], Path]:
    """Resolve checkpoint semantics while retaining the authored detector's identity."""

    detector = load_detector_config(detector_ref)
    if detector["box_type"] != dataset["box_type"]:
        raise ConfigurationError(
            f'Detector "{detector["id"]}" uses {detector["box_type"]} boxes, but dataset '
            f'"{dataset["id"]}" uses {dataset["box_type"]} boxes.'
        )
    checkpoint = detector["checkpoints"].get(checkpoint_name)
    if checkpoint is None:
        available = ", ".join(sorted(detector["checkpoints"]))
        raise ConfigurationError(
            f'Detector "{detector["id"]}" has no checkpoint "{checkpoint_name}". Available checkpoints: {available}.'
        )
    return {
        "ref": detector_ref,
        "id": detector["id"],
        "checkpoint": checkpoint_name,
        "model": checkpoint["path"],
        "uri": checkpoint["uri"],
        "sha256": checkpoint["sha256"],
        "box_type": detector["box_type"],
        "image_size": detector["image_size"],
        "confidence_threshold": detector["confidence_threshold"],
        "classes": detector["classes"],
        "classes_by_name": detector["classes_by_name"],
    }, Path(detector["config_path"]).resolve()


def _resolve_detector(
    experiment: Mapping[str, Any],
    dataset: Mapping[str, Any],
) -> tuple[dict[str, Any], Path]:
    """Validate detector selection and resolve its checkpoint and profile path."""

    context = f'Experiment "{experiment.get("id", "<unknown>")}"'
    detector_cfg = _required_mapping(experiment, "detector", context)
    unknown = set(detector_cfg).difference({"ref", "checkpoint"})
    if unknown:
        names = ", ".join(sorted(str(name) for name in unknown))
        raise ConfigurationError(f'Experiment "{experiment.get("id")}" detector has unknown keys: {names}.')
    detector_ref = _required_text(detector_cfg, "ref", context)
    checkpoint = _required_text(detector_cfg, "checkpoint", context)
    return _resolve_detector_checkpoint(detector_ref, checkpoint, dataset)


def _resolve_reid(
    experiment: Mapping[str, Any],
    *,
    source_path: Path | None = None,
) -> dict[str, Any] | None:
    """Resolve a ReID profile, preserving authored paths for saved-input replay."""
    reid_cfg = experiment.get("reid")
    reid_ref: str | None = None
    if isinstance(reid_cfg, dict):
        unknown = set(reid_cfg).difference({"ref"})
        if unknown:
            names = ", ".join(sorted(str(name) for name in unknown))
            raise ConfigurationError(f'Experiment "{experiment.get("id")}" reid has unknown keys: {names}.')
        reid_ref = _required_text(reid_cfg, "ref", f'Experiment "{experiment.get("id")}"')
    elif reid_cfg not in (None, ""):
        raise ConfigurationError(f'Experiment "{experiment.get("id")}" reid must be a mapping.')

    if not reid_ref:
        return None

    if source_path is not None:
        path = Path(reid_ref).expanduser()
        local = source_path.parent / path
        if path.is_absolute():
            return load_reid_config(path)
        if local.exists() or local.is_symlink() or "/" in reid_ref or "\\" in reid_ref:
            return load_reid_config(local)
        catalog = CONFIG_ROOT / "reid" / path
        if not catalog.suffix:
            catalog = catalog.with_suffix(".yaml")
        if catalog.is_file():
            return load_reid_config(catalog)
    return load_reid_config(reid_ref)


def _resolve_class_bridge(
    experiment: Mapping[str, Any],
    dataset: Mapping[str, Any],
    detector: Mapping[str, Any] | None,
) -> tuple[list[dict[str, Any]], list[int]]:
    if detector is None:
        raise ConfigurationError(f'Experiment "{experiment.get("id")}" has no detector class metadata.')
    evaluation = _required_mapping(experiment, "evaluation", f'Experiment "{experiment.get("id")}"')
    class_map = evaluation.get("class_map")
    dataset_classes = dataset["classes"]
    detector_classes = detector["classes_by_name"]

    if class_map == "auto":
        class_map = {
            name: name
            for name, metadata in dataset_classes.items()
            if metadata["evaluation"] == "target" and name in detector_classes
        }
        missing_targets = [
            name
            for name, metadata in dataset_classes.items()
            if metadata["evaluation"] == "target" and name not in detector_classes
        ]
        if missing_targets:
            raise ConfigurationError(
                "Automatic class mapping failed; detector classes are missing: " + ", ".join(missing_targets) + "."
            )
    elif not isinstance(class_map, dict) or not class_map:
        raise ConfigurationError(
            f'Experiment "{experiment.get("id")}" evaluation.class_map must be "auto" or a mapping.'
        )

    bridge: list[dict[str, Any]] = []
    for dataset_name, detector_name in class_map.items():
        dataset_name = str(dataset_name)
        detector_name = str(detector_name)
        if dataset_name not in dataset_classes:
            raise ConfigurationError(
                f'Dataset class "{dataset_name}" in class_map does not exist in dataset "{dataset["id"]}".'
            )
        if dataset_classes[dataset_name]["evaluation"] != "target":
            raise ConfigurationError(f'Dataset class "{dataset_name}" is marked as ignored and cannot be evaluated.')
        if detector_name not in detector_classes:
            raise ConfigurationError(
                f'Detector class "{detector_name}" in class_map does not exist in detector "{detector["id"]}".'
            )
        bridge.append(
            {
                "name": dataset_name,
                "dataset_id": int(dataset_classes[dataset_name]["id"]),
                "detector_name": detector_name,
                "detector_id": int(detector_classes[detector_name]),
            }
        )
    bridge.sort(key=lambda entry: entry["dataset_id"])
    ignore_ids = sorted(
        int(metadata["id"]) for metadata in dataset_classes.values() if metadata["evaluation"] == "ignore"
    )
    return bridge, ignore_ids


def _validate_evaluation_split(dataset: Mapping[str, Any], split: str, mode: str | None) -> None:
    if str(mode or "").lower() not in {"eval", "evaluation", "tune", "research"}:
        return
    if dataset["splits"][split]["has_ground_truth"]:
        return
    valid = [name for name, metadata in dataset["splits"].items() if metadata["has_ground_truth"]]
    choices = "\n".join(f"  - split: {name}" for name in valid) or "  (none)"
    raise ConfigurationError(
        "Configuration error:\n"
        f'Dataset "{dataset["id"]}" split "{split}" has no ground truth and cannot be evaluated.\n\n'
        f"Use one of:\n{choices}\n\nOr run with mode: inference."
    )


def resolve_experiment_config(
    reference: str | Path,
    *,
    split: str | None = None,
    mode: str | None = None,
    include_component_paths: bool = False,
) -> dict[str, Any]:
    """Resolve an experiment into a complete, validated semantic configuration.

    Runtime adapters can request component source paths to preserve custom
    profile-relative artifacts. Paths remain excluded from ordinary perception
    semantics and build identities.
    """

    resolved = _resolve_experiment(reference, split=split, mode=mode)
    config = resolved.config
    if include_component_paths:
        if config["detector"] is not None:
            config["detector"]["config_path"] = resolved.detector_path
        if config["reid"] is not None:
            config["reid"]["config_path"] = resolved.reid_path
    return config


def _select_dataset_modalities(dataset: dict[str, Any], selection: Any) -> dict[str, Any]:
    """Select existing dataset sources and reader options without redefining paths."""
    if dataset["layout"] != "sequence":
        raise ConfigurationError("Experiment dataset.modalities requires a sequence dataset.")
    if not isinstance(selection, dict) or not selection:
        raise ConfigurationError("Experiment dataset.modalities must be a non-empty mapping.")
    unknown = set(selection).difference(MODALITY_ROLES)
    if unknown:
        raise ConfigurationError(f"Experiment selects unknown modalities: {', '.join(sorted(map(str, unknown)))}.")
    available = {split: dataset_modalities(dataset, split) for split in dataset["splits"]}
    declared = set().union(*(set(modalities) for modalities in available.values()))
    selectors = {}
    for role, value in selection.items():
        if not isinstance(value, dict) or set(value).difference({"source", "options"}):
            raise ConfigurationError(f"Experiment dataset.modalities.{role} must contain only source and options.")
        source = value.get("source", role)
        if not isinstance(source, str) or source not in declared:
            raise ConfigurationError(f"Experiment modality {role!r} selects undeclared dataset source {source!r}.")
        selectors[role] = (source, value)
    selected = deepcopy(dataset)
    selected["modalities"] = {}
    for split, modalities in available.items():
        inputs = {}
        for role, (source, value) in selectors.items():
            if source not in modalities:
                continue
            inputs[role] = deepcopy(modalities[source])
            if "options" in value:
                inputs[role]["options"] = deepcopy(value["options"])
        normalized = normalize_modalities(inputs, f"Experiment dataset.modalities for split {split!r}")
        selected["splits"][split]["modalities"] = {
            **{role: None for role in selection},
            **normalized,
        }
        selected["splits"][split]["has_ground_truth"] = bool(
            {"ground_truth", "ground_truth_3d", "ground_truth_objects"}.intersection(normalized)
        )
    selected["modalities"] = {
        role: deepcopy(specification)
        for role, specification in selected["splits"][selected["default_split"]]["modalities"].items()
        if specification is not None
    }
    return selected


def _resolve_experiment(
    reference: str | Path,
    *,
    split: str | None = None,
    mode: str | None = None,
) -> _ResolvedExperiment:
    """Load and validate one experiment, retaining component paths without reloading."""

    source_path = resolve_experiment_path(reference)
    experiment = load_yaml_mapping(source_path)
    context = f'Experiment config "{source_path}"'
    if "id" in experiment:
        raise ConfigurationError(
            f'{context} must not define "id"; experiment identity is derived from its YAML filename.'
        )
    unknown = set(experiment).difference(_EXPERIMENT_KEYS)
    if unknown:
        names = ", ".join(sorted(str(name) for name in unknown))
        raise ConfigurationError(f"{context} has unknown keys: {names}.")
    experiment_id = _experiment_identity(source_path)
    experiment["id"] = experiment_id
    dataset_selection = _required_mapping(experiment, "dataset", context)
    unknown_dataset_keys = set(dataset_selection).difference({"ref", "split", "modalities"})
    if unknown_dataset_keys:
        raise ConfigurationError(f"{context} dataset has unknown keys: {', '.join(sorted(unknown_dataset_keys))}.")
    dataset_ref = _required_text(dataset_selection, "ref", context)
    dataset = _resolve_experiment_dataset(dataset_ref, source_path)
    if "modalities" in dataset_selection:
        dataset = _select_dataset_modalities(dataset, dataset_selection["modalities"])
    split_name = str(split or dataset_selection.get("split") or dataset["default_split"])
    if split_name not in dataset["splits"]:
        available = ", ".join(sorted(dataset["splits"]))
        raise ConfigurationError(
            f'Dataset "{dataset["id"]}" has no split "{split_name}". Available splits: {available}.'
        )
    effective_mode = mode or experiment.get("mode")
    saved_detections = is_saved_2d_dataset(dataset, split_name)
    sensor_inputs = is_sensor_dataset(dataset, split_name)
    saved_inputs = saved_detections or sensor_inputs
    if saved_inputs:
        description = "saved sensor inputs" if sensor_inputs else "saved 2D detections"
        supported_modes = {"eval", "evaluation", "tune"} if sensor_inputs else {"eval", "evaluation"}
        if effective_mode is not None and str(effective_mode).lower() not in supported_modes:
            supported = "eval and tune" if sensor_inputs else "eval"
            raise ConfigurationError(
                f'Experiment "{experiment_id}" uses {description} and supports only {supported}; '
                f'{effective_mode} is not supported. Use boxmot eval --experiment "{reference}".'
            )
        incompatible = set(experiment).intersection({"detector", "segmentor", "evaluation"})
        if sensor_inputs and experiment.get("reid") is not None:
            incompatible.add("reid")
        if incompatible:
            raise ConfigurationError(
                f'Experiment "{experiment_id}" uses {description} and must omit '
                f"{', '.join(sorted(incompatible))}; predictions and class IDs come from the dataset."
            )
        _validate_evaluation_split(dataset, split_name, effective_mode or "eval")
        detector = detector_path = segmentor = None
        bridge = sorted(
            (
                {"name": name, "dataset_id": int(metadata["id"])}
                for name, metadata in dataset["classes"].items()
                if metadata["evaluation"] == "target"
            ),
            key=lambda entry: entry["dataset_id"],
        )
        ignore_ids = sorted(
            int(metadata["id"]) for metadata in dataset["classes"].values() if metadata["evaluation"] == "ignore"
        )
    else:
        _validate_evaluation_split(dataset, split_name, effective_mode)
        try:
            validate_perception_dataset_inputs(dataset, split_name, mode=effective_mode or "perception experiments")
        except ValueError as error:
            raise ConfigurationError(str(error)) from error
        detector, detector_path = _resolve_detector(experiment, dataset)
        segmentor = experiment.get("segmentor")
        if segmentor is not None and not isinstance(segmentor, (str, dict)):
            raise ConfigurationError(f'Experiment "{experiment_id}" segmentor must be a config reference or mapping.')
        bridge, ignore_ids = _resolve_class_bridge(experiment, dataset, detector)
    reid = _resolve_reid(experiment, source_path=source_path if saved_inputs else None)
    split_cfg = dataset["splits"][split_name]

    config = {
        "id": experiment_id,
        "mode": str(experiment.get("mode") or "evaluation"),
        "source_path": source_path,
        "dataset": {
            "id": dataset["id"],
            "root": dataset["root"],
            "split": split_name,
            **({"split_path": split_cfg["path"]} if "path" in split_cfg else {}),
            **(
                {"config_path": dataset["config_path"]}
                if saved_inputs or not Path(dataset["config_path"]).is_relative_to(CONFIG_ROOT / "datasets")
                else {}
            ),
            "fps": dataset["fps"],
            "modalities": deepcopy(dataset["modalities"]),
            "default_split": dataset["default_split"],
            "layout": dataset["layout"],
            "box_type": dataset["box_type"],
            "has_ground_truth": split_cfg["has_ground_truth"],
            "splits": deepcopy(dataset["splits"]),
            "classes": deepcopy(dataset["classes"]),
            "resources": deepcopy(dataset["resources"]),
        },
        "detector": detector,
        "segmentor": deepcopy(segmentor),
        "reid": None
        if reid is None
        else {key: deepcopy(value) for key, value in reid.items() if saved_detections or key != "config_path"},
        "evaluation": {
            "classes": bridge,
            "ignore_dataset_ids": ignore_ids,
        },
    }
    return _ResolvedExperiment(
        config=config,
        dataset_path=Path(dataset["config_path"]).resolve(),
        detector_path=detector_path,
        reid_path=None if reid is None else Path(reid["config_path"]).resolve(),
    )


def resolve_sensor_experiment(payload: Mapping[str, Any], *, mode: str) -> dict[str, Any]:
    """Select authored sensor inputs while retaining experiment provenance."""
    values = dict(payload)
    reference = values.get("experiment")
    if not reference:
        return values
    resolved = resolve_experiment_config(reference, split=values.get("split"), mode=mode)
    dataset = resolved["dataset"]
    if not is_sensor_dataset(dataset, dataset["split"]):
        if values.get("dataset") and is_sensor_dataset(load_dataset_config(values["dataset"]), values.get("split")):
            raise ConfigurationError("The selected dataset does not match a sensor experiment.")
        return values
    for name in ("detector", "reid"):
        if values.get(name) is not None:
            raise ConfigurationError(f"--{name} cannot be combined with --experiment; inputs come from its dataset.")
    if values.get("dataset") is not None:
        selected = load_dataset_config(values["dataset"])
        if selected["config_path"] != dataset["config_path"]:
            raise ConfigurationError("The selected dataset does not match the sensor experiment.")
    return {
        **values,
        "experiment": str(resolved["source_path"]),
        "experiment_id": resolved["id"],
        "dataset": dataset["config_path"],
        "split": dataset["split"],
    }


def load_workflow_dataset(
    reference: str | Path,
    *,
    experiment: str | Path | None = None,
    split: str | None = None,
    mode: str = "eval",
) -> dict[str, Any]:
    """Load the selected dataset view consistently during validation and replay."""
    if experiment is None:
        return load_dataset_config(reference)
    selected = resolve_experiment_config(experiment, split=split, mode=mode)["dataset"]
    source = selected.get("config_path")
    if source is None:
        source = load_dataset_config(selected["id"])["config_path"]
    if load_dataset_config(reference)["config_path"] != source:
        raise ConfigurationError("The selected dataset does not match the experiment.")
    return {**selected, "config_path": source}


def _direct_detector_selection(reference: str | Path) -> tuple[dict[str, Any], str | None]:
    """Resolve a direct detector profile and an optional explicit checkpoint."""

    detector_ref = str(reference).strip()
    if not detector_ref:
        raise ConfigurationError("--detector must not be empty.")
    explicit_checkpoint: str | None = None
    try:
        detector = load_detector_config(detector_ref)
    except FileNotFoundError as original_error:
        if "/" not in detector_ref:
            raise
        profile_ref, checkpoint = detector_ref.rsplit("/", 1)
        if not profile_ref or not checkpoint:
            raise original_error
        try:
            detector = load_detector_config(profile_ref)
        except FileNotFoundError:
            raise original_error from None
        detector_ref = profile_ref
        explicit_checkpoint = checkpoint

    checkpoints = detector["checkpoints"]
    if explicit_checkpoint is not None and explicit_checkpoint not in checkpoints:
        available = ", ".join(sorted(checkpoints))
        raise ConfigurationError(
            f'Detector "{detector["id"]}" has no checkpoint "{explicit_checkpoint}". '
            f"Available checkpoints: {available}."
        )
    return detector, explicit_checkpoint


def resolve_matching_experiment_path(
    *,
    dataset: str | Path,
    detector: str | Path,
    reid: str | Path | None = None,
    split: str | None = None,
    mode: str = "eval",
) -> Path:
    """Match component selectors to an experiment without a standalone segmentor.

    Experiments with a segmentor require explicit selection with --experiment.
    """

    dataset_config = load_dataset_config(dataset)
    split_name = str(split or dataset_config["default_split"])
    if split_name not in dataset_config["splits"]:
        available = ", ".join(sorted(dataset_config["splits"]))
        raise ConfigurationError(
            f'Dataset "{dataset_config["id"]}" has no split "{split_name}". Available splits: {available}.'
        )
    _validate_evaluation_split(dataset_config, split_name, mode)
    detector_config, explicit_checkpoint = _direct_detector_selection(detector)
    reid_config = None if reid is None else load_reid_config(reid)
    reid_id = None if reid_config is None else str(reid_config["id"])
    dataset_path = Path(dataset_config["config_path"]).resolve()
    detector_path = Path(detector_config["config_path"]).resolve()
    reid_path = None if reid_config is None else Path(reid_config["config_path"]).resolve()

    matches: list[Path] = []
    for candidate in iter_config_paths(EXPERIMENT_CONFIGS_DIR):
        resolved = _resolve_experiment(candidate)
        if (
            resolved.dataset_path == dataset_path
            and resolved.config["dataset"]["split"] == split_name
            and resolved.detector_path == detector_path
            and (explicit_checkpoint is None or resolved.config["detector"]["checkpoint"] == explicit_checkpoint)
            and resolved.reid_path == reid_path
            and resolved.config["segmentor"] is None
        ):
            matches.append(candidate.resolve())

    detector_selector = str(detector_config["id"])
    if explicit_checkpoint is not None:
        detector_selector += f"/{explicit_checkpoint}"
    selector = (
        f'dataset "{dataset_config["id"]}", split "{split_name}", '
        f'detector "{detector_selector}", '
        f'ReID "{reid_id or "none"}"'
    )
    if not matches:
        raise ConfigurationError(
            f"No authored experiment matches {selector}. "
            "Create a matching experiment YAML or select one explicitly with --experiment. "
            "Experiments with a segmentor require explicit --experiment selection."
        )
    if len(matches) > 1:
        catalog_root = EXPERIMENT_CONFIGS_DIR.resolve()
        choices = "\n  - ".join(str(path.relative_to(catalog_root)) for path in matches)
        raise ConfigurationError(
            f"Ambiguous direct evaluation selection; multiple authored experiments match {selector}:\n  - {choices}\n"
            "Select one explicitly with --experiment."
        )
    return matches[0]


__all__ = [
    "ConfigurationError",
    "EXPERIMENT_CONFIGS_DIR",
    "load_workflow_dataset",
    "resolve_experiment_config",
    "resolve_experiment_path",
    "resolve_matching_experiment_path",
    "resolve_sensor_experiment",
]
