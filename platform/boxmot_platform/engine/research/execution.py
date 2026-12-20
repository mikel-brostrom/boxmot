"""Execute a registered research snapshot without accessing live camera workers."""

from __future__ import annotations

import json
import math
import os
import platform
import tempfile
import time
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

import yaml

Progress = Callable[[dict[str, Any]], None]


def write_json(path: Path, payload: Mapping[str, Any]) -> None:
    """Publish a complete JSON document for the supervising worker."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, allow_nan=False, indent=2, default=str) + "\n", encoding="utf-8")
    temporary.replace(path)


def contained_path(root: Path, relative: str) -> Path:
    """Resolve persisted paths without allowing jobs to select arbitrary files."""
    candidate = Path(relative)
    if candidate.is_absolute() or ".." in candidate.parts or not relative:
        raise ValueError("Research artifacts must remain inside the research directory.")
    resolved = (root / candidate).resolve()
    resolved.relative_to(root.resolve())
    return resolved


def prepare_inputs(job: Mapping[str, Any], dataset: Mapping[str, Any], root: Path) -> tuple[Path, Path]:
    """Snapshot an authored experiment while replacing only its dataset reference."""
    from boxmot.engine.config.experiments import resolve_experiment_path

    job_dir = contained_path(root, f"jobs/{job['id']}")
    job_dir.mkdir(parents=True, exist_ok=True)
    dataset_root = Path(dataset["path"]).resolve()
    dataset_root.relative_to(root.resolve() / "datasets")
    manifest = dataset["manifest"]
    split = str(job["settings"]["split"])
    if split not in manifest["splits"]:
        raise ValueError("The selected split does not belong to this dataset version.")
    sequences = [sequence for sequence in manifest["sequences"] if sequence["split"] == split]
    has_gt = bool(sequences) and all(sequence.get("ground_truth_sha256") for sequence in sequences)
    if job["kind"] != "materialize" and not has_gt:
        raise ValueError("Evaluation and tuning require ground truth for every selected sequence.")
    source = resolve_experiment_path(job["settings"]["experiment"])
    experiment = yaml.safe_load(source.read_text(encoding="utf-8"))
    # Dataset identities incorporate annotations and split membership. MOT class
    # semantics remain the canonical pedestrian/ignore classes during import.
    dataset_yaml = {
        "id": f"research-{dataset['id']}",
        "format": {"layout": "mot", "box_type": "aabb"},
        "storage": {"root": dataset_root.relative_to(root.resolve() / "datasets").as_posix()},
        "default_split": split,
        "splits": {split: {"path": split, "has_ground_truth": bool(has_gt)}},
        "classes": {
            "target": {"pedestrian": 1},
            "ignore": {"person_on_vehicle": 2, "static_person": 7, "distractor": 8, "reflection": 12},
        },
    }
    dataset_path = job_dir / "dataset.yaml"
    dataset_path.write_text(yaml.safe_dump(dataset_yaml, sort_keys=False), encoding="utf-8")
    experiment["dataset"] = {"ref": str(dataset_path), "split": split}
    # The filename controls core experiment identity: use the same name across
    # jobs so content-identical materializations can reuse the immutable build.
    experiment_path = job_dir / "experiment.yaml"
    experiment_path.write_text(yaml.safe_dump(experiment, sort_keys=False), encoding="utf-8")
    write_json(job_dir / "dataset-manifest.json", manifest)
    return job_dir, experiment_path


def _finite_metrics(values: Mapping[str, Any]) -> dict[str, float]:
    """Keep numeric metrics portable between PostgreSQL, JSON and MLflow."""
    return {
        str(key): float(value)
        for key, value in values.items()
        if not isinstance(value, bool) and isinstance(value, (int, float)) and math.isfinite(float(value))
    }


def execute_job(
    job: Mapping[str, Any],
    dataset: Mapping[str, Any],
    *,
    root: Path,
    config: Mapping[str, Any],
    dependency: Mapping[str, Any] | None = None,
    progress: Progress | None = None,
) -> dict[str, Any]:
    """Materialize, evaluate or tune through the existing core Python APIs."""
    from boxmot import __version__
    from boxmot.engine.config.experiments import resolve_experiment_config
    from boxmot.engine.config.runtime import build_mode_namespace
    from boxmot.engine.config.trackers import resolve_tracker_options
    from boxmot_platform.engine.config.tracking import resolve_stream_tracking

    started = time.monotonic()
    report = progress or (lambda value: None)
    job_dir, experiment = prepare_inputs(job, dataset, root)
    settings = job["settings"]
    kind = job["kind"]
    resolved = resolve_experiment_config(experiment, mode="materialize" if kind == "materialize" else "eval")
    write_json(job_dir / "effective-configuration.json", resolved)
    builds = root / "builds"
    builds.mkdir(parents=True, exist_ok=True)
    common = {
        "experiment": experiment,
        "split": settings["split"],
        "tracker": settings["tracker"],
        "tracker_backend": "python",
        "device": config.get("device", "cpu"),
        "build_root": builds,
        "data_root": root / "datasets",
        "sequence_workers": 1,
        "project": job_dir / "outputs",
        "verbose": False,
    }
    result: dict[str, Any] = {"metrics": {}, "trials": []}
    if kind == "materialize":
        from boxmot.engine.materialization.progress import MaterializationProgress
        from boxmot.engine.materialization.workflow import materialize

        class JobProgress(MaterializationProgress):
            """Forward stage checkpoints through a bounded atomic progress file."""

            reused = False
            stage_index = 0
            stage_count = 1
            stage_total = 1

            def setup_status(self, message: str) -> None:
                report({"stage": "preparing", "message": message})

            def stage_started(self, plan, stage, *, completed_shards: int) -> None:
                super().stage_started(plan, stage, completed_shards=completed_shards)
                stages = [item.name for item in plan.ordered_stages()]
                self.stage_index, self.stage_count = stages.index(stage.name), len(stages)
                frames = int(plan.metadata.get("source_count", 1))
                self.stage_total = (
                    1
                    if stage.name == "finalize"
                    else frames
                    if stage.name == "embed"
                    else (frames + stage.batch_size - 1) // stage.batch_size
                )
                self.shard_completed(stage.name, "", completed_shards=completed_shards)

            def shard_completed(self, stage_name, shard_id, *, completed_shards, items=None, rows=None) -> None:
                report(
                    {
                        "stage": stage_name,
                        "completed": completed_shards,
                        "total": self.stage_total,
                        "fraction": (self.stage_index + min(1, completed_shards / max(1, self.stage_total)))
                        / self.stage_count,
                        "items": items,
                        "rows": rows,
                    }
                )

            def build_reused(self, output_root: Path) -> None:
                self.reused = True
                report({"stage": "reused", "message": "Reused a matching materialization."})

        reporter = JobProgress()
        options = {
            "experiment": experiment,
            "device": common["device"],
            "build_root": builds,
            "data_root": root / "datasets",
            "publish_embeddings": resolved.get("reid") is not None,
            "publish_masks": False,
            "publish_image_refs": True,
            "resume": True,
        }
        args = build_mode_namespace("materialize", options, explicit_keys=set(options))
        build = materialize(args, progress=reporter)
        result["reused"] = reporter.reused
    else:
        if dependency is None or dependency.get("kind") != "materialize" or dependency.get("state") != "succeeded":
            raise ValueError("Select a successfully completed materialization before evaluation or tuning.")
        if dependency["dataset_id"] != job["dataset_id"] or any(
            dependency["settings"][key] != settings[key] for key in ("experiment", "split")
        ):
            raise ValueError("Materialization must match the exact dataset version, experiment and split.")
        build = contained_path(root, dependency["result"]["build_path"])
        build.relative_to(builds.resolve())
        common["build"] = build
        if kind == "evaluate":
            from boxmot.engine.eval.evaluator import run_eval

            report({"stage": "evaluating"})
            sequence_progress: dict[str, int] = {}
            total_frames = sum(
                item["frame_count"] for item in dataset["manifest"]["sequences"] if item["split"] == settings["split"]
            )

            def replay_progress(event: Any) -> None:
                sequence_progress[event.sequence_id] = event.completed
                completed = sum(sequence_progress.values())
                report(
                    {
                        "stage": "evaluating",
                        "completed": completed,
                        "total": total_frames,
                        "fraction": completed / max(1, total_frames),
                    }
                )

            evaluated = run_eval(**common, show_progress=False, progress_callback=replay_progress)
            result["metrics"] = _finite_metrics(evaluated.summary)
            tracker_options = resolve_tracker_options(evaluated.args, include_defaults=True, stamp_timing=True)
            write_json(job_dir / "evaluation.json", evaluated.to_dict(include_raw=True))
        elif kind == "tune":
            from boxmot.engine.tuning.tuner import _configure_ray_environment, run_tune

            report({"stage": "tuning", "completed": 0, "total": settings["n_trials"]})
            _configure_ray_environment()
            os.environ["RAY_ENABLE_UV_RUN_RUNTIME_ENV"] = "0"
            import ray

            # Callers may already have imported Ray before this entrypoint.
            # Its uv integration snapshots the flag at import and otherwise
            # uploads/rebuilds the whole checkout for local actor processes.
            ray._private.ray_constants.RAY_ENABLE_UV_RUN_RUNTIME_ENV = False
            # Ray UNIX socket names cannot fit beneath long scoped job paths.
            # Its temporary runtime is bounded; persistent trial outputs stay
            # under project/job_dir and are retained after shutdown.
            with tempfile.TemporaryDirectory(prefix="bmr-") as runtime:
                ray.init(
                    num_cpus=int(config.get("inference_threads", 1)),
                    object_store_memory=128 * 1024**2,
                    include_dashboard=False,
                    log_to_driver=False,
                    _temp_dir=runtime,
                )
                try:
                    tuned = run_tune(
                        **common,
                        n_trials=int(settings["n_trials"]),
                        seed=int(settings.get("seed", 0)),
                        max_concurrent_trials=1,
                        search_alg="optuna",
                        objectives=("HOTA",),
                        maximize=("HOTA",),
                    )
                finally:
                    ray.shutdown()
            result["metrics"] = _finite_metrics(tuned.summary)
            requested = int(settings["n_trials"])
            completed = len(tuned.trials)
            result["trial_counts"] = {
                "requested": requested,
                "completed": completed,
                "failed": max(0, requested - completed),
            }
            if completed < requested:
                result["warnings"] = [f"{completed} of {requested} trials completed; {requested - completed} failed."]
            result["trials"] = [
                {
                    "index": trial.index,
                    "config": trial.config,
                    "metrics": _finite_metrics(trial.summary),
                    "score": list(trial.score),
                }
                for trial in tuned.trials
            ]
            tracker_options = tuned.best_config
            write_json(job_dir / "tuning.json", tuned.to_dict(include_raw=True))
        else:
            raise ValueError("Unknown research job kind.")
        profile = resolve_stream_tracking({"experiment": settings["experiment"], "tracker": settings["tracker"]})
        result["profile"] = {
            **{key: profile[key] for key in ("detector", "reid", "imgsz", "conf", "classes", "geometry")},
            "tracker": settings["tracker"],
            "tracker_backend": "python",
            "tracker_parameters": tracker_options,
            "experiment": settings["experiment"],
        }
        write_json(job_dir / "processing-profile.json", result["profile"])
    from boxmot.datasets import DatasetManifest

    manifest = DatasetManifest.load(build)
    result.update(
        build_id=manifest.build_id,
        build_path=build.resolve().relative_to(root.resolve()).as_posix(),
        provenance={
            "dataset_id": job["dataset_id"],
            "experiment": settings["experiment"],
            "split": settings["split"],
            "boxmot_version": __version__,
            "python_version": platform.python_version(),
            "machine": platform.machine(),
            "device": common["device"],
            "inference_threads": int(config.get("inference_threads", 1)),
            "revision": os.environ.get("BOXMOT_SOURCE_REVISION", "unknown"),
            "image": os.environ.get("BOXMOT_RESEARCH_IMAGE", "unknown"),
        },
    )
    result["metrics"]["duration_seconds"] = time.monotonic() - started
    result["metrics"]["source_frames"] = sum(
        sequence["frame_count"]
        for sequence in dataset["manifest"]["sequences"]
        if sequence["split"] == settings["split"]
    )
    result["metrics"]["cached_detections"] = int(manifest.counts.get("instances", 0))
    result["metrics"]["cached_embeddings"] = int(manifest.counts.get("embeddings", 0))
    result["metrics"]["build_bytes"] = sum(artifact.size_bytes for artifact in manifest.artifacts)
    write_json(job_dir / "build-manifest.json", manifest.to_dict())
    result["artifacts"] = [
        name
        for name in (
            "dataset-manifest.json",
            "effective-configuration.json",
            "build-manifest.json",
            "evaluation.json",
            "tuning.json",
            "processing-profile.json",
            "dataset.yaml",
            "experiment.yaml",
        )
        if (job_dir / name).is_file()
    ]
    result["mlflow"] = {"state": "pending" if config.get("mlflow_tracking_uri") else "disabled"}
    write_json(job_dir / "result.json", result)
    report({"stage": "completed", "completed": 1, "total": 1, "fraction": 1.0})
    return result
