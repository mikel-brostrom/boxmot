"""Bounded FIFO research worker with isolated, cancellable child processes."""

from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import sys
import threading
import time
import uuid
from collections.abc import Mapping
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from boxmot.utils import logger as LOGGER
from boxmot_platform.engine.research.execution import contained_path, write_json

_MAX_MESSAGE_BYTES = 16 * 1024**2


def read_message(path: Path) -> dict[str, Any]:
    """Read bounded local snapshots, results and progress documents."""
    with path.open("rb") as stream:
        raw = stream.read(_MAX_MESSAGE_BYTES + 1)
    if len(raw) > _MAX_MESSAGE_BYTES:
        raise ValueError("Research message exceeded the size limit.")
    value = json.loads(raw)
    if not isinstance(value, dict):
        raise ValueError("Research message must be a mapping.")
    return value


def _terminate(process: subprocess.Popen, *, grace_seconds: float = 5.0) -> None:
    """Terminate the entire job process group, then forcibly reap stragglers."""
    try:
        os.killpg(process.pid, signal.SIGTERM)
    except ProcessLookupError:
        pass
    try:
        process.wait(timeout=grace_seconds)
    except subprocess.TimeoutExpired:
        pass
    # A parent can exit before spawned stage workers; always kill the group.
    try:
        os.killpg(process.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    process.wait(timeout=5)


def _artifact_bytes(paths: tuple[Path, ...]) -> int:
    """Account retained outputs without following directory symlinks."""
    total = 0
    for root in paths:
        for directory, _children, filenames in os.walk(root, followlinks=False):
            for name in filenames:
                path = Path(directory) / name
                try:
                    if not path.is_symlink():
                        total += path.stat().st_size
                except FileNotFoundError:
                    continue
    return total


def _tuning_progress(directory: Path, trials: int) -> dict[str, Any]:
    """Count completed persisted trial reports without loading Ray in the supervisor."""
    completed = 0
    for path in directory.glob("outputs/ray/*/*/trial_*/result.json"):
        with path.open("rb") as stream:
            raw = stream.read(1024**2)
        for line in raw.splitlines():
            try:
                report = json.loads(line)
            except ValueError:
                continue  # Ray may currently be publishing the final line.
            if report.get("done") is True:
                completed += 1
                break
    return {
        "stage": "tuning",
        "completed": min(completed, trials),
        "total": trials,
        "fraction": min(completed, trials) / max(1, trials),
    }


def run_job(store: Any, job: Mapping[str, Any], worker_id: str, *, stop: threading.Event) -> None:
    """Supervise one claimed generation and retain outputs on failure or cancellation."""
    config = asdict(store.config)
    root = store.root.resolve()
    directory = contained_path(root, f"jobs/{job['id']}")
    directory.mkdir(parents=True, exist_ok=True)
    dependency_id = job["settings"].get("materialization_job_id")
    request = {
        "job": dict(job),
        "dataset": store.get_dataset(job["dataset_id"], internal=True),
        "root": str(root),
        "config": config,
        "dependency": store.get_job(dependency_id) if dependency_id else None,
    }
    write_json(directory / "request.json", request)
    environment = dict(os.environ)
    threads = str(config["inference_threads"])
    environment.update(
        OMP_NUM_THREADS=threads,
        MKL_NUM_THREADS=threads,
        OPENBLAS_NUM_THREADS="1",
        NUMEXPR_NUM_THREADS=threads,
        RAY_ENABLE_UV_RUN_RUNTIME_ENV="0",
        XDG_CACHE_HOME=str(root / "model-cache"),
        TORCH_HOME=str(root / "model-cache" / "torch"),
        HF_HOME=str(root / "model-cache" / "huggingface"),
    )
    started = time.monotonic()
    last_quota_check = started
    accounted_paths = (root / "builds", root / "model-cache", root / "jobs")
    state, error = "failed", "Research process did not complete."
    process = None
    try:
        if _artifact_bytes(accounted_paths) >= config["max_artifact_bytes"]:
            store.finish(job["id"], worker_id, state="failed", error="Research artifact storage is full.")
            return
        if not store.heartbeat(job["id"], worker_id, {"stage": "starting"}):
            store.finish(job["id"], worker_id, state="cancelled")
            return
        with (directory / "worker.log").open("wb") as log:
            process = subprocess.Popen(
                [
                    sys.executable,
                    "-m",
                    "boxmot_platform.engine.research.worker",
                    "--execute",
                    str(directory / "request.json"),
                ],
                stdout=log,
                stderr=subprocess.STDOUT,
                stdin=subprocess.DEVNULL,
                start_new_session=True,
                env=environment,
            )
            while process.poll() is None:
                now = time.monotonic()
                if stop.is_set():
                    error = "Research worker stopped; start a new job to retry."
                    break
                if now - started > config["job_timeout_seconds"]:
                    error = "Research job exceeded its configured time limit."
                    break
                progress = {"stage": "running", "elapsed_seconds": round(now - started, 1)}
                progress_path = directory / "progress.json"
                if progress_path.exists():
                    progress.update(read_message(progress_path))
                if job["kind"] == "tune" and progress.get("stage") == "tuning":
                    progress.update(_tuning_progress(directory, job["settings"]["n_trials"]))
                if not store.heartbeat(job["id"], worker_id, progress):
                    state, error = "cancelled", None
                    break
                if now - last_quota_check >= 5:
                    if _artifact_bytes(accounted_paths) > config["max_artifact_bytes"]:
                        error = "Research job exceeded its configured artifact size limit."
                        break
                    last_quota_check = now
                stop.wait(0.5)
            else:
                if not store.heartbeat(job["id"], worker_id):
                    state, error = "cancelled", None
                elif process.returncode == 0:
                    result = read_message(directory / "result.json")
                    if _artifact_bytes(accounted_paths) > config["max_artifact_bytes"]:
                        error = "Research job exceeded its configured artifact size limit."
                    else:
                        store.finish(job["id"], worker_id, state="succeeded", result=result)
                        return
                else:
                    error_path = directory / "error.json"
                    error = read_message(error_path).get("error", error) if error_path.exists() else error
    except Exception:
        LOGGER.exception("Research job supervision failed.")
        error = "Research job failed; inspect its worker log for details."
    finally:
        if process is not None:
            _terminate(process)
    store.finish(job["id"], worker_id, state=state, error=error)


def sync_pending(store: Any, *, stop: threading.Event) -> None:
    """Retry one remote log in a bounded child without rerunning research compute."""
    jobs = store.pending_mlflow_jobs(limit=100)
    if not jobs or stop.is_set():
        return
    job = min(jobs, key=lambda value: value.get("result", {}).get("mlflow", {}).get("last_attempt_at", 0))
    directory = contained_path(store.root, f"jobs/{job['id']}")
    request = {
        "job": job,
        "dataset": store.get_dataset(job["dataset_id"], internal=True),
        "root": str(store.root),
        "config": asdict(store.config),
    }
    path = directory / "sync-request.json"
    write_json(path, request)
    with (directory / "mlflow.log").open("wb") as log:
        process = subprocess.Popen(
            [sys.executable, "-m", "boxmot_platform.engine.research.worker", "--sync", str(path)],
            stdout=log,
            stderr=subprocess.STDOUT,
            stdin=subprocess.DEVNULL,
            start_new_session=True,
        )
        deadline = time.monotonic() + 30
        try:
            while process.poll() is None and not stop.wait(0.2) and time.monotonic() < deadline:
                pass
        finally:
            _terminate(process)
    state_file = directory / "mlflow.json"
    if state_file.exists():
        state = read_message(state_file)
    else:
        state = {"state": "pending", "error": "MLflow synchronization is pending; local results are available."}
    state["last_attempt_at"] = time.time()
    store.update_mlflow(job["id"], state)


def run_worker(store: Any, *, once: bool = False, poll_seconds: float = 2.0) -> None:
    """Process the durable queue serially; research is disabled unless configured."""
    if not store.config.enabled:
        raise ValueError("Research is disabled in this deployment.")
    if poll_seconds <= 0:
        raise ValueError("Worker poll interval must be positive.")
    stop = threading.Event()
    worker_id = uuid.uuid4().hex
    store.root.mkdir(parents=True, exist_ok=True)

    def report_health() -> None:
        """Keep a readiness pulse independent of model work and remote logging."""
        while not stop.is_set():
            write_json(
                store.root / "worker-health.json",
                {
                    "worker_id": worker_id,
                    "updated_at": datetime.now(timezone.utc).isoformat(),
                    "status": "running",
                },
            )
            stop.wait(2)

    health = threading.Thread(target=report_health, name="research-health", daemon=True)
    health.start()
    previous = {}
    if threading.current_thread() is threading.main_thread():
        for number in (signal.SIGTERM, signal.SIGINT):
            previous[number] = signal.signal(number, lambda *_args: stop.set())
    last_sync = 0.0
    try:
        while not stop.is_set():
            job = store.claim(worker_id)
            if job is not None:
                run_job(store, job, worker_id, stop=stop)
            if time.monotonic() - last_sync >= 60 and not stop.is_set():
                sync_pending(store, stop=stop)
                last_sync = time.monotonic()
            if once:
                return
            if job is None:
                stop.wait(poll_seconds)
    finally:
        stop.set()
        health.join(timeout=3)
        write_json(
            store.root / "worker-health.json",
            {
                "worker_id": worker_id,
                "updated_at": datetime.now(timezone.utc).isoformat(),
                "status": "stopped",
            },
        )
        for number, handler in previous.items():
            signal.signal(number, handler)


def main() -> None:
    """Internal child entrypoint; user commands create validated store snapshots."""
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--execute", type=Path)
    group.add_argument("--sync", type=Path)
    arguments = parser.parse_args()
    path = arguments.execute or arguments.sync
    request = read_message(path)
    root = Path(request["root"]).resolve()
    directory = contained_path(root, f"jobs/{request['job']['id']}")
    if path.resolve().parent != directory:
        raise ValueError("Research child input must belong to its job directory.")
    if arguments.sync:
        from boxmot_platform.engine.research.mlflow import sync_job

        sync_job(request["job"], request["dataset"], root=root, config=request["config"])
        return

    def interrupted(*_args: Any) -> None:
        raise KeyboardInterrupt("Research job stopped.")

    signal.signal(signal.SIGTERM, interrupted)
    try:
        import cv2
        import torch

        from boxmot_platform.engine.research.execution import execute_job

        torch.set_num_threads(request["config"]["inference_threads"])
        cv2.setNumThreads(1)
        execute_job(
            request["job"],
            request["dataset"],
            root=root,
            config=request["config"],
            dependency=request.get("dependency"),
            progress=lambda value: write_json(directory / "progress.json", value),
        )
    except BaseException as error:
        write_json(directory / "error.json", {"error": f"{type(error).__name__}: {str(error)[:1000]}"})
        raise


if __name__ == "__main__":
    main()
