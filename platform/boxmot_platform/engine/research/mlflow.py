"""Optional, bounded MLflow REST logging with durable retry identities.

Uses the documented tracking and proxied artifact APIs:
https://mlflow.org/docs/latest/api_reference/rest-api.html
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import time
from collections.abc import Mapping
from pathlib import Path, PurePosixPath
from typing import Any
from urllib.parse import quote, urlsplit

import httpx

from boxmot_platform.engine.research.execution import contained_path, write_json

_MAX_ARTIFACT_BYTES = 16 * 1024**2


class MLflowSyncError(RuntimeError):
    """An optional remote log failed; local research results remain usable."""


class MLflowClient:
    """Log one job through an administrator-configured tracking server."""

    def __init__(self, config: Mapping[str, Any], *, transport: httpx.BaseTransport | None = None) -> None:
        self.config = config
        self.uri = str(config["mlflow_tracking_uri"]).rstrip("/")
        token_name = config.get("mlflow_token_env")
        token = os.environ.get(token_name, "") if token_name else ""
        if token_name and not token:
            raise MLflowSyncError("MLflow token environment variable is not set.")
        self.http = httpx.Client(
            headers={"Authorization": f"Bearer {token}"} if token else {},
            timeout=float(config.get("mlflow_timeout_seconds", 5)),
            follow_redirects=False,
            transport=transport,
        )

    def close(self) -> None:
        """Release HTTP resources after a bounded sync attempt."""
        self.http.close()

    def request(self, endpoint: str, *, method: str = "POST", **kwargs: Any) -> dict[str, Any]:
        """Do not expose response bodies, endpoint credentials or headers in errors."""
        try:
            with self.http.stream(method, f"{self.uri}/api/2.0/mlflow/{endpoint}", **kwargs) as response:
                if response.status_code >= 300:
                    raise MLflowSyncError(f"MLflow {endpoint} returned HTTP {response.status_code}.")
                chunks = bytearray()
                for chunk in response.iter_bytes():
                    chunks.extend(chunk)
                    if len(chunks) > 1024**2:
                        raise MLflowSyncError("MLflow response exceeded the size limit.")
                value = json.loads(chunks or b"{}")
        except (httpx.HTTPError, ValueError) as error:
            raise MLflowSyncError("MLflow request failed; synchronization will be retried.") from error
        if not isinstance(value, dict):
            raise MLflowSyncError("MLflow returned an invalid response.")
        return value

    def experiment(self) -> str:
        """Find or create the configured experiment, tolerating concurrent creation."""
        name = self.config.get("mlflow_experiment_name", "boxmot-research")
        try:
            return str(
                self.request("experiments/get-by-name", method="GET", params={"experiment_name": name})["experiment"][
                    "experiment_id"
                ]
            )
        except MLflowSyncError:
            try:
                return str(self.request("experiments/create", json={"name": name})["experiment_id"])
            except MLflowSyncError:
                return str(
                    self.request("experiments/get-by-name", method="GET", params={"experiment_name": name})[
                        "experiment"
                    ]["experiment_id"]
                )

    def run(self, experiment_id: str, key: str, name: str, *, parent: str | None = None) -> dict[str, Any]:
        """Find a stable job/trial tag after an ambiguous create response timeout."""
        if not re.fullmatch(r"[A-Za-z0-9._:-]{1,160}", key):
            raise MLflowSyncError("Invalid MLflow run identity.")
        found = self.request(
            "runs/search",
            json={
                "experiment_ids": [experiment_id],
                "filter": f"tags.`boxmot.job` = '{key}'",
                "max_results": 1,
            },
        ).get("runs", [])
        if found:
            return found[0]["info"]
        tags = [{"key": "boxmot.job", "value": key}, {"key": "mlflow.runName", "value": name}]
        if parent:
            tags.append({"key": "mlflow.parentRunId", "value": parent})
        return self.request(
            "runs/create",
            json={
                "experiment_id": experiment_id,
                "start_time": int(time.time() * 1000),
                "tags": tags,
            },
        )["run"]["info"]

    def log(
        self,
        run_id: str,
        *,
        params: Mapping[str, Any],
        metrics: Mapping[str, Any],
        timestamp: int | None = None,
    ) -> None:
        """Stay below the documented 100-parameter / 1 MB batch bounds."""
        normalized = [
            {
                "key": str(key)[:250],
                "value": (value if isinstance(value, str) else json.dumps(value, default=str))[:5900],
            }
            for key, value in params.items()
            if value is not None
        ]
        timestamp = int(time.time() * 1000) if timestamp is None else timestamp
        normalized_metrics = [
            {"key": str(key)[:250], "value": float(value), "timestamp": timestamp, "step": 0}
            for key, value in metrics.items()
            if isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(float(value))
        ]
        for index in range(0, max(1, len(normalized)), 100):
            self.request(
                "runs/log-batch",
                json={
                    "run_id": run_id,
                    "params": normalized[index : index + 100],
                    "metrics": normalized_metrics if index == 0 else [],
                },
            )

    def artifact(self, info: Mapping[str, Any], path: Path, name: str) -> None:
        """Upload through the configured server only; never follow remote artifact URLs."""
        uri = urlsplit(str(info.get("artifact_uri", "")))
        if uri.scheme != "mlflow-artifacts" or uri.netloc:
            raise MLflowSyncError("MLflow requires proxied artifacts (start the server with --serve-artifacts).")
        relative = PurePosixPath(uri.path.lstrip("/"))
        filename = PurePosixPath(name)
        if ".." in relative.parts or filename.is_absolute() or ".." in filename.parts:
            raise MLflowSyncError("MLflow returned an invalid artifact path.")
        if path.stat().st_size > _MAX_ARTIFACT_BYTES:
            raise MLflowSyncError("A research metadata artifact exceeded the MLflow upload size limit.")
        target = quote(str(relative / filename), safe="/")
        try:
            with path.open("rb") as stream:
                response = self.http.put(
                    f"{self.uri}/api/2.0/mlflow-artifacts/artifacts/{target}",
                    content=stream,
                    headers={"Content-Type": "application/octet-stream"},
                )
            if response.status_code >= 300:
                raise MLflowSyncError(f"MLflow artifact upload returned HTTP {response.status_code}.")
        except httpx.HTTPError as error:
            raise MLflowSyncError("MLflow artifact upload failed; synchronization will be retried.") from error


def sync_job(
    job: Mapping[str, Any],
    dataset: Mapping[str, Any],
    *,
    root: Path,
    config: Mapping[str, Any],
    transport: httpx.BaseTransport | None = None,
) -> dict[str, Any]:
    """Return pending on any remote failure without changing the research job state."""
    if not config.get("mlflow_tracking_uri"):
        return {"state": "disabled"}
    directory = contained_path(root, f"jobs/{job['id']}")
    state_file = directory / "mlflow.json"
    state: dict[str, Any] = {"state": "pending"}
    if state_file.exists():
        state.update(json.loads(state_file.read_text(encoding="utf-8")))
    destination = hashlib.sha256(
        json.dumps(
            [
                config["mlflow_tracking_uri"],
                config.get("mlflow_experiment_name", "boxmot-research"),
            ]
        ).encode()
    ).hexdigest()
    if state.get("destination") != destination:
        state = {"state": "pending", "destination": destination, "timestamp": int(time.time() * 1000)}
    state["state"] = "pending"
    client = None
    try:
        client = MLflowClient(config, transport=transport)
        experiment_id = state.get("experiment_id") or client.experiment()
        info = client.run(experiment_id, job["id"], f"{job['kind']} · {dataset['name']}")
        run_id = info["run_id"]
        public = (config.get("mlflow_public_url") or config["mlflow_tracking_uri"]).rstrip("/")
        state.update(
            experiment_id=experiment_id,
            run_id=run_id,
            url=f"{public}/#/experiments/{quote(str(experiment_id), safe='')}/runs/{quote(run_id, safe='')}",
        )
        write_json(state_file, state)
        result = job["result"]
        if not state.get("metadata_synced"):
            client.log(
                run_id,
                params={**job["settings"], **result.get("provenance", {}), "build_id": result.get("build_id")},
                metrics=result.get("metrics", {}),
                timestamp=state["timestamp"],
            )
            client.request(
                "runs/log-inputs",
                json={
                    "run_id": run_id,
                    "datasets": [
                        {
                            "tags": [{"key": "mlflow.data.context", "value": job["settings"]["split"]}],
                            "dataset": {
                                "name": dataset["name"],
                                "digest": dataset["id"][:32],
                                "source_type": "boxmot",
                                "source": json.dumps(
                                    {"dataset_id": dataset["id"], "manifest": "dataset-manifest.json"}
                                ),
                                "profile": json.dumps({"sequences": len(dataset["manifest"]["sequences"])}),
                            },
                        }
                    ],
                },
            )
            state["metadata_synced"] = True
            write_json(state_file, state)
        uploaded = state.setdefault("uploaded_artifacts", [])
        for name in result.get("artifacts", []):
            if name in uploaded:
                continue
            client.artifact(info, contained_path(directory, name), name)
            uploaded.append(name)
            write_json(state_file, state)
        completed_trials = state.setdefault("synced_trials", [])
        for trial in result.get("trials", []):
            if trial["index"] in completed_trials:
                continue
            trial_info = client.run(
                experiment_id, f"{job['id']}:{trial['index']}", f"Trial {trial['index']}", parent=run_id
            )
            client.log(
                trial_info["run_id"], params=trial["config"], metrics=trial["metrics"], timestamp=state["timestamp"]
            )
            client.request("runs/update", json={"run_id": trial_info["run_id"], "status": "FINISHED"})
            completed_trials.append(trial["index"])
            write_json(state_file, state)
        client.request("runs/update", json={"run_id": run_id, "status": "FINISHED"})
        state.update(state="synced")
        state.pop("error", None)
    except MLflowSyncError as error:
        state["error"] = f"{error} Local research results are available."
    except (KeyError, TypeError, ValueError, OSError):
        # Remote messages can contain credentials or server-local paths. Keep a
        # stable public error and the saved run identity for a later retry.
        state["error"] = "MLflow synchronization is pending; local results are available."
    finally:
        if client is not None:
            client.close()
    state["last_attempt_at"] = time.time()
    write_json(state_file, state)
    return state
