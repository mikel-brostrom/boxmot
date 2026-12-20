"""MLflow outage and replay contracts use the documented HTTP payloads."""

from __future__ import annotations

import json
import os
import uuid

import httpx
import pytest
from boxmot_platform.engine.research.mlflow import MLflowClient, MLflowSyncError, sync_job


def test_optional_mlflow_does_not_open_network(tmp_path):
    assert sync_job({}, {}, root=tmp_path, config={}) == {"state": "disabled"}


def test_sync_logs_dataset_trials_artifacts_and_reuses_run_after_outage(tmp_path):
    identity = "a" * 32
    directory = tmp_path / "jobs" / identity
    directory.mkdir(parents=True)
    (directory / "dataset-manifest.json").write_text('{"id":"dataset"}', encoding="utf-8")
    dataset = {"id": "b" * 64, "name": "MOT fixture", "manifest": {"sequences": [{"name": "sequence"}]}}
    job = {
        "id": identity,
        "kind": "tune",
        "settings": {"split": "train", "n_trials": 2},
        "result": {
            "build_id": "c" * 64,
            "metrics": {"HOTA": 90},
            "artifacts": ["dataset-manifest.json"],
            "trials": [
                {"index": 1, "config": {"track_thresh": 0.6}, "metrics": {"HOTA": 90}},
                {"index": 2, "config": {"track_thresh": 0.7}, "metrics": {"HOTA": 85}},
            ],
        },
    }
    runs = {}
    requests = []
    fail = [True]
    fail_trial = [True]

    def handler(request):
        path = request.url.path
        data = json.loads(request.content) if request.method == "POST" else {}
        requests.append((path, data, request))
        if path.endswith("get-by-name"):
            return httpx.Response(200, json={"experiment": {"experiment_id": "1"}})
        if path.endswith("runs/search"):
            key = data["filter"].split("'")[1]
            return httpx.Response(200, json={"runs": [{"info": runs[key]}] if key in runs else []})
        if path.endswith("runs/create"):
            key = next(tag["value"] for tag in data["tags"] if tag["key"] == "boxmot.job")
            run = {"run_id": f"run{len(runs)}", "artifact_uri": f"mlflow-artifacts:/1/{key}/artifacts"}
            runs[key] = run
            return httpx.Response(200, json={"run": {"info": run}})
        if path.endswith("runs/log-inputs") and fail[0]:
            fail[0] = False
            return httpx.Response(503, text="backend unavailable with secret-server-info")
        if path.endswith("runs/log-batch") and data["run_id"] == "run2" and fail_trial[0]:
            fail_trial[0] = False
            return httpx.Response(503, text="temporary trial logging failure")
        return httpx.Response(200, json={})

    config = {"mlflow_tracking_uri": "http://tracking:5000", "mlflow_public_url": "https://research.example"}
    first = sync_job(job, dataset, root=tmp_path, config=config, transport=httpx.MockTransport(handler))
    assert first["state"] == "pending"
    assert first["run_id"] == "run0"
    assert "secret-server-info" not in first["error"]
    second = sync_job(job, dataset, root=tmp_path, config=config, transport=httpx.MockTransport(handler))
    assert second["state"] == "pending"
    assert second["synced_trials"] == [1]
    third = sync_job(job, dataset, root=tmp_path, config=config, transport=httpx.MockTransport(handler))
    assert third["state"] == "synced"
    assert third["url"] == "https://research.example/#/experiments/1/runs/run0"
    assert len(runs) == 3  # one parent and two trials, including retries
    assert sum(request.method == "PUT" for _, _, request in requests) == 1
    assert sum(path.endswith("log-batch") and data["run_id"] == "run1" for path, data, _ in requests) == 1
    inputs = [data for path, data, _ in requests if path.endswith("log-inputs")][-1]
    assert inputs["datasets"][0]["dataset"]["source_type"] == "boxmot"
    assert json.loads(inputs["datasets"][0]["dataset"]["source"])["dataset_id"] == dataset["id"]
    assert any(request.method == "PUT" and request.content == b'{"id":"dataset"}' for _, _, request in requests)
    assert any(data.get("status") == "FINISHED" for _, data, _ in requests)


@pytest.mark.parametrize(
    "uri",
    [
        "file:///secrets",
        "https://attacker.example/file",
        "s3://bucket/key",
        "mlflow-artifacts://attacker.example/key",
        "mlflow-artifacts:/../escape",
    ],
)
def test_artifact_server_cannot_redirect_credentials_or_write_arbitrary_paths(tmp_path, uri):
    path = tmp_path / "result.json"
    path.write_text("{}", encoding="utf-8")
    client = MLflowClient(
        {"mlflow_tracking_uri": "https://tracking.example"},
        transport=httpx.MockTransport(
            lambda _: pytest.fail("Unsafe artifact destination contacted"),
        ),
    )
    try:
        with pytest.raises(MLflowSyncError):
            client.artifact({"artifact_uri": uri}, path, "result.json")
    finally:
        client.close()


def test_token_is_read_from_environment_and_not_in_public_error(tmp_path, monkeypatch):
    monkeypatch.setenv("RESEARCH_TOKEN", "sensitive-token")
    directory = tmp_path / "jobs" / ("a" * 32)
    directory.mkdir(parents=True)
    received = []

    def handler(request):
        received.append(request.headers["authorization"])
        return httpx.Response(500, text="sensitive-token")

    result = sync_job(
        {"id": "a" * 32},
        {},
        root=tmp_path,
        config={
            "mlflow_tracking_uri": "https://tracking.example",
            "mlflow_token_env": "RESEARCH_TOKEN",
        },
        transport=httpx.MockTransport(handler),
    )
    assert result["state"] == "pending"
    assert received and set(received) == {"Bearer sensitive-token"}
    assert "sensitive-token" not in json.dumps(result)


@pytest.mark.skipif(not os.environ.get("BOXMOT_TEST_MLFLOW_URL"), reason="Requires an isolated MLflow test server")
def test_real_mlflow_server_retains_inputs_metrics_artifacts_and_trial_lineage(tmp_path):
    identity = uuid.uuid4().hex
    directory = tmp_path / "jobs" / identity
    directory.mkdir(parents=True)
    document = {"dataset": "fixture", "version": "b" * 64}
    (directory / "dataset-manifest.json").write_text(json.dumps(document), encoding="utf-8")
    dataset = {"id": "b" * 64, "name": "MOT fixture", "manifest": {"sequences": [{"name": "sequence"}]}}
    job = {
        "id": identity,
        "kind": "tune",
        "settings": {"split": "train", "n_trials": 2},
        "result": {
            "build_id": "c" * 64,
            "metrics": {"HOTA": 90},
            "artifacts": ["dataset-manifest.json"],
            "trials": [
                {"index": number, "config": {"track_thresh": threshold}, "metrics": {"HOTA": metric}}
                for number, threshold, metric in ((1, 0.6, 90), (2, 0.7, 85))
            ],
        },
    }
    uri = os.environ["BOXMOT_TEST_MLFLOW_URL"]
    config = {"mlflow_tracking_uri": uri, "mlflow_experiment_name": f"boxmot-test-{identity}"}
    first = sync_job(job, dataset, root=tmp_path, config=config)
    assert first["state"] == "synced", first
    second = sync_job(job, dataset, root=tmp_path, config=config)
    assert second["state"] == "synced"
    assert second["run_id"] == first["run_id"]
    client = MLflowClient(config)
    try:
        run = client.request("runs/get", method="GET", params={"run_id": first["run_id"]})["run"]
        assert run["info"]["status"] == "FINISHED"
        assert run["inputs"]["dataset_inputs"][0]["dataset"]["digest"] == "b" * 32
        assert next(item["value"] for item in run["data"]["metrics"] if item["key"] == "HOTA") == 90
        runs = client.request("runs/search", json={"experiment_ids": [first["experiment_id"]]})["runs"]
        assert len(runs) == 3
        artifact = run["info"]["artifact_uri"].removeprefix("mlflow-artifacts:/")
        downloaded = httpx.get(f"{uri}/api/2.0/mlflow-artifacts/artifacts/{artifact}/dataset-manifest.json")
        downloaded.raise_for_status()
        assert downloaded.json() == document
    finally:
        client.close()
