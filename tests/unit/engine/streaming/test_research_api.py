"""Research HTTP authorization, scope, immutability and admission boundaries."""

from __future__ import annotations

from uuid import uuid4

import pytest
from boxmot_platform.engine.config.research import ResearchConfig
from boxmot_platform.research.store import ResearchStore, initialize_schema

from tests.unit.engine.streaming import test_recordings_api as recordings_http
from tests.unit.research.test_datasets import dataset_body, recording

api = recordings_http.api


@pytest.fixture
def research_api(api, attribute_database):
    request, gateway, registry, auth = api
    initialize_schema("BOXMOT_ATTRIBUTES_DATABASE_URL")
    gateway._research_config = ResearchConfig(enabled=True, max_trials=2)
    store = ResearchStore(
        gateway._research_config, gateway._recordings, "api-" + uuid4().hex, "BOXMOT_ATTRIBUTES_DATABASE_URL",
    )
    gateway._research = store
    source = recording(gateway._recordings)
    registry.records.append({"id": "recording-one", "source_type": "recording", "recording_id": source["id"]})
    yield request, gateway, registry, auth, source
    for table in ("requests", "profiles", "jobs", "datasets"):
        attribute_database.execute(f"DELETE FROM boxmot_research.{table} WHERE scope=%s", (store.scope,))


def test_research_is_optional_and_authentication_precedes_dispatch(api):
    request, gateway, registry, auth = api
    assert request("GET", "/api/research/status") == (200, {"enabled": False})
    assert request("GET", "/api/research/datasets")[0] == 404
    assert request("POST", "/api/research/jobs", {})[0] == 404
    auth.denied = 401
    assert request("GET", "/api/research/status")[0] == 401
    assert request("POST", "/api/research/datasets", {})[0] == 401
    assert gateway._research is None
    assert registry.records == []


def test_dataset_scope_is_checked_before_reading_uploads(research_api):
    request, gateway, registry, auth, source = research_api
    other = recording(gateway._recordings, color="blue")
    assert request("POST", "/api/research/datasets", dataset_body(other["id"]))[0] == 404
    assert gateway._research.list_datasets() == []
    auth.denied = 403
    assert request("POST", "/api/research/datasets", dataset_body(source["id"]))[0] == 403
    assert gateway._research.list_datasets() == []


def test_dataset_job_and_profile_workflow_does_not_change_cameras(research_api):
    request, gateway, registry, auth, source = research_api
    before = registry.list()
    body = {**dataset_body(source["id"], ground_truth="1,1,1,2,3,4,1,1,1"), "request_id": "dataset-request"}
    status, created = request("POST", "/api/research/datasets", body)
    assert status == 200
    dataset = created["dataset"]
    assert "path" not in dataset
    assert request("POST", "/api/research/datasets", body) == (200, created)
    assert request("GET", "/api/research/datasets")[1]["datasets"] == [dataset]
    assert request("GET", f"/api/research/datasets/{dataset['id']}") == (200, created)
    job_body = {"dataset_id": dataset["id"], "kind": "materialize", "split": "train"}
    job = request("POST", "/api/research/jobs", job_body)[1]["job"]
    assert request("POST", "/api/research/jobs", job_body)[1]["job"]["id"] == job["id"]
    assert gateway._research.claim("test-worker")["id"] == job["id"]
    gateway._research.finish(job["id"], "test-worker", result={"build_id": "a" * 64})
    evaluation = request("POST", "/api/research/jobs", {
        **job_body, "kind": "evaluate", "materialization_job_id": job["id"],
    })[1]["job"]
    gateway._research.claim("test-worker")
    gateway._research.finish(evaluation["id"], "test-worker", result={
        "metrics": {"HOTA": 42}, "profile": {"tracker": "bytetrack", "tracker_parameters": {}},
    })
    saved = request("POST", "/api/research/profiles", {"job_id": evaluation["id"], "name": "Door tracker"})
    assert saved[0] == 200
    assert saved[1]["profile"]["version"] == 1
    assert request("GET", "/api/research/profiles")[1]["profiles"] == [saved[1]["profile"]]
    assert registry.list() == before
    registry.records.clear()
    assert request("DELETE", f"/api/recordings/{source['id']}")[0] == 409


@pytest.mark.parametrize("body", [
    {"kind": "other"}, {"experiment": "/tmp/private.yaml"}, {"tracker": "unknown"},
    {"kind": "tune", "n_trials": 3}, {"dataset_id": "b" * 64}, {"device": "0"},
])
def test_job_input_is_bounded_and_uses_server_owned_options(research_api, body):
    request, _, _, _, source = research_api
    dataset = request("POST", "/api/research/datasets", dataset_body(source["id"]))[1]["dataset"]
    status, _ = request("POST", "/api/research/jobs", {
        "dataset_id": dataset["id"], "kind": "materialize", "split": "train", **body,
    })
    assert status in {400, 404}
    assert request("GET", "/api/research/jobs")[1]["jobs"] == []


def test_cancel_auth_and_malformed_requests(research_api):
    request, _, _, auth, source = research_api
    dataset = request("POST", "/api/research/datasets", dataset_body(source["id"]))[1]["dataset"]
    job = request("POST", "/api/research/jobs", {
        "dataset_id": dataset["id"], "kind": "materialize", "split": "train",
    })[1]["job"]
    route = f"/api/research/jobs/{job['id']}/cancel"
    auth.denied = 403
    assert request("POST", route, {})[0] == 403
    auth.denied = 0
    assert request("POST", route, {"unexpected": True})[0] == 400
    assert request("POST", route, {})[1]["job"]["state"] == "cancelled"
    assert request("GET", "/api/research/jobs?scope=other")[0] == 400
    assert request("POST", "/api/research/datasets", "[]")[0] == 400
    assert request("POST", "/api/research/datasets", "{invalid")[0] == 400
    assert request("POST", "/api/research/datasets", {}, {"Content-Type": "text/plain"})[0] == 400
