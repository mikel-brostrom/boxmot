"""Optional research workers and MLflow render as isolated, bounded workloads."""

from __future__ import annotations

import shutil

import pytest
import yaml
from boxmot_platform.engine.config.research import ResearchConfig

from tests.ci.helm_contract import IMAGE, ROOT, by_name, check_workloads, pod_spec, render

pytestmark = pytest.mark.skipif(not shutil.which("helm"), reason="Helm is required for rendered research contracts.")
_FILES = (
    ROOT / "platform/deploy/helm/examples/camera-registry.yaml",
    ROOT / "platform/deploy/helm/examples/recordings.yaml",
)


def research_values(**updates):
    return {"research": {"enabled": True, "image": IMAGE, **updates}}


def test_research_and_mlflow_are_absent_by_default():
    objects = render()
    assert not any(item["metadata"]["name"].endswith(("-research", "-mlflow")) for item in objects)
    for item in objects:
        if item["kind"] == "ConfigMap" and "monitor.yaml" in item.get("data", {}):
            assert "research" not in yaml.safe_load(item["data"]["monitor.yaml"])
    check_workloads(objects)


def test_research_worker_has_separate_compute_and_explicit_schema_initialization():
    values = research_values(
        config={"inference_threads": 3, "max_trials": 2},
        resources={"requests": {"cpu": "2", "memory": "2Gi"}, "limits": {"cpu": "3", "memory": "4Gi"}},
        nodeSelector={"workload": "research"}, tolerations=[{"key": "research", "operator": "Exists"}],
    )
    objects = render(values, files=_FILES)
    check_workloads(objects)
    deployment = by_name(objects, "Deployment", "test-research")
    pod = pod_spec(deployment)
    assert deployment["spec"]["replicas"] == 1
    assert deployment["spec"]["strategy"] == {"type": "Recreate"}
    assert pod["automountServiceAccountToken"] is False
    assert pod["securityContext"]["runAsNonRoot"] is True
    assert pod["nodeSelector"] == {"workload": "research"}
    worker = pod["containers"][0]
    assert worker["command"][:3] == ["boxmot-platform", "research", "worker"]
    assert worker["resources"]["requests"]["cpu"] == "2"
    env = {entry["name"]: entry.get("value") for entry in worker["env"]}
    assert env["OMP_NUM_THREADS"] == env["MKL_NUM_THREADS"] == "3"
    assert env["OPENBLAS_NUM_THREADS"] == "1"
    assert env["BOXMOT_RESEARCH_IMAGE"] == IMAGE
    for probe in ("startupProbe", "readinessProbe", "livenessProbe"):
        assert worker[probe]["exec"]["command"][:3] == ["boxmot-platform", "research", "health"]
    init = pod["initContainers"][0]
    assert init["command"][:3] == ["boxmot-platform", "research", "init"]
    assert init["image"] == IMAGE
    assert {mount["name"] for mount in init["volumeMounts"]} == {"config"}
    volumes = {volume["name"]: volume for volume in pod["volumes"]}
    assert volumes["recordings"]["persistentVolumeClaim"]["claimName"] == "test-recordings"
    config = yaml.safe_load(by_name(objects, "ConfigMap", "test-monitor")["data"]["monitor.yaml"])
    validated = ResearchConfig(**config["research"])
    assert validated.enabled is True
    assert validated.max_trials == 2
    assert validated.mlflow_tracking_uri is None
    assert not any(item["metadata"]["name"] == "test-mlflow" for item in objects)


def test_external_mlflow_uses_secret_reference_only_on_worker():
    objects = render(research_values(mlflow={
        "trackingUri": "https://mlflow.internal:8443/tracking", "publicUrl": "https://mlflow.example.test",
        "tokenSecret": {"name": "mlflow-token", "key": "api-token"}, "timeoutSeconds": 3,
    }), files=_FILES)
    config = yaml.safe_load(by_name(objects, "ConfigMap", "test-monitor")["data"]["monitor.yaml"])["research"]
    assert config["mlflow_tracking_uri"] == "https://mlflow.internal:8443/tracking"
    assert config["mlflow_public_url"] == "https://mlflow.example.test"
    assert config["mlflow_token_env"] == "BOXMOT_MLFLOW_TOKEN"
    worker = pod_spec(by_name(objects, "Deployment", "test-research"))["containers"][0]
    token = next(entry for entry in worker["env"] if entry["name"] == "BOXMOT_MLFLOW_TOKEN")
    assert token["valueFrom"]["secretKeyRef"] == {"name": "mlflow-token", "key": "api-token"}
    monitor = pod_spec(by_name(objects, "Deployment", "test-monitor"))["containers"][0]
    assert "BOXMOT_MLFLOW_TOKEN" not in {entry["name"] for entry in monitor["env"]}
    assert not any(item["metadata"]["name"] == "test-mlflow" for item in objects)
    check_workloads(objects)


def test_bundled_mlflow_has_durable_storage_exact_hosts_and_network_boundary():
    objects = render({**research_values(mlflow={
        "server": {"enabled": True}, "publicUrl": "http://127.0.0.1:5001",
    }), "postgres": {"enabled": True}, "networkPolicy": {"enabled": True}}, files=_FILES)
    check_workloads(objects)
    deployment = by_name(objects, "Deployment", "test-mlflow")
    pod = pod_spec(deployment)
    server = pod["containers"][0]
    assert server["command"] == ["mlflow", "server"]
    args = server["args"]
    assert args[args.index("--backend-store-uri") + 1] == "sqlite:////mlflow/mlflow.db"
    assert args[args.index("--artifacts-destination") + 1] == "/mlflow/artifacts"
    hosts = set(args[args.index("--allowed-hosts") + 1].split(","))
    assert {"test-mlflow", "test-mlflow:5000", "test-mlflow.test-streams.svc:5000",
            "test-mlflow.test-streams.svc.cluster.local:5000", "localhost", "127.0.0.1:5001"} <= hosts
    assert "*" not in hosts and "test-mlflow:*" not in hosts
    for probe in ("startupProbe", "readinessProbe", "livenessProbe"):
        assert server[probe]["httpGet"]["httpHeaders"] == [{"name": "Host", "value": "localhost:5000"}]
        assert server[probe]["timeoutSeconds"] == 5
    assert server["resources"]["requests"]["memory"] == "512Mi"
    assert server["resources"]["limits"]["memory"] == "2Gi"
    assert by_name(objects, "Service", "test-mlflow")["spec"]["type"] == "ClusterIP"
    claim = by_name(objects, "PersistentVolumeClaim", "test-mlflow")
    assert claim["metadata"]["annotations"]["helm.sh/resource-policy"] == "keep"
    network = by_name(objects, "NetworkPolicy", "test-mlflow")["spec"]
    assert network["ingress"][0]["from"][0]["podSelector"]["matchLabels"]["app.kubernetes.io/component"] == "research"
    database = by_name(objects, "NetworkPolicy", "test-postgres")["spec"]
    assert "research" in database["ingress"][0]["from"][0]["podSelector"]["matchExpressions"][0]["values"]
    config = yaml.safe_load(by_name(objects, "ConfigMap", "test-monitor")["data"]["monitor.yaml"])["research"]
    assert config["mlflow_tracking_uri"] == "http://test-mlflow:5000"


def test_existing_recording_and_mlflow_claims_are_reused():
    objects = render({**research_values(mlflow={"server": {
        "enabled": True, "persistence": {"existingClaim": "retained-mlflow"},
    }}), "recordings": {"persistence": {"existingClaim": "retained-recordings"}}}, files=_FILES)
    worker = pod_spec(by_name(objects, "Deployment", "test-research"))
    server = pod_spec(by_name(objects, "Deployment", "test-mlflow"))
    assert next(item for item in worker["volumes"] if item["name"] == "recordings")[
        "persistentVolumeClaim"]["claimName"] == "retained-recordings"
    assert next(item for item in server["volumes"] if item["name"] == "mlflow")[
        "persistentVolumeClaim"]["claimName"] == "retained-mlflow"
    assert not any(item["kind"] == "PersistentVolumeClaim" and item["metadata"]["name"] in
                   {"test-recordings", "test-mlflow"} for item in objects)


@pytest.mark.parametrize("updates", [
    {"research": {"enabled": True, "image": ""}},
    {"migration": {"enabled": True}},
    {"recordings": {"enabled": False}},
    {"dashboard": {"enabled": False}},
    {"cameraRegistry": {"enabled": False}},
    {"research": {"config": {"max_jobs": 1, "max_pending_jobs": 2}}},
    {"research": {"config": {"allowed_experiments": ["../escape"]}}},
    {"research": {"config": {"allowed_experiments": ["_bad/experiment"]}}},
    {"research": {"config": {"device": "0,1"}}},
    {"research": {"mlflow": {"trackingUri": "file:///tmp/mlflow"}}},
    {"research": {"mlflow": {"trackingUri": "https://user:secret@example.com"}}},
    {"research": {"mlflow": {"trackingUri": "http://example.test:99999"}}},
    {"research": {"mlflow": {"trackingUri": "http://example.test:*"}}},
    {"research": {"mlflow": {"trackingUri": "http://example.test,evil.test"}}},
    {"research": {"mlflow": {"trackingUri": "http://example.test?token=secret"}}},
    {"research": {"mlflow": {"experimentName": " "}}},
    {"research": {"mlflow": {"publicUrl": "https://example.test"}}},
    {"research": {"mlflow": {"tokenSecret": {"name": "token"}}}},
    {"research": {"mlflow": {"server": {"enabled": True}, "trackingUri": "https://external.test"}}},
    {"research": {"mlflow": {"server": {"enabled": True, "persistence": {"accessModes": ["ReadOnlyMany"]}}}}},
    {"research": {"enabled": False, "mlflow": {"server": {"enabled": True}}}},
    {"research": {"mlflow": {"server": {"enabled": True}, "publicUrl": "https://example.test/mlflow"}}},
])
def test_invalid_research_deployment_is_rejected_by_helm(updates):
    values = research_values()
    if "research" in updates:
        values["research"].update(updates["research"])
    values.update({key: value for key, value in updates.items() if key != "research"})
    render(values, files=_FILES, valid=False)
