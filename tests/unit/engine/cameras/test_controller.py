"""Camera workload reconciliation without Kubernetes or model downloads."""

from __future__ import annotations

import copy
import json
from dataclasses import replace
from io import BytesIO
from urllib.error import HTTPError

import pytest
import yaml
from boxmot_platform.engine.cameras.controller import ControllerConfig, reconcile_camera, render_camera
from boxmot_platform.engine.cameras.detectors import CameraDetectorError
from boxmot_platform.engine.cameras.kubernetes import (
    KubernetesClient,
    KubernetesError,
    OwnershipConflict,
    apply_resource,
)

from boxmot.utils.config import ConfigurationError


@pytest.fixture
def config():
    """Use the controller's exact input format with a minimal administrator profile."""
    camera = "__BOXMOT_CAMERA_ID__"
    labels = {"boxmot.io/camera": camera}
    name = f"test-{camera}"
    manifests = [
        {
            "apiVersion": "v1",
            "kind": "ConfigMap",
            "metadata": {"name": name + "-config"},
            "data": {"stream.yaml": yaml.safe_dump({"camera_id": camera, "source_url_env": "BOXMOT_CAMERA_URL"})},
        },
        {
            "apiVersion": "v1",
            "kind": "PersistentVolumeClaim",
            "metadata": {"name": name + "-outputs"},
            "spec": {"resources": {"requests": {"storage": "1Gi"}}},
        },
        {
            "apiVersion": "v1",
            "kind": "Service",
            "metadata": {"name": name},
            "spec": {"selector": labels, "ports": [{"port": 8080}]},
        },
        {
            "apiVersion": "batch/v1",
            "kind": "CronJob",
            "metadata": {"name": name + "-out-gc"},
            "spec": {"suspend": False},
        },
        {
            "apiVersion": "apps/v1",
            "kind": "Deployment",
            "metadata": {"name": name},
            "spec": {
                "replicas": 1,
                "selector": {"matchLabels": labels},
                "template": {
                    "metadata": {"labels": labels},
                    "spec": {
                        "containers": [
                            {
                                "name": "camera",
                                "resources": {"requests": {"cpu": "1000m", "memory": "2048Mi"}, "limits": {"cpu": 2}},
                                "env": [
                                    {
                                        "name": "BOXMOT_CAMERA_URL",
                                        "valueFrom": {
                                            "secretKeyRef": {
                                                "name": "__BOXMOT_SOURCE_SECRET__",
                                                "key": "__BOXMOT_SOURCE_KEY__",
                                            }
                                        },
                                    }
                                ],
                            }
                        ]
                    },
                },
            },
        },
    ]
    return ControllerConfig(
        scope="site-a", namespace="boxmot", resource_prefix="test", manifest_template=yaml.safe_dump_all(manifests)
    )


@pytest.fixture
def camera():
    return {
        "id": "door",
        "source_secret": {"name": "source.door", "key": "url"},
        "enabled": True,
        "revision": 1,
        "name": "Door",
        "location": "Entrance",
    }


@pytest.fixture
def kalman_profile():
    """Use a complete, portable calibration without changing association defaults."""
    return {
        "tracker": "bytetrack",
        "kalman": {
            "type": "xywh", "variable_dt": True,
            "noise": {"time_unit": "seconds", "reference_dt_s": 1 / 30, "measurement_noise_scale": 1.5},
        },
        "calibration": {
            "tracker": "bytetrack", "backend": "python", "geometry": "aabb", "filter": "xywh",
            "state_dimensions": 8, "measurement_dimensions": 4, "variable_dt": True,
            "time_unit": "seconds", "reference_dt_s": 1 / 30, "dataset": "terrace", "split": "train",
        },
    }


def test_live_kalman_profile_mounts_selected_camera_and_preserves_association(config, camera, kalman_profile, tmp_path):
    from boxmot.trackers.common.config import load_tracker_config

    configured = replace(config, live_kalman_profiles={"door": kalman_profile})
    manifests = render_camera(configured, camera)
    stream_map = next(item for item in manifests if item["kind"] == "ConfigMap")
    stream = yaml.safe_load(stream_map["data"]["stream.yaml"])
    assert stream["tracking"] == {"tracker_config": "/etc/boxmot/kalman.yaml", "variable_dt": True}
    assert yaml.safe_load(stream_map["data"]["kalman.yaml"]) == kalman_profile
    path = tmp_path / "kalman.yaml"
    path.write_text(stream_map["data"]["kalman.yaml"])
    baseline = load_tracker_config("bytetrack")
    fitted = load_tracker_config("bytetrack", path)
    assert {key: value for key, value in fitted.items() if not key.startswith(("kalman.", "calibration."))} == {
        key: value for key, value in baseline.items() if not key.startswith(("kalman.", "calibration."))
    }
    assert fitted["kalman.type"] == "xywh"
    assert fitted["kalman.variable_dt"] is True
    other = {**camera, "id": "other"}
    assert render_camera(configured, other) == render_camera(config, other)
    recorded = {**camera, "source_type": "recording", "source_secret": None, "recording_id": "a" * 32}
    assert render_camera(replace(configured, recordings_claim="recordings"), recorded) == render_camera(
        replace(config, recordings_claim="recordings"), recorded
    )


def test_live_kalman_profile_content_changes_rollout_checksum(config, camera, kalman_profile):
    def checksum(profile):
        objects = render_camera(replace(config, live_kalman_profiles={"door": profile}), camera)
        deployment = next(item for item in objects if item["kind"] == "Deployment")
        return deployment["spec"]["template"]["metadata"]["annotations"]["checksum/config"]

    original = checksum(kalman_profile)
    changed = copy.deepcopy(kalman_profile)
    changed["kalman"]["noise"]["measurement_noise_scale"] = 2.0
    assert checksum(changed) != original
    assert checksum(kalman_profile) == original


def test_live_association_timing_changes_only_named_live_camera_and_rolls_worker(config, camera, kalman_profile):
    """Measured clock settings preserve tracking, appearance and other cameras."""
    templates = list(yaml.safe_load_all(config.manifest_template))
    stream_map = next(item for item in templates if item["kind"] == "ConfigMap")
    stream = yaml.safe_load(stream_map["data"]["stream.yaml"])
    association = {"enabled": True, "fps": 3, "include_embeddings": True, "embedding_model": "encoder-v1",
                   "time_offset_s": -0.1, "timing_uncertainty_s": 0.25}
    stream["association"] = association
    stream_map["data"]["stream.yaml"] = yaml.safe_dump(stream)
    config = replace(
        config, manifest_template=yaml.safe_dump_all(templates), live_kalman_profiles={"door": kalman_profile}
    )
    configured = replace(config, live_association_timing={"door": {"timing_uncertainty_s": 0.05}})
    original = render_camera(config, camera)
    generated = render_camera(configured, camera)
    data = next(item for item in generated if item["kind"] == "ConfigMap")["data"]
    updated = yaml.safe_load(data["stream.yaml"])
    assert updated["association"] == {**association, "timing_uncertainty_s": 0.05}
    original_data = next(item for item in original if item["kind"] == "ConfigMap")["data"]
    assert updated["tracking"] == yaml.safe_load(original_data["stream.yaml"])["tracking"]
    assert data["kalman.yaml"] == original_data["kalman.yaml"]
    checksums = [next(item for item in objects if item["kind"] == "Deployment")["spec"]["template"]["metadata"]
                 ["annotations"]["checksum/config"] for objects in (original, generated)]
    assert checksums[0] != checksums[1]
    other = {**camera, "id": "other"}
    assert render_camera(configured, other) == render_camera(config, other)
    recorded = {**camera, "source_type": "recording", "source_secret": None, "recording_id": "a" * 32}
    assert render_camera(replace(configured, recordings_claim="recordings"), recorded) == render_camera(
        replace(config, recordings_claim="recordings"), recorded
    )
    assert association["timing_uncertainty_s"] == 0.25


def test_live_association_timing_does_not_enable_publication(config, camera):
    """A timing measurement cannot opt a camera into cross-camera association."""
    from boxmot_platform.engine.config.association import AssociationPublisherConfig

    configured = replace(config, live_association_timing={"door": {"time_offset_s": -0.1}})
    generated = render_camera(configured, camera)
    data = next(item for item in generated if item["kind"] == "ConfigMap")["data"]
    association = yaml.safe_load(data["stream.yaml"])["association"]
    assert association == {"time_offset_s": -0.1}
    assert AssociationPublisherConfig(**association).enabled is False


@pytest.mark.parametrize("timing", [
    None, [], {}, {"enabled": True}, {"fps": 5}, {"time_offset_s": True},
    {"time_offset_s": float("nan")}, {"time_offset_s": float("inf")},
    {"time_offset_s": -3601}, {"time_offset_s": 3601}, {"time_offset_s": "0"},
    {"timing_uncertainty_s": -0.01}, {"timing_uncertainty_s": 61}, {"timing_uncertainty_s": False},
])
def test_live_association_timing_rejects_invalid_fields_and_values(config, timing):
    with pytest.raises(ConfigurationError):
        replace(config, live_association_timing={"door": timing})


@pytest.mark.parametrize("camera_id", ["", "../door", "x" * 21, 123])
def test_live_association_timing_rejects_invalid_camera_ids(config, camera_id):
    with pytest.raises(ConfigurationError, match="camera IDs"):
        replace(config, live_association_timing={camera_id: {"timing_uncertainty_s": 0.05}})


@pytest.mark.parametrize("timing", [None, [], {f"camera-{index}": {"time_offset_s": 0} for index in range(65)}])
def test_live_association_timing_requires_bounded_mapping(config, timing):
    with pytest.raises(ConfigurationError, match="at most 64"):
        replace(config, live_association_timing=timing)


@pytest.mark.parametrize("mutation", [
    {"match_thresh": 0.1},
    {"calibration": {}},
    {"kalman": {"type": "xywh", "variable_dt": False, "noise": {"time_unit": "frames"}}},
    {"kalman": {"type": "unknown", "variable_dt": True, "noise": {}}},
    {"kalman": {
        "type": "xywh", "variable_dt": True,
        "noise": {"time_unit": "seconds", "reference_dt_s": 1 / 30, "process_position_diagonal": [1, 1, 1]},
    }},
])
def test_live_kalman_profile_rejects_non_kalman_and_incompatible_settings(config, kalman_profile, mutation):
    with pytest.raises(ConfigurationError):
        replace(config, live_kalman_profiles={"door": {**kalman_profile, **mutation}})


@pytest.mark.parametrize("camera_id", ["", "../door", "x" * 21])
def test_live_kalman_profile_rejects_invalid_camera_ids(config, kalman_profile, camera_id):
    with pytest.raises(ConfigurationError, match="camera IDs"):
        replace(config, live_kalman_profiles={camera_id: kalman_profile})


@pytest.mark.parametrize("tracking", [
    {"tracker_config": "/existing.yaml"},
    {"tracker": "botsort"},
    {"tracker_backend": "cpp"},
    {"geometry": "obb"},
])
def test_live_kalman_profile_refuses_incompatible_camera_configuration(config, camera, kalman_profile, tracking):
    templates = list(yaml.safe_load_all(config.manifest_template))
    stream_map = next(item for item in templates if item["kind"] == "ConfigMap")
    stream = yaml.safe_load(stream_map["data"]["stream.yaml"])
    stream["tracking"] = tracking
    stream_map["data"]["stream.yaml"] = yaml.safe_dump(stream)
    configured = replace(
        config, manifest_template=yaml.safe_dump_all(templates), live_kalman_profiles={"door": kalman_profile},
    )
    with pytest.raises(ConfigurationError):
        render_camera(configured, camera)


class FakeKubernetes:
    """Model API defaulting, resource-version checks and asynchronous readiness."""

    def __init__(self):
        self.objects = {}
        self.writes = []
        self.pods = []

    def camera_pods(self):
        return copy.deepcopy(self.pods)

    def get(self, kind, name):
        return copy.deepcopy(self.objects.get((kind, name)))

    def create(self, manifest):
        key = (manifest["kind"], manifest["metadata"]["name"])
        assert key not in self.objects
        value = copy.deepcopy(manifest)
        value["metadata"].update(resourceVersion="1", generation=1)
        if manifest["kind"] == "Service":
            value["spec"].update(
                clusterIP="10.0.0.5", clusterIPs=["10.0.0.5"], ipFamilies=["IPv4"], ipFamilyPolicy="SingleStack"
            )
        self.objects[key] = value
        self.writes.append(("create", key))
        return copy.deepcopy(value)

    def replace(self, manifest):
        key = (manifest["kind"], manifest["metadata"]["name"])
        before = self.objects[key]
        assert manifest["metadata"]["resourceVersion"] == before["metadata"]["resourceVersion"]
        value = copy.deepcopy(manifest)
        value["metadata"].update(
            resourceVersion=str(int(before["metadata"]["resourceVersion"]) + 1),
            generation=before["metadata"]["generation"] + 1,
        )
        value["status"] = before.get("status", {})
        self.objects[key] = value
        self.writes.append(("replace", key))
        return copy.deepcopy(value)

    def converge(self, name="test-door"):
        value = self.objects[("Deployment", name)]
        replicas = value["spec"]["replicas"]
        value["status"] = {
            "observedGeneration": value["metadata"]["generation"],
            "replicas": replicas,
            "updatedReplicas": replicas,
            "availableReplicas": replicas,
        }


def test_registration_disabled_does_not_allocate_workloads(config, camera):
    client = FakeKubernetes()
    status = reconcile_camera(config, client, {**camera, "enabled": False})
    assert status["phase"] == "disabled" and client.writes == []


def test_recording_workers_mount_only_trusted_readonly_storage(config, camera):
    recorded = {**camera, "source_type": "recording", "source_secret": None, "recording_id": "a" * 32}
    with pytest.raises(ValueError, match="configured recording storage"):
        render_camera(config, recorded)
    config = replace(config, recordings_claim="platform-recordings")
    manifests = render_camera(config, recorded)
    profile = yaml.safe_load(next(item for item in manifests if item["kind"] == "ConfigMap")["data"]["stream.yaml"])
    assert profile["source_type"] == "recording" and profile["recording_id"] == "a" * 32
    assert profile["recordings_root"] == "/recordings"
    assert profile["association"] == profile["media"] == {"enabled": False}
    pod = next(item for item in manifests if item["kind"] == "Deployment")["spec"]["template"]["spec"]
    assert not any(item["name"] == "BOXMOT_CAMERA_URL" for item in pod["containers"][0]["env"])
    assert pod["volumes"] == [{"name": "recordings", "persistentVolumeClaim": {
        "claimName": "platform-recordings", "readOnly": True,
    }}]
    assert pod["containers"][0]["volumeMounts"] == [
        {"name": "recordings", "mountPath": "/recordings", "readOnly": True}
    ]
    # Enabling uploads never mounts recording data into unrelated live workers.
    assert render_camera(config, camera) == render_camera(replace(config, recordings_claim=""), camera)
    for recording_id in ("../data", "", None):
        with pytest.raises(ValueError):
            render_camera(config, {**recorded, "recording_id": recording_id})


def test_materialized_workers_mount_builds_without_exposing_dataset_sources(config, camera):
    """Only replay workers receive the canonical build subtree, always read-only."""
    configured = replace(
        config, recordings_claim="platform-recordings", materializations_claim="cached-builds",
        materializations_root="/materializations/builds",
    )
    recorded = {**camera, "source_type": "recording", "source_secret": None, "recording_id": "a" * 32}
    manifests = render_camera(configured, recorded)
    profile = yaml.safe_load(next(item for item in manifests if item["kind"] == "ConfigMap")["data"]["stream.yaml"])
    assert profile["materializations_root"] == "/materializations/builds"
    pod = next(item for item in manifests if item["kind"] == "Deployment")["spec"]["template"]["spec"]
    assert {"name": "materializations", "mountPath": "/materializations/builds", "subPath": "builds",
            "readOnly": True} in pod["containers"][0]["volumeMounts"]
    assert {"name": "materializations", "persistentVolumeClaim": {
        "claimName": "cached-builds", "readOnly": True,
    }} in pod["volumes"]
    assert render_camera(configured, camera) == render_camera(config, camera)


@pytest.mark.parametrize("override", [
    {"materializations_claim": "../secret"},
    {"materializations_claim": "cached-builds"},
    {"materializations_root": "/materializations/builds"},
    {"materializations_claim": "cached-builds", "materializations_root": "relative"},
    {"materializations_claim": "cached-builds", "materializations_root": "/builds/../secret"},
    {"materializations_claim": "cached-builds", "materializations_root": "/builds\x00"},
    {"materializations_claim": "cached-builds", "materializations_root": "/builds", "recordings_claim": ""},
])
def test_controller_rejects_incomplete_materialization_mounts(config, override):
    with pytest.raises(ConfigurationError):
        replace(config, **{"recordings_claim": "recordings", **override})


def test_capture_backend_changes_worker_config_and_restart_checksum(config, camera):
    """The saved camera choice overrides the administrator's shared profile."""
    templates = list(yaml.safe_load_all(config.manifest_template))
    stream = next(item for item in templates if item["kind"] == "ConfigMap")
    stream["data"]["stream.yaml"] = yaml.safe_dump(
        {"camera_id": "__BOXMOT_CAMERA_ID__", "capture_backend": "gstreamer"}
    )
    config = replace(config, manifest_template=yaml.safe_dump_all(templates))
    default = render_camera(config, camera)
    changed = render_camera(config, {**camera, "capture_backend": "gstreamer", "revision": 2})

    def profile(objects):
        return yaml.safe_load(next(item for item in objects if item["kind"] == "ConfigMap")["data"]["stream.yaml"])

    def checksum(objects):
        return next(item for item in objects if item["kind"] == "Deployment")["spec"]["template"]["metadata"][
            "annotations"
        ]["checksum/config"]

    assert profile(default)["capture_backend"] == "ffmpeg"
    assert profile(changed)["capture_backend"] == "gstreamer"
    assert checksum(default) != checksum(changed)
    client = FakeKubernetes()
    reconcile_camera(config, client, camera)
    client.converge()
    assert (
        reconcile_camera(config, client, {**camera, "capture_backend": "gstreamer", "revision": 2})["phase"]
        == "starting"
    )
    assert client.writes[-1] == ("replace", ("Deployment", "test-door"))
    for invalid in ("other", "GStreamer", None, [], True):
        with pytest.raises(ValueError, match="capture backend"):
            render_camera(config, {**camera, "capture_backend": invalid})


def test_detector_change_restarts_only_its_camera_and_default_restores_template(config, camera):
    """A compatible switch changes only this worker's config and pod checksum."""
    client = FakeKubernetes()
    other = {**camera, "id": "yard"}
    reconcile_camera(config, client, camera)
    reconcile_camera(config, client, other)
    client.converge()
    client.converge("test-yard")
    before = copy.deepcopy(client.objects)
    writes = len(client.writes)
    selected = {**camera, "detector": "yolo26n/default", "revision": 2}
    assert reconcile_camera(config, client, selected)["phase"] == "starting"
    assert client.writes[writes:] == [
        ("replace", ("ConfigMap", "test-door-config")),
        ("replace", ("Deployment", "test-door")),
    ]
    for key in before.keys() - {("ConfigMap", "test-door-config"), ("Deployment", "test-door")}:
        assert client.objects[key] == before[key]
    worker = client.objects[("Deployment", "test-door")]
    assert worker["spec"]["template"]["spec"] == before[("Deployment", "test-door")]["spec"]["template"]["spec"]
    profile = yaml.safe_load(client.objects[("ConfigMap", "test-door-config")]["data"]["stream.yaml"])
    assert profile["tracking"] == {
        "detector": "yolo26n/default", "conf": 0.25, "imgsz": [640, 640], "geometry": "aabb",
    }
    client.converge()
    assert reconcile_camera(config, client, selected)["phase"] == "ready"
    assert len(client.writes) == writes + 2
    reconcile_camera(config, client, {**selected, "detector": None, "revision": 3})
    restored = client.objects[("ConfigMap", "test-door-config")]
    assert restored["data"] == before[("ConfigMap", "test-door-config")]["data"]
    assert render_camera(config, {**camera, "detector": None}) == render_camera(config, camera)


@pytest.mark.parametrize("selection", ["yolo11l-mmot-obb/default", "yolox-x-visdrone/default", "unknown/default"])
def test_incompatible_detector_leaves_existing_camera_workload_untouched(config, camera, selection):
    client = FakeKubernetes()
    reconcile_camera(config, client, camera)
    client.converge()
    before = copy.deepcopy(client.objects)
    writes = list(client.writes)
    with pytest.raises(CameraDetectorError):
        reconcile_camera(config, client, {**camera, "detector": selection, "revision": 2})
    assert client.objects == before and client.writes == writes


def test_unknown_deployment_detector_blocks_override_before_contacting_cluster(config, camera):
    templates = list(yaml.safe_load_all(config.manifest_template))
    stream = next(item for item in templates if item["kind"] == "ConfigMap")
    profile = yaml.safe_load(stream["data"]["stream.yaml"])
    profile["tracking"] = {"experiment": None, "detector": "/private/custom.pt"}
    stream["data"]["stream.yaml"] = yaml.safe_dump(profile)
    config = replace(config, manifest_template=yaml.safe_dump_all(templates))

    class NoClusterAccess:
        def get(self, *args):
            raise AssertionError("Compatibility must be checked before accessing Kubernetes.")

    with pytest.raises(CameraDetectorError, match="Cannot verify"):
        reconcile_camera(config, NoClusterAccess(), {**camera, "detector": "yolo26n/default"})


def test_recording_detector_override_is_rejected_without_writes(config, camera):
    config = replace(config, recordings_claim="recorded-frames")
    recorded = {**camera, "source_type": "recording", "source_secret": None,
                "recording_id": "a" * 32, "detector": "yolo26n/default"}
    client = FakeKubernetes()
    with pytest.raises(CameraDetectorError, match="only for live cameras"):
        reconcile_camera(config, client, recorded)
    assert client.writes == []


def test_enable_restart_and_disable_converge_without_replacing_storage(config, camera):
    client = FakeKubernetes()
    assert reconcile_camera(config, client, camera)["phase"] == "starting"
    assert client.writes[-1] == ("create", ("Deployment", "test-door"))
    client.converge()
    assert reconcile_camera(config, client, camera)["phase"] == "ready"
    assert len(client.writes) == 5
    restarted = copy.deepcopy(camera)
    restarted.update(revision=2, source_secret={"name": "new-source", "key": "rtsp"})
    assert reconcile_camera(config, client, restarted)["phase"] == "starting"
    assert client.writes[-1] == ("replace", ("Deployment", "test-door"))
    client.converge()
    assert reconcile_camera(config, client, restarted)["phase"] == "ready"
    stopped = {**restarted, "enabled": False, "revision": 3}
    assert reconcile_camera(config, client, stopped)["phase"] == "stopping"
    client.converge()
    assert reconcile_camera(config, client, stopped)["phase"] == "disabled"
    assert client.objects[("Deployment", "test-door")]["spec"]["replicas"] == 0
    assert client.objects[("CronJob", "test-door-out-gc")]["spec"]["suspend"] is False
    assert [write for write in client.writes if write[1][0] == "PersistentVolumeClaim"] == [
        ("create", ("PersistentVolumeClaim", "test-door-outputs"))
    ]


def test_ownership_conflict_prevents_partial_creation(config, camera):
    client = FakeKubernetes()
    client.objects[("Service", "test-door")] = {"metadata": {"labels": {"app.kubernetes.io/managed-by": "Helm"}}}
    with pytest.raises(OwnershipConflict, match="different owner"):
        reconcile_camera(config, client, camera)
    assert client.writes == []


def test_drift_reconciliation_preserves_service_allocations_and_volume_size(config, camera):
    client = FakeKubernetes()
    reconcile_camera(config, client, camera)
    client.objects[("Deployment", "test-door")]["spec"]["replicas"] = 0
    client.objects[("Service", "test-door")]["spec"]["ports"] = [{"port": 8888}]
    client.objects[("PersistentVolumeClaim", "test-door-outputs")]["spec"]["resources"]["requests"]["storage"] = "4Gi"
    reconcile_camera(config, client, camera)
    assert client.objects[("Deployment", "test-door")]["spec"]["replicas"] == 1
    service = client.objects[("Service", "test-door")]["spec"]
    assert service["ports"] == [{"port": 8080}] and service["clusterIPs"] == ["10.0.0.5"]
    assert (
        client.objects[("PersistentVolumeClaim", "test-door-outputs")]["spec"]["resources"]["requests"]["storage"]
        == "4Gi"
    )


def test_api_quantity_canonicalization_does_not_cause_repeated_updates(config, camera):
    """Kubernetes returns equivalent CPU/memory quantities in canonical notation."""
    client = FakeKubernetes()
    reconcile_camera(config, client, camera)
    worker = client.objects[("Deployment", "test-door")]["spec"]["template"]["spec"]["containers"][0]
    worker["resources"] = {"requests": {"cpu": "1", "memory": "2Gi"}, "limits": {"cpu": "2"}}
    original_writes = list(client.writes)
    reconcile_camera(config, client, camera)
    assert client.writes == original_writes
    worker["resources"]["requests"]["cpu"] = "500m"
    reconcile_camera(config, client, camera)
    assert client.writes[-1] == ("replace", ("Deployment", "test-door"))


def test_scalar_substitution_never_interpolates_user_labels_or_partial_tokens(config, camera):
    original = render_camera(config, camera)
    camera["name"] = "\nkind: ClusterRole\n"
    camera["location"] = "__BOXMOT_CAMERA_ID__"
    camera["revision"] = 2
    manifests = render_camera(config, camera)
    assert manifests == original
    assert "ClusterRole" not in json.dumps(manifests)
    worker = next(obj for obj in manifests if obj["kind"] == "Deployment")
    secret = worker["spec"]["template"]["spec"]["containers"][0]["env"][0]["valueFrom"]["secretKeyRef"]
    assert secret == camera["source_secret"]
    with pytest.raises(ValueError):
        render_camera(config, {**camera, "id": "../../other"})
    with pytest.raises(ValueError):
        render_camera(config, {**camera, "source_secret": {"name": "x\nkind: Pod", "key": "url"}})


def test_deployment_selector_change_is_rejected(config, camera):
    client = FakeKubernetes()
    desired = next(obj for obj in render_camera(config, camera) if obj["kind"] == "Deployment")
    client.create(desired)
    client.objects[("Deployment", "test-door")]["spec"]["selector"] = {"matchLabels": {"other": "camera"}}
    with pytest.raises(OwnershipConflict, match="selector"):
        apply_resource(client, desired, scope=config.scope, camera_id=camera["id"])


def test_api_client_reads_rotating_token_and_sanitizes_errors(tmp_path):
    client = KubernetesClient.__new__(KubernetesClient)
    client.namespace = "boxmot"
    client.origin = "https://cluster.test"
    client.token_path = tmp_path / "token"
    client.token_path.write_text("first-private-token")
    requests = []

    class Opener:
        def open(self, request, timeout):
            requests.append(request)
            assert timeout == 10
            return BytesIO(b'{"kind":"Deployment"}')

    client.opener = Opener()
    assert client.get("Deployment", "door") == {"kind": "Deployment"}
    assert requests[0].full_url == "https://cluster.test/apis/apps/v1/namespaces/boxmot/deployments/door"
    assert requests[0].get_header("Authorization") == "Bearer first-private-token"
    client.token_path.write_text("rotated-private-token")
    client.get("Service", "door")
    assert requests[1].get_header("Authorization") == "Bearer rotated-private-token"

    class FailingOpener:
        def open(self, request, timeout):
            raise HTTPError(request.full_url, 403, "secret-source-url", {}, BytesIO(b"secret-source-url"))

    client.opener = FailingOpener()
    with pytest.raises(KubernetesError, match="HTTP 403") as error:
        client.get("Service", "door")
    assert "secret-source-url" not in str(error.value)
    with pytest.raises(ValueError):
        client.get("Secret", "source")
    with pytest.raises(ValueError):
        client.get("Deployment", "../door")


@pytest.mark.parametrize("detector", [None, "yolo11l-mmot-obb/default"])
def test_runtime_binds_scope_and_acquires_leadership_once_across_poll_cycles(config, camera, monkeypatch, detector):
    """Repeated polls neither accumulate advisory locks nor duplicate unchanged pods."""
    from boxmot_platform.engine.cameras import controller, store

    bound = []
    statuses = []
    clients = []
    client = FakeKubernetes()
    queries = []
    camera = {**camera, "detector": detector}

    class Stop:
        stopped = False
        waits = 0

        def is_set(self):
            return self.stopped

        def wait(self, seconds):
            self.waits += 1
            self.stopped = self.waits >= 2

    class Registry:
        def __init__(self, database_url_env, scope):
            assert scope == "site-a"
            self.closed = False
            clients.append(self)

        def bind(self, namespace, prefix):
            bound.append((namespace, prefix))

        def list(self):
            return [camera]

        def set_status(self, camera_id, revision, status):
            statuses.append(status)

        def close(self):
            self.closed = True

    class Connection:
        closed = False

        def execute(self, sql, params=()):
            queries.append(sql)
            return self

        def fetchone(self):
            return {"owned": True}

        def close(self):
            self.closed = True

    class Health:
        def __init__(self, *args):
            pass

        def close(self):
            pass

    connection = Connection()
    monkeypatch.setattr(store, "RegistryStore", Registry)
    monkeypatch.setattr(controller, "connect", lambda _: connection)
    monkeypatch.setattr(controller, "KubernetesClient", lambda _: client)
    monkeypatch.setattr(controller, "HealthServer", Health)
    controller.run_controller(config, Stop())
    assert bound == [("boxmot", "test")]
    assert sum("pg_try_advisory_lock" in query for query in queries) == 1
    assert len(statuses) == 2
    if detector is None:
        assert len(client.writes) == 5
    else:
        assert client.writes == []
        assert all(status["phase"] == "error" and status["code"] == "detector_incompatible" for status in statuses)
        assert all("different box geometry" in status["message"] for status in statuses)
    assert connection.closed and clients[0].closed


def test_processing_generation_replaces_recorded_worker_but_name_edits_do_not(config, camera):
    """Run again changes the pod template even when the previous worker is healthy."""
    config = replace(config, recordings_claim="recorded-frames")
    camera = {**camera, "source_type": "recording", "source_secret": None,
              "recording_id": "a" * 32, "processing_generation": 1}

    def pod(record):
        manifests = render_camera(config, record)
        return next(item for item in manifests if item["kind"] == "Deployment")["spec"]["template"]

    first = pod(camera)
    renamed = pod({**camera, "name": "Renamed recording", "revision": 2})
    rerun = pod({**camera, "processing_generation": 2, "revision": 3})
    assert renamed == first
    assert rerun != first
    assert rerun["metadata"]["annotations"]["boxmot.io/processing-generation"] == "2"
    for invalid in (-1, True, "1"):
        with pytest.raises(ValueError, match="generation"):
            pod({**camera, "processing_generation": invalid})
