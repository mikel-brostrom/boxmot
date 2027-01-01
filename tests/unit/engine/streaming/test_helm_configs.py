"""Rendered stream settings must pass the worker's authored config boundary."""

from pathlib import Path

import pytest
import yaml

from boxmot.utils.config import ConfigurationError
from tests.ci.helm_contract import check_stream_configs


@pytest.mark.parametrize(
    "override,match",
    [
        ({"capture_timeout_s": -1}, "capture_timeout_s"),
        ({"capture_backend": "other"}, "capture_backend"),
        ({"timestamp_source": "fps"}, "timestamp_source"),
        ({"tracking": {"show": True}}, "Unsupported streaming tracking options"),
        ({"typo_in_generated_config": True}, "Unknown stream configuration fields"),
        ({"attributes": {"model": "fake", "prompt": "test", "schema": {"type": "array"}}}, "object root"),
    ],
)
def test_render_contract_rejects_yaml_that_runtime_cannot_load(override, match):
    config = {"camera_id": "door", "attributes_host": "http://vllm:8000", **override}
    objects = [{"kind": "ConfigMap", "data": {"stream.yaml": yaml.safe_dump(config)}}]
    with pytest.raises(ConfigurationError, match=match):
        check_stream_configs(objects)


def test_static_camera_cpu_thread_defaults_and_independent_overrides():
    """Per-camera math-library settings preserve the other workers' CPU profile."""
    import shutil

    from tests.ci.helm_contract import by_name, pod_spec, render

    if not shutil.which("helm"):
        pytest.skip("Helm is required to validate camera CPU thread settings.")
    objects = render({"cameras": {"second": {
        "sourceSecret": {"name": "second-source", "key": "url"},
        "env": {"OMP_NUM_THREADS": "2", "MKL_NUM_THREADS": "2"},
    }}})
    expected = {"OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"}
    for camera, overrides in (("camera-01", {}), ("second", {"OMP_NUM_THREADS": "2", "MKL_NUM_THREADS": "2"})):
        worker = pod_spec(by_name(objects, "Deployment", f"test-{camera}"))["containers"][0]
        actual = {entry["name"]: entry["value"] for entry in worker["env"] if entry["name"] in expected}
        assert actual == {**expected, **overrides}


@pytest.mark.parametrize("overrides", [{}, {"OMP_NUM_THREADS": "2", "MKL_NUM_THREADS": "2"}])
def test_registered_camera_inherits_cpu_thread_profile(overrides):
    """The actual registry renderer retains shared defaults and authored tuning."""
    import shutil

    from boxmot_platform.engine.cameras.controller import ControllerConfig, render_camera

    from tests.ci.helm_contract import ROOT, by_name, pod_spec, render

    if not shutil.which("helm"):
        pytest.skip("Helm is required to validate registered camera CPU thread settings.")
    objects = render(
        {"cameraDefaults": {"env": overrides}},
        files=(ROOT / "platform/deploy/helm/examples/camera-registry.yaml",),
    )
    controller = ControllerConfig(**yaml.safe_load(
        by_name(objects, "ConfigMap", "test-camera-registry")["data"]["controller.yaml"]
    ))
    generated = render_camera(controller, {
        "id": "door", "source_secret": {"name": "door-source", "key": "url"},
        "enabled": True, "revision": 1,
    })
    worker = pod_spec(by_name(generated, "Deployment", "test-door"))["containers"][0]
    expected = {"OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", **overrides}
    actual = {entry["name"]: entry["value"] for entry in worker["env"] if entry["name"] in expected}
    assert actual == expected


def test_registry_compute_profiles_preserve_ownership_and_independent_budgets():
    """All three worker types retain identical storage and tracking ownership."""
    import shutil

    from boxmot_platform.engine.cameras.controller import ControllerConfig, render_camera

    from tests.ci.helm_contract import ROOT, by_name, check_workloads, pod_spec, render

    if not shutil.which("helm"):
        pytest.skip("Helm is required to validate registry compute profiles.")
    objects = render(
        {"cameraRegistry": {
            "maxConcurrentRecordings": 2,
            "computeProfiles": {
                "live": {"resources": {"limits": {"cpu": "3"}}, "env": {"OMP_NUM_THREADS": "2"}},
                "recording": {"resources": {"requests": {"cpu": "1"}, "limits": {"cpu": "2"}}},
                "materialized": {"resources": {"requests": {"cpu": "500m"}, "limits": {"cpu": "1"}}},
            },
        }},
        files=(
            ROOT / "platform/deploy/helm/examples/camera-registry.yaml",
            ROOT / "platform/deploy/helm/examples/recordings.yaml",
            ROOT / "platform/deploy/helm/examples/materializations.yaml",
        ),
    )
    config = ControllerConfig(**yaml.safe_load(
        by_name(objects, "ConfigMap", "test-camera-registry")["data"]["controller.yaml"]
    ))
    assert config.max_concurrent_recordings == 2
    identities = []
    for profile, requested, limit, threads in (
        ("live", "2", "3", "2"), ("recording", "1", "2", "1"), ("materialized", "500m", "1", "1"),
    ):
        camera = {"id": "door", "enabled": True, "revision": 1}
        if profile == "live":
            camera["source_secret"] = {"name": "door-source", "key": "url"}
        else:
            camera.update(source_type="recording", recording_id="a" * 32, source_secret=None)
        generated = render_camera(config, camera, materialized=profile == "materialized")
        check_workloads(generated)
        identities.append({(item["kind"], item["metadata"]["name"]) for item in generated})
        worker = pod_spec(by_name(generated, "Deployment", "test-door"))["containers"][0]
        assert worker["resources"] == {
            "requests": {"cpu": requested, "memory": "2Gi"},
            "limits": {"cpu": limit, "memory": "4Gi"},
        }
        env = {entry["name"]: entry.get("value") for entry in worker["env"]}
        assert env["OMP_NUM_THREADS"] == threads
        assert env["MKL_NUM_THREADS"] == env["OPENBLAS_NUM_THREADS"] == "1"
        stream = yaml.safe_load(by_name(generated, "ConfigMap", "test-door-config")["data"]["stream.yaml"])
        assert stream["tracking"] == {"tracker": "bytetrack", "device": "cpu"}
    assert identities[0] == identities[1] == identities[2]


@pytest.mark.parametrize("live_tracking", [{}, {"reid": "osnet-x0-25-msmt17"}])
def test_registry_live_tracking_preserves_recording_experiment_defaults(live_tracking):
    """Live appearance overrides must not leak into either recording template."""
    import shutil

    from boxmot_platform.engine.cameras.controller import ControllerConfig, render_camera
    from boxmot_platform.engine.config.streams import StreamConfig

    from tests.ci.helm_contract import ROOT, by_name, render

    if not shutil.which("helm"):
        pytest.skip("Helm is required to validate live tracking overrides.")
    objects = render(
        {"cameraRegistry": {"liveTracking": live_tracking}},
        files=tuple(ROOT / "platform/deploy/helm/examples" / name for name in (
            "camera-registry.yaml", "recordings.yaml", "materializations.yaml",
        )),
    )
    controller = ControllerConfig(**yaml.safe_load(
        by_name(objects, "ConfigMap", "test-camera-registry")["data"]["controller.yaml"]
    ))
    for profile in ("live", "recording", "materialized"):
        camera = {"id": "door", "enabled": False, "revision": 1}
        if profile == "live":
            camera["source_secret"] = {"name": "door-source", "key": "url"}
        else:
            camera.update(source_type="recording", recording_id="a" * 32, source_secret=None)
        generated = render_camera(controller, camera, materialized=profile == "materialized")
        check_stream_configs(generated)
        config = StreamConfig(**yaml.safe_load(
            by_name(generated, "ConfigMap", "test-door-config")["data"]["stream.yaml"]
        ))
        overrides = live_tracking if profile == "live" else {}
        assert config.tracking == {"tracker": "bytetrack", "device": "cpu", **overrides}
        args = config.tracking_args()
        assert args.experiment_id == "mot17-ablation-yolox-lmbn"
        assert args.detector == "yolox-x-mot17/ablation"
        assert args.imgsz == [800, 1440]
        if overrides:
            assert args.reid == "osnet-x0-25-msmt17"
        else:
            assert args.reid_profile == "lmbn-n-duke"
            assert Path(args.reid["artifact"]["path"]).name == "lmbn_n_duke.pt"


@pytest.mark.parametrize("live_tracking", [{"show": True}, {"conf": -1}, {"resources": {}}])
def test_registry_live_tracking_rejects_non_tracking_and_invalid_settings(live_tracking):
    """Live overrides use the same schema as existing authored tracking settings."""
    import shutil

    from tests.ci.helm_contract import render

    if not shutil.which("helm"):
        pytest.skip("Helm is required to validate live tracking overrides.")
    render({"cameraRegistry": {"liveTracking": live_tracking}}, valid=False)


def test_registry_live_kalman_profiles_mount_only_named_live_camera(tmp_path):
    import shutil

    from boxmot_platform.engine.cameras.controller import ControllerConfig, render_camera
    from boxmot_platform.engine.config.streams import StreamConfig

    from boxmot.engine.config.trackers import resolve_tracker_options
    from tests.ci.helm_contract import ROOT, by_name, render

    if not shutil.which("helm"):
        pytest.skip("Helm is required to validate live Kalman profiles.")
    profile = {
        "tracker": "bytetrack",
        "kalman": {"type": "xywh", "variable_dt": True, "noise": {"time_unit": "seconds", "reference_dt_s": 1 / 30}},
        "calibration": {
            "tracker": "bytetrack", "backend": "python", "geometry": "aabb", "filter": "xywh",
            "state_dimensions": 8, "measurement_dimensions": 4, "variable_dt": True,
            "time_unit": "seconds", "reference_dt_s": 1 / 30,
        },
    }
    objects = render(
        {"cameraRegistry": {"liveKalmanProfiles": {"door": profile}}},
        files=tuple(ROOT / "platform/deploy/helm/examples" / name for name in (
            "camera-registry.yaml", "recordings.yaml", "materializations.yaml",
        )),
    )
    controller = ControllerConfig(**yaml.safe_load(
        by_name(objects, "ConfigMap", "test-camera-registry")["data"]["controller.yaml"]
    ))
    for mode in ("live", "other", "recording", "materialized"):
        camera = {"id": "other" if mode == "other" else "door", "enabled": False, "revision": 1}
        if mode in {"live", "other"}:
            camera["source_secret"] = {"name": "source", "key": "url"}
        else:
            camera.update(source_type="recording", recording_id="a" * 32, source_secret=None)
        generated = render_camera(controller, camera, materialized=mode == "materialized")
        data = by_name(generated, "ConfigMap", f"test-{camera['id']}-config")["data"]
        stream = yaml.safe_load(data["stream.yaml"])
        if mode != "live":
            assert "kalman.yaml" not in data
            assert stream["tracking"] == {"tracker": "bytetrack", "device": "cpu"}
            continue
        assert stream["tracking"]["tracker_config"] == "/etc/boxmot/kalman.yaml"
        assert yaml.safe_load(data["kalman.yaml"]) == profile
        path = tmp_path / "kalman.yaml"
        path.write_text(data["kalman.yaml"])
        stream["tracking"]["tracker_config"] = str(path)
        args = StreamConfig(**stream).tracking_args()
        options = resolve_tracker_options(args, include_defaults=True, stamp_timing=True)
        assert options["kalman.type"] == "xywh"
        assert options["kalman.variable_dt"] is True
        assert options["kalman.noise.time_unit"] == "seconds"
        assert options["match_thresh"] == 0.9
        pod = by_name(generated, "Deployment", "test-door")["spec"]["template"]["spec"]
        assert next(volume for volume in pod["volumes"] if volume["name"] == "config")["configMap"] == {
            "name": "test-door-config",
        }


@pytest.mark.parametrize("profiles", [{"../door": {}}, {"door": {"match_thresh": 0.1}}, {"door": "profile.yaml"}])
def test_registry_live_kalman_profiles_reject_invalid_helm_settings(profiles):
    import shutil

    from tests.ci.helm_contract import render

    if not shutil.which("helm"):
        pytest.skip("Helm is required to validate live Kalman profiles.")
    render({"cameraRegistry": {"liveKalmanProfiles": profiles}}, valid=False)


def test_registry_live_association_timing_applies_only_to_named_live_camera():
    """Rendered administrator timing overrides leave other camera types intact."""
    import shutil

    from boxmot_platform.engine.cameras.controller import ControllerConfig, render_camera
    from boxmot_platform.engine.config.streams import StreamConfig

    from tests.ci.helm_contract import ROOT, by_name, render

    if not shutil.which("helm"):
        pytest.skip("Helm is required to validate live association timing.")
    timing = {"time_offset_s": -0.12, "timing_uncertainty_s": 0.05}
    objects = render(
        {"cameraRegistry": {"liveAssociationTiming": {"door": timing}}, "association": {"enabled": True}},
        files=tuple(ROOT / "platform/deploy/helm/examples" / name for name in (
            "camera-registry.yaml", "recordings.yaml", "materializations.yaml",
        )),
    )
    controller = ControllerConfig(**yaml.safe_load(
        by_name(objects, "ConfigMap", "test-camera-registry")["data"]["controller.yaml"]
    ))
    assert controller.live_association_timing == {"door": timing}
    for mode in ("live", "other", "recording", "materialized"):
        camera = {"id": "other" if mode == "other" else "door", "enabled": False, "revision": 1}
        if mode in {"live", "other"}:
            camera["source_secret"] = {"name": "source", "key": "url"}
        else:
            camera.update(source_type="recording", recording_id="a" * 32, source_secret=None)
        generated = render_camera(controller, camera, materialized=mode == "materialized")
        check_stream_configs(generated)
        stream = StreamConfig(**yaml.safe_load(
            by_name(generated, "ConfigMap", f"test-{camera['id']}-config")["data"]["stream.yaml"]
        ))
        assert stream.association.time_offset_s == (-0.12 if mode == "live" else 0)
        assert stream.association.timing_uncertainty_s == (0.05 if mode == "live" else 0.25)
        assert stream.association.enabled is (mode in {"live", "other"})


@pytest.mark.parametrize("timing", [
    {"../door": {"time_offset_s": 0}}, {"x" * 21: {"time_offset_s": 0}},
    {"door": {}}, {"door": {"enabled": True}}, {"door": {"time_offset_s": "0"}},
    {"door": {"time_offset_s": True}}, {"door": {"time_offset_s": -3601}},
    {"door": {"timing_uncertainty_s": -0.1}}, {"door": {"timing_uncertainty_s": 61}},
    {f"camera-{index}": {"time_offset_s": 0} for index in range(65)},
])
def test_registry_live_association_timing_rejects_invalid_helm_settings(timing):
    import shutil

    from tests.ci.helm_contract import render

    if not shutil.which("helm"):
        pytest.skip("Helm is required to validate live association timing.")
    render({"cameraRegistry": {"liveAssociationTiming": timing}}, valid=False)


def test_minikube_registry_profiles_reserve_live_cpu_and_bound_recording_cpu():
    """The local overlay reserves live capacity without changing static workers."""
    import shutil

    from tests.ci.helm_contract import ROOT, by_name, pod_spec, render

    if not shutil.which("helm"):
        pytest.skip("Helm is required to validate Minikube compute profiles.")
    files = (ROOT / "platform/deploy/helm/examples/minikube.yaml",)
    static = render(files=files)
    worker = pod_spec(by_name(static, "Deployment", "test-camera-01"))["containers"][0]
    assert worker["resources"]["requests"]["cpu"] == "1"
    assert worker["resources"]["limits"]["cpu"] == "2"
    registered = render(files=(*files, ROOT / "platform/deploy/helm/examples/camera-registry.yaml"))
    config = yaml.safe_load(by_name(registered, "ConfigMap", "test-camera-registry")["data"]["controller.yaml"])
    assert config["max_concurrent_recordings"] == 1
    for key, requested, limit, threads in (
        ("manifest_template", "2", "3", "2"),
        ("recording_manifest_template", "2", "2", "2"),
        ("materialized_manifest_template", "1", "1", "1"),
    ):
        manifests = [item for item in yaml.safe_load_all(config[key]) if item]
        worker = pod_spec(by_name(manifests, "Deployment", "test-__BOXMOT_CAMERA_ID__"))["containers"][0]
        assert worker["resources"] == {
            "requests": {"cpu": requested, "memory": "1Gi"},
            "limits": {"cpu": limit, "memory": "4Gi"},
        }
        env = {entry["name"]: entry.get("value") for entry in worker["env"]}
        assert env["OMP_NUM_THREADS"] == env["MKL_NUM_THREADS"] == threads
        assert env["OPENBLAS_NUM_THREADS"] == "1"


@pytest.mark.parametrize("override", [
    *({"maxConcurrentRecordings": value} for value in (0, 65, 1.5, True, "2")),
    {"computeProfiles": {"unknown": {}}},
    {"computeProfiles": {"live": {"config": {"tracking": {"device": "cuda"}}}}},
    {"computeProfiles": {"recording": {"sourceSecret": {"name": "secret", "key": "url"}}}},
    {"computeProfiles": {"materialized": {"resources": {"limits": {"cpu": -1}}}}},
    {"computeProfiles": {"recording": {"env": {"OMP_NUM_THREADS": 2}}}},
    {"computeProfiles": {"live": {"env": {"BOXMOT_CAMERA_URL": "forbidden"}}}},
])
def test_registry_compute_profiles_reject_unsafe_or_invalid_settings(override):
    """Compute budgets cannot inject pod configuration, credentials or runtime settings."""
    import shutil

    from tests.ci.helm_contract import ROOT, render

    if not shutil.which("helm"):
        pytest.skip("Helm is required to validate compute profile boundaries.")
    render({"cameraRegistry": override}, valid=False, files=(
        ROOT / "platform/deploy/helm/examples/camera-registry.yaml",
    ))


@pytest.mark.parametrize("profile", ["live", "recording", "materialized"])
def test_registry_compute_profiles_reject_duplicate_secret_environment(profile):
    """Profile overrides must obey the same env/secretEnv boundary as static cameras."""
    import shutil

    from tests.ci.helm_contract import ROOT, render

    if not shutil.which("helm"):
        pytest.skip("Helm is required to validate profile environment conflicts.")
    render({
        "cameraDefaults": {"secretEnv": {"MODEL_API_KEY": {"name": "model", "key": "token"}}},
        "cameraRegistry": {"computeProfiles": {profile: {"env": {"MODEL_API_KEY": "duplicate"}}}},
    }, valid=False, files=(ROOT / "platform/deploy/helm/examples/camera-registry.yaml",))


def test_monitor_chart_has_private_gateway_and_reachable_unready_cameras():
    """The viewer receives the database URL while camera credentials stay scoped."""
    import shutil

    from tests.ci.helm_contract import by_name, check_workloads, pod_spec, render

    if not shutil.which("helm"):
        pytest.skip("Helm is required to render the dashboard chart.")
    objects = render(
        {"dashboard": {"enabled": True}, "cameras": {"south": {"sourceSecret": {"name": "south", "key": "url"}}}}
    )
    check_workloads(objects)
    config = yaml.safe_load(by_name(objects, "ConfigMap", "test-monitor")["data"]["monitor.yaml"])
    assert "calibration" not in config
    assert "oidc" not in config
    assert config["cameras"] == {"camera-01": "http://test-camera-01:8080", "south": "http://test-south:8080"}
    assert by_name(objects, "Service", "test-monitor")["spec"]["type"] == "ClusterIP"
    assert by_name(objects, "Service", "test-south")["spec"]["publishNotReadyAddresses"] is True
    pod = pod_spec(by_name(objects, "Deployment", "test-monitor"))
    assert pod["containers"][0]["env"] == [
        {
            "name": "BOXMOT_ATTRIBUTES_DATABASE_URL",
            "valueFrom": {"secretKeyRef": {"name": "attributes-database", "key": "url"}},
        }
    ]
    stream = yaml.safe_load(by_name(objects, "ConfigMap", "test-south-config")["data"]["stream.yaml"])
    assert stream["preview"]["enabled"] and stream["preview"]["max_frames"] == 1800
    assert stream["capture_backend"] == "ffmpeg"
    assert stream["live"] == config["live"] == {"enabled": True, "fps": 5, "width": 640, "max_age_s": 2}
    render(
        {"dashboard": {"enabled": True}, "cameras": {"monitor": {"sourceSecret": {"name": "x", "key": "url"}}}},
        valid=False,
    )
    render({"dashboard": {"preview": {"fps": 100}}}, valid=False)


def test_recording_chart_shares_upload_storage_with_only_recorded_workers():
    """The monitor owns writes; recorded workers get a read-only mount and no URL Secret."""
    import shutil

    from boxmot_platform.engine.cameras.controller import ControllerConfig, render_camera

    from tests.ci.helm_contract import ROOT, by_name, pod_spec, render

    if not shutil.which("helm"):
        pytest.skip("Helm is required to render recording storage.")
    objects = render(files=(
        ROOT / "platform/deploy/helm/examples/camera-registry.yaml",
        ROOT / "platform/deploy/helm/examples/recordings.yaml",
    ))
    monitor = pod_spec(by_name(objects, "Deployment", "test-monitor"))
    assert {"name": "recordings", "mountPath": "/recordings"} in monitor["containers"][0]["volumeMounts"]
    assert monitor["securityContext"]["fsGroup"] == 10001
    pvc = by_name(objects, "PersistentVolumeClaim", "test-recordings")
    assert pvc["spec"]["accessModes"] == ["ReadWriteOnce"]
    assert pvc["metadata"]["annotations"]["helm.sh/resource-policy"] == "keep"
    config = ControllerConfig(**yaml.safe_load(
        by_name(objects, "ConfigMap", "test-camera-registry")["data"]["controller.yaml"]
    ))
    assert config.recordings_claim == "test-recordings"
    recorded = {
        "id": "mot17", "source_type": "recording", "recording_id": "a" * 32,
        "source_secret": None, "enabled": False,
    }
    resources = render_camera(config, recorded)
    worker = pod_spec(by_name(resources, "Deployment", "test-mot17"))
    assert {"name": "recordings", "mountPath": "/recordings", "readOnly": True} in (
        worker["containers"][0]["volumeMounts"]
    )
    assert not any(item["name"] == "BOXMOT_CAMERA_URL" for item in worker["containers"][0]["env"])
    render({"recordings": {"enabled": True}}, valid=False)


def test_materialization_chart_connects_existing_readonly_build_and_source_storage():
    """The monitor validates sources; workers receive only the published build subtree."""
    import shutil

    from boxmot_platform.engine.cameras.controller import ControllerConfig, render_camera

    from tests.ci.helm_contract import ROOT, by_name, pod_spec, render

    if not shutil.which("helm"):
        pytest.skip("Helm is required to render materialization storage.")
    files = (
        ROOT / "platform/deploy/helm/examples/camera-registry.yaml",
        ROOT / "platform/deploy/helm/examples/recordings.yaml",
    )
    defaults = render(files=files)
    config = yaml.safe_load(by_name(defaults, "ConfigMap", "test-monitor")["data"]["monitor.yaml"])
    assert "materializations_root" not in config["recordings"]
    assert not any(volume["name"] == "materializations" for volume in (
        pod_spec(by_name(defaults, "Deployment", "test-monitor"))["volumes"]
    ))
    objects = render(files=(*files, ROOT / "platform/deploy/helm/examples/materializations.yaml"))
    config = yaml.safe_load(by_name(objects, "ConfigMap", "test-monitor")["data"]["monitor.yaml"])
    assert config["recordings"]["materializations_root"] == "/materializations/builds"
    assert config["recordings"]["materialization_data_root"] == "/materializations/datasets"
    monitor = pod_spec(by_name(objects, "Deployment", "test-monitor"))
    assert {"name": "materializations", "mountPath": "/materializations", "readOnly": True} in (
        monitor["containers"][0]["volumeMounts"]
    )
    assert {"name": "materializations", "persistentVolumeClaim": {
        "claimName": "boxmot-materializations", "readOnly": True,
    }} in monitor["volumes"]
    assert not any(item["kind"] == "PersistentVolumeClaim" and item["metadata"]["name"] == (
        "boxmot-materializations"
    ) for item in objects)
    controller = ControllerConfig(**yaml.safe_load(
        by_name(objects, "ConfigMap", "test-camera-registry")["data"]["controller.yaml"]
    ))
    assert controller.materializations_claim == "boxmot-materializations"
    recorded = {"id": "cached", "source_type": "recording", "recording_id": "b" * 32,
                "source_secret": None, "enabled": False}
    resources = render_camera(controller, recorded)
    worker = pod_spec(by_name(resources, "Deployment", "test-cached"))
    assert {"name": "materializations", "mountPath": "/materializations/builds", "subPath": "builds",
            "readOnly": True} in worker["containers"][0]["volumeMounts"]


@pytest.mark.parametrize("override", [
    {"materializations": {"enabled": True}},
    {"recordings": {"enabled": False}, "materializations": {"enabled": True, "existingClaim": "builds"}},
    *({"materializations": {"enabled": True, "existingClaim": "builds", "mountPath": path}}
      for path in ("relative", "/", "/../builds", "/builds/..", "/builds/.", "/recordings", "/etc/boxmot")),
])
def test_materialization_chart_requires_safe_mounts_and_existing_storage(override):
    import shutil

    from tests.ci.helm_contract import ROOT, render

    if not shutil.which("helm"):
        pytest.skip("Helm is required to validate materialization storage.")
    render(override, valid=False, files=(
        ROOT / "platform/deploy/helm/examples/camera-registry.yaml",
        ROOT / "platform/deploy/helm/examples/recordings.yaml",
    ))


def test_recording_chart_preserves_defaults_and_renders_dataset_budgets():
    """Dataset quotas reach the monitor independently of the PVC request."""
    import shutil

    from boxmot_platform.engine.config.recordings import RecordingsConfig

    from tests.ci.helm_contract import ROOT, by_name, pod_spec, render

    if not shutil.which("helm"):
        pytest.skip("Helm is required to render recording storage.")
    files = (
        ROOT / "platform/deploy/helm/examples/camera-registry.yaml",
        ROOT / "platform/deploy/helm/examples/recordings.yaml",
    )
    defaults = render(files=files)
    config = yaml.safe_load(by_name(defaults, "ConfigMap", "test-monitor")["data"]["monitor.yaml"])
    assert RecordingsConfig(**config["recordings"]) == RecordingsConfig(enabled=True)
    changed = render(
        {"recordings": {
            "maxUploadBytes": 8 * 1024**3,
            "maxTotalBytes": 80 * 1024**3,
            "persistence": {"size": "100Gi"},
        }},
        files=files,
    )
    config = yaml.safe_load(by_name(changed, "ConfigMap", "test-monitor")["data"]["monitor.yaml"])
    assert config["recordings"]["max_upload_bytes"] == 8 * 1024**3
    assert config["recordings"]["max_total_bytes"] == 80 * 1024**3
    pvc = by_name(changed, "PersistentVolumeClaim", "test-recordings")
    assert pvc["spec"]["resources"]["requests"]["storage"] == "100Gi"
    default_deployment = by_name(defaults, "Deployment", "test-monitor")
    changed_deployment = by_name(changed, "Deployment", "test-monitor")
    default_checksum = default_deployment["spec"]["template"]["metadata"]["annotations"]["checksum/recordings"]
    changed_checksum = changed_deployment["spec"]["template"]["metadata"]["annotations"]["checksum/recordings"]
    assert default_checksum != changed_checksum
    assert pod_spec(default_deployment)["containers"][0]["volumeMounts"] == (
        pod_spec(changed_deployment)["containers"][0]["volumeMounts"]
    )


@pytest.mark.parametrize("budgets", [
    {"maxUploadBytes": 0},
    {"maxTotalBytes": 0},
    {"maxUploadBytes": 1.5},
    {"maxTotalBytes": "80Gi"},
    {"maxUploadBytes": 100 * 1024**3 + 1},
    {"maxTotalBytes": 1024**4 + 1},
    {"maxUploadBytes": 4 * 1024**3, "maxTotalBytes": 2 * 1024**3},
])
def test_recording_chart_rejects_invalid_dataset_budgets(budgets):
    """Reject quotas the runtime cannot honor before deploying the monitor."""
    import shutil

    from tests.ci.helm_contract import ROOT, render

    if not shutil.which("helm"):
        pytest.skip("Helm is required to validate recording storage.")
    render(
        {"recordings": budgets},
        files=(
            ROOT / "platform/deploy/helm/examples/camera-registry.yaml",
            ROOT / "platform/deploy/helm/examples/recordings.yaml",
        ),
        valid=False,
    )


def test_oidc_chart_scopes_secret_and_protects_static_and_registered_workers():
    """Opt-in login receives one Secret and isolates both kinds of camera pod."""
    import shutil

    from boxmot_platform.engine.cameras.controller import ControllerConfig, render_camera

    from tests.ci.helm_contract import ROOT, by_name, check_workloads, pod_spec, render

    if not shutil.which("helm"):
        pytest.skip("Helm is required to render optional OIDC configuration.")
    objects = render(files=(ROOT / "platform/deploy/helm/examples/oidc.yaml",))
    check_workloads(objects)
    config = yaml.safe_load(by_name(objects, "ConfigMap", "test-monitor")["data"]["monitor.yaml"])
    assert config["oidc"] == {
        "enabled": True,
        "issuer_url": "https://identity.example.com/realms/cameras",
        "client_id": "boxmot-platform",
        "public_url": "https://cameras.example.com",
        "client_secret_env": "BOXMOT_OIDC_CLIENT_SECRET",
        "session_ttl_s": 28800,
    }
    recipients = []
    for obj in objects:
        if obj["kind"] not in {"Deployment", "StatefulSet", "Job", "CronJob"}:
            continue
        for container in pod_spec(obj)["containers"]:
            for variable in container.get("env", []):
                if variable["name"] == "BOXMOT_OIDC_CLIENT_SECRET":
                    recipients.append(obj["metadata"]["name"])
                    assert variable == {
                        "name": "BOXMOT_OIDC_CLIENT_SECRET",
                        "valueFrom": {"secretKeyRef": {"name": "boxmot-oidc", "key": "client-secret"}},
                    }
    assert recipients == ["test-monitor"]
    policy = by_name(objects, "NetworkPolicy", "test-cameras")["spec"]
    assert policy["policyTypes"] == ["Ingress"]
    assert policy["ingress"] == [
        {
            "from": [
                {
                    "podSelector": {
                        "matchLabels": {
                            "app.kubernetes.io/name": "boxmot",
                            "app.kubernetes.io/instance": "test",
                            "app.kubernetes.io/component": "monitor",
                        }
                    }
                }
            ],
            "ports": [{"protocol": "TCP", "port": 8080}],
        }
    ]
    selector = policy["podSelector"]["matchLabels"]
    static_labels = by_name(objects, "Deployment", "test-camera-01")["spec"]["template"]["metadata"]["labels"]
    assert selector.items() <= static_labels.items()
    registered = render(
        {"cameraRegistry": {"enabled": True}, "cameras": {"camera-01": None}},
        files=(ROOT / "platform/deploy/helm/examples/oidc.yaml",),
    )
    controller = ControllerConfig(
        **yaml.safe_load(by_name(registered, "ConfigMap", "test-camera-registry")["data"]["controller.yaml"])
    )
    workers = render_camera(
        controller,
        {
            "id": "door",
            "source_secret": {"name": "door-source", "key": "url"},
            "enabled": True,
            "revision": 1,
        },
    )
    labels = by_name(workers, "Deployment", "test-door")["spec"]["template"]["metadata"]["labels"]
    assert selector.items() <= labels.items()


def test_oidc_chart_updates_rollout_and_explicit_trusted_camera_ingress():
    """Config and Secret rotations restart sessions; trusted metrics peers are explicit."""
    import shutil

    from tests.ci.helm_contract import ROOT, by_name, render

    if not shutil.which("helm"):
        pytest.skip("Helm is required to render optional OIDC configuration.")
    files = (ROOT / "platform/deploy/helm/examples/oidc.yaml",)
    original = render(files=files)
    trusted = {
        "from": [{"namespaceSelector": {"matchLabels": {"kubernetes.io/metadata.name": "monitoring"}}}],
        "ports": [{"protocol": "TCP", "port": 8080}],
    }
    changed = render(
        {
            "dashboard": {"oidc": {"sessionTtlSeconds": 600}},
            "secretRevision": "oidc-rotation-2",
            "networkPolicy": {"additionalCameraIngress": [trusted]},
        },
        files=files,
    )
    before = by_name(original, "Deployment", "test-monitor")["spec"]["template"]["metadata"]["annotations"]
    after = by_name(changed, "Deployment", "test-monitor")["spec"]["template"]["metadata"]["annotations"]
    assert before["checksum/oidc"] != after["checksum/oidc"]
    assert after["boxmot.io/secret-revision"] == "oidc-rotation-2"
    assert by_name(changed, "NetworkPolicy", "test-cameras")["spec"]["ingress"][1:] == [trusted]
    disabled = render({"dashboard": {"oidc": {"enabled": False}}}, files=files)
    assert not any(obj["kind"] == "NetworkPolicy" for obj in disabled)
    config = yaml.safe_load(by_name(disabled, "ConfigMap", "test-monitor")["data"]["monitor.yaml"])
    assert "oidc" not in config
    env = by_name(disabled, "Deployment", "test-monitor")["spec"]["template"]["spec"]["containers"][0]["env"]
    assert all(variable["name"] != "BOXMOT_OIDC_CLIENT_SECRET" for variable in env)


@pytest.mark.parametrize("host", ["localhost", "127.0.0.1", "[::1]"])
def test_oidc_chart_accepts_loopback_http_for_local_development(host):
    """The documented development exception survives Helm and runtime validation."""
    import shutil

    from tests.ci.helm_contract import ROOT, by_name, render

    if not shutil.which("helm"):
        pytest.skip("Helm is required to validate local OIDC configuration.")
    objects = render(
        {"dashboard": {"oidc": {"publicUrl": f"http://{host}:8090", "issuerUrl": f"http://{host}:8092/issuer"}}},
        files=(ROOT / "platform/deploy/helm/examples/oidc.yaml",),
    )
    config = yaml.safe_load(by_name(objects, "ConfigMap", "test-monitor")["data"]["monitor.yaml"])
    assert config["oidc"]["public_url"] == f"http://{host}:8090"


@pytest.mark.parametrize(
    "overrides",
    [
        {"enabled": False},
        {"oidc": {"issuerUrl": ""}},
        {"oidc": {"clientId": ""}},
        {"oidc": {"clientId": "  "}},
        {"oidc": {"clientId": "x" * 513}},
        {"oidc": {"publicUrl": ""}},
        {"oidc": {"clientSecret": {"name": ""}}},
        {"oidc": {"clientSecret": {"key": ""}}},
        {"oidc": {"clientSecret": "plaintext-secret"}},
        {"oidc": {"publicUrl": "http://cameras.example.com"}},
        {"oidc": {"publicUrl": "https://cameras.example.com/dashboard"}},
        {"oidc": {"issuerUrl": "http://identity.example.com/realms/cameras"}},
        {"oidc": {"sessionTtlSeconds": 59}},
        {"oidc": {"sessionTtlSeconds": 86401}},
    ],
)
def test_oidc_chart_rejects_incomplete_or_unsafe_configuration(overrides):
    """Enabling OIDC must never silently deploy an incomplete open dashboard."""
    import shutil

    from tests.ci.helm_contract import ROOT, render

    if not shutil.which("helm"):
        pytest.skip("Helm is required to validate optional OIDC configuration.")
    render(
        {"dashboard": overrides},
        files=(ROOT / "platform/deploy/helm/examples/oidc.yaml",),
        valid=False,
    )


def test_capture_backend_chart_supports_camera_overrides_and_registry_choices():
    """Saved choices override the shared profile without changing other cameras."""
    import shutil

    from boxmot_platform.engine.cameras.controller import ControllerConfig, render_camera

    from tests.ci.helm_contract import by_name, render

    if not shutil.which("helm"):
        pytest.skip("Helm is required to render capture backend configuration.")
    values = {
        "cameraDefaults": {"config": {"capture_backend": "gstreamer"}},
        "cameras": {
            "camera-01": {"config": {"capture_backend": "ffmpeg"}},
            "south": {"sourceSecret": {"name": "south", "key": "url"}},
        },
    }
    objects = render(values)
    north = yaml.safe_load(by_name(objects, "ConfigMap", "test-camera-01-config")["data"]["stream.yaml"])
    south = yaml.safe_load(by_name(objects, "ConfigMap", "test-south-config")["data"]["stream.yaml"])
    assert north["capture_backend"] == "ffmpeg" and south["capture_backend"] == "gstreamer"
    registered = render(
        {
            "cameraDefaults": values["cameraDefaults"],
            "cameras": {"camera-01": None},
            "cameraRegistry": {"enabled": True},
            "dashboard": {"enabled": True},
        }
    )
    config = ControllerConfig(
        **yaml.safe_load(by_name(registered, "ConfigMap", "test-camera-registry")["data"]["controller.yaml"])
    )
    for backend in ("ffmpeg", "gstreamer"):
        generated = render_camera(
            config,
            {
                "id": "door",
                "source_secret": {"name": "door-source", "key": "url"},
                "enabled": True,
                "revision": 1,
                "capture_backend": backend,
            },
        )
        check_stream_configs(generated)
        profile = yaml.safe_load(by_name(generated, "ConfigMap", "test-door-config")["data"]["stream.yaml"])
        assert profile["capture_backend"] == backend


def test_live_media_chart_is_private_authenticated_and_applies_to_registry_workers():
    """The relay exposes only UDP outside the cluster and never embeds credentials."""
    import shutil

    from tests.ci.helm_contract import by_name, check_workloads, pod_spec, render

    if not shutil.which("helm"):
        pytest.skip("Helm is required to render media configuration.")
    media = {
        "enabled": True,
        "tokenSecret": {"name": "media-access", "key": "relay-token"},
        "additionalHosts": ["192.0.2.10"],
        "service": {"type": "NodePort", "udpPort": 31889, "nodePort": 31889},
    }
    values = {
        "mediaRelay": media,
        "dashboard": {"enabled": True, "live": {"fps": 7}},
        "networkPolicy": {"enabled": True},
        "cameraDefaults": {
            "config": {"max_frame_age_s": 0.5, "rtsp_transport": "tcp", "decoder_buffering": "low_latency"}
        },
        "cameras": {"camera-01": {"config": {"live": {"width": 480}}}},
    }
    objects = render(values)
    check_workloads(objects)
    base = yaml.safe_load(by_name(objects, "ConfigMap", "test-media")["data"]["base.yaml"])
    assert base["paths"] == {} and base["authInternalUsers"] == []
    assert base["webrtcAdditionalHosts"] == media["additionalHosts"]
    assert base["webrtcLocalUDPAddress"] == ":31889" and not base["webrtcIPsFromInterfaces"]
    assert all(base[key] is False for key in ("hls", "rtmp", "srt", "moq", "playback"))
    assert base["pathDefaults"]["record"] is False
    relay = pod_spec(by_name(objects, "Deployment", "test-media"))
    assert relay["securityContext"]["runAsUser"] == 10001
    init = relay["initContainers"][0]
    assert init["command"] == [
        "python",
        "-m",
        "boxmot_platform.engine.streaming.media",
        "--config",
        "/etc/mediamtx/base.yaml",
        "--output",
        "/run/media/mediamtx.yml",
    ]
    assert init["env"] == [{"name": "BOXMOT_MEDIA_TOKEN", "valueFrom": {"secretKeyRef": media["tokenSecret"]}}]
    assert relay["volumes"][1]["emptyDir"]["medium"] == "Memory"
    assert by_name(objects, "Service", "test-media")["spec"]["type"] == "ClusterIP"
    udp = by_name(objects, "Service", "test-media-udp")["spec"]
    assert udp["type"] == "NodePort"
    assert udp["ports"] == [
        {"name": "webrtc", "port": 31889, "nodePort": 31889, "targetPort": "webrtc", "protocol": "UDP"}
    ]
    policy = by_name(objects, "NetworkPolicy", "test-media")["spec"]
    assert policy["policyTypes"] == ["Ingress"]
    assert policy["ingress"][0]["ports"] == [{"protocol": "TCP", "port": 9997}, {"protocol": "TCP", "port": 8554}]
    monitor = yaml.safe_load(by_name(objects, "ConfigMap", "test-monitor")["data"]["monitor.yaml"])
    assert monitor["media"] == {
        "enabled": True,
        "whep_url": "http://test-media:8889",
        "token_env": "BOXMOT_MEDIA_TOKEN",
    }
    stream = yaml.safe_load(by_name(objects, "ConfigMap", "test-camera-01-config")["data"]["stream.yaml"])
    assert stream["media"] == {
        "enabled": True,
        "api_url": "http://test-media:9997",
        "rtsp_url": "rtsp://test-media:8554",
        "token_env": "BOXMOT_MEDIA_TOKEN",
    }
    assert stream["live"] == {"enabled": True, "fps": 7, "width": 480, "max_age_s": 2}
    assert stream["max_frame_age_s"] == 0.5 and stream["decoder_buffering"] == "low_latency"
    recipients = set()
    for obj in objects:
        if obj["kind"] not in {"Deployment", "CronJob", "Job"}:
            continue
        for container in pod_spec(obj)["containers"]:
            for env in container.get("env", []):
                if env["name"] == "BOXMOT_MEDIA_TOKEN":
                    recipients.add(obj["metadata"]["name"])
                    assert env["valueFrom"]["secretKeyRef"] == media["tokenSecret"]
    assert recipients == {"test-camera-01", "test-monitor"}

    from boxmot_platform.engine.cameras.controller import ControllerConfig, render_camera

    registered = render(
        {
            **values,
            "cameras": {"camera-01": None},
            "cameraRegistry": {"enabled": True},
        }
    )
    controller = yaml.safe_load(by_name(registered, "ConfigMap", "test-camera-registry")["data"]["controller.yaml"])
    generated = render_camera(
        ControllerConfig(**controller),
        {"id": "door", "source_secret": {"name": "door-source", "key": "url"}, "enabled": True, "revision": 1},
    )
    generated_config = yaml.safe_load(by_name(generated, "ConfigMap", "test-door-config")["data"]["stream.yaml"])
    assert generated_config["media"] == stream["media"]
    generated_pod = pod_spec(by_name(generated, "Deployment", "test-door"))
    assert any(env["name"] == "BOXMOT_MEDIA_TOKEN" for env in generated_pod["containers"][0]["env"])


@pytest.mark.parametrize(
    "values",
    [
        {"mediaRelay": {"enabled": True}},
        {"mediaRelay": {"enabled": True, "tokenSecret": {"name": "media"}}},
        {"mediaRelay": {"additionalHosts": ["http://camera:8189"]}},
        {"mediaRelay": {"service": {"type": "NodePort", "udpPort": 8189, "nodePort": 31889}}},
        {"mediaRelay": {"service": {"nodePort": 31889}}},
        {"mediaRelay": {"image": "bluenviron/mediamtx:latest"}},
        {"cameraDefaults": {"env": {"BOXMOT_MEDIA_TOKEN": "must-use-reference"}}},
        {"dashboard": {"live": {"fps": 16}}},
        {"dashboard": {"live": {"width": 1921}}},
        {"dashboard": {"live": {"max_age_s": 0}}},
        {"cameraDefaults": {"config": {"max_frame_age_s": -1}}},
        {"cameraDefaults": {"config": {"rtsp_transport": "multicast"}}},
        {"cameraDefaults": {"config": {"decoder_buffering": "fast"}}},
        {"cameraDefaults": {"config": {"capture_backend": "other"}}},
        {"cameras": {"camera-01": {"config": {"capture_backend": "other"}}}},
        {"cameras": {"media": {"sourceSecret": {"name": "camera", "key": "url"}}}},
        {"cameras": {"media-udp": {"sourceSecret": {"name": "camera", "key": "url"}}}},
    ],
)
def test_live_media_chart_rejects_unusable_configuration(values):
    """Fail rendering before deploying invalid bounds, ports or embedded credentials."""
    import shutil

    from tests.ci.helm_contract import render

    if not shutil.which("helm"):
        pytest.skip("Helm is required to validate media configuration.")
    render(values, valid=False)


def test_calibration_chart_opens_workspace_and_restarts_for_policy_changes():
    """Calibration needs no operator credentials and tracks capture policy changes."""
    import shutil

    from tests.ci.helm_contract import by_name, check_workloads, pod_spec, render

    if not shutil.which("helm"):
        pytest.skip("Helm is required to render calibration policy.")
    calibration = {
        "enabled": True,
        "captureRetentionSeconds": 120,
        "captureMaxBytes": 1048576,
    }
    values = {"dashboard": {"enabled": True, "calibration": calibration}}
    objects = render(values)
    check_workloads(objects)
    config = yaml.safe_load(by_name(objects, "ConfigMap", "test-monitor")["data"]["monitor.yaml"])
    assert config["calibration"] == {
        "enabled": True,
        "capture_retention_seconds": 120,
        "capture_max_bytes": 1048576,
    }
    recipients = []
    for obj in objects:
        if obj["kind"] not in {"Deployment", "Job", "CronJob"}:
            continue
        for container in pod_spec(obj)["containers"]:
            for env in container.get("env", []):
                if env["name"] == "BOXMOT_CALIBRATION_TOKEN":
                    recipients.append(obj["metadata"]["name"])
    assert recipients == []
    original = by_name(objects, "Deployment", "test-monitor")["spec"]["template"]["metadata"]["annotations"]
    changed = render({"dashboard": {"enabled": True, "calibration": {**calibration, "captureMaxBytes": 2097152}}})
    changed_annotations = by_name(changed, "Deployment", "test-monitor")["spec"]["template"]["metadata"]["annotations"]
    assert original["checksum/calibration"] != changed_annotations["checksum/calibration"]


@pytest.mark.parametrize(
    "dashboard",
    [
        {"calibration": {"enabled": True}},
        {"enabled": True, "calibration": {"tokenSecret": {"name": "calibration", "key": "token"}}},
        {"enabled": True, "calibration": {"tokenSecret": {"key": ""}}},
        {"calibration": {"captureRetentionSeconds": 0}},
        {"calibration": {"captureMaxBytes": 0}},
        {"calibration": {"captureRetentionSeconds": 604801}},
        {"calibration": {"captureMaxBytes": 1073741825}},
    ],
)
def test_calibration_chart_rejects_removed_access_settings_or_invalid_retention(dashboard):
    """A calibration workspace needs its dashboard and finite capture budgets."""
    import shutil

    from tests.ci.helm_contract import render

    if not shutil.which("helm"):
        pytest.skip("Helm is required to render calibration policy.")
    render({"dashboard": dashboard}, valid=False)


def test_incident_chart_opens_workspace_and_preserves_camera_policy():
    """Incidents need no operator credentials; workers inherit bounded policies."""
    import shutil

    from boxmot_platform.engine.cameras.controller import ControllerConfig, render_camera

    from tests.ci.helm_contract import ROOT, by_name, pod_spec, render

    if not shutil.which("helm"):
        pytest.skip("Helm is required to render incident configuration.")
    profile = (ROOT / "platform/deploy/helm/examples/incidents.yaml",)
    objects = render(
        {"cameras": {"camera-01": {"config": {"incidents": {"max_events": 25}}}}},
        files=profile,
    )
    monitor = yaml.safe_load(by_name(objects, "ConfigMap", "test-monitor")["data"]["monitor.yaml"])
    assert monitor["incidents"] == {"enabled": True}
    stream = yaml.safe_load(by_name(objects, "ConfigMap", "test-camera-01-config")["data"]["stream.yaml"])
    policy = {
        "enabled": True,
        "max_gap_s": 2,
        "retention_seconds": 604800,
        "max_events": 25,
        "max_bytes": 134217728,
        "width": 1280,
    }
    assert stream["incidents"] == policy
    assert stream["preview"]["enabled"] is True
    recipients = []
    for obj in objects:
        if obj["kind"] not in {"Deployment", "Job", "CronJob"}:
            continue
        for container in pod_spec(obj)["containers"]:
            for env in container.get("env", []):
                if env["name"] == "BOXMOT_INCIDENTS_TOKEN":
                    recipients.append(obj["metadata"]["name"])
    assert recipients == []
    annotations = by_name(objects, "Deployment", "test-monitor")["spec"]["template"]["metadata"]["annotations"]
    changed = render(
        {"dashboard": {"incidents": {"enabled": False}}},
        files=profile,
    )
    changed_annotations = by_name(changed, "Deployment", "test-monitor")["spec"]["template"]["metadata"]["annotations"]
    assert annotations["checksum/incidents"] != changed_annotations["checksum/incidents"]

    registered = render(
        {
            "cameraRegistry": {"enabled": True},
            "cameras": {"camera-01": None},
        },
        files=profile,
    )
    controller = yaml.safe_load(by_name(registered, "ConfigMap", "test-camera-registry")["data"]["controller.yaml"])
    generated = render_camera(
        ControllerConfig(**controller),
        {"id": "door", "source_secret": {"name": "door-source", "key": "url"}, "enabled": True, "revision": 1},
    )
    dynamic = yaml.safe_load(by_name(generated, "ConfigMap", "test-door-config")["data"]["stream.yaml"])
    assert dynamic["incidents"] == {**policy, "max_events": 1000}


@pytest.mark.parametrize(
    "values",
    [
        {"dashboard": {"incidents": {"enabled": True}}},
        {"dashboard": {"incidents": {"tokenSecret": {"name": "incidents", "key": "token"}}}},
        {"dashboard": {"incidents": {"tokenSecret": {"key": ""}}}},
        *[
            {"cameraDefaults": {"config": {"incidents": {field: value}}}}
            for field, value in [
                ("max_gap_s", 0),
                ("max_gap_s", 61),
                ("retention_seconds", 0),
                ("retention_seconds", 604801),
                ("max_events", 0),
                ("max_events", 100001),
                ("max_bytes", 0),
                ("max_bytes", 1073741825),
                ("width", 63),
                ("width", 1921),
            ]
        ],
    ],
)
def test_incident_chart_rejects_removed_access_settings_and_unbounded_policy(values):
    """The chart rejects removed access settings and oversized camera budgets."""
    import shutil

    from tests.ci.helm_contract import render

    if not shutil.which("helm"):
        pytest.skip("Helm is required to render incident configuration.")
    render(values, valid=False)


def test_retention_policy_reaches_workers_and_both_maintenance_commands():
    """Separate image/file/history budgets must survive Helm rendering."""
    import shutil
    from pathlib import Path

    from tests.ci.helm_contract import by_name, check_stream_configs, pod_spec, render

    if not shutil.which("helm"):
        pytest.skip("Helm is required to render retention policy.")
    values = yaml.safe_load(Path("platform/deploy/helm/examples/retention.yaml").read_text())
    values["cameras"] = {
        "south": {
            "sourceSecret": {"name": "south", "key": "url"},
            "config": {"max_output_bytes": 1048576, "preview": {"crop_retention_seconds": 120}},
        }
    }
    objects = render(values)
    check_stream_configs(objects)
    config = yaml.safe_load(by_name(objects, "ConfigMap", "test-south-config")["data"]["stream.yaml"])
    assert config["max_output_bytes"] == 1048576
    assert config["preview"]["crop_retention_seconds"] == 120
    assert config["preview"]["crop_max_bytes"] == 134217728
    database = pod_spec(by_name(objects, "CronJob", "test-db-gc"))["containers"][0]["command"]
    outputs = pod_spec(by_name(objects, "CronJob", "test-south-out-gc"))["containers"][0]["command"]
    assert database[database.index("--max-history-bytes") + 1] == "67108864"
    assert outputs[outputs.index("--max-output-bytes") + 1] == "1048576"
    render({"maintenance": {"maxHistoryBytes": 0}}, valid=False)
    render({"dashboard": {"preview": {"crop_retention_seconds": 0}}}, valid=False)
    render({"cameraDefaults": {"config": {"max_output_bytes": 0}}}, valid=False)


def test_association_chart_keeps_publishers_independent_of_preview_and_scopes_secrets():
    """Global identity service and compact camera queues share only the database."""
    import shutil

    from tests.ci.helm_contract import by_name, check_workloads, pod_spec, render

    if not shutil.which("helm"):
        pytest.skip("Helm is required to render association configuration.")
    objects = render(
        {
            "association": {"enabled": True, "publisher": {"fps": 7}},
            "cameras": {
                "south": {
                    "sourceSecret": {"name": "south-source", "key": "url"},
                    "config": {"association": {"time_offset_s": -0.12, "timing_uncertainty_s": 0.05}},
                },
                "private": {
                    "sourceSecret": {"name": "private-source", "key": "url"},
                    "config": {"association": {"enabled": False}},
                },
            },
        }
    )
    check_workloads(objects)
    worker = by_name(objects, "Deployment", "test-association")
    assert worker["spec"]["replicas"] == 1
    container = pod_spec(worker)["containers"][0]
    assert container["command"] == [
        "boxmot-platform",
        "associate",
        "--config",
        "/etc/boxmot/association.yaml",
    ]
    config_mount = next(mount for mount in container["volumeMounts"] if mount["name"] == "config")
    assert Path(container["command"][-1]).parent.as_posix() == config_mount["mountPath"]
    assert container["env"] == [
        {
            "name": "BOXMOT_ATTRIBUTES_DATABASE_URL",
            "valueFrom": {"secretKeyRef": {"name": "attributes-database", "key": "url"}},
        }
    ]
    assert not any(obj["metadata"]["name"] == "test-monitor" for obj in objects)
    south = yaml.safe_load(by_name(objects, "ConfigMap", "test-south-config")["data"]["stream.yaml"])
    assert "preview" not in south
    assert south["association"]["enabled"]
    assert south["association"]["fps"] == 7
    assert south["association"]["time_offset_s"] == -0.12
    assert south["association"]["timing_uncertainty_s"] == 0.05
    assert south["association"]["max_queue_bytes"] == 16777216
    private = yaml.safe_load(by_name(objects, "ConfigMap", "test-private-config")["data"]["stream.yaml"])
    assert not private["association"]["enabled"]
    config = yaml.safe_load(by_name(objects, "ConfigMap", "test-association")["data"]["association.yaml"])
    assert config["database_url_env"] == "BOXMOT_ATTRIBUTES_DATABASE_URL"
    assert config["health_port"] == 8080
    assert config["max_assignment_bytes"] == 67108864
    changed = render({"association": {"enabled": True, "config": {"max_lag_s": 6}}})
    assert (
        worker["spec"]["template"]["metadata"]["annotations"]["checksum/config"]
        != by_name(changed, "Deployment", "test-association")["spec"]["template"]["metadata"]["annotations"][
            "checksum/config"
        ]
    )


@pytest.mark.parametrize(
    "values",
    [
        {"association": {"replicas": 2}},
        {"association": {"publisher": {"fps": 61}}},
        {"association": {"publisher": {"max_queue_bytes": 0}}},
        {"association": {"publisher": {"timing_uncertainty_s": -1}}},
        {"association": {"enabled": True, "publisher": {"include_embeddings": True}}},
        {
            "association": {
                "enabled": True,
                "publisher": {"include_embeddings": True, "embedding_model": "invalid encoder"},
            }
        },
        {
            "association": {"enabled": True, "publisher": {"include_embeddings": True, "embedding_model": "osnet-v1"}},
            "cameraDefaults": {"config": {"tracking": {"reid": ""}}},
        },
        {"association": {"config": {"max_assignment_bytes": 0}}},
        {"association": {"config": {"reorder_delay_s": 5, "max_lag_s": 5}}},
        {"association": {"config": {"algorithm": {"unexpected_gate": 1}}}},
        {"association": {"config": {"algorithm": {"local_ttl_s": 0.5}}}},
        {"cameras": {"association": {"sourceSecret": {"name": "source", "key": "url"}}}},
        {
            "association": {"enabled": True},
            "cameraDefaults": {"suspend": True},
            "maintenance": {"suspend": True},
            "migration": {"enabled": True},
        },
    ],
)
def test_association_chart_rejects_unbounded_or_conflicting_settings(values):
    """Deployment accepts only bounded queue policies and an isolated migration."""
    import shutil

    from tests.ci.helm_contract import render

    if not shutil.which("helm"):
        pytest.skip("Helm is required to render association configuration.")
    render(values, valid=False)


def test_registry_chart_renders_trusted_camera_profile_and_scoped_controller():
    """The UI has no Kubernetes token; only the narrow controller can reconcile."""
    import shutil

    from boxmot_platform.engine.cameras.controller import ControllerConfig, render_camera

    from tests.ci.helm_contract import by_name, check_workloads, pod_spec, render

    if not shutil.which("helm"):
        pytest.skip("Helm is required to render the registry controller.")
    values = {
        "cameraRegistry": {"enabled": True},
        "dashboard": {"enabled": True},
        "cameras": {"camera-01": None},
        "networkPolicy": {"enabled": True},
        "postgres": {"enabled": True},
    }
    objects = render(values)
    check_workloads(objects)
    monitor = yaml.safe_load(by_name(objects, "ConfigMap", "test-monitor")["data"]["monitor.yaml"])
    assert monitor["cameras"] == {}
    assert monitor["registry"] == {
        "enabled": True,
        "scope": "test",
        "resource_prefix": "test",
    }
    config = ControllerConfig(
        **yaml.safe_load(by_name(objects, "ConfigMap", "test-camera-registry")["data"]["controller.yaml"])
    )
    camera = {"id": "door", "source_secret": {"name": "door-source", "key": "rtsp"}, "enabled": True, "revision": 3}
    generated = render_camera(config, camera)
    check_workloads(generated)
    assert not any(obj["kind"] == "Deployment" and obj["metadata"]["name"] == "test-camera-01" for obj in objects)
    workload = by_name(generated, "Deployment", "test-door")
    source = next(env for env in pod_spec(workload)["containers"][0]["env"] if env["name"] == "BOXMOT_CAMERA_URL")
    assert source["valueFrom"]["secretKeyRef"] == {"name": "door-source", "key": "rtsp"}
    stream = yaml.safe_load(by_name(generated, "ConfigMap", "test-door-config")["data"]["stream.yaml"])
    assert stream["camera_id"] == "door" and stream["preview"]["enabled"]
    assert by_name(generated, "CronJob", "test-door-out-gc")["spec"]["suspend"] is False
    assert by_name(generated, "Service", "test-door")["spec"]["publishNotReadyAddresses"] is True
    role = by_name(objects, "Role", "test-camera-registry")
    assert {resource for rule in role["rules"] for resource in rule["resources"]} == {
        "configmaps",
        "services",
        "persistentvolumeclaims",
        "deployments",
        "cronjobs",
        "pods",
    }
    assert all(
        rule["verbs"] == (["get", "list"] if rule["resources"] == ["pods"] else ["get", "create", "update"])
        for rule in role["rules"]
    )
    recipients = [
        obj["metadata"]["name"]
        for obj in objects
        if obj["kind"] == "Deployment"
        for container in pod_spec(obj)["containers"]
        for env in container.get("env", [])
        if env["name"] == "BOXMOT_CAMERA_REGISTRY_TOKEN"
    ]
    assert recipients == []
    assert pod_spec(by_name(objects, "Deployment", "test-camera-registry"))["automountServiceAccountToken"] is True
    assert pod_spec(by_name(objects, "Deployment", "test-monitor"))["automountServiceAccountToken"] is False


@pytest.mark.parametrize(
    "override",
    [
        {"cameras": {"camera-01": {"sourceSecret": {"name": "old-camera", "key": "url"}}}},
        {"dashboard": {"enabled": False}},
        {"cameraRegistry": {"enabled": True, "tokenSecret": {"name": "registry", "key": "token"}}},
        {"cameraDefaults": {"suspend": True}},
        {"cameraDefaults": {"serviceAccount": {"create": True}}},
        {"cameraDefaults": {"outputs": {"existingClaim": "shared"}}},
        {"cameraDefaults": {"config": {"attributes": "person-appearance-ollama"}}},
        {
            "cameraDefaults": {
                "env": {"MODEL_TOKEN": "plain"},
                "secretEnv": {"MODEL_TOKEN": {"name": "token", "key": "key"}},
            }
        },
        {"fullnameOverride": "a" * 25},
        {"migration": {"enabled": True}},
    ],
)
def test_registry_rejects_competing_owners_and_unsafe_profiles(override):
    """Registration cannot silently adopt Helm cameras or bypass worker constraints."""
    import shutil

    from tests.ci.helm_contract import render

    if not shutil.which("helm"):
        pytest.skip("Helm is required to validate registry ownership.")
    values = {
        "cameraRegistry": {"enabled": True},
        "dashboard": {"enabled": True},
        "cameras": {"camera-01": None},
    }
    render({**values, **override}, valid=False)


def test_registry_can_be_suspended_for_explicit_database_maintenance():
    """Suspending the controller preserves registry resource ownership configuration."""
    import shutil

    from tests.ci.helm_contract import by_name, render

    if not shutil.which("helm"):
        pytest.skip("Helm is required to validate registry maintenance.")
    objects = render(
        {
            "cameraRegistry": {"enabled": True, "suspend": True},
            "cameras": {"camera-01": None},
            "dashboard": {"enabled": False},
            "maintenance": {"suspend": True},
            "migration": {"enabled": True},
        }
    )
    assert by_name(objects, "Deployment", "test-camera-registry")["spec"]["replicas"] == 0
    assert any(obj["kind"] == "Job" for obj in objects)


def _experiment_camera_config(objects, *, registered=False):
    """Load a rendered static worker or materialize the registry's worker template."""
    from boxmot_platform.engine.cameras.controller import ControllerConfig, render_camera
    from boxmot_platform.engine.config.streams import StreamConfig

    from tests.ci.helm_contract import by_name

    camera = "camera-01"
    if registered:
        controller = ControllerConfig(
            **yaml.safe_load(by_name(objects, "ConfigMap", "test-camera-registry")["data"]["controller.yaml"])
        )
        camera = "registered"
        objects = render_camera(
            controller,
            {
                "id": camera,
                "source_secret": {"name": "registered-source", "key": "url"},
                "enabled": False,
                "revision": 1,
            },
        )
    profile = yaml.safe_load(by_name(objects, "ConfigMap", f"test-{camera}-config")["data"]["stream.yaml"])
    return StreamConfig(**profile)


@pytest.mark.parametrize("registered", [False, True])
def test_experiment_chart_defaults_reach_static_and_registered_workers(registered):
    """Chart defaults must not mask authored model and preprocessing settings."""
    import shutil

    from tests.ci.helm_contract import ROOT, render

    if not shutil.which("helm"):
        pytest.skip("Helm is required to validate tracking experiment defaults.")
    files = (ROOT / "platform/deploy/helm/examples/camera-registry.yaml",) if registered else ()
    config = _experiment_camera_config(render(files=files), registered=registered)
    assert not {"detector", "reid", "imgsz", "conf", "classes"}.intersection(config.tracking)

    args = config.tracking_args()

    assert args.experiment_id == "mot17-ablation-yolox-lmbn"
    assert args.detector == "yolox-x-mot17/ablation"
    assert args.reid_profile == "lmbn-n-duke"
    assert args.imgsz == [800, 1440]
    assert args.conf == 0.01


def test_experiment_chart_allows_a_shared_profile_and_camera_specific_tracker():
    """A per-camera experiment and tracker override must not mutate the shared profile."""
    import shutil

    from boxmot_platform.engine.config.streams import StreamConfig

    from tests.ci.helm_contract import by_name, render

    if not shutil.which("helm"):
        pytest.skip("Helm is required to validate tracking experiment overrides.")
    objects = render(
        {
            "cameraDefaults": {"config": {"tracking": {"experiment": "mot17/test-yolox-lmbn"}}},
            "cameras": {
                "south": {
                    "sourceSecret": {"name": "south", "key": "url"},
                    "config": {"tracking": {"experiment": "mot17/ablation-yolox-osnet", "tracker": "botsort"}},
                }
            },
        }
    )
    shared = _experiment_camera_config(objects).tracking_args()
    south = StreamConfig(
        **yaml.safe_load(by_name(objects, "ConfigMap", "test-south-config")["data"]["stream.yaml"])
    ).tracking_args()

    assert shared.detector == "yolox-x-mot17/test"
    assert shared.reid_profile == "lmbn-n-duke"
    assert shared.tracker == "bytetrack"
    assert south.detector == "yolox-x-mot17.yaml/ablation"
    assert south.reid_profile == "osnet-x0-25-msmt17"
    assert south.tracker == "botsort"


@pytest.mark.parametrize("registered", [False, True])
def test_experiment_chart_null_opt_out_survives_layered_values(tmp_path, registered):
    """Null must remain an explicit opt-out after Helm merges deployment overlays."""
    import shutil

    from tests.ci.helm_contract import ROOT, render

    if not shutil.which("helm"):
        pytest.skip("Helm is required to validate tracking experiment opt-out.")
    base = tmp_path / "experiment.yaml"
    base.write_text(
        yaml.safe_dump(
            {
                "cameraDefaults": {"config": {"tracking": {"experiment": "mot17/test-yolox-lmbn"}}},
            }
        ),
        encoding="utf-8",
    )
    files = (base,)
    if registered:
        files += (ROOT / "platform/deploy/helm/examples/camera-registry.yaml",)
    objects = render(
        {
            "cameraDefaults": {"config": {"tracking": {"experiment": None, "detector": "yolo26n"}}},
        },
        files=files,
    )
    config = _experiment_camera_config(objects, registered=registered)

    assert "experiment" in config.tracking and config.tracking["experiment"] is None
    args = config.tracking_args()
    assert args.detector == "yolo26n"
    assert getattr(args, "experiment_id", None) is None
    assert args.conf is None


def test_experiment_chart_camera_null_opt_out_overrides_the_shared_experiment():
    """A camera can opt out while the other cameras keep the shared experiment."""
    import shutil

    from tests.ci.helm_contract import render

    if not shutil.which("helm"):
        pytest.skip("Helm is required to validate camera tracking opt-out.")
    objects = render(
        {
            "cameraDefaults": {"config": {"tracking": {"experiment": "mot17/test-yolox-lmbn"}}},
            "cameras": {"camera-01": {"config": {"tracking": {"experiment": None}}}},
        }
    )

    config = _experiment_camera_config(objects)

    assert "experiment" in config.tracking and config.tracking["experiment"] is None
    assert config.tracking_args().detector == "yolo26n"


def test_experiment_chart_association_can_inherit_the_reid_encoder():
    """Embedding publication validates the effective experiment encoder."""
    import shutil

    from tests.ci.helm_contract import render

    if not shutil.which("helm"):
        pytest.skip("Helm is required to validate association experiment configuration.")
    objects = render(
        {
            "cameraDefaults": {
                "config": {
                    "association": {
                        "enabled": True,
                        "include_embeddings": True,
                        "embedding_model": "lmbn-n-duke",
                    }
                }
            }
        }
    )

    config = _experiment_camera_config(objects)

    assert config.association.include_embeddings
    assert config.tracking_args().reid_profile == "lmbn-n-duke"


@pytest.mark.parametrize("tracking", [{"reid": None}, {"experiment": None}])
def test_experiment_chart_association_rejects_an_explicitly_disabled_encoder(tracking):
    """An explicit missing encoder must fail rendering rather than run without embeddings."""
    import shutil

    from tests.ci.helm_contract import render

    if not shutil.which("helm"):
        pytest.skip("Helm is required to validate association experiment configuration.")
    render(
        {
            "cameraDefaults": {
                "config": {
                    "tracking": tracking,
                    "association": {"enabled": True, "include_embeddings": True, "embedding_model": "lmbn-n-duke"},
                }
            }
        },
        valid=False,
    )
