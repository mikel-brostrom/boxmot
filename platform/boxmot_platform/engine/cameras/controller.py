"""Reconcile a durable camera registry with an administrator-owned workload profile."""

from __future__ import annotations

import hashlib
import math
import re
import signal
import threading
import time
from contextlib import nullcontext
from dataclasses import dataclass
from dataclasses import field as dataclass_field
from pathlib import Path
from typing import Any

import yaml

from boxmot.utils import logger as LOGGER
from boxmot.utils.config import ConfigurationError
from boxmot_platform.attributes.database import connect
from boxmot_platform.engine.cameras.detectors import CameraDetectorError, apply_camera_detector
from boxmot_platform.engine.cameras.kubernetes import (
    KubernetesClient,
    KubernetesError,
    OwnershipConflict,
    apply_resource,
    assert_owned,
    desired_resource,
)
from boxmot_platform.engine.config.association import AssociationPublisherConfig
from boxmot_platform.engine.streaming.health import HealthServer

_ID = "__BOXMOT_CAMERA_ID__"
_SECRET = "__BOXMOT_SOURCE_SECRET__"
_KEY = "__BOXMOT_SOURCE_KEY__"
_KINDS = {"ConfigMap", "Deployment", "Service", "PersistentVolumeClaim", "CronJob"}
_DNS = re.compile(r"[a-z0-9](?:[-a-z0-9]{0,61}[a-z0-9])?\Z")


@dataclass(frozen=True)
class ControllerConfig:
    """Fixed release identity and trusted resource templates; never supplied by UI."""

    scope: str
    namespace: str
    resource_prefix: str
    manifest_template: str
    database_url_env: str = "BOXMOT_ATTRIBUTES_DATABASE_URL"
    poll_interval_s: float = 5
    health_port: int = 8080
    recordings_claim: str = ""
    materializations_claim: str = ""
    materializations_root: str | None = None
    recording_manifest_template: str | None = None
    materialized_manifest_template: str | None = None
    max_concurrent_recordings: int = 1
    live_kalman_profiles: dict[str, dict[str, Any]] = dataclass_field(default_factory=dict)
    live_association_timing: dict[str, dict[str, float]] = dataclass_field(default_factory=dict)

    def __post_init__(self) -> None:
        for field in ("scope", "namespace", "resource_prefix"):
            value = getattr(self, field)
            if not isinstance(value, str) or not _DNS.fullmatch(value):
                raise ConfigurationError(f"Controller {field} must be a DNS label.")
        if len(self.resource_prefix) > 24:
            raise ConfigurationError("Controller resource_prefix must contain at most 24 characters.")
        for field in ("recordings_claim", "materializations_claim"):
            value = getattr(self, field)
            if not isinstance(value, str) or (value and (
                len(value) > 253 or any(not _DNS.fullmatch(part) for part in value.split("."))
            )):
                raise ConfigurationError(f"Controller {field} must name an administrator-owned PVC.")
        if self.materializations_root is not None and (
            not isinstance(self.materializations_root, str) or "\x00" in self.materializations_root
            or not Path(self.materializations_root).is_absolute()
            or ".." in Path(self.materializations_root).parts
        ):
            raise ConfigurationError("Controller materializations_root must be an absolute directory or null.")
        if bool(self.materializations_claim) != (self.materializations_root is not None):
            raise ConfigurationError("Controller materializations require a PVC and a build directory.")
        if self.materializations_claim and not self.recordings_claim:
            raise ConfigurationError("Controller materializations require recording storage.")
        if not isinstance(self.database_url_env, str) or not re.fullmatch(
            r"[A-Z_][A-Z0-9_]{0,127}", self.database_url_env
        ):
            raise ConfigurationError("Controller database_url_env must be an environment variable name.")
        if (
            isinstance(self.poll_interval_s, bool)
            or not isinstance(self.poll_interval_s, (int, float))
            or not math.isfinite(self.poll_interval_s)
            or not 1 <= self.poll_interval_s <= 60
        ):
            raise ConfigurationError("Controller poll_interval_s must be between 1 and 60 seconds.")
        if type(self.health_port) is not int or not 1 <= self.health_port <= 65535:
            raise ConfigurationError("Controller health_port must be between 1 and 65535.")
        if type(self.max_concurrent_recordings) is not int or not 1 <= self.max_concurrent_recordings <= 64:
            raise ConfigurationError("Controller max_concurrent_recordings must be between 1 and 64.")
        if not isinstance(self.live_kalman_profiles, dict) or len(self.live_kalman_profiles) > 64:
            raise ConfigurationError("Controller live_kalman_profiles must map at most 64 camera IDs to profiles.")
        for camera_id, profile in self.live_kalman_profiles.items():
            if not isinstance(camera_id, str) or len(camera_id) > 20 or not _DNS.fullmatch(camera_id):
                raise ConfigurationError("Live Kalman profiles require camera IDs of 1 to 20 DNS-label characters.")
            _validate_live_kalman_profile(profile)
        if len(yaml.safe_dump(self.live_kalman_profiles).encode()) > 256 * 1024:
            raise ConfigurationError("Controller live_kalman_profiles must fit within 256 KiB.")
        if not isinstance(self.live_association_timing, dict) or len(self.live_association_timing) > 64:
            raise ConfigurationError(
                "Controller live_association_timing must map at most 64 camera IDs to timing settings."
            )
        for camera_id, timing in self.live_association_timing.items():
            if not isinstance(camera_id, str) or len(camera_id) > 20 or not _DNS.fullmatch(camera_id):
                raise ConfigurationError("Live association timing requires camera IDs of 1 to 20 DNS-label characters.")
            if (
                not isinstance(timing, dict)
                or not timing
                or set(timing) - {"time_offset_s", "timing_uncertainty_s"}
            ):
                raise ConfigurationError("Live association timing accepts only time_offset_s and timing_uncertainty_s.")
            AssociationPublisherConfig(**timing)
        self.templates()
        for value in (self.recording_manifest_template, self.materialized_manifest_template):
            if value is not None:
                self.templates(value)

    def templates(self, template: str | None = None) -> list[dict[str, Any]]:
        """Validate the bounded manifest set before contacting the cluster."""
        template = self.manifest_template if template is None else template
        if not isinstance(template, str) or len(template.encode()) > 512 * 1024:
            raise ConfigurationError("Controller manifest_template must be YAML under 512 KiB.")
        try:
            manifests = [value for value in yaml.safe_load_all(template) if value is not None]
        except yaml.YAMLError:
            raise ConfigurationError("Controller manifest_template is invalid YAML.") from None
        if not 4 <= len(manifests) <= 8:
            raise ConfigurationError("Controller requires a bounded camera workload template.")
        names = set()
        for item in manifests:
            if not isinstance(item, dict) or item.get("kind") not in _KINDS:
                raise ConfigurationError("Unsupported controller workload kind.")
            identity = (item["kind"], item.get("metadata", {}).get("name"))
            if (
                identity in names
                or not isinstance(identity[1], str)
                or not identity[1].startswith(f"{self.resource_prefix}-{_ID}")
            ):
                raise ConfigurationError("Controller resources must have unique camera-specific names.")
            names.add(identity)
        for kind in ("Deployment", "ConfigMap", "Service", "CronJob"):
            if sum(item["kind"] == kind for item in manifests) != 1:
                raise ConfigurationError(f"Controller template requires exactly one {kind}.")
        return manifests


def load_controller_config(path: Path) -> ControllerConfig:
    """Read an administrator-authored controller configuration."""
    try:
        value = yaml.safe_load(path.read_text())
    except (OSError, yaml.YAMLError):
        raise ConfigurationError("Cannot read controller configuration.") from None
    if not isinstance(value, dict):
        raise ConfigurationError("Controller configuration must be a mapping.")
    try:
        return ControllerConfig(**value)
    except TypeError:
        raise ConfigurationError("Unknown or missing controller configuration fields.") from None


def _validate_live_kalman_profile(profile: dict[str, Any]) -> None:
    """Accept only calibrated Kalman settings, retaining their compatibility metadata."""
    if not isinstance(profile, dict) or set(profile) != {"tracker", "kalman", "calibration"}:
        raise ConfigurationError("Live Kalman profiles require exactly tracker, kalman and calibration fields.")
    if not isinstance(profile["kalman"], dict) or not isinstance(profile["calibration"], dict):
        raise ConfigurationError("Live Kalman profile kalman and calibration fields must be mappings.")
    if not {"type", "variable_dt", "noise"}.issubset(profile["kalman"]):
        raise ConfigurationError("Live Kalman profiles must declare their filter, variable_dt and noise settings.")
    # Keep the default controller/Helm validation lightweight. Numerical profile
    # validation is needed only when an administrator supplies a calibration.
    from boxmot.trackers.common.motion.kalman_filters.config import normalize_kalman_config
    from boxmot.trackers.common.motion.kalman_filters.profile import validate_calibration_profile

    try:
        if not profile["calibration"]:
            raise ValueError("Calibration metadata must not be empty.")
        validate_calibration_profile(
            profile, tracker_name=profile["tracker"],
            geometry=profile["calibration"].get("geometry"), backend="python",
        )
        normalize_kalman_config(profile, tracker_name=profile["tracker"]).noise.validate_layout(
            profile["calibration"]["state_dimensions"], profile["calibration"]["measurement_dimensions"],
        )
    except (TypeError, ValueError) as error:
        raise ConfigurationError(f"Invalid live Kalman profile: {error}") from error


def render_camera(
    config: ControllerConfig, camera: dict[str, Any], *, materialized: bool = False,
) -> list[dict[str, Any]]:
    """Replace exact identity/Secret-reference tokens without interpolating YAML.

    Human labels and locations never enter workload specs. Only the validated
    camera ID, Secret reference, capture backend, detector and enable flag affect Kubernetes.
    """
    camera_id = camera["id"]
    if not isinstance(camera_id, str) or len(camera_id) > 20 or not _DNS.fullmatch(camera_id):
        raise ValueError("Invalid registered camera identity.")
    recorded = camera.get("source_type", "network") == "recording"
    if camera.get("source_type", "network") not in ("network", "recording"):
        raise ValueError("Invalid camera source type.")
    if recorded and (
        not config.recordings_claim
        or not isinstance(camera.get("recording_id"), str)
        or re.fullmatch(r"[a-f0-9]{32}", camera["recording_id"]) is None
        or camera.get("source_secret") is not None
    ):
        raise ValueError("Recorded camera requires configured recording storage and a recording ID.")
    secret = {"name": "unused", "key": "unused"} if recorded else camera["source_secret"]
    if (
        not isinstance(secret, dict)
        or not isinstance(secret.get("name"), str)
        or len(secret["name"]) > 253
        or not all(_DNS.fullmatch(part) for part in secret["name"].split("."))
    ):
        raise ValueError("Invalid camera Secret reference.")
    if not isinstance(secret.get("key"), str) or not re.fullmatch(r"[-._a-zA-Z0-9]{1,253}", secret["key"]):
        raise ValueError("Invalid camera Secret key.")
    if type(camera.get("enabled")) is not bool:
        raise ValueError("Invalid camera tracking state.")
    capture_backend = camera.get("capture_backend", "ffmpeg")
    if capture_backend not in ("ffmpeg", "gstreamer"):
        raise ValueError("Invalid camera capture backend.")
    detector = camera.get("detector")
    if recorded and detector is not None:
        raise CameraDetectorError("Detector overrides are available only for live cameras.")
    prefix = f"{config.resource_prefix}-{_ID}"
    replacements = {_ID: camera_id, _SECRET: secret["name"], _KEY: secret["key"]}
    for suffix in ("", "-config", "-outputs", "-models", "-out-gc"):
        replacements[prefix + suffix] = f"{config.resource_prefix}-{camera_id}{suffix}"

    def replace(value: Any) -> Any:
        if isinstance(value, dict):
            return {key: replace(item) for key, item in value.items()}
        if isinstance(value, list):
            return [replace(item) for item in value]
        return replacements.get(value, value) if isinstance(value, str) else value

    template = config.manifest_template
    if recorded:
        template = config.recording_manifest_template or template
        if materialized:
            template = config.materialized_manifest_template or template
    manifests = replace(config.templates(template))
    stream_config = next(item for item in manifests if item["kind"] == "ConfigMap")
    profile = replace(yaml.safe_load(stream_config["data"]["stream.yaml"]))
    if not isinstance(profile, dict):
        raise ValueError("Camera stream configuration must be a mapping.")
    profile["capture_backend"] = capture_backend
    if detector is not None:
        profile["tracking"] = apply_camera_detector(profile.get("tracking", {}), detector)
    timing = None if recorded else config.live_association_timing.get(camera_id)
    if timing is not None:
        association = profile.get("association", {})
        if not isinstance(association, dict):
            raise ConfigurationError("Camera association configuration must be a mapping.")
        profile["association"] = {**association, **timing}
    calibrated = None if recorded else config.live_kalman_profiles.get(camera_id)
    if calibrated is not None:
        from boxmot_platform.engine.config.tracking import resolve_stream_tracking

        tracking = dict(profile.get("tracking", {}))
        resolved = resolve_stream_tracking(tracking)
        if tracking.get("tracker_config") is not None:
            raise ConfigurationError("A live Kalman profile cannot replace an existing tracker_config preset.")
        if (
            resolved.get("tracker") != calibrated["tracker"]
            or resolved.get("tracker_backend", "python") != "python"
            or resolved.get("geometry", "aabb") != calibrated["calibration"]["geometry"]
        ):
            raise ConfigurationError("Live Kalman profile must match the camera tracker, Python backend and geometry.")
        stream_config["data"]["kalman.yaml"] = yaml.safe_dump(calibrated, sort_keys=False)
        profile["tracking"] = {
            **tracking,
            "tracker_config": "/etc/boxmot/kalman.yaml",
            "variable_dt": calibrated["kalman"]["variable_dt"],
        }
    if recorded:
        generation = camera.get("processing_generation", 0)
        if type(generation) is not int or generation < 0:
            raise ValueError("Recording processing generation must be a nonnegative integer.")
        profile.update(
            source_type="recording", recording_id=camera["recording_id"], recordings_root="/recordings",
            processing_generation=generation,
        )
        if config.materializations_claim:
            profile["materializations_root"] = config.materializations_root
        # Recordings have no synchronized capture time or live transport.
        profile["association"] = {"enabled": False}
        profile["media"] = {"enabled": False}
    stream_config["data"]["stream.yaml"] = yaml.safe_dump(profile, sort_keys=False)
    digest = hashlib.sha256(stream_config["data"]["stream.yaml"].encode()).hexdigest()
    if calibrated is not None:
        digest = hashlib.sha256(
            (stream_config["data"]["stream.yaml"] + stream_config["data"]["kalman.yaml"]).encode()
        ).hexdigest()
    deployment = next(item for item in manifests if item["kind"] == "Deployment")
    deployment["spec"]["replicas"] = int(camera["enabled"])
    if recorded:
        # A finite run never needs overlapping old/new workers during rollout.
        deployment["spec"]["strategy"] = {"type": "Recreate"}
        deployment["spec"]["template"]["metadata"].setdefault("labels", {}).update({
            "boxmot.io/registry-scope": config.scope,
            "app.kubernetes.io/managed-by": "boxmot-camera-registry",
        })
        pod = deployment["spec"]["template"]["spec"]
        worker = next(container for container in pod["containers"] if container["name"] == "camera")
        worker["env"] = [entry for entry in worker.get("env", []) if entry["name"] != "BOXMOT_CAMERA_URL"]
        worker.setdefault("volumeMounts", []).append(
            {"name": "recordings", "mountPath": "/recordings", "readOnly": True}
        )
        pod.setdefault("volumes", []).append({
            "name": "recordings", "persistentVolumeClaim": {"claimName": config.recordings_claim, "readOnly": True},
        })
        if config.materializations_claim:
            worker["volumeMounts"].append({
                "name": "materializations", "mountPath": config.materializations_root,
                "subPath": "builds", "readOnly": True,
            })
            pod["volumes"].append({
                "name": "materializations",
                "persistentVolumeClaim": {"claimName": config.materializations_claim, "readOnly": True},
            })
    annotations = deployment["spec"]["template"]["metadata"].setdefault("annotations", {})
    annotations["checksum/config"] = digest
    if recorded:
        # A new processing request must replace even a healthy completed worker.
        annotations["boxmot.io/processing-generation"] = str(generation)
    return [desired_resource(item, config.namespace, config.scope, camera_id) for item in manifests]


def reconcile_camera(
    config: ControllerConfig, client: Any, camera: dict[str, Any], *, materialized: bool = False,
) -> dict[str, Any]:
    """Apply one record safely, retaining storage and reporting bounded state."""
    revision = camera["revision"]
    manifests = render_camera(config, camera, materialized=materialized)
    # Check every identity before writing anything, refusing partial adoption.
    existing_deployment = None
    observed = {}
    for manifest in manifests:
        existing = client.get(manifest["kind"], manifest["metadata"]["name"])
        observed[(manifest["kind"], manifest["metadata"]["name"])] = existing
        if existing is not None:
            assert_owned(existing, config.scope, camera["id"])
        if manifest["kind"] == "Deployment":
            existing_deployment = existing
    if not camera["enabled"] and existing_deployment is None:
        return {
            "phase": "disabled",
            "observed_revision": revision,
            "available_replicas": 0,
            "message": "Camera registered. Enable tracking to verify its feed.",
        }
    order = {"PersistentVolumeClaim": 0, "ConfigMap": 1, "Service": 2, "CronJob": 3, "Deployment": 4}
    for manifest in sorted(manifests, key=lambda item: order[item["kind"]]):
        result = apply_resource(
            client,
            manifest,
            scope=config.scope,
            camera_id=camera["id"],
            existing=observed[(manifest["kind"], manifest["metadata"]["name"])],
        )
        if manifest["kind"] == "Deployment":
            existing_deployment = result
    status = (existing_deployment or {}).get("status", {})
    available = int(status.get("availableReplicas", 0))
    generation = (existing_deployment or {}).get("metadata", {}).get("generation", 1)
    if not camera["enabled"]:
        message = "Tracking disabled; camera storage is retained."
        stopped = status.get("observedGeneration", 0) >= generation and not status.get("replicas", 0)
        if not stopped:
            message = "Tracking disabled; waiting for the camera pod to stop."
        phase = "disabled" if stopped else "stopping"
    else:
        ready = (
            status.get("observedGeneration", 0) >= generation
            and status.get("updatedReplicas", 0) == 1
            and available == 1
        )
        phase = "ready" if ready else "starting"
        message = (
            "Camera workload is ready."
            if ready
            else "Waiting for camera readiness; check the feed and workload status."
        )
    return {"phase": phase, "observed_revision": revision, "available_replicas": available, "message": message}


class ControllerHealth:
    """Cache process health independently of Kubernetes and database probes."""

    def __init__(self) -> None:
        self.heartbeat = time.monotonic()
        self.initialized = False
        self.connected = False
        self.stopping = False
        self.status = "starting"
        self.failures = 0

    def snapshot(self) -> dict[str, Any]:
        live = not self.stopping and time.monotonic() - self.heartbeat < 120
        return {"live": live, "ready": live and self.connected, "initialized": self.initialized, "status": self.status}

    def metrics(self) -> bytes:
        return f"boxmot_camera_registry_failures_total {self.failures}\n".encode()


def run_controller(config: ControllerConfig, stop_event: threading.Event | None = None) -> None:
    """Hold one PostgreSQL session lock per registry scope and reconcile until stopped."""
    from boxmot_platform.engine.cameras.scheduling import plan_recordings
    from boxmot_platform.engine.cameras.store import RegistryStore

    stop = stop_event or threading.Event()
    signals: dict[int, Any] = {}
    if threading.current_thread() is threading.main_thread():
        for signum in (signal.SIGINT, signal.SIGTERM):
            signals[signum] = signal.getsignal(signum)
            signal.signal(signum, lambda *_args: stop.set())
    health = ControllerHealth()
    server = HealthServer(health, config.health_port)
    registry = leader = client = None
    owns_lock = False
    lock_id = int.from_bytes(
        hashlib.sha256(f"boxmot-camera-registry:{config.scope}".encode()).digest()[:8], "big", signed=True
    )
    try:
        while not stop.is_set():
            health.heartbeat = time.monotonic()
            try:
                if registry is None:
                    registry = RegistryStore(config.database_url_env, config.scope)
                    registry.bind(config.namespace, config.resource_prefix)
                if leader is None:
                    leader = connect(config.database_url_env)
                if not owns_lock:
                    owns_lock = bool(
                        leader.execute("SELECT pg_try_advisory_lock(%s) AS owned", (lock_id,)).fetchone()["owned"]
                    )
                if not owns_lock:
                    health.initialized = health.connected = True
                    health.status = "standby"
                    stop.wait(config.poll_interval_s)
                    continue
                if client is None:
                    client = KubernetesClient(config.namespace)
                health.status = "reconciling"
                cameras = registry.list()
                recordings = [camera for camera in cameras if camera.get("source_type") == "recording"]
                plans = None
                for camera in sorted(cameras, key=lambda item: item.get("source_type") == "recording"):
                    if stop.is_set():
                        break
                    # Detect a lost leader session before every resource batch.
                    leader.execute("SELECT 1")
                    health.heartbeat = time.monotonic()
                    recorded = camera.get("source_type") == "recording"
                    if recorded and plans is None:
                        plans = plan_recordings(config, client, recordings, registry.recording_states())
                    if recorded and plans[camera["id"]].terminal_state is not None:
                        # Persist pre-inference startup failure before scaling down:
                        # an API/DB interruption must not readmit the same generation.
                        terminal = plans[camera["id"]].status(camera, {"phase": "stopping"})
                        if not registry.set_status(camera["id"], camera["revision"], terminal):
                            continue
                    try:
                        fence = (
                            registry.reconciliation(camera["id"], camera["revision"])
                            if recorded else nullcontext(camera)
                        )
                        with fence as current:
                            if current is None:
                                continue
                            if recorded:
                                decision = plans[camera["id"]]
                                status = reconcile_camera(
                                    config, client, {**current, "enabled": decision.run},
                                    materialized=decision.materialized,
                                )
                                status = decision.status(current, status)
                            else:
                                status = reconcile_camera(config, client, current)
                    except CameraDetectorError as exc:
                        health.failures += 1
                        status = {
                            "phase": "error",
                            "observed_revision": camera["revision"],
                            "message": str(exc),
                            "code": "detector_incompatible",
                        }
                    except (KubernetesError, ValueError, KeyError) as exc:
                        health.failures += 1
                        status = {
                            "phase": "error",
                            "observed_revision": camera["revision"],
                            "message": str(exc)
                            if isinstance(exc, KubernetesError)
                            else "Camera workload configuration is invalid.",
                            "code": "ownership_conflict" if isinstance(exc, OwnershipConflict) else "reconcile_failed",
                        }
                    if recorded:
                        status["processing_generation"] = camera.get("processing_generation", 0)
                    registry.set_status(camera["id"], camera["revision"], status)
                health.initialized = health.connected = True
                health.status = "running"
                stop.wait(config.poll_interval_s)
            except Exception as exc:
                health.connected = False
                health.failures += 1
                health.status = "controller_error"
                LOGGER.warning(f"Camera registry controller retrying after {type(exc).__name__}.")
                if registry is not None:
                    registry.close()
                    registry = None
                if leader is not None:
                    leader.close()
                    leader = None
                    owns_lock = False
                stop.wait(max(1, config.poll_interval_s))
    finally:
        health.stopping = True
        if registry is not None:
            registry.close()
        if leader is not None:
            leader.close()
        server.close()
        for signum, handler in signals.items():
            signal.signal(signum, handler)
