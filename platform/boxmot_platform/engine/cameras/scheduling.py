"""Generation-aware admission for finite recording workloads, independent of live cameras."""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

from boxmot_platform.engine.cameras.kubernetes import assert_owned
from boxmot_platform.engine.cameras.store import RegistryConflict


@dataclass(frozen=True)
class RecordingDecision:
    """One reconciliation plan; running includes a reservation while a pod starts."""

    run: bool
    phase: str
    materialized: bool
    queue_position: int | None = None
    terminal_state: str | None = None

    def status(self, camera: dict[str, Any], workload: dict[str, Any]) -> dict[str, Any]:
        """Expose requested-generation progress without changing user enable state."""
        phase = self.phase
        if self.run and workload["phase"] != "ready":
            phase = "starting"
        messages = {
            "queued": "Waiting for a recording processing slot.",
            "starting": "Starting recording processing.",
            "processing": "Processing recording; results are saved for playback.",
            "stopping": "Waiting for the previous recording worker to stop.",
            "completed": "Processing complete. Saved results are ready for playback.",
            "failed": "Processing stopped before completion. Start processing again to retry.",
            "disabled": "Processing is stopped. Saved results are retained.",
        }
        result = {
            **workload, "phase": phase, "message": messages[phase],
            "processing_generation": camera.get("processing_generation", 0),
        }
        if self.queue_position is not None:
            result["queue_position"] = self.queue_position
        if self.terminal_state is not None:
            result["terminal_state"] = self.terminal_state
        return result


def _arrival(camera: dict[str, Any]) -> tuple[datetime, str]:
    """Use persisted request order, with a deterministic fallback for existing cameras."""
    value = camera.get("status", {}).get("requested_at") or camera.get("updated_at") or camera.get("created_at")
    try:
        timestamp = datetime.fromisoformat(value) if isinstance(value, str) else value
        if not isinstance(timestamp, datetime) or timestamp.tzinfo is None:
            timestamp = datetime.min.replace(tzinfo=timezone.utc)
    except ValueError:
        timestamp = datetime.min.replace(tzinfo=timezone.utc)
    return timestamp, camera["id"]


def _belongs_to_worker(pod: dict[str, Any], scope: str, prefix: str, camera_id: str) -> bool:
    """Check explicit ownership or the camera Deployment's ReplicaSet owner name."""
    metadata = pod.get("metadata", {})
    labels = metadata.get("labels", {})
    if labels.get("boxmot.io/camera") != camera_id:
        return False
    if "boxmot.io/registry-scope" in labels:
        return (labels["boxmot.io/registry-scope"] == scope
                and labels.get("app.kubernetes.io/managed-by") == "boxmot-camera-registry")
    return any(
        owner.get("kind") == "ReplicaSet" and owner.get("controller") is True
        and re.fullmatch(re.escape(f"{prefix}-{camera_id}-") + r"[a-z0-9]{1,10}", owner.get("name", ""))
        for owner in metadata.get("ownerReferences", [])
    )


def _startup_failed(deployment: dict[str, Any], pods: list[dict[str, Any]]) -> bool:
    """Stop bounded repeated startup failures even before result rows exist."""
    if not deployment.get("spec", {}).get("replicas", 0):
        return False
    observed = deployment.get("status", {})
    current = observed.get("observedGeneration", 0) >= deployment.get("metadata", {}).get("generation", 1)
    if current and any(condition.get("type") == "Progressing" and condition.get("status") == "False"
           and condition.get("reason") == "ProgressDeadlineExceeded"
           for condition in observed.get("conditions", [])):
        return True
    return any(
        container.get("restartCount", 0) >= 3
        and container.get("state", {}).get("waiting", {}).get("reason") == "CrashLoopBackOff"
        for pod in pods for container in pod.get("status", {}).get("containerStatuses", [])
        if container.get("name") == "camera"
    )


def plan_recordings(
    config: Any, client: Any, cameras: list[dict[str, Any]], states: dict[str, dict[str, Any]],
) -> dict[str, RecordingDecision]:
    """Reserve capacity before admitting FIFO work and fail closed on missing observations.

    Deployment intent reserves a slot before pods appear. All nonterminal pods,
    including terminating/old-generation pods, retain it until Kubernetes has
    observed scale-down and the pods are gone. Lowering the configured limit
    does not interrupt already admitted work; it prevents further admission.
    """
    if not cameras:
        return {}
    pods = client.camera_pods()
    decisions: dict[str, RecordingDecision] = {}
    waiting = []
    reservations = 0
    for camera in cameras:
        camera_id = camera["id"]
        generation = camera.get("processing_generation", 0)
        state = states.get(camera_id)
        if state is None or state.get("processing_generation") != generation:
            raise RegistryConflict("Recording request changed while planning; retry with current state.")
        materialized = bool(state["materialized"])
        deployment = client.get("Deployment", f"{config.resource_prefix}-{camera_id}")
        if deployment is not None:
            assert_owned(deployment, config.scope, camera_id)
        observed = deployment or {}
        spec, status = observed.get("spec", {}), observed.get("status", {})
        active_pods = [
            pod for pod in pods if _belongs_to_worker(pod, config.scope, config.resource_prefix, camera_id)
            and pod.get("status", {}).get("phase") not in {"Succeeded", "Failed"}
        ]
        reserved = bool(
            active_pods or spec.get("replicas", 0)
            or any(status.get(field, 0) for field in (
                "replicas", "readyReplicas", "updatedReplicas", "availableReplicas",
            ))
            or (deployment and status.get("observedGeneration", 0) < observed["metadata"].get("generation", 1))
        )
        reservations += int(reserved)
        old_generation = any(
            pod.get("metadata", {}).get("annotations", {}).get("boxmot.io/processing-generation", "0")
            != str(generation) for pod in active_pods
        ) or (reserved and spec.get("template", {}).get("metadata", {}).get("annotations", {}).get(
            "boxmot.io/processing-generation", "0",
        ) != str(generation))
        durable_status = camera.get("status", {})
        terminal = state["state"]
        terminal_states = {"completed", "failed", "interrupted"}
        if durable_status.get("processing_generation") == generation and terminal not in terminal_states:
            terminal = durable_status.get("terminal_state")
        if terminal not in terminal_states and not old_generation and _startup_failed(observed, active_pods):
            terminal = "failed"
        if not camera["enabled"]:
            decisions[camera_id] = RecordingDecision(False, "stopping" if reserved else "disabled", materialized)
        elif terminal in {"completed", "failed", "interrupted"}:
            phase = "completed" if terminal == "completed" else "failed"
            decisions[camera_id] = RecordingDecision(False, phase, materialized, terminal_state=phase)
        elif old_generation or (reserved and not spec.get("replicas", 0)):
            decisions[camera_id] = RecordingDecision(False, "stopping", materialized)
        elif reserved:
            phase = "processing" if state["state"] == "processing" else "starting"
            decisions[camera_id] = RecordingDecision(True, phase, materialized)
        else:
            waiting.append(camera)
    available = max(0, config.max_concurrent_recordings - reservations)
    queued = 0
    for camera in sorted(waiting, key=_arrival):
        materialized = bool(states[camera["id"]]["materialized"])
        if available:
            decisions[camera["id"]] = RecordingDecision(True, "starting", materialized)
            available -= 1
        else:
            queued += 1
            decisions[camera["id"]] = RecordingDecision(False, "queued", materialized, queued)
    return decisions
