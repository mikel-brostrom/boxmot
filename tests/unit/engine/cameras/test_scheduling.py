"""Finite worker admission, durable queue ordering and generation fences."""

from __future__ import annotations

import copy
from dataclasses import replace

import pytest
import yaml
from boxmot_platform.engine.cameras.controller import reconcile_camera, render_camera
from boxmot_platform.engine.cameras.kubernetes import KubernetesClient, KubernetesError, OwnershipConflict
from boxmot_platform.engine.cameras.scheduling import plan_recordings
from boxmot_platform.engine.cameras.store import RegistryConflict

from boxmot.utils.config import ConfigurationError
from tests.unit.engine.cameras import test_controller as controller_fixtures
from tests.unit.engine.cameras import test_store as store_fixtures

config = controller_fixtures.config
camera = controller_fixtures.camera
FakeKubernetes = controller_fixtures.FakeKubernetes
registry = store_fixtures.registry


def recording(camera, identity="one", generation=1, **changes):
    return {
        **camera, "id": identity, "source_type": "recording", "source_secret": None,
        "recording_id": "a" * 32, "processing_generation": generation,
        "status": {"requested_at": "2026-01-01T00:00:00+00:00"}, **changes,
    }


def states(*cameras, state=None, materialized=False):
    return {camera["id"]: {"state": state, "materialized": materialized,
                           "processing_generation": camera["processing_generation"]} for camera in cameras}


def pod(camera, *, phase="Running", scope="site-a", generation=None, terminating=False):
    return {
        "metadata": {
            "labels": {"boxmot.io/camera": camera["id"], "boxmot.io/registry-scope": scope,
                       "app.kubernetes.io/managed-by": "boxmot-camera-registry"},
            "annotations": {"boxmot.io/processing-generation": str(
                camera["processing_generation"] if generation is None else generation)},
            **({"deletionTimestamp": "2026-01-01T00:00:01Z"} if terminating else {}),
        }, "status": {"phase": phase},
    }


def configured(config, **changes):
    return replace(config, recordings_claim="recordings", **changes)


def test_fifo_ignores_names_and_honors_capacity_after_restart(config, camera):
    first = recording(camera, "z-first", name="Last name")
    second = recording(camera, "a-second", status={"requested_at": "2026-01-01T00:00:01+00:00"})
    third = recording(camera, "b-third", status={"requested_at": "2026-01-01T00:00:02+00:00"})
    client = FakeKubernetes()
    records = [third, second, first]
    plan = plan_recordings(config, client, records, states(*records))
    assert plan[first["id"]].run
    assert plan[second["id"]].queue_position == 1
    assert plan[third["id"]].queue_position == 2
    reconcile_camera(configured(config), client, first)
    # No pod exists yet, but Deployment intent reserves the slot after restart.
    resumed = plan_recordings(config, client, records, states(*records))
    assert resumed == plan
    parallel = plan_recordings(replace(config, max_concurrent_recordings=2), client, records, states(*records))
    assert parallel[second["id"]].run and parallel[third["id"]].queue_position == 1


@pytest.mark.parametrize("terminal", ["completed", "failed", "interrupted"])
def test_terminal_recording_stops_without_disabling_or_restarting_generation(config, camera, terminal):
    config = configured(config)
    first, second = recording(camera), recording(camera, "two")
    client = FakeKubernetes()
    reconcile_camera(config, client, first)
    client.converge("test-one")
    client.pods = [pod(first)]
    durable = {**states(first, state=terminal), **states(second)}
    decision = plan_recordings(config, client, [first, second], durable)
    assert not decision["one"].run and not decision["two"].run
    observed = reconcile_camera(config, client, {**first, "enabled": False})
    status = decision["one"].status(first, observed)
    assert status["phase"] == ("completed" if terminal == "completed" else "failed")
    assert first["enabled"] is True
    client.converge("test-one")
    # Deployment reports zero before its terminating pod has actually exited.
    client.pods = [pod(first, terminating=True)]
    assert not plan_recordings(config, client, [first, second], durable)["two"].run
    client.pods = []
    done = plan_recordings(config, client, [first, second], durable)
    assert not done["one"].run and done["two"].run
    assert client.objects[("Deployment", "test-one")]["spec"]["replicas"] == 0
    assert ("PersistentVolumeClaim", "test-one-outputs") in client.objects


def test_reprocessing_waits_for_old_generation_and_then_respects_queue(config, camera):
    config = configured(config)
    old = recording(camera)
    current = recording(camera, generation=2, status={"requested_at": "2026-01-01T00:00:10+00:00"})
    waiting = recording(camera, "two")
    client = FakeKubernetes()
    reconcile_camera(config, client, old)
    client.converge("test-one")
    client.pods = [pod(old)]
    decision = plan_recordings(config, client, [current, waiting], states(current, waiting))
    assert decision["one"].phase == "stopping" and not decision["two"].run
    reconcile_camera(config, client, {**current, "enabled": False})
    client.converge("test-one")
    assert plan_recordings(config, client, [current, waiting], states(current, waiting))["one"].phase == "stopping"
    client.pods = []
    decision = plan_recordings(config, client, [current, waiting], states(current, waiting))
    assert decision["two"].run and decision["one"].queue_position == 1


@pytest.mark.parametrize("state", ["Pending", "Running", "Unknown", None])
def test_all_nonterminal_pods_reserve_capacity_even_without_deployment(config, camera, state):
    first, second = recording(camera), recording(camera, "two")
    client = FakeKubernetes()
    client.pods = [pod(first, phase=state, terminating=True)]
    decision = plan_recordings(config, client, [first, second], states(first, second))
    assert sum(item.run for item in decision.values()) <= 1
    assert not decision["two"].run


@pytest.mark.parametrize("phase", ["Succeeded", "Failed"])
def test_terminal_pods_do_not_reserve_compute(config, camera, phase):
    first, second = recording(camera, enabled=False), recording(camera, "two")
    client = FakeKubernetes()
    client.pods = [pod(first, phase=phase)]
    assert plan_recordings(config, client, [first, second], states(first, second))["two"].run


def test_stale_scale_down_status_retains_reservation(config, camera):
    config = configured(config)
    first, second = recording(camera, enabled=False), recording(camera, "two")
    client = FakeKubernetes()
    reconcile_camera(config, client, {**first, "enabled": True})
    client.converge("test-one")
    reconcile_camera(config, client, first)
    deployment = client.objects[("Deployment", "test-one")]
    deployment["status"].update(replicas=0, updatedReplicas=0, availableReplicas=0)
    assert not plan_recordings(config, client, [first, second], states(first, second))["two"].run
    client.converge("test-one")
    assert plan_recordings(config, client, [first, second], states(first, second))["two"].run


def test_lowering_capacity_preserves_admitted_work_but_prevents_new_work(config, camera):
    config = configured(config)
    records = [recording(camera, str(index)) for index in range(3)]
    client = FakeKubernetes()
    for record in records[:2]:
        reconcile_camera(config, client, record)
    plan = plan_recordings(config, client, records, states(*records, state="processing"))
    assert plan["0"].run and plan["1"].run and not plan["2"].run


def test_other_scopes_do_not_reserve_slots_and_existing_replicaset_pods_do(config, camera):
    first, second = recording(camera, enabled=False), recording(camera, "two")
    client = FakeKubernetes()
    client.pods = [pod(first, scope="another-scope")]
    assert plan_recordings(config, client, [first, second], states(first, second))["two"].run
    existing = pod(first)
    existing["metadata"]["labels"].pop("boxmot.io/registry-scope")
    existing["metadata"]["ownerReferences"] = [{"kind": "ReplicaSet", "name": "test-one-abcd", "controller": True}]
    client.pods = [existing]
    assert not plan_recordings(config, client, [first, second], states(first, second))["two"].run
    # A release whose prefix extends ours does not own our camera workload.
    existing["metadata"]["ownerReferences"][0]["name"] = "test-one-one-abcd"
    assert plan_recordings(config, client, [first, second], states(first, second))["two"].run


def test_observation_errors_and_stale_generation_fail_closed(config, camera, monkeypatch):
    record = recording(camera)
    client = FakeKubernetes()
    with pytest.raises(RegistryConflict):
        plan_recordings(config, client, [record], {})
    with pytest.raises(RegistryConflict):
        plan_recordings(config, client, [record], states({**record, "processing_generation": 2}))
    client.objects[("Deployment", "test-one")] = {"metadata": {"labels": {}}}
    with pytest.raises(OwnershipConflict):
        plan_recordings(config, client, [record], states(record))
    def fail():
        raise KubernetesError("unavailable")
    monkeypatch.setattr(client, "camera_pods", fail)
    with pytest.raises(KubernetesError):
        plan_recordings(config, client, [record], states(record))
    assert client.writes == []


def test_administrator_profiles_are_selected_only_by_trusted_binding(config, camera):
    def template(cpu):
        values = list(yaml.safe_load_all(config.manifest_template))
        deployment = next(item for item in values if item["kind"] == "Deployment")
        deployment["spec"]["template"]["spec"]["containers"][0]["resources"]["limits"]["cpu"] = cpu
        return yaml.safe_dump_all(values)
    config = configured(config, recording_manifest_template=template(4), materialized_manifest_template=template(1))
    record = recording(camera, materialized=True)
    def deployment(camera, **kwargs):
        return next(item for item in render_camera(config, camera, **kwargs) if item["kind"] == "Deployment")
    def cpu(camera, **kwargs):
        return deployment(camera, **kwargs)["spec"]["template"]["spec"]["containers"][0]["resources"]["limits"]["cpu"]
    assert cpu(camera) == 2 and cpu(record) == 4 and cpu(record, materialized=True) == 1
    assert cpu(camera, materialized=True) == 2
    assert deployment(record)["spec"]["strategy"] == {"type": "Recreate"}


@pytest.mark.parametrize("override", [
    {"max_concurrent_recordings": value} for value in (0, 65, True, 1.5, "1")
] + [
    {field: value} for field in ("recording_manifest_template", "materialized_manifest_template")
    for value in ("", "not a manifest", {}, "[invalid")
])
def test_invalid_profile_and_capacity_settings_rejected(config, override):
    with pytest.raises(ConfigurationError):
        replace(config, **override)


def test_pod_listing_is_paginated_bounded_and_read_only(monkeypatch):
    client = object.__new__(KubernetesClient)
    queries = []
    def request(method, kind, *, query):
        queries.append(copy.deepcopy(query))
        return {"items": [{"metadata": {"name": str(len(queries))}}],
                "metadata": {"continue": "next" if len(queries) == 1 else ""}}
    monkeypatch.setattr(client, "_request", request)
    assert len(client.camera_pods()) == 2
    assert queries == [{"labelSelector": "boxmot.io/camera", "limit": "64"},
                       {"labelSelector": "boxmot.io/camera", "limit": "64", "continue": "next"}]
    with pytest.raises(ValueError, match="only observe"):
        client.create({"kind": "Pod"})
    with pytest.raises(ValueError, match="only observe"):
        client.replace({"kind": "Pod"})
    monkeypatch.setattr(client, "_request", lambda *args, **kwargs: {"items": [], "metadata": {"continue": "again"}})
    with pytest.raises(KubernetesError, match="exceeds"):
        client.camera_pods()
    monkeypatch.setattr(client, "_request", lambda *args, **kwargs: {"items": [None]})
    with pytest.raises(KubernetesError, match="invalid"):
        client.camera_pods()


@pytest.mark.parametrize("cause", ["crash_loop", "progress_deadline"])
def test_startup_failures_are_terminal_without_a_saved_run(config, camera, cause):
    config = configured(config)
    first, second = recording(camera), recording(camera, "two")
    client = FakeKubernetes()
    reconcile_camera(config, client, first)
    client.converge("test-one")
    client.pods = [pod(first)]
    if cause == "crash_loop":
        client.pods[0]["status"]["containerStatuses"] = [{
            "name": "camera", "restartCount": 3, "state": {"waiting": {"reason": "CrashLoopBackOff"}},
        }]
    else:
        client.objects[("Deployment", "test-one")]["status"]["conditions"] = [{
            "type": "Progressing", "status": "False", "reason": "ProgressDeadlineExceeded",
        }]
    plan = plan_recordings(config, client, [first, second], states(first, second))
    assert plan["one"].phase == "failed" and not plan["one"].run and not plan["two"].run
    observed = reconcile_camera(config, client, {**first, "enabled": False})
    first["status"] = plan["one"].status(first, observed)
    assert first["status"]["terminal_state"] == "failed"
    client.converge("test-one")
    client.pods = []
    plan = plan_recordings(config, client, [first, second], states(first, second))
    assert not plan["one"].run and plan["two"].run
    # Explicit process resets status and advances the generation.
    rerun = {**first, "processing_generation": 2, "status": {"phase": "queued"}}
    assert plan_recordings(config, client, [rerun], states(rerun))["one"].run


def test_transient_single_startup_restart_does_not_cancel_recording(config, camera):
    config = configured(config)
    record = recording(camera)
    client = FakeKubernetes()
    reconcile_camera(config, client, record)
    client.pods = [pod(record)]
    client.pods[0]["status"]["containerStatuses"] = [{
        "name": "camera", "restartCount": 1, "state": {"waiting": {"reason": "CrashLoopBackOff"}},
    }]
    assert plan_recordings(config, client, [record], states(record))["one"].run


def test_stale_progress_deadline_does_not_fail_new_processing_generation(config, camera):
    config = configured(config)
    old, new = recording(camera), recording(camera, generation=2)
    client = FakeKubernetes()
    reconcile_camera(config, client, old)
    client.converge("test-one")
    deployment = client.objects[("Deployment", "test-one")]
    deployment["status"]["conditions"] = [{
        "type": "Progressing", "status": "False", "reason": "ProgressDeadlineExceeded",
    }]
    assert plan_recordings(config, client, [new], states(new))["one"].phase == "stopping"
    reconcile_camera(config, client, {**new, "enabled": False})
    decision = plan_recordings(config, client, [new], states(new))["one"]
    assert decision.phase != "failed"
    # Even retained stale failure conditions on a converged zero-replica
    # Deployment cannot poison the new admission.
    deployment = client.objects[("Deployment", "test-one")]
    deployment["status"].update(observedGeneration=deployment["metadata"]["generation"],
                                replicas=0, updatedReplicas=0, availableReplicas=0)
    assert plan_recordings(config, client, [new], states(new))["one"].run


def test_controller_durable_queue_restart_and_completion_release(config, registry, monkeypatch):
    """Exercise the full controller with real queue transactions and asynchronous pods."""
    from uuid import uuid4

    from boxmot_platform.engine.cameras import controller
    from boxmot_platform.engine.cameras import store as storage
    from psycopg.types.json import Jsonb

    create, db = registry
    store = create()
    first, second = [store.request("POST", "/api/registry/cameras", store_fixtures.camera_body(
        source_type="recording", recording_id=uuid4().hex, source_secret=None, enabled=True,
        name=name,
    ))["camera"] for name in ("Z first", "A second")]
    config = configured(config, scope=store.scope)
    client = FakeKubernetes()
    real_store = storage.RegistryStore
    monkeypatch.setattr(storage, "RegistryStore", lambda env, scope: real_store(env, scope))
    monkeypatch.setattr(controller, "KubernetesClient", lambda namespace: client)

    class Health:
        def __init__(self, *args):
            pass
        def close(self):
            pass
    monkeypatch.setattr(controller, "HealthServer", Health)

    class Polls:
        def __init__(self, callback=lambda count: None, count=1):
            self.count = count
            self.completed = 0
            self.callback = callback
        def is_set(self):
            return self.completed >= self.count
        def wait(self, seconds):
            self.completed += 1
            self.callback(self.completed)

    controller.run_controller(config, Polls())
    assert client.objects[("Deployment", f"test-{first['id']}")]["spec"]["replicas"] == 1
    assert ("Deployment", f"test-{second['id']}") not in client.objects
    assert store.request("GET", "/api/registry/cameras/" + second["id"])["camera"]["status"]["queue_position"] == 1
    # A new controller instance retains admission before any actual pod appears.
    controller.run_controller(config, Polls())
    assert ("Deployment", f"test-{second['id']}") not in client.objects
    client.converge(f"test-{first['id']}")
    client.pods = [pod(first, scope=store.scope, terminating=True)]
    run_id = "scheduler-" + uuid4().hex
    db.execute(
        "INSERT INTO boxmot_attributes.recording_runs"
        "(id,camera_id,recording_id,state,frame_count,processed_frames,fps,width,height,duration_s,settings) "
        "VALUES (%s,%s,%s,'completed',1,1,1,10,10,1,%s)",
        (run_id, first["id"], first["recording_id"], Jsonb({"processing_generation": 0})),
    )
    def observe(count):
        assert client.objects[("Deployment", f"test-{first['id']}")]["spec"]["replicas"] == 0
        if count <= 2:
            assert ("Deployment", f"test-{second['id']}") not in client.objects
            client.converge(f"test-{first['id']}")
        if count == 2:
            client.pods = []
    try:
        controller.run_controller(config, Polls(observe, count=3))
        assert client.objects[("Deployment", f"test-{second['id']}")]["spec"]["replicas"] == 1
        current = store.request("GET", "/api/registry/cameras/" + first["id"])["camera"]
        assert current["enabled"] and current["status"]["phase"] == "completed"
        assert db.execute("SELECT state FROM boxmot_attributes.recording_runs WHERE id=%s", (run_id,)).fetchone() == {
            "state": "completed",
        }
    finally:
        db.execute("DELETE FROM boxmot_attributes.recording_runs WHERE id=%s", (run_id,))
