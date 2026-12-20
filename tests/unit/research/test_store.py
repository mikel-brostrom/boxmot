"""Durable research versions, request idempotency, admission and worker fencing."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from uuid import uuid4

import pytest
from boxmot_platform.engine.config.recordings import RecordingsConfig
from boxmot_platform.engine.config.research import ResearchConfig
from boxmot_platform.recordings.store import RecordingStore
from boxmot_platform.research import store as storage
from boxmot_platform.research.store import ResearchConflict, ResearchStore, initialize_schema

from tests.unit.research.test_datasets import dataset_body, recording


@pytest.fixture
def research(attribute_database, tmp_path):
    initialize_schema("BOXMOT_ATTRIBUTES_DATABASE_URL")
    recordings = RecordingStore(RecordingsConfig(enabled=True, root=str(tmp_path / "recordings")))
    stores = []

    def create(**settings):
        value = ResearchStore(ResearchConfig(enabled=True, **settings), recordings,
                              "test-" + uuid4().hex, "BOXMOT_ATTRIBUTES_DATABASE_URL")
        stores.append(value)
        return value

    yield create, recordings, attribute_database
    for value in stores:
        value.close()
        for table in ("requests", "profiles", "jobs", "datasets"):
            attribute_database.execute(f"DELETE FROM boxmot_research.{table} WHERE scope=%s", (value.scope,))


def register(store, recordings, *, ground_truth="1,1,1,2,3,4,1,1,1", split="train", color="red"):
    source = recording(recordings, color=color)
    return store.create_dataset(dataset_body(source["id"], ground_truth=ground_truth, split=split))


def job_body(dataset, **updates):
    return {"dataset_id": dataset["id"], "kind": "materialize", "split": "train", **updates}


def complete_materialization(store, dataset):
    job = store.create_job(job_body(dataset))
    claimed = store.claim("worker")
    assert claimed["id"] == job["id"]
    assert store.finish(job["id"], "worker", result={"build_id": "a" * 64})
    return job


def test_construction_and_status_do_not_require_database(recordings, monkeypatch):
    monkeypatch.setattr(storage, "connect", lambda *_: pytest.fail("Construction must not connect"))
    store = ResearchStore(ResearchConfig(), recordings, "default", "MISSING_ENV")
    assert store.status()["enabled"] is False
    assert "bytetrack" in store.status()["trackers"]
    assert "eagermot" not in store.status()["trackers"]
    assert not store.root.exists()
    store.close()
    with pytest.raises(ResearchConflict):
        store.list_jobs()


@pytest.fixture
def recordings(tmp_path):
    return RecordingStore(RecordingsConfig(enabled=True, root=str(tmp_path / "uploads")))


def test_schema_initialization_is_explicit_idempotent_and_independent(research):
    create, _, db = research
    initialize_schema("BOXMOT_ATTRIBUTES_DATABASE_URL")
    assert db.execute("SELECT obj_description(oid,'pg_namespace') AS version FROM pg_namespace "
                      "WHERE nspname='boxmot_research'").fetchone()["version"] == "boxmot_research:1"
    assert create().list_jobs() == []


def test_dataset_registration_deduplicates_content_and_versions_annotations(research):
    create, recordings, _ = research
    store = create()
    first = register(store, recordings)
    same = register(store, recordings)
    changed = register(store, recordings, ground_truth="")
    assert first["id"] == same["id"]
    assert first["version"] == same["version"] == 1
    assert changed["version"] == 2
    assert first["id"] != changed["id"]
    assert len(store.list_datasets()) == 2
    assert "path" not in first
    assert store.get_dataset(first["id"], internal=True)["path"].endswith(first["id"])
    assert store.references_recording(first["sequences"][0]["recording_id"])


def test_dataset_requests_are_idempotent_and_reject_key_reuse(research):
    create, recordings, _ = research
    store = create()
    source = recording(recordings)
    body = {**dataset_body(source["id"]), "request_id": "request-1"}
    first = store.create_dataset(body)
    assert store.create_dataset(body) == first
    with pytest.raises(ResearchConflict, match="different settings"):
        store.create_dataset({**body, "name": "changed"})
    assert len(store.list_datasets()) == 1


def test_dataset_quota_and_failed_registration_cleanup(research):
    create, recordings, _ = research
    store = create(max_datasets=1)
    register(store, recordings)
    with pytest.raises(ResearchConflict, match="capacity"):
        register(store, recordings, color="blue")
    assert len(store.list_datasets()) == 1
    assert len(list((store.root / "datasets").iterdir())) == 1


def test_scope_cannot_read_other_datasets_jobs_or_cancel_them(research):
    create, recordings, _ = research
    owner, other = create(), create()
    dataset = register(owner, recordings)
    job = owner.create_job(job_body(dataset))
    assert other.list_datasets() == other.list_jobs() == []
    for method, identity in ((other.get_dataset, dataset["id"]), (other.get_job, job["id"]),
                             (other.cancel_job, job["id"])):
        with pytest.raises(KeyError):
            method(identity)
    assert not other.references_recording(dataset["sequences"][0]["recording_id"])


def test_queue_dedup_fifo_cancel_and_single_admission(research):
    create, recordings, _ = research
    store = create()
    dataset = register(store, recordings)
    first = store.create_job(job_body(dataset, request_id="first"))
    assert store.create_job(job_body(dataset, tracker="strongsort", seed=42, request_id="retry"))["id"] == first["id"]
    second_dataset = register(store, recordings, color="blue")
    second = store.create_job(job_body(second_dataset, tracker="ocsort"))
    with ThreadPoolExecutor(max_workers=2) as pool:
        claimed = list(pool.map(store.claim, ("worker-a", "worker-b")))
    assert sum(item is not None for item in claimed) == 1
    assert next(item for item in claimed if item)["id"] == first["id"]
    assert store.cancel_job(second["id"])["state"] == "cancelled"
    assert store.claim("worker-c") is None
    assert store.cancel_job(first["id"])["state"] == "cancelling"
    assert not store.heartbeat(first["id"], "worker-a")
    owner = "worker-a" if claimed[0] else "worker-b"
    assert store.finish(first["id"], owner, result={"should_not_publish": True})
    finished = store.get_job(first["id"])
    assert finished["state"] == "cancelled"
    assert finished["result"] == {}


def test_expired_worker_interrupted_and_stale_owner_cannot_write(research):
    create, recordings, db = research
    store = create()
    dataset = register(store, recordings)
    first = store.create_job(job_body(dataset))
    second_dataset = register(store, recordings, color="blue")
    second = store.create_job(job_body(second_dataset, tracker="ocsort"))
    assert store.claim("old")["id"] == first["id"]
    db.execute("UPDATE boxmot_research.jobs SET heartbeat_at=CURRENT_TIMESTAMP-INTERVAL '1 hour' "
               "WHERE scope=%s AND id=%s", (store.scope, first["id"]))
    assert store.claim("new")["id"] == second["id"]
    assert store.get_job(first["id"])["state"] == "interrupted"
    assert not store.heartbeat(first["id"], "old")
    assert not store.finish(first["id"], "old", result={"late": True})
    assert not store.finish(second["id"], "old")
    assert store.heartbeat(second["id"], "new", {"fraction": 0.5, "stage": "materialize"})
    assert store.get_job(second["id"])["progress"]["fraction"] == 0.5


def test_evaluation_requires_gt_and_matching_completed_cache(research):
    create, recordings, _ = research
    store = create()
    unannotated = register(store, recordings, ground_truth=None)
    cached = complete_materialization(store, unannotated)
    with pytest.raises(ValueError, match="ground truth"):
        store.create_job(job_body(unannotated, kind="evaluate", materialization_job_id=cached["id"]))
    dataset = register(store, recordings)
    with pytest.raises(ValueError, match="completed materialization"):
        store.create_job(job_body(dataset, kind="evaluate"))
    with pytest.raises(ValueError, match="completed materialization"):
        store.create_job(job_body(dataset, kind="evaluate", materialization_job_id=cached["id"]))
    materialization = complete_materialization(store, dataset)
    evaluation = store.create_job(job_body(dataset, kind="evaluate", materialization_job_id=materialization["id"]))
    assert evaluation["state"] == "queued"
    assert evaluation["settings"]["materialization_job_id"] == materialization["id"]


@pytest.mark.parametrize("updates", [
    {"kind": []}, {"split": {}}, {"split": "../train"}, {"tracker": "eagermot"},
    {"experiment": "../../evil"}, {"seed": True}, {"seed": -1}, {"n_trials": 101},
    {"kind": "tune", "split": "test"}, {"device": "0"}, {"request_id": "../escape"},
])
def test_job_rejects_untrusted_execution_fields_before_db(recordings, updates):
    store = ResearchStore(ResearchConfig(), recordings, "default", "MISSING_ENV")
    with pytest.raises(ValueError):
        store.create_job(job_body({"id": "a" * 64}, **updates))


def test_job_capacity_and_idempotent_request_conflict(research):
    create, recordings, _ = research
    store = create(max_pending_jobs=1)
    dataset = register(store, recordings)
    first = store.create_job(job_body(dataset, request_id="one"))
    with pytest.raises(ResearchConflict, match="different settings"):
        store.create_job(job_body(dataset, tracker="ocsort", request_id="one"))
    another_dataset = register(store, recordings, color="blue")
    with pytest.raises(ResearchConflict, match="capacity"):
        store.create_job(job_body(another_dataset, tracker="ocsort"))
    assert store.create_job(job_body(dataset, request_id="two"))["id"] == first["id"]


def test_profiles_require_successful_evaluation_are_versioned_and_idempotent(research):
    create, recordings, _ = research
    store = create()
    dataset = register(store, recordings)
    materialization = complete_materialization(store, dataset)
    with pytest.raises(ValueError, match="successful evaluation"):
        store.create_profile({"job_id": materialization["id"], "name": "entrance"})
    evaluation = store.create_job(job_body(dataset, kind="evaluate", materialization_job_id=materialization["id"]))
    store.claim("worker")
    profile = {"tracker": "bytetrack", "tracker_parameters": {"track_thresh": 0.6}}
    assert store.finish(evaluation["id"], "worker", result={"profile": profile})
    saved = store.create_profile({"job_id": evaluation["id"], "name": "entrance", "request_id": "save-1"})
    assert saved["settings"] == profile
    assert store.create_profile({"job_id": evaluation["id"], "name": "entrance"}) == saved
    assert store.list_profiles() == [saved]
    assert saved["version"] == 1


def test_mlflow_retry_does_not_repeat_compute_or_mutate_metrics(research):
    create, recordings, _ = research
    store = create()
    dataset = register(store, recordings)
    job = store.create_job(job_body(dataset))
    store.claim("worker")
    store.finish(job["id"], "worker", result={"metrics": {"frames": 2}, "mlflow": {"state": "pending"}})
    assert store.pending_mlflow_jobs()[0]["id"] == job["id"]
    store.update_mlflow(job["id"], {"state": "synced", "run_id": "mlflow-1"})
    assert store.pending_mlflow_jobs() == []
    assert store.get_job(job["id"])["result"]["metrics"] == {"frames": 2}
    assert store.claim("another-worker") is None


def test_result_and_progress_budgets(research):
    create, recordings, _ = research
    store = create()
    dataset = register(store, recordings)
    job = store.create_job(job_body(dataset))
    store.claim("worker")
    with pytest.raises(ValueError, match="progress"):
        store.heartbeat(job["id"], "worker", {"message": "x" * 20000})
    with pytest.raises(ValueError, match="result"):
        store.finish(job["id"], "worker", result={"data": "x" * (1024**2)})
    assert store.get_job(job["id"])["state"] == "running"


def test_failed_job_can_be_explicitly_retried_without_replaying_old_request(research):
    create, recordings, _ = research
    store = create()
    dataset = register(store, recordings)
    body = job_body(dataset, request_id="first")
    failed = store.create_job(body)
    store.claim("worker")
    assert store.finish(failed["id"], "worker", state="failed", error="Invalid\nmodel\tconfiguration")
    assert store.create_job(body)["id"] == failed["id"]
    retry = store.create_job({**body, "request_id": "retry"})
    assert retry["id"] != failed["id"]
    assert retry["state"] == "queued"
    assert store.get_job(failed["id"])["error"] == "Invalid model configuration"


def test_successful_materializations_reuse_across_trackers_and_seeds(research):
    create, recordings, _ = research
    store = create()
    dataset = register(store, recordings)
    cached = complete_materialization(store, dataset)
    reused = store.create_job(job_body(dataset, tracker="strongsort", seed=42))
    assert reused["id"] == cached["id"]
    assert reused["state"] == "succeeded"
    assert store.claim("worker") is None


def test_profile_versions_retain_each_jobs_settings(research):
    create, recordings, _ = research
    store = create()
    dataset = register(store, recordings)
    cached = complete_materialization(store, dataset)
    versions = []
    for seed, threshold in ((0, 0.6), (1, 0.7)):
        job = store.create_job(job_body(dataset, kind="evaluate", materialization_job_id=cached["id"], seed=seed))
        store.claim("worker")
        store.finish(job["id"], "worker", result={"profile": {"tracker_parameters": {"track_thresh": threshold}}})
        versions.append(store.create_profile({"job_id": job["id"], "name": "entrance"}))
    assert [item["version"] for item in versions] == [1, 2]
    assert versions[0]["settings"]["tracker_parameters"]["track_thresh"] == 0.6
    assert versions[1]["settings"]["tracker_parameters"]["track_thresh"] == 0.7


def test_post_cancel_finish_does_not_publish_success_even_if_child_finished_first(research):
    create, recordings, _ = research
    store = create()
    dataset = register(store, recordings)
    job = store.create_job(job_body(dataset))
    store.claim("worker")
    store.cancel_job(job["id"])
    assert store.finish(job["id"], "worker", state="succeeded", result={"build_id": "a" * 64})
    assert store.get_job(job["id"])["state"] == "cancelled"
    assert store.get_job(job["id"])["result"] == {}


def test_metadata_storage_rejects_symlink_before_linking_frames(research, tmp_path):
    create, recordings, _ = research
    store = create()
    outside = tmp_path / "outside"
    outside.mkdir()
    (recordings.root / ".research").symlink_to(outside, target_is_directory=True)
    with pytest.raises(ValueError, match="symbolic links"):
        register(store, recordings)
    assert list(outside.iterdir()) == []


def test_small_trial_budget_does_not_block_materialization_or_evaluation(research):
    create, recordings, _ = research
    store = create(max_trials=2)
    dataset = register(store, recordings)
    cached = complete_materialization(store, dataset)
    evaluation = store.create_job(job_body(dataset, kind="evaluate", materialization_job_id=cached["id"]))
    assert "n_trials" not in evaluation["settings"]
    tune = store.create_job(job_body(dataset, kind="tune", materialization_job_id=cached["id"]))
    assert tune["settings"]["n_trials"] == 2


def test_mlflow_retry_order_does_not_starve_new_results(research):
    create, recordings, _ = research
    store = create()
    jobs = []
    for color in ("red", "blue"):
        dataset = register(store, recordings, color=color)
        job = store.create_job(job_body(dataset))
        store.claim("worker")
        store.finish(job["id"], "worker", result={"mlflow": {"state": "pending"}})
        jobs.append(job)
    store.update_mlflow(jobs[0]["id"], {"state": "pending", "last_attempt_at": 10.0})
    assert store.pending_mlflow_jobs(limit=1)[0]["id"] == jobs[1]["id"]
    store.update_mlflow(jobs[1]["id"], {"state": "pending", "last_attempt_at": 20.0})
    assert store.pending_mlflow_jobs(limit=1)[0]["id"] == jobs[0]["id"]
