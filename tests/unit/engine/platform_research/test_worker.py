"""The supervisor bounds child jobs without running inference in the controller."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
import time
from dataclasses import replace

import pytest
from boxmot_platform.engine.config.research import ResearchConfig
from boxmot_platform.engine.research import worker


class Store:
    def __init__(self, root):
        self.root = root
        self.config = ResearchConfig(enabled=True, job_timeout_seconds=1)
        self.heartbeats = []
        self.finished = []
        self.cancel = False

    def get_dataset(self, _identity, *, internal):
        assert internal
        return {"id": "b" * 64}

    def heartbeat(self, identity, worker_id, progress=None):
        self.heartbeats.append(progress)
        return not self.cancel

    def finish(self, identity, worker_id, **kwargs):
        self.finished.append(kwargs)


@pytest.fixture
def job():
    return {"id": "a" * 32, "dataset_id": "b" * 64, "kind": "materialize", "settings": {}}


def _replace_child(monkeypatch, script):
    real = subprocess.Popen
    children = []

    def child(command, **kwargs):
        assert command[1:4] == ["-m", "boxmot_platform.engine.research.worker", "--execute"]
        assert kwargs["env"]["OMP_NUM_THREADS"] == "1"
        process = real([sys.executable, "-c", script, command[-1]], **kwargs)
        children.append(process)
        return process

    monkeypatch.setattr(worker.subprocess, "Popen", child)
    return children


def test_success_is_persisted_after_child_exit(tmp_path, monkeypatch, job):
    store = Store(tmp_path)
    children = _replace_child(
        monkeypatch,
        "import pathlib,sys; p=pathlib.Path(sys.argv[1]).parent; (p/'result.json').write_text('{\"metrics\":{}}')",
    )
    worker.run_job(store, job, "worker", stop=threading.Event())
    assert store.finished == [{"state": "succeeded", "result": {"metrics": {}}}]
    assert children[0].poll() == 0


def test_deadline_kills_and_reaps_child(tmp_path, monkeypatch, job):
    store = Store(tmp_path)
    children = _replace_child(monkeypatch, "import time; time.sleep(60)")
    worker.run_job(store, job, "worker", stop=threading.Event())
    assert store.finished[0]["state"] == "failed"
    assert "time limit" in store.finished[0]["error"]
    assert children[0].poll() is not None


def test_cancellation_before_spawn_runs_no_model(tmp_path, monkeypatch, job):
    store = Store(tmp_path)
    store.cancel = True
    monkeypatch.setattr(worker.subprocess, "Popen", lambda *a, **k: pytest.fail("Cancelled job started"))
    worker.run_job(store, job, "worker", stop=threading.Event())
    assert store.finished == [{"state": "cancelled"}]


def test_artifact_quota_is_checked_before_success(tmp_path, monkeypatch, job):
    store = Store(tmp_path)
    store.config = replace(store.config, max_artifact_bytes=10)
    _replace_child(
        monkeypatch,
        "import pathlib,sys; p=pathlib.Path(sys.argv[1]).parent; (p/'result.json').write_text('{\"metrics\":{}}')",
    )
    worker.run_job(store, job, "worker", stop=threading.Event())
    assert store.finished[0]["state"] == "failed"
    assert "storage is full" in store.finished[0]["error"]


def test_message_reader_rejects_non_object_and_oversize(tmp_path, monkeypatch):
    path = tmp_path / "request.json"
    path.write_text("[]", encoding="utf-8")
    with pytest.raises(ValueError, match="mapping"):
        worker.read_message(path)
    monkeypatch.setattr(worker, "_MAX_MESSAGE_BYTES", 4)
    path.write_text(json.dumps({"large": "document"}), encoding="utf-8")
    with pytest.raises(ValueError, match="size limit"):
        worker.read_message(path)


def test_cancellation_stops_running_child_and_its_process_group(tmp_path, monkeypatch, job):
    store = Store(tmp_path)
    store.config = replace(store.config, job_timeout_seconds=20)
    script = (
        "import subprocess,sys,time,pathlib,signal; "
        "child=subprocess.Popen([sys.executable,'-c','import time; time.sleep(60)']); "
        "pathlib.Path(sys.argv[1]).with_name('child.pid').write_text(str(child.pid)); "
        "signal.signal(signal.SIGTERM,lambda *a:(child.wait(timeout=3),sys.exit(0))); time.sleep(60)"
    )
    children = _replace_child(monkeypatch, script)
    original = store.heartbeat

    def cancel_after_start(*args, **kwargs):
        if (tmp_path / "jobs" / job["id"] / "child.pid").exists():
            store.cancel = True
        return original(*args, **kwargs)

    store.heartbeat = cancel_after_start
    worker.run_job(store, job, "worker", stop=threading.Event())
    assert store.finished[0]["state"] == "cancelled"
    pid = int((tmp_path / "jobs" / job["id"] / "child.pid").read_text())
    with pytest.raises(ProcessLookupError):
        os.kill(pid, 0)
    assert children[0].poll() is not None


def test_retained_prior_job_artifacts_count_against_capacity(tmp_path, monkeypatch, job):
    store = Store(tmp_path)
    store.config = replace(store.config, max_artifact_bytes=4096)
    previous = tmp_path / "jobs" / ("c" * 32)
    previous.mkdir(parents=True)
    (previous / "artifact.bin").write_bytes(b"x" * 4096)
    monkeypatch.setattr(worker.subprocess, "Popen", lambda *a, **k: pytest.fail("Full storage started compute"))
    worker.run_job(store, job, "worker", stop=threading.Event())
    assert store.finished[0]["error"] == "Research artifact storage is full."


def test_worker_health_pulses_while_compute_runs_and_stops_cleanly(tmp_path, monkeypatch, job):
    store = Store(tmp_path)
    store.claim = lambda worker_id: job
    seen = []

    def run_job(*args, **kwargs):
        path = tmp_path / "worker-health.json"
        deadline = time.monotonic() + 2
        while not path.exists() and time.monotonic() < deadline:
            time.sleep(0.01)
        seen.append(worker.read_message(path)["status"])

    monkeypatch.setattr(worker, "run_job", run_job)
    monkeypatch.setattr(worker, "sync_pending", lambda *a, **k: None)
    worker.run_worker(store, once=True)
    assert seen == ["running"]
    assert worker.read_message(tmp_path / "worker-health.json")["status"] == "stopped"


def test_tuning_progress_counts_only_completed_valid_trial_reports(tmp_path):
    root = tmp_path / "outputs/ray/experiment/bytetrack_1"
    for name, value in (("trial_one", '{"done":true}\n'), ("trial_two", '{"done":false}\n{"partial":')):
        directory = root / name
        directory.mkdir(parents=True)
        (directory / "result.json").write_text(value, encoding="utf-8")
    assert worker._tuning_progress(tmp_path, 2) == {
        "stage": "tuning",
        "completed": 1,
        "total": 2,
        "fraction": 0.5,
    }
