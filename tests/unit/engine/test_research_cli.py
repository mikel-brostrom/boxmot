"""Research commands use validated monitor settings and explicit initialization."""

from __future__ import annotations

import json
import os
import time

import pytest
import yaml
from boxmot_platform.engine.commands import research
from boxmot_platform.research import store
from click.testing import CliRunner


@pytest.fixture
def config(tmp_path):
    path = tmp_path / "monitor.yaml"
    path.write_text(yaml.safe_dump({
        "cameras": {}, "registry": {"enabled": True, "scope": "research-test", "resource_prefix": "test"},
        "recordings": {"enabled": True, "root": str(tmp_path / "recordings")},
        "research": {"enabled": True},
    }))
    return path


def test_init_is_explicit_and_never_opens_camera_schema(config, monkeypatch):
    calls = []
    monkeypatch.setattr(store, "initialize_schema", lambda name: calls.append(name))
    result = CliRunner().invoke(research.research, ["init", "--config", str(config), "--database-url-env", "TEST_DB"])
    assert result.exit_code == 0, result.output
    assert calls == ["TEST_DB"]


def test_disabled_research_does_not_initialize_storage(config, monkeypatch):
    config.write_text(yaml.safe_dump({"research": {"enabled": False}}))
    monkeypatch.setattr(store, "initialize_schema", lambda *_: pytest.fail("Disabled research initialized storage"))
    result = CliRunner().invoke(research.research, ["init", "--config", str(config)])
    assert result.exit_code == 1
    assert "disabled" in result.output


def test_health_checks_worker_heartbeat_without_database(config, monkeypatch):
    monkeypatch.setattr(store, "connect", lambda *_: pytest.fail("Health must not connect to the database"))
    options = ["health", "--config", str(config)]
    runner = CliRunner()
    assert runner.invoke(research.research, options).exit_code == 1
    path = config.parent / "recordings/.research/research-test/worker-health.json"
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps({"status": "running"}))
    assert runner.invoke(research.research, options).exit_code == 0
    os.utime(path, (time.time() - 20, time.time() - 20))
    assert runner.invoke(research.research, options).exit_code == 1
    path.write_text(json.dumps({"status": "stopped"}))
    assert runner.invoke(research.research, options).exit_code == 1
