"""Schema admission and migration decisions do not silently upgrade active clients."""

from __future__ import annotations

from contextlib import nullcontext
from types import SimpleNamespace

import pytest
from boxmot_platform.attributes.database import SCHEMA_VERSION, ensure_schema

from boxmot.utils.config import ConfigurationError


class SchemaConnection:
    def __init__(self, version):
        self.version = version
        self.statements = []

    def transaction(self):
        return nullcontext()

    def execute(self, statement, **_kwargs):
        self.statements.append(statement)
        return SimpleNamespace(fetchone=lambda: {"version": self.version} if self.version is not None else None)


@pytest.mark.parametrize("version", [6, 7, 8])
def test_active_old_clients_are_rejected_without_running_migrations(version):
    db = SchemaConnection(f"boxmot_attributes:{version}")
    with pytest.raises(ConfigurationError, match="stream-db upgrade"):
        ensure_schema(db)
    assert not any("CREATE TABLE" in sql or "ALTER TABLE" in sql for sql in db.statements)


def test_explicit_v6_upgrade_applies_incidents_then_capture_backend():
    db = SchemaConnection("boxmot_attributes:6")
    ensure_schema(db, upgrade=True)
    migrations = [sql for sql in db.statements if "CREATE TABLE" in sql]
    assert len(migrations) == 1
    assert "CREATE TABLE boxmot_attributes.incidents" in migrations[0]
    assert "CREATE TABLE boxmot_attributes.incident_zones" in migrations[0]
    assert "DROP " not in migrations[0] and "ALTER TABLE" not in migrations[0]
    assert "boxmot_attributes:7" in migrations[0]
    assert SCHEMA_VERSION in db.statements[-1]
    assert "ADD COLUMN capture_backend" in db.statements[-2]
    assert "ADD COLUMN recording_id" in db.statements[-1]


def test_explicit_v7_upgrade_adds_capture_backend_and_recorded_sources():
    db = SchemaConnection("boxmot_attributes:7")
    ensure_schema(db, upgrade=True)
    migrations = [sql for sql in db.statements if "COMMENT ON SCHEMA" in sql]
    assert len(migrations) == 2
    assert "ADD COLUMN capture_backend TEXT NOT NULL DEFAULT 'ffmpeg'" in migrations[0]
    assert "CHECK (capture_backend IN ('ffmpeg','gstreamer'))" in migrations[0]
    assert "DROP " not in migrations[0] and "CREATE TABLE" not in migrations[0]
    assert "ADD COLUMN recording_id" in migrations[1]
    assert SCHEMA_VERSION in migrations[1]


def test_explicit_v8_upgrade_only_adds_recorded_sources():
    db = SchemaConnection("boxmot_attributes:8")
    ensure_schema(db, upgrade=True)
    migrations = [sql for sql in db.statements if "COMMENT ON SCHEMA" in sql]
    assert len(migrations) == 1
    assert "ALTER COLUMN source_secret DROP NOT NULL" in migrations[0]
    assert "ADD COLUMN source_type TEXT NOT NULL DEFAULT 'network'" in migrations[0]
    assert "ADD COLUMN recording_id" in migrations[0]
    assert "CREATE TABLE" not in migrations[0]
    assert SCHEMA_VERSION in migrations[0]


@pytest.mark.parametrize("version", [1, 2, 3, 4, 5])
def test_older_versions_apply_each_remaining_schema_upgrade(version):
    db = SchemaConnection(f"boxmot_attributes:{version}")
    ensure_schema(db, upgrade=True)
    migrations = [sql for sql in db.statements if "COMMENT ON SCHEMA" in sql]
    assert len(migrations) == 9 - version
    for next_version, sql in enumerate(migrations, start=version + 1):
        assert f"boxmot_attributes:{next_version}'" in sql


def test_current_and_unknown_versions_do_not_run_ddl():
    current = SchemaConnection(SCHEMA_VERSION)
    ensure_schema(current)
    assert not any("CREATE TABLE" in sql for sql in current.statements)
    with pytest.raises(ConfigurationError):
        ensure_schema(SchemaConnection("unknown"), upgrade=True)
