"""Opt-in PostgreSQL fixtures shared by attribute and engine contracts."""

from __future__ import annotations

import importlib
import os
from collections.abc import Iterator
from typing import Any

import pytest


def pytest_configure(config: pytest.Config) -> None:
    """Make database coverage mandatory in CI and release gates that request it."""
    if os.environ.get("BOXMOT_REQUIRE_POSTGRES_TESTS") != "1":
        return
    if not os.environ.get("BOXMOT_TEST_POSTGRES_URL"):
        raise pytest.UsageError("Required PostgreSQL tests need BOXMOT_TEST_POSTGRES_URL.")
    for dependency in ("psycopg", "httpx", "jsonschema", "referencing"):
        try:
            importlib.import_module(dependency)
        except ImportError as error:
            raise pytest.UsageError(
                f"Required PostgreSQL/attribute tests need {dependency}; install the platform dependency group."
            ) from error


@pytest.fixture
def attribute_database(monkeypatch: pytest.MonkeyPatch) -> Iterator[Any]:
    """Use a test database and remove only runs created by this test."""
    url = os.environ.get("BOXMOT_TEST_POSTGRES_URL")
    if not url:
        pytest.skip("Set BOXMOT_TEST_POSTGRES_URL to run PostgreSQL attribute tests.")
    import psycopg
    from psycopg.rows import dict_row

    from boxmot_platform.attributes.spool import AttributeSpool

    monkeypatch.setenv("BOXMOT_ATTRIBUTES_DATABASE_URL", url)
    run_ids: list[str] = []
    initialize = AttributeSpool.__init__

    def record_run(self: AttributeSpool, config: Any, run_id: str, **kwargs: Any) -> None:
        """Track this test's run IDs without affecting concurrent pytest workers."""
        run_ids.append(run_id)
        initialize(self, config, run_id, **kwargs)

    monkeypatch.setattr(AttributeSpool, "__init__", record_run)
    with psycopg.connect(url, autocommit=True, row_factory=dict_row, connect_timeout=5) as connection:
        # These contracts exercise database-wide ownership, retention policy
        # and transactional schema upgrades. Serialize only PostgreSQL tests
        # when xdist workers share a database; other tests remain parallel.
        # A session lock survives the explicit rollbacks used by migration
        # tests and is released when this fixture connection closes.
        connection.execute("SELECT pg_advisory_lock(1112821588,1)")
        try:
            yield connection
        finally:
            if run_ids:
                connection.execute("DELETE FROM boxmot_attributes.runs WHERE run_id = ANY(%s)", (run_ids,))
