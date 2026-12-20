"""Command adapters for the independent, optional research worker."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import click


@click.group()
def research() -> None:
    """Manage research storage and process queued experiments outside camera workers."""


def _settings(config_path: Path) -> tuple[Any, Any, Any]:
    """Read the same trusted configuration as the monitor."""
    from boxmot.utils.config import ConfigurationError, load_yaml_mapping
    from boxmot_platform.engine.config.cameras import RegistryConfig
    from boxmot_platform.engine.config.recordings import RecordingsConfig
    from boxmot_platform.engine.config.research import ResearchConfig

    try:
        document = load_yaml_mapping(config_path)
        registry = RegistryConfig(**document.get("registry", {}))
        recordings = RecordingsConfig(**document.get("recordings", {}))
        settings = ResearchConfig(**document.get("research", {}))
        if not (registry.enabled and recordings.enabled and settings.enabled):
            raise ValueError("Research requires enabled registry, recordings and research settings.")
    except (TypeError, ValueError, ConfigurationError):
        raise click.ClickException("Invalid or disabled research configuration.") from None
    return registry, recordings, settings


def _options(function: Any) -> Any:
    """Share trusted configuration and database environment selection."""
    function = click.option(
        "--database-url-env", default="BOXMOT_ATTRIBUTES_DATABASE_URL", show_default=True,
        help="Environment variable containing the PostgreSQL URL.",
    )(function)
    return click.option(
        "--config", "config_path", required=True, type=click.Path(exists=True, path_type=Path),
    )(function)


@research.command("init")
@_options
@click.option("--wait-seconds", type=click.IntRange(0, 300), default=0, show_default=True)
def initialize(config_path: Path, database_url_env: str, wait_seconds: int) -> None:
    """Create the additive research schema without changing camera tables."""
    from psycopg import OperationalError

    from boxmot_platform.research.store import initialize_schema

    _settings(config_path)
    deadline = time.monotonic() + wait_seconds
    while True:
        try:
            initialize_schema(database_url_env)
            break
        except OperationalError:
            if time.monotonic() >= deadline:
                raise click.ClickException("Research database is unavailable.") from None
            time.sleep(min(2, max(0, deadline - time.monotonic())))
    click.echo("Research schema is ready.")


@research.command("worker")
@_options
@click.option("--once", is_flag=True, help="Handle at most one job, then exit.")
@click.option("--poll-seconds", type=click.FloatRange(0.1, 60), default=2.0, show_default=True)
def worker(config_path: Path, database_url_env: str, once: bool, poll_seconds: float) -> None:
    """Run one bounded research job at a time; camera processing stays independent."""
    from boxmot_platform.engine.research.worker import run_worker
    from boxmot_platform.recordings.store import RecordingStore
    from boxmot_platform.research.store import ResearchStore

    registry, recordings, settings = _settings(config_path)
    store = ResearchStore(
        settings, RecordingStore(recordings), scope=registry.scope, database_url_env=database_url_env,
    )
    try:
        run_worker(store, once=once, poll_seconds=poll_seconds)
    except KeyboardInterrupt:
        pass
    finally:
        store.close()


@research.command("health")
@click.option("--config", "config_path", required=True, type=click.Path(exists=True, path_type=Path))
def health(config_path: Path) -> None:
    """Check the worker heartbeat without opening the database or loading models."""
    registry, recordings, _settings_value = _settings(config_path)
    path = Path(recordings.root) / ".research" / registry.scope / "worker-health.json"
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
        if time.time() - path.stat().st_mtime > 15 or value.get("status") != "running":
            raise ValueError("Stale worker heartbeat.")
    except (OSError, ValueError, AttributeError):
        raise click.ClickException("Research worker is not ready.") from None
