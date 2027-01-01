"""Command adapter for platform-managed camera workloads."""

from pathlib import Path

import click


@click.command()
@click.option(
    "--config",
    "config_path",
    type=click.Path(exists=True, path_type=Path),
    required=True,
    help="Administrator-authored registry controller and camera workload template YAML.",
)
def cameras(config_path: Path) -> None:
    """Reconcile registered cameras into namespace-scoped Kubernetes workloads."""
    from boxmot_platform.engine.cameras.controller import load_controller_config, run_controller

    run_controller(load_controller_config(config_path))
