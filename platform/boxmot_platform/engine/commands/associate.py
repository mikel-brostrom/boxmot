"""Command adapter for the cross-camera association worker."""

from pathlib import Path

import click


@click.command()
@click.option(
    "--config",
    "config_path",
    type=click.Path(exists=True, path_type=Path),
    required=True,
    help="YAML metadata queue, timing, matching and retention settings.",
)
def associate(config_path: Path) -> None:
    """Associate camera-local tracks using active ground-plane calibration."""
    from boxmot_platform.engine.association.runtime import run_association
    from boxmot_platform.engine.config.association import load_association_config

    run_association(load_association_config(config_path))
