"""Command adapter for observation viewing and optional calibration."""

from pathlib import Path

import click


@click.command()
@click.option(
    "--config",
    "config_path",
    type=click.Path(exists=True, path_type=Path),
    required=True,
    help="YAML camera services or registry, with optional OIDC, recordings, research, calibration and incidents.",
)
@click.option("--host", default="127.0.0.1", show_default=True)
@click.option("--port", type=click.IntRange(1, 65535), default=8090, show_default=True)
@click.option(
    "--database-url-env",
    default="BOXMOT_ATTRIBUTES_DATABASE_URL",
    show_default=True,
    help="Environment variable containing the PostgreSQL observation database URL.",
)
@click.option(
    "--static-dir",
    type=click.Path(path_type=Path),
    default=None,
    help="Built monitor assets; defaults to the packaged static directory.",
)
def monitor(config_path: Path, host: str, port: int, database_url_env: str, static_dir: Path | None) -> None:
    """Open Monitor, Investigate, Cameras and optional calibration and incidents."""
    from boxmot.utils.config import ConfigurationError, load_yaml_mapping
    from boxmot_platform.engine.config.cameras import RegistryConfig
    from boxmot_platform.engine.config.live import LiveConfig, MediaConfig
    from boxmot_platform.engine.config.monitor import CalibrationConfig, IncidentMonitorConfig
    from boxmot_platform.engine.config.oidc import OIDCConfig
    from boxmot_platform.engine.config.recordings import RecordingsConfig
    from boxmot_platform.engine.config.research import ResearchConfig
    from boxmot_platform.engine.monitoring.auth import OIDCAuth
    from boxmot_platform.engine.monitoring.server import MonitorGateway, create_server

    config = load_yaml_mapping(config_path)
    if "cameras" not in config or set(config) - {
        "cameras", "calibration", "registry", "live", "media", "incidents", "oidc", "recordings", "research"
    }:
        raise click.ClickException(
            "Monitor configuration requires cameras and optional "
            "registry/calibration/live/media/incidents/oidc/recordings/research settings."
        )
    try:
        auth = OIDCAuth(OIDCConfig(**config.get("oidc", {})))
    except ConfigurationError as exc:
        raise click.ClickException(str(exc)) from None
    except (TypeError, ValueError):
        raise click.ClickException("Invalid OIDC configuration.") from None
    try:
        calibration = CalibrationConfig(**config.get("calibration", {}))
        incidents = IncidentMonitorConfig(**config.get("incidents", {}))
        registry = RegistryConfig(**config.get("registry", {}))
        live = LiveConfig(**config.get("live", {}))
        media = MediaConfig(**config.get("media", {}))
        recordings = RecordingsConfig(**config.get("recordings", {}))
        research = ResearchConfig(**config.get("research", {}))
        gateway = MonitorGateway(
            config["cameras"], database_url_env=database_url_env, calibration=calibration, registry=registry,
            live=live, media=media, incidents=incidents, recordings=recordings, research=research,
        )
    except (TypeError, ValueError, ConfigurationError):
        auth.close()
        raise click.ClickException("Invalid monitor configuration or database schema.") from None
    assets = static_dir or Path(__file__).resolve().parents[1] / "monitoring" / "static"
    if not (assets / "index.html").is_file():
        gateway.close()
        auth.close()
        raise click.ClickException(
            "Monitor assets are missing. Run npm ci && npm run build in platform/frontend/monitor."
        )
    try:
        with create_server(gateway, host, port, assets, auth=auth) as server:
            click.echo(f"BoxMOT Monitor: http://{host}:{port}")
            server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        gateway.close()
        auth.close()
