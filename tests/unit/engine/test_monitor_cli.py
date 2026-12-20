"""Monitor authentication is opt-in and validated before database startup."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml
from boxmot_platform.engine.commands.monitor import monitor
from boxmot_platform.engine.monitoring import auth, server
from click.testing import CliRunner

from boxmot.utils.config import ConfigurationError


def test_monitor_without_oidc_keeps_open_mode(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    events = []

    class Authentication:
        def __init__(self, config):
            assert config.enabled is False
            events.append("auth")

        def close(self):
            events.append("auth closed")

    class Gateway:
        def __init__(self, cameras, **kwargs):
            assert cameras == {"north": "http://north:8080"}
            events.append("gateway")

        def close(self):
            events.append("gateway closed")

    class Server:
        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

        def serve_forever(self):
            events.append("serving")

    def create_server(gateway, host, port, assets, *, auth):
        assert isinstance(auth, Authentication)
        assert isinstance(gateway, Gateway)
        return Server()

    monkeypatch.setattr(auth, "OIDCAuth", Authentication)
    monkeypatch.setattr(server, "MonitorGateway", Gateway)
    monkeypatch.setattr(server, "create_server", create_server)
    config = tmp_path / "monitor.yaml"
    config.write_text(yaml.safe_dump({"cameras": {"north": "http://north:8080"}}))
    (tmp_path / "index.html").write_text("Monitor")
    result = CliRunner().invoke(monitor, ["--config", str(config), "--static-dir", str(tmp_path)])
    assert result.exit_code == 0, result.output
    assert events == ["auth", "gateway", "serving", "gateway closed", "auth closed"]


@pytest.mark.parametrize("oidc", [{"enabled": True}, {"enabled": "true"}, {"unexpected": True}])
def test_invalid_oidc_never_starts_database(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, oidc: dict
) -> None:
    def unexpected_gateway(*_args, **_kwargs):
        raise AssertionError("Invalid OIDC reached the database")

    monkeypatch.setattr(server, "MonitorGateway", unexpected_gateway)
    config = tmp_path / "monitor.yaml"
    config.write_text(yaml.safe_dump({"cameras": {"north": "http://north:8080"}, "oidc": oidc}))
    result = CliRunner().invoke(monitor, ["--config", str(config)])
    assert result.exit_code == 1
    assert "oidc" in result.output.lower()
    assert "database" not in result.output


def test_oidc_resources_close_when_gateway_configuration_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    closed = []
    monkeypatch.setattr(auth, "OIDCAuth", lambda _config: SimpleNamespace(close=lambda: closed.append(True)))

    def invalid_gateway(*_args, **_kwargs):
        raise ConfigurationError("private database details")

    monkeypatch.setattr(server, "MonitorGateway", invalid_gateway)
    config = tmp_path / "monitor.yaml"
    config.write_text(yaml.safe_dump({"cameras": {"north": "http://north:8080"}}))
    result = CliRunner().invoke(monitor, ["--config", str(config)])
    assert result.exit_code == 1
    assert "private database details" not in result.output
    assert closed == [True]
