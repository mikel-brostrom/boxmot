"""The tracking library and the platform expose independent command lines."""

from __future__ import annotations

import ast
import importlib
from pathlib import Path

import click
import pytest
from boxmot_platform.engine import cli
from click.testing import CliRunner

from boxmot.engine.cli import boxmot


def test_core_never_advertises_platform_commands() -> None:
    context = click.Context(boxmot)
    for name in ("stream", "stream-db", "stream-outputs", "monitor", "cameras", "associate"):
        assert boxmot.get_command(context, name) is None
    assert "track" in boxmot.list_commands(context)


def test_platform_root_help_keeps_command_imports_lazy(monkeypatch: pytest.MonkeyPatch) -> None:
    def unexpected_import(name: str):
        raise AssertionError(f"Root help imported {name}")

    monkeypatch.setattr(cli.importlib, "import_module", unexpected_import)
    result = CliRunner().invoke(cli.platform, ["--help"])
    assert result.exit_code == 0, result.output
    assert "stream" in result.output
    assert "eval" not in cli.platform.list_commands(click.Context(cli.platform))


@pytest.mark.parametrize(
    "name", ("cameras", "associate", "monitor", "research", "stream", "stream-db", "stream-outputs"),
)
def test_platform_command_help(name: str) -> None:
    result = CliRunner().invoke(cli.platform, [name, "--help"])
    assert result.exit_code == 0, result.output


def test_platform_import_errors_are_not_hidden(monkeypatch: pytest.MonkeyPatch) -> None:
    def broken_import(name: str):
        raise ModuleNotFoundError("missing platform dependency")

    monkeypatch.setattr(importlib, "import_module", broken_import)
    with pytest.raises(ModuleNotFoundError, match="missing platform dependency"):
        cli.platform.get_command(click.Context(cli.platform), "stream")


def test_core_source_has_no_platform_imports() -> None:
    root = Path(__file__).resolve().parents[3] / "boxmot"
    violations = []
    for path in root.rglob("*.py"):
        for node in ast.walk(ast.parse(path.read_text())):
            modules = []
            if isinstance(node, ast.Import):
                modules = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom):
                modules = [node.module or ""]
            if any(name == "boxmot_platform" or name.startswith("boxmot_platform.") for name in modules):
                violations.append(str(path.relative_to(root)))
    assert not violations
