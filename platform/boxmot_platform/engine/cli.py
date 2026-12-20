"""Independent command entrypoint for BoxMOT platform operations."""

from __future__ import annotations

import importlib

import click

_COMMANDS = {
    "cameras": ("cameras", "cameras", "Reconcile registered camera workloads in Kubernetes"),
    "associate": ("associate", "associate", "Associate tracks across calibrated cameras"),
    "monitor": ("monitor", "monitor", "Inspect deployed cameras and sampled history"),
    "research": ("research", "research", "Initialize and run optional research jobs"),
    "stream": ("stream", "stream", "Supervise a continuous network camera"),
    "stream-db": ("stream", "stream_db", "Maintain stream attribute storage"),
    "stream-outputs": ("stream", "stream_outputs", "Maintain camera output files"),
}


class PlatformGroup(click.Group):
    """Load only the selected platform adapter, keeping root help lightweight."""

    def list_commands(self, ctx: click.Context) -> list[str]:
        return list(_COMMANDS)

    def get_command(self, ctx: click.Context, cmd_name: str) -> click.Command | None:
        if cmd_name not in _COMMANDS:
            return None
        module, attribute, _ = _COMMANDS[cmd_name]
        return getattr(importlib.import_module(f"boxmot_platform.engine.commands.{module}"), attribute)

    def format_commands(self, ctx: click.Context, formatter: click.HelpFormatter) -> None:
        with formatter.section("Commands"):
            formatter.write_dl([(name, spec[2]) for name, spec in _COMMANDS.items()])


@click.group(cls=PlatformGroup)
def platform() -> None:
    """Operate cameras, monitoring, and services built on BoxMOT."""


def main() -> None:
    """Run the platform command line."""
    platform(prog_name="boxmot-platform")


if __name__ == "__main__":
    main()
