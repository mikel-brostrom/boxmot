"""Logging integration at the engine-owned Rich UI boundary."""

from __future__ import annotations

import logging
from io import StringIO

import click
import pytest
from click.testing import CliRunner
from rich.logging import RichHandler

import boxmot.engine.ui.logging as engine_logging
from boxmot.engine.cli import boxmot
from boxmot.engine.ui.core.ui import get_console


def test_engine_logging_reuses_the_live_ui_console() -> None:
    logger = logging.getLogger("boxmot")
    previous_handlers = list(logger.handlers)
    previous_level = logger.level
    previous_propagate = logger.propagate
    try:
        engine_logging.configure_engine_logging()
        configured = engine_logging.configure_engine_logging()
        rich_handlers = [handler for handler in configured.handlers if isinstance(handler, RichHandler)]

        assert len(rich_handlers) == 1
        assert rich_handlers[0].console is get_console(stderr=True)
        assert configured.level == logging.INFO
        assert configured.propagate is False
    finally:
        logger.handlers[:] = previous_handlers
        logger.setLevel(previous_level)
        logger.propagate = previous_propagate


def test_cli_configures_engine_logging_before_command_dispatch(monkeypatch) -> None:
    calls: list[None] = []
    monkeypatch.setattr(engine_logging, "configure_engine_logging", lambda: calls.append(None))

    result = CliRunner().invoke(boxmot, ["materialize"])

    assert result.exit_code != 0
    assert calls == [None]


@pytest.mark.parametrize(
    ("initial_level", "initial_propagate", "handler_count"),
    (
        pytest.param(logging.NOTSET, True, 0, id="unconfigured"),
        pytest.param(logging.DEBUG, True, 1, id="application-debug"),
        pytest.param(logging.WARNING, False, 2, id="application-warning"),
    ),
)
@pytest.mark.parametrize("failure", (None, RuntimeError, KeyboardInterrupt), ids=("success", "error", "interrupt"))
def test_cli_restores_application_logging_after_command(
    monkeypatch: pytest.MonkeyPatch,
    initial_level: int,
    initial_propagate: bool,
    handler_count: int,
    failure: type[BaseException] | None,
) -> None:
    """One CLI invocation must leave an embedding application's logging intact."""
    logger = logging.getLogger("boxmot")
    previous_handlers = list(logger.handlers)
    previous_level = logger.level
    previous_propagate = logger.propagate
    output = StringIO()
    application_handlers = [logging.StreamHandler(output) for _ in range(handler_count)]
    dispatches: list[None] = []

    @click.command("logging-probe")
    def probe() -> None:
        """Observe the logger while the real root command context is active."""
        dispatches.append(None)
        assert logger.level == logging.INFO
        assert logger.propagate is False
        assert len(logger.handlers) == 1
        assert isinstance(logger.handlers[0], RichHandler)
        assert logger.handlers[0].console is get_console(stderr=True)
        logger.info("Command logging is active")
        if failure is not None:
            raise failure("command stopped")

    monkeypatch.setattr(boxmot, "get_command", lambda _ctx, _name: probe)
    try:
        logger.handlers[:] = application_handlers
        logger.setLevel(initial_level)
        logger.propagate = initial_propagate

        result = CliRunner().invoke(boxmot, ["logging-probe"])

        assert dispatches == [None]
        if failure is None:
            assert result.exit_code == 0, result.exception
        elif failure is KeyboardInterrupt:
            assert result.exit_code == 1
            assert "Aborted!" in result.output
        else:
            assert isinstance(result.exception, failure)
        assert logger.handlers == application_handlers
        assert logger.level == initial_level
        assert logger.propagate is initial_propagate
        assert output.getvalue() == ""
    finally:
        logger.handlers[:] = previous_handlers
        logger.setLevel(previous_level)
        logger.propagate = previous_propagate
        for handler in application_handlers:
            handler.close()


def test_active_dashboard_captures_logs_and_normal_output_resumes(monkeypatch) -> None:
    """Suppress duplicate terminal records only while a dashboard accepts them."""
    from boxmot.engine.ui import dashboard

    messages: list[tuple[str, str]] = []
    active = True

    def capture(message: str, level: str) -> bool:
        if active:
            messages.append((message, level))
        return active

    monkeypatch.setattr(dashboard, "capture_dashboard_log", capture)
    output = StringIO()
    handler = logging.StreamHandler(output)
    handler.addFilter(engine_logging._DashboardLogFilter())
    logger = logging.Logger("dashboard-log-test")
    logger.addHandler(handler)

    logger.warning("Sequence %s is missing", "MOT17-04")
    assert messages == [("Sequence MOT17-04 is missing", "WARNING")]
    assert output.getvalue() == ""

    active = False
    logger.warning("Normal output restored")
    assert output.getvalue() == "Normal output restored\n"
