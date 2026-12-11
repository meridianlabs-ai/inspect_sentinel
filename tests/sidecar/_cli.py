from collections.abc import Sequence
from typing import Any, TextIO

import click
import pytest

from inspect_sentinel.sidecar import Handler, _serve
from inspect_sentinel.sidecar._serve import serve_command


def exit_status(command: click.Command, given: Sequence[str]) -> int:
    """Run a command with a command line, and give the status its process would exit with.

    What the command writes is on the process's own streams, so that `capsys` reads its standard error apart from its standard output.

    Args:
        command: The command to run.
        given: The arguments, without the program's name.
    """
    with pytest.raises(SystemExit) as exited:
        command.main(list(given))
    status = exited.value.code
    assert isinstance(status, int)
    return status


def serve_options(*given: str) -> dict[str, Any]:
    """The options `sentinel serve` settles on for a command line, by their parameters' names.

    They are as click settles them: the command line's own, over the configuration file's `server` stanza, over each option's default.

    Args:
        *given: The arguments, without the program's name.
    """
    with serve_command.make_context("sentinel serve", list(given)) as ctx:
        return dict(ctx.params)


def served(
    *given: str, record_log_stream: TextIO | None = None
) -> tuple[Handler, dict[str, Any]]:
    """Run `sentinel serve` with a command line, up to where it would listen.

    The command itself runs, and builds its handler. Two things are stood in for: `serve`, so that no port is opened, and `reserve_standard_output`, so that the test's standard output is left as it is.

    Args:
        *given: The arguments, without the program's name.
        record_log_stream: Where a record log on standard output is written, or None for the process's own.

    Returns:
        The handler the command built, and the options it would serve it with.
    """
    calls: list[tuple[Handler, dict[str, Any]]] = []

    def serve(handler: Handler, **options: Any) -> None:
        calls.append((handler, options))

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(_serve, "serve", serve)
        patch.setattr(_serve, "reserve_standard_output", lambda: record_log_stream)
        serve_command.main(list(given), standalone_mode=False)
    [call] = calls
    return call


def serve_handler(*given: str, record_log_stream: TextIO | None = None) -> Handler:
    """The handler `sentinel serve` builds for a command line, without serving it.

    Args:
        *given: The arguments, without the program's name.
        record_log_stream: Where a record log on standard output is written, or None for the process's own.
    """
    handler, _ = served(*given, record_log_stream=record_log_stream)
    return handler
