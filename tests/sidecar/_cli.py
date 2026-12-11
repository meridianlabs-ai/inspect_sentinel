from collections.abc import Sequence

import click
import pytest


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
