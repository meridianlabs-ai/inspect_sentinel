import importlib
from typing import cast

import click

from .. import __version__
from ..sidecar.envoy._cli import envoy_config_command


class _CommandsAsAdded(click.Group):
    # click lists a group's commands by name. These are listed as they are
    # added below, so that `serve`, the one most used, comes first, and
    # Envoy's configuration before the certificates it names.
    def list_commands(self, ctx: click.Context) -> list[str]:
        return list(self.commands)


@click.group(cls=_CommandsAsAdded)
@click.version_option(version=__version__, prog_name="sentinel")
def sentinel() -> None:
    """Sentinel CLI - run a sentinel beside a model proxy."""


def _command(called: str, module: str, attribute: str) -> click.Command:
    # A command that serves or makes certificates is defined beside the code
    # it runs, which needs the `sidecar` extra. Where the extra isn't
    # installed the command is still listed, and says what it needs, so that
    # `sentinel --help` works on every install. `called` is the command as it
    # is typed after `sentinel`, such as `envoy certs`.
    try:
        return cast(click.Command, getattr(importlib.import_module(module), attribute))
    except ImportError as ex:
        if (ex.name or "").startswith("inspect_sentinel"):
            # a module of this package that can't be found is a fault here,
            # not a missing extra
            raise
        return _needs_sidecar_extra(called, ex)


def _needs_sidecar_extra(called: str, error: ImportError) -> click.Command:
    install = "pip install 'inspect_sentinel[sidecar]'"

    def refuse() -> None:
        raise click.ClickException(
            f"`sentinel {called}` needs the `sidecar` extra: {install} ({error})."
        )

    return click.Command(
        called.split()[-1],
        callback=refuse,
        help=f"Needs the `sidecar` extra: {install}.",
        # it says what it needs whatever options it is given, `--help` included
        context_settings={"ignore_unknown_options": True, "allow_extra_args": True},
        add_help_option=False,
    )


sentinel.add_command(
    _command("serve", "inspect_sentinel.sidecar._serve", "serve_command")
)


@sentinel.group("envoy", cls=_CommandsAsAdded)
def envoy() -> None:
    """Set up Envoy in front of the sentinel server."""


# writing Envoy's configuration needs no extra
envoy.add_command(envoy_config_command)
envoy.add_command(
    _command(
        "envoy certs", "inspect_sentinel.sidecar.certs._certs", "envoy_certs_command"
    )
)


def main() -> None:
    sentinel()
