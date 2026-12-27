from typing import Any, cast

import click


def refuse_swallowed_options(ctx: click.Context) -> None:
    """Refuse a command line on which an option was given another option as its value.

    Click gives an option the next argument whatever it is, so `--agent-session-header --withhold-results` names a header `--withhold-results` and never sets the flag. A value that starts with `--` is taken as an option: the option before it had no value.

    Args:
        ctx: The context of the command that is running.

    Raises:
        click.BadOptionUsage: If the value of an option starts with `--`.
    """
    for param in ctx.command.get_params(ctx):
        value: Any = ctx.params.get(param.name or "")
        values = (
            cast("tuple[Any, ...]", value) if isinstance(value, tuple) else (value,)
        )
        for given in values:
            if isinstance(given, str) and given.startswith("--"):
                option = param.opts[0]
                raise click.BadOptionUsage(
                    option, f"Option {option!r} requires an argument.", ctx
                )
