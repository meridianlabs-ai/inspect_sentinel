import re

import click

# how a negative number starts, however it is written, and so a value: no
# option's name starts with a digit
_NEGATIVE_NUMBER = re.compile(r"-\.?\d")


class StrictValuesCommand(click.Command):
    """A command that refuses an option whose value is missing, where click would take the next option as its value.

    Click gives an option the next argument whatever it looks like, so `--run-header --no-eval-results` names a header `--no-eval-results` and never sets the flag. Here an argument that starts with `-` is not taken as an option's value, unless it starts as a negative number does, with a digit or `.` and a digit after the `-`, is `-` alone, or holds a space before any `=`, as no option's name does. Any other value that starts with `-` is given as `--option=value`.
    """

    def parse_args(self, ctx: click.Context, args: list[str]) -> list[str]:
        if not ctx.resilient_parsing:
            takes_value = {
                name
                for param in self.get_params(ctx)
                if isinstance(param, click.Option)
                and not param.is_flag
                and not param.count
                for name in param.opts
            }
            asks_for_help = self.get_help_option_names(ctx)
            waiting: str | None = None
            for arg in args:
                if waiting is not None:
                    if _starts_an_option(arg):
                        raise click.BadOptionUsage(
                            waiting, f"Option {waiting!r} requires an argument.", ctx
                        )
                    waiting = None
                elif arg == "--" or arg in asks_for_help:
                    # what follows `--` is no option, and click takes none
                    # from it; what follows a request for help is click's to
                    # read, as it reads it for any command
                    break
                elif arg in takes_value:
                    waiting = arg
        return super().parse_args(ctx, args)


def _starts_an_option(arg: str) -> bool:
    # `--option=value` is an option whatever its value holds
    name = arg.partition("=")[0]
    return (
        arg.startswith("-")
        and arg != "-"
        and not _NEGATIVE_NUMBER.match(arg)
        and " " not in name
    )
