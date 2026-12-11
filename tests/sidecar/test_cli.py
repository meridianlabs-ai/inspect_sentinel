"""The `sentinel` command and its subcommands."""

import re
import subprocess
import sys
from pathlib import Path

import click
import pytest
from click.testing import CliRunner

from inspect_sentinel._cli.main import sentinel
from inspect_sentinel.sidecar._serve import parse_arguments, serve_command
from inspect_sentinel.sidecar.certs import CA_FILE
from inspect_sentinel.sidecar.certs._certs import envoy_certs_command
from inspect_sentinel.sidecar.envoy._cli import envoy_config_command
from tests.sidecar._cli import exit_status


@pytest.mark.parametrize(
    ("command", "usage"),
    [
        ("serve", "Usage: sentinel serve [OPTIONS]"),
        ("envoy config", "Usage: sentinel envoy config [OPTIONS]"),
        ("envoy certs", "Usage: sentinel envoy certs [OPTIONS] FOLDER"),
    ],
)
def test_each_command_is_a_subcommand_of_sentinel(command: str, usage: str) -> None:
    helped = CliRunner().invoke(
        sentinel, [*command.split(), "--help"], prog_name="sentinel"
    )

    assert helped.exit_code == 0
    assert helped.output.startswith(usage)


@pytest.mark.parametrize(
    ("group", "commands"),
    [([], ["serve", "envoy"]), (["envoy"], ["config", "certs"])],
    ids=["sentinel", "sentinel envoy"],
)
def test_commands_are_listed_as_they_are_added(
    group: list[str], commands: list[str]
) -> None:
    listed = CliRunner().invoke(sentinel, [*group, "--help"]).output

    assert _commands(listed) == commands


def _commands(listed: str) -> list[str]:
    # the names in a group's help, in the order it lists them. A description
    # that wraps carries on further in than the names start.
    return re.findall(r"^  (\S+)", listed.partition("Commands:\n")[2], re.MULTILINE)


@pytest.mark.parametrize(
    "command",
    [
        [str(Path(sys.executable).parent / "sentinel"), "envoy", "certs"],
        [sys.executable, "-m", "inspect_sentinel.sidecar.certs"],
    ],
    ids=["sentinel envoy certs", "python -m"],
)
def test_a_subcommand_and_its_module_run_the_same_command(
    tmp_path: Path, command: list[str]
) -> None:
    made = subprocess.run(
        [*command, str(tmp_path / "made")], capture_output=True, text=True
    )

    assert made.returncode == 0, made.stderr
    assert str(tmp_path / "made" / CA_FILE) in made.stdout.splitlines()
    assert (tmp_path / "made" / CA_FILE).is_file()


@pytest.mark.parametrize(
    ("command", "given", "option"),
    [
        # the flag after it would be the header's name, and never set
        (
            serve_command,
            ["--sentinel", "x", "--run-header", "--no-eval-results"],
            "--run-header",
        ),
        # nor is an option that isn't one of the command's taken as a value
        (
            serve_command,
            ["--sentinel", "x", "--run-header", "--no-eval-result"],
            "--run-header",
        ),
        (envoy_config_command, ["--ca-file", "--no-eval-endpoint"], "--ca-file"),
        # an option with a value of its own is an option, spaces and all
        (
            envoy_config_command,
            ["--ca-file", "--sidecar-tls=/run/a folder"],
            "--ca-file",
        ),
        (envoy_certs_command, ["made", "--name", "--days", "5"], "--name"),
    ],
    ids=["a flag", "an unknown option", "envoy config", "option=value", "envoy certs"],
)
def test_an_option_is_not_given_the_next_option_as_its_value(
    capsys: pytest.CaptureFixture[str],
    command: click.Command,
    given: list[str],
    option: str,
) -> None:
    assert exit_status(command, given) == 2
    assert f"Option '{option}' requires an argument." in capsys.readouterr().err


def test_help_asked_for_before_a_missing_value_is_shown() -> None:
    helped = CliRunner().invoke(
        envoy_config_command, ["--help", "--ca-file", "--no-eval-endpoint"]
    )

    assert helped.exit_code == 0
    assert helped.output.startswith("Usage:")


@pytest.mark.parametrize(
    ("given", "run_header", "keepalive"),
    [
        (["--run-header=--no-eval-results"], "--no-eval-results", 15.0),
        (["--keepalive", "-1"], None, -1.0),
        (["--keepalive", "-.5", "--run-header", "-"], "-", -0.5),
        (["--keepalive", "-1e1", "--run-header", "-a header"], "-a header", -10.0),
    ],
    ids=[
        "option=value",
        "a negative number",
        "a fraction and a lone dash",
        "an exponent and a space",
    ],
)
def test_a_value_that_starts_with_a_dash_can_still_be_given(
    given: list[str], run_header: str | None, keepalive: float
) -> None:
    arguments = parse_arguments(["--sentinel", "x", *given])

    assert (arguments.run_header, arguments.keepalive) == (run_header, keepalive)
    assert not arguments.no_eval_results


def _without(package: str, *given: str) -> subprocess.CompletedProcess[str]:
    # the command as an install without `package` runs it
    return subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys\n"
            f"sys.modules[{package!r}] = None\n"
            "from inspect_sentinel._cli.main import main\n"
            "main()",
            *given,
        ],
        capture_output=True,
        text=True,
    )


def test_no_command_is_missing_and_envoys_configuration_is_written_without_grpc() -> (
    None
):
    # nor, then, can a grpcio older than the shim's generated code stop a
    # command that never loads it
    listed = [_without("grpc", *group, "--help") for group in ([], ["envoy"])]
    written = _without("grpc", "envoy", "config", "--port", "8080")

    for group in listed:
        assert group.returncode == 0, group.stderr
        assert "Needs the" not in group.stdout
    assert [_commands(group.stdout) for group in listed] == [
        ["serve", "envoy"],
        ["config", "certs"],
    ]
    assert written.returncode == 0, written.stderr
    assert written.stdout.startswith("# Generated by inspect_sentinel for Envoy")


def test_a_command_whose_extra_is_missing_is_listed_and_says_what_it_needs() -> None:
    listed = _without("cryptography", "envoy", "--help")
    refused = _without("cryptography", "envoy", "certs", "made", "--days", "5")

    assert listed.returncode == 0, listed.stderr
    assert "certs   Needs the `sidecar` extra" in listed.stdout
    # a command that needs no extra is as it was
    assert "config  Write Envoy's configuration" in listed.stdout
    assert refused.returncode == 1
    assert "`sentinel envoy certs` needs the `sidecar` extra" in refused.stderr
    assert refused.stdout == ""


def test_a_command_whose_own_module_is_missing_is_a_fault() -> None:
    # not a missing extra, so it isn't answered as one
    failed = _without("inspect_sentinel.sidecar.certs._certs", "--help")

    assert failed.returncode == 1
    assert "ModuleNotFoundError" in failed.stderr
    assert "pip install" not in failed.stderr
