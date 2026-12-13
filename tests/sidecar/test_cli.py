"""The `sentinel` command and its subcommands."""

import re
import subprocess
import sys
from pathlib import Path
from typing import Any

import click
import pytest
from click.testing import CliRunner

from inspect_sentinel._cli.main import sentinel
from inspect_sentinel.sidecar._serve import serve_command
from inspect_sentinel.sidecar.certs import CA_FILE, ENVOY_CERT, ENVOY_KEY
from inspect_sentinel.sidecar.certs._certs import envoy_certs_command
from inspect_sentinel.sidecar.envoy import envoy_yaml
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
            ["--sentinel", "x", "--agent-session-header", "--withhold-results"],
            "--agent-session-header",
        ),
        # nor is a misspelled option taken as a value
        (
            serve_command,
            ["--sentinel", "x", "--agent-session-header", "--withhold-result"],
            "--agent-session-header",
        ),
        (envoy_config_command, ["--ca-file", "--no-eval-endpoint"], "--ca-file"),
        (envoy_certs_command, ["made", "--name", "--days"], "--name"),
    ],
    ids=["a flag", "a misspelled option", "envoy config", "envoy certs"],
)
def test_an_option_is_not_given_the_next_option_as_its_value(
    capsys: pytest.CaptureFixture[str],
    command: click.Command,
    given: list[str],
    option: str,
) -> None:
    assert exit_status(command, given) == 2
    assert f"Option '{option}' requires an argument." in capsys.readouterr().err


def test_a_value_that_starts_with_one_dash_can_still_be_given() -> None:
    written = CliRunner().invoke(envoy_config_command, ["--ca-file", "-bundle.crt"])

    assert written.exit_code == 0
    assert "-bundle.crt" in written.output


# options of `sentinel envoy config`, each given a value that isn't its
# default, with the settings the configuration is then written from
_LISTENER = [
    "--listener-cert",
    "/tls/listener.crt",
    "--listener-key",
    "/tls/listener.key",
]
_WRITTEN_FROM: list[tuple[list[str], dict[str, Any]]] = [
    (["--port", "8081"], {"port": 8081}),
    (
        _LISTENER,
        {"listener_cert": "/tls/listener.crt", "listener_key": "/tls/listener.key"},
    ),
    (
        [*_LISTENER, "--listener-client-ca", "/tls/agents.crt"],
        {
            "listener_cert": "/tls/listener.crt",
            "listener_key": "/tls/listener.key",
            "listener_client_ca": "/tls/agents.crt",
        },
    ),
    (["--sidecar-host", "sidecar"], {"sidecar_host": "sidecar"}),
    (["--sidecar-port", "8910"], {"sidecar_port": 8910}),
    (["--shim-port", "8912"], {"shim_port": 8912}),
    (["--no-eval-endpoint"], {"eval_endpoint": False}),
    # a folder names the three files `sentinel envoy certs` makes in it
    (
        ["--sidecar-tls", "/run/tls"],
        {
            "sidecar_ca": f"/run/tls/{CA_FILE}",
            "sidecar_client_cert": f"/run/tls/{ENVOY_CERT}",
            "sidecar_client_key": f"/run/tls/{ENVOY_KEY}",
        },
    ),
    # and a file named by its own option wins over the folder's, each alone
    (
        ["--sidecar-tls", "/run/tls", "--sidecar-ca", "/etc/sentinel-ca.crt"],
        {
            "sidecar_ca": "/etc/sentinel-ca.crt",
            "sidecar_client_cert": f"/run/tls/{ENVOY_CERT}",
            "sidecar_client_key": f"/run/tls/{ENVOY_KEY}",
        },
    ),
    (
        [
            *("--sidecar-tls", "/run/tls"),
            *("--sidecar-client-cert", "/etc/client.crt"),
            *("--sidecar-client-key", "/etc/client.key"),
        ],
        {
            "sidecar_ca": f"/run/tls/{CA_FILE}",
            "sidecar_client_cert": "/etc/client.crt",
            "sidecar_client_key": "/etc/client.key",
        },
    ),
    (
        ["--sidecar-ca", "/etc/sentinel-ca.crt", "--sidecar-name", "sentinel.internal"],
        {"sidecar_ca": "/etc/sentinel-ca.crt", "sidecar_name": "sentinel.internal"},
    ),
    (["--anthropic", "http://anthropic.test"], {"anthropic": "http://anthropic.test"}),
    (["--no-anthropic"], {"anthropic": None}),
    (["--openai", "http://openai.test"], {"openai": "http://openai.test"}),
    (["--no-openai"], {"openai": None}),
    (["--ca-file", "/etc/ssl/bundle.crt"], {"ca_file": "/etc/ssl/bundle.crt"}),
    (["--max-body-bytes", "1024"], {"max_body_bytes": 1024}),
    (["--message-timeout", "30"], {"message_timeout": 30.0}),
    (["--post-quantum", "required"], {"post_quantum": "required"}),
]


@pytest.mark.parametrize(
    ("given", "settings"),
    _WRITTEN_FROM,
    ids=[
        " ".join(option for option in row[0] if option.startswith("--"))
        for row in _WRITTEN_FROM
    ],
)
def test_each_option_reaches_the_configuration_envoy_is_written(
    given: list[str], settings: dict[str, Any]
) -> None:
    written = CliRunner().invoke(envoy_config_command, given)

    assert written.exit_code == 0, written.output
    assert written.output == envoy_yaml(**settings)
    # and it is not the configuration written with no option given
    assert written.output != envoy_yaml()


def test_help_is_shown_whatever_else_is_missing_or_wrong(tmp_path: Path) -> None:
    config = tmp_path / "sentinel.yaml"
    config.write_text("sentinel:\n  name: no_tokyo\nserver:\n  port: a word\n")

    assert exit_status(serve_command, ["--help"]) == 0
    assert exit_status(serve_command, ["--sentinel", str(config), "--help"]) == 0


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
