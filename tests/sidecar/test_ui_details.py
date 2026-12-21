import io
import json
import platform
import socket
from pathlib import Path
from typing import Any

import inspect_ai
import pytest

import inspect_sentinel
from inspect_sentinel._context import Context
from inspect_sentinel._decorators import monitor
from inspect_sentinel._report import Observation
from inspect_sentinel._step import AfterToolCall, BeforeToolCall
from inspect_sentinel._types import Monitor
from inspect_sentinel.sidecar import Handler, SidecarHost, _host, _serve
from inspect_sentinel.sidecar._record_log import StdoutRecordLog
from inspect_sentinel.sidecar._serve import apps, serve, serve_command
from inspect_sentinel.sidecar._ui_details import HIDDEN, shown_command_line
from tests.sidecar._traffic import weather_rule
from tests.sidecar.test_ui_settings import _get, _served, served_ui

__all__ = ["served_ui"]


@monitor
def flags_word(word: str, weight: float = 1.0) -> Monitor:
    async def check(context: Context, step: BeforeToolCall) -> Observation:
        return Observation(suspicion=0.0)

    return check


@monitor
def scores_results() -> Monitor:
    async def check(context: Context, step: AfterToolCall) -> Observation:
        return Observation(suspicion=0.0)

    return check


_SENTINEL = """
sentinel:
  name: sequential
  children:
    gate:
      name: threshold
      params: {terminate_at: 0.9}
      monitors:
        - name: flags_word
          params: {word: hello}
        - name: scores_results
    people:
      name: human
      params: {stages: [tool_call]}
"""


def _configuration(tmp_path: Path, server: str) -> Path:
    config = tmp_path / "sentinel.yaml"
    config.write_text(_SENTINEL + "server:\n" + server)
    return config


def _run(
    monkeypatch: pytest.MonkeyPatch, *given: str
) -> tuple[dict[str, Any], dict[str, Any]]:
    # the UI's answer from `sentinel serve` itself, and the start entry its
    # record log wrote
    out = io.StringIO()
    monkeypatch.setattr(_serve, "reserve_standard_output", lambda: out)
    answered = _served(
        monkeypatch,
        lambda: serve_command.main(
            [*given, "--record-log", "stdout", "--ui-port", "8910"],
            prog_name="sentinel serve",
            standalone_mode=False,
        ),
    )
    [start] = [
        entry
        for entry in map(json.loads, out.getvalue().splitlines())
        if entry["type"] == "start"
    ]
    return answered.json(), start


def test_the_right_column_is_what_the_start_entry_records(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("CLASSIFIER_PATH", "score")
    monkeypatch.setenv("CLASSIFIER_KEY", "the-key")
    config = _configuration(
        tmp_path,
        "  model_roles:\n"
        "    monitor: mockllm/model\n"
        "    grader:\n"
        "      model: mockllm/other\n"
        "      config: {timeout: 30}\n"
        "  generate_config:\n"
        "    max_retries: 3\n"
        "    timeout: 60\n"
        "    extra_headers: {x-every: every, x-team: team}\n"
        "  endpoints:\n"
        "    classifier:\n"
        "      url: https://classifier.internal/v1/${CLASSIFIER_PATH}\n"
        "      methods: [GET, POST]\n"
        "      timeout: 5\n"
        "      max_retries: 1\n"
        "      headers:\n"
        '        authorization: "Bearer ${CLASSIFIER_KEY}"\n',
    )

    answered, start = _run(monkeypatch, "--sentinel", str(config))

    process = answered["process"]
    assert process["record_log_id"] == start["record_log"]
    assert process["host"] == start["host"] == socket.gethostname()
    assert process["versions"] == {
        "inspect_sentinel": inspect_sentinel.__version__,
        "inspect_ai": inspect_ai.__version__,
        "python": platform.python_version(),
    }
    assert process["command_line"] == [
        "sentinel serve",
        "--sentinel",
        str(config),
        "--record-log",
        "stdout",
        "--ui-port",
        "8910",
    ]

    [root] = answered["sentinel"]
    [gate, people] = root["children"][0]["nodes"]
    assert (root["name"], root["registry_name"], root["kind"]) == (
        "sequential",
        "sequential",
        "protocol",
    )
    assert root["children"][0]["param"] == "children"
    assert (gate["name"], gate["registry_name"], gate["params"]) == (
        "gate",
        "threshold",
        {"terminate_at": 0.9},
    )
    assert gate["stages"] == ["tool_call", "tool_result"]
    [monitors] = gate["children"]
    assert monitors["param"] == "monitors"
    assert [
        (node["name"], node["kind"], node["stages"], node["params"], node["children"])
        for node in monitors["nodes"]
    ] == [
        ("flags_word", "monitor", ["tool_call"], {"word": "hello"}, []),
        ("scores_results", "monitor", ["tool_result"], {}, []),
    ]
    assert (people["name"], people["params"]) == ("people", {"stages": ["tool_call"]})
    # params and nesting as the start entry writes them
    recorded = start["sentinel_config"]["children"]
    assert gate["params"] == recorded["gate"]["params"]
    assert [node["params"] for node in monitors["nodes"]] == [
        entry["params"] for entry in recorded["gate"]["monitors"]
    ]

    assert answered["model_roles"] == [
        {"role": "monitor", "model": "mockllm/model"},
        {"role": "grader", "model": "mockllm/other"},
    ]
    assert {role["role"]: role["model"] for role in answered["model_roles"]} == (
        start["settings"]["model_roles"]
    )
    assert answered["generate_config"] == [
        {"key": "max_retries", "value": 3, "withheld": False},
        {"key": "timeout", "value": 60, "withheld": False},
        {"key": "extra_headers", "value": ["x-every", "x-team"], "withheld": False},
    ]
    assert answered["endpoints"] == [
        {
            "name": "classifier",
            "url": "https://classifier.internal/v1/${CLASSIFIER_PATH}",
            "methods": ["GET", "POST"],
            "timeout": 5.0,
            "max_retries": 1,
            "idempotent": False,
            "headers": ["authorization"],
        }
    ]
    assert {
        endpoint.pop("name"): endpoint for endpoint in answered["endpoints"]
    } == start["endpoints"]


def test_a_server_with_no_roles_settings_or_endpoints_sends_none(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = _configuration(tmp_path, "  ui_port: 8910\n")

    answered, _ = _run(monkeypatch, "--sentinel", str(config))

    assert (
        answered["model_roles"],
        answered["generate_config"],
        answered["endpoints"],
    ) == ([], [], [])


@pytest.mark.parametrize("record_log", [True, False], ids=["record log", "none"])
def test_started_from_python_everything_but_the_command_line_is_sent(
    record_log: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    def handler() -> Handler:
        return Handler(
            [flags_word(word="hello"), weather_rule()],
            host=SidecarHost(
                {"monitor": "mockllm/model"},
                endpoints={"classifier": "https://classifier.internal/v1"},
            ),
            record_log=StdoutRecordLog(io.StringIO()) if record_log else None,
        )

    from_apps = _get(apps(handler(), port=8900, ui_port=8910)[-1].app).json()
    from_serve = _served(
        monkeypatch, lambda: serve(handler(), port=8900, ui_port=8910)
    ).json()

    for answered in (from_apps, from_serve):
        process = answered["process"]
        assert process["command_line"] is None
        assert (process["record_log_id"] is not None) is record_log
        assert process["host"] == socket.gethostname()
        # a list's instances are named by their registry names
        assert [
            (node["name"], node["kind"], node["stages"])
            for node in answered["sentinel"]
        ] == [
            ("flags_word", "monitor", ["tool_call"]),
            ("weather_rule", "protocol", ["tool_call"]),
        ]
        assert answered["model_roles"] == [
            {"role": "monitor", "model": "mockllm/model"}
        ]
        assert answered["generate_config"] == []
        assert [endpoint["name"] for endpoint in answered["endpoints"]] == [
            "classifier"
        ]


@pytest.mark.parametrize(
    ("given", "shown"),
    [
        (["--model-role", "monitor=mockllm/model"], None),
        (["--model-role=monitor=mockllm/model"], None),
        (
            ["--model-role", "monitor={model: m, extra_headers: {k: s}}"],
            ["--model-role", HIDDEN],
        ),
        (
            ["--model-role=monitor={model: m, timeout: 3}"],
            [f"--model-role={HIDDEN}"],
        ),
        (["--model-role", "monitor= {model: m}"], ["--model-role", HIDDEN]),
        (["--model-role", "not-a-role"], ["--model-role", HIDDEN]),
        (
            ["--generate-config", "{extra_headers: {k: s}}"],
            ["--generate-config", HIDDEN],
        ),
        (["--generate-config={timeout: 3}"], [f"--generate-config={HIDDEN}"]),
        (
            ["--strictness", "open", "--model-role", "{secret}", "--port", "1"],
            ["--strictness", "open", "--model-role", HIDDEN, "--port", "1"],
        ),
        # a value like an option's name is the value
        (["--envoy-header", "--model-role"], None),
    ],
)
def test_a_value_that_can_hold_settings_is_hidden_on_the_command_line(
    given: list[str], shown: list[str] | None
) -> None:
    assert shown_command_line("sentinel serve", given) == [
        "sentinel serve",
        *(given if shown is None else shown),
    ]


def test_a_generate_config_file_is_shown_by_its_path(tmp_path: Path) -> None:
    file = tmp_path / "generate.yaml"
    file.write_text("timeout: 3\n")

    assert shown_command_line(
        "sentinel serve", ["--generate-config", str(file), f"--generate-config={file}"]
    ) == ["sentinel serve", "--generate-config", str(file), f"--generate-config={file}"]


def test_a_url_with_a_user_and_password_is_refused_at_start(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("CREDENTIALS", "user:password")
    for url in (
        "https://user:password@classifier.internal/",
        "https://${CREDENTIALS}@classifier.internal/",
    ):
        config = _configuration(
            tmp_path, f"  endpoints:\n    classifier:\n      url: {url}\n"
        )
        with pytest.raises(ValueError, match="must not hold a user and password"):
            _run(monkeypatch, "--sentinel", str(config))


def test_a_setting_not_known_to_be_safe_is_sent_by_its_key_alone(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # none can be given today: a setting the server later takes is withheld
    # until it is known to be no secret
    monkeypatch.setattr(
        _host, "JUDGE_MODEL_SETTINGS", (*_host.JUDGE_MODEL_SETTINGS, "extra_body")
    )
    config = _configuration(
        tmp_path,
        "  generate_config:\n    extra_body: {token: generate-body-marker}\n",
    )

    answered, _ = _run(monkeypatch, "--sentinel", str(config))

    assert answered["generate_config"] == [
        {"key": "extra_body", "value": None, "withheld": True}
    ]
    assert "generate-body-marker" not in json.dumps(answered)
