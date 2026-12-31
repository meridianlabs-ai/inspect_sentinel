import io
import json
import math
import platform
import socket
from pathlib import Path
from typing import Any, cast

import inspect_ai
import pytest
from inspect_ai.model import ModelOutput

import inspect_sentinel
from inspect_sentinel._context import Context, EvalContext
from inspect_sentinel._decorators import monitor
from inspect_sentinel._host import HostNative, HostResponse, HumanAnswer
from inspect_sentinel._report import Observation
from inspect_sentinel._step import AfterToolCall, BeforeToolCall
from inspect_sentinel._types import Monitor
from inspect_sentinel.sidecar import Handler, SidecarHost, _host, _serve
from inspect_sentinel.sidecar._record_log import StdoutRecordLog
from inspect_sentinel.sidecar._serve import apps, serve, serve_command
from inspect_sentinel.sidecar._ui_details import (
    HIDDEN,
    read_endpoints,
    shown_command_line,
)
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
        "      model: mockllm/https://user:url-secret@files.example/f/other?t=url-secret\n"
        "      config: {timeout: 30, extra_headers: {x-grader: grader-secret}}\n"
        "  generate_config:\n"
        "    adaptive_connections: {max: 50}\n"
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

    # a role's own settings only, with a header by name and never its value
    assert answered["model_roles"] == [
        {"role": "monitor", "model": "mockllm/model", "settings": []},
        {
            "role": "grader",
            # a URL in a model's name is shown without what can hold a credential
            "model": "mockllm/https://files.example/other",
            "settings": [
                {"key": "timeout", "value": 30, "withheld": False},
                {"key": "extra_headers", "value": ["x-grader"], "withheld": False},
            ],
        },
    ]
    assert "grader-secret" not in json.dumps(answered)
    assert "url-secret" not in json.dumps(answered)
    assert [role["role"] for role in answered["model_roles"]] == list(
        start["settings"]["model_roles"]
    )
    [retries, timeout, adaptive, headers] = answered["generate_config"]
    assert [retries, timeout, headers] == [
        {"key": "max_retries", "value": 3, "withheld": False},
        {"key": "timeout", "value": 60, "withheld": False},
        {"key": "extra_headers", "value": ["x-every", "x-team"], "withheld": False},
    ]
    # its bounds, by name
    assert (adaptive["key"], adaptive["value"]["max"]) == ("adaptive_connections", 50)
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
            {"role": "monitor", "model": "mockllm/model", "settings": []}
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


@pytest.mark.parametrize(
    ("given", "shown"),
    [
        ("https://host/a/b.yaml?token=T#part", "https://host/b.yaml"),
        ("https://user:pass@host/b.yaml", "https://host/b.yaml"),
        # a credential in the path, as a pre-authenticated link has
        ("https://host/p/SECRET/n/space/o/b.yaml", "https://host/b.yaml"),
        # a password a loader reads up to the last `@`, whatever it holds
        ("https://sam@example.org:SECRET@host/b.yaml", "https://host/b.yaml"),
        # an `@` after a `/` is a password that holds one or a folder that
        # holds an `@`: only the scheme is shown
        ("https://user:p@ss/W ORD@host/b.yaml", "https://…"),
        ("https://host/a/b@SECRETFOLDER/c/f.yaml", "https://…"),
        # a chain is read to its last link, and hidden where it has a user
        ("zip://data.json::https://host/a/b.zip", "https://host/b.zip"),
        ("zip://data.json::https://user:SECRET@host/b.zip", "zip://…"),
        ("https://user:ab::SECRET://cd@host/dir/f.yaml", "https://…"),
        # a folder that holds `::word://` isn't read as a chain's link
        ("https://host/a::SECRET://b/f.yaml", "https://…"),
        ("gs://[::1]/SECRETFOLDER/name", "gs://…"),
        ("https://host\\SECRETDIR\\f.yaml", "https://…"),
        ("https://host/b/o/SECRETDIR%2Fsub%2Ff.yaml?alt=media", "https://host/f.yaml"),
        ("https://host/dir/f.yaml;sid=SECRET", "https://host/f.yaml"),
        ("://user:SECRET@host/dir/f", "://…"),
        # an `@` after a `?` or a `#` is a password that holds one or a query
        # that holds an `@`: either reading shows part of the other's secret,
        # so only the scheme is shown
        ("https://user:pa?SECRET@host/a/b.yaml", "https://…"),
        ("https://user:pa#SECRET@host/a/b.yaml?token=T", "https://…"),
        ("m=mockllm/https://u:p?SECRET@host/y", "m=mockllm/https://…"),
        ("https://host/a/b.yaml?email=sam@example.org&token=SECRET", "https://…"),
        ("https://host/a/b.yaml?next=a@b/c/SECRET", "https://…"),
        ("https://host/a/b.yaml#sam@example.org&token=SECRET", "https://…"),
        (
            "simplecache::s3://bucket/b.yaml?c=sa@proj/x&sig=SECRET",
            "simplecache::s3://…",
        ),
        # a folder is never the file's name
        ("https://host/SECRETFOLDER/", "https://host"),
        ("https://user:pass@host", "https://host"),
        # a URL inside a longer value, as a model's name may hold
        (
            "judge=mockllm/https://user:SECRET@host/model?token=T",
            "judge=mockllm/https://host/model",
        ),
        (
            "simplecache::s3://key:secret@bucket/b.yaml?versionId=1",
            "simplecache::s3://bucket/b.yaml",
        ),
        # no URL: as given
        ("what?is#this", "what?is#this"),
        ("/srv/tasks/a@b.yaml", "/srv/tasks/a@b.yaml"),
    ],
)
def test_a_url_on_the_command_line_is_shown_without_a_user_query_or_fragment(
    given: str, shown: str
) -> None:
    assert shown_command_line(
        "sentinel serve", ["--sentinel", given, f"--sentinel={given}", given]
    ) == ["sentinel serve", "--sentinel", shown, f"--sentinel={shown}", shown]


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
        with pytest.raises(ValueError, match="must not contain a user and password"):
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


@pytest.mark.parametrize(
    "role",
    [
        "monitor=mockllm/model",
        "monitor= mockllm/model ",
        "monitor={model: mockllm/model}",
        "monitor= {model: mockllm/model, timeout: 3}",
        "monitor=",
        "=mockllm/model",
        "no-equals",
    ],
)
def test_a_role_is_hidden_unless_the_server_reads_it_as_role_and_model(
    role: str,
) -> None:
    try:
        read: object = _serve._model_role(role)[1]
    except ValueError:
        read = None

    hidden = shown_command_line("sentinel serve", ["--model-role", role])[2] == HIDDEN
    assert hidden is not isinstance(read, str)


class _ElsewhereHost:
    # a host other than the server's own, whose roles, settings and endpoints
    # aren't known
    eval: EvalContext | None = None

    async def generate(self, *args: Any, **kwargs: Any) -> ModelOutput:
        raise AssertionError("not called")

    async def input_budget(self, *args: Any, **kwargs: Any) -> int:
        raise AssertionError("not called")

    async def count_tokens(self, *args: Any, **kwargs: Any) -> int:
        raise AssertionError("not called")

    async def ask_human(self, *args: Any, **kwargs: Any) -> HumanAnswer:
        raise AssertionError("not called")

    async def fetch(self, *args: Any, **kwargs: Any) -> HostResponse:
        raise AssertionError("not called")


def test_another_host_has_no_roles_settings_or_endpoints_known() -> None:
    handler = Handler(weather_rule(), host=cast(HostNative, _ElsewhereHost()))

    answered = _get(apps(handler, port=8900, ui_port=8910)[-1].app).json()

    assert (
        answered["model_roles"],
        answered["generate_config"],
        answered["endpoints"],
    ) == (None, None, [])


@monitor
def takes_anything(limit: float, held: object = None) -> Monitor:
    async def check(context: Context, step: BeforeToolCall) -> Observation:
        return Observation(suspicion=0.0)

    return check


def test_params_that_json_cant_hold_are_sent_as_the_start_entry_writes_them() -> None:
    out = io.StringIO()
    handler = Handler(
        [takes_anything(limit=math.inf, held=object()), weather_rule()],
        record_log=StdoutRecordLog(out),
    )
    assert handler.flush_record_log(5)
    [start] = [json.loads(line) for line in out.getvalue().splitlines()]

    answered = _get(apps(handler, port=8900, ui_port=8910)[-1].app).json()

    [recorded, _] = start["sentinel_config"]
    [odd, _] = answered["sentinel"]
    assert odd["params"] == recorded["params"]
    assert odd["params"]["limit"] is None


@pytest.mark.parametrize(
    ("written", "shown"),
    [
        ("https://policy.internal/v1/${ENV}", "https://policy.internal/v1/${ENV}"),
        (
            "https://api.example/v1/check?api-version=2024-06&key=SECRET",
            "https://api.example/v1/check?api-version=…&key=…",
        ),
        # a value that only names a variable holds nothing of it
        (
            "https://api.example/check?key=${API_KEY}&tenant=acme-${ENV}",
            "https://api.example/check?key=${API_KEY}&tenant=…",
        ),
        # a parameter with no `=` may be the key itself; a fragment goes
        ("https://api.example/check?SECRET#part", "https://api.example/check?…"),
        (
            "https://api.example/check?a=1&&b==2#x=SECRET",
            "https://api.example/check?a=…&&b=…",
        ),
        ("https://api.example/check?", "https://api.example/check?"),
        ("https://api.example/check?SECRET;a=1", "https://api.example/check?…;a=…"),
        ("https://api.example/check?SECRET?a=1", "https://api.example/check?…"),
        (
            "https://api.example/check?k=${1}&j=${A}${B}",
            "https://api.example/check?k=…&j=…",
        ),
        ("https://api.example/check#frag?key=SECRET", "https://api.example/check"),
    ],
)
def test_an_endpoint_is_shown_with_the_values_of_its_query_hidden(
    written: str, shown: str
) -> None:
    described = {
        "url": written,
        "methods": ["GET"],
        "timeout": 5.0,
        "max_retries": 0,
        "idempotent": True,
        "headers": [],
    }

    [endpoint] = read_endpoints({"endpoints": {"check": described}})

    assert endpoint.url == shown
    assert "SECRET" not in endpoint.url
