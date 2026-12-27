import io
from pathlib import Path
from typing import Any

import anyio
import httpx
import pytest
import uvicorn
from cryptography import x509

from inspect_sentinel._context import Context
from inspect_sentinel._decorators import protocol
from inspect_sentinel._report import Decision, Escalations
from inspect_sentinel._step import BeforeToolCall
from inspect_sentinel._types import Protocol
from inspect_sentinel.sidecar import Handler, SidecarHost, _serve, _ui
from inspect_sentinel.sidecar._eval_endpoint import TOKEN_VARIABLE
from inspect_sentinel.sidecar._record_log import StdoutRecordLog
from inspect_sentinel.sidecar._serve import (
    EnvoySettings,
    ServerSettings,
    TlsSettings,
    apps,
    serve,
    serve_command,
)
from inspect_sentinel.sidecar._ui_auth import UI_TOKEN_VARIABLE
from inspect_sentinel.sidecar._ui_settings import SETTING_GROUPS, SETTING_OPTIONS
from inspect_sentinel.sidecar.certs import CA_FILE, SIDECAR_CERT, SIDECAR_KEY
from inspect_sentinel.sidecar.certs._certs import envoy_certs_command
from tests.sidecar._cli import exit_status
from tests.sidecar._traffic import weather_rule
from tests.sidecar.test_ui import TOKEN, _dist

EVAL_TOKEN = "a-token-of-the-endpoint-for-evals"
ENDPOINT_KEY = "the-endpoint-key-itself"
SIGNED_IN = {"authorization": f"Bearer {TOKEN}"}
# not settings: the page's right column shows them
NOT_ROWS = {"model_roles", "generate_config", "endpoints"}


@protocol
def lets_settings_through() -> Protocol:
    async def decide(
        context: Context, step: BeforeToolCall, escalations: Escalations
    ) -> Decision | None:
        return Decision.proceed()

    return decide


@pytest.fixture(autouse=True)
def served_ui(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # a built UI, and both tokens a sidecar with the UI and the evals' ports needs
    monkeypatch.setattr(_ui, "DIST", _dist(tmp_path / "ui"))
    monkeypatch.setenv(UI_TOKEN_VARIABLE, TOKEN)
    monkeypatch.setenv(TOKEN_VARIABLE, EVAL_TOKEN)


def _get(app: Any) -> httpx.Response:
    async def get() -> httpx.Response:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://sidecar"
        ) as client:
            return await client.get("/api/configuration", headers=SIGNED_IN)

    return anyio.run(get)


def _served(monkeypatch: pytest.MonkeyPatch, start: Any) -> httpx.Response:
    # the UI's answer, from the servers `serve` would start
    started: list[uvicorn.Server] = []

    async def serve_all(servers: list[uvicorn.Server], *_: Any) -> None:
        started.extend(servers)

    monkeypatch.setattr(_serve, "_serve_all", serve_all)
    start()
    [ui] = [server for server in started if server.config.port == 8910]
    answered = _get(ui.config.app)
    assert answered.status_code == 200
    assert answered.headers["cache-control"] == "no-store"
    return answered


def _command(monkeypatch: pytest.MonkeyPatch, *given: str) -> dict[str, Any]:
    # `sentinel serve` itself, up to where it would listen
    answered = _served(
        monkeypatch,
        lambda: serve_command.main(
            [*given, "--ui-port", "8910"], standalone_mode=False
        ),
    )
    return _rows(answered.json())


def _rows(configuration: dict[str, Any]) -> dict[str, Any]:
    return {
        setting["key"]: setting
        for group in configuration["groups"]
        for setting in group["settings"]
    }


def test_every_setting_of_the_server_stanza_is_in_one_group() -> None:
    grouped = [key for _, keys in SETTING_GROUPS for key in keys]
    stanza = (
        (set(ServerSettings.model_fields) - {"envoy", "tls"})
        | {f"envoy.{name}" for name in EnvoySettings.model_fields}
        | {f"tls.{name}" for name in TlsSettings.model_fields}
    )
    deprecated = {name for names in SETTING_OPTIONS.values() for name in names[1:]}

    assert len(grouped) == len(set(grouped))
    assert set(grouped) == (stanza - NOT_ROWS - deprecated) | {"sentinel", "tasks"}


def test_every_option_of_serve_sets_a_setting() -> None:
    options = {param.name for param in serve_command.params}
    setting = {name for names in SETTING_OPTIONS.values() for name in names}

    assert setting == options - {"model_role", "generate_config"}


_CONFIGURATION = """
sentinel:
  name: lets_settings_through
server:
  judging_timeout: 30
  envoy:
    headers: [x-team]
"""

# each from the file, the command line or its default
_SOURCES: list[tuple[str, Any, str, Any]] = [
    ("judging_timeout", 30.0, "file", 600.0),
    ("envoy.headers", ["x-team"], "file", []),
    ("reject_status", 503, "command line", 400),
    ("ui_port", 8910, "command line", None),
    ("max_agent_calls", 60, "default", 60),
    ("stream_release", "whole", "default", "whole"),
    ("sample_expiry", 86400.0, "default", 86400.0),
    ("tasks", None, "default", None),
    ("tls.post_quantum", "preferred", "default", "preferred"),
]


@pytest.mark.parametrize(
    ("key", "value", "source", "default"), _SOURCES, ids=[row[0] for row in _SOURCES]
)
def test_each_setting_says_where_its_value_came_from(
    key: str,
    value: Any,
    source: str,
    default: Any,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = tmp_path / "sentinel.yaml"
    config.write_text(_CONFIGURATION)

    rows = _command(monkeypatch, "--sentinel", str(config), "--reject-status", "503")

    assert rows[key] == {
        "key": key,
        "value": value,
        "unlimited": False,
        "source": source,
        "default": default,
        "default_unlimited": False,
    }
    assert rows["sentinel"]["value"] == str(config)
    assert rows["sentinel"]["source"] == "command line"


@pytest.mark.parametrize("key", ["task_expiry", "sample_expiry", "judging_timeout"])
def test_a_value_and_its_default_are_numbers_of_one_type(
    key: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    row = _command(monkeypatch, "--sentinel", "lets_settings_through")[key]

    assert row["value"] == row["default"]
    assert type(row["value"]) is float
    assert type(row["default"]) is float


# each setting that is a time, given as no limit and as a limit;
# `review_timeout` takes no `inf`, and has no limit when it isn't given
_DURATIONS = [
    "judging_timeout",
    "keepalive",
    "task_expiry",
    "sample_expiry",
    "timestamp_window",
]


@pytest.mark.parametrize("key", _DURATIONS)
@pytest.mark.parametrize(
    ("given", "value", "unlimited"),
    [("inf", None, True), ("45", 45.0, False)],
    ids=["no limit", "a limit"],
)
def test_a_time_with_no_limit_says_so(
    key: str,
    given: str,
    value: float | None,
    unlimited: bool,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    option = "--" + key.replace("_", "-")

    rows = _command(monkeypatch, "--sentinel", "lets_settings_through", option, given)

    assert (rows[key]["value"], rows[key]["unlimited"]) == (value, unlimited)
    assert rows[key]["source"] == "command line"


@pytest.mark.parametrize(
    ("given", "key", "value", "unlimited", "default", "default_unlimited"),
    [
        # a question waits for its answer for any time unless told otherwise
        ([], "review_timeout", None, True, None, True),
        (["--review-timeout", "45"], "review_timeout", 45.0, False, None, True),
        # 0 turns keepalives off, which is not no limit
        (["--keepalive", "0"], "keepalive", 0.0, False, 15.0, False),
        # unset, which is no limit only where the setting says so
        ([], "agent_session_header", None, False, None, False),
    ],
    ids=["review_timeout", "review_timeout 45", "keepalive 0", "unset"],
)
def test_a_setting_whose_none_is_no_limit_says_so(
    given: list[str],
    key: str,
    value: Any,
    unlimited: bool,
    default: Any,
    default_unlimited: bool,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    row = _command(monkeypatch, "--sentinel", "lets_settings_through", *given)[key]

    assert (row["value"], row["unlimited"]) == (value, unlimited)
    assert (row["default"], row["default_unlimited"]) == (default, default_unlimited)
    assert type(row["value"]) is type(value)


@pytest.mark.parametrize(
    ("stanza", "given", "key", "value", "source"),
    [
        ("release: early", [], "stream_release", "early", "file"),
        ("", ["--release", "early"], "stream_release", "early", "command line"),
        (
            "stream_release: early",
            ["--release", "whole"],
            "stream_release",
            "early",
            "file",
        ),
        ("run_header: x-session", [], "agent_session_header", "x-session", "file"),
        ("", ["--run-expiry", "60"], "sample_expiry", 60.0, "command line"),
        ("eval_results: false", [], "withhold_results", True, "file"),
        ("", ["--no-eval-results"], "withhold_results", True, "command line"),
    ],
    ids=[
        "old key",
        "old option",
        "new key over the old option",
        "run_header",
        "run_expiry",
        "eval_results",
        "--no-eval-results",
    ],
)
def test_a_setting_given_by_its_old_name_is_shown_under_its_new_one(
    stanza: str,
    given: list[str],
    key: str,
    value: Any,
    source: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = tmp_path / "sentinel.yaml"
    config.write_text(
        f"sentinel:\n  name: lets_settings_through\nserver:\n  {stanza}\n"
    )

    rows = _command(monkeypatch, "--sentinel", str(config), *given)

    assert (rows[key]["value"], rows[key]["source"]) == (value, source)
    old = {name for names in SETTING_OPTIONS.values() for name in names[1:]}
    assert not old & set(rows)


def test_files_are_shown_as_absolute_paths_with_the_tasks_and_the_certificates_expiry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert exit_status(envoy_certs_command, [str(tmp_path / "certs")]) == 0
    tasks = tmp_path / "tasks"
    tasks.mkdir()
    (tasks / "weather.yaml").write_text(
        "tasks:\n"
        "  - task: philadelphia\n    samples: [{sample_id: 1, sample_input: Hi.}]\n"
        "  - task: tokyo\n    samples: [{sample_id: 1, sample_input: Hi.}]\n"
    )
    tmp_path = tmp_path.resolve()
    monkeypatch.chdir(tmp_path)

    answered = _served(
        monkeypatch,
        lambda: serve_command.main(
            [
                *("--sentinel", "lets_settings_through"),
                *("--tasks-folder", "tasks"),
                *("--tls-cert", f"certs/{SIDECAR_CERT}"),
                *("--tls-key", f"certs/{SIDECAR_KEY}"),
                *("--ui-port", "8910"),
            ],
            standalone_mode=False,
        ),
    ).json()

    rows = _rows(answered)
    assert [setting["key"] for setting in answered["groups"][0]["settings"]] == [
        "sentinel",
        "tasks",
        "tls.cert",
        "tls.key",
        "tls.client_ca",
    ]
    # a registered name is no file
    assert rows["sentinel"]["value"] == "lets_settings_through"
    assert rows["tasks"]["value"] == str(tasks)
    assert rows["tls.cert"]["value"] == str(tmp_path / "certs" / SIDECAR_CERT)
    assert rows["tls.key"]["value"] == str(tmp_path / "certs" / SIDECAR_KEY)
    assert rows["tls.client_ca"]["value"] is None
    assert answered["tasks_loaded"] == 2
    served = x509.load_pem_x509_certificate(
        (tmp_path / "certs" / SIDECAR_CERT).read_bytes()
    )
    assert answered["certificate_expires"] == (
        served.not_valid_after_utc.isoformat().replace("+00:00", "Z")
    )


@pytest.mark.parametrize("record_log", [True, False], ids=["record log", "none"])
def test_started_from_python_values_are_shown_without_source_or_default(
    record_log: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    def handler() -> Handler:
        return Handler(
            weather_rule(),
            judging_timeout=None,
            reject_status=503,
            record_log=StdoutRecordLog(io.StringIO()) if record_log else None,
            record_log_fallback="fail_closed",
        )

    from_apps = _get(
        apps(handler(), port=8900, eval_port=8901, ui_port=8910)[-1].app
    ).json()
    # `serve` is told nothing of the record log: the handler is what writes it
    from_serve = _served(
        monkeypatch,
        lambda: serve(handler(), port=8900, ui_port=8910, envoy_header=["x-team"]),
    ).json()

    for answered in (from_apps, from_serve):
        rows = _rows(answered)
        assert all(
            row["source"] is None
            and row["default"] is None
            and not row["default_unlimited"]
            for row in rows.values()
        )
        assert (
            rows["judging_timeout"]["value"],
            rows["judging_timeout"]["unlimited"],
        ) == (
            None,
            True,
        )
        assert rows["reject_status"]["value"] == 503
        assert rows["port"]["value"] == 8900
        assert rows["sentinel"]["value"] is None
        assert rows["record_log"]["value"] == ("stdout" if record_log else None)
        assert rows["record_log_fallback"]["value"] == "fail_closed"
        assert (answered["tasks_loaded"], answered["certificate_expires"]) == (
            None,
            None,
        )
    assert _rows(from_apps)["eval_port"]["value"] == 8901
    # only `serve` knows these
    assert _rows(from_apps)["envoy.headers"]["value"] is None
    assert _rows(from_serve)["envoy.headers"]["value"] == ["x-team"]


def test_the_handlers_settings_are_a_copy() -> None:
    handler = Handler(weather_rule(), host=SidecarHost({"monitor": "mockllm/model"}))

    handler.settings["tasks"].append("another")
    handler.settings["model_roles"]["grader"] = "mockllm/model"

    assert handler.settings["tasks"] == []
    assert handler.settings["model_roles"] == {"monitor": "mockllm/model"}


def _certificates(folder: Path, days: int | None = None) -> Path:
    given = [str(folder), *(["--days", str(days)] if days is not None else [])]
    assert exit_status(envoy_certs_command, given) == 0
    return folder


def _expiry(file: Path) -> str:
    read = x509.load_pem_x509_certificate(file.read_bytes())
    return read.not_valid_after_utc.isoformat().replace("+00:00", "Z")


def test_the_expiry_is_the_served_certificates_not_a_client_cas(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    served = _certificates(tmp_path / "served")
    # a CA for client certificates that expires first
    clients = _certificates(tmp_path / "clients", days=2)

    answered = _served(
        monkeypatch,
        lambda: serve_command.main(
            [
                *("--sentinel", "lets_settings_through"),
                *("--tls-cert", str(served / SIDECAR_CERT)),
                *("--tls-key", str(served / SIDECAR_KEY)),
                *("--tls-client-ca", str(clients / CA_FILE)),
                *("--ui-port", "8910"),
            ],
            standalone_mode=False,
        ),
    ).json()

    assert _expiry(clients / CA_FILE) < _expiry(served / SIDECAR_CERT)
    assert answered["certificate_expires"] == _expiry(served / SIDECAR_CERT)


def test_files_the_stanza_names_are_found_beside_it_and_shown_as_configured(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # as the server finds them: beside the file, wherever it is started
    base = tmp_path.resolve() / "configuration"
    certs = _certificates(base / "certs" / "..data")
    # as Kubernetes mounts a secret: each file a link into `..data`
    (base / "certs" / "tls.crt").symlink_to(Path("..data") / SIDECAR_CERT)
    (base / "certs" / "tls.key").symlink_to(Path("..data") / SIDECAR_KEY)
    (base / "tasks").mkdir()
    config = base / "sentinel.yaml"
    config.write_text(
        "sentinel:\n  name: lets_settings_through\n"
        "server:\n"
        "  ui_port: 8910\n"
        "  tls:\n"
        "    cert: certs/tls.crt\n"
        "    key: certs/./tls.key\n"
        "tasks: tasks\n"
    )
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)

    answered = _served(
        monkeypatch,
        lambda: serve_command.main(["--sentinel", str(config)], standalone_mode=False),
    ).json()

    assert [group["name"] for group in answered["groups"]] == [
        "Files",
        "Network",
        "Judging",
        "Evals and tasks",
        "Samples and sessions",
        "Record log",
    ]
    rows = _rows(answered)
    assert (rows["tasks"]["value"], rows["tasks"]["source"]) == (
        str(base / "tasks"),
        "file",
    )
    assert (rows["tls.cert"]["value"], rows["tls.cert"]["source"]) == (
        str(base / "certs" / "tls.crt"),
        "file",
    )
    assert rows["tls.key"]["value"] == str(base / "certs" / "tls.key")
    assert answered["tasks_loaded"] == 0
    assert answered["certificate_expires"] == _expiry(certs / SIDECAR_CERT)


def test_a_location_given_as_a_url_is_shown_without_what_can_hold_a_credential(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    given = "https://user:URL_USER@files.example/folder/config.yaml?access_token=URL_MARKER#URL_PART"

    def built(config: object) -> Protocol:
        # the file itself isn't read here: the sentinel is built as if it had been
        return lets_settings_through()

    monkeypatch.setattr(_serve, "sentinel_from_config", built)

    answered = _served(
        monkeypatch,
        lambda: serve_command.main(
            ["--sentinel", given, "--ui-port", "8910"], standalone_mode=False
        ),
    )

    shown = "https://files.example/config.yaml"
    configuration = answered.json()
    assert _rows(configuration)["sentinel"]["value"] == shown
    assert configuration["process"]["command_line"][1:3] == ["--sentinel", shown]
    assert not any(
        marker in answered.text for marker in ("URL_USER", "URL_MARKER", "URL_PART")
    )


def test_no_token_file_content_or_secret_is_ever_sent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("CLASSIFIER_KEY", ENDPOINT_KEY)
    monkeypatch.setenv("CLASSIFIER_PATH", "url-variable-marker")
    certs = _certificates(tmp_path / "certs")
    tasks = tmp_path / "tasks"
    tasks.mkdir()
    (tasks / "weather.yaml").write_text(
        "tasks:\n"
        "  - task: a-task-in-a-file\n"
        "    task_description: task-description-marker\n"
        "    samples: [{sample_id: sample-id-marker, sample_input: sample-input-marker}]\n"
    )
    generate = tmp_path / "generate.yaml"
    generate.write_text(
        "timeout: 61\nextra_headers: {x-every: generate-config-marker}\n"
    )
    config = tmp_path / "sentinel.yaml"
    config.write_text(
        "sentinel:\n  name: lets_settings_through\n"
        "server:\n"
        "  model_roles:\n"
        "    monitor:\n"
        "      model: mockllm/model\n"
        "      config:\n"
        "        timeout: 30\n"
        "        extra_headers: {x-role: role-config-marker}\n"
        "  endpoints:\n"
        "    classifier:\n"
        "      url: https://endpoint-host.internal/v1/${CLASSIFIER_PATH}?query=endpoint-query\n"
        "      headers:\n"
        '        authorization: "Bearer ${CLASSIFIER_KEY}"\n'
        "        x-literal: literal-header-marker\n"
        "  tls:\n"
        f"    cert: {certs / SIDECAR_CERT}\n"
        f"    key: {certs / SIDECAR_KEY}\n"
        "tasks: tasks\n"
    )

    answered = _served(
        monkeypatch,
        lambda: serve_command.main(
            [
                *("--sentinel", str(config)),
                *("--eval-port", "8901"),
                *("--ui-port", "8910"),
                *("--generate-config", str(generate)),
                "--model-role",
                "cli={model: mockllm/model, extra_headers: {x-cli: cli-role-marker}}",
                "--model-role=equals={model: mockllm/model, extra_headers: {x-cli: cli-equals-marker}}",
            ],
            standalone_mode=False,
        ),
    ).text

    # what the record log's start entry writes, and paths, are shown
    for shown in (
        str(certs / SIDECAR_KEY),
        str(generate),
        "lets_settings_through",
        "mockllm/model",
        "https://endpoint-host.internal/v1/${CLASSIFIER_PATH}?query=…",
        "x-literal",
        # the settings for every judge model that are limits, and header names
        '"timeout","value":61',
        "x-every",
        # a role's own header names, as those for every judge model are
        "x-cli",
        '"tasks_loaded":1',
    ):
        assert shown in answered
    pem = [
        line
        for file in (SIDECAR_CERT, SIDECAR_KEY)
        for line in (certs / file).read_text().splitlines()
        if not line.startswith("-----")
    ]
    for secret in (
        TOKEN,
        EVAL_TOKEN,
        ENDPOINT_KEY,
        "url-variable-marker",
        "endpoint-query",
        "literal-header-marker",
        "role-config-marker",
        "x-role",
        "generate-config-marker",
        "cli-role-marker",
        "cli-equals-marker",
        # the tasks registered beforehand are counted here, and shown by the
        # routes of their own
        "a-task-in-a-file",
        "task-description-marker",
        "sample-id-marker",
        "sample-input-marker",
        *pem,
    ):
        assert secret not in answered
