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
from inspect_sentinel.sidecar import Handler, _serve, _ui
from inspect_sentinel.sidecar._eval_endpoint import TOKEN_VARIABLE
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
from inspect_sentinel.sidecar.certs import SIDECAR_CERT, SIDECAR_KEY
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
    ("sample_expiry", 86400, "default", 86400),
    ("review_timeout", None, "default", None),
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
        "source": source,
        "default": default,
    }
    assert rows["sentinel"]["value"] == str(config.resolve())
    assert rows["sentinel"]["source"] == "command line"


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
    assert rows["tasks"]["value"] == str(tasks.resolve())
    assert rows["tls.cert"]["value"] == str(
        (tmp_path / "certs" / SIDECAR_CERT).resolve()
    )
    assert rows["tls.key"]["value"] == str((tmp_path / "certs" / SIDECAR_KEY).resolve())
    assert rows["tls.client_ca"]["value"] is None
    assert answered["tasks_loaded"] == 2
    served = x509.load_pem_x509_certificate(
        (tmp_path / "certs" / SIDECAR_CERT).read_bytes()
    )
    assert answered["certificate_expires"] == (
        served.not_valid_after_utc.isoformat().replace("+00:00", "Z")
    )


def test_started_from_python_values_are_shown_without_source_or_default(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    handler = Handler(weather_rule(), judging_timeout=None, reject_status=503)

    from_apps = _get(
        apps(handler, port=8900, eval_port=8901, ui_port=8910)[-1].app
    ).json()
    from_serve = _served(
        monkeypatch,
        lambda: serve(
            handler,
            port=8900,
            ui_port=8910,
            envoy_header=["x-team"],
            record_log="stdout",
        ),
    ).json()

    for answered in (from_apps, from_serve):
        rows = _rows(answered)
        assert all(
            row["source"] is None and row["default"] is None for row in rows.values()
        )
        # no limit, as the record log writes it
        assert rows["judging_timeout"]["value"] is None
        assert rows["reject_status"]["value"] == 503
        assert rows["port"]["value"] == 8900
        assert rows["sentinel"]["value"] is None
        assert (answered["tasks_loaded"], answered["certificate_expires"]) == (
            None,
            None,
        )
    assert _rows(from_apps)["eval_port"]["value"] == 8901
    # only `serve` knows these
    assert _rows(from_apps)["envoy.headers"]["value"] is None
    assert _rows(from_apps)["record_log"]["value"] is None
    assert _rows(from_serve)["envoy.headers"]["value"] == ["x-team"]
    assert _rows(from_serve)["record_log"]["value"] == "stdout"


def test_no_token_file_content_or_secret_is_ever_sent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("CLASSIFIER_KEY", ENDPOINT_KEY)
    tasks = tmp_path / "tasks"
    tasks.mkdir()
    (tasks / "weather.yaml").write_text(
        "tasks:\n"
        "  - task: a-task-in-a-file\n    samples: [{sample_id: 1, sample_input: Hi.}]\n"
    )
    config = tmp_path / "sentinel.yaml"
    config.write_text(
        "sentinel:\n  name: lets_settings_through\n"
        "server:\n"
        "  endpoints:\n"
        "    classifier:\n"
        "      url: https://classifier.internal/v1/score\n"
        "      headers:\n"
        '        authorization: "Bearer ${CLASSIFIER_KEY}"\n'
        "tasks: tasks\n"
    )

    answered = _served(
        monkeypatch,
        lambda: serve_command.main(
            [
                *("--sentinel", str(config)),
                *("--eval-port", "8901"),
                *("--ui-port", "8910"),
            ],
            standalone_mode=False,
        ),
    ).text

    assert answered
    for secret in (
        TOKEN,
        EVAL_TOKEN,
        ENDPOINT_KEY,
        "a-task-in-a-file",
        "lets_settings_through",
    ):
        assert secret not in answered
