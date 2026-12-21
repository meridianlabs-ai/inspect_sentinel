import json
from pathlib import Path
from typing import Any, Literal

from pydantic import AwareDatetime, BaseModel, ConfigDict, JsonValue
from pydantic.json_schema import models_json_schema


class UiStatus(BaseModel):
    """What the UI's header shows of the server."""

    model_config = ConfigDict(
        extra="forbid", json_schema_serialization_defaults_required=True
    )

    serving: bool
    started: AwareDatetime
    host: str
    listen: str
    notice: str | None = None


class UiInFlight(BaseModel):
    """The agent model calls in flight now, as the Overview page's in-flight strip counts them: counts only, naming no call, run or eval."""

    model_config = ConfigDict(
        extra="forbid", json_schema_serialization_defaults_required=True
    )

    judging: int
    """Calls being judged, counted as `max_agent_calls` counts them: a call whose request or reply is being judged takes one place, shared by up to three tries of it at once. A call waiting for a person isn't counted. Replies are always judged, so this can pass `max_agent_calls` for a while."""

    running: int
    """Tries sent to the provider whose reply hasn't finished coming back, a streamed reply until its stream ends. Each try counts: a call its client sent three times counts three times here, though it takes one place in `judging`."""

    human_review: int
    """Calls whose judging waits for a person's answer."""

    max_agent_calls: int
    """How many calls are judged at once, which `judging` is measured against. Always a number, at least 1: the limit can't be turned off."""


SettingValue = bool | int | float | str | list[str] | None
"""A setting's value as the UI is sent it: a file as its path, and a time with no limit as None."""

SettingSource = Literal["file", "command line", "default"]
"""Where a setting's value came from: the configuration file's `server` stanza, the command line, or the option's own default."""


class UiSetting(BaseModel):
    """One setting of the server, as the Configuration page lists it."""

    model_config = ConfigDict(
        extra="forbid", json_schema_serialization_defaults_required=True
    )

    key: str
    """Its name in the configuration file's `server` stanza, such as `judging_timeout` or `tls.cert`; `sentinel` and `tasks` are the file's own keys."""

    value: SettingValue
    """The value in force, or None where it is unset or has no limit."""

    unlimited: bool
    """Whether the value in force is no limit, such as a timeout of `inf`, which `value` gives as None."""

    source: SettingSource | None
    """Where the value came from, or None where that isn't known, as for a server started from Python."""

    default: SettingValue
    """The option's own default, or None where it has none, has no limit, or isn't known."""

    default_unlimited: bool
    """Whether the default is no limit, as `review_timeout`'s is, which `default` gives as None. False where the default isn't known."""


class UiSettingGroup(BaseModel):
    """Settings the Configuration page shows together, under a heading."""

    model_config = ConfigDict(
        extra="forbid", json_schema_serialization_defaults_required=True
    )

    name: str
    settings: list[UiSetting]


class UiVersions(BaseModel):
    """The versions the server runs, as the record log's `start` entry writes them."""

    model_config = ConfigDict(
        extra="forbid", json_schema_serialization_defaults_required=True
    )

    inspect_sentinel: str
    inspect_ai: str
    python: str


class UiProcess(BaseModel):
    """The server's process, as the Configuration page's Process card shows it."""

    model_config = ConfigDict(
        extra="forbid", json_schema_serialization_defaults_required=True
    )

    started: AwareDatetime
    """When the server started, as `/api/status` gives it."""

    host: str
    """The machine's host name, as `/api/status` gives it."""

    versions: UiVersions

    record_log_id: str | None
    """The id every entry of the record log names, or None without a record log."""

    command_line: list[str] | None
    """The command as click names it, such as `sentinel serve`, then each argument as given, with the value of an option that can hold free-form settings as `…`; None for a server started from Python."""


UiStage = Literal["model_input", "model_output", "tool_call", "tool_result"]
"""A stage of an agent's step that a monitor or protocol may watch."""


class UiSentinelNode(BaseModel):
    """A monitor or protocol of the running sentinel, as the record log's `start` entry records it."""

    model_config = ConfigDict(
        extra="forbid", json_schema_serialization_defaults_required=True
    )

    name: str
    """Its instance name: its key in a mapping, otherwise its registry name without the package."""

    registry_name: str
    """Its registry name, as the `start` entry writes it: an `inspect_sentinel` one without the package."""

    kind: Literal["monitor", "protocol"] | None
    """Whether it is a monitor or a protocol, or None where that isn't known."""

    stages: list[UiStage] | None
    """The stages it, or anything nested in it, watches, or None where they aren't known."""

    version: int | None
    """Its factory's version, or None where that is 0."""

    params: dict[str, JsonValue]
    """Its params as the `start` entry writes them, but for those holding nested monitors or protocols."""

    children: list["UiSentinelChildren"]
    """The monitors and protocols nested in it, by the param that holds them."""


class UiSentinelChildren(BaseModel):
    """The monitors and protocols one param of a monitor or protocol holds."""

    model_config = ConfigDict(
        extra="forbid", json_schema_serialization_defaults_required=True
    )

    param: str
    nodes: list[UiSentinelNode]


class UiModelRole(BaseModel):
    """A judge model role and the model it resolves to."""

    model_config = ConfigDict(
        extra="forbid", json_schema_serialization_defaults_required=True
    )

    role: str
    model: str


GenerateValue = bool | int | float | list[str] | dict[str, int | float] | None
"""A setting for every judge model as the UI is sent it: a limit as a number, `adaptive_connections` as on or off, a number or its bounds by name, `extra_headers` as the names of the headers, and None where the value is withheld."""


class UiGenerateSetting(BaseModel):
    """One of the settings for every judge model, `generate_config`."""

    model_config = ConfigDict(
        extra="forbid", json_schema_serialization_defaults_required=True
    )

    key: str

    value: GenerateValue
    """Its value; for `extra_headers` the names of the headers, never their values; None where it is withheld."""

    withheld: bool
    """Whether its value isn't sent, as it may be a secret: only the key is."""


class UiEndpoint(BaseModel):
    """An endpoint monitors may call with `Host.fetch`, as the record log's `start` entry records it."""

    model_config = ConfigDict(
        extra="forbid", json_schema_serialization_defaults_required=True
    )

    name: str

    url: str
    """The URL as written, before `${NAME}` is replaced."""

    methods: list[str]
    timeout: float
    max_retries: int
    idempotent: bool

    headers: list[str]
    """The names of the headers it sends, never their values."""


class UiConfiguration(BaseModel):
    """The settings the server runs with, which don't change while it runs."""

    model_config = ConfigDict(
        extra="forbid", json_schema_serialization_defaults_required=True
    )

    groups: list[UiSettingGroup]
    """Every setting, each in one group, in the order they are shown."""

    tasks_loaded: int | None
    """How many tasks were registered beforehand, which the `tasks` row counts, or None where there is no tasks folder and none were given."""

    certificate_expires: AwareDatetime | None
    """When the certificate in `tls.cert`, or one in its chain, expires, or None without TLS."""

    process: UiProcess

    sentinel: list[UiSentinelNode]
    """The sentinel's top layer: one node, or each of a list or mapping of them, in order."""

    model_roles: list[UiModelRole] | None
    """Each judge model role, or None for a host other than the server's own, whose roles aren't known."""

    generate_config: list[UiGenerateSetting] | None
    """The settings for every judge model that were given, in order, or None for a host other than the server's own."""

    endpoints: list[UiEndpoint]
    """The endpoints, in order; empty where there are none."""


API_PREFIX = "/api"
ROUTES: dict[str, type[BaseModel]] = {
    "/status": UiStatus,
    "/configuration": UiConfiguration,
    "/in-flight": UiInFlight,
}


def openapi() -> dict[str, Any]:
    """The OpenAPI 3.1 document of the health UI's API, with one `get` for each of `ROUTES`."""
    _, definitions = models_json_schema(
        [(model, "serialization") for model in ROUTES.values()],
        ref_template="#/components/schemas/{model}",
    )
    return {
        "openapi": "3.1.0",
        "info": {"title": "Sentinel UI API", "version": "1.0.0"},
        "paths": {
            API_PREFIX + path: {
                "get": {
                    "operationId": path.removeprefix("/"),
                    "responses": {
                        "200": {
                            "description": "Success",
                            "content": {
                                "application/json": {
                                    "schema": {
                                        "$ref": f"#/components/schemas/{model.__name__}"
                                    }
                                }
                            },
                        }
                    },
                }
            }
            for path, model in ROUTES.items()
        },
        "components": {"schemas": definitions.get("$defs", {})},
    }


OPENAPI_FILE = Path(__file__).parent.parent / "_view" / "openapi.json"
"""Where `openapi()` is kept, for the UI's client to be generated and tested against without running this package."""


if __name__ == "__main__":
    # rewrites the OpenAPI file; run after changing a model above
    OPENAPI_FILE.write_text(json.dumps(openapi(), indent=2) + "\n")
