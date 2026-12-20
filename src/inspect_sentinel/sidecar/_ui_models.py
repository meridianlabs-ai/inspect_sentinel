import json
from pathlib import Path
from typing import Any, Literal

from pydantic import AwareDatetime, BaseModel, ConfigDict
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


API_PREFIX = "/api"
ROUTES: dict[str, type[BaseModel]] = {
    "/status": UiStatus,
    "/configuration": UiConfiguration,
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
