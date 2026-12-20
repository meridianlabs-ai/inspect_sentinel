import json
from datetime import datetime
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict
from pydantic.json_schema import models_json_schema


class UiStatus(BaseModel):
    """What the UI's header shows of the server."""

    model_config = ConfigDict(
        extra="forbid", json_schema_serialization_defaults_required=True
    )

    serving: bool
    started: datetime
    host: str
    listen: str
    notice: str | None = None


API_PREFIX = "/api"
ROUTES: dict[str, type[BaseModel]] = {"/status": UiStatus}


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
