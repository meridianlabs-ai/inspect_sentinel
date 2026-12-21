import socket
from collections.abc import Callable
from datetime import datetime

from starlette.requests import Request
from starlette.responses import JSONResponse
from starlette.routing import Route

from ._handler import Handler
from ._ui_models import API_PREFIX, UiConfiguration, UiStatus


def read_status(
    handler: Handler,
    *,
    started: datetime,
    listen: str,
    notice: Callable[[], str | None] | None,
) -> UiStatus:
    return UiStatus(
        serving=not handler.record_log_failed,
        started=started,
        host=socket.gethostname(),
        listen=listen,
        notice=notice() if notice is not None else None,
    )


def api_routes(
    status: Callable[[], UiStatus], configuration: UiConfiguration
) -> list[Route]:
    async def get_status(request: Request) -> JSONResponse:
        return JSONResponse(
            status().model_dump(mode="json"), headers={"cache-control": "no-store"}
        )

    async def get_configuration(request: Request) -> JSONResponse:
        return JSONResponse(
            configuration.model_dump(mode="json"),
            headers={"cache-control": "no-store"},
        )

    return [
        Route(f"{API_PREFIX}/status", get_status, methods=["GET"]),
        Route(f"{API_PREFIX}/configuration", get_configuration, methods=["GET"]),
    ]
