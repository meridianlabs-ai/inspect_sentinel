from collections.abc import Awaitable, Callable
from datetime import datetime

from starlette.requests import Request
from starlette.responses import JSONResponse
from starlette.routing import Route

from ._handler import Handler
from ._ui_models import API_PREFIX, UiConfiguration, UiInFlight, UiStatus


def read_status(
    handler: Handler,
    *,
    started: datetime,
    host: str,
    listen: str,
    notice: Callable[[], str | None] | None,
) -> UiStatus:
    return UiStatus(
        serving=not handler.record_log_failed,
        started=started,
        host=host,
        listen=listen,
        notice=notice() if notice is not None else None,
    )


async def read_in_flight(handler: Handler) -> UiInFlight:
    counted = await handler.in_flight()
    return UiInFlight(
        judging=counted.judging,
        running=counted.awaiting_reply,
        human_review=counted.awaiting_review,
        max_agent_calls=counted.max_agent_calls,
    )


def api_routes(
    status: Callable[[], UiStatus],
    configuration: UiConfiguration,
    in_flight: Callable[[], Awaitable[UiInFlight]],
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

    async def get_in_flight(request: Request) -> JSONResponse:
        return JSONResponse(
            (await in_flight()).model_dump(mode="json"),
            headers={"cache-control": "no-store"},
        )

    return [
        Route(f"{API_PREFIX}/status", get_status, methods=["GET"]),
        Route(f"{API_PREFIX}/configuration", get_configuration, methods=["GET"]),
        Route(f"{API_PREFIX}/in-flight", get_in_flight, methods=["GET"]),
    ]
