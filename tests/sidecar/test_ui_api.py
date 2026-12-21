from collections.abc import Awaitable, Callable
from dataclasses import replace
from datetime import datetime, timezone
from functools import partial
from typing import TypeVar

import anyio
import httpx
import pytest
from pydantic import BaseModel
from starlette.applications import Starlette
from starlette.routing import Route

from inspect_sentinel import human, sequential
from inspect_sentinel._context import Context
from inspect_sentinel._decorators import protocol
from inspect_sentinel._report import Decision, Escalations
from inspect_sentinel._step import BeforeToolCall
from inspect_sentinel._types import Protocol
from inspect_sentinel.sidecar import Handler, Pass, Request
from inspect_sentinel.sidecar._handler import PENDING
from inspect_sentinel.sidecar._load import MAX_AGENT_CALLS, TRIES_SHARING_A_PLACE
from inspect_sentinel.sidecar._record_log import RecordLogError
from inspect_sentinel.sidecar._ui_api import api_routes, read_in_flight, read_status
from inspect_sentinel.sidecar._ui_models import (
    API_PREFIX,
    ROUTES,
    UiConfiguration,
    UiEndpoint,
    UiGenerateSetting,
    UiInFlight,
    UiModelRole,
    UiProcess,
    UiSentinelChildren,
    UiSentinelNode,
    UiSetting,
    UiSettingGroup,
    UiStatus,
    UiVersions,
)
from tests.sidecar._traffic import (
    Gate,
    holding,
    inspect_headers,
    message,
    reply,
    request,
    waits_at_requests,
    weather,
    weather_rule,
)

T = TypeVar("T")

STARTED = datetime(2026, 1, 2, 3, 4, 5, tzinfo=timezone.utc)
STATUS = UiStatus(
    serving=True,
    started=STARTED,
    host="sidecar-host",
    listen="127.0.0.1:8080",
    notice="A notice.",
)
CONFIGURATION = UiConfiguration(
    groups=[
        UiSettingGroup(
            name="Judging",
            settings=[
                UiSetting(
                    key="judging_timeout",
                    value=30.0,
                    unlimited=False,
                    source="file",
                    default=600.0,
                    default_unlimited=False,
                ),
                UiSetting(
                    key="review_timeout",
                    value=None,
                    unlimited=True,
                    source=None,
                    default=None,
                    default_unlimited=False,
                ),
            ],
        ),
        UiSettingGroup(
            name="Network",
            settings=[
                UiSetting(
                    key="envoy.headers",
                    value=["x-team"],
                    unlimited=False,
                    source="command line",
                    default=[],
                    default_unlimited=False,
                )
            ],
        ),
    ],
    tasks_loaded=4,
    certificate_expires=STARTED,
    process=UiProcess(
        started=STARTED,
        host="sidecar-host",
        versions=UiVersions(
            inspect_sentinel="1.0.0", inspect_ai="0.3.1", python="3.13.1"
        ),
        record_log_id="0123abcd",
        command_line=["sentinel serve", "--sentinel", "sentinel.yaml"],
    ),
    sentinel=[
        UiSentinelNode(
            name="threshold",
            registry_name="threshold",
            kind="protocol",
            stages=["tool_call"],
            version=None,
            params={"reject_at": 0.8},
            children=[
                UiSentinelChildren(
                    param="monitors",
                    nodes=[
                        UiSentinelNode(
                            name="suspicion",
                            registry_name="security_rules/suspicion",
                            kind="monitor",
                            stages=["tool_call"],
                            version=2,
                            params={"rules": ["a", "b"]},
                            children=[],
                        )
                    ],
                )
            ],
        )
    ],
    model_roles=[UiModelRole(role="monitor", model="mockllm/model")],
    generate_config=[
        UiGenerateSetting(key="timeout", value=60, withheld=False),
        UiGenerateSetting(key="extra_headers", value=["x-team"], withheld=False),
    ],
    endpoints=[
        UiEndpoint(
            name="policy",
            url="https://policy.internal/${ENV}",
            methods=["GET"],
            timeout=5.0,
            max_retries=2,
            idempotent=False,
            headers=["authorization"],
        )
    ],
)

IN_FLIGHT = UiInFlight(judging=14, running=3, human_review=1, max_agent_calls=60)


async def _in_flight() -> UiInFlight:
    return IN_FLIGHT


def _routes() -> list[Route]:
    return api_routes(lambda: STATUS, CONFIGURATION, _in_flight)


class _Refusing:
    def write(self, entry: str) -> None:
        raise RecordLogError("The destination refused the entry.")


def _handler(*, failed: bool) -> Handler:
    handler = Handler(
        weather_rule(),
        record_log=_Refusing() if failed else None,
        record_log_fallback="fail_closed",
    )
    if failed:
        assert handler.flush_record_log(5)
    assert handler.record_log_failed is failed
    return handler


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("path", "given"),
    [
        ("/status", STATUS),
        ("/configuration", CONFIGURATION),
        ("/in-flight", IN_FLIGHT),
    ],
)
async def test_each_route_answers_what_it_is_given(path: str, given: BaseModel) -> None:
    app = Starlette(routes=_routes())
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://sidecar"
    ) as client:
        answered = await client.get(f"{API_PREFIX}{path}")

    assert answered.status_code == 200
    assert answered.headers["cache-control"] == "no-store"
    assert answered.json() == given.model_dump(mode="json")
    assert ROUTES[path].model_validate(answered.json()) == given


def test_every_route_in_the_document_is_served_and_no_other() -> None:
    served = {route.path for route in _routes()}

    assert served == {API_PREFIX + path for path in ROUTES}


@pytest.mark.parametrize("failed", [False, True])
def test_read_status_says_whether_the_server_is_serving(failed: bool) -> None:
    status = read_status(
        _handler(failed=failed),
        started=STARTED,
        host="sidecar-host",
        listen="127.0.0.1:8080",
        notice=None,
    )

    assert status.serving is (not failed)
    assert status.started == STARTED
    assert status.listen == "127.0.0.1:8080"
    assert status.host == "sidecar-host"


def test_read_status_carries_the_notice() -> None:
    def status(notice: Callable[[], str | None] | None) -> UiStatus:
        return read_status(
            _handler(failed=False),
            started=STARTED,
            host="sidecar-host",
            listen="127.0.0.1:8080",
            notice=notice,
        )

    assert status(lambda: "Heads up.").notice == "Heads up."
    assert status(None).notice is None


# --- the calls in flight ---

_NONE = {"judging": 0, "running": 0, "human_review": 0}


def _counts(in_flight: UiInFlight) -> dict[str, int]:
    return in_flight.model_dump(exclude={"max_agent_calls"})


@protocol
def _escalates() -> Protocol:
    async def decide(
        context: Context, step: BeforeToolCall, escalations: Escalations
    ) -> Decision | None:
        return Decision.escalate("every weather lookup is checked by a person")

    return decide


def _asking(id: str) -> Request:
    # an agent's model call that no other makes
    return request(id, user_text=f"What is the weather in city {id}?")


async def _while_judged(
    handler: Handler,
    gate: Gate,
    requests: list[Request],
    read: Callable[[], Awaitable[T]],
) -> T:
    # what `read` finds while the requests wait at the gate, which then opens
    found: list[T] = []
    with anyio.fail_after(10):
        async with anyio.create_task_group() as group:
            for each in requests:
                group.start_soon(handler.request, each)
            await gate.holds(len(requests))
            found.append(await read())
            gate.open.set()
    (only,) = found
    return only


@pytest.mark.anyio
@pytest.mark.parametrize("limit", [None, 1, 7])
async def test_in_flight_is_none_at_first_against_the_limit_in_force(
    limit: int | None,
) -> None:
    handler = (
        Handler(weather_rule())
        if limit is None
        else Handler(weather_rule(), max_agent_calls=limit)
    )

    in_flight = await read_in_flight(handler)

    assert in_flight == UiInFlight(
        **_NONE, max_agent_calls=MAX_AGENT_CALLS if limit is None else limit
    )


@pytest.mark.anyio
async def test_in_flight_counts_calls_as_they_are_judged_and_then_sent_on() -> None:
    gate = Gate()
    handler = Handler(waits_at_requests(gate), max_agent_calls=5)

    judging = await _while_judged(
        handler, gate, [_asking("a"), _asking("b")], partial(read_in_flight, handler)
    )
    sent_on = await read_in_flight(handler)
    assert await handler.reply(reply(message(weather("Oslo")), id="a")) == Pass()
    one_replied = await read_in_flight(handler)

    assert _counts(judging) == _NONE | {"judging": 2}
    assert judging.max_agent_calls == 5
    assert _counts(sent_on) == _NONE | {"running": 2}
    assert _counts(one_replied) == _NONE | {"running": 1}


@pytest.mark.anyio
async def test_in_flight_counts_tries_of_one_call_as_the_limit_does() -> None:
    # tries of one call sent at once share its place, up to as many as an SDK
    # sends, so the count is the one the limit is measured against
    gate = Gate()
    handler = Handler(waits_at_requests(gate))
    tries = TRIES_SHARING_A_PLACE + 1

    judging = await _while_judged(
        handler,
        gate,
        [replace(_asking("a"), id=f"a-{number}") for number in range(tries)],
        partial(read_in_flight, handler),
    )

    assert judging.judging == 2


@pytest.mark.anyio
async def test_in_flight_counts_a_call_held_for_a_person_apart() -> None:
    # every lookup is asked about, so the reply waits for a person, and the
    # call no longer counts as judged or as awaiting its reply
    handler = await holding(
        Handler(sequential([_escalates(), human(stages=["tool_call"])]))
    )
    sent = replace(_asking("x"), headers=inspect_headers(irid="irid-1"))

    with anyio.fail_after(10):
        async with handler.serving():
            assert await handler.request(sent) == Pass()
            awaiting = await read_in_flight(handler)
            assert await handler.reply(reply(message(weather("Oslo")))) is PENDING
            asked = await read_in_flight(handler)
            assert await handler.cancel_paused_request("irid-1", "eval_789")
            while _counts(cancelled := await read_in_flight(handler)) != _NONE:
                await anyio.sleep(0.01)

    assert _counts(awaiting) == _NONE | {"running": 1}
    assert _counts(asked) == _NONE | {"human_review": 1}
    assert _counts(cancelled) == _NONE


@pytest.mark.anyio
async def test_the_in_flight_route_answers_counts_and_nothing_else() -> None:
    gate = Gate()
    handler = Handler(waits_at_requests(gate), max_agent_calls=3)
    app = Starlette(
        routes=api_routes(
            lambda: STATUS, CONFIGURATION, lambda: read_in_flight(handler)
        )
    )

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://sidecar"
    ) as client:
        answered = await _while_judged(
            handler,
            gate,
            [_asking("a")],
            partial(client.get, f"{API_PREFIX}/in-flight"),
        )

    assert answered.status_code == 200
    assert answered.headers["cache-control"] == "no-store"
    assert answered.json() == {
        "judging": 1,
        "running": 0,
        "human_review": 0,
        "max_agent_calls": 3,
    }
