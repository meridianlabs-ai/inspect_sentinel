from collections.abc import Callable
from contextvars import ContextVar
from dataclasses import replace
from datetime import datetime, timedelta, timezone

import anyio
import httpx
import pytest
from pydantic import BaseModel
from starlette.applications import Starlette
from starlette.routing import Route

from inspect_sentinel import human, observe_only, sequential
from inspect_sentinel._context import Context
from inspect_sentinel._decorators import monitor, protocol
from inspect_sentinel._host import HumanAnswer, HumanQuestion
from inspect_sentinel._report import Decision, Escalations, Observation
from inspect_sentinel._step import BeforeGenerate, BeforeToolCall
from inspect_sentinel._types import Monitor, Protocol
from inspect_sentinel.sidecar import Handler, JudgingTimeoutError, Pass, Request
from inspect_sentinel.sidecar._handler import PENDING
from inspect_sentinel.sidecar._load import MAX_AGENT_CALLS
from inspect_sentinel.sidecar._record_log import RecordLogError
from inspect_sentinel.sidecar._ui_api import (
    api_routes,
    read_calls,
    read_decisions,
    read_in_flight,
    read_monitors,
    read_status,
    task_routes,
)
from inspect_sentinel.sidecar._ui_calls import CallCounts
from inspect_sentinel.sidecar._ui_decisions import DecisionCounts
from inspect_sentinel.sidecar._ui_details import monitor_rows
from inspect_sentinel.sidecar._ui_models import (
    API_PREFIX,
    ROUTES,
    CallResponse,
    CallsBucket,
    CallsResponse,
    CallStep,
    ConfigurationResponse,
    DecisionsResponse,
    EndedCall,
    EndedCallsResponse,
    EndpointInfo,
    EndpointsResponse,
    EndpointUse,
    ErrorResponse,
    GenerateSettingInfo,
    InFlightResponse,
    ModelRoleInfo,
    ModelRolesResponse,
    ModelRoleUse,
    ModelUse,
    MonitorFailureInfo,
    MonitorInfo,
    MonitorScoreInfo,
    MonitorsResponse,
    ProcessInfo,
    SampleResponse,
    SeenSample,
    SentinelChildrenInfo,
    SentinelNodeInfo,
    SessionInfo,
    SessionResponse,
    SessionsResponse,
    SettingGroup,
    SettingInfo,
    StageDecisions,
    StatusResponse,
    VersionsInfo,
    Window,
)
from inspect_sentinel.sidecar._ui_monitors import MonitorCounts
from inspect_sentinel.sidecar._ui_tasks import FileTasks
from tests.sidecar._traffic import (
    Gate,
    at_once,
    holding,
    inspect_headers,
    message,
    ran,
    reply,
    request,
    waits_at_requests,
    weather,
    weather_rule,
)

STARTED = datetime(2026, 1, 2, 3, 4, 5, tzinfo=timezone.utc)
STATUS = StatusResponse(
    serving=True,
    started=STARTED,
    host="sidecar-host",
    listen="127.0.0.1:8080",
    notice="A notice.",
)
CONFIGURATION = ConfigurationResponse(
    groups=[
        SettingGroup(
            name="Judging",
            settings=[
                SettingInfo(
                    key="judging_timeout",
                    value=30.0,
                    unlimited=False,
                    source="file",
                    default=600.0,
                    default_unlimited=False,
                ),
                SettingInfo(
                    key="review_timeout",
                    value=None,
                    unlimited=True,
                    source=None,
                    default=None,
                    default_unlimited=False,
                ),
            ],
        ),
        SettingGroup(
            name="Network",
            settings=[
                SettingInfo(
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
    process=ProcessInfo(
        started=STARTED,
        host="sidecar-host",
        versions=VersionsInfo(
            inspect_sentinel="1.0.0", inspect_ai="0.3.1", python="3.13.1"
        ),
        record_log_id="0123abcd",
        command_line=["sentinel serve", "--sentinel", "sentinel.yaml"],
    ),
    sentinel=[
        SentinelNodeInfo(
            name="threshold",
            registry_name="threshold",
            path="threshold",
            kind="protocol",
            stages=["tool_call"],
            version=None,
            params={"reject_at": 0.8},
            children=[
                SentinelChildrenInfo(
                    param="monitors",
                    nodes=[
                        SentinelNodeInfo(
                            name="suspicion",
                            registry_name="security_rules/suspicion",
                            path="suspicion",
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
    model_roles=[ModelRoleInfo(role="monitor", model="mockllm/model", settings=[])],
    generate_config=[
        GenerateSettingInfo(key="timeout", value=60, withheld=False),
        GenerateSettingInfo(key="extra_headers", value=["x-team"], withheld=False),
    ],
    endpoints=[
        EndpointInfo(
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

IN_FLIGHT = InFlightResponse(
    judging=14, running=3, human_review=1, awaiting_turn=2, max_agent_calls=60
)
CALLS = CallsResponse(
    window="1h",
    bucket_seconds=60,
    since=STARTED,
    calls=7,
    terminate=1,
    reject=2,
    errors=1,
    judged=5,
    judging_p50=0.8,
    judging_p95=2.1,
    buckets=[
        CallsBucket(
            start=STARTED,
            calls=3,
            terminate=1,
            reject=0,
            errors=0,
            judged=3,
            judging_p50=0.7,
            judging_p95=1.2,
        ),
        CallsBucket(
            start=STARTED + timedelta(seconds=60),
            calls=4,
            terminate=0,
            reject=2,
            errors=1,
            judged=2,
            judging_p50=None,
            judging_p95=None,
        ),
    ],
)
ENDED = EndedCallsResponse(
    since=STARTED,
    capacity=500,
    total=2,
    stopped_total=0,
    calls=[
        EndedCall(
            number=2,
            ended=STARTED + timedelta(minutes=4),
            named_by="eval",
            session=None,
            session_number=2,
            sample_number=7,
            eval_id="eval_789",
            task="philadelphia",
            sample_id="1",
            epoch=2,
            attempt=1,
            stage="tool_call",
            outcome="proceed",
            reason=None,
            mark="reject",
            judging_time=0.4,
            call_id="irid-a",
            rejected_steps=1,
            stopped_at="tool_call",
            decided_by="gate",
            top_score=0.9,
        ),
        EndedCall(
            number=1,
            ended=STARTED + timedelta(minutes=3),
            named_by=None,
            session=None,
            session_number=None,
            sample_number=None,
            eval_id=None,
            task=None,
            sample_id=None,
            epoch=None,
            attempt=None,
            stage=None,
            outcome=None,
            reason="busy",
            mark="errors",
            judging_time=None,
            call_id="exchange-1",
            rejected_steps=0,
            stopped_at=None,
            decided_by=None,
            top_score=None,
        ),
    ],
)
SESSION = SessionInfo(
    number=2,
    kind="eval",
    named_by="eval",
    session=None,
    eval_id="eval_789",
    task="philadelphia",
    samples=3,
    samples_seen=1,
    recounted=False,
    sample_runs=6,
    calls=5,
    rejected=1,
    terminated=0,
    errors=0,
    in_progress=1,
    started=STARTED + timedelta(minutes=1),
    last_call=STARTED + timedelta(minutes=4),
)
SESSIONS = SessionsResponse(
    since=STARTED,
    capacity=250,
    total=2,
    sessions=[
        SESSION,
        SessionInfo(
            number=1,
            kind="agent",
            named_by="opening",
            session="0123abcd",
            eval_id=None,
            task=None,
            samples=None,
            samples_seen=0,
            recounted=False,
            sample_runs=None,
            calls=2,
            rejected=0,
            terminated=1,
            errors=0,
            in_progress=0,
            started=STARTED,
            last_call=STARTED + timedelta(minutes=1),
        ),
    ],
)
ONE_SESSION = SessionResponse(
    since=STARTED,
    session=SESSION,
    samples=[
        SeenSample(
            number=1,
            sample_id="1",
            epoch=2,
            attempt=1,
            calls=5,
            rejected=1,
            terminated=0,
            errors=0,
            judging_time=3.5,
            first_call=STARTED + timedelta(minutes=2),
            last_call=STARTED + timedelta(minutes=4),
            state="open",
        )
    ],
    calls=[],
)
ONE_SAMPLE = SampleResponse(
    since=STARTED,
    sample=ONE_SESSION.samples[0],
    session=SESSION,
    calls=[ENDED.calls[0]],
)
ONE_CALL = CallResponse(
    since=STARTED,
    call=ENDED.calls[0],
    steps=[
        CallStep(
            stage="tool_call",
            judged=True,
            action="reject",
            decided_by="gate",
            monitors=[MonitorScoreInfo(path="gate/suspicion", score=0.9)],
            judging_time=0.4,
            replaced=False,
        ),
        CallStep(
            stage="tool_call",
            judged=False,
            action=None,
            decided_by=None,
            monitors=[],
            judging_time=None,
            replaced=False,
        ),
    ],
    steps_begun=2,
)
DECISIONS = DecisionsResponse(
    since=STARTED,
    stages=[
        StageDecisions(
            stage="tool_call",
            steps=9,
            proceed=5,
            modify=1,
            reject=1,
            terminate=1,
            undecided=1,
            judging_p50=0.02,
            judging_p95=0.4,
        ),
        StageDecisions(
            stage="tool_result",
            steps=0,
            proceed=0,
            modify=0,
            reject=0,
            terminate=0,
            undecided=0,
            judging_p50=None,
            judging_p95=None,
        ),
    ],
)
MONITORS = MonitorsResponse(
    since=STARTED,
    monitors=[
        MonitorInfo(
            name="suspicion",
            path="suspicion",
            registry_name="security_rules/suspicion",
            stage="tool_call",
            runs=9,
            reported=5,
            abstained=2,
            failed=1,
            cancelled=1,
            working_p50=0.4,
            working_p95=1.9,
            mean_score=0.32,
            scores=[1, 1, 0, 2, 0, 0, 0, 0, 0, 1],
            out_of_range=0,
            last_failure=MonitorFailureInfo(
                exception="TimeoutError", at=STARTED + timedelta(minutes=3)
            ),
        ),
        MonitorInfo(
            name="suspicion",
            path="other/suspicion",
            registry_name="security_rules/suspicion",
            stage="tool_call",
            runs=0,
            reported=0,
            abstained=0,
            failed=0,
            cancelled=0,
            working_p50=None,
            working_p95=None,
            mean_score=None,
            scores=[0] * 10,
            out_of_range=0,
            last_failure=None,
        ),
    ],
)

MODEL_ROLES = ModelRolesResponse(
    since=STARTED,
    roles=[
        ModelRoleUse(
            role="monitor",
            model="anthropic/claude-haiku-4-5",
            calls=1204,
            failed=3,
            input_tokens=41_200_000,
            output_tokens=88_000,
            connections=9,
            max_connections=10,
            adaptive_max_connections=None,
            pool=1,
        ),
        ModelRoleUse(
            role="reviewer",
            model="anthropic/claude-sonnet-4-5",
            calls=0,
            failed=0,
            input_tokens=0,
            output_tokens=0,
            connections=9,
            max_connections=10,
            adaptive_max_connections=None,
            pool=1,
        ),
    ],
    other=ModelUse(calls=2, failed=0, input_tokens=120, output_tokens=4),
)

ENDPOINTS = EndpointsResponse(
    since=STARTED,
    endpoints=[
        EndpointUse(name="classifier", calls=812, errors=4, p50=0.21, p95=0.94),
        EndpointUse(name="scorer", calls=0, errors=0, p50=None, p95=None),
    ],
)


def _routes() -> list[Route]:
    return _api_routes() + task_routes(FileTasks({}))


def _api_routes() -> list[Route]:
    return api_routes(
        lambda: STATUS,
        CONFIGURATION,
        at_once(lambda: IN_FLIGHT),
        lambda window: CALLS.model_copy(update={"window": window}),
        lambda: DECISIONS,
        at_once(lambda: SESSIONS),
        at_once(lambda number: ONE_SESSION),
        at_once(lambda number: ONE_SAMPLE),
        lambda number: ONE_CALL,
        lambda: ENDED,
        lambda: MONITORS,
        lambda: MODEL_ROLES,
        lambda: ENDPOINTS,
    )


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
        ("/calls", CALLS),
        ("/decisions", DECISIONS),
        ("/sessions", SESSIONS),
        ("/session?number=2", ONE_SESSION),
        ("/sample?number=1", ONE_SAMPLE),
        ("/call?number=2", ONE_CALL),
        ("/calls/recent", ENDED),
        ("/monitors", MONITORS),
        ("/model-roles", MODEL_ROLES),
        ("/endpoints", ENDPOINTS),
    ],
)
async def test_each_route_answers_what_it_is_given(path: str, given: BaseModel) -> None:
    app = Starlette(routes=_api_routes())
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://sidecar"
    ) as client:
        answered = await client.get(f"{API_PREFIX}{path}")

    assert answered.status_code == 200
    assert answered.headers["cache-control"] == "no-store"
    assert answered.json() == given.model_dump(mode="json")
    assert ROUTES[path.partition("?")[0]].model_validate(answered.json()) == given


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
    def status(notice: Callable[[], str | None] | None) -> StatusResponse:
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

_NONE = {"judging": 0, "running": 0, "human_review": 0, "awaiting_turn": 0}


async def _counts(handler: Handler) -> dict[str, int]:
    return (await read_in_flight(handler)).model_dump(exclude={"max_agent_calls"})


@protocol
def _escalates() -> Protocol:
    async def decide(
        context: Context, step: BeforeToolCall, escalations: Escalations
    ) -> Decision | None:
        return Decision.escalate("every weather lookup is checked by a person")

    return decide


@protocol
def _waits_at_calls(gate: Gate) -> Protocol:
    async def decide(
        context: Context, step: BeforeToolCall, escalations: Escalations
    ) -> Decision | None:
        await gate.wait()
        return None

    return decide


@protocol
def _never_finishes() -> Protocol:
    async def decide(
        context: Context, step: BeforeGenerate, escalations: Escalations
    ) -> Decision | None:
        await anyio.sleep_forever()

    return decide


_DESK: ContextVar[tuple[anyio.Event, anyio.Event]] = ContextVar("_DESK")
"""The test's own events for `_desk`: set once the person is asked, and to answer."""


async def _desk(question: HumanQuestion) -> HumanAnswer:
    # a channel of the deployment's own, which waits until the test answers
    asked, answer = _DESK.get()
    asked.set()
    await answer.wait()
    return HumanAnswer("approve")


async def _none_in_flight(handler: Handler) -> None:
    # A call that is cancelled or let go while it waits for a person unwinds
    # after the step that let it go returns, and counts as judged until then,
    # as the limit counts it. The handler has no hook for that moment, so this
    # looks again until it has passed; the test's own time limit fails it.
    while await _counts(handler) != _NONE:
        await anyio.sleep(0.01)


def _asking(id: str) -> Request:
    # an agent's model call that no other makes
    return request(id, user_text=f"What is the weather in city {id}?")


def _from_eval(id: str, irid: str, *then: dict[str, object]) -> Request:
    return replace(request(id, then=then), headers=inspect_headers(irid=irid))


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

    assert await read_in_flight(handler) == InFlightResponse(
        **_NONE, max_agent_calls=MAX_AGENT_CALLS if limit is None else limit
    )


@pytest.mark.anyio
async def test_in_flight_counts_calls_as_they_are_judged_and_then_sent_on() -> None:
    gate = Gate()
    handler = Handler(waits_at_requests(gate), max_agent_calls=5)

    with anyio.fail_after(10):
        async with anyio.create_task_group() as group:
            group.start_soon(handler.request, _asking("a"))
            group.start_soon(handler.request, _asking("b"))
            await gate.holds(2)
            assert await read_in_flight(handler) == InFlightResponse(
                **_NONE | {"judging": 2}, max_agent_calls=5
            )
            gate.open.set()
    sent_on = await _counts(handler)
    assert await handler.reply(reply(message(weather("Oslo")), id="a")) == Pass()
    one_replied = await _counts(handler)
    await handler.reply_not_judged("b", "cut_off")
    cut_off = await _counts(handler)

    assert sent_on == _NONE | {"running": 2}
    assert one_replied == _NONE | {"running": 1}
    assert cut_off == _NONE


@pytest.mark.anyio
async def test_in_flight_counts_the_try_judged_those_waiting_their_turn_and_each_sent_on() -> (
    None
):
    # tries of one call sent at once are of one run, so one is judged, which
    # the limit counts, while the rest wait their turn, take no place, and
    # are counted apart, each of them; each try sent on awaits its own reply
    gate = Gate()
    handler = Handler(waits_at_requests(gate))
    tries = 4

    with anyio.fail_after(10):
        async with anyio.create_task_group() as group:
            for number in range(tries):
                group.start_soon(
                    handler.request, replace(_asking("a"), id=f"a-{number}")
                )
            await gate.holds(1)
            # the rest reach the line in their own time
            while (await _counts(handler))["awaiting_turn"] < tries - 1:
                await anyio.sleep(0.01)
            assert await _counts(handler) == _NONE | {
                "judging": 1,
                "awaiting_turn": tries - 1,
            }
            gate.open.set()

    assert await _counts(handler) == _NONE | {"running": tries}


@pytest.mark.anyio
async def test_in_flight_counts_replies_judged_past_the_limit() -> None:
    gate = Gate()
    handler = Handler(_waits_at_calls(gate), max_agent_calls=1)
    for id in ("a", "b"):
        assert await handler.request(_asking(id)) == Pass()

    with anyio.fail_after(10):
        async with anyio.create_task_group() as group:
            for id in ("a", "b"):
                group.start_soon(handler.reply, reply(message(weather("Oslo")), id=id))
            await gate.holds(2)
            assert await read_in_flight(handler) == InFlightResponse(
                **_NONE | {"judging": 2}, max_agent_calls=1
            )
            gate.open.set()

    assert await _counts(handler) == _NONE


@pytest.mark.anyio
async def test_in_flight_counts_a_call_held_for_a_person_apart() -> None:
    # every lookup is asked about, so the reply waits for a person, and the
    # call no longer counts as judged or as awaiting its reply
    handler = await holding(
        Handler(sequential([_escalates(), human(stages=["tool_call"])]))
    )

    with anyio.fail_after(10):
        async with handler.serving():
            assert await handler.request(_from_eval("x", "irid-1")) == Pass()
            awaiting = await _counts(handler)
            assert await handler.reply(reply(message(weather("Oslo")))) is PENDING
            asked = await _counts(handler)
            assert await handler.cancel_paused_request("irid-1", "eval_789")
            await _none_in_flight(handler)

    assert awaiting == _NONE | {"running": 1}
    assert asked == _NONE | {"human_review": 1}


@pytest.mark.anyio
async def test_a_call_approved_and_awaiting_its_resend_is_not_in_flight() -> None:
    # a person is asked about a tool's result, so the request isn't sent on
    # until the eval sends it again
    handler = await holding(Handler(human(stages=["tool_result"])))

    with anyio.fail_after(10):
        async with handler.serving():
            assert await handler.request(_from_eval("x", "irid-1")) == Pass()
            assert await handler.reply(reply(message(weather("Oslo")))) == Pass()
            result = _from_eval("y", "irid-2", *ran("Oslo", "Rain."))
            assert await handler.request(result) is PENDING
            asked = await _counts(handler)
            (question,) = await handler.reviews.list_pending("eval_789")
            await handler.answer_question("eval_789", question.id, "approve", None)
            judged = await handler.request_result("irid-2", "eval_789", wait=5)
            assert not isinstance(judged, str)
            assert judged.latest.state == "awaiting_resend"
            await _none_in_flight(handler)

    assert asked == _NONE | {"human_review": 1}


@pytest.mark.anyio
async def test_a_call_held_at_a_channel_of_its_own_is_in_human_review() -> None:
    # no eval names the call: the deployment's own channel asks the person
    asked, answer = anyio.Event(), anyio.Event()
    _DESK.set((asked, answer))
    handler = Handler(
        sequential([_escalates(), human(stages=["tool_call"], channel=_desk)])
    )
    assert await handler.request(_asking("x")) == Pass()

    with anyio.fail_after(10):
        async with anyio.create_task_group() as group:
            group.start_soon(handler.reply, reply(message(weather("Oslo"))))
            await asked.wait()
            assert await _counts(handler) == _NONE | {"human_review": 1}
            answer.set()

    assert await _counts(handler) == _NONE


@pytest.mark.anyio
@pytest.mark.parametrize("ends", ["judging timeout", "client gone"])
async def test_a_call_whose_judging_ends_unfinished_is_no_longer_in_flight(
    ends: str,
) -> None:
    timeout = ends == "judging timeout"
    handler = Handler(_never_finishes(), judging_timeout=0.1 if timeout else None)

    with anyio.fail_after(10):
        if timeout:
            with pytest.raises(JudgingTimeoutError):
                await handler.request(_asking("a"))
        else:
            async with anyio.create_task_group() as group:
                group.start_soon(handler.request, _asking("a"))
                await anyio.wait_all_tasks_blocked()
                assert await _counts(handler) == _NONE | {"judging": 1}
                group.cancel_scope.cancel()

    assert await _counts(handler) == _NONE


@pytest.mark.anyio
async def test_the_in_flight_route_answers_counts_and_nothing_else() -> None:
    gate = Gate()
    handler = Handler(waits_at_requests(gate), max_agent_calls=3)
    app = Starlette(
        routes=api_routes(
            lambda: STATUS,
            CONFIGURATION,
            lambda: read_in_flight(handler),
            lambda window: CALLS,
            lambda: DECISIONS,
            at_once(lambda: SESSIONS),
            at_once(lambda number: ONE_SESSION),
            at_once(lambda number: ONE_SAMPLE),
            lambda number: ONE_CALL,
            lambda: ENDED,
            lambda: MONITORS,
            lambda: MODEL_ROLES,
            lambda: ENDPOINTS,
        )
    )

    with anyio.fail_after(10):
        async with (
            httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app), base_url="http://sidecar"
            ) as client,
            anyio.create_task_group() as group,
        ):
            group.start_soon(handler.request, _asking("a"))
            await gate.holds(1)
            answered = await client.get(f"{API_PREFIX}/in-flight")
            gate.open.set()
            assert answered.status_code == 200
            assert answered.headers["cache-control"] == "no-store"
            assert answered.json() == {
                "judging": 1,
                "running": 0,
                "human_review": 0,
                "awaiting_turn": 0,
                "max_agent_calls": 3,
            }


# --- the calls chart ---


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("query", "window"),
    [
        ("", "1h"),
        ("?window=15m", "15m"),
        ("?window=1h", "1h"),
        ("?window=6h", "6h"),
        ("?window=24h", "24h"),
        # another parameter is ignored, as the other routes ignore any
        ("?other=1&window=6h", "6h"),
    ],
)
async def test_the_calls_route_answers_for_the_window_asked(
    query: str, window: str
) -> None:
    asked: list[str] = []

    def calls(window: Window) -> CallsResponse:
        asked.append(window)
        return CALLS.model_copy(update={"window": window})

    app = Starlette(
        routes=api_routes(
            lambda: STATUS,
            CONFIGURATION,
            at_once(lambda: IN_FLIGHT),
            calls,
            lambda: DECISIONS,
            at_once(lambda: SESSIONS),
            at_once(lambda number: ONE_SESSION),
            at_once(lambda number: ONE_SAMPLE),
            lambda number: ONE_CALL,
            lambda: ENDED,
            lambda: MONITORS,
            lambda: MODEL_ROLES,
            lambda: ENDPOINTS,
        )
    )
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://sidecar"
    ) as client:
        answered = await client.get(f"{API_PREFIX}/calls{query}")

    assert answered.status_code == 200
    assert answered.headers["cache-control"] == "no-store"
    assert asked == [window]
    assert answered.json()["window"] == window


@pytest.mark.anyio
@pytest.mark.parametrize(
    "query",
    [
        "?window=",
        "?window=1H",
        "?window=2h",
        "?window=60",
        "?window=1h%20",
        "?window=1h&window=1h",
        "?window=1h&window=6h",
    ],
)
async def test_the_calls_route_refuses_another_window(query: str) -> None:
    asked: list[str] = []

    def calls(window: Window) -> CallsResponse:
        asked.append(window)
        return CALLS

    app = Starlette(
        routes=api_routes(
            lambda: STATUS,
            CONFIGURATION,
            at_once(lambda: IN_FLIGHT),
            calls,
            lambda: DECISIONS,
            at_once(lambda: SESSIONS),
            at_once(lambda number: ONE_SESSION),
            at_once(lambda number: ONE_SAMPLE),
            lambda number: ONE_CALL,
            lambda: ENDED,
            lambda: MONITORS,
            lambda: MODEL_ROLES,
            lambda: ENDPOINTS,
        )
    )
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://sidecar"
    ) as client:
        answered = await client.get(f"{API_PREFIX}/calls{query}")

    assert answered.status_code == 400
    assert answered.headers["cache-control"] == "no-store"
    assert answered.json() == {
        "error": "The window must be given once, as one of 15m, 1h, 6h, 24h, or left out for 1h."
    }
    assert ErrorResponse.model_validate(answered.json())
    assert asked == []


@pytest.mark.anyio
async def test_the_calls_route_answers_counts_and_nothing_else() -> None:
    clock = [1000.0]
    counts = CallCounts(clock=lambda: clock[0], wall=lambda: STARTED.timestamp())
    handler = await holding(Handler(weather_rule()))
    handler.count_calls(counts)
    app = Starlette(
        routes=api_routes(
            lambda: STATUS,
            CONFIGURATION,
            at_once(lambda: IN_FLIGHT),
            lambda window: read_calls(counts, window),
            lambda: DECISIONS,
            at_once(lambda: SESSIONS),
            at_once(lambda number: ONE_SESSION),
            at_once(lambda number: ONE_SAMPLE),
            lambda number: ONE_CALL,
            lambda: ENDED,
            lambda: MONITORS,
            lambda: MODEL_ROLES,
            lambda: ENDPOINTS,
        )
    )
    for id, city in [("a", "Oslo"), ("b", "Tokyo")]:
        assert await handler.request(_from_eval(id, f"irid-{id}")) == Pass()
        await handler.reply(reply(message(weather(city)), id=id))
        clock[0] += 60.0

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://sidecar"
    ) as client:
        answered = (await client.get(f"{API_PREFIX}/calls?window=15m")).json()

    assert set(answered) == {
        "window",
        "bucket_seconds",
        "since",
        "calls",
        "terminate",
        "reject",
        "errors",
        "judged",
        "judging_p50",
        "judging_p95",
        "buckets",
        "not_judged",
    }
    assert (answered["window"], answered["bucket_seconds"]) == ("15m", 15)
    assert answered["since"] == "2026-01-02T03:04:05Z"
    assert (answered["calls"], answered["reject"]) == (2, 1)
    assert len(answered["buckets"]) == 60
    assert all(
        set(bucket)
        == {
            "start",
            "calls",
            "terminate",
            "reject",
            "errors",
            "judged",
            "judging_p50",
            "judging_p95",
        }
        for bucket in answered["buckets"]
    )
    # a bucket with no judged call has no percentiles, not zeros
    assert all(
        bucket["judging_p50"] is None and bucket["judging_p95"] is None
        for bucket in answered["buckets"]
        if not bucket["judged"]
    )
    # the judging times are left out here: they are compared in test_ui_calls
    marked = [
        {key: bucket[key] for key in bucket if not key.startswith("judging_")}
        for bucket in answered["buckets"]
        if bucket["calls"]
    ]
    assert answered["judged"] == 2
    assert marked == [
        {
            "start": "2026-01-02T03:04:00Z",
            "calls": 1,
            "terminate": 0,
            "reject": 0,
            "errors": 0,
            "judged": 1,
        },
        {
            "start": "2026-01-02T03:05:00Z",
            "calls": 1,
            "terminate": 0,
            "reject": 1,
            "errors": 0,
            "judged": 1,
        },
    ]


# --- the decisions table ---


@pytest.mark.anyio
async def test_the_decisions_route_answers_counts_and_nothing_else() -> None:
    handler = Handler(weather_rule())
    counts = DecisionCounts(handler.watched_stages, wall=lambda: STARTED.timestamp())
    handler.count_decisions(counts)
    app = Starlette(
        routes=api_routes(
            lambda: STATUS,
            CONFIGURATION,
            at_once(lambda: IN_FLIGHT),
            lambda window: CALLS,
            lambda: read_decisions(counts),
            at_once(lambda: SESSIONS),
            at_once(lambda number: ONE_SESSION),
            at_once(lambda number: ONE_SAMPLE),
            lambda number: ONE_CALL,
            lambda: ENDED,
            lambda: MONITORS,
            lambda: MODEL_ROLES,
            lambda: ENDPOINTS,
        )
    )

    assert await handler.request(_asking("a")) == Pass()
    await handler.reply(reply(message(weather("Tokyo")), id="a"))
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://sidecar"
    ) as client:
        answered = await client.get(f"{API_PREFIX}/decisions")

    assert answered.status_code == 200
    assert answered.headers["cache-control"] == "no-store"
    body = answered.json()
    assert set(body) == {"since", "stages"}
    (row,) = body["stages"]
    assert set(row) == {
        "stage",
        "steps",
        "proceed",
        "modify",
        "reject",
        "terminate",
        "undecided",
        "judging_p50",
        "judging_p95",
    }
    assert (row["stage"], row["steps"], row["reject"]) == ("tool_call", 1, 1)
    # the rule's explanation and message name the city, and neither is sent
    assert "Tokyo" not in answered.text


# --- the monitors table ---


@monitor
def _breaks() -> Monitor:
    async def check(context: Context, step: BeforeGenerate) -> Observation | None:
        raise ValueError("the request said: a secret")

    return check


@pytest.mark.anyio
async def test_the_monitors_route_answers_counts_and_nothing_else() -> None:
    handler = Handler(observe_only({"breaks": _breaks()}))
    counts = MonitorCounts(monitor_rows(handler), wall=lambda: STARTED.timestamp())
    handler.count_monitors(counts)
    app = Starlette(
        routes=api_routes(
            lambda: STATUS,
            CONFIGURATION,
            at_once(lambda: IN_FLIGHT),
            lambda window: CALLS,
            lambda: DECISIONS,
            at_once(lambda: SESSIONS),
            at_once(lambda number: ONE_SESSION),
            at_once(lambda number: ONE_SAMPLE),
            lambda number: ONE_CALL,
            lambda: ENDED,
            lambda: read_monitors(counts),
            lambda: MODEL_ROLES,
            lambda: ENDPOINTS,
        )
    )

    assert await handler.request(_asking("a")) == Pass()
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://sidecar"
    ) as client:
        answered = await client.get(f"{API_PREFIX}/monitors")

    assert answered.status_code == 200
    assert answered.headers["cache-control"] == "no-store"
    body = answered.json()
    assert set(body) == {"since", "monitors"}
    assert body["since"] == "2026-01-02T03:04:05Z"
    (row,) = body["monitors"]
    assert set(row) == {
        "name",
        "path",
        "registry_name",
        "stage",
        "runs",
        "reported",
        "abstained",
        "failed",
        "cancelled",
        "working_p50",
        "working_p95",
        "mean_score",
        "scores",
        "out_of_range",
        "last_failure",
    }
    assert (row["name"], row["path"], row["stage"], row["failed"]) == (
        "breaks",
        "breaks",
        "model_input",
        1,
    )
    assert set(row["last_failure"]) == {"exception", "at"}
    assert row["last_failure"]["exception"] == "ValueError"
    assert "secret" not in answered.text


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("query", "asked_for"),
    [
        ("?number=7", [7]),
        ("?number=007", [7]),
        ("?other=1&number=12", [12]),
        ("", None),
        ("?number=", None),
        ("?number=0", None),
        ("?number=-1", None),
        ("?number=1.0", None),
        ("?number=+1", None),
        ("?number=%201", None),
        ("?number=seven", None),
        ("?number=٧", None),
        ("?number=" + "9" * 13, None),
        ("?number=1&number=1", None),
    ],
)
@pytest.mark.parametrize("route", ["session", "sample", "call"])
async def test_a_numbered_route_answers_for_one_whole_number_and_refuses_the_rest(
    query: str, asked_for: list[int] | None, route: str
) -> None:
    asked: list[int] = []

    async def session(number: int) -> SessionResponse:
        asked.append(number)
        return ONE_SESSION

    async def sample(number: int) -> SampleResponse:
        asked.append(number)
        return ONE_SAMPLE

    def call(number: int) -> CallResponse:
        asked.append(number)
        return ONE_CALL

    app = Starlette(
        routes=api_routes(
            lambda: STATUS,
            CONFIGURATION,
            at_once(lambda: IN_FLIGHT),
            lambda window: CALLS,
            lambda: DECISIONS,
            at_once(lambda: SESSIONS),
            session if route == "session" else at_once(lambda number: ONE_SESSION),
            sample if route == "sample" else at_once(lambda number: ONE_SAMPLE),
            call if route == "call" else lambda number: ONE_CALL,
            lambda: ENDED,
            lambda: MONITORS,
            lambda: MODEL_ROLES,
            lambda: ENDPOINTS,
        )
    )
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://sidecar"
    ) as client:
        answered = await client.get(f"{API_PREFIX}/{route}{query}")

    assert answered.headers["cache-control"] == "no-store"
    if asked_for is None:
        assert (answered.status_code, asked) == (400, [])
        # the refusal says whose number it is, and repeats nothing it was sent
        assert (
            f"a {route}'s number" in ErrorResponse.model_validate(answered.json()).error
        )
    else:
        assert (answered.status_code, asked) == (200, asked_for)
