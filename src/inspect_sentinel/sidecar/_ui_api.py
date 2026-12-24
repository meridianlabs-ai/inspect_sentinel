from collections.abc import Awaitable, Callable, Mapping
from datetime import datetime, timezone
from typing import get_args

from pydantic import BaseModel
from starlette.requests import Request
from starlette.responses import JSONResponse
from starlette.routing import Route

from ._handler import Handler
from ._ui_calls import WINDOWS, CallCounts, percentile
from ._ui_decisions import DecisionCounts
from ._ui_ended import EndedCall as KeptCall
from ._ui_ended import EndedCalls
from ._ui_endpoints import EndpointCounts
from ._ui_models import (
    API_PREFIX,
    DEFAULT_WINDOW,
    CallResponse,
    CallsBucket,
    CallsResponse,
    CallStep,
    ConfigurationResponse,
    DecisionsResponse,
    EndedCall,
    EndedCallsResponse,
    EndpointsResponse,
    EndpointUse,
    ErrorResponse,
    InFlightResponse,
    ModelRolesResponse,
    ModelRoleUse,
    ModelUse,
    MonitorFailureInfo,
    MonitorInfo,
    MonitorScoreInfo,
    MonitorsResponse,
    RecentEvent,
    RecentEventsResponse,
    SampleResponse,
    SeenSample,
    SessionInfo,
    SessionResponse,
    SessionsResponse,
    StageDecisions,
    StatusResponse,
    Window,
)
from ._ui_monitors import MonitorCounts
from ._ui_recent import RecentEvents
from ._ui_roles import RoleCounts, Used
from ._ui_runs import SeenSample as KeptSample
from ._ui_runs import SeenSamples
from ._ui_sessions import SeenSession, SessionRow, Sessions


def read_status(
    handler: Handler,
    *,
    started: datetime,
    host: str,
    listen: str,
    notice: Callable[[], str | None] | None,
) -> StatusResponse:
    return StatusResponse(
        serving=not handler.record_log_failed,
        started=started,
        host=host,
        listen=listen,
        notice=notice() if notice is not None else None,
    )


def read_in_flight(handler: Handler) -> InFlightResponse:
    counted = handler.in_flight()
    return InFlightResponse(
        judging=counted.judging,
        running=counted.awaiting_reply,
        human_review=counted.awaiting_review,
        max_agent_calls=counted.max_agent_calls,
    )


def read_calls(counts: CallCounts, window: Window) -> CallsResponse:
    _, span = WINDOWS[window]
    counted = counts.window(window)
    buckets = [
        CallsBucket(
            start=datetime.fromtimestamp(bucket.start, timezone.utc),
            calls=bucket.calls,
            terminate=bucket.terminate,
            reject=bucket.reject,
            errors=bucket.errors,
            judged=sum(bucket.judging),
            judging_p50=percentile(bucket.judging, 0.5),
            judging_p95=percentile(bucket.judging, 0.95),
        )
        for bucket in counted
    ]
    # the window's percentiles are read from its bins added up: percentiles
    # don't add up
    judging = [sum(bins) for bins in zip(*(b.judging for b in counted), strict=True)]
    return CallsResponse(
        window=window,
        bucket_seconds=span,
        since=datetime.fromtimestamp(counts.since, timezone.utc),
        calls=sum(bucket.calls for bucket in buckets),
        terminate=sum(bucket.terminate for bucket in buckets),
        reject=sum(bucket.reject for bucket in buckets),
        errors=sum(bucket.errors for bucket in buckets),
        judged=sum(judging),
        judging_p50=percentile(judging, 0.5),
        judging_p95=percentile(judging, 0.95),
        buckets=buckets,
    )


def read_decisions(counts: DecisionCounts) -> DecisionsResponse:
    return DecisionsResponse(
        since=datetime.fromtimestamp(counts.since, timezone.utc),
        stages=[
            StageDecisions(
                stage=counted.stage,
                steps=sum(counted.judging),
                proceed=counted.proceed,
                modify=counted.modify,
                reject=counted.reject,
                terminate=counted.terminate,
                undecided=counted.undecided,
                judging_p50=percentile(counted.judging, 0.5),
                judging_p95=percentile(counted.judging, 0.95),
            )
            for counted in counts.read()
        ],
    )


def read_recent(
    events: RecentEvents, calls: EndedCalls | None = None
) -> RecentEventsResponse:
    # the call each event is of, where it has ended and is still held
    of: Mapping[int, int] = calls.of_events() if calls is not None else {}
    return RecentEventsResponse(
        since=datetime.fromtimestamp(events.since, timezone.utc),
        capacity=events.capacity,
        total=events.total,
        events=[
            RecentEvent(
                number=event.number,
                at=datetime.fromtimestamp(event.at, timezone.utc),
                kind=event.kind,
                stage=event.stage,
                reason=event.reason,
                decided_by=event.decided_by,
                monitors=[
                    MonitorScoreInfo(path=monitor.path, score=monitor.score)
                    for monitor in event.monitors
                ],
                judging_time=event.judging_time,
                call_id=event.call_id,
                call_number=of.get(event.number),
            )
            for event in events.read()
        ],
    )


def _session(row: SessionRow) -> SessionInfo:
    seen = row.seen
    return SessionInfo(
        number=seen.number,
        kind=seen.kind,
        named_by=seen.named_by,
        session=seen.session,
        eval_id=seen.eval_id,
        task=seen.task,
        samples=seen.samples,
        samples_seen=seen.samples_seen,
        recounted=seen.recounted,
        sample_runs=_sample_runs(seen),
        calls=seen.calls,
        rejected=seen.rejected,
        terminated=seen.terminated,
        errors=seen.errors,
        in_progress=row.in_progress,
        started=datetime.fromtimestamp(seen.started, timezone.utc),
        last_call=datetime.fromtimestamp(seen.last_call, timezone.utc)
        if seen.last_call is not None
        else None,
    )


def _sample_runs(seen: SeenSession) -> int | None:
    if seen.samples is None or seen.epochs is None:
        return None
    return seen.samples * seen.epochs


def read_sessions(handler: Handler, sessions: Sessions) -> SessionsResponse:
    _, kept = handler.held_tasks()
    return SessionsResponse(
        since=datetime.fromtimestamp(sessions.since, timezone.utc),
        capacity=sessions.capacity,
        total=sessions.total,
        sessions=[
            _session(row) for row in sessions.read(kept, handler.calls_awaiting_reply())
        ],
    )


def read_session(
    handler: Handler,
    sessions: Sessions,
    samples: SeenSamples,
    calls: EndedCalls,
    number: int,
) -> SessionResponse:
    _, kept = handler.held_tasks()
    row = sessions.find(number, kept, handler.calls_awaiting_reply())
    since = datetime.fromtimestamp(sessions.since, timezone.utc)
    if row is None:
        return SessionResponse(since=since, session=None, samples=[], calls=[])
    return SessionResponse(
        since=since,
        session=_session(row),
        samples=[_sample(sample) for sample in samples.of_session(number)]
        if row.seen.kind == "eval"
        else [],
        calls=[_ended(call) for call in calls.of_session(number)]
        if row.seen.kind == "agent"
        else [],
    )


def _sample(sample: KeptSample) -> SeenSample:
    return SeenSample(
        number=sample.number,
        sample_id=sample.sample_id,
        epoch=sample.epoch,
        attempt=sample.attempt,
        calls=sample.calls,
        rejected=sample.rejected,
        terminated=sample.terminated,
        errors=sample.errors,
        judging_time=sample.judging_time,
        first_call=datetime.fromtimestamp(sample.first_call, timezone.utc),
        last_call=datetime.fromtimestamp(sample.last_call, timezone.utc),
        state=sample.state,
    )


def read_sample(
    handler: Handler,
    sessions: Sessions,
    samples: SeenSamples,
    calls: EndedCalls,
    number: int,
) -> SampleResponse:
    since = datetime.fromtimestamp(sessions.since, timezone.utc)
    sample = samples.find(number)
    if sample is None:
        return SampleResponse(since=since, sample=None, session=None, calls=[])
    row: SessionRow | None = None
    if sample.session is not None:
        _, kept = handler.held_tasks()
        row = sessions.find(sample.session, kept, handler.calls_awaiting_reply())
    return SampleResponse(
        since=since,
        sample=_sample(sample),
        session=_session(row) if row is not None else None,
        calls=[_ended(call) for call in calls.of_sample(number)],
    )


def read_call(sessions: Sessions, calls: EndedCalls, number: int) -> CallResponse:
    since = datetime.fromtimestamp(sessions.since, timezone.utc)
    call = calls.find(number)
    if call is None:
        return CallResponse(since=since, call=None, steps=[], steps_begun=0)
    return CallResponse(
        since=since,
        call=_ended(call),
        steps=[
            CallStep(
                stage=step.stage,
                judged=step.judged,
                action=step.action,
                decided_by=step.decided_by,
                monitors=[
                    MonitorScoreInfo(path=monitor.path, score=monitor.score)
                    for monitor in step.monitors
                ],
                judging_time=step.judging_time,
            )
            for step in call.steps
        ],
        steps_begun=call.steps_begun,
    )


def _ended(call: KeptCall) -> EndedCall:
    return EndedCall(
        number=call.number,
        ended=datetime.fromtimestamp(call.ended, timezone.utc),
        named_by=call.name.named_by if call.name is not None else None,
        session=call.name.session if call.name is not None else None,
        session_number=call.session,
        sample_number=call.sample,
        eval_id=call.name.eval_id if call.name is not None else None,
        task=call.name.task if call.name is not None else None,
        sample_id=call.name.sample_id if call.name is not None else None,
        epoch=call.name.epoch if call.name is not None else None,
        attempt=call.attempt,
        stage=call.stage,
        outcome=call.outcome,
        reason=call.reason,
        mark=call.mark,
        judging_time=call.judging_time,
        call_id=call.call_id,
    )


def read_ended(calls: EndedCalls) -> EndedCallsResponse:
    return EndedCallsResponse(
        since=datetime.fromtimestamp(calls.since, timezone.utc),
        capacity=calls.capacity,
        total=calls.total,
        calls=[_ended(call) for call in calls.read()],
    )


def read_monitors(counts: MonitorCounts) -> MonitorsResponse:
    monitors: list[MonitorInfo] = []
    for counted in counts.read():
        scored = sum(counted.scores)
        failure = counted.last_failure
        monitors.append(
            MonitorInfo(
                name=counted.row.name,
                path=counted.row.path,
                registry_name=counted.row.registry_name,
                stage=counted.row.stage,
                runs=counted.reported
                + counted.abstained
                + counted.failed
                + counted.cancelled,
                reported=counted.reported,
                abstained=counted.abstained,
                failed=counted.failed,
                cancelled=counted.cancelled,
                working_p50=percentile(counted.working, 0.5),
                working_p95=percentile(counted.working, 0.95),
                mean_score=counted.score_sum / scored if scored else None,
                scores=list(counted.scores),
                out_of_range=counted.out_of_range,
                last_failure=MonitorFailureInfo(exception=failure[0], at=failure[1])
                if failure is not None
                else None,
            )
        )
    return MonitorsResponse(
        since=datetime.fromtimestamp(counts.since, timezone.utc), monitors=monitors
    )


def read_model_roles(counts: RoleCounts | None, since: datetime) -> ModelRolesResponse:
    if counts is None:
        # a host other than the server's own, whose calls aren't counted
        return ModelRolesResponse(since=since, roles=None, other=None)
    roles = [
        ModelRoleUse(
            role=counted.row.role,
            model=counted.row.model,
            calls=counted.used.calls,
            failed=counted.used.failed,
            input_tokens=counted.used.input_tokens,
            output_tokens=counted.used.output_tokens,
            connections=counted.connections,
            max_connections=counted.row.max_connections,
            adaptive_max_connections=counted.row.adaptive_max_connections,
            pool=counted.row.pool,
        )
        for counted in counts.read()
    ]
    return ModelRolesResponse(
        since=datetime.fromtimestamp(counts.since, timezone.utc),
        roles=roles,
        other=_model_use(counts.other()),
    )


def _model_use(used: Used) -> ModelUse:
    return ModelUse(
        calls=used.calls,
        failed=used.failed,
        input_tokens=used.input_tokens,
        output_tokens=used.output_tokens,
    )


def read_endpoint_calls(
    counts: EndpointCounts | None, since: datetime
) -> EndpointsResponse:
    if counts is None:
        # a host other than the server's own, whose calls aren't counted
        return EndpointsResponse(since=since, endpoints=None)
    return EndpointsResponse(
        since=datetime.fromtimestamp(counts.since, timezone.utc),
        endpoints=[
            EndpointUse(
                name=counted.name,
                calls=counted.calls,
                errors=counted.errors,
                p50=percentile(counted.times, 0.5),
                p95=percentile(counted.times, 0.95),
            )
            for counted in counts.read()
        ],
    )


_WINDOWS: dict[str, Window] = {window: window for window in get_args(Window)}
_BAD_WINDOW = ErrorResponse(
    error=f"The window must be given once, as one of {', '.join(_WINDOWS)}, or left out for {DEFAULT_WINDOW}."
)


_MAX_NUMBER_DIGITS = 12
# more digits than any number the server gives has


def _bad_number(what: str, given_by: str) -> ErrorResponse:
    return ErrorResponse(
        error=f"The number must be given once, as a whole number from 1: a {what}'s number, as {API_PREFIX}{given_by} gives it."
    )


def _number(given: str) -> int | None:
    # digits only, so that nothing `int` would also take is taken
    if not given.isascii() or not given.isdigit() or len(given) > _MAX_NUMBER_DIGITS:
        return None
    return int(given) or None


def _numbered(
    read: Callable[[int], BaseModel], what: str, given_by: str
) -> Callable[[Request], Awaitable[JSONResponse]]:
    # a route that answers what is held under one number
    bad = _bad_number(what, given_by)

    async def get(request: Request) -> JSONResponse:
        given = request.query_params.getlist("number")
        # given twice is refused rather than one of them taken
        number = _number(given[0]) if len(given) == 1 else None
        if number is None:
            return JSONResponse(
                bad.model_dump(mode="json"),
                status_code=400,
                headers={"cache-control": "no-store"},
            )
        return JSONResponse(
            read(number).model_dump(mode="json"),
            headers={"cache-control": "no-store"},
        )

    return get


def api_routes(
    status: Callable[[], StatusResponse],
    configuration: ConfigurationResponse,
    in_flight: Callable[[], InFlightResponse],
    calls: Callable[[Window], CallsResponse],
    decisions: Callable[[], DecisionsResponse],
    recent: Callable[[], RecentEventsResponse],
    sessions: Callable[[], SessionsResponse],
    session: Callable[[int], SessionResponse],
    sample: Callable[[int], SampleResponse],
    call: Callable[[int], CallResponse],
    ended: Callable[[], EndedCallsResponse],
    monitors: Callable[[], MonitorsResponse],
    model_roles: Callable[[], ModelRolesResponse],
    endpoints: Callable[[], EndpointsResponse],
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
            in_flight().model_dump(mode="json"),
            headers={"cache-control": "no-store"},
        )

    async def get_calls(request: Request) -> JSONResponse:
        given = request.query_params.getlist("window") or [DEFAULT_WINDOW]
        # given twice is refused rather than one of them taken
        window = _WINDOWS.get(given[0]) if len(given) == 1 else None
        if window is None:
            return JSONResponse(
                _BAD_WINDOW.model_dump(mode="json"),
                status_code=400,
                headers={"cache-control": "no-store"},
            )
        return JSONResponse(
            calls(window).model_dump(mode="json"),
            headers={"cache-control": "no-store"},
        )

    async def get_decisions(request: Request) -> JSONResponse:
        return JSONResponse(
            decisions().model_dump(mode="json"),
            headers={"cache-control": "no-store"},
        )

    async def get_recent(request: Request) -> JSONResponse:
        return JSONResponse(
            recent().model_dump(mode="json"),
            headers={"cache-control": "no-store"},
        )

    async def get_sessions(request: Request) -> JSONResponse:
        return JSONResponse(
            sessions().model_dump(mode="json"),
            headers={"cache-control": "no-store"},
        )

    async def get_ended(request: Request) -> JSONResponse:
        return JSONResponse(
            ended().model_dump(mode="json"),
            headers={"cache-control": "no-store"},
        )

    async def get_monitors(request: Request) -> JSONResponse:
        return JSONResponse(
            monitors().model_dump(mode="json"),
            headers={"cache-control": "no-store"},
        )

    async def get_model_roles(request: Request) -> JSONResponse:
        return JSONResponse(
            model_roles().model_dump(mode="json"),
            headers={"cache-control": "no-store"},
        )

    async def get_endpoints(request: Request) -> JSONResponse:
        return JSONResponse(
            endpoints().model_dump(mode="json"),
            headers={"cache-control": "no-store"},
        )

    return [
        Route(f"{API_PREFIX}/status", get_status, methods=["GET"]),
        Route(f"{API_PREFIX}/configuration", get_configuration, methods=["GET"]),
        Route(f"{API_PREFIX}/in-flight", get_in_flight, methods=["GET"]),
        Route(f"{API_PREFIX}/calls", get_calls, methods=["GET"]),
        Route(f"{API_PREFIX}/decisions", get_decisions, methods=["GET"]),
        Route(f"{API_PREFIX}/decisions/recent", get_recent, methods=["GET"]),
        Route(f"{API_PREFIX}/sessions", get_sessions, methods=["GET"]),
        Route(
            f"{API_PREFIX}/session",
            _numbered(session, "session", "/sessions"),
            methods=["GET"],
        ),
        Route(
            f"{API_PREFIX}/sample",
            _numbered(sample, "sample", "/session"),
            methods=["GET"],
        ),
        Route(
            f"{API_PREFIX}/call",
            _numbered(call, "call", "/calls/recent"),
            methods=["GET"],
        ),
        Route(f"{API_PREFIX}/calls/recent", get_ended, methods=["GET"]),
        Route(f"{API_PREFIX}/monitors", get_monitors, methods=["GET"]),
        Route(f"{API_PREFIX}/model-roles", get_model_roles, methods=["GET"]),
        Route(f"{API_PREFIX}/endpoints", get_endpoints, methods=["GET"]),
    ]
