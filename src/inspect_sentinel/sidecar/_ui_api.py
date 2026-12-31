from collections.abc import Awaitable, Callable, Mapping, Sequence
from datetime import datetime, timezone
from functools import lru_cache
from heapq import nsmallest
from typing import get_args

from pydantic import BaseModel
from starlette.requests import Request
from starlette.responses import JSONResponse, Response
from starlette.routing import Route

from ._handler import Handler
from ._registration import FileTask, SampleFacts
from ._state import KeptTask
from ._ui_calls import ERRORS, WINDOWS, CallCounts, percentile
from ._ui_decisions import DecisionCounts
from ._ui_details import without_credentials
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
    CutText,
    DecisionsResponse,
    EndedCall,
    EndedCallsResponse,
    EndpointsResponse,
    EndpointUse,
    ErrorResponse,
    InFlightResponse,
    ListedTask,
    MetadataInfo,
    ModelRolesResponse,
    ModelRoleUse,
    ModelUse,
    MonitorFailureInfo,
    MonitorInfo,
    MonitorScoreInfo,
    MonitorsResponse,
    NotJudgedCount,
    NotJudgedReason,
    SampleResponse,
    SeenSample,
    SessionInfo,
    SessionResponse,
    SessionsResponse,
    StageDecisions,
    StatusResponse,
    TaskDetail,
    TaskMessage,
    TaskResponse,
    TaskSampleDetail,
    TaskSampleInfo,
    TaskSampleResponse,
    TasksResponse,
    TaskToolInfo,
    UnreadableCode,
    Window,
)
from ._ui_monitors import MonitorCounts
from ._ui_roles import RoleCounts, Used
from ._ui_runs import SeenSample as KeptSample
from ._ui_runs import SeenSamples
from ._ui_sessions import SeenSession, SessionRow, Sessions
from ._ui_steps import plain_id
from ._ui_tasks import (
    MAX_INPUT,
    MAX_SAMPLES,
    MAX_SUMMARY,
    MAX_TASK_NAME,
    MAX_TASKS,
    MAX_TEXT,
    MAX_TOOLS,
    EvalTasks,
    FileTasks,
    KeptPages,
    Once,
    bounded_text,
    browser_int,
    capped_int,
    cut,
    input_messages,
    input_preview,
    metadata_entries,
    task_name,
    wire_json,
)


class UiJson(JSONResponse):
    """An answer of the health UI's API. Nothing a string in it holds keeps it from being sent: see `wire_json`."""

    def render(self, content: object) -> bytes:
        return wire_json(content).encode("utf-8")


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


async def read_in_flight(handler: Handler) -> InFlightResponse:
    counted = await handler.in_flight()
    return InFlightResponse(
        judging=counted.judging,
        running=counted.awaiting_reply,
        human_review=counted.awaiting_review,
        awaiting_turn=counted.awaiting_turn,
        max_agent_calls=counted.max_agent_calls,
    )


def read_calls(counts: CallCounts, window: Window) -> CallsResponse:
    _, span = WINDOWS[window]
    counted, not_judged = counts.read(window)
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
        not_judged=[
            NotJudgedCount(
                reason=_reason(found.reason),
                unreadable_code=_code(found.code),
                count=found.count,
                failure=found.failure,
            )
            for found in not_judged
        ],
    )


def _reason(reason: str) -> NotJudgedReason:
    # only ever one of the server's own words for it
    for known in get_args(NotJudgedReason):
        if reason == known:
            return known
    return "other"


def _code(code: str | None) -> UnreadableCode | None:
    for known in get_args(UnreadableCode):
        if code == known:
            return known
    return None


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
    # an eval may say any number of epochs
    return browser_int(seen.samples * seen.epochs)


async def read_sessions(handler: Handler, sessions: Sessions) -> SessionsResponse:
    kept = await handler.kept_tasks()
    awaiting_reply = await handler.calls_awaiting_reply()
    return SessionsResponse(
        since=datetime.fromtimestamp(sessions.since, timezone.utc),
        capacity=sessions.capacity,
        total=sessions.total,
        sessions=[_session(row) for row in sessions.read(kept, awaiting_reply)],
    )


async def read_session(
    handler: Handler,
    sessions: Sessions,
    samples: SeenSamples,
    calls: EndedCalls,
    number: int,
) -> SessionResponse:
    kept = await handler.kept_tasks()
    row = sessions.find(number, kept, await handler.calls_awaiting_reply())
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
        epoch=capped_int(sample.epoch),
        attempt=capped_int(sample.attempt),
        calls=sample.calls,
        rejected=sample.rejected,
        terminated=sample.terminated,
        errors=sample.errors,
        judging_time=sample.judging_time,
        first_call=datetime.fromtimestamp(sample.first_call, timezone.utc),
        last_call=datetime.fromtimestamp(sample.last_call, timezone.utc),
        state=sample.state,
    )


async def read_sample(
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
        kept = await handler.kept_tasks()
        row = sessions.find(sample.session, kept, await handler.calls_awaiting_reply())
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
                replaced=step.replaced,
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
        epoch=browser_int(call.name.epoch) if call.name is not None else None,
        attempt=browser_int(call.attempt),
        stage=call.stage,
        outcome=call.outcome,
        reason=call.reason,
        unreadable_code=call.unread.code if call.unread is not None else None,
        unreadable_detail=call.unread.detail if call.unread is not None else None,
        failure=call.reason in ERRORS,
        request_passed=call.request_passed,
        mark=call.mark,
        judging_time=call.judging_time,
        call_id=call.call_id,
        rejected_steps=call.rejected_steps,
        stopped_at=call.stopped_at,
        decided_by=call.stopped_by,
        top_score=call.top_score,
    )


def read_ended(calls: EndedCalls) -> EndedCallsResponse:
    return EndedCallsResponse(
        since=datetime.fromtimestamp(calls.since, timezone.utc),
        capacity=calls.capacity,
        total=calls.total,
        stopped_total=calls.stopped_total,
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
            model=without_credentials(counted.row.model),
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


def _cut(text: str | None, most: int) -> CutText | None:
    # nothing given, or given empty, is shown as nothing
    if not text:
        return None
    shown, was_cut = cut(text, most)
    return CutText(text=shown, cut=was_cut)


_METADATA: Once[MetadataInfo] = Once()
# the metadata of each task and sample as its page shows it, worked out once
# for as long as the server holds what it is of


def _metadata(
    owner: object, metadata: Mapping[str, object], keep: bool = True
) -> MetadataInfo | None:
    # `owner` is what holds the metadata: a tasks file's task, a registration
    # or a sample's facts, none of which changes once it is held. It isn't
    # kept for a tasks file's sample, whose whole page is among the latest
    # kept or isn't kept at all
    if not metadata:
        return None

    def make() -> MetadataInfo:
        entries, total = metadata_entries(metadata)
        return MetadataInfo(entries=entries, total=total)

    return _METADATA.of(owner, make) if keep else make()


MAX_PATH = 4096


def _preview(sample: SampleFacts) -> CutText | None:
    found = input_preview(sample)
    return CutText(text=found[0], cut=found[1]) if found is not None else None


def _file_name(task: FileTask) -> str | None:
    return task.file[:MAX_TASK_NAME] if task.file is not None else None


def _listed_file(number: int, task: FileTask) -> ListedTask:
    return ListedTask(
        registered="file",
        number=number,
        task=task.task[:MAX_TASK_NAME],
        eval_id=None,
        file=_file_name(task),
        description=_cut(task.task_description, MAX_SUMMARY),
        samples=len(task.samples),
        tools=len(task.tools),
        epochs=None,
    )


def _listed_eval(number: int, kept: KeptTask) -> ListedTask:
    registration = kept.registered.registration
    return ListedTask(
        registered="eval",
        number=number,
        task=task_name(kept.task),
        eval_id=plain_id(kept.eval_id),
        file=None,
        description=_cut(registration.task_description, MAX_SUMMARY),
        samples=len(kept.registered.sample_ids),
        tools=None,
        epochs=browser_int(registration.epochs),
    )


def _at(since: float) -> datetime:
    return datetime.fromtimestamp(since, timezone.utc)


def read_tasks(
    tasks: FileTasks,
    evals: EvalTasks | None = None,
    kept: Sequence[KeptTask] = (),
    since: float = 0.0,
    *,
    files: Sequence[ListedTask] | None = None,
) -> TasksResponse:
    """The tasks the server holds: those registered beforehand, and those evals registered.

    Args:
        tasks: The tasks registered beforehand.
        evals: The numbers of the tasks evals registered, or None to list none of them.
        kept: The tasks evals registered that the server holds now.
        since: When the server began keeping sessions, in seconds since the epoch.
        files: The rows of the tasks registered beforehand, where they were made already.
    """
    rows = list(files) if files is not None else file_rows(tasks)
    registered = evals.read(kept) if evals is not None else []
    return TasksResponse(
        since=_at(since),
        total=len(tasks),
        eval_total=len(registered),
        tasks=[
            *rows,
            *(_listed_eval(number, task) for number, task in registered[:MAX_TASKS]),
        ],
    )


def file_rows(tasks: FileTasks) -> list[ListedTask]:
    """The rows of the tasks registered beforehand, which don't change while the server runs."""
    return [_listed_file(number, task) for number, task in tasks.listed()]


def file_task(tasks: FileTasks, number: int) -> TaskDetail | None:
    """A task registered beforehand as its page shows it, or None where there is none of that number."""
    task = tasks.find(number)
    if task is None:
        return None
    return TaskDetail(
        registered="file",
        number=number,
        task=task.task[:MAX_TASK_NAME],
        eval_id=None,
        file=_file_name(task),
        path=task.path[:MAX_PATH] if task.path is not None else None,
        description=_cut(task.task_description, MAX_TEXT),
        metadata=_metadata(task, task.metadata),
        tools=[
            TaskToolInfo(
                name=name[:MAX_TASK_NAME], registry_name=registry[:MAX_TASK_NAME]
            )
            for name, registry in nsmallest(MAX_TOOLS, task.tools.items())
        ],
        tools_total=len(task.tools),
        epochs=None,
        samples=[
            TaskSampleInfo(
                number=place,
                sample_id=bounded_text(sample.sample_id),
                description=_cut(sample.sample_description, MAX_SUMMARY),
                input=_preview(sample),
                details=True,
            )
            for place, sample in enumerate(task.samples[:MAX_SAMPLES], start=1)
        ],
        samples_total=len(task.samples),
    )


def read_task(tasks: FileTasks, number: int, since: float = 0.0) -> TaskResponse:
    return TaskResponse(since=_at(since), task=file_task(tasks, number))


def _sample_detail(
    place: int, sample: SampleFacts, keep: bool = True
) -> TaskSampleDetail:
    messages, total, messages_cut = input_messages(sample)
    given = sample.sample_input
    return TaskSampleDetail(
        number=place,
        sample_id=bounded_text(sample.sample_id),
        details=True,
        description=_cut(sample.sample_description, MAX_TEXT),
        # a string given empty is still the input, and is shown as one
        input=CutText(text=given[:MAX_INPUT], cut=len(given) > MAX_INPUT)
        if isinstance(given, str)
        else None,
        messages=[TaskMessage(role=role, text=text) for role, text in messages]
        if messages is not None
        else None,
        messages_total=total,
        messages_cut=messages_cut,
        metadata=_metadata(sample, sample.metadata, keep),
    )


def file_task_sample(
    tasks: FileTasks, number: int, place: int
) -> TaskSampleDetail | None:
    """A sample of a task registered beforehand as its page shows it, or None where there is none at that place."""
    sample = tasks.find_sample(number, place)
    return _sample_detail(place, sample, keep=False) if sample is not None else None


def read_task_sample(
    tasks: FileTasks, number: int, place: int, since: float = 0.0
) -> TaskSampleResponse:
    task = tasks.find(number)
    return TaskSampleResponse(
        since=_at(since),
        registered="file",
        task_number=number,
        task_found=task is not None,
        task=task.task[:MAX_TASK_NAME] if task is not None else None,
        sample=file_task_sample(tasks, number, place),
    )


def read_eval_task(
    evals: EvalTasks, kept: Sequence[KeptTask], number: int, since: float = 0.0
) -> TaskResponse:
    """A task an eval registered as its page shows it: what its registration said of the task, and which samples the eval runs."""
    found = evals.find(number, kept)
    if found is None:
        return TaskResponse(since=_at(since), task=None)
    registered = found.registered
    registration = registered.registration
    ids = evals.sample_ids(number, registered)
    samples: list[TaskSampleInfo] = []
    for place, id in enumerate(ids, start=1):
        facts = registered.samples.get(id)
        samples.append(
            TaskSampleInfo(
                number=place,
                sample_id=bounded_text(id),
                description=_cut(facts.sample_description, MAX_SUMMARY)
                if facts is not None
                else None,
                input=_preview(facts) if facts is not None else None,
                details=facts is not None,
            )
        )
    return TaskResponse(
        since=_at(since),
        task=TaskDetail(
            registered="eval",
            number=number,
            task=task_name(found.task),
            eval_id=plain_id(found.eval_id),
            file=None,
            path=None,
            description=_cut(registration.task_description, MAX_TEXT),
            metadata=_metadata(registration, registration.metadata),
            tools=[],
            tools_total=0,
            epochs=browser_int(registration.epochs),
            samples=samples,
            samples_total=len(registered.sample_ids),
        ),
    )


def read_eval_task_sample(
    evals: EvalTasks,
    kept: Sequence[KeptTask],
    number: int,
    place: int,
    since: float = 0.0,
) -> TaskSampleResponse:
    """A sample of a task an eval registered as its page shows it: its id, and its description, input and metadata while the server holds them, which is while a run of it is in progress."""
    found = evals.find(number, kept)
    sample: TaskSampleDetail | None = None
    if found is not None:
        ids = evals.sample_ids(number, found.registered)
        if 1 <= place <= len(ids):
            id = ids[place - 1]
            facts = found.registered.samples.get(id)
            sample = (
                _sample_detail(place, facts)
                if facts is not None
                else TaskSampleDetail(
                    number=place,
                    sample_id=bounded_text(id),
                    details=False,
                    description=None,
                    input=None,
                    messages=None,
                    messages_total=0,
                    messages_cut=False,
                    metadata=None,
                )
            )
    return TaskSampleResponse(
        since=_at(since),
        registered="eval",
        task_number=number,
        task_found=found is not None,
        task=task_name(found.task) if found is not None else None,
        sample=sample,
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


def _written(answer: BaseModel) -> bytes:
    # an answer as `UiJson` sends it, to keep and send again
    return wire_json(answer.model_dump(mode="json")).encode("utf-8")


def _at_once(
    read: Callable[[int], BaseModel | bytes],
) -> Callable[[int], Awaitable[BaseModel | bytes]]:
    # what is read with nothing waited for, as a route reads what is
    async def waited(number: int) -> BaseModel | bytes:
        return read(number)

    return waited


def _numbered(
    read: Callable[[int], Awaitable[BaseModel | bytes]], what: str, given_by: str
) -> Callable[[Request], Awaitable[Response]]:
    # a route that answers what is held under one number: an answer, or one
    # kept as it is sent (`_written`)
    bad = _bad_number(what, given_by)

    async def get(request: Request) -> Response:
        given = request.query_params.getlist("number")
        # given twice is refused rather than one of them taken
        number = _number(given[0]) if len(given) == 1 else None
        if number is None:
            return UiJson(
                bad.model_dump(mode="json"),
                status_code=400,
                headers={"cache-control": "no-store"},
            )
        answer = await read(number)
        if isinstance(answer, bytes):
            return Response(
                answer,
                media_type=UiJson.media_type,
                headers={"cache-control": "no-store"},
            )
        return UiJson(
            answer.model_dump(mode="json"),
            headers={"cache-control": "no-store"},
        )

    return get


def api_routes(
    status: Callable[[], StatusResponse],
    configuration: ConfigurationResponse,
    in_flight: Callable[[], Awaitable[InFlightResponse]],
    calls: Callable[[Window], CallsResponse],
    decisions: Callable[[], DecisionsResponse],
    sessions: Callable[[], Awaitable[SessionsResponse]],
    session: Callable[[int], Awaitable[SessionResponse]],
    sample: Callable[[int], Awaitable[SampleResponse]],
    call: Callable[[int], CallResponse],
    ended: Callable[[], EndedCallsResponse],
    monitors: Callable[[], MonitorsResponse],
    model_roles: Callable[[], ModelRolesResponse],
    endpoints: Callable[[], EndpointsResponse],
) -> list[Route]:
    async def get_status(request: Request) -> JSONResponse:
        return UiJson(
            status().model_dump(mode="json"), headers={"cache-control": "no-store"}
        )

    async def get_configuration(request: Request) -> JSONResponse:
        return UiJson(
            configuration.model_dump(mode="json"),
            headers={"cache-control": "no-store"},
        )

    async def get_in_flight(request: Request) -> JSONResponse:
        return UiJson(
            (await in_flight()).model_dump(mode="json"),
            headers={"cache-control": "no-store"},
        )

    async def get_calls(request: Request) -> JSONResponse:
        given = request.query_params.getlist("window") or [DEFAULT_WINDOW]
        # given twice is refused rather than one of them taken
        window = _WINDOWS.get(given[0]) if len(given) == 1 else None
        if window is None:
            return UiJson(
                _BAD_WINDOW.model_dump(mode="json"),
                status_code=400,
                headers={"cache-control": "no-store"},
            )
        return UiJson(
            calls(window).model_dump(mode="json"),
            headers={"cache-control": "no-store"},
        )

    async def get_decisions(request: Request) -> JSONResponse:
        return UiJson(
            decisions().model_dump(mode="json"),
            headers={"cache-control": "no-store"},
        )

    async def get_sessions(request: Request) -> JSONResponse:
        return UiJson(
            (await sessions()).model_dump(mode="json"),
            headers={"cache-control": "no-store"},
        )

    async def get_ended(request: Request) -> JSONResponse:
        return UiJson(
            ended().model_dump(mode="json"),
            headers={"cache-control": "no-store"},
        )

    async def get_monitors(request: Request) -> JSONResponse:
        return UiJson(
            monitors().model_dump(mode="json"),
            headers={"cache-control": "no-store"},
        )

    async def get_model_roles(request: Request) -> JSONResponse:
        return UiJson(
            model_roles().model_dump(mode="json"),
            headers={"cache-control": "no-store"},
        )

    async def get_endpoints(request: Request) -> JSONResponse:
        return UiJson(
            endpoints().model_dump(mode="json"),
            headers={"cache-control": "no-store"},
        )

    return [
        Route(f"{API_PREFIX}/status", get_status, methods=["GET"]),
        Route(f"{API_PREFIX}/configuration", get_configuration, methods=["GET"]),
        Route(f"{API_PREFIX}/in-flight", get_in_flight, methods=["GET"]),
        Route(f"{API_PREFIX}/calls", get_calls, methods=["GET"]),
        Route(f"{API_PREFIX}/decisions", get_decisions, methods=["GET"]),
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
            _numbered(_at_once(call), "call", "/calls/recent"),
            methods=["GET"],
        ),
        Route(f"{API_PREFIX}/calls/recent", get_ended, methods=["GET"]),
        Route(f"{API_PREFIX}/monitors", get_monitors, methods=["GET"]),
        Route(f"{API_PREFIX}/model-roles", get_model_roles, methods=["GET"]),
        Route(f"{API_PREFIX}/endpoints", get_endpoints, methods=["GET"]),
    ]


_BAD_TASK_SAMPLE = ErrorResponse(
    error=f"Two numbers must be given, each once, as a whole number from 1: `task`, a task's number, as {API_PREFIX}/tasks gives it, and `number`, a sample's number, as {API_PREFIX}/task gives it."
)


_KEPT_SAMPLES = 1024
# how many answers for a sample of a task registered beforehand are kept made


def task_routes(
    tasks: FileTasks,
    live: Callable[[], Awaitable[Sequence[KeptTask]]] | None = None,
    since: float = 0.0,
) -> list[Route]:
    """The routes for the tasks the server holds: those registered beforehand, which don't change while the server runs, and those evals registered, as they are when asked.

    What is shown of a task registered beforehand is made once and kept, so that asking again costs nothing however large the file made it: the rows of the list, each task's page as it is first asked for, kept as it is sent, and the latest samples asked for. The page of a task an eval registered is kept as it is sent too (`KeptPages`), for as long as the server holds its registration with the facts of its samples unchanged, so that an open page, which asks every few seconds, takes no work that grows with the task's samples: the server answers the health UI where it judges calls.

    Args:
        tasks: The tasks registered beforehand.
        live: Reads the tasks evals registered that the server holds now, in one step. None where it holds none.
        since: When the server began keeping sessions, in seconds since the epoch.
    """
    evals = EvalTasks()
    rows = file_rows(tasks)
    # one for each task there is, at most, as it is sent: a number no task
    # has is never kept
    pages: dict[int, bytes] = {}
    no_task = _written(TaskResponse(since=_at(since), task=None))

    def page(number: int) -> bytes:
        if number not in pages:
            made = file_task(tasks, number)
            if made is None:
                return no_task
            pages[number] = _written(TaskResponse(since=_at(since), task=made))
        return pages[number]

    eval_pages = KeptPages()

    async def kept_now() -> Sequence[KeptTask]:
        return await live() if live is not None else ()

    async def held() -> list[tuple[int, KeptTask]]:
        # the tasks evals registered, and no page kept of one that is gone
        numbered = evals.read(await kept_now())
        eval_pages.keep_only({number for number, _ in numbered})
        return numbered

    async def eval_page(number: int) -> bytes:
        numbered = await held()
        found = next((task for given, task in numbered if given == number), None)
        if found is None:
            return no_task
        kept = [task for _, task in numbered]
        return eval_pages.read(
            number,
            found.registered,
            evals.sample_ids(number, found.registered),
            lambda: _written(read_eval_task(evals, kept, number, since)),
        )

    @lru_cache(maxsize=_KEPT_SAMPLES)
    def sample_page(number: int, place: int) -> TaskSampleDetail | None:
        return file_task_sample(tasks, number, place)

    async def file_sample(number: int, place: int) -> TaskSampleResponse:
        task = tasks.find(number)
        return TaskSampleResponse(
            since=_at(since),
            registered="file",
            task_number=number,
            task_found=task is not None,
            task=task.task[:MAX_TASK_NAME] if task is not None else None,
            # asked of the tasks first, so that no place without a sample is kept
            sample=sample_page(number, place)
            if tasks.find_sample(number, place) is not None
            else None,
        )

    async def get_tasks(request: Request) -> JSONResponse:
        kept = [task for _, task in await held()]
        return UiJson(
            read_tasks(tasks, evals, kept, since, files=rows).model_dump(mode="json"),
            headers={"cache-control": "no-store"},
        )

    async def eval_sample(number: int, place: int) -> TaskSampleResponse:
        return read_eval_task_sample(evals, await kept_now(), number, place, since)

    def sample_route(
        read: Callable[[int, int], Awaitable[TaskSampleResponse]],
    ) -> Callable[[Request], Awaitable[JSONResponse]]:
        async def get(request: Request) -> JSONResponse:
            params = request.query_params
            given = [params.getlist("task"), params.getlist("number")]
            # given twice is refused rather than one of them taken
            numbers = [_number(each[0]) if len(each) == 1 else None for each in given]
            task, sample = numbers
            if task is None or sample is None:
                return UiJson(
                    _BAD_TASK_SAMPLE.model_dump(mode="json"),
                    status_code=400,
                    headers={"cache-control": "no-store"},
                )
            return UiJson(
                (await read(task, sample)).model_dump(mode="json"),
                headers={"cache-control": "no-store"},
            )

        return get

    return [
        Route(f"{API_PREFIX}/tasks", get_tasks, methods=["GET"]),
        Route(
            f"{API_PREFIX}/task",
            _numbered(_at_once(page), "task", "/tasks"),
            methods=["GET"],
        ),
        Route(f"{API_PREFIX}/task/sample", sample_route(file_sample), methods=["GET"]),
        Route(
            f"{API_PREFIX}/eval-task",
            _numbered(eval_page, "task", "/tasks"),
            methods=["GET"],
        ),
        Route(
            f"{API_PREFIX}/eval-task/sample",
            sample_route(eval_sample),
            methods=["GET"],
        ),
    ]
