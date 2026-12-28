import json
import math
from collections.abc import Callable
from contextvars import ContextVar
from datetime import datetime, timedelta, timezone
from typing import Any, cast

import anyio
import pytest
from inspect_ai.util import Store

from inspect_sentinel import _host as _core_host
from inspect_sentinel import _times
from inspect_sentinel._context import Context
from inspect_sentinel._decorators import monitor, protocol
from inspect_sentinel._host import (
    AbstainedRecorder,
    HostContext,
    NoReportRecorder,
    Recorder,
)
from inspect_sentinel._protocols import concurrent, observe_only
from inspect_sentinel._report import Decision, Escalations, Observation
from inspect_sentinel._runner import run_sentinel
from inspect_sentinel._step import (
    AfterGenerate,
    AfterToolCall,
    BeforeGenerate,
    BeforeToolCall,
    Step,
)
from inspect_sentinel._types import Monitor, MonitorGroup, Protocol, Sentinels
from inspect_sentinel.sidecar import (
    Answer,
    Handler,
    JudgingTimeoutError,
    Pass,
    Refuse,
    Request,
)
from inspect_sentinel.sidecar._host import ListRecorder as SidecarListRecorder
from inspect_sentinel.sidecar._host import SidecarHost
from inspect_sentinel.sidecar._record_log import LoggedRecorder
from inspect_sentinel.sidecar._ui_api import read_monitors
from inspect_sentinel.sidecar._ui_calls import TIME_BINS, TIME_EDGES, time_bin
from inspect_sentinel.sidecar._ui_details import monitor_rows
from inspect_sentinel.sidecar._ui_models import MonitorInfo, MonitorsResponse
from inspect_sentinel.sidecar._ui_monitors import (
    MAX_EXCEPTION_NAME,
    SCORE_BINS,
    CountingRecorder,
    MonitorCounts,
    MonitorRow,
    score_bin,
)
from tests._fakes import FakeHost, NoReportListRecorder, before_step
from tests._http import Server
from tests.sidecar._traffic import (
    message,
    posts_to_classifier,
    reply,
    request,
    weather,
    weather_rule,
)

EPOCH = datetime(2026, 12, 20, 9, 0, tzinfo=timezone.utc)
STARTED = datetime(2026, 12, 20, 10, 15, 7, tzinfo=timezone.utc)
MARKER = "MARKER-7f3a-the-agent-sent-this"
"""Planted in a failing monitor's exception message, which the route must never send."""


# --- scores and their bins ---


@pytest.mark.parametrize(
    ("score", "bin"),
    [
        (0.0, 0),
        (0.0999, 0),
        (0.1, 1),
        (0.25, 2),
        (0.3, 3),
        (0.7, 7),
        (0.8999, 8),
        (0.9, 9),
        (1.0, 9),
        (-0.5, 0),
        (7.0, 9),
    ],
)
def test_a_score_falls_in_its_tenth_with_1_in_the_last(score: float, bin: int) -> None:
    assert score_bin(score) == bin


ROW = MonitorRow("m", "m", "m", "tool_call")


def _counts(*rows: MonitorRow) -> MonitorCounts:
    return MonitorCounts(rows or [ROW], wall=lambda: STARTED.timestamp())


def _row(counts: MonitorCounts, index: int = 0) -> MonitorInfo:
    return read_monitors(counts).monitors[index]


@pytest.mark.parametrize(
    ("suspicion", "scores", "mean", "out_of_range"),
    [
        (0.25, {2: 1}, 0.25, 0),
        # a structured score counts as its highest dimension
        ({"a": 0.1, "b": 0.85}, {8: 1}, 0.85, 0),
        # outside 0 to 1: counted at the end it passed
        (7.0, {9: 1}, 1.0, 1),
        (-2.0, {0: 1}, 0.0, 1),
        ({"a": 1.5, "b": 0.2}, {9: 1}, 1.0, 1),
        # not a number, which Observation's validation never lets through:
        # left out of the scores and the mean
        (math.nan, {}, None, 1),
        ({"a": math.nan}, {}, None, 1),
        ({}, {}, None, 1),
        ("high", {}, None, 1),
        (10**400, {9: 1}, 1.0, 1),
        (True, {9: 1}, 1.0, 0),
    ],
)
def test_a_score_is_counted_in_its_bin_and_the_mean_without_raising(
    suspicion: object,
    scores: dict[int, int],
    mean: float | None,
    out_of_range: int,
) -> None:
    counts = _counts()
    # built as a monitor that bypassed validation would build it
    observation = Observation.model_construct(suspicion=cast(Any, suspicion))

    counts.reported("m", "tool_call", observation, None)

    row = _row(counts)
    assert row.reported == row.runs == 1
    assert row.scores == [scores.get(i, 0) for i in range(SCORE_BINS)]
    assert row.mean_score == mean
    assert row.out_of_range == out_of_range


def test_a_run_of_another_instance_or_stage_is_not_counted() -> None:
    other = MonitorRow("n", "n", "m", "tool_call")
    counts = _counts(ROW, other, ROW)

    counts.abstained("m", "model_input", None)
    counts.abstained("x", "tool_call", None)
    counts.cancelled("n", "tool_call")

    # a row given twice is one row
    assert [(m.path, m.runs) for m in read_monitors(counts).monitors] == [
        ("m", 0),
        ("n", 1),
    ]


def test_the_memory_is_fixed_by_the_rows() -> None:
    rows = [MonitorRow(str(i), str(i), "m", "tool_call") for i in range(3)]
    counts = _counts(*rows)
    before = counts.nbytes

    for _ in range(1000):
        counts.reported("0", "tool_call", Observation.score(0.5), None)

    assert counts.nbytes == before == 3 * (TIME_BINS + SCORE_BINS) * 8


def test_a_failures_class_name_is_kept_to_100_characters() -> None:
    counts = _counts()
    long = type("Broken" * 30, (Exception,), {})

    counts.failed("m", "tool_call", long("a message"), None)

    failure = _row(counts).last_failure
    assert failure is not None
    assert failure.exception == ("Broken" * 30)[:MAX_EXCEPTION_NAME]
    assert len(failure.exception) == MAX_EXCEPTION_NAME == 100


# --- the counting recorder ---


def _recorder_protocols() -> list[type]:
    # every recorder protocol a host may implement, found rather than listed,
    # so that one added later is checked too
    return [
        found
        for found in vars(_core_host).values()
        if isinstance(found, type)
        and getattr(found, "_is_runtime_protocol", False)
        and found.__name__.endswith("Recorder")
    ]


def test_the_recorder_protocols_are_all_found() -> None:
    assert {p.__name__ for p in _recorder_protocols()} >= {
        "Recorder",
        "TimedRecorder",
        "AbstainedRecorder",
        "NoReportRecorder",
    }


@pytest.mark.parametrize(
    "inner",
    [
        lambda: SidecarListRecorder(),
        lambda: LoggedRecorder(SidecarListRecorder(), lambda record: None),
        lambda: NoReportListRecorder(),
    ],
    ids=["list", "logged", "no-report"],
)
@pytest.mark.parametrize("protocol", _recorder_protocols(), ids=lambda p: p.__name__)
def test_counting_is_every_recorder_protocol_the_recorder_it_wraps_is(
    inner: Callable[[], AbstainedRecorder], protocol: type
) -> None:
    wrapped = inner()
    counting = CountingRecorder(wrapped, _counts())

    # it is told of every function that returned None, to count abstentions,
    # whatever it wraps
    expected = isinstance(wrapped, protocol) or protocol is NoReportRecorder
    assert isinstance(counting, protocol) is expected


async def _judge(root: Protocol, recorder: Recorder) -> None:
    with anyio.fail_after(5):
        await run_sentinel(
            root,
            HostContext(host=FakeHost(), recorder=recorder, store=Store()),
            before_step(),
        )


@monitor
def _ends_as_told(outcome: str) -> Monitor:
    async def check(context: Context, step: BeforeToolCall) -> Observation | None:
        if outcome == "report":
            return Observation.score(0.5)
        if outcome == "raise":
            raise RuntimeError("monitor exploded")
        if outcome == "wait":
            await anyio.sleep_forever()
        return None

    return check


@pytest.mark.anyio
async def test_no_report_is_handed_on_to_a_recorder_that_takes_it() -> None:
    inner = NoReportListRecorder()
    counts = MonitorCounts([MonitorRow("m", "m", "_ends_as_told", "tool_call")])

    await _judge(
        observe_only({"m": _ends_as_told("none")}), CountingRecorder(inner, counts)
    )

    # the monitor, and observe_only above it, which decides nothing
    assert [(r.kind, r.path) for r in inner.timed] == [
        ("no_report", "m"),
        ("no_report", ""),
    ]
    assert read_monitors(counts).monitors[0].abstained == 1


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("outcome", "method"),
    [
        ("report", "record"),
        ("raise", "failed"),
        ("wait", "cancelled"),
        ("none", "no_report"),
    ],
)
async def test_a_raising_recorder_fails_the_layer_untouched_and_counts_nothing(
    outcome: str, method: str
) -> None:
    error = RuntimeError("the recorder broke")
    inner = NoReportListRecorder()

    def raises(*args: object, **kwargs: object) -> None:
        raise error

    setattr(inner, method, raises)
    counts = MonitorCounts([MonitorRow("m", "m", "_ends_as_told", "tool_call")])
    root = concurrent(
        {"m": _ends_as_told(outcome), "t": weather_rule("terminate", "Rome")}
        if outcome != "wait"
        else {"m": _ends_as_told(outcome), "t": _terminates_once_blocked()}
    )

    with pytest.raises(RuntimeError) as raised:
        await _judge(root, CountingRecorder(inner, counts))

    assert raised.value is error
    assert read_monitors(counts).monitors[0].runs == 0


@protocol
def _terminates_once_blocked() -> Protocol:
    async def decide(
        context: Context, step: Step, escalations: Escalations
    ) -> Decision | None:
        # once the monitor beside it waits
        await anyio.wait_all_tasks_blocked()
        return Decision.terminate("stop")

    return decide


# --- monitors through the handler ---


_WORKED: ContextVar[float] = ContextVar("worked", default=0.0)
"""How long the monitor in this task has worked, which no monitor running beside it in another task sees, so that the times each reads don't depend on which the scheduler runs first."""


class _Clock:
    """The clock the runner times monitors by, moved only by a test and by a monitor at work, so that each time is exact."""

    def __init__(self) -> None:
        self.at = 0.0

    def now(self) -> _times.Instant:
        at = self.at + _WORKED.get()
        return _times.Instant(EPOCH + timedelta(seconds=at), at)


_CLOCK = _Clock()


@pytest.fixture
def clock(monkeypatch: pytest.MonkeyPatch) -> _Clock:
    _CLOCK.at = 0.0
    monkeypatch.setattr(_times, "now", _CLOCK.now)
    return _CLOCK


WORK = {
    "Oslo": 0.2,
    "Paris": 0.03,
    "Lima": 2.0,
    "Rome": 0.0,
    "Huge": 0.5,
    "Slow": 0.1,
}
"""How long the monitor works at a lookup of each city, in seconds."""


def _works(city: str) -> None:
    _WORKED.set(_WORKED.get() + WORK[city])


@monitor
def by_city(offset: float = 0.0) -> Monitor:
    # scores Oslo 0.25 more `offset`, abstains on Paris, raises on Lima, is
    # cancelled at Rome, which a sibling rule terminates, scores Huge 7, and
    # never finishes at Slow, where a judging timeout cancels it
    async def check(context: Context, step: BeforeToolCall) -> Observation | None:
        city = str(step.call.arguments.get("location"))
        _works(city)
        if city == "Oslo":
            return Observation.score(0.25 + offset)
        if city == "Lima":
            raise RuntimeError(f"the classifier choked on {MARKER}")
        if city in ("Rome", "Slow"):
            await anyio.sleep_forever()
        if city == "Huge":
            return Observation.score(7.0)
        return None

    return check


def _sentinel() -> Protocol:
    return concurrent({"watch": by_city(), "rule": weather_rule("terminate", "Rome")})


class _Lines:
    def __init__(self) -> None:
        self.lines: list[str] = []

    def write(self, entry: str) -> None:
        self.lines.append(entry)

    def entries(self, handler: Handler) -> list[dict[str, Any]]:
        assert handler.flush_record_log(5)
        return [json.loads(line) for line in self.lines]


async def _looks_up(handler: Handler, city: str, n: int) -> Answer:
    # each lookup is a conversation of its own
    sent: Request = request(f"{city}-{n}", user_text=f"Weather {n} in {city}?")
    assert await handler.request(sent) == Pass()
    return await handler.reply(reply(message(weather(city)), id=f"{city}-{n}"))


async def _traffic(handler: Handler, cities: list[str]) -> list[Answer]:
    with anyio.fail_after(10):
        return [await _looks_up(handler, city, n) for n, city in enumerate(cities)]


def _counting(handler: Handler) -> MonitorCounts:
    counts = MonitorCounts(monitor_rows(handler), wall=lambda: STARTED.timestamp())
    handler.count_monitors(counts)
    return counts


def _nth(times: list[float], fraction: float) -> float:
    ordered = sorted(times)
    return ordered[max(1, math.ceil(fraction * len(ordered))) - 1]


def _in_bin_of(read: float | None, exact: float) -> bool:
    # within the bin the exact value falls in, its upper edge included
    index = time_bin(exact)
    lower = TIME_EDGES[index - 1] if index > 0 else 0.0
    upper = TIME_EDGES[index] if index < len(TIME_EDGES) else math.inf
    return read is not None and lower <= read <= upper


CITIES = ["Oslo", "Paris", "Lima", "Oslo", "Huge", "Rome"]


@pytest.mark.anyio
async def test_each_run_is_counted_as_the_runner_classified_it(clock: _Clock) -> None:
    lines = _Lines()
    handler = Handler(_sentinel(), record_log=lines)
    counts = _counting(handler)

    answers = await _traffic(handler, CITIES)

    assert [type(a) for a in answers] == [Pass] * 5 + [Refuse]
    (row,) = read_monitors(counts).monitors
    assert (row.name, row.path, row.stage) == ("watch", "watch", "tool_call")
    assert (row.runs, row.reported, row.abstained, row.failed, row.cancelled) == (
        6,
        3,
        1,
        1,
        1,
    )
    # Oslo twice at 0.25, Huge at 7 counted as 1
    assert row.scores == [0, 0, 2, 0, 0, 0, 0, 0, 0, 1]
    assert row.out_of_range == 1
    assert row.mean_score == pytest.approx((0.25 + 0.25 + 1.0) / 3)
    # the runs that finished, the cancelled one not among them
    worked = [WORK[c] for c in CITIES if c != "Rome"]
    assert _in_bin_of(row.working_p50, _nth(worked, 0.5))
    assert _in_bin_of(row.working_p95, _nth(worked, 0.95))
    # the failure's class, at the time the record log has for it
    entries = lines.entries(handler)
    (failed,) = [e for e in entries if e["type"] == "record" and e["status"] == "error"]
    assert MARKER in failed["error"]
    assert row.last_failure is not None
    assert row.last_failure.exception == "RuntimeError"
    assert row.last_failure.at == datetime.fromisoformat(failed["completed"])
    # and the record log's entries for the monitor agree
    statuses = [
        e["status"] for e in entries if e["type"] == "record" and e["path"] == "watch"
    ]
    assert (
        statuses.count("reported"),
        statuses.count("error"),
        statuses.count("cancelled"),
    ) == (row.reported, row.failed, row.cancelled)


@pytest.mark.anyio
async def test_the_route_never_sends_an_exception_message(clock: _Clock) -> None:
    handler = Handler(_sentinel())
    counts = _counting(handler)

    await _traffic(handler, ["Lima"])

    sent = json.dumps(read_monitors(counts).model_dump(mode="json"))
    assert MARKER not in sent
    assert "choked" not in sent
    assert '"exception": "RuntimeError"' in sent


@pytest.mark.anyio
async def test_a_monitor_that_never_ran_is_a_row_of_zeros(clock: _Clock) -> None:
    handler = Handler(_sentinel())

    counted = read_monitors(_counting(handler))

    assert counted == MonitorsResponse(
        since=STARTED,
        monitors=[
            MonitorInfo(
                name="watch",
                path="watch",
                registry_name="by_city",
                stage="tool_call",
                runs=0,
                reported=0,
                abstained=0,
                failed=0,
                cancelled=0,
                working_p50=None,
                working_p95=None,
                mean_score=None,
                scores=[0] * SCORE_BINS,
                out_of_range=0,
                last_failure=None,
            )
        ],
    )


@pytest.mark.anyio
async def test_nested_instances_of_one_registry_name_are_counted_apart(
    clock: _Clock,
) -> None:
    handler = Handler(
        concurrent(
            {
                "outer": observe_only({"watch": by_city(offset=0.5)}),
                "watch": by_city(),
                "rule": weather_rule("terminate", "Rome"),
            }
        )
    )
    counts = _counting(handler)

    await _traffic(handler, ["Oslo", "Paris"])

    rows = read_monitors(counts).monitors
    assert [(r.name, r.path, r.registry_name) for r in rows] == [
        ("watch", "outer/watch", "by_city"),
        ("watch", "watch", "by_city"),
    ]
    assert [r.scores.index(1) for r in rows] == [7, 2]
    assert [(r.runs, r.reported, r.abstained) for r in rows] == [(2, 1, 1)] * 2


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("given", "path"),
    [
        # one protocol is the root, at the empty path
        (lambda: observe_only(by_city()), "by_city"),
        (lambda: observe_only({"named": by_city()}), "named"),
        # a list or mapping runs under a concurrent() of its own
        (lambda: [observe_only(by_city()), weather_rule()], "observe_only/by_city"),
        (lambda: {"o": observe_only(by_city()), "r": weather_rule()}, "o/by_city"),
    ],
    ids=["root", "root-mapping", "list", "mapping"],
)
async def test_a_row_has_the_path_the_runner_records_its_monitor_at(
    given: Callable[[], Sentinels], path: str, clock: _Clock
) -> None:
    lines = _Lines()
    handler = Handler(given(), record_log=lines)
    counts = _counting(handler)

    await _traffic(handler, ["Oslo"])

    (row,) = read_monitors(counts).monitors
    assert (row.path, row.reported) == (path, 1)
    recorded = {
        e["path"]
        for e in lines.entries(handler)
        if e["type"] == "record" and e["factory"] == "by_city"
    }
    assert recorded == {path}


@monitor
def scores_every_stage() -> MonitorGroup:
    # a monitor watches one stage, so one that watches several is a group of
    # one function for each
    async def request(context: Context, step: BeforeGenerate) -> Observation | None:
        return Observation.score(0.5)

    async def output(context: Context, step: AfterGenerate) -> Observation | None:
        return None

    async def call(context: Context, step: BeforeToolCall) -> Observation | None:
        return Observation.score(0.95)

    async def result(context: Context, step: AfterToolCall) -> Observation | None:
        return Observation.score(0.0)

    return MonitorGroup(request, output, call, result)


@pytest.mark.anyio
async def test_a_monitor_watching_several_stages_has_a_row_for_each(
    clock: _Clock,
) -> None:
    handler = Handler(observe_only({"every": scores_every_stage()}))
    counts = _counting(handler)

    await _traffic(handler, ["Oslo"])

    rows = read_monitors(counts).monitors
    # the request, its reply and the reply's tool call; no tool result was
    # sent back
    assert [
        (r.name, r.stage, r.runs, r.reported, r.scores.index(1))
        for r in rows
        if r.reported
    ] == [
        ("every", "model_input", 1, 1, 5),
        ("every", "tool_call", 1, 1, 9),
    ]
    assert [(r.stage, r.runs, r.abstained) for r in rows if not r.reported] == [
        ("model_output", 1, 1),
        ("tool_result", 0, 0),
    ]


# --- counting changes nothing ---

# what differs from one run to the next whatever the handler does: the times
# taken from the real clock (when an entry was written, how long judging and
# a fetch took), the record log's id, and where the entries of monitors
# running at once fall, which trio's scheduler varies. The times the runner
# takes are of the faked clock, and are compared.
_VARYING = frozenset(
    {"time", "judging_time", "record_log", "id", "sequence", "sample_sequence"}
)


def _steady(entry: Any) -> Any:
    if isinstance(entry, dict):
        return {
            key: None if key in _VARYING else _steady(value)
            for key, value in cast(dict[str, Any], entry).items()
        }
    if isinstance(entry, list):
        return [_steady(item) for item in cast(list[Any], entry)]
    return entry


def _everything() -> Protocol:
    # a monitor that reports, abstains, raises and is cancelled by a sibling
    # or by the judging timeout; one that abstains after calling an endpoint;
    # and a MonitorGroup of a function for each stage
    return concurrent(
        {
            "watch": by_city(),
            "post": posts_to_classifier(),
            "every": scores_every_stage(),
            "rule": weather_rule("terminate", "Rome"),
        }
    )


async def _outcomes(handler: Handler, cities: list[str]) -> list[str]:
    # how each lookup ended: its answer, or the error it was refused with
    ended: list[str] = []
    with anyio.fail_after(10):
        for n, city in enumerate(cities):
            # each lookup a minute after the one before
            _CLOCK.at = 60.0 * n
            try:
                ended.append(repr(await _looks_up(handler, city, n)))
            except JudgingTimeoutError as ex:
                ended.append(type(ex).__name__)
    return ended


@pytest.mark.anyio
async def test_counting_monitors_leaves_the_outcome_and_the_record_log_as_they_were(
    clock: _Clock, http_server: Server
) -> None:
    host = SidecarHost(endpoints={"classifier": http_server.url})
    runs: list[tuple[list[str], list[str]]] = []
    try:
        # the host's first call opens its client, which can take longer than
        # the judging timeout the runs compared are given
        await _outcomes(Handler(_everything(), host=host), ["Oslo"])
        for counting in (False, True):
            clock.at = 0.0
            lines = _Lines()
            handler = Handler(
                _everything(), record_log=lines, host=host, judging_timeout=0.5
            )
            if counting:
                _counting(handler)
            answers = await _outcomes(handler, [*CITIES[:-1], "Slow", "Rome"])
            steady = [json.dumps(_steady(e)) for e in lines.entries(handler)]
            runs.append((answers, sorted(steady)))
    finally:
        await host.aclose()

    (without, logged_without), (counted, logged_counted) = runs
    assert counted == without
    assert "JudgingTimeoutError" in counted
    assert logged_counted == logged_without
    # each kind of run is in the log compared
    statuses = {json.loads(e).get("status") for e in logged_counted}
    assert {"reported", "abstained", "error", "cancelled"} <= statuses
    # and the times compared are the runner's, not all alike
    assert any(json.loads(e).get("working_time") for e in logged_counted)


@pytest.mark.anyio
async def test_a_handler_counts_no_monitor_until_told_where(clock: _Clock) -> None:
    handler = Handler(_sentinel())
    await _traffic(handler, ["Oslo"])
    counts = _counting(handler)

    assert read_monitors(counts).monitors[0].runs == 0
    with pytest.raises(ValueError, match="already counts"):
        handler.count_monitors(MonitorCounts([]))
