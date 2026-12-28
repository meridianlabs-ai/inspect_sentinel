from collections.abc import Mapping, Sequence
from typing import Any, cast

import anyio
import pytest
from inspect_ai.model import ChatMessage, GenerateConfig, ModelOutput
from inspect_ai.tool import ToolChoice, ToolInfo
from inspect_ai.util import Store

from inspect_sentinel import FetchError, HostResponse
from inspect_sentinel._context import Context, EvalContext
from inspect_sentinel._decorators import monitor, protocol
from inspect_sentinel._final import decide_final
from inspect_sentinel._host import Host, HostContext, HostNative, HumanAnswer
from inspect_sentinel._integration import Fetched, FunctionTimes
from inspect_sentinel._protocols import concurrent, observe_only
from inspect_sentinel._report import Decision, Escalations, Observation
from inspect_sentinel._runner import run_children, run_sentinel
from inspect_sentinel._step import BeforeToolCall, Step
from inspect_sentinel._types import Monitor, MonitorGroup, Protocol, Sentinels
from tests._fakes import (
    FakeHost,
    ListRecorder,
    NoReportListRecorder,
    Response,
    TimedListRecorder,
    TimedOnlyListRecorder,
    before_step,
)


async def run_with(root: Protocol, host: HostNative, recorder: ListRecorder) -> None:
    with anyio.fail_after(5):
        await run_sentinel(
            root,
            HostContext(host=host, recorder=recorder, store=Store()),
            before_step(),
        )


async def run(root: Protocol, host: HostNative) -> TimedListRecorder:
    recorder = TimedListRecorder()
    await run_with(root, host, recorder)
    return recorder


def fetches_of(recorder: TimedListRecorder) -> list[Fetched]:
    return [
        fetched
        for record in recorder.timed
        if record.times is not None
        for fetched in record.times.fetches
    ]


@monitor
def scores_a_fetch() -> Monitor:
    async def check(context: Context, step: BeforeToolCall) -> Observation | None:
        response = await context.host.fetch("classifier", json={"t": 1}, timeout=2.0)
        return Observation.score(response.json()["score"])

    return check


@protocol
def runs(children: Sentinels) -> Protocol:
    async def decide(
        context: Context, step: Step, escalations: Escalations
    ) -> Decision | None:
        await run_children(children, context, step)
        return Decision.proceed()

    return decide


@pytest.mark.anyio
async def test_a_monitors_fetch_reaches_the_host_and_is_recorded_with_it() -> None:
    host = FakeHost(responses=[Response(200, {}, b'{"score": 0.9}', attempts=2)])

    recorder = await run(runs({"m": scores_a_fetch()}), host)

    assert host.fetched == [
        {
            "endpoint": "classifier",
            "method": "POST",
            "json": {"t": 1},
            "params": None,
            "headers": None,
            "timeout": 2.0,
        }
    ]
    [observation] = [r.reported.report for r in recorder.records if r.context.path]
    assert observation == Observation.score(0.9)
    [fetched] = fetches_of(recorder)
    assert (
        fetched.endpoint,
        fetched.method,
        fetched.status,
        fetched.error,
        fetched.attempts,
    ) == ("classifier", "POST", 200, None, 2)
    assert fetched.time >= 0


@monitor
def fetches_with(method: str) -> Monitor:
    async def check(context: Context, step: BeforeToolCall) -> Observation | None:
        await context.host.fetch("classifier", method=method)
        return Observation.score(0.0)

    return check


@pytest.mark.parametrize("method", ["get", "Post", "PUT"])
@pytest.mark.anyio
async def test_a_calls_method_is_recorded_as_the_host_sends_it(method: str) -> None:
    host = FakeHost(responses=[Response(200, {}, b"{}")])

    recorder = await run(runs({"m": fetches_with(method)}), host)

    [fetched] = fetches_of(recorder)
    assert fetched.method == method.upper()


@pytest.mark.anyio
async def test_a_fetch_that_raises_is_recorded_with_its_kind() -> None:
    host = FakeHost(responses=[FetchError("x", kind="timeout", attempts=1)])

    recorder = await run(runs({"m": scores_a_fetch()}), host)

    [failed] = [r for r in recorder.timed if r.kind == "failed"]
    assert failed.path == "m"
    assert failed.times is not None
    [fetched] = failed.times.fetches
    assert (fetched.status, fetched.error, fetched.attempts) == (None, "timeout", 1)


class WithoutFetch:
    # a host from an inspect_ai older than the one that adds `fetch`
    eval: EvalContext | None = None

    async def generate(
        self,
        input: str | list[ChatMessage],
        *,
        model: str | None = None,
        role: str | None = None,
        tools: list[ToolInfo] | None = None,
        tool_choice: ToolChoice | None = None,
        config: GenerateConfig | None = None,
    ) -> ModelOutput:
        raise AssertionError("not called")

    async def input_budget(
        self,
        *,
        model: str | None = None,
        role: str | None = None,
        config: GenerateConfig | None = None,
    ) -> int:
        raise AssertionError("not called")

    async def count_tokens(
        self,
        input: str | list[ChatMessage],
        *,
        model: str | None = None,
        role: str | None = None,
        config: GenerateConfig | None = None,
    ) -> int:
        raise AssertionError("not called")

    async def ask_human(
        self, step: Step, escalations: Escalations, choices: Sequence[str]
    ) -> HumanAnswer:
        raise AssertionError("not called")


@pytest.mark.anyio
async def test_a_host_without_fetch_says_to_upgrade_inspect_ai() -> None:
    recorder = await run(
        runs({"m": scores_a_fetch()}), cast(HostNative, WithoutFetch())
    )

    [failure] = recorder.failures
    assert isinstance(failure.error, FetchError)
    assert failure.error.kind == "unsupported"
    assert "inspect_ai" in str(failure.error)


class WaitsForever(FakeHost):
    def __init__(self) -> None:
        super().__init__()
        self.started = anyio.Event()

    async def fetch(
        self,
        endpoint: str,
        *,
        method: str = "POST",
        json: Any = None,
        params: Mapping[str, str] | None = None,
        headers: Mapping[str, str] | None = None,
        timeout: float | None = None,
    ) -> HostResponse:
        self.started.set()
        await anyio.sleep_forever()
        raise AssertionError("unreachable")


@protocol
def terminates_once(started: anyio.Event) -> Protocol:
    async def decide(
        context: Context, step: Step, escalations: Escalations
    ) -> Decision | None:
        await started.wait()
        return Decision.terminate()

    return decide


@pytest.mark.anyio
async def test_a_fetch_cancelled_with_its_monitor_is_recorded_as_cancelled() -> None:
    host = WaitsForever()
    root = concurrent({"m": scores_a_fetch(), "t": terminates_once(host.started)})

    recorder = await run(root, host)

    [cancelled] = [r for r in recorder.timed if r.kind == "cancelled"]
    assert cancelled.path == "m"
    assert cancelled.times is not None
    [fetched] = cancelled.times.fetches
    assert (fetched.endpoint, fetched.status, fetched.error) == (
        "classifier",
        None,
        "cancelled",
    )


@monitor
def fetches() -> Monitor:
    async def check(context: Context, step: BeforeToolCall) -> Observation | None:
        await context.host.fetch("classifier")
        return Observation.score(0.1)

    return check


@protocol
def terminates_after_fetching(by: str, done: anyio.Event) -> Protocol:
    async def decide(
        context: Context, step: Step, escalations: Escalations
    ) -> Decision | None:
        if by == "monitor":
            await run_children({"m": fetches()}, context, step)
        else:
            await context.host.fetch("classifier")
        done.set()
        return Decision.terminate()

    return decide


@protocol
def finalizes_once(done: anyio.Event) -> Protocol:
    async def decide(
        context: Context, step: Step, escalations: Escalations
    ) -> Decision | None:
        # shielded, it decides although the terminate cancelled it
        with anyio.CancelScope(shield=True):
            await done.wait()
        decide_final(Decision.reject("final"))

    return decide


@pytest.mark.parametrize(("by", "path"), [("monitor", "t/m"), ("protocol", "t")])
@pytest.mark.anyio
async def test_a_call_is_recorded_once_with_the_function_that_made_it(
    by: str, path: str
) -> None:
    # the terminate is recorded, then recorded again as superseded by the
    # final decision, which is recorded at the root
    done = anyio.Event()
    host = FakeHost(responses=[Response(200, {}, b"")])
    root = runs({"t": terminates_after_fetching(by, done), "f": finalizes_once(done)})

    recorder = await run(root, host)

    assert [(r.kind, r.path) for r in recorder.timed if r.path.startswith("t")] == [
        *([("record", "t/m")] if by == "monitor" else []),
        ("record", "t"),
        ("superseded", "t"),
    ]
    assert [
        (r.kind, r.path, len(r.times.fetches))
        for r in recorder.timed
        if r.times is not None and r.times.fetches
    ] == [("record", path, 1)]


@pytest.mark.anyio
async def test_a_fetch_outside_a_running_function_raises() -> None:
    with pytest.raises(RuntimeError, match=r"Host\.fetch\(\) works only while"):
        await Host(FakeHost()).fetch("x")


@monitor
def posts(endpoint: str) -> Monitor:
    # sends the step on, and reports nothing
    async def check(context: Context, step: BeforeToolCall) -> Observation | None:
        await context.host.fetch(endpoint)
        return None

    return check


@monitor
def abstains() -> Monitor:
    async def check(context: Context, step: BeforeToolCall) -> Observation | None:
        return None

    return check


@monitor
def reports_after_fetching(endpoint: str) -> Monitor:
    async def check(context: Context, step: BeforeToolCall) -> Observation | None:
        await context.host.fetch(endpoint)
        return Observation.score(0.1)

    return check


@protocol
def fetches_around(
    before: str, children: Sentinels, after: str, decides: bool
) -> Protocol:
    # a call of its own on each side of its children's, then a decision or none
    async def decide(
        context: Context, step: Step, escalations: Escalations
    ) -> Decision | None:
        await context.host.fetch(before)
        await run_children(children, context, step)
        await context.host.fetch(after)
        return Decision.proceed() if decides else None

    return decide


def carried(recorder: TimedOnlyListRecorder) -> list[tuple[str, str, list[str]]]:
    # each record that carries calls, with the endpoints of the calls it
    # carries, in the order the records were made where monitors ran one at a
    # time
    return [
        (r.kind, r.path, [f.endpoint for f in r.times.fetches])
        for r in recorder.timed
        if r.times is not None and r.times.fetches
    ]


@pytest.mark.parametrize(
    ("root", "expected"),
    [
        pytest.param(
            observe_only({"m": posts("m")}),
            [("abstained", "m", ["m"])],
            id="monitor-under-observe-only",
        ),
        pytest.param(
            fetches_around("p1", {"m": posts("m")}, "p2", decides=True),
            [("abstained", "m", ["m"]), ("record", "", ["p1", "p2"])],
            id="monitor-under-a-protocol-that-decides",
        ),
        pytest.param(
            fetches_around(
                "p1",
                {"q": fetches_around("q1", {"m": posts("m")}, "q2", decides=False)},
                "p2",
                decides=True,
            ),
            [
                ("abstained", "q/m", ["m"]),
                ("abstained", "q", ["q1", "q2"]),
                ("record", "", ["p1", "p2"]),
            ],
            id="protocol-and-monitor-both-return-none",
        ),
        pytest.param(
            fetches_around("p1", {"m": posts("m")}, "p2", decides=False),
            [("abstained", "m", ["m"]), ("abstained", "", ["p1", "p2"])],
            id="every-function-returns-none",
        ),
        pytest.param(
            runs({"n": abstains(), "r": reports_after_fetching("r")}),
            [("record", "r", ["r"])],
            id="one-returns-none-without-calls",
        ),
    ],
)
@pytest.mark.anyio
async def test_the_calls_of_a_function_that_returns_none_are_recorded_with_it(
    root: Protocol, expected: list[tuple[str, str, list[str]]]
) -> None:
    host = FakeHost(responses=[Response(200, {}, b"")] * 5)

    recorder = await run(root, host)

    assert carried(recorder) == expected
    # each call made is carried by one record
    assert sorted(e for _, _, endpoints in expected for e in endpoints) == sorted(
        call["endpoint"] for call in host.fetched
    )


@pytest.mark.parametrize(
    ("made", "expected"),
    [
        (TimedListRecorder, [("abstained", "g", ["a"])]),
        (TimedOnlyListRecorder, []),
    ],
    ids=["abstained", "timed-only"],
)
@pytest.mark.anyio
async def test_a_cancelled_group_does_not_carry_the_calls_of_a_member_that_returned_none(
    made: type[TimedOnlyListRecorder], expected: list[tuple[str, str, list[str]]]
) -> None:
    started = anyio.Event()

    @monitor
    def posts_then_waits() -> MonitorGroup:
        async def first(context: Context, step: BeforeToolCall) -> Observation | None:
            await context.host.fetch("a")
            return None

        async def second(context: Context, step: BeforeToolCall) -> Observation | None:
            started.set()
            await anyio.sleep_forever()
            return None

        return MonitorGroup(first, second)

    @protocol
    def terminates() -> Protocol:
        async def decide(
            context: Context, step: Step, escalations: Escalations
        ) -> Decision | None:
            await started.wait()
            return Decision.terminate()

        return decide

    recorder = made()
    await run_with(
        runs({"g": posts_then_waits(), "stop": terminates()}),
        FakeHost(responses=[Response(200, {}, b"")]),
        recorder,
    )

    assert "cancelled" in [r.kind for r in recorder.timed]
    assert carried(recorder) == expected


@pytest.mark.anyio
async def test_a_function_that_returns_none_without_calls_makes_no_record() -> None:
    host = FakeHost()

    recorder = await run(runs({"m": abstains()}), host)

    assert [(r.kind, r.path) for r in recorder.timed] == [("record", "")]


@pytest.mark.anyio
async def test_a_recorder_told_of_no_report_is_told_of_every_function_that_returns_none() -> (
    None
):
    root = fetches_around(
        "p1",
        {"m": posts("m"), "n": abstains(), "r": reports_after_fetching("r")},
        "p2",
        decides=False,
    )
    told = NoReportListRecorder()
    await run_with(root, FakeHost(responses=[Response(200, {}, b"")] * 4), told)
    plain = await run(root, FakeHost(responses=[Response(200, {}, b"")] * 4))

    no_report = [r for r in told.timed if r.kind == "no_report"]
    # every function that returned None, with calls or without, and after
    # the abstained record that carries its calls; never carrying calls
    assert sorted(r.path for r in no_report) == ["", "m", "n"]
    for record in no_report:
        assert record.times is not None and record.times.fetches == ()
        assert record.times.working_time >= 0.0
    kinds = [(r.kind, r.path) for r in told.timed]
    assert kinds.index(("abstained", "m")) < kinds.index(("no_report", "m"))
    # and the other records are those a recorder without it is given, in an
    # order the monitors running at once decide
    assert sorted(
        (r.kind, r.path, r.name) for r in told.timed if r.kind != "no_report"
    ) == sorted((r.kind, r.path, r.name) for r in plain.timed)
    assert sorted(carried(told)) == sorted(carried(plain))


@monitor
def raises_at_once() -> Monitor:
    async def check(context: Context, step: BeforeToolCall) -> Observation | None:
        raise RuntimeError("monitor exploded")

    return check


@monitor
def waits_until_cancelled(started: anyio.Event) -> Monitor:
    async def check(context: Context, step: BeforeToolCall) -> Observation | None:
        started.set()
        await anyio.sleep_forever()
        return None

    return check


@pytest.mark.anyio
async def test_no_report_is_not_told_of_a_function_that_failed_or_was_cancelled() -> (
    None
):
    started = anyio.Event()
    root = concurrent(
        {
            "boom": raises_at_once(),
            "wait": waits_until_cancelled(started),
            "none": abstains(),
            "t": terminates_once(started),
        }
    )
    told = NoReportListRecorder()

    await run_with(root, FakeHost(), told)

    kinds = {(r.kind, r.path) for r in told.timed}
    assert {("failed", "boom"), ("cancelled", "wait")} <= kinds
    assert [r.path for r in told.timed if r.kind == "no_report"] == ["none"]


class _NoReportRaises(NoReportListRecorder):
    def __init__(self, error: Exception) -> None:
        super().__init__()
        self.error = error

    def no_report(
        self,
        context: Context,
        factory: str,
        step: Step,
        name: str,
        function: str,
        *,
        times: FunctionTimes | None = None,
    ) -> None:
        raise self.error


@pytest.mark.anyio
async def test_a_recorder_whose_no_report_raises_fails_the_layer() -> None:
    # as one whose record() raises: the recorder's failure is not tolerated
    error = RuntimeError("the recorder broke")

    with pytest.raises(RuntimeError) as raised:
        await run_with(
            observe_only({"none": abstains()}), FakeHost(), _NoReportRaises(error)
        )

    assert raised.value is error


@pytest.mark.parametrize(
    "made", [TimedOnlyListRecorder, ListRecorder], ids=["timed", "untimed"]
)
@pytest.mark.anyio
async def test_a_recorder_without_abstained_does_not_record_the_calls_of_a_function_that_returns_none(
    made: type[ListRecorder],
) -> None:
    host = FakeHost(responses=[Response(200, {}, b"")])
    recorder = made()

    await run_with(observe_only({"m": posts("m")}), host, recorder)

    assert len(host.fetched) == 1
    assert recorder.records == []
    assert getattr(recorder, "timed", []) == []
