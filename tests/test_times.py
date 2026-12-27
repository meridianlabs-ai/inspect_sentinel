import math
from collections.abc import Sequence
from datetime import datetime, timedelta, timezone
from typing import NamedTuple

import anyio
import pytest

from inspect_sentinel import _times
from inspect_sentinel._context import Context
from inspect_sentinel._decorators import monitor, protocol
from inspect_sentinel._final import decide_final
from inspect_sentinel._host import HumanAnswer, HumanQuestion
from inspect_sentinel._protocols import human
from inspect_sentinel._report import Decision, Escalations, Observation
from inspect_sentinel._runner import run_children, run_protocols, run_sentinel
from inspect_sentinel._step import BeforeToolCall, Step
from inspect_sentinel._types import Monitor, Protocol, ProtocolGroup, Sentinels
from tests._fakes import FakeHost, TimedListRecorder, before_step, host_context

EPOCH = datetime(2026, 1, 1, tzinfo=timezone.utc)


class Clock:
    """The clock the runner reads, moved only by `sleep`: once every task is blocked it jumps to the earliest sleeper's wake time, so each time a test asserts is exact."""

    def __init__(self) -> None:
        self.at = 0.0
        self._sleepers: list[tuple[float, anyio.Event]] = []

    async def sleep(self, seconds: float) -> None:
        sleeper = (self.at + seconds, anyio.Event())
        self._sleepers.append(sleeper)
        try:
            await sleeper[1].wait()
        finally:
            self._sleepers.remove(sleeper)

    async def run(self) -> None:
        while True:
            # twice, since a task whose cancellation is still on its way
            # looks blocked the first time
            await anyio.wait_all_tasks_blocked()
            await anyio.wait_all_tasks_blocked()
            due = [sleeper for sleeper in self._sleepers if sleeper[0] != math.inf]
            if not due:
                # the step is finishing, and cancels this task
                await anyio.lowlevel.checkpoint()
                continue
            self.at, event = min(due, key=lambda sleeper: sleeper[0])
            event.set()


clock = Clock()


@pytest.fixture(autouse=True)
def hand_moved_clock(monkeypatch: pytest.MonkeyPatch) -> None:
    global clock
    clock = Clock()
    monkeypatch.setattr(
        _times,
        "now",
        lambda: _times.Instant(EPOCH + timedelta(seconds=clock.at), clock.at),
    )


class Timed(NamedTuple):
    kind: str
    path: str
    started: float
    ended: float
    working_time: float


async def run(root: Protocol, host: FakeHost | None = None) -> list[Timed]:
    recorder = TimedListRecorder()
    with anyio.fail_after(5):
        async with anyio.create_task_group() as tg:
            tg.start_soon(clock.run)
            await run_sentinel(root, host_context(recorder, host), before_step())
            tg.cancel_scope.cancel()
    timed: list[Timed] = []
    for kind, path, _, times in recorder.timed:
        assert times is not None
        timed.append(
            Timed(
                kind,
                path,
                (times.timestamp - EPOCH).total_seconds(),
                (times.completed - EPOCH).total_seconds(),
                times.working_time,
            )
        )
    return timed


@monitor
def scores_after(seconds: float) -> Monitor:
    async def check(context: Context, step: BeforeToolCall) -> Observation | None:
        await clock.sleep(seconds)
        return Observation.score(0.1)

    return check


@monitor
def raises_after(seconds: float) -> Monitor:
    async def check(context: Context, step: BeforeToolCall) -> Observation | None:
        await clock.sleep(seconds)
        raise RuntimeError("monitor exploded")

    return check


@protocol
def decides_after(seconds: float, action: str = "proceed") -> Protocol:
    async def decide(
        context: Context, step: Step, escalations: Escalations
    ) -> Decision | None:
        await clock.sleep(seconds)
        return Decision.terminate() if action == "terminate" else Decision.proceed()

    return decide


@protocol
def finalizes_after(seconds: float, shielded: bool = False) -> Protocol:
    async def decide(
        context: Context, step: Step, escalations: Escalations
    ) -> Decision | None:
        # shielded, it decides although a sibling's decision cancelled it
        with anyio.CancelScope(shield=shielded):
            await clock.sleep(seconds)
        decide_final(Decision.reject("final"))

    return decide


@protocol
def cleans_up_for(seconds: float) -> Protocol:
    async def decide(
        context: Context, step: Step, escalations: Escalations
    ) -> Decision | None:
        try:
            await clock.sleep(math.inf)
        finally:
            with anyio.CancelScope(shield=True):
                await clock.sleep(seconds)
        return None

    return decide


@protocol
def abstains_then_waits(seconds: float) -> ProtocolGroup:
    async def first(
        context: Context, step: Step, escalations: Escalations
    ) -> Decision | None:
        await clock.sleep(seconds)
        return None

    async def second(
        context: Context, step: Step, escalations: Escalations
    ) -> Decision | None:
        await clock.sleep(math.inf)
        return None

    return ProtocolGroup(first, second)


@protocol
def runs(children: Sentinels, then: float = 0.0) -> Protocol:
    async def decide(
        context: Context, step: Step, escalations: Escalations
    ) -> Decision | None:
        await run_children(children, context, step)
        await clock.sleep(then)
        return Decision.proceed()

    return decide


@pytest.mark.anyio
async def test_each_record_has_the_times_of_its_own_function() -> None:
    root = runs({"a": scores_after(2), "b": raises_after(1)}, then=1)

    assert sorted(await run(root)) == [
        Timed("failed", "b", 0, 1, 1),
        Timed("record", "", 0, 3, 3),
        Timed("record", "a", 0, 2, 2),
    ]


@pytest.mark.anyio
async def test_a_function_run_twice_at_once_has_each_runs_own_times() -> None:
    @protocol
    def takes_each(*seconds: float) -> Protocol:
        remaining = list(seconds)

        async def decide(
            context: Context, step: Step, escalations: Escalations
        ) -> Decision | None:
            await clock.sleep(remaining.pop(0))
            return Decision.proceed()

        return decide

    @protocol
    def runs_twice(child: Protocol) -> Protocol:
        async def decide(
            context: Context, step: Step, escalations: Escalations
        ) -> Decision | None:
            # the second run starts and reports while the first is running
            async with anyio.create_task_group() as tg:
                tg.start_soon(run_protocols, {"c": child}, context, step)
                await clock.sleep(1)
                tg.start_soon(run_protocols, {"c": child}, context, step)
            return Decision.proceed()

        return decide

    assert await run(runs_twice(takes_each(5, 2))) == [
        Timed("record", "c", 1, 3, 2),
        Timed("record", "c", 0, 5, 5),
        Timed("record", "", 0, 5, 5),
    ]


class TakesToAnswer(FakeHost):
    def __init__(self, *seconds: float) -> None:
        super().__init__()
        self._seconds = list(seconds)

    async def ask_human(
        self, step: Step, escalations: Escalations, choices: Sequence[str]
    ) -> HumanAnswer:
        await clock.sleep(self._seconds.pop(0))
        return HumanAnswer(decision="approve")


async def answers_after_three(question: HumanQuestion) -> HumanAnswer:
    await clock.sleep(3)
    return HumanAnswer(decision="approve")


@pytest.mark.parametrize("through", ["host", "channel"])
@pytest.mark.anyio
async def test_a_wait_for_a_person_comes_off_the_asker_and_the_protocols_above_it(
    through: str,
) -> None:
    asks = human(
        stages=["tool_call"],
        channel=answers_after_three if through == "channel" else None,
    )
    root = runs({"m": scores_after(4), "h": asks})

    assert sorted(await run(root, TakesToAnswer(3))) == [
        # the protocol above waited 3 of its 4 seconds for the person
        Timed("record", "", 0, 4, 1),
        Timed("record", "h", 0, 3, 0),
        # the monitor that ran beside the question keeps its whole duration
        Timed("record", "m", 0, 4, 4),
    ]


@pytest.mark.anyio
async def test_a_time_two_questions_share_comes_off_once() -> None:
    ask = human(stages=["tool_call"])
    root = runs({"a": ask, "b": ask}, then=1)

    [above] = [t for t in await run(root, TakesToAnswer(3, 2)) if t.path == ""]

    assert above == Timed("record", "", 0, 4, 1)


@pytest.mark.parametrize(
    ("children", "expected"),
    [
        pytest.param(
            {"f": finalizes_after(1), "slow": cleans_up_for(2)},
            [
                Timed("cancelled", "slow", 0, 3, 3),
                Timed("bypassed", "", 0, 3, 3),
                # recorded at the root, at 3, with its function's end
                Timed("record", "f", 0, 1, 1),
            ],
            id="a final decision",
        ),
        pytest.param(
            {
                "t": decides_after(1, "terminate"),
                "f": finalizes_after(2, shielded=True),
            },
            [
                Timed("record", "t", 0, 1, 1),
                Timed("superseded", "t", 0, 1, 1),
                Timed("bypassed", "", 0, 2, 2),
                Timed("record", "f", 0, 2, 2),
            ],
            id="a terminate a final decision supersedes",
        ),
        pytest.param(
            {
                "a": finalizes_after(1),
                "b": finalizes_after(2, shielded=True),
                "slow": cleans_up_for(2),
            },
            [
                Timed("cancelled", "slow", 0, 3, 3),
                # recorded once the layer ended, at 3, with its function's end
                Timed("superseded", "b", 0, 2, 2),
                Timed("bypassed", "", 0, 3, 3),
                Timed("record", "a", 0, 1, 1),
            ],
            id="a final decision that lost the race",
        ),
        pytest.param(
            {"g": abstains_then_waits(1), "t": decides_after(3, "terminate")},
            [
                Timed("record", "t", 0, 3, 3),
                # from its first function's start, not its second's at 1
                Timed("cancelled", "g", 0, 3, 3),
                Timed("record", "", 0, 3, 3),
            ],
            id="a cancelled instance spans its functions",
        ),
    ],
)
@pytest.mark.anyio
async def test_a_record_made_after_its_function_ended_keeps_the_functions_times(
    children: Sentinels, expected: list[Timed]
) -> None:
    assert await run(runs(children)) == expected
