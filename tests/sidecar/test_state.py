import gc
import weakref

import anyio
import pytest

from inspect_sentinel.sidecar import Handler, Pass, UnreadableError, _state
from inspect_sentinel.sidecar._handler import Call, sample_totals
from inspect_sentinel.sidecar._host import Stage
from inspect_sentinel.sidecar._state import (
    Attempt,
    MemoryState,
    StageOutcome,
    Tried,
    reached,
)
from tests.sidecar._traffic import message, reply, request, weather, weather_rule


def _clock(monkeypatch: pytest.MonkeyPatch) -> list[float]:
    # A clock the test controls, in place of the state's own. The state reads
    # the clock each time it is used and never sleeps, so no real time has to
    # pass.
    now = [0.0]

    class Clock:
        @staticmethod
        def monotonic() -> float:
            return now[0]

    monkeypatch.setattr(_state, "time", Clock)
    return now


@pytest.mark.anyio
async def test_a_run_is_kept_while_it_is_used(monkeypatch: pytest.MonkeyPatch) -> None:
    now = _clock(monkeypatch)
    state = MemoryState(expiry=0.2)
    run = await state.run("a")

    for _ in range(3):
        now[0] += 0.1
        assert await state.run("a") is run


@pytest.mark.anyio
async def test_a_run_no_request_has_named_for_its_expiry_is_dropped() -> None:
    state = MemoryState(expiry=0.05)
    run = await state.run("a")
    recorder = await state.recorder("x")

    await anyio.sleep(0.1)

    assert await state.run("a") is not run
    assert await state.records("x") is None
    assert await state.recorder("x") is not recorder


@pytest.mark.anyio
async def test_a_request_whose_reply_never_came_is_dropped() -> None:
    handler = Handler(weather_rule(), state=MemoryState(expiry=0.05))
    assert await handler.request(request()) == Pass()

    await anyio.sleep(0.1)

    with pytest.raises(UnreadableError, match="no longer keeps"):
        await handler.reply(reply(message(weather("Oslo"))))


@pytest.mark.anyio
async def test_a_rejection_is_forgotten_with_its_run() -> None:
    handler = Handler(weather_rule("reject", "Tokyo"), state=MemoryState(expiry=0.05))
    await handler.request(request("a"))
    await handler.reply(reply(message(weather("Tokyo")), id="a"))

    await anyio.sleep(0.1)

    assert await handler.request(request("b")) == Pass()


@pytest.mark.anyio
async def test_requests_whose_replies_never_come_are_dropped_as_more_arrive(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    now = [0.0]

    class Clock:
        @staticmethod
        def monotonic() -> float:
            return now[0]

    # the state's own clock only: the event loop keeps the real one
    monkeypatch.setattr(_state, "time", Clock)
    handler = Handler(weather_rule(), state=MemoryState(expiry=10))
    await handler.request(request("a"))
    recorder = weakref.ref(await handler._state.recorder("a"))  # pyright: ignore[reportPrivateUsage]

    # only more requests arrive, and no reply
    now[0] = 11.0
    await handler.request(request("b"))
    gc.collect()

    assert recorder() is None


@pytest.mark.anyio
async def test_what_is_pinned_is_kept_past_its_expiry_until_it_is_unpinned(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    now = _clock(monkeypatch)
    state = MemoryState(expiry=0.1)
    pinned = _state.Pinned("eval_789", "philadelphia", "run", "irid-1", ("x",))
    run = await state.run("run")
    other = await state.run("other")
    recorder = await state.recorder("x")
    attempt = await state.attempt("irid-1", "x", "eval_789")
    await state.keep_eval_token("eval_789", "the-evals-own-secret", 10)

    await state.pin(pinned)
    now[0] += 0.2

    # what the pinned call needs is kept past its expiry; the other run is gone
    assert await state.existing_run("run") is run
    assert await state.existing_run("other") is None
    assert await state.run("other") is not other
    assert await state.attempts("irid-1", "eval_789") == [attempt]
    assert await state.eval_token("eval_789", renew=False) == "the-evals-own-secret"
    assert (await state.recorder("x")) is recorder

    await state.unpin(pinned)

    # once unpinned, it expires after the usual time, counted from the unpin
    assert await state.peek_run("run") is run
    now[0] += 0.2
    assert await state.peek_run("run") is None
    assert await state.eval_token("eval_789", renew=False) is None


@pytest.mark.anyio
async def test_a_pin_is_undone_by_as_many_unpins(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    now = _clock(monkeypatch)
    state = MemoryState(expiry=0.1)
    first = _state.Pinned("eval_789", "philadelphia", "run", "irid-1", ("x",))
    second = _state.Pinned("eval_789", "philadelphia", "run", "irid-2", ("y",))
    run = await state.run("run")

    # two calls of one run are paused for a person, and one of them ends
    await state.pin(first)
    await state.pin(second)
    await state.unpin(first)
    now[0] += 0.2

    assert await state.existing_run("run") is run


def _judged(stage: Stage, call: str | None = None) -> StageOutcome:
    return StageOutcome(stage, call, judged=True)


def _not_judged(stage: Stage, reason: str, call: str | None = None) -> StageOutcome:
    return StageOutcome(stage, call, reason=reason)


@pytest.mark.parametrize(
    ("tries", "steps"),
    [
        # a client sent the request again: one model call, as the attempt
        # that is reported was judged
        (
            [
                [_judged("model_input"), _not_judged("model_output", "cut_off")],
                [_judged("model_input"), _judged("model_output")],
            ],
            [("model_input", None, True), ("model_output", None, True)],
        ),
        # a reply with a call the sentinel judged, sent again and answered
        # with text alone: the call was of a reply that was replaced
        (
            [[_judged("tool_call", "c1")], []],
            [],
        ),
        # an attempt still being judged shows what it has reached so far
        (
            [
                [_judged("model_input"), _judged("model_output")],
                [_judged("model_input"), StageOutcome("model_output")],
            ],
            [("model_input", None, True)],
        ),
        # a tool result is judged once, and a later attempt doesn't judge it again
        (
            [
                [_judged("tool_result", "c1"), _not_judged("model_input", "error")],
                [_judged("model_input")],
            ],
            [("tool_result", "c1", True), ("model_input", None, True)],
        ),
    ],
)
def test_a_request_s_steps_are_those_of_the_attempt_that_is_reported(
    tries: list[list[StageOutcome]], steps: list[tuple[str, str | None, bool]]
) -> None:
    # the latest attempt is the one reported, for a request nobody was asked about
    assert [(s.stage, s.call, s.judged) for s in reached(tries, tries[-1])] == steps


def test_a_sample_s_totals_count_the_attempt_reported_for_each_request() -> None:
    paused = Tried([_judged("model_output"), _judged("tool_call", "c1")], [])
    raced = Tried([_not_judged("model_output", "provider_error")], [])
    # another conversation of the sample, whose provider gave its call the same id
    other = Tried([_judged("tool_call", "c1")], [])

    def steps(calls: list[Call]) -> dict[str, tuple[int, int]]:
        return {
            stage: (counts.total, counts.judged)
            for stage, counts in sample_totals(calls).steps.items()
        }

    # the call a person was asked about is reported by the try that asked,
    # though a later try of it failed with the provider
    assert steps([Call([paused, raced], paused), Call([other], other)]) == {
        "model_output": (1, 1),
        "tool_call": (2, 2),
    }
    assert steps([Call([paused, raced], raced)]) == {"model_output": (1, 0)}


def test_a_reply_judged_again_takes_the_place_of_the_one_cut_off() -> None:
    attempt = Attempt("exchange", "eval_789")
    stages = attempt.stages
    stages += [
        _judged("model_input"),
        _judged("model_output"),
        _judged("tool_call", "c1"),
        StageOutcome("tool_call", "c2"),
    ]

    # the client went away while the reply's second call was being judged
    attempt.stopped_judging("cut_off")
    assert [(s.call, s.judged, s.reason) for s in stages[2:]] == [
        ("c1", True, None),
        ("c2", False, "cut_off"),
    ]

    # the call is sent to the provider again, and its new reply is judged
    attempt.judging_reply()
    assert attempt.stages is stages
    assert [s.stage for s in stages] == ["model_input"]
