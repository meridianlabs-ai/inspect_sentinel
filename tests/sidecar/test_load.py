import time
from dataclasses import replace
from typing import Any

import anyio
import pytest
from inspect_ai.util import StoreModel

from inspect_sentinel._context import Context
from inspect_sentinel._decorators import protocol
from inspect_sentinel._report import Decision, Escalations
from inspect_sentinel._step import AfterToolCall, BeforeGenerate, BeforeToolCall
from inspect_sentinel._types import Protocol
from inspect_sentinel.sidecar import (
    Answer,
    Handler,
    JudgingTimeoutError,
    Pass,
    Refuse,
    Request,
    _state,
)
from inspect_sentinel.sidecar._state import MemoryState
from tests.sidecar._traffic import (
    Gate,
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


@protocol
def waits_at_calls(gate: Gate) -> Protocol:
    """Wait at the gate before each tool call."""

    async def decide(
        context: Context, step: BeforeToolCall, escalations: Escalations
    ) -> Decision | None:
        await gate.wait()
        return None

    return decide


def _asking(id: str, **changes: Any) -> Request:
    # an agent's model call that no other makes: what it asks is its own
    return replace(
        request(id, user_text=f"What is the weather in city {id}?"), **changes
    )


def _from_eval(id: str, irid: str) -> Request:
    return _asking(id, headers=inspect_headers(irid=irid))


# --- how many calls are judged at once ---


@pytest.mark.anyio
async def test_a_request_past_the_limit_is_refused_at_once_and_not_judged() -> None:
    gate = Gate()
    handler = Handler(waits_at_requests(gate), max_agent_calls=2)

    refused: Answer | None = None
    with anyio.fail_after(10):
        async with anyio.create_task_group() as group:
            group.start_soon(handler.request, _asking("a"))
            group.start_soon(handler.request, _asking("b"))
            await gate.holds(2)

            refused = await handler.request(_asking("c"))

            # the sentinel was never shown it
            assert gate.reached == 2
            gate.open.set()

    assert isinstance(refused, Refuse)
    assert refused.status == 429
    # each refusal picks its own delay, so the refused don't come back together
    assert refused.retry_after is not None and 2 <= refused.retry_after <= 8
    assert "Retry-After" in refused.message
    # a place is free once a judging has ended
    assert await handler.request(_asking("d")) == Pass()


@pytest.mark.anyio
async def test_a_reply_is_judged_however_many_calls_are_being_judged() -> None:
    # its provider has already done the work, which a refusal would have the
    # agent pay for again
    gate = Gate()
    handler = Handler(waits_at_calls(gate), max_agent_calls=1)
    answers: list[Answer] = []

    async def judge(id: str) -> None:
        answers.append(await handler.reply(reply(message(weather("Oslo")), id=id)))

    await handler.request(_asking("a"))
    await handler.request(_asking("b"))
    refused: Answer | None = None
    retried: Answer | None = None
    with anyio.fail_after(10):
        async with anyio.create_task_group() as group:
            group.start_soon(judge, "a")
            await gate.holds(1)
            group.start_soon(judge, "b")
            # the second reply is judged too, past the limit
            await gate.holds(2)

            refused = await handler.request(_asking("c"))
            # another try of a call whose reply is being judged still shares
            # that call's place, though more places are taken than there are
            retried = await handler.request(replace(_asking("a"), id="a-again"))

            gate.open.set()

    assert isinstance(refused, Refuse) and refused.status == 429
    assert retried == Pass()
    assert answers == [Pass(), Pass()]


@pytest.mark.anyio
@pytest.mark.parametrize("from_eval", [False, True], ids=["a client", "an eval"])
async def test_another_try_of_a_call_being_judged_shares_its_place(
    from_eval: bool,
) -> None:
    # A client that stopped waiting sends its call again while the sidecar is
    # still judging the first try: an SDK exactly as it sent it before, and an
    # eval under the same `x-irid`.
    gate = Gate()
    handler = await holding(Handler(waits_at_requests(gate), max_agent_calls=2))

    def a_try(id: str) -> Request:
        again = replace(_asking("a"), id=id)
        return (
            replace(again, headers=inspect_headers(irid="irid-1"))
            if from_eval
            else again
        )

    another: Answer | None = None
    with anyio.fail_after(10):
        async with anyio.create_task_group() as group:
            group.start_soon(handler.request, a_try("a"))
            await gate.holds(1)
            group.start_soon(handler.request, a_try("a-again"))
            await gate.holds(2)
            # the two tries took one place of the two, so another call has one
            group.start_soon(handler.request, _asking("b"))
            await gate.holds(3)

            another = await handler.request(_asking("c"))

            gate.open.set()

    # and a third call has none
    assert isinstance(another, Refuse) and another.status == 429


@pytest.mark.anyio
async def test_a_place_is_shared_by_no_more_tries_than_an_sdk_sends() -> None:
    # an SDK sends a call three times at most, so sending one request more
    # often than that at once is no way past the limit
    gate = Gate()
    handler = Handler(waits_at_requests(gate), max_agent_calls=1)
    fourth: Answer | None = None

    with anyio.fail_after(10):
        async with anyio.create_task_group() as group:
            for number in range(3):
                group.start_soon(
                    handler.request, replace(_asking("a"), id=f"a-{number}")
                )
            await gate.holds(3)

            fourth = await handler.request(replace(_asking("a"), id="a-3"))

            gate.open.set()

    assert isinstance(fourth, Refuse) and fourth.status == 429
    assert gate.reached == 3


@pytest.mark.anyio
async def test_an_eval_is_told_that_its_request_was_refused_as_busy() -> None:
    gate = Gate()
    handler = await holding(Handler(waits_at_requests(gate), max_agent_calls=1))

    refused: Answer | None = None
    with anyio.fail_after(10):
        async with anyio.create_task_group() as group:
            group.start_soon(handler.request, _asking("a"))
            await gate.holds(1)

            refused = await handler.request(_from_eval("b", "irid-1"))

            gate.open.set()

    assert isinstance(refused, Refuse) and refused.status == 429
    # not a call the sentinel failed on: one to send again
    told = await handler.request_result("irid-1", "eval_789")
    assert not isinstance(told, str)
    assert (told.latest.state, told.latest.reason) == ("not_judged", "busy")
    # it reached no stage: the sentinel was shown nothing of it
    assert told.stages == []
    # sent again once a place is free, it is judged
    assert await handler.request(_from_eval("b2", "irid-1")) == Pass()
    again = await handler.request_result("irid-1", "eval_789")
    assert not isinstance(again, str) and again.latest.state == "awaiting_reply"


@protocol
def waits_at_requests_that_say_hold(gate: Gate) -> Protocol:
    """Wait at the gate before a request whose last message says to hold, and pass any other."""

    async def decide(
        context: Context, step: BeforeGenerate, escalations: Escalations
    ) -> Decision | None:
        if "hold" in step.input[-1].text:
            await gate.wait()
        return None

    return decide


@pytest.mark.anyio
async def test_a_try_refused_as_busy_is_the_try_both_results_describe() -> None:
    # The eval's call was judged and its provider failed, so its SDK sends it
    # again, and the sidecar is full by then. `request_result` reports that
    # try, and the sample's totals count the same one: no step of its own.
    gate = Gate()
    handler = await holding(
        Handler(waits_at_requests_that_say_hold(gate), max_agent_calls=1)
    )
    assert await handler.request(_from_eval("a", "irid-1")) == Pass()
    assert await handler.reply(reply(b'{"error": {}}', id="a", status=529)) == Pass()
    refused: Answer | None = None

    with anyio.fail_after(10):
        async with anyio.create_task_group() as group:
            group.start_soon(handler.request, _asking("hold"))
            await gate.holds(1)

            refused = await handler.request(
                replace(_from_eval("a", "irid-1"), id="a-again")
            )

            gate.open.set()

    assert isinstance(refused, Refuse) and refused.status == 429
    told = await handler.request_result("irid-1", "eval_789")
    assert not isinstance(told, str)
    assert (told.latest.reason, told.stages) == ("busy", [])
    sample = await handler.sample_result("sample_123", "eval_789")
    assert sample is not None and sample.totals.steps == {}


class _Noted(StoreModel):
    requests: int = 0


@protocol
def notes_requests_and_waits_at_hold(gate: Gate) -> Protocol:
    """Count each request in the sentinel's store, and wait at the gate before one whose last message says to hold."""

    async def decide(
        context: Context, step: BeforeGenerate, escalations: Escalations
    ) -> Decision | None:
        context.store_as(_Noted).requests += 1
        if "hold" in step.input[-1].text:
            await gate.wait()
        return None

    return decide


@pytest.mark.anyio
async def test_a_later_attempt_whose_requests_are_all_refused_as_busy_still_begins() -> (
    None
):
    # Inspect retries the sample, and the sidecar is full for the new
    # attempt's only request. The eval then reads the sample's state, and
    # must not be given what the attempt before it left.
    gate = Gate()
    handler = await holding(
        Handler(notes_requests_and_waits_at_hold(gate), max_agent_calls=1)
    )
    assert await handler.request(_from_eval("a", "irid-1")) == Pass()
    before = await handler.sample_result("sample_123", "eval_789")
    assert before is not None and before.store != {}
    refused: Answer | None = None

    with anyio.fail_after(10):
        async with anyio.create_task_group() as group:
            group.start_soon(handler.request, _asking("hold"))
            await gate.holds(1)

            second_attempt = inspect_headers(
                irid="irid-2", attempt="attempt_2", attempt_number=2
            )
            refused = await handler.request(_asking("b", headers=second_attempt))

            gate.open.set()

    assert isinstance(refused, Refuse) and refused.status == 429
    after = await handler.sample_result("sample_123", "eval_789")
    assert after is not None and after.store == {}
    # and a request of the first attempt that arrives late is refused, as
    # nobody waits for it
    late = await handler.request(_from_eval("a-late", "irid-3"))
    assert isinstance(late, Refuse) and "replaced" in late.message


@pytest.mark.anyio
@pytest.mark.parametrize(
    "later_first", [True, False], ids=["later attempt first", "later attempt last"]
)
async def test_a_busy_attempt_seen_before_its_run_orders_only_its_evals_requests(
    later_first: bool,
) -> None:
    gate = Gate()
    handler = await holding(
        Handler(waits_at_requests_that_say_hold(gate), max_agent_calls=1)
    )
    token = "other-eval-token-with-at-least-32-characters"
    await holding(handler, "other_eval", token)
    second = inspect_headers(irid="second", attempt="attempt_2", attempt_number=2)
    other = inspect_headers(
        eval_id="other_eval",
        token=token,
        irid="other",
        attempt="attempt_3",
        attempt_number=3,
    )
    with anyio.fail_after(10):
        async with anyio.create_task_group() as group:
            group.start_soon(handler.request, _asking("hold"))
            await gate.holds(1)
            # Whichever of the eval's two attempts is refused first, the later
            # one is what is remembered.
            first = inspect_headers(irid="first-busy")
            mine = (second, first) if later_first else (first, second)
            for headers in (other, *mine):
                refused = await handler.request(
                    _asking(headers["x-irid"], headers=headers)
                )
                assert isinstance(refused, Refuse) and refused.status == 429
            gate.open.set()

    late = await handler.request(_from_eval("late", "first"))
    assert isinstance(late, Refuse) and "replaced" in late.message
    result = await handler.request_result("first", "eval_789")
    assert not isinstance(result, str) and result.latest.reason == "replaced_attempt"
    assert await handler.request(_asking("on-time", headers=second)) == Pass()


@pytest.mark.anyio
async def test_a_busy_attempt_is_remembered_for_as_long_as_it_goes_on_being_refused(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # With a short run expiry, the second attempt is refused again just before
    # what the sidecar remembers of it would have expired. A request of the
    # first attempt that arrives after that is still refused.
    now = [0.0]

    class Clock:
        @staticmethod
        def monotonic() -> float:
            return now[0]

        @staticmethod
        def time() -> float:
            return time.time()

    monkeypatch.setattr(_state, "time", Clock)
    gate = Gate()
    handler = await holding(
        Handler(
            waits_at_requests_that_say_hold(gate),
            state=MemoryState(expiry=30),
            max_agent_calls=1,
        )
    )
    second = inspect_headers(irid="second", attempt="attempt_2", attempt_number=2)

    with anyio.fail_after(10):
        async with anyio.create_task_group() as group:
            group.start_soon(handler.request, _asking("hold"))
            await gate.holds(1)
            for at in (0.0, 28.0):
                now[0] = at
                refused = await handler.request(_asking("second", headers=second))
                assert isinstance(refused, Refuse) and refused.status == 429
            now[0] = 31.0
            gate.open.set()

    late = await handler.request(_from_eval("late", "first"))
    assert isinstance(late, Refuse) and "replaced" in late.message


@protocol
def fails_at_requests(how: str) -> Protocol:
    """Raise an error at the first request, or never finish with it, and pass every later one."""
    seen: list[str] = []

    async def decide(
        context: Context, step: BeforeGenerate, escalations: Escalations
    ) -> Decision | None:
        seen.append(how)
        if len(seen) > 1:
            return None
        if how == "raises":
            raise RuntimeError("the monitor broke")
        await anyio.sleep_forever()

    return decide


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("how", "raised"),
    [("raises", RuntimeError), ("runs out of time", JudgingTimeoutError)],
)
async def test_a_judging_that_ends_badly_gives_its_place_back(
    how: str, raised: type[Exception]
) -> None:
    # otherwise the count would only grow, until every request was refused
    handler = Handler(fails_at_requests(how), max_agent_calls=1, agent_call_timeout=0.1)

    with pytest.raises(raised):
        await handler.request(_asking("a"))

    assert await handler.request(_asking("b")) == Pass()


def test_the_sidecar_judges_at_least_one_call_at_once() -> None:
    with pytest.raises(ValueError, match="at least one agent model call"):
        Handler(weather_rule(), max_agent_calls=0)


# --- how long a try of a call may take ---


@protocol
def takes(seconds: float) -> Protocol:
    """Take `seconds` over each tool call, as a monitor that asks a slow model does."""

    async def decide(
        context: Context, step: BeforeToolCall, escalations: Escalations
    ) -> Decision | None:
        await anyio.sleep(seconds)
        return None

    return decide


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("setting", "sdk_headers", "budget"),
    [
        pytest.param(30, {"x-stainless-timeout": "0.05"}, 0.05, id="anthropic's"),
        pytest.param(30, {"x-stainless-read-timeout": "0.05"}, 0.05, id="openai's"),
        pytest.param(
            30,
            {"x-stainless-timeout": "600", "x-stainless-read-timeout": "0.05"},
            0.05,
            id="the shorter of the client's two",
        ),
        # a client's claim can't make the sidecar judge for longer than the
        # operator allows
        pytest.param(0.05, {"x-stainless-timeout": "600"}, 0.05, id="the setting"),
        pytest.param(30, {"x-stainless-timeout": "soon"}, 30, id="unreadable"),
        pytest.param(30, {"x-stainless-timeout": "-1"}, 30, id="not a wait"),
        pytest.param(30, {}, 30, id="no header"),
    ],
)
async def test_a_trys_budget_is_the_shorter_of_its_clients_timeout_and_the_setting(
    setting: float, sdk_headers: dict[str, str], budget: float
) -> None:
    handler = Handler(takes(0.3), agent_call_timeout=setting)
    await handler.request(replace(request(), sdk_headers=sdk_headers))

    if budget >= 0.3:
        assert await handler.reply(reply(message(weather("Oslo")))) == Pass()
    elif setting == budget:
        # the operator's own limit: the reply was not judged, and the proxy
        # does with it what its operator chose
        with pytest.raises(JudgingTimeoutError, match=f"within the {budget:g} seconds"):
            await handler.reply(reply(message(weather("Oslo"))))
    else:
        # The client chose the header, so its expiry is a refusal that every
        # proxy carries out, and never a call a proxy may let through unjudged.
        refused = await handler.reply(reply(message(weather("Oslo"))))
        assert isinstance(refused, Refuse) and refused.status == 504
        assert f"within the {budget:g} seconds" in refused.message


@pytest.mark.anyio
async def test_the_time_the_provider_takes_counts_and_a_try_sent_again_starts_afresh() -> (
    None
):
    # a sentinel that never waits would finish however late, so the reply of a
    # try with no time left is not judged at all
    handler = Handler(weather_rule(), agent_call_timeout=0.5)
    await handler.request(_asking("a"))
    await anyio.sleep(0.6)

    with pytest.raises(JudgingTimeoutError):
        await handler.reply(reply(message(weather("Tokyo")), id="a"))

    # the client's SDK sends the same call again, and this try's reply comes
    # in time
    await handler.request(replace(_asking("a"), id="b"))
    answer = await handler.reply(reply(message(weather("Tokyo")), id="b"))
    assert isinstance(answer, Refuse) and "Tokyo is not allowed" in answer.message


@pytest.mark.anyio
async def test_a_providers_error_is_passed_on_however_late_it_comes() -> None:
    handler = Handler(weather_rule(), agent_call_timeout=0.05)
    await handler.request(request())
    await anyio.sleep(0.1)

    assert await handler.reply(reply(b'{"error": {}}', status=529)) == Pass()


@pytest.mark.parametrize("seconds", [0, -5, float("nan")])
def test_a_call_is_given_some_seconds(seconds: float) -> None:
    with pytest.raises(ValueError, match="given some seconds"):
        Handler(weather_rule(), agent_call_timeout=seconds)


@protocol
def stuck_on_its_first_look(looks: list[str], looking: anyio.Event) -> Protocol:
    """Never finish with the first tool result it is shown, and pass every later one."""

    async def decide(
        context: Context, step: AfterToolCall, escalations: Escalations
    ) -> Decision | None:
        looks.append(step.call.id)
        if len(looks) == 1:
            looking.set()
            await anyio.sleep_forever()
        return None

    return decide


@pytest.mark.anyio
async def test_a_try_waiting_on_a_judging_under_way_doesnt_extend_its_deadline() -> (
    None
):
    # A tool's result is judged once, so a try that carries a result already
    # being judged waits for that judging. The judging keeps the deadline of
    # the try that began it, and once that cancels it, the waiting try judges
    # the result itself, in its own time.
    looks: list[str] = []
    looking = anyio.Event()
    handler = Handler(stuck_on_its_first_look(looks, looking))
    carries_result = request("a", then=ran("Oslo", "Rain."))
    first: list[Answer] = []

    async def first_try() -> None:
        first.append(
            await handler.request(
                replace(carries_result, sdk_headers={"x-stainless-timeout": "0.1"})
            )
        )

    answer: Answer | None = None
    with anyio.fail_after(10):
        async with anyio.create_task_group() as group:
            group.start_soon(first_try)
            await looking.wait()

            answer = await handler.request(
                replace(
                    carries_result,
                    id="a-again",
                    sdk_headers={"x-stainless-timeout": "30"},
                )
            )

    # the first judging ran out of its own try's time, not the second's
    [timed_out] = first
    assert isinstance(timed_out, Refuse) and timed_out.status == 504
    assert answer == Pass()
    assert looks == ["toolu_1", "toolu_1"]
