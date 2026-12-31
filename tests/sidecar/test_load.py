import time
from dataclasses import replace
from typing import Any

import anyio
import pytest
from inspect_ai.util import StoreModel

from inspect_sentinel import sequential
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
from inspect_sentinel.sidecar._load import Budget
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


def _question(id: str) -> str:
    return f"What is the weather in city {id}?"


def _asking(id: str, **changes: Any) -> Request:
    # an agent's model call that no other makes: what it asks is its own
    return replace(request(id, user_text=_question(id)), **changes)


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
    retried: list[Answer] = []

    async def retry() -> None:
        retried.append(await handler.request(replace(_asking("a"), id="a-again")))

    with anyio.fail_after(10):
        async with anyio.create_task_group() as group:
            group.start_soon(judge, "a")
            await gate.holds(1)
            group.start_soon(judge, "b")
            # the second reply is judged too, past the limit
            await gate.holds(2)

            refused = await handler.request(_asking("c"))
            # another try of a call whose reply is being judged isn't refused,
            # though more places are taken than there are: it waits for its
            # run's turn, which the reply has
            group.start_soon(retry)
            await anyio.wait_all_tasks_blocked()
            assert retried == []

            gate.open.set()

    assert isinstance(refused, Refuse) and refused.status == 429
    assert retried == [Pass()]
    assert answers == [Pass(), Pass()]


@pytest.mark.anyio
@pytest.mark.parametrize("from_eval", [False, True], ids=["a client", "an eval"])
async def test_another_try_of_a_call_being_judged_waits_and_takes_no_place(
    from_eval: bool,
) -> None:
    # A client that stopped waiting sends its call again while the sidecar is
    # still judging the first try: an SDK exactly as it sent it before, and an
    # eval under the same `x-irid`. The tries are of one run, so the second
    # waits for the first's turn.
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
            await anyio.wait_all_tasks_blocked()
            assert gate.reached == 1
            # the two tries took one place of the two, so another call has one
            group.start_soon(handler.request, _asking("b"))
            await gate.holds(2)

            another = await handler.request(_asking("c"))

            gate.open.set()

    # and a third call has none
    assert isinstance(another, Refuse) and another.status == 429


@pytest.mark.anyio
async def test_a_request_sent_many_times_at_once_is_judged_one_try_at_a_time() -> None:
    # sending one request many times at once is no way past the limit: its
    # tries are of one run, so one is judged while the rest wait their turn
    gate = Gate()
    handler = Handler(waits_at_requests(gate), max_agent_calls=1)
    another: Answer | None = None

    with anyio.fail_after(10):
        async with anyio.create_task_group() as group:
            for number in range(4):
                group.start_soon(
                    handler.request, replace(_asking("a"), id=f"a-{number}")
                )
            await gate.holds(1)
            await anyio.wait_all_tasks_blocked()
            assert gate.reached == 1

            # the one place is taken, by the try being judged
            another = await handler.request(_asking("b"))

            gate.open.set()

    assert isinstance(another, Refuse) and another.status == 429
    # each try was judged, in its turn
    assert gate.reached == 4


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
    handler = Handler(fails_at_requests(how), max_agent_calls=1, judging_timeout=0.1)

    with pytest.raises(raised):
        await handler.request(_asking("a"))

    assert await handler.request(_asking("b")) == Pass()


def test_the_sidecar_judges_at_least_one_call_at_once() -> None:
    with pytest.raises(ValueError, match="at least one agent model call"):
        Handler(weather_rule(), max_agent_calls=0)


# --- how long judging a try may take, and how long its client waits ---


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
    ("setting", "sdk_headers", "ran_out"),
    [
        pytest.param(30, {"x-stainless-timeout": "0.05"}, "client", id="anthropic's"),
        pytest.param(30, {"x-stainless-read-timeout": "0.05"}, "client", id="openai's"),
        pytest.param(
            30,
            {"x-stainless-timeout": "600", "x-stainless-read-timeout": "0.05"},
            "client",
            id="the shorter of the client's two",
        ),
        # the client's is the deadline of the whole try, so it runs out no later
        # than a setting of the same length, and the call is refused
        pytest.param(0.05, {"x-stainless-timeout": "0.05"}, "client", id="both, alike"),
        pytest.param(0.05, {}, "setting", id="the setting"),
        # a client's claim can't make the sidecar judge for longer than the
        # operator allows
        pytest.param(
            0.05,
            {"x-stainless-timeout": "600"},
            "setting",
            id="the setting, whatever longer the client waits",
        ),
        pytest.param(30, {"x-stainless-timeout": "soon"}, None, id="unreadable"),
        pytest.param(30, {"x-stainless-timeout": "-1"}, None, id="not a wait"),
        pytest.param(30, {}, None, id="no header"),
    ],
)
async def test_judging_is_cut_at_the_setting_and_a_try_at_its_clients_timeout(
    setting: float, sdk_headers: dict[str, str], ran_out: str | None
) -> None:
    handler = Handler(takes(0.3), judging_timeout=setting)
    await handler.request(replace(request(), sdk_headers=sdk_headers))

    if ran_out is None:
        assert await handler.reply(reply(message(weather("Oslo")))) == Pass()
    elif ran_out == "setting":
        # the operator's own limit: the reply was not judged, and the proxy
        # does with it what its operator chose
        with pytest.raises(JudgingTimeoutError, match="0.05 seconds of judging"):
            await handler.reply(reply(message(weather("Oslo"))))
    else:
        # The client's own deadline for the try: a refusal that every proxy
        # carries out, and never a call a proxy may let through unjudged.
        refused = await handler.reply(reply(message(weather("Oslo"))))
        assert isinstance(refused, Refuse) and refused.status == 504
        assert "within the 0.05 seconds its client said it waits" in refused.message


@pytest.mark.anyio
@pytest.mark.parametrize(
    "sdk_headers",
    [{}, {"x-stainless-timeout": "30"}],
    ids=["no client timeout", "a client that waits longer than the setting"],
)
async def test_the_time_the_provider_takes_doesnt_count_as_judging(
    sdk_headers: dict[str, str],
) -> None:
    # The provider takes longer than the operator gives the judging of a call.
    # That is the client's wait to bound, and the reply is judged when it comes.
    handler = Handler(weather_rule(), judging_timeout=0.5)
    await handler.request(replace(_asking("a"), sdk_headers=sdk_headers))
    await anyio.sleep(0.6)

    answer = await handler.reply(reply(message(weather("Tokyo")), id="a"))

    assert isinstance(answer, Refuse) and "Tokyo is not allowed" in answer.message


@pytest.mark.anyio
async def test_the_time_the_provider_takes_counts_against_the_clients_timeout() -> None:
    # The client waits 0.5 seconds, which is longer than the operator gives the
    # judging, and the provider takes longer still. The client has gone, so the
    # reply is refused: a sentinel that never waits would otherwise finish,
    # however late. It is never left as not judged, which a proxy set to let
    # those through would pass.
    handler = Handler(weather_rule(), judging_timeout=0.2)
    waits_half_a_second = {"x-stainless-timeout": "0.5"}
    await handler.request(replace(_asking("a"), sdk_headers=waits_half_a_second))
    await anyio.sleep(0.6)

    refused = await handler.reply(reply(message(weather("Oslo")), id="a"))

    assert isinstance(refused, Refuse) and refused.status == 504
    assert "within the 0.5 seconds its client said it waits" in refused.message

    # the client's SDK sends the same call again, and this try's reply comes
    # in time
    await handler.request(
        replace(_asking("a"), id="b", sdk_headers=waits_half_a_second)
    )
    assert await handler.reply(reply(message(weather("Oslo")), id="b")) == Pass()


@protocol
def takes_over_requests(seconds: float) -> Protocol:
    """Take `seconds` over each request before it goes to the model."""

    async def decide(
        context: Context, step: BeforeGenerate, escalations: Escalations
    ) -> Decision | None:
        await anyio.sleep(seconds)
        return None

    return decide


@pytest.mark.anyio
async def test_judging_a_request_and_its_reply_share_the_setting() -> None:
    # each judging alone is well within the limit, and the two together are not
    handler = Handler([takes_over_requests(0.3), takes(0.3)], judging_timeout=0.5)
    assert await handler.request(request()) == Pass()

    with pytest.raises(JudgingTimeoutError):
        await handler.reply(reply(message(weather("Oslo"))))


@pytest.mark.anyio
async def test_a_client_that_waits_longer_than_the_setting_can_still_run_out_first() -> (
    None
):
    # The client waits 0.8 seconds, longer than the 0.6 the operator gives the
    # judging. The provider takes 0.5 of the client's time and none of the
    # operator's, so judging the reply meets the client's deadline first, after
    # 0.3 seconds, and the call is refused. It is not left as not judged. The
    # judging would take 0.45 seconds, so it would finish within the operator's
    # time, and pass, if only that were watched.
    handler = Handler(takes(0.45), judging_timeout=0.6)
    assert (
        await handler.request(
            replace(request(), sdk_headers={"x-stainless-timeout": "0.8"})
        )
        == Pass()
    )
    await anyio.sleep(0.5)

    refused = await handler.reply(reply(message(weather("Oslo"))))

    assert isinstance(refused, Refuse) and refused.status == 504
    assert "within the 0.8 seconds its client said it waits" in refused.message


@pytest.mark.anyio
async def test_a_providers_error_is_passed_on_however_late_it_comes() -> None:
    handler = Handler(weather_rule())
    assert (
        await handler.request(
            replace(request(), sdk_headers={"x-stainless-timeout": "0.2"})
        )
        == Pass()
    )
    await anyio.sleep(0.3)

    assert await handler.reply(reply(b'{"error": {}}', status=529)) == Pass()


@pytest.mark.parametrize(
    ("before_the_wait", "run_out"),
    [(2, False), (4, True)],
    ids=["with time left", "after its time ran out"],
)
def test_something_sent_while_a_person_decides_resets_only_a_client_still_waiting(
    before_the_wait: float, run_out: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A client that waits 3 seconds. Work that never waited took 2 or 4 of them
    # before a person was asked, and a keepalive went out while the person
    # decided. It resets the wait of a client that was still there, whose
    # timeout then no longer applies, and brings back none that had gone,
    # however long the person takes.
    now = 100.0
    monkeypatch.setattr(anyio, "current_time", lambda: now)
    budget = Budget.begin(600, {"x-stainless-timeout": "3"})
    now += before_the_wait

    with budget.person_waited_for():
        budget.reply_released()
        assert budget.clients_ran_out == run_out
        now += 60

    # past the 3 seconds, had the keepalive not reset the wait
    now += 2
    assert (budget.clients_ran_out, budget.run_out) == (run_out, run_out)


@pytest.mark.parametrize("seconds", [0, -5, float("nan")])
def test_a_call_is_given_some_seconds(seconds: float) -> None:
    with pytest.raises(ValueError, match="given some seconds"):
        Handler(weather_rule(), judging_timeout=seconds)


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


# --- one call of a run at a time ---

_SESSION = "x-agent-session"


def _of_the_run(id: str, by_eval: bool = False) -> Request:
    # a model call of the one run: an eval's sample, or the session an agent
    # names in a header
    if by_eval:
        return _from_eval(id, f"irid-{id}")
    return _asking(id, headers={_SESSION: "session-1"})


@protocol
def notes_what_is_asked_and_waits(asked: list[str], gate: Gate) -> Protocol:
    """Note what each request asks, in the order the requests are judged, then wait at the gate."""

    async def decide(
        context: Context, step: BeforeGenerate, escalations: Escalations
    ) -> Decision | None:
        asked.append(step.input[-1].text)
        await gate.wait()
        return None

    return decide


@pytest.mark.anyio
@pytest.mark.parametrize("by_eval", [False, True], ids=["a header's", "an eval's"])
async def test_a_runs_calls_are_judged_one_at_a_time_in_the_order_they_came(
    by_eval: bool,
) -> None:
    asked: list[str] = []
    gate = Gate()
    handler = await holding(
        Handler(notes_what_is_asked_and_waits(asked, gate), run_header=_SESSION)
    )

    with anyio.fail_after(10):
        async with anyio.create_task_group() as group:
            for id in "abc":
                group.start_soon(handler.request, _of_the_run(id, by_eval))
                await anyio.wait_all_tasks_blocked()
            # another run's call doesn't wait for them
            group.start_soon(handler.request, _asking("d"))
            await anyio.wait_all_tasks_blocked()
            assert asked == [_question("a"), _question("d")]
            gate.open.set()

    assert asked == [_question(id) for id in "adbc"]


@pytest.mark.anyio
async def test_a_runs_replies_are_judged_one_at_a_time() -> None:
    gate = Gate()
    handler = Handler(waits_at_calls(gate), run_header=_SESSION)
    answers: list[Answer] = []

    async def judge(id: str) -> None:
        answers.append(await handler.reply(reply(message(weather("Oslo")), id=id)))

    for id in "ab":
        assert await handler.request(_of_the_run(id)) == Pass()
    with anyio.fail_after(10):
        async with anyio.create_task_group() as group:
            group.start_soon(judge, "a")
            await gate.holds(1)
            group.start_soon(judge, "b")
            await anyio.wait_all_tasks_blocked()
            # the second waits for the first, which has their run's turn
            assert gate.reached == 1
            gate.open.set()

    assert gate.reached == 2
    assert answers == [Pass(), Pass()]


async def _a_call_judged_before() -> None:
    # The first request and the first reply a process judges take longer, for
    # what they load. A test that times judgings against a short limit has
    # one of each judged first, by a handler with no such limit.
    handler = Handler(weather_rule())
    assert await handler.request(request()) == Pass()
    assert await handler.reply(reply(message(weather("Oslo")))) == Pass()


@pytest.mark.anyio
async def test_a_request_whose_turn_doesnt_come_in_the_time_judging_is_given_is_refused_as_busy() -> (
    None
):
    # Three calls of an eval's sample arrive together, and judging each
    # request takes 0.3 seconds of the 0.5 a call is given. The second waits
    # 0.3 seconds for its turn, which isn't judging, so it is judged in full.
    # The third's turn wouldn't come for 0.6 seconds, so after 0.5 it is
    # refused as busy, to be sent again.
    handler = await holding(Handler(takes_over_requests(0.3), judging_timeout=0.5))
    answers: dict[str, Answer] = {}

    async def ask(id: str) -> None:
        answers[id] = await handler.request(_of_the_run(id, by_eval=True))

    await _a_call_judged_before()
    with anyio.fail_after(10):
        async with anyio.create_task_group() as group:
            for id in "abc":
                group.start_soon(ask, id)
                await anyio.wait_all_tasks_blocked()

    assert (answers["a"], answers["b"]) == (Pass(), Pass())
    refused = answers["c"]
    assert isinstance(refused, Refuse) and refused.status == 429
    told = await handler.request_result("irid-c", "eval_789")
    assert not isinstance(told, str)
    assert (told.latest.state, told.latest.reason) == ("not_judged", "busy")
    # the sentinel was shown nothing of it
    assert told.stages == []


@pytest.mark.anyio
async def test_a_reply_whose_turn_doesnt_come_in_the_time_judging_is_given_isnt_judged() -> (
    None
):
    # The same for three replies, each judged for 0.3 seconds. A reply can't
    # be sent again, so the third is left as one whose judging ran out of
    # time is: not judged, for its proxy to do with what its operator chose.
    handler = Handler(takes(0.3), judging_timeout=0.5, run_header=_SESSION)
    answers: dict[str, Answer] = {}

    async def judge(id: str) -> None:
        answers[id] = await handler.reply(reply(message(weather("Oslo")), id=id))

    await _a_call_judged_before()
    for id in "abc":
        assert await handler.request(_of_the_run(id)) == Pass()
    with anyio.fail_after(10):
        async with anyio.create_task_group() as group:
            for id in "ab":
                group.start_soon(judge, id)
                await anyio.wait_all_tasks_blocked()
            with pytest.raises(JudgingTimeoutError, match="its run's turn"):
                await judge("c")

    assert (answers["a"], answers["b"]) == (Pass(), Pass())


@pytest.mark.anyio
async def test_a_request_whose_client_stops_waiting_before_its_turn_comes_is_refused() -> (
    None
):
    # the wait for the turn is part of the try, which the client's own
    # timeout limits
    gate = Gate()
    handler = Handler(waits_at_requests(gate), run_header=_SESSION)
    waits_briefly = {"x-stainless-timeout": "0.05"}

    refused: Answer | None = None
    with anyio.fail_after(10):
        async with anyio.create_task_group() as group:
            group.start_soon(handler.request, _of_the_run("a"))
            await gate.holds(1)

            refused = await handler.request(
                replace(_of_the_run("b"), sdk_headers=waits_briefly)
            )

            # the sentinel was never shown it
            assert gate.reached == 1
            gate.open.set()

    assert isinstance(refused, Refuse) and refused.status == 504
    assert "within the 0.05 seconds its client said it waits" in refused.message
    # it gave up its place in the line, so the run's next call is judged
    assert await handler.request(_of_the_run("c")) == Pass()


@pytest.mark.anyio
async def test_a_request_whose_turn_comes_when_no_place_is_left_is_refused_as_busy() -> (
    None
):
    # A request that waits its turn takes no place meanwhile, and a reply is
    # judged however many calls are being judged. So every place may be taken
    # when the turn comes, and the request is then refused as one that
    # arrives then would be.
    held, lookups = Gate(), Gate()
    handler = Handler(
        sequential([waits_at_requests_that_say_hold(held), waits_at_calls(lookups)]),
        max_agent_calls=2,
        run_header=_SESSION,
    )
    answers: dict[str, Answer] = {}
    answered = anyio.Event()

    async def ask(id: str, text: str) -> None:
        asked = request(id, user_text=text)
        answers[id] = await handler.request(
            replace(asked, headers={_SESSION: "session-1"})
        )
        if id == "b":
            answered.set()

    async def judge(id: str) -> None:
        answers[id] = await handler.reply(reply(message(weather("Oslo")), id=id))

    # two calls of other runs are with their providers
    for id in "xy":
        assert await handler.request(_asking(id)) == Pass()
    with anyio.fail_after(10):
        async with anyio.create_task_group() as group:
            group.start_soon(ask, "a", "hold this one")
            await held.holds(1)
            group.start_soon(ask, "b", "and then this one")
            await anyio.wait_all_tasks_blocked()
            # their replies take both places while `b` waits for `a`
            group.start_soon(judge, "x")
            group.start_soon(judge, "y")
            await lookups.holds(2)

            held.open.set()
            await answered.wait()

            # refused while both replies are still being judged
            assert lookups.reached == 2 and not lookups.open.is_set()
            lookups.open.set()

    refused = answers["b"]
    assert isinstance(refused, Refuse) and refused.status == 429
    assert (answers["a"], answers["x"], answers["y"]) == (Pass(), Pass(), Pass())
