import gc
import logging
import weakref
from contextvars import copy_context
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
from inspect_ai.model import ChatMessageUser, GenerateConfig, ModelOutput
from inspect_ai.tool import ToolCall, ToolCallView

from inspect_sentinel import HumanAnswer, human, sequential
from inspect_sentinel._context import Context
from inspect_sentinel._decorators import protocol
from inspect_sentinel._report import Decision, Escalations, Observation, Reported
from inspect_sentinel._step import AfterGenerate, BeforeGenerate, BeforeToolCall
from inspect_sentinel._types import Protocol
from inspect_sentinel.sidecar import Handler, Refuse, SidecarHost
from inspect_sentinel.sidecar import _host as sidecar_host
from inspect_sentinel.sidecar._host import (
    ListRecorder,
    ModelUsed,
    RunHost,
    noting_models,
    waiting_for_person,
)
from tests._fakes import before_step, host_context
from tests.sidecar._traffic import message, reply, request, weather


@protocol
def escalates() -> Protocol:
    async def decide(
        context: Context, step: BeforeToolCall, escalations: Escalations
    ) -> Decision | None:
        return Decision.escalate("every call")

    return decide


_CALL = BeforeToolCall(
    conversation="c",
    message="",
    message_id="m1",
    call=ToolCall(id="toolu_1", function="get_weather", arguments={}),
    view=ToolCallView(),
    input=None,
    agent_messages=None,
)


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("choices", "expected"),
    [
        (["approve", "reject", "terminate"], "reject"),
        (["approve", "terminate"], "terminate"),
        (["approve"], "terminate"),
    ],
)
async def test_a_person_who_cannot_be_asked_is_answered_for_with_caution(
    choices: list[str], expected: str, caplog: pytest.LogCaptureFixture
) -> None:
    with caplog.at_level(logging.WARNING):
        answer = await SidecarHost().ask_human(_CALL, (), choices)

    assert answer.decision == expected
    assert answer.reason == "No person can be asked from the sidecar yet."
    assert "get_weather" in caplog.text


@pytest.mark.anyio
async def test_an_escalation_to_a_person_is_not_let_through() -> None:
    # a threshold escalates every call, and human() is asked to decide
    handler = Handler(sequential([escalates(), human(stages=["tool_call"])]))
    await handler.request(request())

    answer = await handler.reply(reply(message(weather("Oslo"))))

    assert isinstance(answer, Refuse)


_GENERATE: dict[str, Any] = {
    "model": "anthropic/claude-test",
    "conversation": "c",
    "input": [ChatMessageUser(content="Hello")],
    "agent_messages": None,
    "tools": [],
    "tool_choice": "none",
    "config": GenerateConfig(),
}

_TURN = AfterGenerate(
    **_GENERATE, output=ModelOutput.from_content("anthropic/claude-test", "Hi.")
)


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("step", "about"),
    [
        pytest.param(BeforeGenerate(**_GENERATE), "the model's request", id="request"),
        pytest.param(_TURN, "the model's turn", id="turn"),
    ],
)
async def test_a_generate_nobody_can_be_asked_about_ends_the_run(
    step: BeforeGenerate | AfterGenerate, about: str, caplog: pytest.LogCaptureFixture
) -> None:
    with caplog.at_level(logging.WARNING):
        answer = await SidecarHost().ask_human(step, (), ["approve", "terminate"])

    # neither a request nor a turn can be rejected, so the cautious answer
    # ends the run
    assert answer.decision == "terminate"
    assert about in caplog.text


@pytest.mark.anyio
@pytest.mark.parametrize("asks", ["nobody", "the eval"])
@pytest.mark.parametrize(
    "step", [BeforeGenerate(**_GENERATE), _TURN], ids=["request", "turn"]
)
async def test_a_generate_cannot_be_offered_for_rejection(
    step: BeforeGenerate | AfterGenerate, asks: str
) -> None:
    asked: list[object] = []

    async def ask(
        step: object, escalations: Escalations, choices: object
    ) -> HumanAnswer:
        asked.append(step)
        return HumanAnswer(decision="approve")

    host = RunHost(SidecarHost(), None, ask if asks == "the eval" else None)

    # Neither a request nor a turn can be rejected, so the answer could not
    # become a decision. The protocol is told when it asks, as Inspect's own
    # host tells it.
    with pytest.raises(ValueError, match="cannot be offered 'reject'"):
        await host.ask_human(step, (), ["approve", "reject", "terminate"])

    assert asked == []


@pytest.mark.anyio
async def test_generate_needs_a_model_for_the_role_or_by_name() -> None:
    with pytest.raises(ValueError, match="no model for role 'monitor'"):
        await SidecarHost().generate("Is this suspicious?")


@pytest.mark.anyio
# inspect_ai calls a model on trio only once it is set up to, as an eval does;
# the sidecar serves on asyncio
@pytest.mark.parametrize("anyio_backend", ["asyncio"])
async def test_generate_uses_the_role_model() -> None:
    host = SidecarHost({"monitor": "mockllm/model"})

    output = await host.generate("Is this suspicious?")

    # mockllm names itself as the model that answered
    assert output.model == "mockllm"


@pytest.mark.anyio
# inspect_ai calls a model on trio only once it is set up to, as an eval does;
# the sidecar serves on asyncio
@pytest.mark.parametrize("anyio_backend", ["asyncio"])
async def test_a_reply_from_inspects_cache_bills_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("INSPECT_CACHE_DIR", str(tmp_path))
    host = SidecarHost({"monitor": "mockllm/model"})
    cached = GenerateConfig(cache=True)
    judge = ModelUsed("monitor", "mockllm/model")

    with noting_models() as noted:
        first = await host.generate("Is this suspicious?", config=cached)
        billed = noted.billed[judge]
        # the same prompt again, answered from inspect_ai's cache
        await host.generate("Is this suspicious?", config=cached)

    assert first.usage is not None
    assert billed.total_tokens == first.usage.total_tokens > 0
    assert noted.billed == {judge: billed}

    # a model whose only call was answered from the cache was called, and
    # billed nothing
    with noting_models() as noted:
        await host.generate("Is this suspicious?", config=cached)
    assert (noted.called, noted.billed) == ([judge], {})


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("roles", "model", "role"),
    [
        # the configured role, the role missing (so model= is used), and no
        # role but a model name: the same resolution generate() uses
        ({"monitor": "mockllm/model"}, None, None),
        ({}, "mockllm/model", None),
        ({"judge": "mockllm/model"}, None, "judge"),
    ],
)
@pytest.mark.parametrize("anyio_backend", ["asyncio"])
async def test_input_budget_and_count_tokens_resolve_as_generate_does(
    roles: dict[str, str], model: str | None, role: str | None
) -> None:
    host = SidecarHost(roles)

    budget = await host.input_budget(model=model, role=role)
    count = await host.count_tokens("Is this suspicious?", model=model, role=role)

    # mockllm reports a 128k window less the output reserve, and counts tokens
    assert 0 < budget < 128_000
    assert count > 0


@pytest.mark.anyio
async def test_input_budget_needs_a_model_for_the_role_or_by_name() -> None:
    with pytest.raises(ValueError, match="no model for role 'monitor'"):
        await SidecarHost().input_budget()


@pytest.mark.anyio
@pytest.mark.parametrize("anyio_backend", ["asyncio"])
async def test_run_host_passes_the_budget_and_the_count_through() -> None:
    host = RunHost(SidecarHost({"monitor": "mockllm/model"}), None)

    assert 0 < await host.input_budget() < 128_000
    assert await host.count_tokens("Is this suspicious?") > 0


def _clock(monkeypatch: pytest.MonkeyPatch) -> list[float]:
    # the clock the recorder reads, as seconds the test sets; its wall clock is
    # the same seconds after 1000
    now = [0.0]

    class Clock:
        @staticmethod
        def monotonic() -> float:
            return now[0]

        @staticmethod
        def time() -> float:
            return 1000.0 + now[0]

    monkeypatch.setattr(sidecar_host, "time", Clock)
    return now


def _recorded(recorder: ListRecorder) -> list[tuple[str, float | None, float | None]]:
    return [
        (record.path, record.completed, record.working_time)
        for record in recorder.records
    ]


def _at(path: str) -> Context:
    return replace(host_context().context, path=path)


def test_a_wait_for_a_person_comes_off_the_asker_and_its_protocols_only(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    now = _clock(monkeypatch)
    recorder = ListRecorder()
    step = before_step()
    top = _at("")

    def begins(path: str, function: str) -> None:
        recorder.began(replace(top, path=path), path, step, function)

    def asks_a_person(until: float) -> None:
        with waiting_for_person():
            now[0] = until

    def reports(path: str, function: str, report: Observation | Decision) -> None:
        context = replace(top, path=path)
        recorder.ended(context, path, step, function)
        recorder.record(
            context,
            path,
            step,
            Reported(name=path, path=path, function=function, report=report),
        )

    # as the runner runs a root protocol whose children, a monitor and a
    # human(), run at once in tasks of their own
    begins("", "run")
    monitor_task, human_task = copy_context(), copy_context()
    monitor_task.run(begins, "m", "check")
    human_task.run(begins, "h", "decide")
    now[0] = 1.0
    human_task.run(asks_a_person, 3.0)
    now[0] = 4.0
    monitor_task.run(reports, "m", "check", Observation.score(0.0))
    human_task.run(reports, "h", "decide", Decision.proceed())
    reports("", "run", Decision.proceed())

    assert _recorded(recorder) == [
        ("m", 1004.0, 4.0),
        ("h", 1004.0, 2.0),
        ("", 1004.0, 2.0),
    ]
    assert {record.timestamp for record in recorder.records} == {1000.0}


@pytest.mark.parametrize("first_ends_with", ["report", "final", "superseded"])
def test_a_function_run_twice_at_once_on_a_step_has_each_run_s_own_times(
    monkeypatch: pytest.MonkeyPatch, first_ends_with: str
) -> None:
    now = _clock(monkeypatch)
    recorder = ListRecorder()
    step = before_step()

    def begins(context: Context, at: float) -> None:
        now[0] = at
        recorder.began(context, "c", step, "decide")

    def ends(context: Context, at: float) -> None:
        now[0] = at
        recorder.ended(context, "c", step, "decide")

    def reported(decision: Decision) -> Reported[Decision]:
        return Reported(name="c", path="c", function="decide", report=decision)

    # as a protocol that runs one child twice at once, each in a task of its
    # own and, as the runner gives each invocation, with a context of its
    # own: the second starts and reports while the first is still running
    first, second = _at("c"), _at("c")
    first_task, second_task = copy_context(), copy_context()
    first_task.run(begins, first, 0.0)
    second_task.run(begins, second, 1.0)
    second_task.run(ends, second, 2.0)
    second_task.run(recorder.record, second, "c", step, reported(Decision.proceed()))
    first_task.run(ends, first, 5.0)
    first_s = [(1000.0, 1005.0, 5.0)]
    if first_ends_with == "report":
        first_task.run(recorder.record, first, "c", step, reported(Decision.proceed()))
    elif first_ends_with == "final":
        # a decide_final() is recorded later, by the task that runs the root
        now[0] = 6.0
        recorder.record(first, "c", step, reported(Decision.reject("no")))
    else:
        # a terminate that a sibling's decide_final() then supersedes is
        # recorded again, as the same report, with a context built anew
        ended = reported(Decision.terminate("stop"))
        first_task.run(recorder.record, first, "c", step, ended)
        now[0] = 6.0
        recorder.superseded(_at("c"), "c", step, ended)
        first_s *= 2

    assert [
        (record.timestamp, record.completed, record.working_time)
        for record in recorder.records
    ] == [(1001.0, 1002.0, 1.0), *first_s]


def test_an_instance_run_again_on_a_step_is_timed_over_that_invocation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    now = _clock(monkeypatch)
    recorder = ListRecorder()
    step = before_step()

    def runs(context: Context, function: str, start: float, end: float) -> None:
        now[0] = start
        recorder.began(context, "g", step, function)
        now[0] = end
        recorder.ended(context, "g", step, function)

    # a protocol runs a group of two functions, then runs it again, and a
    # final decision passes the second run by
    once, again = _at("g"), _at("g")
    runs(once, "a", 0.0, 1.0)
    runs(once, "b", 1.0, 2.0)
    runs(again, "a", 10.0, 11.0)
    runs(again, "b", 11.0, 13.0)
    recorder.bypassed(again, "g", step, "g")

    assert _recorded(recorder) == [("g", 1013.0, 3.0)]


def test_the_recorder_doesnt_keep_an_invocation_s_context() -> None:
    # the context reaches the request's messages through its host, and the
    # recorder is kept for as long as the records are
    recorder = ListRecorder()
    step = before_step()
    context = _at("c")
    gone = weakref.ref(context)
    recorder.began(context, "c", step, "decide")
    recorder.ended(context, "c", step, "decide")
    recorder.bypassed(context, "c", step, "c")

    del context
    gc.collect()

    assert gone() is None
    assert recorder.records[0].working_time is not None


def test_a_recorder_the_runner_doesnt_time_records_no_times() -> None:
    recorder = ListRecorder()
    recorder.bypassed(_at("g"), "g", before_step(), "g")

    [record] = recorder.records
    assert (record.timestamp, record.completed, record.working_time) == (
        None,
        None,
        None,
    )
