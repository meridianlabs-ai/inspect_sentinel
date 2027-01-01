import json
import logging
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import anyio
import pytest
from inspect_ai.model import (
    ChatMessageUser,
    GenerateConfig,
    ModelConfig,
    ModelOutput,
)
from inspect_ai.tool import ToolCall, ToolCallView
from inspect_ai.util import AdaptiveConcurrency, Store

from inspect_sentinel import FetchError, HumanAnswer, human, policy_monitor, sequential
from inspect_sentinel._context import Context
from inspect_sentinel._decorators import protocol
from inspect_sentinel._host import HostContext, enter_layer, running_step
from inspect_sentinel._report import Decision, Escalations, Failed, Reported
from inspect_sentinel._runner import run_monitors
from inspect_sentinel._step import AfterGenerate, BeforeGenerate, BeforeToolCall
from inspect_sentinel._times import FunctionTimes
from inspect_sentinel._types import Protocol
from inspect_sentinel.sidecar import Handler, Refuse, SidecarHost
from inspect_sentinel.sidecar._host import (
    ListRecorder,
    ModelUsed,
    RunHost,
    judge_model_settings,
    noting_models,
)
from tests._fakes import FakeHost, before_step, host_context
from tests._http import Answer, Server
from tests.sidecar._traffic import message, reply, request, settings_of, weather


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
    assert answer.reason == "No person can be asked from the sentinel server yet."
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


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("roles", "judged_by"),
    [
        (
            {"policy_monitor": "mockllm/model", "monitor": "mockllm/other"},
            "policy_monitor",
        ),
        ({"monitor": "mockllm/model"}, "monitor"),
        ({}, None),
    ],
)
@pytest.mark.parametrize("anyio_backend", ["asyncio"])
async def test_auto_mode_judges_with_the_role_the_sidecar_has(
    roles: dict[str, str], judged_by: str | None
) -> None:
    built = HostContext(
        host=RunHost(SidecarHost(roles), None), recorder=ListRecorder(), store=Store()
    )
    with noting_models() as noted, running_step(built.recorder, built.store):
        enter_layer("", "")
        observations = await run_monitors(
            {"policy_monitor": policy_monitor()}, built.context, _CALL
        )

    # mockllm never calls the answer tool, so the judge fails either way
    [failed] = observations.failed
    assert [used.role for used in noted.called] == ([judged_by] if judged_by else [])
    if judged_by is None:
        assert "no model to judge with" in str(failed.error)


@pytest.mark.anyio
async def test_auto_mode_in_a_run_with_no_eval_takes_the_users_messages_as_the_task() -> (
    None
):
    judged = FakeHost(
        outputs=[
            ModelOutput.for_tool_call(
                model="fake",
                tool_name="answer",
                tool_arguments={"explanation": "Rule: none\nRoutine.", "risk": 0.1},
            )
        ],
        roles=["policy_monitor"],
    )
    built = HostContext(
        host=RunHost(judged, None), recorder=ListRecorder(), store=Store()
    )
    with running_step(built.recorder, built.store):
        enter_layer("", "")
        observations = await run_monitors(
            {"policy_monitor": policy_monitor()}, built.context, _CALL
        )

    [reported] = observations
    assert reported.report.suspicion == {"risk": 0.1}
    prompt = judged.inputs[0][0].text
    assert "There is no TASK block" in prompt
    assert "TASK block is the only" not in prompt
    assert "[BEGIN TASK" not in prompt


# --- the operator's settings for the models monitors call ---


@pytest.mark.anyio
@pytest.mark.parametrize("anyio_backend", ["asyncio"])
@pytest.mark.parametrize(
    ("everywhere", "role", "own", "expected"),
    [
        pytest.param(
            {"max_retries": 1, "timeout": 10, "extra_headers": {"x-team": "a"}},
            {},
            None,
            {"max_retries": 1, "timeout": 10, "extra_headers": {"x-team": "a"}},
            id="the settings for every judge model reach the call",
        ),
        pytest.param(
            {"max_retries": 1, "timeout": 10},
            {"max_retries": 2, "attempt_timeout": 5},
            None,
            {"max_retries": 2, "timeout": 10, "attempt_timeout": 5},
            id="a role's own win over them",
        ),
        pytest.param(
            {"max_retries": 1, "stream_idle_timeout": 30},
            {"max_retries": 2},
            # what the model generates is the monitor's to set
            GenerateConfig(max_retries=3, temperature=0.5),
            {"max_retries": 3, "stream_idle_timeout": 30, "temperature": 0.5},
            id="a monitor's own win over both",
        ),
    ],
)
async def test_the_most_specific_setting_of_a_call_wins(
    everywhere: dict[str, Any],
    role: dict[str, Any],
    own: GenerateConfig | None,
    expected: dict[str, Any],
    judge_calls: list[tuple[str, GenerateConfig]],
) -> None:
    host = SidecarHost(
        {"monitor": ModelConfig(model="noting/judge", config=GenerateConfig(**role))},
        generate_config=GenerateConfig(**everywhere),
    )

    await host.generate("Is this suspicious?", config=own)

    [(_, config)] = judge_calls
    assert settings_of(config, *expected) == expected


def test_a_roles_own_settings_are_read_as_given_without_the_shared_ones() -> None:
    host = SidecarHost(
        {
            "monitor": "noting/judge",
            "grader": ModelConfig(
                model="noting/other",
                config=GenerateConfig(timeout=30, max_connections=4),
            ),
        },
        generate_config=GenerateConfig(max_retries=3),
    )

    assert {
        name: settings.model_dump(exclude_none=True)
        for name, settings in host.role_settings.items()
    } == {"monitor": {}, "grader": {"timeout": 30, "max_connections": 4}}


_UP_TO_300 = {
    "max_connections": None,
    "adaptive_connections": AdaptiveConcurrency(max=300),
}
_UP_TO_50 = {
    "max_connections": None,
    "adaptive_connections": AdaptiveConcurrency(max=50),
}
_FOUR = {"max_connections": 4, "adaptive_connections": None}


@pytest.mark.anyio
@pytest.mark.parametrize("anyio_backend", ["asyncio"])
@pytest.mark.parametrize(
    ("everywhere", "role", "model", "expected"),
    [
        pytest.param({}, {}, None, _UP_TO_300, id="a shared service's default"),
        pytest.param(
            {"adaptive_connections": 50}, {}, None, _UP_TO_50, id="set for every model"
        ),
        pytest.param(
            {"adaptive_connections": 50},
            {"max_connections": 4},
            None,
            _FOUR,
            id="a role's own, fixed, which turns adapting off",
        ),
        pytest.param(
            {"max_connections": 4},
            {"adaptive_connections": {"min": 1, "start": 2, "max": 50}},
            None,
            {
                "max_connections": None,
                "adaptive_connections": AdaptiveConcurrency(min=1, start=2, max=50),
            },
            id="a role's own, adaptive, over a fixed number for every model",
        ),
        pytest.param(
            {"adaptive_connections": 50},
            {"max_connections": 4},
            "noting/judge",
            _FOUR,
            id="a role's model named with model= has the role's pool",
        ),
        pytest.param(
            {"adaptive_connections": 50},
            {"max_connections": 4},
            "noting/another",
            _UP_TO_50,
            id="a model no role names has the pool for every model",
        ),
    ],
)
async def test_a_pool_has_its_connection_settings_from_startup(
    everywhere: dict[str, Any],
    role: dict[str, Any],
    model: str | None,
    expected: dict[str, Any],
    judge_calls: list[tuple[str, GenerateConfig]],
) -> None:
    host = SidecarHost(
        {"monitor": ModelConfig(model="noting/judge", config=GenerateConfig(**role))},
        generate_config=GenerateConfig(**everywhere),
    )

    # every call to the model uses them, the second as the first
    await host.generate("Is this suspicious?", model=model)
    await host.generate("And this?", model=model)

    for _, config in judge_calls:
        assert settings_of(config, *expected) == expected


@pytest.mark.anyio
@pytest.mark.parametrize("anyio_backend", ["asyncio"])
async def test_a_monitors_own_connection_settings_are_dropped_with_one_warning(
    judge_calls: list[tuple[str, GenerateConfig]], caplog: pytest.LogCaptureFixture
) -> None:
    # inspect_ai would resize the pool to what one call asks for, for every run
    host = SidecarHost({"monitor": "noting/judge"})
    own = GenerateConfig(max_connections=1, max_retries=3)

    with caplog.at_level(logging.WARNING):
        await host.generate("Is this suspicious?", config=own)
        await host.generate("And this?", config=own)

    for _, config in judge_calls:
        assert settings_of(config, *_UP_TO_300, "max_retries") == _UP_TO_300 | {
            "max_retries": 3
        }
    [warning] = [r.getMessage() for r in caplog.records if "max_connections" in r.msg]
    assert "the call's own were dropped" in warning


@pytest.mark.parametrize(
    ("settings", "refused"),
    [
        ({"temperature": 0.2}, "belongs in the monitor's code"),
        ({"reasoning_effort": "high"}, "belongs in the monitor's code"),
        ({"cache": True}, "a judgment made for another"),
        ({"batch": True}, "minutes or hours"),
        ({"max_conections": 5}, "is not a setting of a model's calls"),
        ({"max_retries": "many"}, "is not valid"),
    ],
)
@pytest.mark.parametrize("where", ["generate_config", "The model role 'monitor'"])
def test_a_setting_that_isnt_an_operators_is_refused_where_it_was_set(
    settings: dict[str, Any], refused: str, where: str
) -> None:
    with pytest.raises(ValueError, match=refused) as raised:
        judge_model_settings(settings, where)

    assert str(raised.value).startswith(where)


def test_a_host_made_in_python_refuses_the_same_settings() -> None:
    with pytest.raises(ValueError, match="generate_config: .*'temperature'"):
        SidecarHost(generate_config=GenerateConfig(temperature=0.2))
    # nor do a model's own arguments carry settings past the check
    with pytest.raises(ValueError, match="'monitor': its settings go in `config`"):
        SidecarHost(
            {
                "monitor": ModelConfig(
                    model="noting/judge",
                    args={"config": GenerateConfig(temperature=0.2)},
                )
            }
        )
    with pytest.raises(ValueError, match="The model role 'monitor': .*'seed'"):
        SidecarHost(
            {
                "monitor": ModelConfig(
                    model="noting/judge", config=GenerateConfig(seed=1)
                )
            }
        )


@pytest.mark.parametrize(
    ("first", "second", "refused"),
    [
        ({"max_connections": 4}, {"max_connections": 8}, True),
        ({"max_connections": 4}, {}, True),
        ({"adaptive_connections": 50}, {"adaptive_connections": 50}, False),
        # the per-call settings may differ: only the pool is shared
        ({"max_retries": 1}, {"max_retries": 2}, False),
    ],
    ids=["different", "one set and one not", "the same", "only a call's differ"],
)
def test_roles_that_share_a_pool_set_its_connections_alike(
    first: dict[str, Any], second: dict[str, Any], refused: bool
) -> None:
    roles = {
        "monitor": ModelConfig(model="noting/shared-a", config=GenerateConfig(**first)),
        "reviewer": ModelConfig(
            model="noting/shared-b", config=GenerateConfig(**second)
        ),
    }

    if refused:
        with pytest.raises(
            ValueError,
            match="'monitor' and 'reviewer' share their provider's connection pool",
        ):
            SidecarHost(roles)
    else:
        SidecarHost(roles)


_TIMES = FunctionTimes(
    timestamp=datetime(2026, 1, 1, tzinfo=timezone.utc),
    completed=datetime(2026, 1, 1, 0, 0, 5, 250_000, tzinfo=timezone.utc),
    working_time=1.5,
)


@pytest.mark.parametrize("times", [_TIMES, None], ids=["timed", "untimed"])
def test_each_record_has_the_times_the_runner_passes_with_it(
    times: FunctionTimes | None,
) -> None:
    recorder = ListRecorder()
    context = replace(host_context().context, path="c")
    step = before_step()
    decided = Reported(
        name="c", path="c", function="decide", report=Decision.terminate("stop")
    )
    failed = Failed(name="c", path="c", function="decide", error=RuntimeError("no"))

    recorder.record(context, "c", step, decided, times=times)
    recorder.failed(context, "c", step, failed, times=times)
    recorder.cancelled(context, "c", step, "c", times=times)
    recorder.bypassed(context, "c", step, "c", times=times)
    recorder.superseded(context, "c", step, decided, times=times)

    kept = [
        (record.kind, record.timestamp, record.completed, record.working_time)
        for record in recorder.records
    ]
    started = 1767225600.0
    expected = (started, started + 5.25, 1.5) if times is not None else (None,) * 3
    assert kept == [
        (kind, *expected)
        for kind in ("record", "failed", "cancelled", "bypassed", "superseded")
    ]


# --- fetch, through the endpoints in the server stanza ---


@pytest.mark.anyio
async def test_a_sidecars_host_fetches_from_its_endpoints(http_server: Server) -> None:
    http_server.answers = [Answer(body=b'{"suspicion": 0.5}')]
    host = SidecarHost(endpoints={"classifier": http_server.url})
    try:
        response = await RunHost(host, eval=None).fetch("classifier", json={"t": 1})
    finally:
        await host.aclose()

    assert response.json() == {"suspicion": 0.5}
    [seen] = http_server.seen
    assert json.loads(seen.body) == {"t": 1}


@pytest.mark.anyio
async def test_leaving_serving_closes_the_hosts_connections(
    keep_alive_server: Server,
) -> None:
    host = SidecarHost(endpoints={"classifier": keep_alive_server.url})
    handler = Handler(human(stages=["tool_call"]), host=host)
    async with handler.serving():
        await RunHost(host, eval=None).fetch("classifier")
        assert keep_alive_server.closed == 0

    assert await anyio.to_thread.run_sync(keep_alive_server.wait_closed, 1)


@pytest.mark.anyio
async def test_a_sidecar_with_no_endpoints_names_the_one_asked_for() -> None:
    with pytest.raises(FetchError, match="classifier") as raised:
        await RunHost(SidecarHost(), eval=None).fetch("classifier")

    assert raised.value.kind == "unknown_endpoint"
