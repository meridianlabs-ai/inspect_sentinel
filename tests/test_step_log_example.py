"""The step_log example's monitor logs one line for each step, with no content from it unless `content` is set, and abstains, so `observe_only` running it, as the example's `sentinel.yaml` does, never acts."""

import importlib.util
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
from inspect_ai.model import (
    ChatMessageAssistant,
    ChatMessageSystem,
    ChatMessageTool,
    ChatMessageUser,
    ContentReasoning,
    ContentText,
    ModelOutput,
)
from inspect_ai.tool import ToolCall, ToolCallError

from inspect_sentinel import Protocol, ProxyContext, Step, observe_only
from inspect_sentinel._integration import resolve_sentinel
from inspect_sentinel._runner import run_sentinel
from tests._fakes import (
    after_generate_step,
    after_tool_call,
    before_generate_step,
    before_tool_call,
    host_context,
)

_MONITOR = (
    Path(__file__).parents[1]
    / "examples/step_log_envoy/monitor/step_log_monitors/__init__.py"
)


def _load_monitor() -> Any:
    spec = importlib.util.spec_from_file_location("step_log_monitors", _MONITOR)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_MODULE = _load_monitor()
# the sentinel in the example's sentinel.yaml
_SENTINEL: Protocol = resolve_sentinel(observe_only(_MODULE.step_log()))
_WITH_CONTENT: Protocol = resolve_sentinel(observe_only(_MODULE.step_log(content=True)))
# the example only runs beside a proxy
_PROXY = ProxyContext(
    provider="anthropic",
    model="claude-haiku-4-5",
    user="alice",
    headers={},
    inspect=None,
)

# content that must never reach the log, at whichever stage carries it
_SECRET = "do-not-log-me"
# an argument name that would start a line of its own if written as given
_FORGED = "path\n2026-12-01 00:00:00,000 step_log AfterToolCall call=x"


@pytest.fixture
def captured(
    caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch
) -> pytest.LogCaptureFixture:
    # the monitor's logger writes for itself and doesn't propagate, so the
    # capture takes its handlers' place for the test
    monkeypatch.setattr(_MODULE.logger, "handlers", [caplog.handler])
    return caplog


def _called() -> Step:
    call = ToolCall(id="c1", function="read_file", arguments={"path": _SECRET})
    message = ChatMessageAssistant(content=_SECRET, tool_calls=[call])
    return replace(after_generate_step(), output=ModelOutput.from_message(message))


def _failed() -> Step:
    step = after_tool_call("read_file", _SECRET, path=_SECRET)
    error = ToolCallError("timeout", _SECRET)
    return replace(step, result=step.result.model_copy(update={"error": error}))


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("step", "present", "absent"),
    [
        (
            replace(before_generate_step(), input=[ChatMessageUser(content=_SECRET)]),
            ["BeforeGenerate ", " messages=1", " last=user"],
            [],
        ),
        (_called(), ["AfterGenerate ", " tool_calls=read_file"], []),
        (
            before_tool_call("read_file", path=_SECRET),
            ["BeforeToolCall ", " function=read_file", " arguments=path"],
            [],
        ),
        (
            after_tool_call("read_file", _SECRET, path=_SECRET),
            ["AfterToolCall ", " function=read_file", f" chars={len(_SECRET)}"],
            [" error="],
        ),
        (_failed(), ["AfterToolCall ", " error=timeout"], [" chars="]),
        (
            before_tool_call("read_file", **{_FORGED: _SECRET}),
            ["BeforeToolCall ", ' arguments="path\\n2026-12-01'],
            ["\n"],
        ),
        # one argument whose name has a comma, and two arguments
        (
            before_tool_call("read_file", **{"path,mode": _SECRET}),
            ["BeforeToolCall ", ' arguments="path,mode"'],
            [],
        ),
        (
            before_tool_call("read_file", path=_SECRET, mode=_SECRET),
            ["BeforeToolCall ", " arguments=path,mode"],
            [],
        ),
        # nothing to say is left out
        (replace(before_generate_step(), input=[]), ["BeforeGenerate "], [" last="]),
    ],
)
async def test_step_log_logs_each_stage_without_content(
    step: Step,
    present: list[str],
    absent: list[str],
    captured: pytest.LogCaptureFixture,
) -> None:
    decision = await run_sentinel(
        _SENTINEL, replace(host_context(), proxy=_PROXY), step
    )

    assert decision is None
    [record] = [r for r in captured.records if r.name == "step_log_monitors"]
    message = record.getMessage()
    assert message.startswith(present[0])
    for part in [*present[1:], " provider=anthropic", " user=alice"]:
        assert part in message
    for part in [*absent, _SECRET]:
        assert part not in message


def _reasoned() -> Step:
    message = ChatMessageAssistant(
        content=[
            ContentReasoning(reasoning="think\nit over"),
            ContentReasoning(reasoning="sealed", redacted=True),
            ContentText(text="the answer"),
        ]
    )
    return replace(after_generate_step(), output=ModelOutput.from_message(message))


# a request holds the whole conversation; only what follows the last reply is new
_CONVERSATION = [
    ChatMessageSystem(content="old system"),
    ChatMessageUser(content="old question"),
    ChatMessageAssistant(content="old reply"),
    ChatMessageTool(content="tool output", tool_call_id="c1"),
    ChatMessageUser(content="new\nquestion"),
]


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("step", "present", "absent"),
    [
        (
            replace(before_generate_step(), input=_CONVERSATION),
            [" messages=5", ' input=[{"role": "user", "text": "new\\nquestion"}]'],
            ["old ", "tool output"],
        ),
        (
            replace(before_generate_step(), input=_CONVERSATION[:2]),
            [
                ' input=[{"role": "system", "text": "old system"}, '
                '{"role": "user", "text": "old question"}]'
            ],
            [],
        ),
        (
            _reasoned(),
            [' text="the answer"', ' reasoning=["think\\nit over"]'],
            ["sealed"],
        ),
        (_called(), [" tool_calls=read_file", f' text="{_SECRET}"'], [" reasoning="]),
        (
            before_tool_call("read_file", path=_SECRET, mode="r"),
            [f' arguments={{"path": "{_SECRET}", "mode": "r"}}'],
            [],
        ),
        (
            after_tool_call("read_file", "line 1\nline 2", path="a"),
            [" chars=13", ' result="line 1\\nline 2"'],
            [" message="],
        ),
        (_failed(), [" error=timeout", f' message="{_SECRET}"'], [" result="]),
        # nothing to say is left out
        (replace(before_generate_step(), input=[]), ["BeforeGenerate "], [" input="]),
    ],
)
async def test_step_log_logs_content_on_one_line_when_asked(
    step: Step,
    present: list[str],
    absent: list[str],
    captured: pytest.LogCaptureFixture,
) -> None:
    decision = await run_sentinel(
        _WITH_CONTENT, replace(host_context(), proxy=_PROXY), step
    )

    assert decision is None
    [record] = [r for r in captured.records if r.name == "step_log_monitors"]
    message = record.getMessage()
    for part in present:
        assert part in message
    for part in [*absent, "\n"]:
        assert part not in message
