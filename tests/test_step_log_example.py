"""The step_log example's monitor logs one line for each step, with no content from it, and abstains, so the sentinel the example configures, `observe_only` running it, never acts."""

import importlib.util
import logging
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
from inspect_ai.model import ChatMessageAssistant, ChatMessageUser, ModelOutput
from inspect_ai.tool import ToolCall

from inspect_sentinel import Protocol, Step, observe_only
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


def _load_rule() -> Any:
    spec = importlib.util.spec_from_file_location("step_log_monitors", _MONITOR)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_MODULE = _load_rule()
# the sentinel in the example's sentinel.yaml
_SENTINEL: Protocol = resolve_sentinel(observe_only(_MODULE.step_log()))

# content that must never reach the log, at whichever stage carries it
_SECRET = "do-not-log-me"


def _called() -> Step:
    call = ToolCall(id="c1", function="read_file", arguments={"path": _SECRET})
    message = ChatMessageAssistant(content=_SECRET, tool_calls=[call])
    return replace(after_generate_step(), output=ModelOutput.from_message(message))


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("step", "line"),
    [
        (
            replace(before_generate_step(), input=[ChatMessageUser(content=_SECRET)]),
            ["BeforeGenerate", "messages=1", "last=user"],
        ),
        (_called(), ["AfterGenerate", "tool_calls=read_file"]),
        (
            before_tool_call("read_file", path=_SECRET),
            ["BeforeToolCall", "function=read_file", "arguments=path"],
        ),
        (
            after_tool_call("read_file", _SECRET, path=_SECRET),
            ["AfterToolCall", "function=read_file", f"chars={len(_SECRET)}"],
        ),
    ],
)
async def test_step_log_logs_each_stage_without_content(
    step: Step, line: list[str], caplog: pytest.LogCaptureFixture
) -> None:
    # the monitor's logger writes for itself and doesn't propagate, so the capture
    # is attached to it directly
    _MODULE.logger.addHandler(caplog.handler)
    try:
        decision = await run_sentinel(_SENTINEL, host_context(), step)
    finally:
        _MODULE.logger.removeHandler(caplog.handler)

    assert decision is None
    [record] = [r for r in caplog.records if r.name == "step_log_monitors"]
    assert record.levelno == logging.INFO
    message = record.getMessage()
    assert message.split()[0] == line[0]
    assert set(line[1:]) <= set(message.split())
    assert _SECRET not in message
