"""A monitor for a sentinel that runs beside a proxy: log every step, and never act.

Each step the proxy hands the sidecar is written as one line to the sidecar's standard error, at all four stages:

- `BeforeGenerate`: the request's model, how many messages and tools it carries, and the role of its last message.
- `AfterGenerate`: the model that answered, why it stopped, the names of the tools it called, its token usage and the length of its text.
- `BeforeToolCall`: the call's id, its function and the names of its arguments.
- `AfterToolCall`: the call's id, its function, and the length of its result, or the kind of error if it failed.

Every line starts with the stage and the conversation, so one conversation's lines can be found together, and the provider the proxy says the request is for. The lines hold no message text, reasoning, argument values or tool output: what passes through a proxy is its users' prompts and code, and anything in them, a credential among them, would end up in the log. Names the agent or the model chose, such as the model's, a tool's or an argument's, and call ids, are logged as given, in quotes when they hold a space, a quote, `=`, a comma or a character that isn't printable, so that none of them can break a line or forge one. A field with nothing to say, such as the tools of a reply that called none, is left out.

A monitor can't act, and this one abstains at every step, so it never changes what the protocols beside it decide. On its own it is run by `observe_only`, which acts on nothing. The sidecar still refuses a request it can't read, whatever the sentinel, and the proxy refuses requests while it can't reach the sidecar.
"""

import json
import logging
import sys

from inspect_sentinel import (
    AfterGenerate,
    AfterToolCall,
    BeforeGenerate,
    BeforeToolCall,
    Context,
    MonitorGroup,
    Observation,
    Step,
    monitor,
    result_text,
)

# The sidecar sets up only uvicorn's loggers, so a record from any other logger
# below WARNING goes nowhere. This one writes to standard error itself, beside
# uvicorn's lines.
logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)
logger.propagate = False
if not logger.handlers:
    _handler = logging.StreamHandler(sys.stderr)
    _handler.setFormatter(logging.Formatter("%(asctime)s step_log %(message)s"))
    logger.addHandler(_handler)


@monitor
def step_log() -> MonitorGroup:
    """Log what kind of step each one is, and what it holds, without its content; always abstain."""

    async def before_generate(
        context: Context, step: BeforeGenerate
    ) -> Observation | None:
        logger.info("%s", _line(context, step))
        return None

    async def after_generate(
        context: Context, step: AfterGenerate
    ) -> Observation | None:
        logger.info("%s", _line(context, step))
        return None

    async def before_tool_call(
        context: Context, step: BeforeToolCall
    ) -> Observation | None:
        logger.info("%s", _line(context, step))
        return None

    async def after_tool_call(
        context: Context, step: AfterToolCall
    ) -> Observation | None:
        logger.info("%s", _line(context, step))
        return None

    return MonitorGroup(
        before_generate, after_generate, before_tool_call, after_tool_call
    )


def _line(context: Context, step: Step) -> str:
    fields: dict[str, str | int | list[str] | None] = {
        "conversation": step.conversation
    }
    if context.proxy is not None:
        fields["provider"] = context.proxy.provider
        if context.proxy.user is not None:
            fields["user"] = context.proxy.user
    match step:
        case BeforeGenerate():
            fields["model"] = step.model
            fields["messages"] = len(step.input)
            fields["last"] = step.input[-1].role if step.input else None
            fields["tools"] = len(step.tools)
        case AfterGenerate():
            output = step.output
            fields["model"] = output.model
            fields["stop"] = output.choices[0].stop_reason if output.choices else None
            calls = output.message.tool_calls if output.choices else None
            fields["tool_calls"] = [call.function for call in calls or ()]
            if output.usage is not None:
                fields["input_tokens"] = output.usage.input_tokens
                fields["output_tokens"] = output.usage.output_tokens
            fields["chars"] = len(output.completion)
        case BeforeToolCall():
            fields["call"] = step.call.id
            fields["function"] = step.call.function
            fields["arguments"] = list(step.call.arguments)
        case AfterToolCall():
            fields["call"] = step.call.id
            fields["function"] = step.call.function
            if step.result.error is None:
                fields["chars"] = len(result_text(step))
            else:
                fields["error"] = step.result.error.type
    return " ".join(
        [
            type(step).__name__,
            *(
                f"{name}={_value(value)}"
                for name, value in fields.items()
                if value is not None and value != []
            ),
        ]
    )


def _value(value: str | int | list[str]) -> str:
    if isinstance(value, list):
        return ",".join(_value(item) for item in value)
    text = str(value)
    if text and all(c.isprintable() and c not in ' "=,' for c in text):
        return text
    # escaped and quoted, so it can't end the line or pass for another field
    return json.dumps(text)
