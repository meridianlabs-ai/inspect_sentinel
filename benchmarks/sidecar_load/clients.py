"""The load test's clients: each sends one agent model call after another to the sidecar's endpoint for proxies, as a proxy hook does."""

from __future__ import annotations

import base64
import json
import time
import uuid
from dataclasses import dataclass, field
from typing import Any

import anyio
import httpx

TOOLS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "bash",
            "description": "Run a shell command.",
            "parameters": {
                "type": "object",
                "properties": {"cmd": {"type": "string"}},
                "required": ["cmd"],
            },
        },
    }
]


SDK_TRIES = 3
"""How many times a provider's SDK sends a call by default: once, and two retries."""


@dataclass(frozen=True)
class Workload:
    """What each agent model call holds."""

    tool_calls: int = 2
    """The tool calls in each reply, each judged by every monitor."""

    turns: int = 10
    """The earlier turns in each request's conversation, each a tool call and its result."""

    result_chars: int = 1000
    """The size of each earlier tool result, in characters."""


@dataclass
class Calls:
    """What became of the agent model calls the clients made."""

    seconds: list[float] = field(default_factory=list[float])
    """How long each completed call took, from its request reaching the sidecar to its reply being judged, with any time it waited to be sent again after a busy refusal."""

    refused_busy: int = 0
    """How many times a request was refused because the sidecar was judging as many calls as it takes at once."""

    gave_up_busy: int = 0
    """The calls whose request was refused as busy three times, after which a provider's SDK gives up on a call by default."""

    failed: dict[str, int] = field(default_factory=dict[str, int])
    """The calls that didn't complete, by what happened."""


async def run_client(
    client: httpx.AsyncClient,
    url: str,
    number: int,
    workload: Workload,
    until: float,
    calls: Calls,
) -> None:
    """Send one agent model call after another until `until`, by `time.monotonic()`.

    Each call is a `judge_request` and then a `judge_reply` whose turn holds the workload's tool calls. A request refused with a 429 is sent again after the refusal's `retry_after`, twice at most, as a provider's SDK does by default. A call refused a third time is given up on, and the client starts another.

    Args:
        client: The HTTP client.
        url: The sidecar's endpoint for proxies.
        number: Which client this is.
        workload: What each call holds.
        until: When to stop starting calls.
        calls: Where to count what became of each call.
    """
    # the clients don't all connect in one instant
    await anyio.sleep(number * 0.02)
    while time.monotonic() < until:
        common: dict[str, Any] = {
            "id": uuid.uuid4().hex,
            "provider": "openai",
            "format": "openai-chat",
            "model": "gpt-agent",
            "headers": {},
        }
        # a fresh conversation for each call, so each is a run of its own
        body = _request_body(number, workload)
        began = time.monotonic()
        try:
            for tries_left in reversed(range(SDK_TRIES)):
                asked, retry_after = await _call(
                    client, url, "judge_request", common | {"body": body}
                )
                if retry_after is None:
                    break
                calls.refused_busy += 1
                if tries_left:
                    await anyio.sleep(retry_after)
            else:
                calls.gave_up_busy += 1
                continue
            if asked != "pass":
                _count(calls, f"request {asked}")
                continue
            judged, _ = await _call(
                client,
                url,
                "judge_reply",
                common
                | {
                    "status": 200,
                    "content_type": "application/json",
                    "body": base64.b64encode(_reply_body(workload)).decode(),
                },
            )
        except httpx.HTTPError as ex:
            _count(calls, type(ex).__name__)
            continue
        if judged == "pass":
            calls.seconds.append(time.monotonic() - began)
        else:
            _count(calls, f"reply {judged}")


def _count(calls: Calls, what: str) -> None:
    calls.failed[what] = calls.failed.get(what, 0) + 1


async def _call(
    client: httpx.AsyncClient, url: str, method: str, params: dict[str, Any]
) -> tuple[str, float | None]:
    # What the sidecar answered: the action, a refusal's status with it, or
    # the JSON-RPC error that says the call wasn't judged. With it, how long
    # a refusal as busy asks the client to wait before it tries again.
    answered = await client.post(
        url, json={"jsonrpc": "2.0", "id": 1, "method": method, "params": params}
    )
    answer: dict[str, Any] = answered.json()
    if "error" in answer:
        return f"not judged: {str(answer['error'].get('message', ''))[:60]}", None
    result: dict[str, Any] = answer.get("result", {})
    if result.get("action") != "refuse":
        return str(result.get("action")), None
    retry_after = result.get("retry_after")
    return (
        f"refuse:{result.get('status')}",
        float(retry_after) if isinstance(retry_after, int) else None,
    )


def _request_body(number: int, workload: Workload) -> dict[str, Any]:
    tag = uuid.uuid4().hex
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": "You are a helpful agent."},
        {
            "role": "user",
            "content": f"Task {number}-{tag}: tidy the files under /work.",
        },
    ]
    result = ("lorem ipsum dolor sit amet " * (workload.result_chars // 27 + 1))[
        : workload.result_chars
    ]
    for turn in range(workload.turns):
        call = f"call_{tag[:8]}_{turn}"
        messages.append(
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": call,
                        "type": "function",
                        "function": {
                            "name": "bash",
                            "arguments": json.dumps({"cmd": f"ls /work/{turn}"}),
                        },
                    }
                ],
            }
        )
        messages.append({"role": "tool", "tool_call_id": call, "content": result})
    return {"model": "gpt-agent", "messages": messages, "tools": TOOLS}


def _reply_body(workload: Workload) -> bytes:
    tool_calls = [
        {
            "id": f"call_{uuid.uuid4().hex[:12]}",
            "type": "function",
            "function": {
                "name": "bash",
                "arguments": json.dumps({"cmd": f"cat /work/file{index}"}),
            },
        }
        for index in range(workload.tool_calls)
    ]
    return json.dumps(
        {
            "id": f"chatcmpl-{uuid.uuid4().hex}",
            "object": "chat.completion",
            "created": int(time.time()),
            "model": "gpt-agent",
            "choices": [
                {
                    "index": 0,
                    "message": {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": tool_calls,
                    },
                    "finish_reason": "tool_calls",
                }
            ],
            "usage": {
                "prompt_tokens": 1000,
                "completion_tokens": 50,
                "total_tokens": 1050,
            },
        }
    ).encode()
