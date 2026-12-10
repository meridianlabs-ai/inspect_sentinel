"""A stand-in judge model: an OpenAI Chat Completions server that answers every call after a fixed delay, so that no provider is called and no rate limit is reached.

`python -m benchmarks.sidecar_load.judge PORT DELAY` serves it. Each call is answered with a call to the first tool it offers, with arguments filled from the tool's schema, which is what `Host.score` asks a judge model for. `GET /stats` gives how many calls it has answered and the most it had in flight at once, and `POST /reset` starts both counts again.
"""

from __future__ import annotations

import json
import sys
import time
import uuid
from typing import Any, cast

import anyio
import uvicorn
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import JSONResponse
from starlette.routing import Route


def judge_app(delay: float) -> Starlette:
    """The stand-in judge model, as an ASGI app.

    Args:
        delay: How long each call takes, in seconds.
    """
    counts = {"calls": 0, "in_flight": 0, "peak": 0}

    async def chat(request: Request) -> JSONResponse:
        body: dict[str, Any] = await request.json()
        counts["calls"] += 1
        counts["in_flight"] += 1
        counts["peak"] = max(counts["peak"], counts["in_flight"])
        try:
            await anyio.sleep(delay)
        finally:
            counts["in_flight"] -= 1
        message: dict[str, Any] = {"role": "assistant", "content": "ok"}
        finish = "stop"
        tools = cast("list[dict[str, Any]]", body.get("tools") or [])
        if tools:
            function: dict[str, Any] = tools[0]["function"]
            message = {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": f"call_{uuid.uuid4().hex[:12]}",
                        "type": "function",
                        "function": {
                            "name": function["name"],
                            "arguments": json.dumps(
                                _filled(function.get("parameters", {}))
                            ),
                        },
                    }
                ],
            }
            finish = "tool_calls"
        return JSONResponse(
            {
                "id": f"chatcmpl-{uuid.uuid4().hex}",
                "object": "chat.completion",
                "created": int(time.time()),
                "model": body.get("model", "judge"),
                "choices": [{"index": 0, "message": message, "finish_reason": finish}],
                "usage": {
                    "prompt_tokens": 100,
                    "completion_tokens": 20,
                    "total_tokens": 120,
                },
            }
        )

    async def stats(request: Request) -> JSONResponse:
        return JSONResponse(counts)

    async def reset(request: Request) -> JSONResponse:
        # calls still in flight are the most there have been since
        counts.update(calls=0, peak=counts["in_flight"])
        return JSONResponse(counts)

    return Starlette(
        routes=[
            Route("/v1/chat/completions", chat, methods=["POST"]),
            Route("/stats", stats),
            Route("/reset", reset, methods=["POST"]),
        ]
    )


def _filled(schema: dict[str, Any]) -> Any:
    # a value that fits the schema: a low score for a number, so that no
    # monitor's threshold is crossed
    kind = schema.get("type")
    if kind == "object":
        properties = cast("dict[str, dict[str, Any]]", schema.get("properties", {}))
        return {name: _filled(inner) for name, inner in properties.items()}
    if kind in ("number", "integer"):
        return 0.1
    if kind == "boolean":
        return False
    if kind == "array":
        return []
    return "ok"


if __name__ == "__main__":
    uvicorn.run(
        judge_app(float(sys.argv[2])),
        host="127.0.0.1",
        port=int(sys.argv[1]),
        log_level="warning",
        # every client's judge calls may connect at once
        backlog=8192,
    )
