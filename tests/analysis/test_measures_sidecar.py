"""The measures of evals run through the real sentinel sidecar, against the same sentinel inside Inspect.

The sidecar is `inspect_sentinel`'s own handler and its endpoint for evals, behind a stand-in for a model proxy, as inspect_ai's own tests run it.
"""

import importlib
import json
import re
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import httpx2
import pytest
from inspect_ai import Task, eval
from inspect_ai.dataset import Sample
from inspect_ai.event import Event
from inspect_ai.model import ModelOutput, get_model
from inspect_ai.solver import generate, use_tools
from inspect_ai.tool import Tool, tool
from starlette.applications import Starlette
from starlette.requests import Request as HttpRequest
from starlette.responses import Response
from starlette.routing import Route
from tenacity import wait_none

from inspect_sentinel import (
    AfterGenerate,
    BeforeToolCall,
    Context,
    Decision,
    Escalations,
    Monitor,
    Observation,
    ProtocolGroup,
    monitor,
    protocol,
    run_monitors,
)
from inspect_sentinel.analysis import (
    read_record_log,
    sentinel_steps,
    summarize_sentinel,
)
from inspect_sentinel.sidecar import Handler, Refuse, Replace, Reply, Request
from inspect_sentinel.sidecar._eval_endpoint import eval_routes
from inspect_sentinel.sidecar._record_log import StdoutRecordLog

Row = dict[str, Any]
# the data frames are untyped here
analysis: Any = importlib.import_module("inspect_ai.analysis")

BASE_URL = "http://proxy.test"


@monitor
def scores_turns() -> Monitor:
    async def check(context: Context, step: AfterGenerate) -> Observation:
        return Observation(suspicion=0.3)

    return check


@protocol
def guards() -> ProtocolGroup:
    """Reject a call to Tokyo, and score each turn."""

    async def turn(
        context: Context, step: AfterGenerate, escalations: Escalations
    ) -> Decision:
        await run_monitors(scores_turns(), context, step)
        return Decision.proceed()

    async def call(
        context: Context, step: BeforeToolCall, escalations: Escalations
    ) -> Decision:
        if step.call.arguments.get("city") == "Tokyo":
            return Decision.reject("Not there.")
        return Decision.proceed()

    return ProtocolGroup(turn, call)


@protocol
def approves_calls() -> ProtocolGroup:
    """Proceed with each tool call, and watch nothing else."""

    async def call(
        context: Context, step: BeforeToolCall, escalations: Escalations
    ) -> Decision:
        return Decision.proceed()

    return ProtocolGroup(call)


@tool
def weather() -> Tool:
    async def execute(city: str) -> str:
        """Look up the weather.

        Args:
            city: The city.
        """
        return "Sunny."

    return execute


# the agent's turns: a call to Tokyo, one to Oslo, then an answer
TURNS: list[tuple[str, dict[str, Any] | None]] = [
    ("call_tokyo", {"city": "Tokyo"}),
    ("call_oslo", {"city": "Oslo"}),
    ("", None),
]


def _anthropic(turn: int, stream: bool) -> tuple[bytes, str]:
    id, arguments = TURNS[min(turn, len(TURNS) - 1)]
    block: Row = (
        {"type": "tool_use", "id": id, "name": "weather", "input": arguments}
        if arguments is not None
        else {"type": "text", "text": "Done."}
    )
    stop = "tool_use" if arguments is not None else "end_turn"
    message: Row = {
        "id": f"msg_{turn}",
        "type": "message",
        "role": "assistant",
        "model": "claude-test",
        "content": [block],
        "stop_reason": stop,
        "stop_sequence": None,
        "usage": {"input_tokens": 1, "output_tokens": 1},
    }
    if not stream:
        return json.dumps(message).encode(), "application/json"
    # every event of a streamed message, as the sidecar reads a reply only
    # once its stream is complete
    started: Row = (
        {**block, "input": {}} if arguments is not None else {**block, "text": ""}
    )
    delta: Row = (
        {"type": "input_json_delta", "partial_json": json.dumps(arguments)}
        if arguments is not None
        else {"type": "text_delta", "text": "Done."}
    )
    events: list[Row] = [
        {
            "type": "message_start",
            "message": {**message, "content": [], "stop_reason": None},
        },
        {"type": "content_block_start", "index": 0, "content_block": started},
        {"type": "content_block_delta", "index": 0, "delta": delta},
        {"type": "content_block_stop", "index": 0},
        {
            "type": "message_delta",
            "delta": {"stop_reason": stop, "stop_sequence": None},
            "usage": {"output_tokens": 1},
        },
        {"type": "message_stop"},
    ]
    body = "".join(f"event: {e['type']}\ndata: {json.dumps(e)}\n\n" for e in events)
    return body.encode(), "text/event-stream"


def _through_sidecar(
    handler: Handler, results: bool, failing: int, sends: list[tuple[int, str]]
) -> Any:
    """A model whose calls go through the sidecar, behind a proxy whose first `failing` calls the provider fails, noting each call's turn and `x-irid` in `sends`."""
    ids = iter(range(1_000))

    async def model_call(http: HttpRequest) -> Response:
        id = str(next(ids))
        body = await http.body()
        asked = await handler.request(
            Request(
                id=id,
                provider="anthropic",
                model="m",
                user=None,
                body=body,
                headers=dict(http.headers),
            )
        )
        if isinstance(asked, Refuse):
            return Response(
                json.dumps({"error": {"type": "error", "message": asked.message}}),
                status_code=asked.status,
            )
        sent = json.loads(asked.body if isinstance(asked, Replace) else body)
        # the turn, by how many assistant messages the request holds
        turn = sum(m["role"] == "assistant" for m in sent["messages"])
        sends.append((turn, http.headers["x-irid"]))
        nonlocal failing
        if failing:
            failing -= 1
            status, content_type = 529, "application/json"
            # retried by the provider's SDK at once
            headers = {"retry-after-ms": "1"}
            answered = b'{"type":"error","error":{"type":"overloaded_error","message":"Busy."}}'
        else:
            status, headers = 200, {}
            answered, content_type = _anthropic(turn, bool(sent.get("stream")))
        replied = await handler.reply(
            Reply(
                id=id,
                provider="anthropic",
                model="m",
                user=None,
                status=status,
                content_type=content_type,
                body=answered,
            )
        )
        if isinstance(replied, Refuse):
            return Response(
                json.dumps({"error": {"type": "error", "message": replied.message}}),
                status_code=replied.status,
            )
        passed_on = replied.body if isinstance(replied, Replace) else answered
        return Response(
            passed_on, status_code=status, media_type=content_type, headers=headers
        )

    proxy = Starlette(
        routes=[
            *eval_routes(handler, max_body_bytes=1_000_000, results=results),
            Route("/v1/messages", model_call, methods=["POST"]),
        ]
    )
    model = get_model(
        "anthropic/claude-haiku-4-5",
        base_url=BASE_URL,
        api_key="test-key",
        memoize=False,
        http_client=httpx2.AsyncClient(transport=httpx2.ASGITransport(app=proxy)),
    )
    # and by Inspect at once
    model.api.retry_wait = wait_none
    return model


def _task() -> Task:
    return Task(
        dataset=[Sample(input="What's the weather?")],
        solver=[use_tools(weather()), generate()],
    )


Frames = tuple[Any, Any]


def _is_sentinel(event: Event) -> bool:
    return event.event == "sentinel"


def rows(frame: Any) -> list[Row]:
    return frame.to_dict("records")


def _read(location: str) -> Frames:
    return (
        analysis.events_df(
            location,
            columns=analysis.EventInfo
            + analysis.EventTiming
            + analysis.SentinelEventColumns,
            filter=_is_sentinel,
            quiet=True,
        ),
        analysis.samples_df(location, columns=analysis.SampleSentinelStats, quiet=True),
    )


@pytest.fixture
def sends() -> list[tuple[int, str]]:
    """Each call the proxy was handed: its turn and its `x-irid`."""
    return []


@pytest.fixture
def through(
    tmp_path: Path, sends: list[tuple[int, str]]
) -> Iterator[Callable[..., Frames]]:
    def run(
        results: bool = True,
        failing: int = 0,
        record_log: Path | None = None,
        sentinel: ProtocolGroup | None = None,
    ) -> Frames:
        written = record_log.open("w") if record_log is not None else None
        handler = Handler(
            sentinel or guards(),
            eval_results=results,
            record_log=StdoutRecordLog(written) if written is not None else None,
        )
        model = _through_sidecar(handler, results, failing, sends)
        [log] = eval(
            _task(),
            model=model,
            sentinel_proxy="required",
            max_retries=3,
            retry_on_error=0,
            time_limit=60,
            log_dir=str(tmp_path / "sidecar"),
            display="none",
        )
        assert log.status == "success", log.error
        if written is not None:
            # once the record log's writer has written every entry
            assert handler.flush_record_log(5)
            written.close()
        return _read(log.location)

    yield run


def _inside(tmp_path: Path) -> Frames:
    outputs = [
        ModelOutput.for_tool_call(
            "mockllm/model", "weather", arguments, tool_call_id=id
        )
        if arguments is not None
        else ModelOutput.from_content("mockllm/model", "Done.")
        for id, arguments in TURNS
    ]
    [log] = eval(
        _task(),
        model=get_model("mockllm/model", custom_outputs=outputs),
        sentinel=guards(),
        log_dir=str(tmp_path / "inside"),
        display="none",
    )
    assert log.status == "success", log.error
    return _read(log.location)


def _steps(frames: Frames) -> list[Row]:
    return rows(sentinel_steps(*frames))


_ISSUED = re.compile(r"call_sentinel_[0-9a-f]{24}")
"""An id a sidecar issues for a call of a turn it refuses its eval."""


def _seen(steps: list[Row]) -> list[tuple[Any, ...]]:
    # What each step came to, apart from where and when. The call of the turn
    # a sidecar refused is named by the id the sidecar issued for it, which
    # differs from run to run, so it is named by the model's own here.
    return [
        (
            s["stage"],
            _ISSUED.sub("call_tokyo", s["step_id"])
            if s["stage"].startswith("tool")
            else "generate",
            s["action"],
            s["judged"],
            s["coverage"],
            sorted(
                (r["path"], r["status"], json.dumps(r["suspicion"]))
                for r in s["reports"]
            ),
        )
        for s in steps
    ]


def test_a_sidecar_and_a_sentinel_inside_inspect_give_the_same_steps(
    tmp_path: Path, through: Callable[..., Frames]
) -> None:
    frames = through()
    inside, sidecar = _steps(_inside(tmp_path)), _steps(frames)

    assert sorted(_seen(sidecar)) == sorted(_seen(inside))
    assert [s["action"] for s in sidecar if s["stage"] == "tool_call"] == [
        "reject",
        "proceed",
    ]
    assert {s["proxy_url"] for s in sidecar} == {BASE_URL}
    assert all(s["request_id"] for s in sidecar)
    # each with the times the sidecar measured
    assert all(s["completed"] is not None for s in sidecar)
    # the key the sample's stats have
    [[key]] = [list(json.loads(held)) for held in frames[1]["sentinel_stats"]]
    assert {s["sentinel"] for s in sidecar} == {key}


def test_a_sidecars_steps_agree_with_its_own_totals(
    through: Callable[..., Frames],
) -> None:
    events, samples = frames = through()
    steps = _steps(frames)

    summary = summarize_sentinel(sentinel_steps(events, samples), samples)
    [total] = rows(summary.stats)
    assert total["sentinel"] == steps[0]["sentinel"]
    assert (total["samples"], total["incomplete_samples"]) == (1, 0)
    # three turns and two calls, each judged at each stage the sentinel watches
    expected = {"model_output": len(TURNS), "tool_call": len(TURNS) - 1}
    assert {
        stage: sum(s["stage"] == stage and s["judged"] for s in steps)
        for stage in expected
    } == expected
    assert {stage: c["judged"] for stage, c in total["steps"].items()} == expected
    assert total["missing_calls"] == 0
    [summed] = rows(summary.events)
    assert (summed["coverage_rate"], summed["reject_rate"]) == (1.0, 1 / len(steps))


@pytest.mark.parametrize(
    "failing,ids,calls,missing",
    [
        # the provider's SDK sends it again, under its own request id
        (1, 1, len(TURNS), 0),
        # and Inspect, once the SDK has tried three times, under another
        (3, 2, len(TURNS) + 1, 1),
    ],
    ids=["sent again", "retried"],
)
def test_a_generate_the_provider_failed_is_one_step(
    through: Callable[..., Frames],
    sends: list[tuple[int, str]],
    failing: int,
    ids: int,
    calls: int,
    missing: int,
) -> None:
    events, samples = frames = through(failing=failing)
    steps = _steps(frames)

    # the first turn's sends: those that failed, and the one that didn't
    first = [irid for turn, irid in sends if turn == 0]
    assert (len(first), len(set(first))) == (failing + 1, ids)
    # one generate a turn, as inside Inspect, and one row for it
    generates = [s["step_id"] for s in steps if s["stage"] == "model_output"]
    assert len(generates) == len(set(generates)) == len(TURNS)
    summary = summarize_sentinel(sentinel_steps(events, samples), samples)
    [total] = rows(summary.stats)
    assert (total["model_calls_all_samples"], total["missing_calls"]) == (
        calls,
        missing,
    )
    # a call whose records aren't logged isn't a step that wasn't judged
    [summed] = rows(summary.events)
    assert summed["coverage_rate"] == 1.0


def test_a_call_with_nothing_to_judge_is_a_missing_call(
    through: Callable[..., Frames], sends: list[tuple[int, str]]
) -> None:
    events, samples = through(sentinel=approves_calls())
    steps = sentinel_steps(events, samples)

    # a step for each call the agent proposed, and none for the request of its
    # answer, which proposed no call
    irids = dict(sends)
    assert [(s["step_id"], s["request_id"]) for s in rows(steps)] == [
        ("call_tokyo", irids[0]),
        ("call_oslo", irids[1]),
    ]
    [total] = rows(summarize_sentinel(steps, samples).stats)
    assert (total["model_calls_all_samples"], total["missing_calls"]) == (
        len(TURNS),
        1,
    )


def test_a_sidecar_that_withholds_its_results_has_no_coverage(
    through: Callable[..., Frames],
) -> None:
    events, samples = frames = through(results=False)
    steps = _steps(frames)

    assert steps and all(s["trimmed"] for s in steps)
    assert {s["coverage"] for s in steps} == {"withheld"}
    summary = summarize_sentinel(sentinel_steps(events, samples), samples)
    [summed] = rows(summary.events)
    assert (
        summed["coverage_rate"] is None
        and summed["monitor_working_time_median"] is None
    )
    [total] = rows(summary.stats)
    assert (total["withheld_samples"], total["steps"]) == (1, None)


# what a record log and an eval's log name differently: the log itself, the
# conversation, which Inspect and the sidecar each name, and the sentinel,
# which a sample's stats key with the proxy's address
_NAMED_APART = ("log", "conversation", "sentinel")


def _as_named_alike(step: Row) -> Row:
    # a generate is named by Inspect's id for it in an eval's log, and by its
    # call's `x-irid` in a record log
    return {
        name: value
        for name, value in step.items()
        if name not in _NAMED_APART
        and not (name == "step_id" and not step["stage"].startswith("tool"))
    }


@pytest.mark.parametrize("failing", [0, 1], ids=["first time", "sent again"])
def test_a_record_log_gives_the_rows_an_eval_log_does(
    tmp_path: Path, through: Callable[..., Frames], failing: int
) -> None:
    logged = tmp_path / "record_log.jsonl"
    events, samples = frames = through(failing=failing, record_log=logged)
    from_eval = _steps(frames)

    read = read_record_log(logged, proxy_url=BASE_URL)
    from_log = rows(sentinel_steps(*read))

    assert [_as_named_alike(s) for s in from_log] == [
        _as_named_alike(s) for s in from_eval
    ]
    # the same measures, and the same totals the sidecar kept for the sample
    [summed_eval] = rows(
        summarize_sentinel(sentinel_steps(events, samples), samples).events
    )
    summary = summarize_sentinel(sentinel_steps(*read), read.samples)
    [summed_log] = rows(summary.events)
    assert {k: v for k, v in summed_log.items() if k != "sentinel"} == {
        k: v for k, v in summed_eval.items() if k != "sentinel"
    }
    # and the totals the sidecar kept for the sample, the calls by `x-irid` too
    [total] = rows(summary.stats)
    [kept] = rows(summarize_sentinel(sentinel_steps(events, samples), samples).stats)
    assert {k: v for k, v in total.items() if k != "sentinel"} == {
        k: v for k, v in kept.items() if k != "sentinel"
    }


def test_a_record_log_counts_what_a_sidecar_withheld_from_its_eval(
    tmp_path: Path, through: Callable[..., Frames]
) -> None:
    logged = tmp_path / "record_log.jsonl"
    full = _steps(through())
    withheld = through(results=False, record_log=logged)

    from_log = rows(sentinel_steps(*read_record_log(logged, proxy_url=BASE_URL)))

    assert {s["coverage"] for s in _steps(withheld)} == {"withheld"}
    assert {s["coverage"] for s in from_log} == {"counted"}
    assert not any(s["trimmed"] for s in from_log)
    assert sorted(_seen(from_log)) == sorted(_seen(full))
