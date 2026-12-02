"""Reading a sentinel sidecar's record log into the table of steps, for an agent with no eval."""

import io
from pathlib import Path
from typing import Any

import pytest

from inspect_sentinel._context import Context
from inspect_sentinel._decorators import monitor
from inspect_sentinel._report import Observation
from inspect_sentinel._step import AfterGenerate
from inspect_sentinel._types import Monitor
from inspect_sentinel.analysis import (
    read_record_log,
    sentinel_steps,
    summarize_sentinel,
)
from inspect_sentinel.sidecar import Handler
from inspect_sentinel.sidecar._record_log import StdoutRecordLog
from tests.sidecar._traffic import message, reply, request, weather, weather_rule

Row = dict[str, Any]


def _rows(frame: Any) -> list[Row]:
    return frame.to_dict("records")


async def _agent_with_no_eval(out: io.StringIO) -> Handler:
    # Two calls of an agent's session, through a sidecar that writes its record
    # log: a lookup of Tokyo, which is rejected, then one the provider failed.
    handler = Handler(weather_rule("reject", "Tokyo"), record_log=StdoutRecordLog(out))
    await handler.request(request("x"))
    await handler.reply(reply(message(weather("Tokyo"))))
    await handler.request(request("y", user_text="And now?"))
    await handler.reply(reply(message(weather("Oslo")), id="y", status=529))
    return handler


@pytest.mark.anyio
async def test_an_agent_with_no_eval_gets_the_same_measures(tmp_path: Path) -> None:
    out = io.StringIO()
    handler = await _agent_with_no_eval(out)
    logged = tmp_path / "sidecar.log"
    logged.write_text(out.getvalue())

    events, samples = read_record_log(logged)
    steps = _rows(sentinel_steps(events, samples))

    assert [(s["stage"], s["action"], s["judged"], s["reason"]) for s in steps] == [
        ("tool_call", "reject", True, None),
    ]
    [step] = steps
    # no eval: named by the run, with no call id, and counted all the same
    assert (step["eval_id"], step["request_id"], step["coverage"]) == (
        None,
        None,
        "counted",
    )
    assert step["sample_id"].startswith("opening:")
    assert (step["log"], step["sentinel"]) == (
        handler.record_log_id,
        handler.sentinel_name,
    )
    assert step["timestamp"] is not None and step["completed"] is not None
    [summed] = _rows(summarize_sentinel(sentinel_steps(events, samples), samples).steps)
    assert (summed["coverage"], summed["rejected"]) == (1.0, 1.0)


@pytest.mark.anyio
async def test_a_record_log_is_read_among_other_lines_and_read_twice(
    tmp_path: Path,
) -> None:
    out = io.StringIO()
    await _agent_with_no_eval(out)
    entries = out.getvalue()
    # a record log in a folder, its lines among another program's, and a copy
    folder = tmp_path / "logs"
    folder.mkdir()
    (folder / "stdout.log").write_text(
        "INFO: Started server process\n"
        + '{"not": "an entry"}\n'
        + entries
        + "not json {\n"
    )
    (folder / "copy.log").write_text(entries)

    once = _rows(sentinel_steps(*read_record_log(tmp_path / "logs")))
    alone = tmp_path / "alone.log"
    alone.write_text(entries)

    assert once == _rows(sentinel_steps(*read_record_log(alone)))


def test_a_record_log_of_no_entries_gives_no_rows(tmp_path: Path) -> None:
    empty = tmp_path / "empty.log"
    empty.write_text("")

    frames = read_record_log([empty])

    assert _rows(sentinel_steps(*frames)) == []
    assert (
        _rows(summarize_sentinel(sentinel_steps(*frames), frames.samples).steps) == []
    )


@monitor
def scores_turns() -> Monitor:
    async def check(context: Context, step: AfterGenerate) -> Observation:
        return Observation(suspicion=0.5)

    return check


@pytest.mark.anyio
async def test_a_stage_that_wasnt_judged_is_a_row_that_counts(tmp_path: Path) -> None:
    out = io.StringIO()
    handler = Handler([scores_turns(), weather_rule()], record_log=StdoutRecordLog(out))
    await handler.request(request("x"))
    # the proxy lost the reply part way
    await handler.reply_not_judged("x", "cut_off")
    logged = tmp_path / "sidecar.log"
    logged.write_text(out.getvalue())

    events, samples = read_record_log(logged)

    [step] = _rows(sentinel_steps(events, samples))
    assert (step["stage"], step["judged"], step["reason"], step["coverage"]) == (
        "model_output",
        False,
        "cut_off",
        "counted",
    )
    [summed] = _rows(summarize_sentinel(sentinel_steps(events, samples), samples).steps)
    assert (summed["counted_steps"], summed["unjudged"], summed["coverage"]) == (
        1,
        1,
        0.0,
    )
