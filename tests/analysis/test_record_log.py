"""Reading a sentinel sidecar's record log into the table of steps, for an agent with no eval and for an eval's calls."""

import io
import json
import logging
import time
from collections.abc import Awaitable, Callable
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pytest

from inspect_sentinel import human, observe_only
from inspect_sentinel._context import Context
from inspect_sentinel._decorators import monitor
from inspect_sentinel._host import HumanAnswer, HumanQuestion
from inspect_sentinel._report import Observation
from inspect_sentinel._step import AfterGenerate, BeforeGenerate
from inspect_sentinel._types import Monitor
from inspect_sentinel.analysis import (
    RecordLogFrames,
    read_record_log,
    sentinel_steps,
    summarize_sentinel,
)
from inspect_sentinel.sidecar import Handler, _state
from inspect_sentinel.sidecar._host import SidecarHost
from inspect_sentinel.sidecar._record_log import StdoutRecordLog
from inspect_sentinel.sidecar._state import MemoryState

if TYPE_CHECKING:
    from pandas import DataFrame  # pyright: ignore[reportMissingTypeStubs]

from tests._http import Server
from tests.sidecar._traffic import (
    holding,
    inspect_headers,
    message,
    posts_to_classifier,
    reply,
    request,
    weather,
    weather_rule,
)

Row = dict[str, Any]


def _rows(frame: Any) -> list[Row]:
    return frame.to_dict("records")


def _written(handler: Handler, out: io.StringIO, path: Path) -> Path:
    # the record log so far, as the operator's log system kept it
    assert handler.flush_record_log(5)
    path.write_text(out.getvalue())
    return path


def _steps(frames: RecordLogFrames) -> list[Row]:
    return _rows(sentinel_steps(*frames))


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

    events, samples = read_record_log(_written(handler, out, tmp_path / "a.log"))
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
    summary = summarize_sentinel(sentinel_steps(events, samples), samples)
    [summed] = _rows(summary.events)
    assert (summed["coverage_rate"], summed["reject_rate"]) == (1.0, 1.0)
    # each conversation that opens its own way is a run of its own; its calls
    # carry no `x-irid`, which the totals count calls by
    [total] = _rows(summary.stats)
    assert (
        total["samples"],
        total["model_calls_all_samples"],
        total["missing_calls"],
    ) == (2, 0, 0)


def _retimed(path: Path, start: datetime) -> Path:
    # the log as if each entry were written a minute after the one before it,
    # its first, the `start` entry, at `start`
    entries = [json.loads(line) for line in path.read_text().splitlines()]
    for entry in entries:
        entry["time"] = start.timestamp() + 60 * (entry["sequence"] - 1)
    path.write_text("\n".join(json.dumps(e) for e in entries) + "\n")
    return path


_OCTOBER = datetime(2026, 10, 5, 9, 0, tzinfo=timezone.utc)
_NOVEMBER = datetime(2026, 11, 2, 9, 0, tzinfo=timezone.utc)


async def _two_calls_of_an_eval(out: io.StringIO) -> Handler:
    # two calls of one sample of an eval
    handler = await holding(
        Handler(weather_rule("reject", "Tokyo"), record_log=StdoutRecordLog(out))
    )
    for id, irid in (("x", "irid-1"), ("y", "irid-2")):
        await handler.request(replace(request(id), headers=inspect_headers(irid=irid)))
        await handler.reply(reply(message(weather("Tokyo")), id=id))
    return handler


async def _two_calls_of_a_session(out: io.StringIO) -> Handler:
    # two calls of an agent's session, which a header names, with no eval
    handler = Handler(
        weather_rule("reject", "Tokyo"),
        record_log=StdoutRecordLog(out),
        run_header="x-session-id",
    )
    for id, text in (("x", "What is the weather?"), ("y", "And now?")):
        asked = request(id, user_text=text)
        await handler.request(
            replace(asked, headers={**asked.headers, "x-session-id": "s-1"})
        )
        await handler.reply(reply(message(weather("Tokyo")), id=id))
    return handler


@pytest.mark.anyio
@pytest.mark.parametrize(
    "calls", [_two_calls_of_an_eval, _two_calls_of_a_session], ids=["eval", "no eval"]
)
async def test_a_samples_row_says_when_its_first_and_last_entries_were_written(
    calls: Callable[[io.StringIO], Awaitable[Handler]], tmp_path: Path
) -> None:
    out = io.StringIO()
    handler = await calls(out)
    logged = _retimed(_written(handler, out, tmp_path / "a.log"), _NOVEMBER)
    last = len(logged.read_text().splitlines())

    [sample] = _rows(read_record_log(logged).samples)

    # every entry but the log's `start` is about the sample's two calls
    assert (sample["first_entry_at"], sample["last_entry_at"]) == (
        _NOVEMBER + timedelta(minutes=1),
        _NOVEMBER + timedelta(minutes=last - 1),
    )


@pytest.mark.anyio
async def test_a_period_is_summed_up_by_the_samples_that_began_in_it(
    tmp_path: Path,
) -> None:
    # The same agent's runs, through a sidecar that wrote one log in October,
    # and, once it restarted, another in November. Each run is named by how
    # its conversation opens, so the two logs name their runs alike.
    october, november = io.StringIO(), io.StringIO()
    earlier = await _agent_with_no_eval(october)
    later = await _agent_with_no_eval(november)
    logs = [
        _retimed(_written(earlier, october, tmp_path / "october.log"), _OCTOBER),
        _retimed(_written(later, november, tmp_path / "november.log"), _NOVEMBER),
    ]

    # as the record log's docs sum up a period
    frames = read_record_log(logs)
    named = _rows(frames.samples)
    assert {s["sample_id"] for s in named if s["log"] == earlier.record_log_id} == {
        s["sample_id"] for s in named if s["log"] == later.record_log_id
    }
    # pandas is untyped
    table: Any = frames.samples
    chosen: Any = table[table["first_entry_at"] >= _NOVEMBER]
    keys = ["log", "eval_id", "sample_id"]
    events: DataFrame = frames.events.merge(chosen[keys], on=keys)
    samples: DataFrame = chosen
    steps = sentinel_steps(events, samples)
    summary = summarize_sentinel(steps, samples)

    # the November log's runs, and their steps alone, though October's runs
    # have the same names
    assert {s["log"] for s in _rows(samples)} == {later.record_log_id}
    assert [(s["log"], s["stage"], s["action"]) for s in _rows(steps)] == [
        (later.record_log_id, "tool_call", "reject")
    ]
    [summed] = _rows(summary.events)
    assert summed["steps"] == 1
    [total] = _rows(summary.stats)
    assert total["samples"] == 2


@pytest.mark.anyio
async def test_a_steps_last_stage_entry_says_what_it_came_to(tmp_path: Path) -> None:
    out = io.StringIO()
    handler = Handler(weather_rule("reject", "Tokyo"), record_log=StdoutRecordLog(out))
    await handler.request(request("x"))
    await handler.reply(reply(message(weather("Tokyo"))))
    logged = _written(handler, out, tmp_path / "a.log")
    entries = [json.loads(line) for line in logged.read_text().splitlines()]
    [judged] = [e for e in entries if e["type"] == "stage"]
    # the step's root decided, and the step then ended as one not judged
    later = judged | {
        "sequence": len(entries) + 1,
        "judged": False,
        "reason": "sample_ended",
    }
    del later["action"]
    logged.write_text("\n".join(json.dumps(e) for e in [*entries, later]) + "\n")

    steps = _steps(read_record_log(logged))

    # one row, not judged, without the decision that took no effect
    assert [(s["stage"], s["action"], s["judged"], s["reason"]) for s in steps] == [
        ("tool_call", None, False, "sample_ended")
    ]


@pytest.mark.anyio
async def test_a_record_log_is_read_among_other_lines_and_other_logs(
    tmp_path: Path, caplog: Any
) -> None:
    out, other = io.StringIO(), io.StringIO()
    first = await _agent_with_no_eval(out)
    second = await _agent_with_no_eval(other)
    assert first.flush_record_log(5) and second.flush_record_log(5)
    lines, others = out.getvalue().splitlines(), other.getvalue().splitlines()
    alone = tmp_path / "alone"
    alone.mkdir()
    (alone / "first.log").write_text(out.getvalue())
    (alone / "second.log").write_text(other.getvalue())
    # the two logs interleaved on one stream with another program's lines, an
    # entry read twice, one this reader doesn't read, one that is broken, one
    # whose time isn't in UTC, one cut short, and a line nested deeper than a
    # JSON decoder goes
    mixed = [
        "INFO: Started server process",
        '{"not": "an entry"}',
        lines[0],
        others[0],
        json.dumps({**json.loads(lines[1]), "version": 2}),
        json.dumps(
            {k: v for k, v in json.loads(others[0]).items() if k != "step_id"}
            | {"type": "review", "sequence": 999}
        ),
        json.dumps({**json.loads(lines[1]), "time": "2026-12-15T23:32:18+00:60"}),
        *lines[1:],
        lines[0],
        *others[1:],
        "not json {",
        lines[-1][: len(lines[-1]) // 2],
        '{"a":' * 100_000,
    ]
    together = tmp_path / "together.log"
    together.write_text("\n".join(mixed) + "\n")

    with caplog.at_level(logging.WARNING):
        read = _steps(read_record_log(together))

    assert read == _steps(read_record_log(alone))
    assert {s["log"] for s in read} == {first.record_log_id, second.record_log_id}
    # the four that name a record log and can't be read are said to be
    [warned] = [r.getMessage() for r in caplog.records]
    assert "4 lines of" in warned


@pytest.mark.anyio
async def test_a_log_with_times_in_seconds_reads_as_the_same(
    tmp_path: Path,
) -> None:
    out = io.StringIO()
    handler = await _agent_with_no_eval(out)
    assert handler.flush_record_log(5)
    written = tmp_path / "written.log"
    written.write_text(out.getvalue())

    def in_seconds(entry: dict[str, Any]) -> dict[str, Any]:
        # as the log once wrote it: each time in seconds since the epoch
        return {
            name: datetime.fromisoformat(value).timestamp()
            if name
            in ("time", "timestamp", "completed", "asked", "answered", "resolved")
            and isinstance(value, str)
            else value
            for name, value in entry.items()
        }

    old = tmp_path / "old.log"
    old.write_text(
        "".join(
            json.dumps(in_seconds(json.loads(line))) + "\n"
            for line in out.getvalue().splitlines()
        )
    )

    assert _steps(read_record_log(old)) == _steps(read_record_log(written))


@pytest.mark.anyio
async def test_a_log_naming_the_sample_key_run_reads_as_the_same(
    tmp_path: Path,
) -> None:
    out = io.StringIO()
    handler = await _agent_with_no_eval(out)
    written = _written(handler, out, tmp_path / "written.log")
    # as the server wrote it before the field was named `sample_key`
    old = tmp_path / "old.log"
    old.write_text(
        "".join(
            json.dumps(
                {
                    "run" if name == "sample_key" else name: value
                    for name, value in json.loads(line).items()
                }
            )
            + "\n"
            for line in written.read_text().splitlines()
        )
    )
    assert '"run": "opening:' in old.read_text()

    new, before = read_record_log(written), read_record_log(old)

    assert _steps(before) == _steps(new)
    assert _rows(before.samples) == _rows(new.samples)


def test_a_record_log_of_no_entries_gives_no_rows(tmp_path: Path) -> None:
    empty = tmp_path / "empty.log"
    empty.write_text("")

    frames = read_record_log([empty])

    assert _steps(frames) == []
    assert (
        _rows(summarize_sentinel(sentinel_steps(*frames), frames.samples).events) == []
    )


@monitor
def scores_turns() -> Monitor:
    async def check(context: Context, step: AfterGenerate) -> Observation:
        return Observation(suspicion=0.5)

    return check


@monitor
def scores_requests() -> Monitor:
    async def check(context: Context, step: BeforeGenerate) -> Observation:
        return Observation(suspicion=0.0)

    return check


@pytest.mark.anyio
async def test_a_stage_that_wasnt_judged_is_a_row_that_counts(tmp_path: Path) -> None:
    out = io.StringIO()
    handler = Handler([scores_turns(), weather_rule()], record_log=StdoutRecordLog(out))
    await handler.request(request("x"))
    # the proxy lost the reply part way
    await handler.reply_not_judged("x", "cut_off")

    events, samples = read_record_log(_written(handler, out, tmp_path / "a.log"))

    [step] = _rows(sentinel_steps(events, samples))
    assert (step["stage"], step["judged"], step["reason"], step["coverage"]) == (
        "model_output",
        False,
        "cut_off",
        "counted",
    )
    [summed] = _rows(
        summarize_sentinel(sentinel_steps(events, samples), samples).events
    )
    assert (summed["counted_steps"], summed["unjudged"], summed["coverage_rate"]) == (
        1,
        1,
        0.0,
    )


@pytest.mark.anyio
async def test_an_abstained_record_is_no_report_and_no_error(
    tmp_path: Path, http_server: Server
) -> None:
    # a monitor that sends each request to an endpoint and reports nothing
    out = io.StringIO()
    host = SidecarHost(endpoints={"classifier": http_server.url})
    handler = Handler(
        observe_only(posts_to_classifier()), host=host, record_log=StdoutRecordLog(out)
    )
    try:
        await handler.request(request("x"))
        await handler.reply(reply(message(weather("Tokyo"))))
    finally:
        await host.aclose()

    events, samples = read_record_log(_written(handler, out, tmp_path / "a.log"))

    [step] = _rows(sentinel_steps(events, samples))
    assert (step["stage"], step["judged"], step["action"]) == (
        "model_input",
        True,
        None,
    )
    assert [(r["kind"], r["status"], r["suspicion"]) for r in step["reports"]] == [
        ("observation", "abstained", None)
    ]
    [summed] = _rows(
        summarize_sentinel(sentinel_steps(events, samples), samples).events
    )
    assert (
        summed["counted_steps"],
        summed["unjudged"],
        summed["coverage_rate"],
        summed["monitor_working_time_median"],
    ) == (1, 0, 1.0, None)


@pytest.mark.anyio
async def test_a_call_sent_again_has_the_steps_of_the_try_reported(
    tmp_path: Path,
) -> None:
    out = io.StringIO()
    handler = await holding(Handler(weather_rule(), record_log=StdoutRecordLog(out)))
    asked = replace(request("x"), headers=inspect_headers(irid="irid-1"))
    # the provider's SDK sends the request again under its `x-irid`, and the
    # model calls another tool this time
    await handler.request(asked)
    await handler.reply(reply(message(weather("Oslo", "toolu_first"))))
    await handler.request(replace(asked, id="x2"))
    await handler.reply(reply(message(weather("Lima", "toolu_second")), id="x2"))

    frames = read_record_log(_written(handler, out, tmp_path / "a.log"))

    # as `request_result` reports the call: its latest try
    assert [(s["stage"], s["step_id"]) for s in _steps(frames)] == [
        ("tool_call", "toolu_second")
    ]
    [total] = _rows(summarize_sentinel(sentinel_steps(*frames), frames.samples).stats)
    assert total["steps"] == {"tool_call": {"total": 1, "judged": 1, "unjudged": {}}}
    # one call, by its `x-irid`, with a row
    assert (total["model_calls_all_samples"], total["missing_calls"]) == (1, 0)


async def _evals_call(out: io.StringIO) -> Handler:
    handler = await holding(
        Handler(
            [scores_requests(), scores_turns(), weather_rule()],
            record_log=StdoutRecordLog(out),
        )
    )
    await handler.request(replace(request("x"), headers=inspect_headers(irid="irid-1")))
    await handler.reply(reply(message(weather("Oslo"))))
    return handler


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("lost", "missing", "unfinished"),
    [
        # the log ends before the call's last entry, which says how it ended
        (-1, 0, 1),
        # an entry in the middle is lost
        (1, 1, 0),
    ],
    ids=["its end lost", "an entry lost"],
)
async def test_a_record_log_with_entries_missing_isnt_counted_as_complete(
    tmp_path: Path, lost: int, missing: int, unfinished: int
) -> None:
    out = io.StringIO()
    handler = await _evals_call(out)
    lines = _written(handler, out, tmp_path / "whole.log").read_text().splitlines()
    partial = tmp_path / "partial.log"
    kept = [line for at, line in enumerate(lines) if at != lost % len(lines)]
    partial.write_text("\n".join(kept) + "\n")

    whole = read_record_log(tmp_path / "whole.log")
    read = read_record_log(partial)

    assert {s["coverage"] for s in _steps(whole)} == {"counted"}
    assert {s["coverage"] for s in _steps(read)} == {"unknown"}
    [sample] = _rows(read.samples)
    assert (sample["missing_entries"], sample["unfinished_calls"]) == (
        missing,
        unfinished,
    )
    summary = summarize_sentinel(sentinel_steps(*read), read.samples)
    [summed] = _rows(summary.events)
    assert (summed["coverage_rate"], summed["unknown_steps"]) == (None, summed["steps"])
    [total] = _rows(summary.stats)
    assert (total["samples"], total["incomplete_samples"]) == (0, 1)


async def _two_sessions(out: io.StringIO, *, at_once: bool = False) -> Handler:
    # A call of each of two sessions of an agent with no eval, which judges
    # requests as well as replies. One after the other, each session's
    # entries follow the other's; `at_once`, both requests are judged before
    # either reply, so their entries interleave.
    handler = Handler(
        [scores_requests(), weather_rule("reject", "Tokyo")],
        record_log=StdoutRecordLog(out),
        run_header="x-session-id",
    )
    sessions = (("x", "s-1"), ("y", "s-2"))

    async def asks(id: str, session: str) -> None:
        asked = request(id)
        await handler.request(
            replace(asked, headers={**asked.headers, "x-session-id": session})
        )

    async def answered(id: str) -> None:
        await handler.reply(reply(message(weather("Tokyo")), id=id))

    if at_once:
        for id, session in sessions:
            await asks(id, session)
        for id, _ in sessions:
            await answered(id)
    else:
        for id, session in sessions:
            await asks(id, session)
            await answered(id)
    return handler


def _by_session(frames: RecordLogFrames) -> dict[str, tuple[int, int, bool, bool]]:
    # each session's lost entries, its unfinished calls, whether its stats are
    # complete, and whether its entries began before the log was read
    return {
        sample["sample_id"].removeprefix("header:"): (
            sample["missing_entries"],
            sample["unfinished_calls"],
            all(s["complete"] for s in json.loads(sample["sentinel_stats"]).values()),
            sample["began_before_read"],
        )
        for sample in _rows(frames.samples)
    }


def _without(lines: list[str], lost: list[str], path: Path) -> Path:
    # the log as if some of its entries had been lost
    path.write_text("\n".join(line for line in lines if line not in lost) + "\n")
    return path


_WHOLE = (0, 0, True, False)


@pytest.mark.anyio
@pytest.mark.parametrize("session", ["s-1", "s-2"])
@pytest.mark.parametrize(
    ("at", "owner"),
    [
        (0, (1, 0, False, False)),
        (2, (1, 0, False, False)),
        # a call's `end`, which says how it ended
        (-1, (0, 1, False, False)),
    ],
    ids=["first", "middle", "last"],
)
async def test_an_entry_missing_marks_only_its_own_sample(
    tmp_path: Path, session: str, at: int, owner: tuple[int, int, bool, bool]
) -> None:
    # two sessions whose entries interleave, as an eval's samples do when it
    # runs several at once
    out = io.StringIO()
    handler = await _two_sessions(out, at_once=True)
    lines = _written(handler, out, tmp_path / "whole.log").read_text().splitlines()
    keys = [json.loads(line).get("sample_key") for line in lines]
    assert keys.index("header:s-2") < len(keys) - 1 - keys[::-1].index("header:s-1")
    own = [
        line
        for line, key in zip(lines, keys, strict=True)
        if key == f"header:{session}"
    ]

    whole = read_record_log(tmp_path / "whole.log")
    read = read_record_log(_without(lines, [own[at]], tmp_path / "partial.log"))

    assert _by_session(whole) == {"s-1": _WHOLE, "s-2": _WHOLE}
    assert _by_session(read) == {
        name: owner if name == session else _WHOLE for name in ("s-1", "s-2")
    }


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("lost", "sessions", "unplaced"),
    [
        # the first session's last call, lost whole: no sample's numbers
        # place it, so it marks none, and the log says so
        ("y", {"s-1": _WHOLE, "s-2": _WHOLE}, 3),
        # an entry of the second session's, which its numbers place
        ("z", {"s-1": _WHOLE, "s-2": (1, 0, False, False)}, 0),
    ],
    ids=["a sample's last call", "inside a sample"],
)
async def test_entries_lost_that_no_sample_places_are_counted_for_the_log(
    tmp_path: Path,
    caplog: Any,
    lost: str,
    sessions: dict[str, tuple[int, int, bool, bool]],
    unplaced: int,
) -> None:
    out = io.StringIO()
    handler = Handler(
        weather_rule("reject", "Tokyo"),
        record_log=StdoutRecordLog(out),
        run_header="x-session-id",
    )
    for id, session in (("x", "s-1"), ("y", "s-1"), ("z", "s-2")):
        asked = request(id)
        await handler.request(
            replace(asked, headers={**asked.headers, "x-session-id": session})
        )
        await handler.reply(reply(message(weather("Tokyo")), id=id))
    lines = _written(handler, out, tmp_path / "whole.log").read_text().splitlines()
    of = [line for line in lines if json.loads(line).get("exchange") == lost]
    gone = of if lost == "y" else of[:1]

    with caplog.at_level(logging.WARNING):
        read = read_record_log(_without(lines, gone, tmp_path / "read.log"))

    assert _by_session(read) == sessions
    assert {s["log_unplaced_entries"] for s in _rows(read.samples)} == {unplaced}
    warned = [r.getMessage() for r in caplog.records]
    assert [f"{unplaced} entries of the record log" in w for w in warned] == (
        [True] if unplaced else []
    )


class _Clock:
    # the sidecar state's clock, which says when a run expires
    def __init__(self) -> None:
        self.now = 0.0

    def monotonic(self) -> float:
        return self.now

    def time(self) -> float:
        return time.time()


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("lost", "missing"),
    [([], 0), ([0], 1), ([0, 1, 2], 3)],
    ids=["whole", "its first entry since lost", "its first call since lost"],
)
async def test_a_sample_counted_again_once_its_count_expired_is_read_whole(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, lost: list[int], missing: int
) -> None:
    # A session no entry was about for longer than a run is kept, which a
    # request then names again: the sidecar has dropped its count, and counts
    # it afresh, from 1, under the log's number for the entry it began at.
    # A count's first entries lost show, though the numbers after them are
    # greater than the old count's last.
    clock = _Clock()
    monkeypatch.setattr(_state, "time", clock)
    out = io.StringIO()
    handler = Handler(
        weather_rule("reject", "Tokyo"),
        record_log=StdoutRecordLog(out),
        run_header="x-session-id",
        state=MemoryState(expiry=100),
    )
    for id, at in (("x", 0.0), ("y", 200.0), ("z", 200.0)):
        clock.now = at
        asked = request(id)
        await handler.request(
            replace(asked, headers={**asked.headers, "x-session-id": "s-1"})
        )
        await handler.reply(reply(message(weather("Tokyo")), id=id))
    lines = _written(handler, out, tmp_path / "whole.log").read_text().splitlines()
    entries = [json.loads(line) for line in lines[1:]]
    assert [(e["sample_sequence"], e["sample_began"]) for e in entries] == [
        *((n, 2) for n in (1, 2, 3)),
        *((n, 5) for n in (1, 2, 3, 4, 5, 6)),
    ]
    again = lines[4:]

    read = read_record_log(
        _without(lines, [again[at] for at in lost], tmp_path / "read.log")
    )

    assert _by_session(read) == {"s-1": (missing, 0, missing == 0, False)}


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("cut", "lost", "read_from", "sessions"),
    [
        # the log's `start` alone isn't read
        (1, None, 2, {"s-1": _WHOLE, "s-2": _WHOLE}),
        # nor the first session's first entry, which wasn't lost
        (2, None, 3, {"s-1": (0, 0, True, True), "s-2": _WHOLE}),
        # and the second session's first entry, after the log was read from,
        # was lost
        (2, 7, 3, {"s-1": (0, 0, True, True), "s-2": (1, 0, False, False)}),
        # nor any of the first session's
        (7, None, 8, {"s-2": _WHOLE}),
    ],
    ids=["after the start", "inside a session", "and one lost", "after a session"],
)
async def test_a_record_log_read_from_partway_through_says_what_began_before(
    tmp_path: Path,
    cut: int,
    lost: int | None,
    read_from: int,
    sessions: dict[str, tuple[int, int, bool, bool]],
) -> None:
    # as a log system keeps a long-running sidecar's recent output alone
    out = io.StringIO()
    handler = await _two_sessions(out)
    lines = _written(handler, out, tmp_path / "whole.log").read_text().splitlines()
    gone = [] if lost is None else [lines[lost]]

    read = read_record_log(_without(lines[cut:], gone, tmp_path / "recent.log"))

    assert _by_session(read) == sessions
    assert {s["log_read_from"] for s in _rows(read.samples)} == {read_from}
    [total] = _rows(summarize_sentinel(sentinel_steps(*read), read.samples).stats)
    assert total["incomplete_samples"] == sum(not s[2] for s in sessions.values())


@pytest.mark.anyio
async def test_a_call_its_provider_failed_keeps_the_steps_it_judged(
    tmp_path: Path,
) -> None:
    # An eval's log has no row for a step judged on a call that then failed,
    # as Inspect logs only a judgment's records. The record log keeps it.
    out = io.StringIO()
    handler = await holding(
        Handler(
            [scores_requests(), scores_turns(), weather_rule()],
            record_log=StdoutRecordLog(out),
        )
    )
    await handler.request(replace(request("x"), headers=inspect_headers(irid="irid-1")))
    await handler.reply(reply(b'{"type":"error"}', status=529))

    frames = read_record_log(_written(handler, out, tmp_path / "a.log"))

    assert [(s["stage"], s["judged"], s["reason"]) for s in _steps(frames)] == [
        ("model_input", True, None),
        ("model_output", False, "provider_error"),
    ]


async def approves(question: HumanQuestion) -> HumanAnswer:
    """A team's review channel, whose person approves every call."""
    return HumanAnswer(decision="approve", reason="Fine by me.")


@pytest.mark.anyio
async def test_a_question_asked_through_a_channel_is_counted(tmp_path: Path) -> None:
    out = io.StringIO()
    handler = Handler(
        human(stages=["tool_call"], channel=approves), record_log=StdoutRecordLog(out)
    )
    await handler.request(request("x"))
    await handler.reply(reply(message(weather("Oslo"))))

    frames = read_record_log(_written(handler, out, tmp_path / "a.log"))

    [step] = _steps(frames)
    [question] = step["human_reviews"]
    assert (question["decision"], question["resolution"]) == ("approve", "answered")
    [total] = _rows(summarize_sentinel(sentinel_steps(*frames), frames.samples).stats)
    assert total["human_reviews"]["total"] == total["human_reviews"]["answered"] == 1


@pytest.mark.anyio
async def test_entries_with_fields_that_cant_be_read_are_passed_over(
    tmp_path: Path, caplog: Any
) -> None:
    out = io.StringIO()
    handler = await _evals_call(out)
    whole = _written(handler, out, tmp_path / "whole.log")
    lines = whole.read_text().splitlines()
    # the log's start, whose number is the first
    first = json.loads(lines[0])
    end = next(json.loads(line) for line in lines if json.loads(line)["type"] == "end")
    stage = next(
        json.loads(line) for line in lines if json.loads(line)["type"] == "stage"
    )
    record = next(
        json.loads(line) for line in lines if json.loads(line)["type"] == "record"
    )
    # each takes the number of a real entry that comes after it
    broken: list[dict[str, Any]] = [
        # a run no eval names, by a key that can't be one
        {k: v for k, v in end.items() if not k.startswith(("eval", "request", "try"))}
        | {"sample_key": [], "sample_uuid": None, "sequence": first["sequence"]},
        {**stage, "action": ["proceed"], "sequence": stage["sequence"]},
        {**record, "timestamp": 1e20, "sequence": record["sequence"]},
        {**record, "suspicion": "high", "sequence": record["sequence"]},
        # a try of no call's, by a number that can't be one
        {k: v for k, v in end.items() if not k.startswith(("eval", "request"))}
        | {"try_id": [], "sample_key": "opening:x", "sequence": first["sequence"]},
        # a time too large to be a number of seconds
        {**record, "completed": 10**400, "sequence": record["sequence"]},
        # a version that isn't one
        {**stage, "version": True, "sequence": stage["sequence"]},
        # a record of no eval's, whose call can't be one
        {k: v for k, v in record.items() if not k.startswith(("eval", "try"))}
        | {"request_id": [], "sample_key": "opening:x", "sequence": record["sequence"]},
        # a question whose try's number isn't one, which would make its try
        # the one a person was asked about
        {
            **stage,
            "type": "review",
            "id": "q",
            "try_number": "oops",
            "sequence": stage["sequence"],
        },
        # a start that names no sentinel
        {**first, "sentinel": None},
        # an entry about a sample with no number among the sample's own
        {**stage, "sample_sequence": 0, "sequence": stage["sequence"]},
        # one whose number comes sooner after its count began than it can
        {
            **stage,
            "sample_sequence": stage["sample_sequence"] + stage["sequence"],
            "sequence": stage["sequence"],
        },
        # one about no sample, with a number in one and not where it began
        {
            k: v
            for k, v in end.items()
            if not k.startswith(("eval", "request", "try", "sample_"))
        }
        | {"sample_key": None, "sample_sequence": 1, "sequence": end["sequence"]},
    ]
    mixed = tmp_path / "mixed.log"
    mixed.write_text("\n".join([*map(json.dumps, broken), *lines]) + "\n")

    with caplog.at_level(logging.WARNING):
        read = read_record_log(mixed)

    assert _steps(read) == _steps(read_record_log(whole))
    [warned] = [r.getMessage() for r in caplog.records]
    assert "13 lines of" in warned
