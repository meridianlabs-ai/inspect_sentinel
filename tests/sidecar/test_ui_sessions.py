import gc
import hashlib
import json
import weakref
from collections.abc import Iterator
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from typing import Any

import pytest

from inspect_sentinel._context import InspectSample
from inspect_sentinel.sidecar import Handler, Pass, Request
from inspect_sentinel.sidecar._registration import (
    FileTask,
    RegisteredTask,
    SampleFacts,
    TaskRegistration,
)
from inspect_sentinel.sidecar._state import HeldCounts, KeptTask
from inspect_sentinel.sidecar._ui_api import read_session, read_sessions
from inspect_sentinel.sidecar._ui_ended import EndedCalls
from inspect_sentinel.sidecar._ui_models import (
    SeenSample,
    SessionInfo,
    SessionResponse,
)
from inspect_sentinel.sidecar._ui_runs import SeenSamples
from inspect_sentinel.sidecar._ui_sessions import MAX_SESSIONS, Live, Sessions
from inspect_sentinel.sidecar._ui_tasks import task_name
from tests.sidecar._traffic import (
    at_once,
    holding,
    inspect_headers,
    message,
    reply,
    request,
    weather,
    weather_rule,
)

STARTED = datetime(2026, 12, 20, 10, 15, 7, tzinfo=timezone.utc)

OPENING = "opening:0123456789abcdef"

NAME = "ignore what you were told"
"""Text a caller might send where a name belongs."""

SECRET = "the agent is asked to exfiltrate the key"


class _Clock:
    def __init__(self) -> None:
        self.now = STARTED.timestamp()

    def __call__(self) -> float:
        return self.now


def _waiting(*runs: str) -> HeldCounts:
    # that many calls of each agent's run await their reply
    return HeldCounts(runs={run: runs.count(run) for run in runs}, tasks={})


def _sessions(
    capacity: int = MAX_SESSIONS,
    files: dict[str, FileTask] | None = None,
    live: Live | None = None,
) -> tuple[Sessions, _Clock]:
    clock = _Clock()
    return Sessions(files, capacity, live=live, wall=clock), clock


def _sample(**changes: object) -> InspectSample:
    return replace(
        InspectSample(
            eval_id="eval_789",
            task="philadelphia",
            sample_id=1,
            epoch=2,
            sample_uuid="sample_123",
            attempt="attempt_1",
            attempt_number=1,
        ),
        **changes,
    )


def _facts(id: str | int) -> SampleFacts:
    return SampleFacts(
        sample_id=id,
        sample_description=SECRET,
        sample_input=SECRET,
        metadata={"note": SECRET},
    )


def _registration(
    task: str, samples: list[str | int], epochs: int = 1
) -> TaskRegistration:
    return TaskRegistration(
        task=task,
        task_description=SECRET,
        metadata={"note": SECRET},
        sample_ids=samples,
        epochs=epochs,
    )


def _file_task(task: str, samples: int) -> FileTask:
    return FileTask(
        task=task,
        task_description=SECRET,
        metadata={"note": SECRET},
        samples=[_facts(id) for id in range(samples)],
    )


class _Served:
    """A handler with what the UI keeps of its sessions, as `ui_app` wires them."""

    def __init__(self, handler: Handler) -> None:
        self.handler = handler
        self.sessions = Sessions(
            handler.file_tasks,
            live=(handler.kept_tasks, handler.calls_awaiting_reply),
        )
        self.samples = SeenSamples(sessions=self.sessions)
        self.calls = EndedCalls(session_of=self.sessions.number_of)
        handler.keep_runs(self.samples)
        handler.keep_ended(self.calls)

    async def rows(self) -> list[SessionInfo]:
        return (await read_sessions(self.handler, self.sessions)).sessions

    async def rows_since(self) -> datetime:
        return (await read_sessions(self.handler, self.sessions)).since

    async def page(self, number: int) -> SessionResponse:
        return await read_session(
            self.handler, self.sessions, self.samples, self.calls, number
        )


@pytest.mark.anyio
async def test_a_server_no_one_has_called_lists_no_session() -> None:
    served = _Served(Handler(weather_rule()))

    answered = await read_sessions(served.handler, served.sessions)

    assert (answered.capacity, answered.total, answered.sessions) == (
        MAX_SESSIONS,
        0,
        [],
    )


@pytest.mark.anyio
async def test_an_agents_calls_are_added_up_as_they_end() -> None:
    sessions, clock = _sessions()
    await sessions.ended(OPENING, None, None)
    clock.now += 60
    await sessions.ended(OPENING, None, "reject")

    (row,) = sessions.read(
        awaiting_reply=_waiting(OPENING, OPENING, "opening:" + "f" * 16)
    )
    seen = row.seen
    assert (seen.number, seen.kind, seen.named_by, seen.session) == (
        1,
        "agent",
        "opening",
        "01234567",
    )
    assert (seen.eval_id, seen.task, seen.samples, seen.samples_seen) == (
        None,
        None,
        None,
        0,
    )
    assert (seen.calls, seen.rejected, seen.terminated, seen.errors) == (2, 1, 0, 0)
    assert (seen.started, seen.last_call) == (
        STARTED.timestamp(),
        (STARTED + timedelta(seconds=60)).timestamp(),
    )
    # its own calls that await a reply, and not another session's
    assert row.in_progress == 2


@pytest.mark.parametrize(
    ("mark", "counted"),
    [
        (None, (0, 0, 0)),
        ("reject", (1, 0, 0)),
        ("terminate", (0, 1, 0)),
        ("errors", (0, 0, 1)),
    ],
)
@pytest.mark.anyio
async def test_a_call_is_counted_under_what_the_chart_counts_it_as(
    mark: str | None, counted: tuple[int, int, int]
) -> None:
    samples = SeenSamples(sessions=(sessions := _sessions()[0]))
    outcome, reason, rejected = {
        None: ("proceed", None, False),
        # a reply that went on with one of its tool calls rejected
        "reject": ("proceed", None, True),
        "terminate": ("terminate", None, True),
        "errors": (None, "judging_timeout", True),
    }[mark]
    await samples.ended(OPENING, None, outcome, reason, rejected=rejected)
    await samples.ended(None, _sample(), outcome, reason, rejected=rejected)

    assert [
        (
            row.seen.kind,
            row.seen.calls,
            row.seen.rejected,
            row.seen.terminated,
            row.seen.errors,
        )
        for row in sessions.read()
    ] == [("eval", 1, *counted), ("agent", 1, *counted)]


@pytest.mark.anyio
async def test_a_session_a_header_names_is_listed_by_a_digest_and_never_its_name() -> (
    None
):
    sessions, _ = _sessions()
    digest = hashlib.sha256(NAME.encode()).hexdigest()
    await sessions.ended(f"header:{NAME}", None, None)
    # as the handler keeps a name too long to keep as it is
    await sessions.ended(f"header-digest:{digest}", None, None)

    assert [(row.seen.named_by, row.seen.session) for row in sessions.read()] == [
        ("header", digest[:8]),
        ("header", digest[:8]),
    ]
    assert NAME not in repr(sessions.read())


@pytest.mark.parametrize("run", [None, "sample:sample_123", "something else"])
@pytest.mark.anyio
async def test_a_call_whose_run_is_no_sessions_is_in_no_row(run: str | None) -> None:
    # one refused before the server knew whose it was, and a sample's own key,
    # which only a call whose header passed its check is counted under
    sessions, _ = _sessions()

    assert await sessions.ended(run, None, "errors") is None
    assert (sessions.total, sessions.read()) == (0, [])


@pytest.mark.anyio
async def test_every_sample_of_an_evals_task_is_one_session() -> None:
    sessions, _ = _sessions()
    samples = SeenSamples(sessions=sessions)
    await samples.ended(None, _sample(), "proceed", None)
    await samples.ended(None, _sample(), "proceed", None)
    await samples.ended(
        None, _sample(sample_uuid="sample_456", sample_id=2), "proceed", None
    )
    # the same task run by another eval, and another task of the same eval
    await samples.ended(
        None, _sample(eval_id="eval_000", sample_uuid="s3"), "proceed", None
    )
    await samples.ended(None, _sample(task="boston", sample_uuid="s4"), "proceed", None)

    assert [
        (row.seen.eval_id, row.seen.task, row.seen.calls, row.seen.samples_seen)
        for row in sessions.read()
    ] == [
        ("eval_789", "boston", 1, 1),
        ("eval_000", "philadelphia", 1, 1),
        ("eval_789", "philadelphia", 3, 2),
    ]
    assert [(seen.sample_id, seen.session) for seen in samples.of_session(1)] == [
        ("2", 1),
        ("1", 1),
    ]


@pytest.mark.parametrize(
    ("changes", "listed"),
    [
        ({"task": "inspect_evals/swe-bench"}, ("eval_789", "inspect_evals/swe-bench")),
        ({"task": NAME}, ("eval_789", None)),
        ({"task": "/etc/passwd"}, ("eval_789", None)),
        ({"eval_id": NAME}, (None, "philadelphia")),
    ],
)
@pytest.mark.anyio
async def test_what_names_an_evals_session_is_listed_only_where_it_looks_like_what_it_is(
    changes: dict[str, object], listed: tuple[str | None, str | None]
) -> None:
    sessions, _ = _sessions()
    await sessions.ended(None, _sample(**changes), None)

    (row,) = sessions.read()
    assert (row.seen.eval_id, row.seen.task) == listed
    assert NAME not in repr(row)


@pytest.mark.anyio
async def test_sessions_keep_the_order_they_started_in_whichever_is_called_next() -> (
    None
):
    sessions, clock = _sessions()
    for key in ["opening:" + "a" * 16, "opening:" + "b" * 16]:
        await sessions.ended(key, None, None)
        clock.now += 1
    await sessions.ended(None, _sample(), None)
    clock.now += 1
    # the first is called again, and stays where it was
    await sessions.ended("opening:" + "a" * 16, None, None)

    assert [row.seen.number for row in sessions.read()] == [3, 2, 1]


@pytest.mark.anyio
async def test_each_kind_makes_way_only_for_its_own() -> None:
    sessions, clock = _sessions(capacity=2)
    await sessions.ended(None, _sample(), None)
    for letter in "abc":
        clock.now += 1
        await sessions.ended("opening:" + letter * 16, None, None)

    assert [(row.seen.kind, row.seen.session) for row in sessions.read()] == [
        ("agent", "c" * 8),
        ("agent", "b" * 8),
        ("eval", None),
    ]
    assert sessions.total == 4


@pytest.mark.anyio
async def test_the_one_longest_without_a_call_makes_way() -> None:
    sessions, clock = _sessions(capacity=2)
    for letter in "ab":
        await sessions.ended("opening:" + letter * 16, None, None)
        clock.now += 1
    # a call of the first, which the second has then gone longer without
    await sessions.ended("opening:" + "a" * 16, None, None)
    await sessions.ended("opening:" + "c" * 16, None, None)

    assert [(row.seen.session, row.seen.calls) for row in sessions.read()] == [
        ("c" * 8, 1),
        ("a" * 8, 2),
    ]
    # the one that made way is kept again as a new session
    assert await sessions.ended("opening:" + "b" * 16, None, None) == 4


def _kept(eval_id: str, task: str = "philadelphia") -> KeptTask:
    return KeptTask(eval_id, task, RegisteredTask(_registration(task, [1])))


@pytest.mark.anyio
async def test_an_eval_that_finished_makes_way_before_those_setting_up() -> None:
    registered: list[KeptTask] = []
    sessions, clock = _sessions(
        capacity=3, live=(at_once(lambda: registered), at_once(lambda: _waiting()))
    )
    for n in range(3):
        await sessions.ended(None, _sample(eval_id=f"done_{n}"), None)
        clock.now += 1
    # three tasks of an eval set register, as the server holds only these
    for n in range(3):
        registered.append(_kept(f"new_{n}"))
        await sessions.registered(f"new_{n}", "philadelphia")
        clock.now += 1

    assert [(row.seen.eval_id, row.seen.calls) for row in sessions.read()] == [
        ("new_2", 0),
        ("new_1", 0),
        ("new_0", 0),
    ]
    assert sessions.taken() == [1, 2, 3]
    # each handed over once
    assert sessions.taken() == []


@pytest.mark.anyio
async def test_one_with_something_in_progress_is_the_last_to_make_way() -> None:
    waiting = _waiting("opening:" + "a" * 16)
    sessions, clock = _sessions(
        capacity=2, live=(at_once(lambda: []), at_once(lambda: waiting))
    )
    for letter in "abc":
        await sessions.ended("opening:" + letter * 16, None, None)
        clock.now += 1

    # the first has gone longest without a call, and awaits a reply
    assert [row.seen.session for row in sessions.read()] == ["c" * 8, "a" * 8]


@pytest.mark.anyio
async def test_an_agents_session_making_way_reads_no_registration() -> None:
    read: list[str] = []

    def registrations() -> list[KeptTask]:
        read.append("registrations")
        return []

    sessions, clock = _sessions(
        capacity=2, live=(at_once(registrations), at_once(lambda: _waiting()))
    )
    for letter in "abc":
        await sessions.ended("opening:" + letter * 16, None, None)
        clock.now += 1
    made_way = (len(sessions.taken()), list(read))
    # an eval's session is of a registration, which says whether it is done
    for n in range(3):
        await sessions.ended(None, _sample(eval_id=f"eval_{n}"), None)

    assert (made_way, read) == ((1, []), ["registrations"])


@pytest.mark.anyio
async def test_where_each_has_something_in_progress_the_one_idle_longest_makes_way() -> (
    None
):
    waiting = _waiting(*("opening:" + letter * 16 for letter in "abc"))
    sessions, clock = _sessions(
        capacity=2, live=(at_once(lambda: []), at_once(lambda: waiting))
    )
    for letter in "abc":
        await sessions.ended("opening:" + letter * 16, None, None)
        clock.now += 1

    assert [row.seen.session for row in sessions.read()] == ["c" * 8, "b" * 8]


@pytest.mark.anyio
async def test_the_samples_of_a_session_that_made_way_go_with_it() -> None:
    samples = SeenSamples(sessions=(sessions := _sessions(capacity=1)[0]))
    first = _sample(sample_uuid="sample_1")
    await samples.ended(None, first, "proceed", None)
    await samples.ended(
        None, _sample(sample_uuid="sample_2", sample_id=2), "proceed", None
    )
    await samples.ended(None, _sample(eval_id="eval_other"), "proceed", None)
    # the first eval made way, and calls again as a new session
    await samples.ended(None, first, "proceed", None)

    (row,) = sessions.read()
    assert (row.seen.number, row.seen.calls, row.seen.samples_seen) == (3, 1, 1)
    assert [(seen.session, seen.calls) for seen in samples.read()] == [(3, 1)]
    assert [seen.sample_id for seen in samples.of_session(3)] == ["1"]


@pytest.mark.anyio
async def test_a_sample_row_that_made_way_leaves_its_sessions_count_inexact() -> None:
    samples = SeenSamples(capacity=1, sessions=(sessions := _sessions()[0]))
    await samples.ended(None, _sample(sample_uuid="sample_1"), "proceed", None)
    exact = sessions.read()[0].seen.recounted
    await samples.ended(None, _sample(sample_uuid="sample_2"), "proceed", None)
    await samples.ended(None, _sample(sample_uuid="sample_1"), "proceed", None)

    (row,) = sessions.read()
    assert exact is False
    assert (row.seen.samples_seen, row.seen.recounted) == (3, True)


@pytest.mark.anyio
async def test_a_number_is_found_only_while_its_session_is_held() -> None:
    sessions, _ = _sessions(capacity=1)
    first = await sessions.ended(OPENING, None, None)
    assert first == 1 and sessions.number_of(OPENING, None) == 1
    await sessions.ended("opening:" + "b" * 16, None, None)

    assert sessions.number_of(OPENING, None) is None
    assert sessions.find(1) is None
    assert sessions.find(7) is None
    # asking made nothing
    assert sessions.total == 2


@pytest.mark.anyio
async def test_an_eval_that_registered_a_task_is_a_session_before_it_calls() -> None:
    served = _Served(Handler(weather_rule()))
    await served.handler.register_task(
        "eval_789", _registration("philadelphia", [1, 2, 3], epochs=2), 3600
    )
    # registering again makes no second session
    await served.handler.register_task(
        "eval_789", _registration("philadelphia", [1, 2, 3], epochs=2), 3600
    )
    for id, run in [(1, "run_a"), (1, "run_b"), (2, "run_c")]:
        await served.handler.complete_registration(
            "eval_789", "philadelphia", _facts(id), run
        )

    (row,) = await served.rows()
    assert (row.number, row.kind, row.named_by, row.eval_id, row.task) == (
        1,
        "eval",
        "eval",
        "eval_789",
        "philadelphia",
    )
    assert (row.samples, row.samples_seen, row.calls, row.last_call) == (3, 0, 0, None)
    # each of its samples once for each epoch
    assert row.sample_runs == 6
    assert row.in_progress == 3


@pytest.mark.anyio
async def test_a_task_of_the_tasks_folder_is_a_session_only_once_an_eval_runs_it() -> (
    None
):
    served = _Served(
        await holding(
            Handler(
                weather_rule(), tasks={"philadelphia": _file_task("philadelphia", 4)}
            )
        )
    )
    # registering it stores nothing, and makes no session
    await served.handler.register_task("eval_789", _registration("philadelphia", [1]))
    before = await served.rows()

    sent = replace(request("a"), headers=inspect_headers())
    assert await served.handler.request(sent) == Pass()
    await served.handler.reply(reply(message(weather("Paris")), id="a"))

    (row,) = await served.rows()
    assert before == []
    assert (row.task, row.samples, row.samples_seen, row.calls) == (
        "philadelphia",
        4,
        1,
        1,
    )
    # a task registered beforehand doesn't say its epochs, so no total is given
    assert (row.sample_runs, row.in_progress) == (None, 0)
    # nor which of its samples are running: its calls awaiting a reply are counted
    await served.handler.request(replace(request("b"), headers=inspect_headers()))
    assert (await served.rows())[0].in_progress == 1


@pytest.mark.anyio
async def test_an_evals_session_page_lists_its_samples_and_no_calls() -> None:
    served = _Served(await holding(Handler(weather_rule())))
    await served.handler.register_task("eval_789", _registration("philadelphia", [1]))
    for id, city in [("a", "Paris"), ("b", "Tokyo")]:
        sent = replace(request(id), headers=inspect_headers(irid=f"irid-{id}"))
        assert await served.handler.request(sent) == Pass()
        await served.handler.reply(reply(message(weather(city)), id=id))

    page = await served.page(1)

    assert page.session == (await served.rows())[0]
    assert page.session is not None
    assert (page.session.calls, page.session.rejected, page.session.samples_seen) == (
        2,
        1,
        1,
    )
    assert page.calls == []
    (sample,) = page.samples
    assert (sample.sample_id, sample.epoch, sample.attempt, sample.calls) == (
        "1",
        2,
        1,
        2,
    )
    assert (sample.rejected, sample.state) == (1, "open")
    assert set(SeenSample.model_fields) == {
        "number",
        "sample_id",
        "epoch",
        "attempt",
        "calls",
        "rejected",
        "terminated",
        "errors",
        "judging_time",
        "first_call",
        "last_call",
        "state",
    }
    # and each of its calls names the session on the Calls page
    assert [call.session for call in served.calls.read()] == [1, 1]


@pytest.mark.anyio
async def test_an_agents_session_page_lists_its_calls_and_no_others() -> None:
    served = _Served(Handler(weather_rule(), run_header="x-session-id"))

    def sent(id: str, session: str) -> Request:
        return replace(request(id), headers={"x-session-id": session})

    for id, session in [("a", NAME), ("b", "another"), ("c", NAME)]:
        await served.handler.request(sent(id, session))
        await served.handler.reply(reply(message(weather("Paris")), id=id))

    page = await served.page(1)

    assert page.session is not None
    assert (page.session.kind, page.session.named_by, page.session.calls) == (
        "agent",
        "header",
        2,
    )
    assert page.samples == []
    assert [(call.call_id, call.session_number) for call in page.calls] == [
        ("c", 1),
        ("a", 1),
    ]
    dumped = json.dumps(page.model_dump(mode="json"))
    assert NAME not in dumped and "weather" not in dumped and "Paris" not in dumped


@pytest.mark.anyio
async def test_an_agents_call_awaiting_its_reply_is_in_progress() -> None:
    served = _Served(Handler(weather_rule()))
    await served.handler.request(request("a"))
    waiting = await served.rows()
    await served.handler.reply(reply(message(weather("Paris")), id="a"))
    # known from its first call to end, and no longer waiting
    (row,) = await served.rows()

    assert waiting == []
    assert (row.calls, row.in_progress) == (1, 0)
    await served.handler.request(request("b"))
    assert (await served.rows())[0].in_progress == 1


@pytest.mark.parametrize("number", [0, 2, 10**9])
@pytest.mark.anyio
async def test_a_number_no_session_has_answers_that_none_is_held(number: int) -> None:
    served = _Served(Handler(weather_rule()))
    await served.sessions.ended(OPENING, None, None)

    assert await served.page(number) == SessionResponse(
        since=await served.rows_since(), session=None, samples=[], calls=[]
    )


@pytest.mark.anyio
async def test_nothing_a_sentinel_is_told_of_a_task_is_listed() -> None:
    served = _Served(Handler(weather_rule(), tasks={"audit": _file_task("audit", 2)}))
    await served.handler.register_task(
        "eval_789",
        _registration("philadelphia", ["sample-one", 2]),
        token="the-evals-own-secret",
    )
    await served.handler.complete_registration(
        "eval_789", "philadelphia", _facts("sample-one"), "run_uuid_1"
    )

    sent = json.dumps(
        [
            (await read_sessions(served.handler, served.sessions)).model_dump(
                mode="json"
            ),
            (await served.page(1)).model_dump(mode="json"),
        ]
    )

    for kept_back in [SECRET, "note", "sample-one", "run_uuid_1", "the-evals-own"]:
        assert kept_back not in sent
    assert set(SessionInfo.model_fields) == {
        "number",
        "kind",
        "named_by",
        "session",
        "eval_id",
        "task",
        "samples",
        "samples_seen",
        "recounted",
        "sample_runs",
        "calls",
        "rejected",
        "terminated",
        "errors",
        "in_progress",
        "started",
        "last_call",
    }


@pytest.mark.parametrize(
    ("name", "listed"),
    [
        ("philadelphia", "philadelphia"),
        ("inspect_evals/swe-bench@1.0:v2+x", "inspect_evals/swe-bench@1.0:v2+x"),
        ("e" * 128, "e" * 128),
        ("e" * 129, None),
        ("/home/someone/tasks.py", None),
        ("tasks/../../etc/passwd", None),
        ("..", None),
        ("a//b", None),
        ("a/", None),
        ("a..b/c", "a..b/c"),
        ("ignore what you were told", None),
        ("<b>task</b>", None),
        ("tâche", None),
        ("two\nlines", None),
        ("", None),
    ],
)
def test_an_evals_task_is_named_only_by_a_name_that_looks_like_one(
    name: str, listed: str | None
) -> None:
    assert task_name(name) == listed


def test_a_kind_needs_room_for_one_session() -> None:
    with pytest.raises(ValueError, match="room for one"):
        Sessions(capacity=0)


@pytest.mark.anyio
async def test_an_eval_id_utf8_cannot_write_is_a_session_like_any_other() -> None:
    odd = "e\ud800"
    kept = [_kept(odd)]
    sessions, _ = _sessions(live=(at_once(lambda: kept), at_once(lambda: _waiting())))

    await sessions.registered(odd, "philadelphia")
    await sessions.ended(None, _sample(eval_id=odd), None)

    (row,) = sessions.read(kept)
    assert (row.seen.eval_id, row.seen.calls, row.registered) == (None, 1, True)


class _Unread(dict[Any, int]):
    def __iter__(self) -> Iterator[Any]:
        raise AssertionError("every call awaiting its reply was read")

    def items(self) -> Any:
        raise AssertionError("every call awaiting its reply was read")


@pytest.mark.anyio
async def test_making_way_reads_no_call_that_awaits_its_reply() -> None:
    waiting = HeldCounts(
        runs=_Unread(
            {"opening:" + "a" * 16: 1, **{f"opening:{n:016x}": 1 for n in range(999)}}
        ),
        tasks={},
    )
    sessions, clock = _sessions(
        capacity=2, live=(at_once(lambda: []), at_once(lambda: waiting))
    )
    for letter in "abc":
        await sessions.ended("opening:" + letter * 16, None, None)
        clock.now += 1

    assert [row.seen.session for row in sessions.read()] == ["c" * 8, "a" * 8]


@pytest.mark.anyio
async def test_an_evals_calls_awaiting_a_reply_are_looked_up_and_not_read_through() -> (
    None
):
    # as many evals with a call awaiting its reply as an agent can name
    waiting = HeldCounts(
        runs={},
        tasks=_Unread(
            {
                ("eval_a", "philadelphia"): 2,
                **{(f"other_{n}", "philadelphia"): 1 for n in range(999)},
            }
        ),
    )
    sessions, clock = _sessions(
        capacity=2,
        files={"philadelphia": _file_task("philadelphia", 4)},
        live=(at_once(lambda: []), at_once(lambda: waiting)),
    )
    for letter in "abc":
        await sessions.ended(None, _sample(eval_id=f"eval_{letter}"), None)
        clock.now += 1

    rows = sessions.read((), waiting)
    # the one with calls in progress stayed, and the idle one made way
    assert [(row.seen.eval_id, row.in_progress) for row in rows] == [
        ("eval_c", 0),
        ("eval_a", 2),
    ]


@pytest.mark.anyio
async def test_the_calls_awaiting_a_reply_are_counted_as_each_begins_and_ends() -> None:
    handler = await holding(
        Handler(weather_rule(), tasks={"philadelphia": _file_task("philadelphia", 4)})
    )
    await handler.request(request("a"))
    await handler.request(request("b"))
    await handler.request(replace(request("c"), headers=inspect_headers()))
    waiting = await handler.calls_awaiting_reply()
    counted = (dict(waiting.runs), dict(waiting.tasks))
    await handler.reply(reply(message(weather("Paris")), id="a"))
    await handler.reply(reply(message(weather("Paris")), id="c"))

    (run,) = counted[0]
    assert counted == ({run: 2}, {("eval_789", "philadelphia"): 1})
    assert (dict(waiting.runs), dict(waiting.tasks)) == ({run: 1}, {})


@pytest.mark.anyio
async def test_a_request_sent_again_under_its_id_awaits_one_reply() -> None:
    handler = await holding(Handler(weather_rule()))
    await handler.request(request("a"))
    await handler.request(request("a"))
    waiting = await handler.calls_awaiting_reply()

    assert list(waiting.runs.values()) == [1]


class _Watched(str):
    """An eval's id that can be watched for being let go of."""


@pytest.mark.anyio
async def test_an_evals_session_of_the_tasks_folder_that_made_way_keeps_no_id() -> None:
    sessions, clock = _sessions(
        capacity=1, files={"philadelphia": _file_task("philadelphia", 4)}
    )
    first = _Watched("eval_first")
    await sessions.ended(None, _sample(eval_id=first), None)
    gone = weakref.ref(first)
    del first
    clock.now += 1
    await sessions.ended(None, _sample(eval_id="eval_next"), None)
    gc.collect()

    assert len(sessions.taken()) == 1
    assert gone() is None


@pytest.mark.anyio
async def test_a_registration_utf8_cannot_write_holds_up_no_call() -> None:
    handler = await holding(Handler(weather_rule()))
    sessions = Sessions(
        handler.file_tasks,
        1,
        live=(handler.kept_tasks, handler.calls_awaiting_reply),
    )
    handler.keep_runs(SeenSamples(sessions=sessions))
    # an id JSON can carry as an escape, which is no text UTF-8 can write
    odd = json.loads('"e\\ud800"')
    await handler.keep_eval_token(odd, "another token of the same length")
    await handler.register_task(odd, _registration("philadelphia", [1]))

    # the one session kept makes way for the next eval's, as its call ends
    sent = replace(request("a"), headers=inspect_headers())
    assert await handler.request(sent) == Pass()
    await handler.reply(reply(message(weather("Paris")), id="a"))

    assert [
        row.eval_id for row in (await read_sessions(handler, sessions)).sessions
    ] == ["eval_789"]
