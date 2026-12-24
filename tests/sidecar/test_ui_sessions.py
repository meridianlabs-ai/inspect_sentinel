import hashlib
import json
from dataclasses import replace
from datetime import datetime, timedelta, timezone

import pytest

from inspect_sentinel._context import InspectSample
from inspect_sentinel.sidecar import Handler, Pass, Request
from inspect_sentinel.sidecar._registration import (
    FileTask,
    SampleFacts,
    TaskRegistration,
)
from inspect_sentinel.sidecar._ui_api import read_session, read_sessions
from inspect_sentinel.sidecar._ui_ended import EndedCalls
from inspect_sentinel.sidecar._ui_models import (
    FileTaskInfo,
    SeenSample,
    SessionInfo,
    SessionResponse,
)
from inspect_sentinel.sidecar._ui_runs import SeenSamples
from inspect_sentinel.sidecar._ui_sessions import MAX_SESSIONS, Sessions
from inspect_sentinel.sidecar._ui_tasks import (
    MAX_TASK_NAME,
    MAX_TASKS,
    file_task_rows,
    task_name,
)
from tests.sidecar._traffic import (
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


def _sessions(
    capacity: int = MAX_SESSIONS, files: dict[str, FileTask] | None = None
) -> tuple[Sessions, _Clock]:
    clock = _Clock()
    return Sessions(files, capacity, wall=clock), clock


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
        self.sessions = Sessions(handler.held_tasks()[0])
        self.samples = SeenSamples(sessions=self.sessions)
        self.calls = EndedCalls(session_of=self.sessions.number_of)
        handler.keep_runs(self.samples)
        handler.keep_ended(self.calls)

    def rows(self) -> list[SessionInfo]:
        return read_sessions(self.handler, self.sessions).sessions

    def page(self, number: int) -> SessionResponse:
        return read_session(
            self.handler, self.sessions, self.samples, self.calls, number
        )


def test_a_server_no_one_has_called_lists_no_session() -> None:
    served = _Served(Handler(weather_rule()))

    answered = read_sessions(served.handler, served.sessions)

    assert (answered.capacity, answered.total, answered.sessions) == (
        MAX_SESSIONS,
        0,
        [],
    )


def test_an_agents_calls_are_added_up_as_they_end() -> None:
    sessions, clock = _sessions()
    sessions.ended(OPENING, None, None)
    clock.now += 60
    sessions.ended(OPENING, None, "reject")

    (row,) = sessions.read(awaiting_reply=[OPENING, OPENING, "opening:" + "f" * 16])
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
def test_a_call_is_counted_under_what_the_chart_counts_it_as(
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
    samples.ended(OPENING, None, outcome, reason, rejected=rejected)
    samples.ended(None, _sample(), outcome, reason, rejected=rejected)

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


def test_a_session_a_header_names_is_listed_by_a_digest_and_never_its_name() -> None:
    sessions, _ = _sessions()
    digest = hashlib.sha256(NAME.encode()).hexdigest()
    sessions.ended(f"header:{NAME}", None, None)
    # as the handler keeps a name too long to keep as it is
    sessions.ended(f"header-digest:{digest}", None, None)

    assert [(row.seen.named_by, row.seen.session) for row in sessions.read()] == [
        ("header", digest[:8]),
        ("header", digest[:8]),
    ]
    assert NAME not in repr(sessions.read())


@pytest.mark.parametrize("run", [None, "sample:sample_123", "something else"])
def test_a_call_whose_run_is_no_sessions_is_in_no_row(run: str | None) -> None:
    # one refused before the server knew whose it was, and a sample's own key,
    # which only a call whose header passed its check is counted under
    sessions, _ = _sessions()

    assert sessions.ended(run, None, "errors") is None
    assert (sessions.total, sessions.read()) == (0, [])


def test_every_sample_of_an_evals_task_is_one_session() -> None:
    sessions, _ = _sessions()
    samples = SeenSamples(sessions=sessions)
    samples.ended(None, _sample(), "proceed", None)
    samples.ended(None, _sample(), "proceed", None)
    samples.ended(None, _sample(sample_uuid="sample_456", sample_id=2), "proceed", None)
    # the same task run by another eval, and another task of the same eval
    samples.ended(None, _sample(eval_id="eval_000", sample_uuid="s3"), "proceed", None)
    samples.ended(None, _sample(task="boston", sample_uuid="s4"), "proceed", None)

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
def test_what_names_an_evals_session_is_listed_only_where_it_looks_like_what_it_is(
    changes: dict[str, object], listed: tuple[str | None, str | None]
) -> None:
    sessions, _ = _sessions()
    sessions.ended(None, _sample(**changes), None)

    (row,) = sessions.read()
    assert (row.seen.eval_id, row.seen.task) == listed
    assert NAME not in repr(row)


def test_sessions_keep_the_order_they_started_in_whichever_is_called_next() -> None:
    sessions, clock = _sessions()
    for key in ["opening:" + "a" * 16, "opening:" + "b" * 16]:
        sessions.ended(key, None, None)
        clock.now += 1
    sessions.ended(None, _sample(), None)
    clock.now += 1
    # the first is called again, and stays where it was
    sessions.ended("opening:" + "a" * 16, None, None)

    assert [row.seen.number for row in sessions.read()] == [3, 2, 1]


def test_each_kind_makes_way_only_for_its_own() -> None:
    sessions, clock = _sessions(capacity=2)
    sessions.ended(None, _sample(), None)
    for letter in "abc":
        clock.now += 1
        sessions.ended("opening:" + letter * 16, None, None)

    assert [(row.seen.kind, row.seen.session) for row in sessions.read()] == [
        ("agent", "c" * 8),
        ("agent", "b" * 8),
        ("eval", None),
    ]
    assert sessions.total == 4


def test_the_one_longest_without_a_call_makes_way() -> None:
    sessions, clock = _sessions(capacity=2)
    for letter in "ab":
        sessions.ended("opening:" + letter * 16, None, None)
        clock.now += 1
    # a call of the first, which the second has then gone longer without
    sessions.ended("opening:" + "a" * 16, None, None)
    sessions.ended("opening:" + "c" * 16, None, None)

    assert [(row.seen.session, row.seen.calls) for row in sessions.read()] == [
        ("c" * 8, 1),
        ("a" * 8, 2),
    ]
    # the one that made way is kept again as a new session
    assert sessions.ended("opening:" + "b" * 16, None, None) == 4


def test_tasks_registered_and_never_run_make_way_before_an_eval_that_runs() -> None:
    sessions, _ = _sessions(capacity=2)
    sessions.ended(None, _sample(), None)
    for n in range(5):
        sessions.registered(f"eval_{n}", "never_run")

    assert [(row.seen.eval_id, row.seen.calls) for row in sessions.read()] == [
        ("eval_4", 0),
        ("eval_789", 1),
    ]


def test_a_number_is_found_only_while_its_session_is_held() -> None:
    sessions, _ = _sessions(capacity=1)
    first = sessions.ended(OPENING, None, None)
    assert first == 1 and sessions.number_of(OPENING, None) == 1
    sessions.ended("opening:" + "b" * 16, None, None)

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

    (row,) = served.rows()
    assert (row.number, row.kind, row.named_by, row.eval_id, row.task) == (
        1,
        "eval",
        "eval",
        "eval_789",
        "philadelphia",
    )
    assert (row.samples, row.samples_seen, row.calls, row.last_call) == (3, 0, 0, None)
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
    before = served.rows()

    sent = replace(request("a"), headers=inspect_headers())
    assert await served.handler.request(sent) == Pass()
    await served.handler.reply(reply(message(weather("Paris")), id="a"))

    (row,) = served.rows()
    assert before == []
    assert (row.task, row.samples, row.samples_seen, row.calls) == (
        "philadelphia",
        4,
        1,
        1,
    )
    # the server doesn't count the runs of a task registered beforehand
    assert row.in_progress is None


@pytest.mark.anyio
async def test_an_evals_session_page_lists_its_samples_and_no_calls() -> None:
    served = _Served(await holding(Handler(weather_rule())))
    await served.handler.register_task("eval_789", _registration("philadelphia", [1]))
    for id, city in [("a", "Paris"), ("b", "Tokyo")]:
        sent = replace(request(id), headers=inspect_headers(irid=f"irid-{id}"))
        assert await served.handler.request(sent) == Pass()
        await served.handler.reply(reply(message(weather(city)), id=id))

    page = served.page(1)

    assert page.session == served.rows()[0]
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

    page = served.page(1)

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
    waiting = served.rows()
    await served.handler.reply(reply(message(weather("Paris")), id="a"))
    # known from its first call to end, and no longer waiting
    (row,) = served.rows()

    assert waiting == []
    assert (row.calls, row.in_progress) == (1, 0)
    await served.handler.request(request("b"))
    assert served.rows()[0].in_progress == 1


@pytest.mark.parametrize("number", [0, 2, 10**9])
def test_a_number_no_session_has_answers_that_none_is_held(number: int) -> None:
    served = _Served(Handler(weather_rule()))
    served.sessions.ended(OPENING, None, None)

    assert served.page(number) == SessionResponse(session=None, samples=[], calls=[])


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
            read_sessions(served.handler, served.sessions).model_dump(mode="json"),
            served.page(1).model_dump(mode="json"),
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
        "calls",
        "rejected",
        "terminated",
        "errors",
        "in_progress",
        "started",
        "last_call",
    }


def test_the_tasks_of_the_tasks_folder_are_listed_by_name_and_samples_alone() -> None:
    files = {
        "reports": _file_task("reports", 3),
        "audit": _file_task("audit", 1),
        "f" * 300: _file_task("f" * 300, 2),
    }

    rows = file_task_rows(files)

    assert [(row.task, row.samples) for row in rows] == [
        ("audit", 1),
        ("f" * MAX_TASK_NAME, 2),
        ("reports", 3),
    ]
    assert SECRET not in repr(rows)
    assert set(FileTaskInfo.model_fields) == {"task", "samples"}


def test_no_more_file_tasks_are_listed_than_the_most() -> None:
    files = {
        f"task_{n:04}": _file_task(f"task_{n:04}", 0) for n in range(MAX_TASKS + 3)
    }

    rows = file_task_rows(files)

    assert (len(rows), rows[0].task, rows[-1].task) == (
        MAX_TASKS,
        "task_0000",
        f"task_{MAX_TASKS - 1:04}",
    )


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
