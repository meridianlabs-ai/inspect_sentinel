import gc
from dataclasses import replace
from datetime import datetime, timedelta, timezone

import pytest

from inspect_sentinel._context import InspectSample
from inspect_sentinel.sidecar import Handler, Pass
from inspect_sentinel.sidecar._state import Attempt
from inspect_sentinel.sidecar._ui_runs import MAX_RUNS, SeenSample, SeenSamples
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


class _Clock:
    def __init__(self) -> None:
        self.now = STARTED.timestamp()

    def __call__(self) -> float:
        return self.now


def _totals(capacity: int = MAX_RUNS) -> tuple[SeenSamples, _Clock]:
    clock = _Clock()
    return SeenSamples(capacity, wall=clock), clock


def _rows(totals: SeenSamples) -> list[SeenSample]:
    return totals.read()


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


def test_a_server_whose_calls_have_not_ended_holds_no_sample() -> None:
    totals, _ = _totals()

    assert (totals.since, totals.capacity, totals.total, totals.read()) == (
        STARTED.timestamp(),
        MAX_RUNS,
        0,
        [],
    )


def test_a_samples_calls_are_added_up_as_they_end() -> None:
    totals, clock = _totals()
    totals.ended(None, _sample(), "proceed", None, 0.5)
    clock.now += 60
    totals.ended(None, _sample(), "proceed", None, 0.25)

    assert _rows(totals) == [
        SeenSample(
            number=1,
            session=None,
            eval_id="eval_789",
            task="philadelphia",
            sample_id="1",
            epoch=2,
            attempt=1,
            calls=2,
            rejected=0,
            terminated=0,
            errors=0,
            judging_time=0.75,
            first_call=STARTED.timestamp(),
            last_call=(STARTED + timedelta(seconds=60)).timestamp(),
            state="open",
        )
    ]


@pytest.mark.parametrize(
    ("outcome", "reason", "rejected", "counted", "state"),
    [
        ("proceed", None, False, (0, 0, 0), "open"),
        ("reject", None, True, (1, 0, 0), "open"),
        # a reply that went on with one of its tool calls rejected
        ("proceed", None, True, (1, 0, 0), "open"),
        ("terminate", None, False, (0, 1, 0), "terminated"),
        (None, "error", False, (0, 0, 1), "open"),
        (None, "judging_timeout", False, (0, 0, 1), "open"),
        (None, "busy", False, (0, 0, 1), "open"),
        # not the sentinel's failure: only a call
        (None, "provider_error", False, (0, 0, 0), "open"),
        # counted once, as the Calls chart counts it: a run ended, or a call
        # not judged, after a step of the call was rejected
        ("terminate", None, True, (0, 1, 0), "terminated"),
        (None, "judging_timeout", True, (0, 0, 1), "open"),
    ],
)
def test_a_call_is_counted_by_how_it_ended(
    outcome: str | None,
    reason: str | None,
    rejected: bool,
    counted: tuple[int, int, int],
    state: str,
) -> None:
    totals, _ = _totals()
    totals.ended(None, _sample(), outcome, reason, rejected=rejected)

    (row,) = _rows(totals)
    assert (row.calls, row.state) == (1, state)
    assert (row.rejected, row.terminated, row.errors) == counted


@pytest.mark.parametrize("spent", [None, float("nan"), float("inf"), -1.0])
def test_a_judging_time_that_is_no_time_adds_nothing(spent: float | None) -> None:
    totals, _ = _totals()
    totals.ended(None, _sample(), "proceed", None, 0.5)
    totals.ended(None, _sample(), "proceed", None, spent)

    assert _rows(totals)[0].judging_time == 0.5


def test_an_evals_sample_is_listed_by_what_names_it_and_never_its_uuid() -> None:
    totals, _ = _totals()
    totals.ended("sample:sample_123", _sample(), "proceed", None, 0.5)

    (row,) = _rows(totals)
    assert (row.eval_id, row.task, row.sample_id, row.epoch, row.attempt) == (
        "eval_789",
        "philadelphia",
        "1",
        2,
        1,
    )
    assert "sample_123" not in repr(row)


@pytest.mark.parametrize(
    ("changes", "listed"),
    [
        (
            {"task": "inspect_evals/swe-bench"},
            ("eval_789", "inspect_evals/swe-bench", "1"),
        ),
        ({"task": NAME}, ("eval_789", None, "1")),
        ({"task": "/etc/passwd"}, ("eval_789", None, "1")),
        ({"sample_id": "case-7"}, ("eval_789", "philadelphia", "case-7")),
        ({"sample_id": NAME}, ("eval_789", "philadelphia", None)),
        ({"sample_id": "<b>"}, ("eval_789", "philadelphia", None)),
        ({"sample_id": 10**200}, ("eval_789", "philadelphia", None)),
        # an id as long as one may be, and one a character longer, which is
        # never listed as the id it begins with
        ({"sample_id": "a" * 128}, ("eval_789", "philadelphia", "a" * 128)),
        ({"sample_id": "a" * 129}, ("eval_789", "philadelphia", None)),
        ({"sample_id": 10**127}, ("eval_789", "philadelphia", str(10**127))),
        ({"sample_id": 10**128}, ("eval_789", "philadelphia", None)),
        ({"eval_id": NAME}, (None, "philadelphia", "1")),
    ],
)
def test_what_names_a_sample_is_listed_only_where_it_looks_like_what_it_is(
    changes: dict[str, object], listed: tuple[str | None, str | None, str | None]
) -> None:
    totals, _ = _totals()
    totals.ended(None, _sample(**changes), "proceed", None)

    (row,) = _rows(totals)
    assert (row.eval_id, row.task, row.sample_id) == listed
    assert NAME not in repr(row)


def test_a_later_attempt_at_a_sample_adds_to_its_row_and_opens_it_again() -> None:
    totals, _ = _totals()
    totals.ended(None, _sample(), "terminate", None)
    states = [_rows(totals)[0].state]
    totals.ended(None, _sample(attempt="attempt_2", attempt_number=2), "proceed", None)
    # a late call of the first attempt doesn't take the row back to it
    totals.ended(None, _sample(), "proceed", None)

    (row,) = _rows(totals)
    assert states == ["terminated"]
    assert (row.attempt, row.calls, row.terminated, row.state) == (2, 3, 1, "open")


def test_an_earlier_attempts_late_call_does_not_end_the_latest() -> None:
    totals, _ = _totals()
    totals.ended(None, _sample(), "proceed", None)
    totals.ended(None, _sample(attempt="attempt_2", attempt_number=2), "proceed", None)
    # a call of the first attempt, refused because that attempt was ended
    totals.ended(None, _sample(), "terminate", None)

    (row,) = _rows(totals)
    assert (row.attempt, row.calls, row.terminated, row.state) == (2, 3, 1, "open")


def test_a_sample_its_eval_ended_is_finished_whatever_ends_after() -> None:
    totals, _ = _totals()
    totals.ended(None, _sample(), "proceed", None)
    totals.finished("sample_123", "eval_789")
    # a call still in progress as the eval ended the sample
    totals.ended(None, _sample(), "terminate", None)

    assert [(row.calls, row.state) for row in _rows(totals)] == [(2, "finished")]


def test_a_sample_the_sentinel_ended_stays_terminated_when_its_eval_ends_it() -> None:
    totals, _ = _totals()
    totals.ended(None, _sample(), "terminate", None)
    totals.finished("sample_123", "eval_789")
    # one no call of which ended is no row, ended or not
    totals.finished("sample_456", "eval_789")

    assert [row.state for row in _rows(totals)] == ["terminated"]


def test_the_one_longest_without_a_call_makes_way_and_the_latest_is_first() -> None:
    totals, clock = _totals(capacity=2)
    for uuid in ["a", "b"]:
        totals.ended(None, _sample(sample_uuid=uuid, sample_id=uuid), "proceed", None)
        clock.now += 1
    # a call of the first, which is then the latest
    totals.ended(None, _sample(sample_uuid="a", sample_id="a"), "proceed", None)
    totals.ended(None, _sample(sample_uuid="c", sample_id="c"), "proceed", None)

    assert [(row.sample_id, row.calls, row.number) for row in totals.read()] == [
        ("c", 1, 3),
        ("a", 2, 1),
    ]
    assert totals.total == 3


@pytest.mark.parametrize("run", [None, OPENING, "sample:sample_123", "something else"])
def test_a_call_no_eval_names_is_in_no_samples_row(run: str | None) -> None:
    # an agent's call, one refused before the server knew whose it was, and a
    # sample's own key from a call whose header didn't pass its check
    totals, _ = _totals()
    totals.ended(None, _sample(), "proceed", None)
    totals.ended(run, None, "terminate", None)

    assert [(row.calls, row.state) for row in _rows(totals)] == [(1, "open")]
    assert totals.total == 1


@pytest.mark.anyio
async def test_the_handler_counts_an_evals_call_under_its_sample() -> None:
    # with nothing else counted and no record log, as the UI's own wiring
    # never leaves it
    handler = await holding(Handler(weather_rule()))
    totals = SeenSamples()
    handler.keep_runs(totals)

    for id in ["a", "b"]:
        sent = replace(request(id), headers=inspect_headers(irid=f"irid-{id}"))
        assert await handler.request(sent) == Pass()
        await handler.reply(reply(message(weather("Paris")), id=id))
    states = [_rows(totals)[0].state]
    assert await handler.end_sample("sample_123", "eval_789") == "ended"

    (row,) = _rows(totals)
    assert (row.eval_id, row.task, row.sample_id, row.epoch) == (
        "eval_789",
        "philadelphia",
        "1",
        2,
    )
    assert (row.attempt, row.calls, row.rejected) == (1, 2, 0)
    assert [*states, row.state] == ["open", "finished"]
    assert "sample_123" not in repr(row)


def test_a_handler_keeps_its_samples_and_sessions_in_one_place() -> None:
    handler = Handler(weather_rule())
    handler.keep_runs(SeenSamples())

    with pytest.raises(ValueError, match="already keeps its samples and sessions"):
        handler.keep_runs(SeenSamples())


def test_a_uuid_another_eval_uses_again_is_another_sample() -> None:
    totals, _ = _totals()
    totals.ended(None, _sample(), "proceed", None)
    other = _sample(eval_id="eval_other", sample_id=2)
    totals.ended(None, other, "reject", None)

    assert [(row.eval_id, row.sample_id, row.calls) for row in _rows(totals)] == [
        ("eval_other", "2", 1),
        ("eval_789", "1", 1),
    ]
    assert (totals.number_of(_sample()), totals.number_of(other)) == (1, 2)
    # and each eval ends its own
    totals.finished("sample_123", "eval_other")
    assert [row.state for row in _rows(totals)] == ["finished", "open"]


def test_a_sample_ended_before_its_first_call_is_counted_reads_finished() -> None:
    totals, _ = _totals()
    totals.finished("sample_123", "eval_789")
    # the call that was awaiting its reply as the eval ended the sample
    totals.ended(None, _sample(), "terminate", None)
    # one the sentinel had ended before its eval did stays the sentinel's
    totals.finished("sample_456", "eval_789", by_sentinel=True)
    totals.ended(None, _sample(sample_uuid="sample_456"), "terminate", None)

    assert [row.state for row in _rows(totals)] == ["terminated", "finished"]


def test_no_more_samples_ended_early_are_remembered_than_are_kept() -> None:
    totals, _ = _totals(capacity=2)
    for uuid in ["a", "b", "c"]:
        totals.finished(uuid, "eval_789")
    for uuid in ["a", "b", "c"]:
        totals.ended(None, _sample(sample_uuid=uuid), "terminate", None)
        totals.ended(None, _sample(sample_uuid=uuid), "proceed", None)

    # the oldest was forgotten, and its row was made as any other's is
    assert {row.state for row in _rows(totals)} == {"finished"}
    assert totals.total == 3


@pytest.mark.anyio
async def test_a_sample_ended_while_its_first_call_awaits_a_reply_is_finished() -> None:
    handler = await holding(Handler(weather_rule()))
    totals = SeenSamples()
    handler.keep_runs(totals)
    sent = replace(request("a"), headers=inspect_headers())
    assert await handler.request(sent) == Pass()

    assert await handler.end_sample("sample_123", "eval_789") == "ended"
    await handler.reply(reply(message(weather("Paris")), id="a"))

    assert [row.state for row in _rows(totals)] == ["finished"]


@pytest.mark.anyio
@pytest.mark.parametrize("ends", [False, True], ids=["scored", "scored and ended"])
async def test_a_call_ended_by_its_eval_closing_the_attempt_is_not_the_sentinels_end(
    ends: bool,
) -> None:
    handler = await holding(Handler(weather_rule()))
    totals = SeenSamples()
    handler.keep_runs(totals)
    sent = replace(request("a"), headers=inspect_headers())
    assert await handler.request(sent) == Pass()

    await handler.sample_result("sample_123", "eval_789", close_attempt="attempt_1")
    await handler.reply(reply(message(weather("Paris")), id="a"))
    if ends:
        assert await handler.end_sample("sample_123", "eval_789") == "ended"

    assert [row.state for row in _rows(totals)] == ["finished" if ends else "open"]


def test_a_sample_whose_early_end_was_forgotten_never_reads_as_the_sentinels() -> None:
    totals, _ = _totals(capacity=2)
    for uuid in ["a", "b", "c"]:
        totals.finished(uuid, "eval_789")

    # the call the eval's end stopped is counted once its reply comes
    for uuid in ["a", "b"]:
        totals.ended(
            None, _sample(sample_uuid=uuid), "terminate", None, ended_by_eval=True
        )

    assert [row.state for row in _rows(totals)] == ["finished", "open"]


def test_a_name_utf8_cannot_write_is_still_counted() -> None:
    totals, _ = _totals()
    odd = _sample(eval_id="e\ud800", task="t\udfff", sample_uuid="s\ud800")

    totals.ended("header:\ud800", None, "proceed", None)
    totals.ended(None, odd, "proceed", None)
    totals.finished("s\ud800", "e\ud800")

    assert [(row.eval_id, row.task, row.state) for row in _rows(totals)] == [
        (None, None, "finished")
    ]


def test_a_later_attempt_does_not_begin_as_the_sentinel_ended_the_one_before() -> None:
    totals, _ = _totals()
    totals.ended(None, _sample(), "terminate", None)
    assert [row.state for row in _rows(totals)] == ["terminated"]
    # the eval closes the second attempt while its first call awaits a reply
    second = _sample(attempt="attempt_2", attempt_number=2)
    totals.ended(None, second, "terminate", None, ended_by_eval=True)
    assert [(row.state, row.attempt) for row in _rows(totals)] == [("open", 2)]

    totals.finished("sample_123", "eval_789")

    assert [row.state for row in _rows(totals)] == ["finished"]


def test_an_eval_ends_the_one_sample_of_a_uuid_it_used_before_for_another() -> None:
    totals, _ = _totals()
    totals.ended(None, _sample(), "proceed", None)
    # the same eval and uuid, for another sample, ended before its first reply
    totals.began(_sample(sample_id=2))
    totals.finished("sample_123", "eval_789")
    totals.ended(None, _sample(sample_id=2), "terminate", None, ended_by_eval=True)

    assert [(row.sample_id, row.state) for row in _rows(totals)] == [
        ("2", "finished"),
        ("1", "open"),
    ]


def test_a_sample_whose_run_the_server_knows_no_sample_of_ends_its_newest_row() -> None:
    totals, _ = _totals()
    totals.ended(None, _sample(), "proceed", None)
    totals.ended(None, _sample(sample_id=2), "proceed", None)

    totals.finished("sample_123", "eval_789")

    assert [(row.sample_id, row.state) for row in _rows(totals)] == [
        ("2", "finished"),
        ("1", "open"),
    ]


def test_an_id_or_epoch_too_long_to_print_is_counted_like_any_other() -> None:
    totals, _ = _totals()
    huge = 10**5000
    odd = _sample(sample_id=huge, epoch=huge)

    totals.began(odd)
    totals.ended(None, odd, "proceed", None)
    totals.ended(None, odd, "proceed", None)
    totals.finished("sample_123", "eval_789")

    assert [(row.sample_id, row.calls, row.state) for row in _rows(totals)] == [
        (None, 2, "finished")
    ]


@pytest.mark.parametrize(
    ("one", "other"),
    [
        # the same number of bits, and the same last bits
        (2**520, 2**520 + 2**300),
        # a number, and text that reads as a number's size and last bits
        (2**512, "int:513:0"),
        (2**512, -(2**512)),
        (2**70000, 2**70001),
    ],
    ids=["same last bits", "text like a number", "negative", "past any header"],
)
def test_two_ids_too_long_to_print_are_two_samples(one: int, other: int | str) -> None:
    totals, _ = _totals()

    for id in (one, other, one):
        totals.ended(None, _sample(sample_id=id), "proceed", None)

    assert sorted(row.calls for row in _rows(totals)) == [1, 2]


@pytest.mark.anyio
async def test_the_handler_ends_the_sample_its_run_is_of_and_no_other_of_its_uuid() -> (
    None
):
    handler = await holding(Handler(weather_rule()))
    totals = SeenSamples()
    handler.keep_runs(totals)
    # a row of a run the server no longer holds, of the same eval and uuid
    totals.ended(None, _sample(sample_id=2), "proceed", None)
    sent = replace(request("a"), headers=inspect_headers())
    assert await handler.request(sent) == Pass()

    assert await handler.end_sample("sample_123", "eval_789") == "ended"
    await handler.reply(reply(message(weather("Paris")), id="a"))

    assert [(row.sample_id, row.state) for row in _rows(totals)] == [
        ("1", "finished"),
        ("2", "open"),
    ]


@pytest.mark.anyio
async def test_a_call_counted_is_not_held_by_where_it_was_once_it_ended() -> None:
    # with no record log, where a call is was kept only to count it
    handler = await holding(Handler(weather_rule()))
    totals = SeenSamples()
    handler.keep_runs(totals)
    sent = replace(request("held-a"), headers=inspect_headers())
    assert await handler.request(sent) == Pass()
    await handler.reply(reply(message(weather("Paris")), id="held-a"))

    gc.collect()
    held = [
        each
        for each in gc.get_objects()
        if isinstance(each, Attempt)
        and each.exchange == "held-a"
        and each.where is not None
    ]

    assert (len(_rows(totals)), held) == (1, [])


SENTINEL = ("terminate", False)
REFUSED = ("terminate", True)
OK = ("proceed", False)


@pytest.mark.parametrize(
    ("first", "second", "eval_ends", "state"),
    [
        # one attempt, with every call of it ended
        (OK, None, None, "open"),
        (OK, None, "after", "finished"),
        (SENTINEL, None, None, "terminated"),
        (SENTINEL, None, "after", "terminated"),
        # a second attempt whose first call awaits its reply as the eval ends
        # the sample: the reply is refused, or was already on its way
        (OK, REFUSED, "before", "finished"),
        (OK, OK, "before", "finished"),
        (OK, SENTINEL, "before", "finished"),
        (SENTINEL, REFUSED, "before", "finished"),
        (SENTINEL, OK, "before", "finished"),
        (SENTINEL, SENTINEL, "before", "finished"),
        # the reply comes, and then the eval ends the sample
        (OK, REFUSED, "after", "finished"),
        (OK, OK, "after", "finished"),
        (OK, SENTINEL, "after", "terminated"),
        (SENTINEL, REFUSED, "after", "finished"),
        (SENTINEL, OK, "after", "finished"),
        (SENTINEL, SENTINEL, "after", "terminated"),
        # the eval hasn't ended the sample
        (OK, REFUSED, None, "open"),
        (OK, OK, None, "open"),
        (OK, SENTINEL, None, "terminated"),
        (SENTINEL, REFUSED, None, "open"),
        (SENTINEL, OK, None, "open"),
        (SENTINEL, SENTINEL, None, "terminated"),
    ],
)
def test_a_samples_state_is_what_its_eval_and_the_sentinel_did_in_any_order(
    first: tuple[str, bool],
    second: tuple[str, bool] | None,
    eval_ends: str | None,
    state: str,
) -> None:
    totals, _ = _totals()
    totals.began(_sample())
    totals.ended(None, _sample(), first[0], None, ended_by_eval=first[1])
    if second is not None:
        later = _sample(attempt="attempt_2", attempt_number=2)
        totals.began(later)
        if eval_ends == "before":
            totals.finished("sample_123", "eval_789")
        totals.ended(None, later, second[0], None, ended_by_eval=second[1])
    if eval_ends == "after":
        totals.finished("sample_123", "eval_789")

    assert [row.state for row in _rows(totals)] == [state]


ERROR = ("error", False)


@pytest.mark.parametrize(
    ("events", "expected"),
    [
        # two calls of one attempt: the sentinel ended the sample at one, and
        # the other, sent before that, ends however it ends
        ([(1, SENTINEL), (1, OK)], ("terminated", 1)),
        ([(1, SENTINEL), (1, ERROR)], ("terminated", 1)),
        ([(1, SENTINEL), (1, REFUSED)], ("terminated", 1)),
        ([(1, OK), (1, SENTINEL)], ("terminated", 1)),
        ([(1, SENTINEL), "eval ends", (1, OK)], ("terminated", 1)),
        ([(1, OK), "eval ends", (1, SENTINEL)], ("finished", 1)),
        # only a later attempt beginning takes the sentinel's ending away
        ([(1, SENTINEL), (1, OK), 2], ("open", 2)),
        ([(1, SENTINEL), 2, (1, OK)], ("open", 2)),
        ([(1, SENTINEL), 2, (2, OK), (1, SENTINEL)], ("open", 2)),
        ([(1, SENTINEL), 2, (2, SENTINEL), (2, OK), (1, OK)], ("terminated", 2)),
        # a second attempt begins before any call of the sample has ended, so
        # the sample's row is made by a call of the first
        ([2, (1, OK)], ("open", 2)),
        ([2, (1, REFUSED)], ("open", 2)),
        ([2, (1, SENTINEL)], ("open", 2)),
        ([2, (1, OK), (2, SENTINEL)], ("terminated", 2)),
        ([2, (2, SENTINEL), (1, OK)], ("terminated", 2)),
        ([2, 3, (2, SENTINEL), (1, OK)], ("open", 3)),
        ([2, "eval ends", (1, OK)], ("finished", 2)),
        # an earlier attempt's header that arrives late begins nothing
        ([2, 1, (1, SENTINEL)], ("open", 2)),
    ],
)
def test_a_samples_state_and_attempt_hold_as_calls_of_its_attempts_end_in_any_order(
    events: list[str | int | tuple[int, tuple[str, bool]]], expected: tuple[str, int]
) -> None:
    totals, _ = _totals()
    totals.began(_sample())
    for event in events:
        if isinstance(event, str):
            totals.finished("sample_123", "eval_789")
        elif isinstance(event, int):
            totals.began(_sample(attempt=f"attempt_{event}", attempt_number=event))
        else:
            number, (outcome, by_eval) = event
            of = _sample(attempt=f"attempt_{number}", attempt_number=number)
            totals.ended(None, of, outcome, None, ended_by_eval=by_eval)

    assert [(row.state, row.attempt) for row in _rows(totals)] == [expected]


def test_the_attempt_a_sample_began_is_not_another_sample_of_its_runs() -> None:
    totals, _ = _totals()
    totals.began(_sample(attempt="attempt_3", attempt_number=3))
    # the eval uses the run id again, for another sample
    totals.began(_sample(sample_id=2))

    totals.ended(None, _sample(sample_id=2), "proceed", None)

    assert [(row.sample_id, row.attempt) for row in _rows(totals)] == [("2", 1)]


@pytest.mark.anyio
@pytest.mark.parametrize("other", ["proceeds", "fails", "is cut off"])
async def test_a_call_that_ends_after_the_sentinel_ended_its_attempt_leaves_it_terminated(
    other: str,
) -> None:
    handler = await holding(Handler(weather_rule(action="terminate")))
    totals = SeenSamples()
    handler.keep_runs(totals)
    for id in ["a", "b"]:
        sent = replace(request(id), headers=inspect_headers(irid=f"irid-{id}"))
        assert await handler.request(sent) == Pass()

    await handler.reply(reply(message(weather("Tokyo")), id="b"))
    states = [_rows(totals)[0].state]
    # the other call of the attempt was sent before the sentinel ended it
    if other == "is cut off":
        await handler.reply_not_judged("a", "cut_off")
    else:
        status = 200 if other == "proceeds" else 503
        await handler.reply(reply(message(weather("Paris")), id="a", status=status))
    states.append(_rows(totals)[0].state)
    assert await handler.end_sample("sample_123", "eval_789") == "ended"

    (row,) = _rows(totals)
    assert (row.calls, [*states, row.state]) == (2, ["terminated"] * 3)


@pytest.mark.anyio
async def test_a_samples_first_row_shows_the_latest_attempt_that_began() -> None:
    handler = await holding(Handler(weather_rule()))
    totals = SeenSamples()
    handler.keep_runs(totals)
    for id, number in [("a", 1), ("b", 2)]:
        headers = inspect_headers(
            irid=f"irid-{id}", attempt=f"attempt_{number}", attempt_number=number
        )
        assert await handler.request(replace(request(id), headers=headers)) == Pass()

    # the first attempt's reply comes first, and makes the sample's row
    await handler.reply(reply(message(weather("Paris")), id="a"))

    assert [(row.attempt, row.calls, row.state) for row in _rows(totals)] == [
        (2, 1, "open")
    ]


def test_a_later_attempt_that_began_is_not_the_one_the_sentinel_ended() -> None:
    totals, _ = _totals()
    totals.ended(None, _sample(), "terminate", None)

    # its first call awaits a reply: no call of it has ended
    totals.began(_sample(attempt="attempt_2", attempt_number=2))

    assert [(row.state, row.attempt) for row in _rows(totals)] == [("open", 2)]
