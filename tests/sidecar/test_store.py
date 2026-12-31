from collections.abc import Awaitable, Callable

import anyio
import pytest

from inspect_sentinel.sidecar._store import Kept, MemoryStore, StateStore


class _Clock:
    """A clock a test moves by hand."""

    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


@pytest.fixture
def clock() -> _Clock:
    return _Clock()


# Every store is held to these tests: one that keeps its state elsewhere is
# added here, and passes them as the one in memory does.
@pytest.fixture(params=["memory"])
def store(request: pytest.FixtureRequest, clock: _Clock) -> StateStore:
    return MemoryStore(clock)


async def _saved(store: StateStore, group: str, documents: dict[str, str]) -> None:
    # save documents in a turn of its own
    assert await store.take(group, "saving")
    saved = await store.save(group, "saving", documents, applied=0, keep=60)
    assert saved == "saved"


# --- a turn ---


@pytest.mark.anyio
async def test_a_group_goes_to_its_calls_in_the_order_they_asked(
    store: StateStore,
) -> None:
    had: list[str] = []

    async def waits(call: str) -> None:
        await store.taken("run", call)
        had.append(call)

    assert await store.take("run", "a")
    assert not await store.take("run", "b")
    assert not await store.take("run", "c")
    # a call already in line keeps its place, and has the group or not as before
    assert await store.take("run", "a")
    assert not await store.take("run", "b")
    # another group is taken apart from it
    assert await store.take("other", "d")
    in_line = (await store.read("run")).line
    with anyio.fail_after(5):
        async with anyio.create_task_group() as group:
            group.start_soon(waits, "c")
            group.start_soon(waits, "b")
            await anyio.wait_all_tasks_blocked()
            assert had == []
            await store.leave("run", "a")
            await anyio.wait_all_tasks_blocked()
            assert had == ["b"]
            assert await store.take("run", "b")
            await store.leave("run", "b")

    assert in_line == ["a", "b", "c"]
    assert had == ["b", "c"]


@pytest.mark.anyio
async def test_a_call_that_gives_up_its_place_in_line_is_passed_over(
    store: StateStore,
) -> None:
    assert await store.take("run", "a")
    assert not await store.take("run", "b")
    assert not await store.take("run", "c")

    await store.leave("run", "b")
    # leaving a group the call neither has nor waits for changes nothing
    await store.leave("run", "b")
    await store.leave("unknown", "b")
    await store.leave("run", "a")

    with anyio.fail_after(5):
        await store.taken("run", "c")
    # a call that isn't in line can't wait for the group
    for group in ("run", "unknown"):
        with pytest.raises(LookupError, match="not in line"):
            await store.taken(group, "b")
    await store.leave("run", "c")
    # the group is free once every call has let go
    assert (await store.read("run")).line == []
    assert await store.take("run", "e")


@pytest.mark.anyio
async def test_a_turn_that_saves_writes_its_documents_and_lets_go(
    store: StateStore,
) -> None:
    await _saved(
        store, "run", {"run": '{"attempt": 1}', "store": "{}", "call_a": '{"try": 1}'}
    )
    assert await store.take("run", "a")
    assert not await store.take("run", "b")

    saved = await store.save(
        "run", "a", {"run": '{"attempt": 2}', "call_a": None}, applied=0, keep=60
    )

    assert saved == "saved"
    # what it named is written or dropped, and the rest is as it was
    assert await store.read("run") == Kept(
        {"run": '{"attempt": 2}', "store": "{}"}, [], ["b"]
    )
    # the next call in line has the group
    with anyio.fail_after(5):
        await store.taken("run", "b")
    assert await store.renew("run", "b") == []


async def _waits(store: StateStore) -> None:
    assert not await store.take("run", "b")


async def _left(store: StateStore) -> None:
    assert not await store.take("run", "b")
    await store.leave("run", "b")


async def _saved_already(store: StateStore) -> None:
    await store.leave("run", "a")
    await _saved(store, "run", {"run": '"saved before"'})
    assert await store.take("run", "a")


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("before", "call"),
    [(_waits, "b"), (_left, "b"), (_saved_already, "saving")],
    ids=["one that waits", "one that left", "one that saved"],
)
async def test_only_the_call_that_has_a_group_saves_it(
    store: StateStore, before: Callable[[StateStore], Awaitable[None]], call: str
) -> None:
    assert await store.take("run", "a")
    await before(store)
    kept = await store.read("run")

    saved = await store.save("run", call, {"run": '"mine"'}, applied=0, keep=60)

    assert saved == "lost"
    assert await store.renew("run", call) is None
    assert await store.read("run") == kept
    # and the call that has it still does
    assert await store.renew("run", "a") == []


# --- a note ---


@pytest.mark.anyio
async def test_a_save_fails_while_a_note_is_left_that_the_turn_hasnt_applied(
    store: StateStore,
) -> None:
    await _saved(store, "run", {"run": '"as it was"'})
    assert await store.take("run", "a")
    looked = await store.renew("run", "a")

    # left without a turn, while another call has the group
    assert await store.note("run", "ended", '{"ended": true}', keep=60)
    refused = await store.save("run", "a", {"run": '"judged"'}, applied=0, keep=60)
    unsaved = await store.read("run")
    found = await store.renew("run", "a")
    saved = await store.save("run", "a", {"run": '"ended"'}, applied=1, keep=60)

    assert looked == []
    assert refused == "noted"
    # nothing was written, and the turn still has the group
    assert unsaved == Kept({"run": '"as it was"'}, ['{"ended": true}'], ["a"])
    assert found == ['{"ended": true}']
    assert saved == "saved"
    # the documents say what the note said, so it is dropped
    assert await store.read("run") == Kept({"run": '"ended"'}, [], [])


@pytest.mark.anyio
async def test_a_note_is_kept_once_for_each_kind(store: StateStore) -> None:
    first = [
        await store.note("run", "ended", '"first"', keep=60),
        await store.note("run", "ended", '"again"', keep=60),
        await store.note("run", "cancelled a", '"other"', keep=60),
        # another group's notes are its own
        await store.note("other", "ended", '"elsewhere"', keep=60),
    ]
    left = (await store.read("run")).notes
    assert await store.take("run", "a")
    assert await store.save("run", "a", {}, applied=2, keep=60) == "saved"
    # a kind left before is known for as long as the group is kept
    after = await store.note("run", "ended", '"once saved"', keep=60)

    assert first == [True, False, True, True]
    assert left == ['"first"', '"other"']
    assert not after
    assert (await store.read("run")).notes == []


# --- reading ---


@pytest.mark.anyio
async def test_a_read_gives_the_documents_asked_for(store: StateStore) -> None:
    await _saved(store, "run", {"run": '"r"', "store": '"s"', "call_a": '"a"'})

    some = await store.read("run", ["run", "call_a", "call_b"])
    every = await store.read("run")
    # what was read is the reader's own
    every.documents["run"] = '"changed"'
    every.notes.append('"added"')
    every.line.append("z")

    assert some == Kept({"run": '"r"', "call_a": '"a"'}, [], [])
    assert await store.read("run") == Kept(
        {"run": '"r"', "store": '"s"', "call_a": '"a"'}, [], []
    )
    assert await store.read("unknown") == Kept({}, [], [])


# --- how long a group is kept ---


@pytest.mark.anyio
@pytest.mark.parametrize("swept", [False, True], ids=["as it is read", "swept"])
async def test_a_group_is_dropped_once_nothing_has_named_it_for_as_long_as_it_is_kept(
    store: StateStore, clock: _Clock, swept: bool
) -> None:
    async def kept_at(moment: float, renew: bool = False) -> bool:
        clock.now = 1000 + moment
        if swept:
            await store.sweep()
        return bool((await store.read("run", renew=renew)).documents)

    await _saved(store, "run", {"run": '"r"'})
    assert await store.note("run", "ended", '"ended"', keep=5)
    kept = [
        await kept_at(59),
        # counted again from a read that renews it, and from no other
        await kept_at(59.5, renew=True),
        await kept_at(110),
        await kept_at(119),
        await kept_at(120),
    ]

    assert kept == [True, True, True, True, False]
    # nothing is left of it, the kinds of note it had been left included
    assert await store.read("run") == Kept({}, [], [])
    assert await store.note("run", "ended", '"ended"', keep=5)


@pytest.mark.anyio
async def test_a_note_renews_a_group_and_says_how_long_only_one_not_yet_kept_is(
    store: StateStore, clock: _Clock
) -> None:
    await _saved(store, "run", {"run": '"r"'})
    # nothing is kept yet of a group a call has only taken
    assert await store.take("taken", "a")

    clock.now += 50
    for group in ("run", "unseen", "taken"):
        await store.note(group, "ended", '"ended"', keep=5)
    await store.leave("taken", "a")
    clock.now += 50

    # the one kept already goes on for as long as its save said
    assert (await store.read("run")).notes == ['"ended"']
    assert (await store.read("unseen")).notes == []
    assert (await store.read("taken")).notes == []


@pytest.mark.anyio
async def test_a_group_a_call_has_or_waits_for_is_not_dropped(
    store: StateStore, clock: _Clock
) -> None:
    await _saved(store, "run", {"run": '"r"'})
    assert await store.take("run", "a")
    assert await store.take("new", "b")

    clock.now += 3600
    await store.sweep()

    assert await store.read("run") == Kept({"run": '"r"'}, [], ["a"])
    assert await store.save("new", "b", {"run": '"n"'}, applied=0, keep=None) == "saved"
    # one let go with nothing saved is dropped, and one kept for good isn't
    await store.leave("run", "a")
    clock.now += 3600
    assert await store.read("run") == Kept({}, [], [])
    assert await store.read("new") == Kept({"run": '"n"'}, [], [])


# --- which group a key is of ---


@pytest.mark.anyio
async def test_a_key_finds_the_group_it_was_last_pointed_at_while_that_is_kept(
    store: StateStore, clock: _Clock
) -> None:
    await store.point("exchange a", "run 1", keep=60)
    await store.point("question q", "run 1", keep=None)
    await store.point("exchange a", "run 2", keep=60)
    found = [await store.find(key) for key in ("exchange a", "question q", "other")]

    clock.now += 60
    await store.sweep()

    assert found == ["run 2", "run 1", None]
    assert [await store.find(key) for key in ("exchange a", "question q")] == [
        None,
        "run 1",
    ]


# --- a named list ---


@pytest.mark.anyio
async def test_a_list_has_its_entries_until_each_is_taken_off_or_no_longer_kept(
    store: StateStore, clock: _Clock
) -> None:
    for entry, keep in (("a", 60), ("b", 30), ("c", None), ("d", 60)):
        await store.enlist("awaiting reply", entry, keep=keep)
    await store.enlist("tasks", "t", keep=60)
    every = await store.listed("awaiting reply")

    await store.unlist("awaiting reply", "d")
    # taking off what isn't on a list changes nothing
    await store.unlist("awaiting reply", "d")
    await store.unlist("unknown", "d")
    clock.now += 45
    # an entry added again keeps its place, and is kept from then
    await store.enlist("awaiting reply", "a", keep=60)
    later = await store.listed("awaiting reply")
    clock.now += 45
    await store.sweep()

    assert every == ["a", "b", "c", "d"]
    assert later == ["a", "c"]
    assert await store.listed("awaiting reply") == ["a", "c"]
    assert await store.listed("tasks") == []
    assert await store.listed("unknown") == []
