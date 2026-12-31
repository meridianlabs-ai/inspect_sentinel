import time
from collections import OrderedDict
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Final, Literal, TypeAlias

from .._context import InspectSample
from ._registration import FileTask
from ._state import HeldCounts, KeptTask
from ._ui_calls import CallMark
from ._ui_runs import NamedBy, run_name
from ._ui_steps import plain_id
from ._ui_tasks import KeptDigests, name_digest, task_name

MAX_SESSIONS: Final = 250
"""How many sessions of each kind are kept: an eval's make way only for an eval's, and an agent's only for an agent's."""

MAX_HELD_ID: Final = 1024
"""The most characters of an eval's id a session holds to look up the eval's calls that await a reply."""

NONE_HELD: Final = HeldCounts(runs={}, tasks={})
"""No call awaiting its reply."""

Live: TypeAlias = tuple[
    Callable[[], Awaitable[Sequence[KeptTask]]], Callable[[], Awaitable[HeldCounts]]
]
"""Two reads of what the server holds now, each made only where it is needed: the tasks evals registered that it still keeps, and how many calls await their reply, by whose they are."""

SessionKind = Literal["eval", "agent"]
"""`eval`: an Inspect eval running a task, every sample of it together. `agent`: an agent no eval names, calling by itself."""


@dataclass(frozen=True)
class SeenSession:
    """One session, by the calls of it that ended: counts and times, and nothing any call held."""

    number: int
    """Its number among the sessions kept since keeping began, from 1. None is given twice, so a later session has a higher one."""

    kind: SessionKind

    named_by: NamedBy
    """What tells it apart: `eval` for an eval's; for an agent's, `header` where the caller named it in the run header and `opening` where it is known by how its conversation opens."""

    session: str | None
    """For an agent's, the hex digits that tell it apart, as `run_name` cuts them; never its name. None for an eval's."""

    eval_id: str | None
    """For an eval's, the eval's id; None where it doesn't look like an id, and for an agent's."""

    task: str | None
    """For an eval's, the task's name; None where it doesn't look like a task's name, and for an agent's."""

    from_file: bool
    """Whether an eval's task is one registered beforehand, which says neither its epochs nor which of its samples are running. False for an agent's."""

    started: float
    """When it was first kept, in seconds since the epoch: as its eval registered the task, or as the first of its calls ended."""

    last_call: float | None
    """When a call of it last ended, in seconds since the epoch; None while none has."""

    calls: int
    """How many of its calls ended."""

    rejected: int
    """How many of those the Calls chart counts as rejects."""

    terminated: int
    """How many of those the Calls chart counts as terminates."""

    errors: int
    """How many of those the Calls chart counts as errors."""

    samples_seen: int
    """For an eval's, how many runs of its samples had a call end, a sample once for each epoch of it. Where `recounted`, one whose row made way and then had another call is in it twice. 0 for an agent's."""

    recounted: bool
    """Whether a row of one of its samples made way for others, so that `samples_seen` may count a run twice."""

    samples: int | None
    """For an eval's, how many samples its task has, as last read while the server held the task; None until it is read, and for an agent's."""

    epochs: int | None
    """For an eval's, how many epochs it runs each sample, as last read while the server held its registration; None for a task registered beforehand, which doesn't say, and for an agent's."""


@dataclass(frozen=True)
class SessionRow:
    """A session as it is at one moment."""

    seen: SeenSession

    in_progress: int
    """For an eval's, how many runs of its samples the server counts as in progress, and 0 once it no longer holds the registration; for one whose task was registered beforehand, whose runs the server doesn't count, how many of its calls await their reply from the provider. For an agent's, how many of its calls await their reply from the provider."""

    registered: bool
    """Whether the server still holds the registration of an eval's task. False for a task registered beforehand, and for an agent's."""

    @property
    def standing(self) -> int:
        """How much the server still holds of it: 2 with anything in progress, 1 with nothing in progress while its eval's registration is still held, and 0 with neither."""
        if self.in_progress > 0:
            return 2
        return 1 if self.registered else 0


class Sessions:
    """The sessions the server has judged calls for, each with its totals, for the health UI's Sessions page.

    An eval's session is kept from when the eval registers its task, or from the first of its calls to end, whichever is first; an agent's from the first of its calls to end. Its totals are added to as each later call ends, where the call is counted for the health UI's Calls chart.

    It is told a call's run and sample, and keeps of them only what `SeenSession` holds. An eval's id and task are held as a digest it is found by, and a session's name as the key the server has for its run, and neither is read out.

    Its memory is bounded: `capacity` rows of each kind, each a fixed number of counts and short checked strings. Where a kind is full, a new session takes the place of one with nothing in progress whose registration the server no longer holds, the one longest without a call first, a session that has had no call counted from when it started. Where there is none such, one that is still registered and has nothing in progress makes way, and only where every session has something in progress does the one longest without a call among them. So an eval that finished makes way before one that is setting up, and that before one that is running, and neither kind pushes out the other. Each session that made way is handed over by `taken`, so that what is kept of its samples can go with it.

    Counting a call is a lookup and a few additions, with nothing awaited and no lock, and nothing in it can raise. Making way is more, and happens only as a session is first kept while its kind is full, never for a later call of a session kept: it reads what the server holds now, once, which is a pass over the kind's `capacity` sessions and, for an eval's session only, over the registrations kept, still with nothing awaited. An agent's session making way reads no registration, so it takes no longer however many tasks evals have registered. It takes no longer however many calls await a reply, or however many evals they are of: the server counts those by whose they are as each begins and ends, and a session's count is looked up. For that, the session of an eval whose task was registered beforehand also holds the eval's id, where it is `MAX_HELD_ID` characters at most; a session with a longer id reads as having no call in progress.
    """

    def __init__(
        self,
        files: Mapping[str, FileTask] | None = None,
        capacity: int = MAX_SESSIONS,
        *,
        live: Live | None = None,
        wall: Callable[[], float] = time.time,
        since: float | None = None,
    ) -> None:
        """Start keeping now, with nothing kept.

        Args:
            files: The tasks registered beforehand, by name.
            capacity: The most sessions of each kind held, 1 at least.
            live: Reads what the server holds now, to tell which sessions have something in progress or are still registered when one must make way. None where nothing is held.
            wall: The wall clock, in seconds since the epoch.
            since: When keeping began, where the caller read the clock itself so that all it keeps began at one instant; None to read it now.

        Raises:
            ValueError: If `capacity` is less than 1.
        """
        if capacity < 1:
            raise ValueError("A kind of session needs room for one at least.")
        self._files: Mapping[str, FileTask] = files if files is not None else {}
        self._live = live
        self._taken: list[int] = []
        self._wall = wall
        self._since = wall() if since is None else since
        self._capacity = capacity
        self._kept: dict[SessionKind, OrderedDict[str, SeenSession]] = {
            "eval": OrderedDict(),
            "agent": OrderedDict(),
        }
        self._total = 0
        self._digests = KeptDigests()
        # whose each session of a task registered beforehand is, as the
        # server counts the calls awaiting a reply by: the eval's id and the
        # task's name, for an id of `MAX_HELD_ID` characters at most
        self._evals: dict[str, tuple[str, str]] = {}

    @property
    def since(self) -> float:
        """When keeping began, in seconds since the epoch."""
        return self._since

    @property
    def capacity(self) -> int:
        """The most sessions of each kind held."""
        return self._capacity

    @property
    def total(self) -> int:
        """How many sessions have been kept since keeping began, those no longer held among them. One that made way and then had another call is counted again."""
        return self._total

    async def registered(self, eval_id: str, task: str) -> None:
        """Keep the session of an eval that registered a task, if it isn't kept already.

        Args:
            eval_id: The eval's id.
            task: The task's name.
        """
        key = name_digest(eval_id, task)
        if key not in self._kept["eval"]:
            await self._keep("eval", key, self._eval(eval_id, task))

    async def ended(
        self,
        run: str | None,
        sample: InspectSample | None,
        mark: CallMark | None,
        *,
        new_sample: bool = False,
    ) -> int | None:
        """Count a call that ended now in its session's totals.

        Args:
            run: The server's key for the call's run, or None where the call ended before it was known.
            sample: The sample an eval named, from a header that passed its check, or None for a call no eval names.
            mark: What the Calls chart counts the call under, where it counts it under more than the calls.
            new_sample: Whether the call is the first to be counted of its sample.

        Returns:
            The session's number, or None for a call that is no session's: one refused before the server could tell whose it was.
        """
        found = self._find(run, sample)
        if found is None:
            return None
        kind, key = found
        kept = self._kept[kind].get(key)
        if kept is None:
            made = await self._make(kind, key, sample)
            if made is None:
                return None
            kept = made
        self._kept[kind][key] = replace(
            kept,
            last_call=self._wall(),
            calls=kept.calls + 1,
            rejected=kept.rejected + (mark == "reject"),
            terminated=kept.terminated + (mark == "terminate"),
            errors=kept.errors + (mark == "errors"),
            samples_seen=kept.samples_seen + new_sample,
        )
        # so that the newest is the one just counted
        self._kept[kind].move_to_end(key)
        await self._make_way(kind)
        return kept.number

    def sample_made_way(self, number: int) -> None:
        """Note that a row of one of a session's samples made way for others, so that its count of them may no longer be exact.

        Args:
            number: The session's number.
        """
        for key, seen in self._kept["eval"].items():
            if seen.number == number:
                self._kept["eval"][key] = replace(seen, recounted=True)
                return

    def taken(self) -> list[int]:
        """The number of each session that made way since this was last asked, each handed over once."""
        taken, self._taken = self._taken, []
        return taken

    def number_of(self, run: str | None, sample: InspectSample | None) -> int | None:
        """The number of the session a call is of, if it is kept: nothing is made, counted or renewed."""
        found = self._find(run, sample)
        if found is None:
            return None
        kept = self._kept[found[0]].get(found[1])
        return kept.number if kept is not None else None

    def read(
        self,
        kept: Sequence[KeptTask] = (),
        awaiting_reply: HeldCounts = NONE_HELD,
    ) -> list[SessionRow]:
        """The sessions held, the one that started latest first, each as it is now.

        Args:
            kept: The tasks evals registered that the server holds now, from which an eval's session takes its samples in progress, and how many samples and epochs its task has. Those are kept with the session, so that they still read once the registration is gone.
            awaiting_reply: How many calls await their reply from the provider, by whose they are.
        """
        rows = [
            *self._rows("eval", kept, awaiting_reply),
            *self._rows("agent", kept, awaiting_reply),
        ]
        return sorted(rows, key=lambda row: row.seen.number, reverse=True)

    def _rows(
        self,
        kind: SessionKind,
        kept: Sequence[KeptTask],
        awaiting_reply: HeldCounts,
    ) -> list[SessionRow]:
        if kind == "agent":
            return [
                SessionRow(seen, awaiting_reply.runs.get(key, 0), registered=False)
                for key, seen in self._kept[kind].items()
            ]
        registered = self._digests.read(kept)
        rows: list[SessionRow] = []
        for key, seen in list(self._kept[kind].items()):
            task = registered.get(key)
            if task is not None:
                seen = replace(
                    seen,
                    samples=len(task.registered.sample_ids),
                    epochs=task.registered.registration.epochs,
                )
                self._kept[kind][key] = seen
            in_progress = self._in_progress(key, seen, task, awaiting_reply)
            rows.append(SessionRow(seen, in_progress, registered=task is not None))
        return rows

    def _in_progress(
        self,
        key: str,
        seen: SeenSession,
        task: KeptTask | None,
        awaiting_reply: HeldCounts,
    ) -> int:
        if seen.kind == "agent":
            return awaiting_reply.runs.get(key, 0)
        if seen.from_file:
            # looked up, so that it takes no longer however many evals
            # have a call awaiting its reply
            whose = self._evals.get(key)
            return awaiting_reply.tasks.get(whose, 0) if whose is not None else 0
        return task.registered.in_progress if task is not None else 0

    def find(
        self,
        number: int,
        kept: Sequence[KeptTask] = (),
        awaiting_reply: HeldCounts = NONE_HELD,
    ) -> SessionRow | None:
        """The session of a number as it is now, or None if it isn't held."""
        for row in self.read(kept, awaiting_reply):
            if row.seen.number == number:
                return row
        return None

    def _find(
        self, run: str | None, sample: InspectSample | None
    ) -> tuple[SessionKind, str] | None:
        if sample is not None:
            return "eval", name_digest(sample.eval_id, sample.task)
        # a call no eval's checked header names is only ever an agent's,
        # whatever its run is called
        if run is None or run_name(run, None) is None:
            return None
        return "agent", run

    async def _make(
        self, kind: SessionKind, key: str, sample: InspectSample | None
    ) -> SeenSession | None:
        if sample is not None:
            return await self._keep(kind, key, self._eval(sample.eval_id, sample.task))
        name = run_name(key, None)
        if name is None:
            return None
        return await self._keep(
            kind,
            key,
            self._new(
                "agent", name.named_by, name.session, None, None, from_file=False
            ),
        )

    def _eval(self, eval_id: str, task: str) -> SeenSession:
        file = self._files.get(task)
        seen = self._new(
            "eval",
            "eval",
            None,
            plain_id(eval_id),
            task_name(task),
            from_file=file is not None,
        )
        if file is None:
            return seen
        if len(eval_id) <= MAX_HELD_ID:
            self._evals[name_digest(eval_id, task)] = (eval_id, task)
        return replace(seen, samples=len(file.samples))

    def _new(
        self,
        kind: SessionKind,
        named_by: NamedBy,
        session: str | None,
        eval_id: str | None,
        task: str | None,
        *,
        from_file: bool,
    ) -> SeenSession:
        self._total += 1
        return SeenSession(
            number=self._total,
            kind=kind,
            named_by=named_by,
            session=session,
            eval_id=eval_id,
            task=task,
            from_file=from_file,
            started=self._wall(),
            last_call=None,
            calls=0,
            rejected=0,
            terminated=0,
            errors=0,
            samples_seen=0,
            recounted=False,
            samples=None,
            epochs=None,
        )

    async def _keep(
        self, kind: SessionKind, key: str, seen: SeenSession
    ) -> SeenSession:
        self._kept[kind][key] = seen
        await self._make_way(kind)
        return seen

    async def _make_way(self, kind: SessionKind) -> None:
        kept = self._kept[kind]
        if len(kept) <= self._capacity:
            return
        # read once, however many make way: one does, as each is kept by itself
        # an agent's session is of no registration, so those are read only
        # where an eval's session makes way
        held: Sequence[KeptTask] = ()
        awaiting_reply = NONE_HELD
        if self._live is not None:
            kept_tasks, held_counts = self._live
            if kind == "eval":
                held = await kept_tasks()
            awaiting_reply = await held_counts()
        registered = self._digests.read(held) if kind == "eval" else {}
        while len(kept) > self._capacity:
            # the newest is the one just kept or counted, and stays
            newest = next(reversed(kept))
            # Only what the choice is made by is worked out: how much the
            # server still holds of each (`SessionRow.standing`) and when it
            # last had a call. No row is built and no session is written
            # to, as this runs where a call ends.
            chosen: tuple[tuple[int, tuple[float, int]], str] | None = None
            for key, seen in kept.items():
                if key == newest:
                    continue
                task = registered.get(key)
                if self._in_progress(key, seen, task, awaiting_reply) > 0:
                    standing = 2
                else:
                    standing = 1 if task is not None else 0
                order = (standing, _last_active(seen))
                if chosen is None or order < chosen[0]:
                    chosen = (order, key)
            if chosen is None:
                return
            key = chosen[1]
            self._taken.append(kept.pop(key).number)
            self._evals.pop(key, None)


def _last_active(seen: SeenSession) -> tuple[float, int]:
    # one that has had no call is counted from when it started; the number
    # tells apart two of the same moment, the earlier session first
    at = seen.last_call if seen.last_call is not None else seen.started
    return at, seen.number
