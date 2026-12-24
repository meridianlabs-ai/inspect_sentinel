import hashlib
import time
from collections import Counter, OrderedDict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Final, Literal

from .._context import InspectSample
from ._registration import FileTask
from ._state import KeptTask
from ._ui_calls import CallMark
from ._ui_recent import plain_id
from ._ui_runs import NamedBy, run_name
from ._ui_tasks import task_name

MAX_SESSIONS: Final = 250
"""How many sessions of each kind are kept: an eval's make way only for an eval's, and an agent's only for an agent's."""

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
    """Whether an eval's task is one registered beforehand, whose runs the server doesn't count. False for an agent's."""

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
    """For an eval's, how many of its samples had a call end; a sample whose row made way and then had another call is counted again. 0 for an agent's."""

    samples: int | None
    """For an eval's, how many samples its task has, as last read while the server held the task; None until it is read, and for an agent's."""

    epochs: int | None
    """For an eval's, how many epochs it runs each sample, as last read while the server held its registration; None for a task registered beforehand, which doesn't say, and for an agent's."""


@dataclass(frozen=True)
class SessionRow:
    """A session as it is at one moment."""

    seen: SeenSession

    in_progress: int | None
    """For an eval's, how many runs of its samples the server counts as in progress, 0 once it no longer holds the registration, and None for a task registered beforehand, whose runs it doesn't count. For an agent's, how many of its calls await their reply from the provider."""


class Sessions:
    """The sessions the server has judged calls for, each with its totals, for the health UI's Sessions page.

    An eval's session is kept from when the eval registers its task, or from the first of its calls to end, whichever is first; an agent's from the first of its calls to end. Its totals are added to as each later call ends, where the call is counted for the health UI's Calls chart.

    It is told a call's run and sample, and keeps of them only what `SeenSession` holds. An eval's id and task are held as a digest it is found by, and a session's name as the key the server has for its run, and neither is read out.

    Its memory is bounded: `capacity` rows of each kind, each a fixed number of counts and short checked strings. Where a kind is full, a new session takes the place of one that has had no call, the oldest first, and otherwise of the one longest without a call. So tasks registered and never run don't push out an eval that is running, and neither kind pushes out the other. Counting a call is a lookup and a few additions, with nothing awaited and no lock, and nothing in it can raise.
    """

    def __init__(
        self,
        files: Mapping[str, FileTask] | None = None,
        capacity: int = MAX_SESSIONS,
        *,
        wall: Callable[[], float] = time.time,
    ) -> None:
        """Start keeping now, with nothing kept.

        Args:
            files: The tasks registered beforehand, by name.
            capacity: The most sessions of each kind held.
            wall: The wall clock, in seconds since the epoch.
        """
        self._files: Mapping[str, FileTask] = files if files is not None else {}
        self._wall = wall
        self._since = wall()
        self._capacity = capacity
        self._kept: dict[SessionKind, OrderedDict[str, SeenSession]] = {
            "eval": OrderedDict(),
            "agent": OrderedDict(),
        }
        self._total = 0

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

    def registered(self, eval_id: str, task: str) -> None:
        """Keep the session of an eval that registered a task, if it isn't kept already.

        Args:
            eval_id: The eval's id.
            task: The task's name.
        """
        key = _eval_key(eval_id, task)
        if key not in self._kept["eval"]:
            self._keep("eval", key, self._eval(eval_id, task))

    def ended(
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
            made = self._make(kind, key, sample)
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
        # the one longest without a call is at the front
        self._kept[kind].move_to_end(key)
        self._make_way(kind)
        return kept.number

    def number_of(self, run: str | None, sample: InspectSample | None) -> int | None:
        """The number of the session a call is of, if it is kept: nothing is made, counted or renewed."""
        found = self._find(run, sample)
        if found is None:
            return None
        kept = self._kept[found[0]].get(found[1])
        return kept.number if kept is not None else None

    def read(
        self, kept: Sequence[KeptTask] = (), awaiting_reply: Sequence[str] = ()
    ) -> list[SessionRow]:
        """The sessions held, the one that started latest first, each as it is now.

        Args:
            kept: The tasks evals registered that the server holds now, from which an eval's session takes its samples in progress, and how many samples and epochs its task has. Those are kept with the session, so that they still read once the registration is gone.
            awaiting_reply: The run of each call no eval names that awaits its reply from the provider.
        """
        registered = {_eval_key(task.eval_id, task.task): task for task in kept}
        waiting = Counter(awaiting_reply)
        rows: list[SessionRow] = []
        for key, seen in list(self._kept["eval"].items()):
            task = registered.get(key)
            if task is not None:
                seen = replace(
                    seen,
                    samples=len(task.registered.sample_ids),
                    epochs=task.registered.registration.epochs,
                )
                self._kept["eval"][key] = seen
            if seen.from_file:
                in_progress = None
            else:
                in_progress = task.registered.in_progress if task is not None else 0
            rows.append(SessionRow(seen, in_progress))
        rows.extend(
            SessionRow(seen, waiting[key]) for key, seen in self._kept["agent"].items()
        )
        return sorted(rows, key=lambda row: row.seen.number, reverse=True)

    def find(
        self,
        number: int,
        kept: Sequence[KeptTask] = (),
        awaiting_reply: Sequence[str] = (),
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
            return "eval", _eval_key(sample.eval_id, sample.task)
        # a call no eval's checked header names is only ever an agent's,
        # whatever its run is called
        if run is None or run_name(run, None) is None:
            return None
        return "agent", run

    def _make(
        self, kind: SessionKind, key: str, sample: InspectSample | None
    ) -> SeenSession | None:
        if sample is not None:
            return self._keep(kind, key, self._eval(sample.eval_id, sample.task))
        name = run_name(key, None)
        if name is None:
            return None
        return self._keep(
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
            samples=None,
            epochs=None,
        )

    def _keep(self, kind: SessionKind, key: str, seen: SeenSession) -> SeenSession:
        self._kept[kind][key] = seen
        self._make_way(kind)
        return seen

    def _make_way(self, kind: SessionKind) -> None:
        kept = self._kept[kind]
        while len(kept) > self._capacity:
            # the newest is the one just kept or counted, and stays
            newest = next(reversed(kept))
            unused = next(
                (
                    key
                    for key, seen in kept.items()
                    if seen.calls == 0 and key != newest
                ),
                None,
            )
            if unused is not None:
                del kept[unused]
            else:
                kept.popitem(last=False)


def _eval_key(eval_id: str, task: str) -> str:
    # a digest, so that what is held of a name an eval chose is of one size
    return hashlib.sha256(f"{len(eval_id)}:{eval_id}{task}".encode()).hexdigest()
