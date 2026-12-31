import time
from collections.abc import Callable, Collection, Mapping
from dataclasses import dataclass, field
from typing import Literal, Protocol

import anyio

Saved = Literal["saved", "noted", "lost"]
"""What became of a turn's save. `saved`: its documents were written and the group let go. `noted`: a note was left that the turn hasn't applied, so nothing was written and the turn still has the group. `lost`: the call no longer has the group, so nothing was written."""


@dataclass(frozen=True)
class Kept:
    """What a store keeps of a group, as one moment finds it."""

    documents: dict[str, str]
    """The group's documents that were asked for, each as the JSON it was saved as, by name."""

    notes: list[str]
    """The notes left on the group since it was last saved, in the order they were left."""

    line: list[str]
    """The calls that have the group or wait for it, in the order they asked."""


class StateStore(Protocol):
    """Where a sidecar's state is kept: named documents of JSON in groups, with the little that is needed to change a group one call at a time. It knows nothing of what a group or a document holds.

    One call has a group at a time, its turn, and the others wait in the order they asked. A turn reads the documents it needs, and saves those it changed in one step, which lets the group go. A note is left on a group without a turn, by what must not wait for one. A save fails while a note is left that the turn hasn't applied, so no turn writes over what a note says.

    A group is kept for as long as its last save said, counted again from each read that renews it, and for as long as a call has it or waits for it. Every method is one step: nothing another call does comes between its parts.
    """

    async def read(
        self,
        group: str,
        documents: Collection[str] | None = None,
        *,
        renew: bool = False,
    ) -> Kept:
        """Give what is kept of a group. A group nothing is kept of has no documents, no notes and nobody in line.

        Args:
            group: The group.
            documents: The names of the documents wanted, or None for all of them. One the group doesn't have is left out.
            renew: Whether the time the group is kept is counted again from now.
        """
        ...

    async def take(self, group: str, call: str) -> bool:
        """Take a group for a call's turn, or add the call to those waiting for it.

        Args:
            group: The group.
            call: What names the taking, which no other taking of the group is named. A call already in line keeps its place.

        Returns:
            Whether the call has the group now.
        """
        ...

    async def taken(self, group: str, call: str) -> None:
        """Wait until a call that is in line for a group has it.

        Raises:
            LookupError: If the call isn't in line for the group.
        """
        ...

    async def renew(self, group: str, call: str) -> list[str] | None:
        """Keep a group taken, and give the notes left on it since it was last saved, in the order they were left. None if the call doesn't have the group, or no longer has it."""
        ...

    async def save(
        self,
        group: str,
        call: str,
        documents: Mapping[str, str | None],
        *,
        applied: int,
        keep: float | None,
    ) -> Saved:
        """Write a turn's documents and let the group go, if the call still has it and has applied every note left on it. The notes are then dropped, since the documents say what they said.

        Args:
            group: The group.
            call: The call whose turn it is.
            documents: The documents to write, each as JSON, by name, or None for one to drop. A document not named is left as it is.
            applied: How many of the group's notes the documents were written with, in the order they were left.
            keep: How long the group is kept from now, in seconds, or None to keep it until a later save says otherwise.

        Returns:
            What became of the save.
        """
        ...

    async def leave(self, group: str, call: str) -> None:
        """Let a group go with nothing written, or give up a place in line for it. A call that neither has the group nor waits for it changes nothing."""
        ...

    async def note(
        self, group: str, kind: str, note: str, *, keep: float | None
    ) -> bool:
        """Leave a note on a group, whoever has it. Only the first note of a kind is kept, for as long as the group is: a later one says nothing the first didn't.

        Args:
            group: The group.
            kind: What tells the note from those that say something else.
            note: The note, as JSON.
            keep: How long the group is kept from now, in seconds, or None for no limit, where nothing was kept of it. A group already kept is renewed, as a read renews it.

        Returns:
            Whether it was the first note of its kind left on the group.
        """
        ...

    async def point(self, key: str, group: str, *, keep: float | None) -> None:
        """Keep which group a key is of, in place of any it was of before.

        Args:
            key: The key.
            group: The group it is of.
            keep: How long that is kept from now, in seconds, or None for no limit.
        """
        ...

    async def find(self, key: str) -> str | None:
        """The group a key is of, or None if none is kept for it."""
        ...

    async def enlist(self, name: str, entry: str, *, keep: float | None) -> None:
        """Add an entry to a named list. An entry already on it keeps its place, and is kept from now.

        Args:
            name: The list.
            entry: The entry.
            keep: How long the entry is kept from now, in seconds, or None for no limit.
        """
        ...

    async def unlist(self, name: str, entry: str) -> None:
        """Take an entry off a named list. One that isn't on it changes nothing."""
        ...

    async def listed(self, name: str) -> list[str]:
        """The entries of a named list, in the order they were first added."""
        ...

    async def sweep(self) -> None:
        """Drop whatever is no longer kept. A store that does so by itself does nothing here."""
        ...


@dataclass
class _Waiting:
    call: str
    first: anyio.Event = field(default_factory=anyio.Event)


@dataclass
class _Group:
    documents: dict[str, str] = field(default_factory=dict[str, str])
    notes: list[str] = field(default_factory=list[str])
    # every kind of note left on it, those since saved included
    kinds: set[str] = field(default_factory=set[str])
    # the first has it
    line: list[_Waiting] = field(default_factory=list[_Waiting])
    # how long it is kept from when it was last named: no time, until
    # something is saved or noted
    keep: float | None = 0.0
    # when it is dropped, unless a call has it or waits for it
    until: float | None = 0.0


class MemoryStore:
    """A `StateStore` in this process's memory, for a sidecar that shares its state with no other. It keeps the JSON it is given, so nothing read from it is an object anything else holds. A turn never runs out: a process that stops takes its turns with it."""

    def __init__(self, clock: Callable[[], float] = time.monotonic) -> None:
        """Make an empty store.

        Args:
            clock: What tells the time, in seconds, for what is kept only so long.
        """
        self._clock = clock
        self._groups: dict[str, _Group] = {}
        self._points: dict[str, tuple[str, float | None]] = {}
        self._lists: dict[str, dict[str, float | None]] = {}

    async def read(
        self,
        group: str,
        documents: Collection[str] | None = None,
        *,
        renew: bool = False,
    ) -> Kept:
        kept = self._kept(group)
        if kept is None:
            return Kept({}, [], [])
        if renew:
            kept.until = self._until(kept.keep)
        return Kept(
            {
                name: document
                for name, document in kept.documents.items()
                if documents is None or name in documents
            },
            list(kept.notes),
            [waiting.call for waiting in kept.line],
        )

    async def take(self, group: str, call: str) -> bool:
        kept = self._kept(group)
        if kept is None:
            # kept by its line alone, until something is saved or noted
            kept = self._groups[group] = _Group()
        if all(waiting.call != call for waiting in kept.line):
            kept.line.append(_Waiting(call))
        return kept.line[0].call == call

    async def taken(self, group: str, call: str) -> None:
        kept = self._kept(group)
        line = kept.line if kept is not None else []
        mine = next((waiting for waiting in line if waiting.call == call), None)
        if mine is None:
            raise LookupError(
                f"The call {call!r} is not in line for the group {group!r}."
            )
        if line[0] is not mine:
            await mine.first.wait()

    async def renew(self, group: str, call: str) -> list[str] | None:
        kept = self._held(group, call)
        return list(kept.notes) if kept is not None else None

    async def save(
        self,
        group: str,
        call: str,
        documents: Mapping[str, str | None],
        *,
        applied: int,
        keep: float | None,
    ) -> Saved:
        kept = self._held(group, call)
        if kept is None:
            return "lost"
        if applied != len(kept.notes):
            return "noted"
        for name, document in documents.items():
            if document is None:
                kept.documents.pop(name, None)
            else:
                kept.documents[name] = document
        kept.notes.clear()
        kept.keep, kept.until = keep, self._until(keep)
        self._let_go(kept, call)
        return "saved"

    async def leave(self, group: str, call: str) -> None:
        kept = self._kept(group)
        if kept is not None:
            self._let_go(kept, call)

    async def note(
        self, group: str, kind: str, note: str, *, keep: float | None
    ) -> bool:
        kept = self._kept(group)
        if kept is None:
            kept = self._groups[group] = _Group()
        if not kept.documents and not kept.kinds:
            # nothing was kept of it, but for a call's place in line
            kept.keep = keep
        kept.until = self._until(kept.keep)
        if kind in kept.kinds:
            return False
        kept.kinds.add(kind)
        kept.notes.append(note)
        return True

    async def point(self, key: str, group: str, *, keep: float | None) -> None:
        self._points[key] = (group, self._until(keep))

    async def find(self, key: str) -> str | None:
        kept = self._points.get(key)
        if kept is None:
            return None
        group, until = kept
        if self._past(until):
            del self._points[key]
            return None
        return group

    async def enlist(self, name: str, entry: str, *, keep: float | None) -> None:
        self._lists.setdefault(name, {})[entry] = self._until(keep)

    async def unlist(self, name: str, entry: str) -> None:
        entries = self._lists.get(name)
        if entries is not None:
            entries.pop(entry, None)
            if not entries:
                del self._lists[name]

    async def listed(self, name: str) -> list[str]:
        entries = self._lists.get(name, {})
        for entry in [entry for entry, until in entries.items() if self._past(until)]:
            del entries[entry]
        if not entries:
            self._lists.pop(name, None)
        return list(entries)

    async def sweep(self) -> None:
        for group in list(self._groups):
            self._kept(group)
        for key in list(self._points):
            await self.find(key)
        for name in list(self._lists):
            await self.listed(name)

    def _until(self, keep: float | None) -> float | None:
        return None if keep is None else self._clock() + keep

    def _past(self, until: float | None) -> bool:
        return until is not None and self._clock() >= until

    def _kept(self, group: str) -> _Group | None:
        # the group, unless nothing is kept of it any more
        kept = self._groups.get(group)
        if kept is not None and not kept.line and self._past(kept.until):
            del self._groups[group]
            return None
        return kept

    def _held(self, group: str, call: str) -> _Group | None:
        # the group, if the call has it
        kept = self._kept(group)
        if kept is None or not kept.line or kept.line[0].call != call:
            return None
        return kept

    def _let_go(self, kept: _Group, call: str) -> None:
        leaving = next((each for each in kept.line if each.call == call), None)
        if leaving is None:
            return
        had_it = kept.line[0] is leaving
        kept.line.remove(leaving)
        if had_it and kept.line:
            kept.line[0].first.set()
