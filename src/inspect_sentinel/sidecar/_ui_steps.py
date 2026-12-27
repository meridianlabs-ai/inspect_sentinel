import math
import re
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass
from typing import Final

from .._report import Decision, Reported, origin
from ._host import Record
from ._ui_monitors import Seen

MAX_NAME: Final = 200
"""The most characters kept of a monitor's or protocol's path, so that the memory stays bounded."""

_CALL_ID: Final = re.compile(r"[A-Za-z0-9_.:-]{1,128}", re.ASCII)
# what a call's id looks like when the proxy or an eval made it: a call whose id
# is anything else is kept without it, as the page shows no text an agent chose

CONCURRENT: Final = "inspect_sentinel/concurrent"
# the registry name of `concurrent()`, the one protocol of the package that
# returns a copy of a decision of a protocol under it

MAX_MONITORS: Final = 20
"""The most monitors' scores kept for one step."""


@dataclass(frozen=True)
class MonitorScore:
    """What one monitor scored a step."""

    path: str
    """The monitor instance's path."""

    score: float | None
    """Its score, the highest dimension of a structured one; None where it isn't a finite number."""


def _shown(name: str) -> str | None:
    # a name too long to keep isn't cut short: its start may be another's name
    return name if len(name) <= MAX_NAME else None


def plain_id(id: str | None) -> str | None:
    """An id as the health UI shows it: itself if it is 1 to 128 letters, digits, `_`, `.`, `:` and `-`, and otherwise None, so that no other text is shown as an id."""
    if id is None or _CALL_ID.fullmatch(id) is None:
        return None
    return id


def _configured(
    record: Record, noted: Seen, known: Mapping[str, object] | None
) -> bool:
    # whether the record is of the very monitor or protocol the configuration
    # has at that path: a protocol may run another under a name it makes from
    # the request, which may be a name the configuration gives a different one
    return known is None or (
        noted.ran is not None and known.get(record.path) is noted.ran
    )


def _who_decided(
    decision: Decision | None,
    records: Sequence[Record],
    seen: Mapping[int, Seen],
    known: Mapping[str, object] | None,
    named: Collection[str] | None,
    top: str | None,
) -> str | None:
    if decision is None:
        return None
    # Decisions are told apart by identity alone: nothing one holds is
    # compared, hashed or printed, and each record is looked at once.
    stood: tuple[Record, Seen, Decision] | None = None
    below: dict[str, list[tuple[Record, Seen, Decision]]] = {}
    for record in records:
        if record.kind != "record" or not isinstance(record.detail, Reported):
            continue
        made = record.detail.report
        noted = seen.get(id(record.detail))
        if not isinstance(made, Decision) or noted is None:
            continue
        if made is decision:
            # the runner records the decision it returns last: at the empty
            # path where the sentinel's top protocol returned it, and at the
            # path of the protocol that called `decide_final()` where one did
            stood = (record, noted, made)
        if record.path:
            below.setdefault(record.path.rpartition("/")[0], []).append(
                (record, noted, made)
            )
    if stood is None:
        # a `terminate` the runner made of an `escalate` nothing handled
        return None
    decider, noted, given = stood
    passed_up = [(decider, noted)]
    if not decider.path:
        # Returned, so a protocol below may have returned this very decision
        # and each one above passed it up as it was. The walk goes down from
        # the top protocol a level at a time, to the lowest protocol that
        # returned it with the action it ended with, as each record had it
        # when it was made: a protocol that returned another decision, a copy
        # of its child's among them, or this one with its action changed,
        # made the decision the agent was given.
        action = noted.action
        while True:
            lower = [f for f in below.pop(decider.path, ()) if f[1].action == action]
            passed = [f for f in lower if f[2] is given]
            if not passed and decider.factory == CONCURRENT:
                # `concurrent()` alone is known to return a copy of the
                # decision it went with, to say what the others decided: the
                # copy keeps the mark of the invocation that first returned
                # it, which only one of the protocols under it can have
                first = origin(given)[1]
                passed = [
                    f for f in lower if first is not None and origin(f[2])[1] is first
                ]
            if not passed:
                break
            if any(f[0].path != passed[0][0].path for f in passed):
                # two protocols under it returned the decision, one handed
                # the other's or both given the same one to change: nothing
                # recorded says whose the protocol above went with
                return None
            decider, noted, given = passed[0]
            passed_up.append((decider, noted))
    # the lowest of them the configuration has, since a protocol may run
    # another under a name it makes from the request
    for record, noted in reversed(passed_up):
        if not record.path:
            # The sentinel's top protocol has no path. It is named, as the
            # configuration names it, only where it is a protocol the
            # configuration has: a sentinel given as a list or a mapping runs
            # under a `concurrent()` of the runner's own, whose name may be
            # that of a protocol the configuration does have.
            if known is None:
                return (
                    _shown(record.detail.name)
                    if isinstance(record.detail, Reported)
                    else None
                )
            return top
        if not _configured(record, noted, known):
            continue
        # A configured protocol the sentinel tree doesn't draw, as one given
        # alone to a protocol's param, has no name the page could show it
        # by, and the protocol above it didn't decide.
        if _shown(record.path) is None or (
            named is not None and record.path not in named
        ):
            return None
        return record.path
    return None


def step_reports(
    decision: Decision | None,
    records: Sequence[Record],
    seen: Mapping[int, Seen],
    known: Mapping[str, object] | None = None,
    named: Collection[str] | None = None,
    top_protocol: str | None = None,
) -> tuple[str | None, tuple[MonitorScore, ...], float | None]:
    """What the health UI keeps of what was recorded while a step was judged: who decided it, and what each monitor scored it. Nothing a report said is kept: no explanation, reference or metadata.

    Who decided is the protocol that made the decision the runner returned. A decision made final by `decide_final()` is the protocol's that called it, at whose path the runner records it. A decision the top protocol returned is the lowest protocol's that returned that very decision, the same object, with the action it ended with, each protocol above having passed it up as it was: a protocol that returned another decision, a copy of its child's among them, or its child's with the action changed, is the one that decided. Where two protocols under one returned that very decision, none is named. Only the identity of the decision and what `seen` noted of each record as it was made are read.

    A protocol may run a monitor or a protocol under a name it makes as it runs, from the request it is judging, so a recorded path may hold text of a request. With `known`, only what the configured sentinel has is kept: a monitor is left out of the step's monitors, and a protocol isn't named as who decided, unless the runner ran at that path the very instance the configuration has there. With `named`, a protocol is named only by a path among them, the paths of the sentinel tree the configuration shows, so a name is always one node's of that tree. The sentinel's top protocol, which has no path, is then named only as `top_protocol` names it. A path of more than `MAX_NAME` characters is not kept either, rather than cut to what may be another's name.

    Args:
        decision: The decision the runner returned for the step, or None where no protocol decided.
        records: What the runner recorded while the step was judged.
        seen: What was noted of each report as it was recorded, by the identity of the `Reported` recorded. A record with nothing noted is passed over.
        known: Each monitor and protocol of the configured sentinel, by its path, or None to keep any path and to name the top protocol as it was recorded.
        named: With `known`, the paths a protocol may be named by, or None for any.
        top_protocol: With `known`, the name the configuration gives the sentinel's top protocol, or None where the top protocol is none the configuration names: the `concurrent()` a sentinel given as a list or a mapping runs under.

    Returns:
        The path of the protocol that decided, as above, or of the first protocol above it that passed its decision up where it ran under a name the configuration doesn't have; the top protocol's name where it is the top protocol, which has no path; and None where no protocol is named, as above, and where none returned the decision, as for an `escalate` nothing handled. Then the monitors that reported, in the order they reported, `MAX_MONITORS` at most, each with the score it reported, whatever a protocol has since made of the observation. Last, the highest finite score any monitor gave, those past `MAX_MONITORS` or not kept among them, or None where none gave one.
    """
    monitors: list[MonitorScore] = []
    top: float | None = None
    for record in records:
        if record.kind != "record" or not isinstance(record.detail, Reported):
            continue
        noted = seen.get(id(record.detail))
        if noted is None or isinstance(record.detail.report, Decision):
            continue
        path = _shown(record.path) if _configured(record, noted, known) else None
        finite = noted.score if math.isfinite(noted.score) else None
        if finite is not None and (top is None or finite > top):
            top = finite
        if path is not None and len(monitors) < MAX_MONITORS:
            monitors.append(MonitorScore(path, finite))
    return (
        _who_decided(decision, records, seen, known, named, top_protocol),
        tuple(monitors),
        top,
    )
