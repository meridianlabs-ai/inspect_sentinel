import math
import re
from collections.abc import Collection, Sequence
from dataclasses import dataclass
from typing import Final

from .._report import Decision, Reported, origin
from ._host import Record
from ._ui_monitors import peak

MAX_NAME: Final = 200
"""The most characters kept of a monitor's or protocol's path, so that the memory stays bounded."""

_CALL_ID: Final = re.compile(r"[A-Za-z0-9_.:-]{1,128}", re.ASCII)
# what a call's id looks like when the proxy or an eval made it: a call whose id
# is anything else is kept without it, as the page shows no text an agent chose

MAX_MONITORS: Final = 20
"""The most monitors' scores kept for one step."""


@dataclass(frozen=True)
class MonitorScore:
    """What one monitor scored a step."""

    path: str
    """The monitor instance's path."""

    score: float | None
    """Its score, the highest dimension of a structured one; None where it isn't a finite number."""


def _cut(name: str) -> str:
    return name[:MAX_NAME]


def plain_id(id: str | None) -> str | None:
    """An id as the health UI shows it: itself if it is 1 to 128 letters, digits, `_`, `.`, `:` and `-`, and otherwise None, so that no other text is shown as an id."""
    if id is None or _CALL_ID.fullmatch(id) is None:
        return None
    return id


def _who_decided(
    decision: Decision | None,
    records: Sequence[Record],
    known: Collection[str] | None,
) -> str | None:
    if decision is None:
        return None
    decisions = [
        (record, record.detail.name, record.detail.report)
        for record in records
        if record.kind == "record"
        and isinstance(record.detail, Reported)
        and isinstance(record.detail.report, Decision)
    ]
    # The runner records the decision it returns last: at the empty path where
    # the sentinel's top protocol returned it, and at the path of the protocol
    # that called `decide_final()` where one did.
    stood = [found for found in decisions if found[2] is decision]
    if not stood:
        # a `terminate` the runner made of an `escalate` nothing handled
        return None
    last = stood[-1]
    credited = [last]
    first = origin(decision)[1]
    if not last[0].path and first is not None:
        # Returned, so it may have been passed up. The runner stamps a
        # decision with the invocation that first returned it, and the stamp
        # stays through each copy: the records with the stamp are of that
        # protocol and then of each one above it, in that order. Two children
        # may have decided alike, and only the stamp says whose was passed
        # up. A protocol that passed it up with another action, as
        # `concurrent()` rejects two rewrites that conflict, made that
        # decision itself, so the walk down stops above the first record of
        # another action.
        lineage = [found for found in decisions if origin(found[2])[1] is first]
        for found in reversed(lineage[: lineage.index(last)]):
            if found[2].action != decision.action:
                break
            credited.append(found)
    for record, name, _ in reversed(credited):
        # the sentinel's top protocol, at the empty path, is always its own,
        # and has no path, so its name
        if known is None or not record.path or record.path in known:
            return _cut(record.path or name)
    return None


def step_reports(
    decision: Decision | None,
    records: Sequence[Record],
    known: Collection[str] | None = None,
) -> tuple[str | None, tuple[MonitorScore, ...], float | None]:
    """What the health UI keeps of what was recorded while a step was judged: who decided it, and what each monitor scored it. Nothing a report said is kept: no explanation, reference or metadata.

    Who decided is the protocol whose decision the runner returned. A decision made final by `decide_final()` is the protocol's that called it, at whose path the runner records it. A decision the top protocol returned is the lowest protocol's that returned it with that action: the one that first returned it where every protocol above passed it up, and the first protocol above that changed its action where one did.

    A protocol may run a monitor or a protocol under a name it makes as it runs, from the request it is judging, so a recorded path may hold text of a request. With `known`, only the paths the configured sentinel has are kept: a monitor at another path is left out of the step's monitors, and a protocol at another path isn't named as who decided.

    Args:
        decision: The decision the runner returned for the step, or None where no protocol decided.
        records: What the runner recorded while the step was judged.
        known: The path of each monitor and protocol of the configured sentinel, or None to keep any path.

    Returns:
        The path of the protocol whose decision `decision` is, as above, or of the first protocol above it that passed it up where its own path isn't kept; its name for the sentinel's top protocol, which has no path; and None where no protocol returned it, as for an `escalate` nothing handled. Then the monitors that reported, in the order they reported, `MAX_MONITORS` at most. Last, the highest finite score any monitor gave, those past `MAX_MONITORS` or at a path that isn't kept among them, or None where none gave one.
    """
    monitors: list[MonitorScore] = []
    top: float | None = None
    for record in records:
        if record.kind != "record" or not isinstance(record.detail, Reported):
            continue
        report = record.detail.report
        if isinstance(report, Decision):
            continue
        shown = known is None or record.path in known
        score = peak(report)
        finite = score if math.isfinite(score) else None
        if finite is not None and (top is None or finite > top):
            top = finite
        if shown and len(monitors) < MAX_MONITORS:
            monitors.append(MonitorScore(_cut(record.path), finite))
    return _who_decided(decision, records, known), tuple(monitors), top
