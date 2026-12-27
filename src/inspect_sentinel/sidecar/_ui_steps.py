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
    # the runner records the step's decision once, as the object it returns: by
    # the sentinel's top protocol, or by the protocol that decided it final
    stood = [found for found in decisions if found[2] is decision]
    if not stood:
        # a `terminate` the runner made of an `escalate` nothing handled
        return None
    # the runner stamps a decision with the function that first returned it,
    # and the stamp stays through each copy passed up: the records with the
    # stamp are of that function, and then of each protocol that passed it up
    first = origin(decision)[1]
    passed_up = (
        [found for found in decisions if origin(found[2])[1] is first]
        if first is not None
        else []
    )
    for record, name, _ in [*passed_up, stood[-1]]:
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

    Who decided is read from the runner, never worked out from the order or the actions of what was recorded: the runner records the decision it returns, and stamps each decision with the function that first returned it during the step.

    A protocol may run a monitor or a protocol under a name it makes as it runs, from the request it is judging, so a recorded path may hold text of a request. With `known`, only the paths the configured sentinel has are kept: a monitor at another path is left out of the step's monitors, and a protocol at another path isn't named as who decided.

    Args:
        decision: The decision the runner returned for the step, or None where no protocol decided.
        records: What the runner recorded while the step was judged.
        known: The path of each monitor and protocol of the configured sentinel, or None to keep any path.

    Returns:
        The path of the protocol that first returned `decision`, or of the first protocol above it that passed it up where its own path isn't kept, or of the protocol that decided it final; its name for the sentinel's top protocol, which has no path; and None where no protocol returned it, as for an `escalate` nothing handled. Then the monitors that reported, in the order they reported, `MAX_MONITORS` at most. Last, the highest finite score any monitor gave, those past `MAX_MONITORS` or at a path that isn't kept among them, or None where none gave one.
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
