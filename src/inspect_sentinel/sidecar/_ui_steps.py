import math
import re
from collections.abc import Collection, Sequence
from dataclasses import dataclass
from typing import Final

from .._human_decisions import withdraws
from .._report import Decision, Reported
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


def step_reports(
    action: str | None,
    records: Sequence[Record],
    known: Collection[str] | None = None,
) -> tuple[str | None, tuple[MonitorScore, ...], float | None]:
    """What the health UI keeps of what was recorded while a step was judged: who decided it, and what each monitor scored it. Nothing a report said is kept: no explanation, reference or metadata.

    A protocol may run a monitor or a protocol under a name it makes as it runs, from the request it is judging, so a recorded path may hold text of a request. With `known`, only the paths the configured sentinel has are kept: a monitor at another path is left out of the step's monitors, and a protocol at another path isn't named as who decided.

    Args:
        action: The action of the step's decision, or None where no protocol decided.
        records: What the runner recorded while the step was judged.
        known: The path of each monitor and protocol of the configured sentinel, or None to keep any path.

    Returns:
        The path of the first protocol that returned a decision of `action` that stood, one a final decision took the place of passed over with each decision passed up to it from a protocol it ran, or its name for the sentinel's top protocol, which has no path, and None where none did; and the monitors that reported, in the order they reported, `MAX_MONITORS` at most. Last, the highest finite score any monitor gave, those past `MAX_MONITORS` or at a path that isn't kept among them, or None where none gave one.
    """
    decided_by: str | None = None
    monitors: list[MonitorScore] = []
    top: float | None = None
    # the decisions that did not stand: the runner records one as any other,
    # and then that another's final decision took its place
    # a decision passed up to the superseded layer from one below went with it
    superseded = [
        (record.path, record.detail.report)
        for record in records
        if record.kind == "superseded"
        and isinstance(record.detail, Reported)
        and isinstance(record.detail.report, Decision)
    ]
    for record in records:
        if record.kind != "record" or not isinstance(record.detail, Reported):
            continue
        report = record.detail.report
        # the sentinel's top protocol, at the empty path, is always its own
        shown = known is None or not record.path or record.path in known
        if isinstance(report, Decision):
            if (
                shown
                and decided_by is None
                and action is not None
                and report.action == action
                and not any(
                    withdraws(path, decision, record.path, report)
                    for path, decision in superseded
                )
            ):
                # the sentinel's top protocol has no path, so its name
                decided_by = _cut(record.path or record.detail.name)
        else:
            score = peak(report)
            finite = score if math.isfinite(score) else None
            if finite is not None and (top is None or finite > top):
                top = finite
            if shown and len(monitors) < MAX_MONITORS:
                monitors.append(MonitorScore(_cut(record.path), finite))
    return decided_by, tuple(monitors), top
