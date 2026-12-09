from __future__ import annotations

from collections.abc import Callable, Generator, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field

from inspect_ai.scorer import Reference

from ._report import Decision, Reported, origin, with_origin
from ._times import FunctionRun, Wait, clock


@dataclass(eq=False)
class Invocation:
    # one call of one monitor or protocol function during a step, under the
    # call that ran it; the functions of a group, and repeat calls at one path,
    # are told apart
    parent: Invocation | None
    function: str
    # the instance path the function runs at, which a host reads to tell which
    # instance is asking it, as the replay host does for human()
    path: str
    decided: Reported[Decision] | None = None
    # when the function ran, and when it waited for a person
    run: FunctionRun = field(default_factory=FunctionRun)
    # run when the function returns or decides final, not when it raises or
    # is cancelled: state it only means to keep once it has reported
    on_success: list[Callable[[], None]] = field(
        default_factory=list[Callable[[], None]]
    )


# the invocation whose function is running, which the runner's children take
# as their parent; task groups copy it to the tasks they start
_current: ContextVar[Invocation | None] = ContextVar(
    "sentinel_invocation", default=None
)
# the invocations of the step that decided, in the order they decided
_decided: ContextVar[list[Invocation] | None] = ContextVar(
    "sentinel_decided", default=None
)


def invocation(function: str, path: str) -> Invocation:
    return Invocation(parent=_current.get(), function=function, path=path)


def current_invocation() -> Invocation | None:
    return _current.get()


@contextmanager
def running(node: Invocation) -> Generator[None]:
    token = _current.set(node)
    try:
        yield
    finally:
        _current.reset(token)
        node.run.end()


@contextmanager
def recording_wait() -> Generator[None]:
    # a wait for a person comes off the working time of the function that
    # asked and of those it ran inside, and not off one that ran beside it
    node = current_invocation()
    start = clock()
    try:
        yield
    finally:
        wait = Wait(start, clock())
        while node is not None:
            node.run.waits.append(wait)
            node = node.parent


def stamped(decision: Decision, node: Invocation) -> Decision:
    # a decision returned during this step keeps the invocation that returned
    # it first, through copies; any other is recorded as a copy stamped with
    # this invocation, since a decision from elsewhere, such as a module-level
    # constant, may be shared
    step = _decided.get()
    if step is None or origin(decision)[0] is step:
        return decision
    return with_origin(decision, step, node)


def decided(node: Invocation, reported: Reported[Decision]) -> None:
    node.decided = reported
    found = _decided.get()
    if found is not None:
        found.append(node)


@contextmanager
def collecting() -> Generator[list[Invocation]]:
    # a step starts with no invocation above it, so one run from inside
    # another step's protocol is not taken for part of that step
    found: list[Invocation] = []
    decided_token = _decided.set(found)
    current_token = _current.set(None)
    try:
        yield found
    finally:
        _current.reset(current_token)
        _decided.reset(decided_token)


def sources(found: Sequence[Invocation]) -> list[Reported[Decision]]:
    # an escalate reached the root when every invocation above it escalated
    # too; of those, each that did not pass up one from below it is where an
    # escalation came from
    reached = [node for node in found if _escalated(node) and _reaches(node)]
    return [
        node.decided
        for node in reached
        if node.decided is not None and not _forwards(node, node.decided.report)
    ]


def _forwards(node: Invocation, report: Decision) -> bool:
    # a protocol passed an escalation up when it returned, as is or as a copy, a
    # decision one of its descendants returned; one it built itself is its own,
    # even if equal to a descendant's
    returned_by = origin(report)[1]
    return isinstance(returned_by, Invocation) and node in _ancestors(returned_by)


def _escalated(node: Invocation) -> bool:
    return node.decided is not None and node.decided.report.action == "escalate"


def _reaches(node: Invocation) -> bool:
    return all(_escalated(ancestor) for ancestor in _ancestors(node))


def _ancestors(node: Invocation) -> list[Invocation]:
    ancestors: list[Invocation] = []
    parent = node.parent
    while parent is not None:
        ancestors.append(parent)
        parent = parent.parent
    return ancestors


def unhandled(escalations: Sequence[Reported[Decision]]) -> Decision:
    # what run_sentinel returns for an escalate at the root: a terminate, since
    # nothing was configured to answer it
    named = "; ".join(
        f"{e.path or e.name}: {e.report.explanation}"
        if e.report.explanation
        else e.path or e.name
        for e in escalations
    )
    # a parent that escalates on its own may carry its child's references up
    references: list[Reference] = []
    for e in escalations:
        references.extend(r for r in e.report.references if r not in references)
    return Decision.terminate(
        f"unhandled escalation from {named}. To say what an escalation means, end the configuration with human() or handle_escalation('terminate' | 'proceed') in a sequential().",
        references=references,
    )
