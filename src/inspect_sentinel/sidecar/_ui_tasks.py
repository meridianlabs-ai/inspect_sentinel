import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Final, Literal

from ._registration import FileTask
from ._state import KeptTask
from ._ui_recent import plain_id

MAX_TASKS: Final = 500
"""The most tasks listed at once."""

MAX_TASK_NAME: Final = 200
"""The most characters listed of a task's name."""

MAX_EVAL_TASK_NAME: Final = 128
"""The most characters an eval's task's name may have to be listed."""

_TASK_NAME: Final = re.compile(r"[A-Za-z0-9_.:/@+-]{1,128}", re.ASCII)
# what a task's name looks like, as inspect_ai names one: an eval's task whose
# name is anything else is listed without it, as anything that reaches the
# endpoint for evals can register a task


def task_name(name: str) -> str | None:
    """An eval's task's name if it looks like one, and otherwise None: letters, digits and `_.:/@+-`, `MAX_EVAL_TASK_NAME` at most, and nothing that reads as a file's path, which starts with `/` or has an empty or `..` part."""
    if not _TASK_NAME.fullmatch(name):
        return None
    parts = name.split("/")
    if "" in parts or ".." in parts:
        return None
    return name


TaskSource = Literal["file", "eval"]


@dataclass(frozen=True)
class TaskRow:
    """One task the server holds, as the health UI's Tasks page lists it: its name and counts, and nothing a sentinel is told of it."""

    task: str | None
    """The task's name: a file's task's cut to `MAX_TASK_NAME` characters, an eval's task's as `task_name` passes it; None for an eval's task whose name doesn't look like one."""

    source: TaskSource
    """`file` for a task registered beforehand in the tasks folder, `eval` for one an eval registered."""

    eval_id: str | None
    """The eval that registered it; None for a file's task, and where the id doesn't look like one."""

    samples: int
    """How many samples the task has: those a file's task lists, or those an eval's registration names."""

    epochs: int | None
    """How many epochs the eval runs each sample; None for a file's task."""

    runs_in_progress: int | None
    """How many runs of the task's samples the server counts as in progress; None for a file's task, whose runs it doesn't count."""

    idle: float | None
    """How long ago the task was last named, in seconds; None for a file's task."""

    expires_in: float | None
    """How long the registration is kept if nothing names it again, in seconds; None for a file's task, which is never dropped, and while a call paused for a person keeps the registration."""


def task_rows(
    files: Mapping[str, FileTask], kept: Sequence[KeptTask]
) -> tuple[int, list[TaskRow]]:
    """The tasks the server holds, for the health UI's Tasks page.

    Args:
        files: The tasks registered beforehand, by name.
        kept: The tasks evals registered that are kept now.

    Returns:
        How many tasks are held, and their rows, `MAX_TASKS` at most: the files' tasks first, by name, as the operator chose how many there are, then the evals' tasks, the one named latest first. So tasks that evals register never push a file's task off the list.
    """
    rows = [
        TaskRow(
            task=name[:MAX_TASK_NAME],
            source="file",
            eval_id=None,
            samples=len(task.samples),
            epochs=None,
            runs_in_progress=None,
            idle=None,
            expires_in=None,
        )
        for name, task in sorted(files.items())
    ]
    rows.extend(
        TaskRow(
            task=task_name(task.task),
            source="eval",
            eval_id=plain_id(task.eval_id),
            samples=len(task.registered.sample_ids),
            epochs=task.registered.registration.epochs,
            runs_in_progress=task.registered.in_progress,
            idle=task.idle,
            expires_in=None if task.pinned else max(0.0, task.expiry - task.idle),
        )
        for task in sorted(kept, key=lambda task: (task.idle, task.task, task.eval_id))
    )
    return len(rows), rows[:MAX_TASKS]
