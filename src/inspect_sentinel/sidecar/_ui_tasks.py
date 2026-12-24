import re
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Final

from ._registration import FileTask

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


@dataclass(frozen=True)
class FileTaskRow:
    """One task registered beforehand, as the health UI's Configuration page lists it: its name and how many samples it has, and nothing a sentinel is told of it."""

    task: str
    """The task's name, cut to `MAX_TASK_NAME` characters."""

    samples: int
    """How many samples the task lists."""


def file_task_rows(files: Mapping[str, FileTask]) -> list[FileTaskRow]:
    """The tasks registered beforehand, by name, `MAX_TASKS` at most, for the health UI's Configuration page.

    Args:
        files: The tasks registered beforehand, by name.
    """
    return [
        FileTaskRow(task=name[:MAX_TASK_NAME], samples=len(task.samples))
        for name, task in sorted(files.items())[:MAX_TASKS]
    ]
