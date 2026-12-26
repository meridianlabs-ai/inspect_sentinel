import hashlib
import json
import math
import re
import weakref
from collections.abc import Mapping, Sequence
from typing import Any, Final, cast

from inspect_ai.model import ChatMessage

from ._registration import FileTask, RegisteredTask, SampleFacts
from ._state import KeptTask

MAX_TASKS: Final = 500
"""The most tasks listed at once."""

MAX_TASK_NAME: Final = 200
"""The most characters listed of a task's name, a tool's, or a sample's id."""

MAX_SUMMARY: Final = 300
"""The most characters of a description a list shows."""

MAX_TEXT: Final = 20_000
"""The most characters shown of a description on a task's page or a sample's."""

MAX_METADATA: Final = 64_000
"""The most characters of metadata shown on a task's page or a sample's, as JSON."""

MAX_INPUT: Final = 50_000
"""The most characters shown of a sample's input, over all its messages."""

MAX_SAMPLES: Final = 1000
"""The most samples listed of a task."""

MAX_TOOLS: Final = 200
"""The most tools listed of a task."""

MAX_MESSAGES: Final = 200
"""The most messages shown of a sample's input."""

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


def cut(text: str, most: int) -> tuple[str, bool]:
    """The first `most` characters of a text, and whether any were left out."""
    return text[:most], len(text) > most


_UNSHOWN: Final = "[cannot be shown]"
# in place of a value that has no text either, as one nested too deep to print

MAX_DEPTH: Final = 64
"""How deep a metadata value may nest and still be shown: a value inside this many lists and mappings is as deep as any is shown, and one that holds a deeper one is shown as `[cannot be shown]`. Well under what the answer's model and a browser's JSON reader take."""

MAX_BROWSER_INT: Final = 2**53 - 1
"""The largest whole number a browser reads exactly. A larger one, or one below its negative, reads there as another number, or as one that is no number at all."""


def browser_int(number: int | None) -> int | None:
    """A whole number as a browser can read it: itself, or None for one too large or too small to be read exactly. An eval may send a number of any size."""
    if number is None or abs(number) > MAX_BROWSER_INT:
        return None
    return number


def capped_int(number: int) -> int:
    """A whole number no larger or smaller than a browser can read exactly."""
    return max(-MAX_BROWSER_INT, min(MAX_BROWSER_INT, number))


class _TooLarge(Exception):
    """A metadata value that is larger than is ever shown."""


class _TooDeep(Exception):
    """A metadata value that nests deeper than is ever shown."""


class _Budget:
    """How much more of a metadata value is read before it is known to be too large to show. Each value counts 1 and each text its length, which is no more than its JSON takes, so a value of any size costs a bounded amount of work to turn away."""

    def __init__(self, left: int) -> None:
        self.left = left

    def take(self, size: int) -> None:
        self.left -= size
        if self.left < 0:
            raise _TooLarge


def _plain(value: Any, budget: _Budget, depth: int = 0) -> Any:
    # a value as JSON and a browser can carry it: a number that isn't finite
    # or is too large for a browser to read exactly, a key that isn't a
    # string, and anything JSON has no form for, as the text Python prints
    # it as
    if value is None or isinstance(value, bool):
        budget.take(1)
        return value
    if isinstance(value, str):
        budget.take(len(value) + 1)
        return value
    if isinstance(value, int):
        budget.take(1)
        if abs(value) <= MAX_BROWSER_INT:
            return value
        try:
            return str(value)
        except ValueError:
            # Python prints no whole number of more than a few thousand digits
            return _UNSHOWN
    if isinstance(value, float):
        budget.take(1)
        return value if math.isfinite(value) else str(value)
    if isinstance(value, (Mapping, list, tuple)) and depth >= MAX_DEPTH:
        raise _TooDeep
    if isinstance(value, Mapping):
        budget.take(1)
        plain: dict[str, Any] = {}
        for key, each in cast(Mapping[object, object], value).items():
            name = key if isinstance(key, str) else str(key)
            budget.take(len(name) + 1)
            plain[name] = _plain(each, budget, depth + 1)
        return plain
    if isinstance(value, (list, tuple)):
        budget.take(1)
        return [
            _plain(each, budget, depth + 1) for each in cast(Sequence[object], value)
        ]
    text = str(value)
    budget.take(len(text) + 1)
    return text


def _entry(value: Any, most: int) -> tuple[Any, str] | None:
    # a metadata value as JSON can carry it, and as JSON text, or None for
    # one whose JSON is longer than `most` characters, which is found without
    # reading more of it than that. Nothing a tasks file or an eval can give
    # makes this raise
    try:
        plain = _plain(value, _Budget(most))
        return plain, json.dumps(plain, ensure_ascii=False, allow_nan=False)
    except _TooLarge:
        return None
    except Exception:
        # as one nested too deep to read. Its text isn't asked for, which
        # could take as long as the value is large
        return _UNSHOWN, json.dumps(_UNSHOWN)


def metadata_entries(metadata: Mapping[str, Any]) -> tuple[list[tuple[str, Any]], int]:
    """Metadata as JSON values, each with its key, in the order given, and how many top-level entries it has.

    The entries are given for as long as they fit in `MAX_METADATA` characters as JSON, written as a list of pairs of a key and its value: the first that doesn't fit, and all after it, are left out, and no more of a key or a value is read than would fit. A value nested deeper than `MAX_DEPTH` is given as `[cannot be shown]`. A value JSON or a browser has no form for is given as the text Python prints it as: a number that isn't finite, as `nan`; a whole number too large for a browser to read exactly; a key that isn't a string, as a date; and whatever else a YAML file can hold.
    """
    shown: list[tuple[str, Any]] = []
    # the list's own brackets
    left = MAX_METADATA - 2
    for key, value in metadata.items():
        name = str(key)
        # as JSON a key is no shorter than its text in quotes, so one too
        # long to fit is turned away before it is written
        if len(name) + 2 > left:
            break
        # the pair's brackets, the comma in it and the one after it
        left -= len(json.dumps(name, ensure_ascii=False)) + 4
        if left < 0:
            break
        entry = _entry(value, left)
        if entry is None:
            break
        plain, written = entry
        left -= len(written)
        if left < 0:
            break
        shown.append((name, plain))
    return shown, len(metadata)


MAX_PARTS: Final = 1000
"""The most parts read of a chat message, and the most tool calls."""


def message_text(message: ChatMessage, most: int = MAX_INPUT) -> tuple[str, bool]:
    """A chat message as text, and whether any of it was left out: its text, with `[image]` and the like where it holds something else, and `[tool call: name]` for each tool call it makes.

    No more than `most` characters are given, and no more of the message is read than that takes: its first `MAX_PARTS` parts and tool calls at most, and none after the one that reaches `most`.
    """
    content = message.content
    parts: list[str] = []
    length = 0
    left_out = False

    def add(part: str) -> bool:
        # whether there is room for more
        nonlocal length
        if part:
            parts.append(part[: most + 1])
            length += len(part) + 1
        return length <= most + 1

    if isinstance(content, str):
        add(content)
    else:
        left_out = len(content) > MAX_PARTS
        for part in content[:MAX_PARTS]:
            if not add(part.text if part.type == "text" else f"[{part.type}]"):
                break
    if message.role == "assistant" and length <= most + 1:
        calls = message.tool_calls or []
        left_out = left_out or len(calls) > MAX_PARTS
        for call in calls[:MAX_PARTS]:
            if not add(f"[tool call: {call.function[:MAX_TASK_NAME]}]"):
                break
    text, was_cut = cut("\n".join(parts), most)
    return text, was_cut or left_out


def input_messages(
    sample: SampleFacts,
) -> tuple[list[tuple[str, str]] | None, int, bool]:
    """A sample's input given as chat messages: each shown message's role and text, how many messages there are, and whether any text was left out. `(None, 0, False)` for an input that is a string.

    No more than `MAX_MESSAGES` messages are shown, and no more than `MAX_INPUT` characters over all of them: the messages after the one that reaches it are shown empty.
    """
    given = sample.sample_input
    if isinstance(given, str):
        return None, 0, False
    left = MAX_INPUT
    shown: list[tuple[str, str]] = []
    left_out = False
    for message in given[:MAX_MESSAGES]:
        text, was_cut = message_text(message, left)
        left -= len(text)
        left_out = left_out or was_cut
        shown.append((message.role, text))
    return shown, len(given), left_out


MAX_PREVIEW: Final = 300
"""The most characters of a sample's input that a task's page shows beside the sample."""

MAX_PREVIEW_MESSAGES: Final = 20
"""The most chat messages read for that."""


def input_preview(sample: SampleFacts) -> tuple[str, bool] | None:
    """The start of a sample's input as text, for the task's page to show beside the sample, and whether any of the input was left out. None for an input with no text to show.

    An input given as chat messages is the text of its first messages, a line each. No more than `MAX_PREVIEW` characters are given, and no more than `MAX_PREVIEW_MESSAGES` messages are read.
    """
    given = sample.sample_input
    if isinstance(given, str):
        return cut(given, MAX_PREVIEW) if given else None
    parts: list[str] = []
    left = MAX_PREVIEW
    left_out = len(given) > MAX_PREVIEW_MESSAGES
    for at, message in enumerate(given[:MAX_PREVIEW_MESSAGES]):
        if left <= 0:
            left_out = left_out or at < len(given)
            break
        text, was_cut = message_text(message, left)
        left_out = left_out or was_cut
        if text:
            parts.append(text)
            left -= len(text) + 1
    if not parts:
        return None
    text, was_cut = cut("\n".join(parts), MAX_PREVIEW)
    return text, was_cut or left_out


class FileTasks:
    """The tasks registered beforehand, numbered from 1 in the order of their names, for the health UI's Tasks pages. They don't change while the server runs, so a task keeps its number, and a sample its place in its task."""

    def __init__(self, files: Mapping[str, FileTask]) -> None:
        self._tasks = [task for _, task in sorted(files.items())]

    def __len__(self) -> int:
        return len(self._tasks)

    def listed(self) -> list[tuple[int, FileTask]]:
        """The first `MAX_TASKS` tasks, each with its number."""
        return list(enumerate(self._tasks[:MAX_TASKS], start=1))

    def find(self, number: int) -> FileTask | None:
        """The task of a number, or None where there is none."""
        return self._tasks[number - 1] if 1 <= number <= len(self._tasks) else None

    def find_sample(self, number: int, sample: int) -> SampleFacts | None:
        """The sample at a place in a task, counted from 1, or None where there is none."""
        task = self.find(number)
        if task is None or not 1 <= sample <= len(task.samples):
            return None
        return task.samples[sample - 1]


def name_digest(eval_id: str, task: str) -> str:
    """A digest of an eval's id and a task's name, so that what is held of names an eval chose is of one size. Nothing JSON can carry makes it raise: an eval may send a name that is no text UTF-8 can write, as half of a surrogate pair."""
    text = f"{len(eval_id)}:{eval_id}{task}"
    return hashlib.sha256(text.encode("utf-8", "surrogatepass")).hexdigest()


class KeptDigests:
    """The digest of each task evals registered that the server holds, worked out once for as long as the task is held: a registration's names may be long, and they are read at every poll."""

    def __init__(self) -> None:
        self._known: dict[tuple[str, str], str] = {}

    def read(self, kept: Sequence[KeptTask]) -> dict[str, KeptTask]:
        """Each task the server holds now, by its digest."""
        known: dict[tuple[str, str], str] = {}
        held: dict[str, KeptTask] = {}
        for task in kept:
            pair = (task.eval_id, task.task)
            digest = self._known.get(pair) or name_digest(*pair)
            known[pair] = digest
            held[digest] = task
        self._known = known
        return held


def _by_text(ids: set[str | int]) -> list[str | int]:
    return sorted(ids, key=lambda id: (isinstance(id, str), str(id)))


class EvalTasks:
    """Numbers for the tasks evals registered that the server holds, for the health UI's Tasks pages.

    A task is given a number as it is first read, from 1, and keeps it for as long as the server holds its registration, an eval registering it again included. No number is given twice while the server runs: a registration made again after the last one expired has a new one, whether or not a read came between the two. It holds a digest and a number for each task the server holds, and the order of each one's samples once its page was asked for, which holds no registration in memory.
    """

    def __init__(self) -> None:
        self._numbers: dict[str, tuple[int, int]] = {}
        # each task's number, and which keeping of the task it was given to
        self._given = 0
        self._digests = KeptDigests()
        self._ids: dict[
            int, tuple[weakref.ReferenceType[RegisteredTask], list[str | int]]
        ] = {}
        # the samples of each task in the order its page lists them, by the
        # task's number, with the registration they were read from

    def read(self, kept: Sequence[KeptTask]) -> list[tuple[int, KeptTask]]:
        """The tasks evals registered, each with its number, in the order of their numbers.

        Args:
            kept: The tasks evals registered that the server holds now.
        """
        held = self._digests.read(kept)
        for key in [key for key in self._numbers if key not in held]:
            self._ids.pop(self._numbers.pop(key)[0], None)
        for key, task in held.items():
            known = self._numbers.get(key)
            if known is not None and known[1] == task.generation:
                continue
            if known is not None:
                self._ids.pop(known[0], None)
            self._given += 1
            self._numbers[key] = (self._given, task.generation)
        return sorted(
            ((self._numbers[key][0], task) for key, task in held.items()),
            key=lambda numbered: numbered[0],
        )

    def find(self, number: int, kept: Sequence[KeptTask]) -> KeptTask | None:
        """The task of a number, or None where the server holds none of it."""
        return next((task for given, task in self.read(kept) if given == number), None)

    def sample_ids(self, number: int, registered: RegisteredTask) -> list[str | int]:
        """The samples an eval runs of a task, in the order the task's page lists them: those its registration named, in its order, each once, and then each a sample's own registration added.

        The list is made once for a registration and kept until another takes its place, so that asking again costs nothing however many samples it names. A registration only ever gains samples, and one it gains is put after all that were listed, so a sample keeps its place for as long as the registration is the same. Those gained between two reads are put in the order of their text.

        Args:
            number: The task's number.
            registered: The task's registration, as the server holds it now.
        """
        kept = self._ids.get(number)
        ids = kept[1] if kept is not None and kept[0]() is registered else None
        if ids is None:
            ids = list(dict.fromkeys(registered.registration.sample_ids))
        if len(ids) != len(registered.sample_ids):
            ids = [*ids, *_by_text(registered.sample_ids.difference(ids))]
        if kept is None or kept[1] is not ids:
            self._ids[number] = (weakref.ref(registered), ids)
        return ids
