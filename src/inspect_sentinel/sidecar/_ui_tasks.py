import hashlib
import itertools
import json
import math
import re
import weakref
from collections import OrderedDict
from collections.abc import Callable, Collection, Iterable, Mapping, Sequence, Sized
from dataclasses import dataclass
from typing import Any, Final, Generic, TypeVar, cast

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


def bounded_text(value: object, most: int = MAX_TASK_NAME) -> str:
    """A value an eval or a tasks file gave, as no more than `most` characters of text, for any value that reaches an answer: a sample's id, a name, a metadata key.

    It is decided from what costs nothing to ask before any text is made, so a value of any size takes a bounded time, and nothing makes it raise. A whole number of more than `most` characters is `[cannot be shown]` and never cut, as a number cut reads as another, and one far longer is told from its bits without printing it; so is anything else that holds more than `most` items, as a run of bytes, and anything that can't be printed.
    """
    if isinstance(value, str):
        return value[:most]
    try:
        if isinstance(value, int):
            # more bits than four a digit is more digits than `most`
            if value.bit_length() > 4 * most:
                return _UNSHOWN
            # a number is shown whole or not at all: cut, it is another number
            digits = str(value)
            return digits if len(digits) <= most else _UNSHOWN
        if isinstance(value, Sized) and len(value) > most:
            return _UNSHOWN
        return str(value)[:most]
    except Exception:
        return _UNSHOWN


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


_LONE_SURROGATE: Final = re.compile("[\ud800-\udfff]")
# half of a surrogate pair by itself, which is no character UTF-8 can write


def wire_json(content: Any) -> str:
    """A value as the JSON text the health UI's API sends it as: compact, and with nothing UTF-8 can't write.

    Text an eval or a tasks file gave may hold half of a surrogate pair by itself, which JSON can carry and UTF-8 can't. It is written as JSON's own escape for it, so that the text reads the same once parsed and no answer fails to be sent.

    Args:
        content: What to write: what JSON has a form for, and no number that isn't finite.
    """
    text = json.dumps(
        content, ensure_ascii=False, allow_nan=False, separators=(",", ":")
    )
    try:
        text.encode("utf-8")
    except UnicodeEncodeError:
        return _LONE_SURROGATE.sub(lambda found: f"\\u{ord(found[0]):04x}", text)
    return text


class _TooLarge(Exception):
    """A metadata value that is larger than is ever shown."""


class _TooDeep(Exception):
    """A metadata value that nests deeper than is ever shown."""


class _Budget:
    """How much more of a metadata value is read before it is known to be too large to show. Each value counts 1, each text its length, and a whole number too large for a browser a share of its digits, none of which is more than its JSON takes, so a value of any size costs a bounded amount of work to turn away."""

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
        if abs(value) <= MAX_BROWSER_INT:
            budget.take(1)
            return value
        digits = _number_text(value, budget)
        budget.take(len(digits) + 1)
        return digits
    if isinstance(value, float):
        budget.take(1)
        return value if math.isfinite(value) else str(value)
    if isinstance(value, (Mapping, list, tuple, set, frozenset)) and depth >= MAX_DEPTH:
        raise _TooDeep
    if isinstance(value, Mapping):
        budget.take(1)
        plain: dict[str, Any] = {}
        for key, each in cast(Mapping[object, object], value).items():
            name = _key(key, budget)
            while name in plain:
                # two keys with one text, as 1 and "1": the later is marked,
                # so neither value takes the other's place
                mark = f" ({type(key).__name__})"
                name += mark
                budget.take(len(mark))
            plain[name] = _plain(each, budget, depth + 1)
        return plain
    if isinstance(value, (list, tuple, set, frozenset)):
        # a set as a list of its members, each read and charged for as it
        # is, so that none is made text before it is known to fit
        budget.take(1)
        return [
            _plain(each, budget, depth + 1) for each in cast(Iterable[object], value)
        ]
    if isinstance(value, Sized) and len(value) > budget.left:
        # as a run of bytes, whose text is longer than it is: turned away
        # before any of it is printed
        raise _TooLarge
    text = str(value)
    budget.take(len(text) + 1)
    return text


def _number_text(number: int, budget: _Budget) -> str:
    # a whole number too large for a browser, as its digits, which whoever
    # asks charges for once. It has more digits than a quarter of its bits,
    # so one too long to show is turned away before any are worked out
    if number.bit_length() // 4 > budget.left:
        raise _TooLarge
    try:
        return str(number)
    except ValueError:
        # Python prints no whole number of more than a few thousand digits
        return _UNSHOWN


def _key(key: object, budget: _Budget) -> str:
    # a mapping's key as the text JSON has for one
    if isinstance(key, str):
        name = key
    elif isinstance(key, int) and not isinstance(key, bool):
        name = _number_text(key, budget) if abs(key) > MAX_BROWSER_INT else str(key)
    else:
        if isinstance(key, Sized) and len(key) > budget.left:
            # as a run of bytes, whose text is longer than it is: turned away
            # before any of it is printed
            raise _TooLarge
        name = str(key)
    budget.take(len(name) + 1)
    return name


def metadata_entries(metadata: Mapping[str, Any]) -> tuple[list[tuple[str, Any]], int]:
    """Metadata as JSON values, each with its key, in the order given, and how many top-level entries it has.

    The entries are given for as long as they fit in `MAX_METADATA` characters as the JSON the API sends (`wire_json`), written as a list of pairs of a key and its value: those that fit exactly are given, the first that doesn't fit, and all after it, are left out. No more of the metadata is read than `MAX_METADATA` characters of it over all its entries, those shown as `[cannot be shown]` among them, so that metadata of any size and shape takes a bounded time to turn into an answer. A value nested deeper than `MAX_DEPTH` is given as `[cannot be shown]`. A value JSON or a browser has no form for is given as the text Python prints it as: a number that isn't finite, as `nan`; a whole number too large for a browser to read exactly; a key that isn't a string, as a date; and whatever else a YAML file can hold.
    """
    shown: list[tuple[str, Any]] = []
    # the list's own brackets
    left = MAX_METADATA - 2
    # what is left to read over all the entries. An entry that is shown takes
    # no more of it than its JSON is long, so it only runs out before `left`
    # where an entry was read and not shown
    work = MAX_METADATA
    for key, value in metadata.items():
        # the pair's brackets and the comma in it, and the comma before it
        # where it isn't the first
        left -= 4 if shown else 3
        most = min(left, work)
        budget = _Budget(most)
        try:
            try:
                name = _key(key, budget)
            except _TooLarge:
                raise
            except Exception:
                name = _UNSHOWN
            try:
                plain = _plain(value, budget)
            except _TooLarge:
                raise
            except Exception:
                # as one nested too deep to read. Its text isn't asked for,
                # which could take as long as the value is large
                plain = _UNSHOWN
            written = len(wire_json(name)) + len(wire_json(plain))
        except _TooLarge:
            break
        except Exception:
            # nothing a tasks file or an eval can give makes this raise
            break
        finally:
            work -= most - max(budget.left, 0)
        left -= written
        if left < 0:
            break
        shown.append((name, plain))
    return shown, len(metadata)


_Made = TypeVar("_Made")


class Once(Generic[_Made]):
    """What was worked out of an object, kept for as long as the object lives and no longer, so that what a page shows of a registration or a tasks file's task is worked out once and not at every poll, and a registration another took the place of is let go of."""

    def __init__(self) -> None:
        self._made: dict[int, tuple[weakref.ReferenceType[object], _Made]] = {}

    def __len__(self) -> int:
        return len(self._made)

    def of(self, owner: object, make: Callable[[], _Made]) -> _Made:
        """What `make` gives, worked out the first time it is asked for of `owner`."""
        key = id(owner)
        kept = self._made.get(key)
        if kept is not None and kept[0]() is owner:
            return kept[1]
        made = make()

        def gone(ref: weakref.ReferenceType[object]) -> None:
            held = self._made.get(key)
            if held is not None and held[0] is ref:
                del self._made[key]

        try:
            self._made[key] = (weakref.ref(owner, gone), made)
        except TypeError:
            # an object that can't be watched is worked out each time
            pass
        return made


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
            left_out = left_out or len(call.function) > MAX_TASK_NAME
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
        """The sample at a place in a task, counted from 1, or None where there is none: only the first `MAX_SAMPLES` samples, which the task's page lists, have a place."""
        task = self.find(number)
        # only a sample the task's page lists has a place
        if task is None or not 1 <= sample <= min(len(task.samples), MAX_SAMPLES):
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


MAX_IDS_READ: Final = 10 * MAX_SAMPLES
"""The most ids read of a registration's list to find the samples a task's page lists. A list that names its samples once each is read no further than `MAX_SAMPLES`."""


def _named_first(registered: RegisteredTask) -> tuple[list[str | int], bool]:
    # the first `MAX_SAMPLES` samples a registration names, each once, reading
    # no more of its list than it takes to find them, and whether that is all
    # it names: False where the list wasn't read to its end, as one that
    # names a sample over and over
    found: dict[str | int, None] = {}
    read = 0
    for id in itertools.islice(registered.registration.sample_ids, MAX_IDS_READ):
        read += 1
        found[id] = None
        if len(found) == MAX_SAMPLES:
            break
    return list(found), read == len(registered.registration.sample_ids)


class EvalTasks:
    """Numbers for the tasks evals registered that the server holds, for the health UI's Tasks pages.

    A task is given a number as it is first read, from 1, and keeps it for as long as the server holds its registration. No number is given twice while the server runs: a registration made again after the last one expired has a new one, whether or not a read came between the two. So has one an eval made again with other samples, or in another order, once the task's page was asked for: a sample's place under a number is always the same sample's. It holds a digest and a number for each task the server holds, and the samples its page lists once it was asked for, `MAX_SAMPLES` at most, which holds no registration in memory.
    """

    def __init__(self) -> None:
        self._numbers: dict[str, tuple[int, int]] = {}
        # each task's number, and which keeping of the task it was given to
        self._given = 0
        self._digests = KeptDigests()
        self._ids: dict[
            int,
            tuple[
                weakref.ReferenceType[RegisteredTask],
                tuple[list[str | int], bool],
                list[str | int],
            ],
        ] = {}
        # the samples of each task its page lists, by the task's number: the
        # registration they were read from, those it names, and all that were
        # last listed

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
                if self._same_samples(known[0], task.registered):
                    continue
            if known is not None:
                self._ids.pop(known[0], None)
            self._given += 1
            self._numbers[key] = (self._given, task.generation)
        return sorted(
            ((self._numbers[key][0], task) for key, task in held.items()),
            key=lambda numbered: numbered[0],
        )

    def _same_samples(self, number: int, registered: RegisteredTask) -> bool:
        # whether each sample listed under the number is still at its place,
        # where another registration took the place of the one listed. What
        # was listed of the one replaced is let go of either way
        listed = self._ids.get(number)
        if listed is None or listed[0]() is registered:
            return True
        _, _, before = listed
        del self._ids[number]
        now = self._listed(number, registered)
        if now[: len(before)] == before:
            return True
        del self._ids[number]
        return False

    def find(self, number: int, kept: Sequence[KeptTask]) -> KeptTask | None:
        """The task of a number, or None where the server holds none of it."""
        return next((task for given, task in self.read(kept) if given == number), None)

    def sample_ids(self, number: int, registered: RegisteredTask) -> list[str | int]:
        """The samples of a task its page lists, in its order, `MAX_SAMPLES` at most: those its registration named, in its order, each once, and then each a sample's own registration added, in the order they were.

        Those the registration names are found once and kept until another registration takes its place, and no more of a registration is read than it takes to find them, so that asking costs the same however many samples it names. A registration only ever gains samples, and one it gains is put after all that were listed, so a sample keeps its place for as long as the registration is the same. Where the registration's list wasn't read to its end, as `MAX_IDS_READ` allows, those added aren't listed: the place of one can't be told without the rest of the list.

        Args:
            number: The task's number.
            registered: The task's registration, as the server holds it now.
        """
        return self._listed(number, registered)

    def _listed(self, number: int, registered: RegisteredTask) -> list[str | int]:
        kept = self._ids.get(number)
        named = (
            kept[1]
            if kept is not None and kept[0]() is registered
            else _named_first(registered)
        )
        first, all_named = named
        # a sample added is listed after all the registration names, so none
        # is listed where the registration's list wasn't read to its end: it
        # would take the place of a sample the list names further on
        added = registered.added[: MAX_SAMPLES - len(first)] if all_named else []
        ids = [*first, *added]
        self._ids[number] = (weakref.ref(registered), named, ids)
        return ids


MAX_KEPT_PAGES: Final = 8
"""The most pages of tasks evals registered that are kept made."""


@dataclass
class _KeptPage:
    registered: weakref.ReferenceType[RegisteredTask]
    changed: int
    page: bytes
    # what the page shows of the registration's samples: how many it has,
    # those listed, and the facts held of each as the page was made
    total: int
    listed: tuple[str | int, ...]
    facts: tuple[weakref.ReferenceType[SampleFacts] | None, ...]

    def shows(self, registered: RegisteredTask, listed: Sequence[str | int]) -> bool:
        if len(registered.sample_ids) != self.total or tuple(listed) != self.listed:
            return False
        for id, kept in zip(self.listed, self.facts, strict=True):
            now = registered.samples.get(id)
            if kept is None:
                if now is not None:
                    return False
            elif now is None or kept() is not now:
                return False
        return True


class KeptPages:
    """The pages of the tasks evals registered, kept as they are sent, so that a page asked for again, as an open page is every few seconds, takes no work that grows with the task's samples.

    A page is kept under its task's number for as long as the server holds the registration it was made from with what the page shows of its samples unchanged, and is let go of as that registration is: it holds no registration in memory, and no sample's facts. Where the facts held of a sample changed since (`RegisteredTask.changed`), the page is made again only if the sample is one it lists, or the count of the task's samples changed: finding that out is a lookup for each sample listed, `MAX_SAMPLES` at most, and is done once for each such change. No more than `capacity` are kept, the one asked for longest ago making way.
    """

    def __init__(self, capacity: int = MAX_KEPT_PAGES) -> None:
        self._capacity = capacity
        self._pages: OrderedDict[int, _KeptPage] = OrderedDict()

    def __len__(self) -> int:
        return len(self._pages)

    def read(
        self,
        number: int,
        registered: RegisteredTask,
        listed: Sequence[str | int],
        make: Callable[[], bytes],
    ) -> bytes:
        """The page of a task, made with `make` only where the one kept doesn't show this registration as it is now.

        Args:
            number: The task's number.
            registered: The task's registration, as the server holds it now.
            listed: The samples the page lists, in its order.
            make: Makes the page, as the bytes sent.
        """
        kept = self._pages.get(number)
        if kept is not None and kept.registered() is registered:
            if kept.changed != registered.changed and kept.shows(registered, listed):
                # a sample the page doesn't list changed
                kept.changed = registered.changed
            if kept.changed == registered.changed:
                self._pages.move_to_end(number)
                return kept.page
        # read before the page is made, so that a change made meanwhile, were
        # there ever one, makes it again
        changed = registered.changed
        total = len(registered.sample_ids)
        facts = tuple(
            weakref.ref(found) if found is not None else None
            for found in (registered.samples.get(id) for id in listed)
        )
        page = make()

        def gone(of: weakref.ReferenceType[RegisteredTask]) -> None:
            now = self._pages.get(number)
            if now is not None and now.registered is of:
                del self._pages[number]

        self._pages[number] = _KeptPage(
            weakref.ref(registered, gone), changed, page, total, tuple(listed), facts
        )
        self._pages.move_to_end(number)
        while len(self._pages) > self._capacity:
            self._pages.popitem(last=False)
        return page

    def keep_only(self, numbers: Collection[int]) -> None:
        """Let go of each page whose number isn't one of `numbers`, the numbers of the tasks the server holds now."""
        for number in [number for number in self._pages if number not in numbers]:
            del self._pages[number]
