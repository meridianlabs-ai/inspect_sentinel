from __future__ import annotations

import math
import re
from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Protocol, TypeVar

from inspect_ai.util import Store

from ._preprocess import StepPreprocessor
from ._prompt import (
    DEFAULT_BODY,
    SINGLE,
    counts,
    described,
    dimension_names,
    prepare_prompt,
    shown_unrenderable,
)
from ._report import Observation
from ._step import Step

S = TypeVar("S", bound=Step)

if TYPE_CHECKING:
    from ._host import Host


@dataclass(frozen=True)
class Classified:
    """A classifier's answer: a value from 0 to 1 for each dimension, which becomes the observation's `suspicion`."""

    suspicion: Mapping[str, float]
    """The value from 0 to 1 for each dimension, by name: one for every name asked, and no other. The adapter defines what it measures; for `jev_noul` it is the probability that the answer is "yes"."""

    input_tokens: int | None = None
    """The input tokens the classifier counted, if it says. `Host.classify` checks that it is a whole number from 0."""

    model: str | None = None
    """The classifier model the adapter reports, if it reports one, such as the model it was configured with. `Host.classify` checks only that it looks like a version name, so an adapter that reads it from the response must check it is one the adapter expects, or report the model it was configured with."""

    details: Mapping[str, Mapping[str, float | list[float]]] | None = None
    """Small numeric facts about each dimension's answer, by dimension name, such as a confidence, which the observation's `metadata` records under `"details"`: for one dimension asked as a string, that dimension's facts; for a mapping, every dimension's, by name. Each key is the adapter's own name for a fact, never one taken from the response, and each value is a number the adapter reads from a field it knows. `Host.classify` checks that each name is a dimension asked, each key is 1 to 64 letters, digits, `_`, `.` and `-`, and each value is a finite number or a list of finite numbers; those checks are of format, and cannot tell text echoed from the response from the adapter's own keys, so keeping response text out is the adapter's duty."""


@dataclass(frozen=True)
class CannotAssess:
    """A classifier's report that it cannot judge the input, such as a request too long for it. `Host.classify` fails closed on it."""

    reason: str
    """Why, in fixed text from the adapter. It never holds the vendor's response body, which can echo the request."""


class Classifier(Protocol):
    """An adapter that sends `Host.classify`'s request to one classifier and returns its answer.

    An adapter returns a value from 0 to 1 for each dimension, and defines what a dimension's text means and what the value measures: `Host.classify` passes the text as the monitor wrote it. An adapter is a plain value, such as the function `inspect_sentinel.classifiers.jev_noul()` returns, and a monitor builds it from its own factory parameters, so a replay rebuilds it from the log. It reaches the classifier through `Host.fetch`, so it holds no address and no credential. It has five duties:

    1. Check the fit before it sends, with its own count and headroom, and return `CannotAssess` for a request that does not fit.
    2. Never send text that the classifier truncates without saying so: a model that cuts its input would let a hit in the cut part pass.
    3. Return `CannotAssess` only for an input this classifier cannot judge, such as one it rejects as too long in its documented way. Raise for everything else: a configuration error, a service still unavailable after the endpoint's retries, a malformed answer, a missing label. Neither a `CannotAssess` reason nor an error message holds text from the response.
    4. Return a value from 0 to 1 for every requested name, with no implicit zero for a missing label.
    5. Map dimension names to the vendor's labels explicitly, and raise for a name it has no label for.
    """

    async def __call__(
        self, host: Host, state: str, dimensions: Mapping[str, str]
    ) -> Classified | CannotAssess:
        """Ask the classifier about `state`.

        Args:
            host: The host, for `Host.fetch`.
            state: The text to classify: the step, rendered as `Host.score`'s default prompt before its tail.
            dimensions: Each dimension's name to its text, as the monitor wrote it.
        """
        ...


# what a model version may look like in metadata, such as "jev-1.16.0": a
# vendor's value that is not one is never recorded
_MODEL = re.compile(r"[A-Za-z0-9._:/+-]{1,128}")

# what a key of a dimension's details may look like, such as "confidence"
_DETAIL = re.compile(r"[A-Za-z0-9_.-]{1,64}")

# the lists a preprocessor can ask to show, as the state names them
_LISTS = {
    "history": "HISTORY",
    "agent_messages": "AGENT MESSAGES",
    "input": "INPUT",
}


async def classify_step(
    host: Host,
    store: Store,
    step: S,
    dimensions: str | Mapping[str, str],
    *,
    classifier: Classifier,
    preprocessor: StepPreprocessor[S] | None = None,
    instructions: str | None = None,
    policy: str | None = None,
) -> Observation:
    names = dimension_names(dimensions, "classify")
    asked = {SINGLE: dimensions} if isinstance(dimensions, str) else dimensions
    prompt = await prepare_prompt(
        host,
        store,
        step,
        source=DEFAULT_BODY,
        default=True,
        variables={},
        preprocessor=preprocessor,
        instructions=instructions,
        policy=policy,
    )
    pstep = prompt.step

    def flagged(why: str, metadata: dict[str, Any]) -> Observation:
        return Observation.score(
            1.0 if isinstance(dimensions, str) else dict.fromkeys(names, 1.0),
            f"Not classified: {why}, and classify fails closed on a step it cannot fully assess.",
            metadata=metadata,
        )

    # what the state would show only as a placeholder, or not at all: the
    # TASK block leaves out content that is not text, tool calls and tool
    # errors with no placeholder, counted from the selection it rendered
    found = counts(shown_unrenderable(pstep, {}))
    if prompt.task_dropped:
        found["task"] = prompt.task_dropped
    if found:
        return flagged(
            f"the state does not show all of the step's content as text, {described(found)}",
            {"unrenderable": found},
        )
    # the step's own tool result, hidden by `hide_messages`: the result is
    # the step being judged, so a screen that saw only its marker did not see
    # the step
    if pstep.hidden is not None and pstep.hidden.result:
        return flagged(
            "the step's own tool result is hidden from it (hide_messages)",
            {"hidden": ["result"]},
        )
    # a list the preprocessor asks to show that the host does not have
    missing = [name for name in _LISTS if getattr(pstep, name) is None]
    if missing:
        return flagged(
            f"the host does not have the step's {', '.join(_LISTS[name] for name in missing)}",
            {"not_available": missing},
        )

    state, _ = await prompt.render({})
    answer = await classifier(host, state, asked)
    if isinstance(answer, CannotAssess):
        return flagged(
            f"the classifier cannot assess it ({answer.reason})",
            {"cannot_assess": answer.reason},
        )
    suspicion = _checked(answer.suspicion, names)
    metadata = _usage(answer)
    details = _details(answer.details, names)
    if details:
        metadata["details"] = (
            details.get(SINGLE, {}) if isinstance(dimensions, str) else details
        )
    return Observation.score(
        suspicion[SINGLE] if isinstance(dimensions, str) else suspicion,
        f"suspicion={suspicion[SINGLE]:.2f}"
        if isinstance(dimensions, str)
        else ", ".join(
            f"{name}: suspicion={value:.2f}" for name, value in suspicion.items()
        ),
        metadata=metadata or None,
    )


def _checked(suspicion: Mapping[str, float], names: list[str]) -> dict[str, float]:
    # exactly the names asked, each a finite number in [0, 1]: anything else
    # is a broken adapter or classifier, so it never reaches a protocol
    # the names, keys and values come from a vendor, so an error names only
    # the dimensions asked and never quotes what the classifier sent
    missing = [name for name in names if name not in suspicion]
    extra = sum(name not in names for name in suspicion)
    if missing or extra:
        raise RuntimeError(
            "The classifier's answer does not have exactly the dimensions asked for"
            + (f"; it is missing {', '.join(map(repr, missing))}" if missing else "")
            + (f"; it has {extra} that were not asked for" if extra else "")
            + "."
        )
    bad = [name for name in names if not in_unit_range(suspicion[name])]
    if bad:
        raise RuntimeError(
            f"The classifier's answer for {', '.join(map(repr, bad))} is not a number from 0.0 to 1.0."
        )
    return {name: float(suspicion[name]) for name in names}


def in_unit_range(value: object) -> bool:
    return (
        isinstance(value, int | float)
        and not isinstance(value, bool)
        and math.isfinite(value)
        and 0.0 <= value <= 1.0
    )


def _usage(answer: Classified) -> dict[str, Any]:
    # the token count and model version, checked: they come from the vendor's
    # response, so anything else would put response data in the log
    if not _count(answer.input_tokens):
        raise RuntimeError(
            "The classifier's input token count is not a whole number of 0 or more."
        )
    if not _version(answer.model):
        raise RuntimeError(
            "The classifier's model is not a version name of 1 to 128 letters, digits and '._:/+-'."
        )
    return {
        name: value
        for name, value in (
            ("input_tokens", answer.input_tokens),
            ("model", answer.model),
        )
        if value is not None
    }


def _details(
    details: Mapping[str, Mapping[str, float | list[float]]] | None,
    names: list[str],
) -> dict[str, dict[str, float | list[float]]]:
    # numbers under short keys, for dimensions asked: they come from the
    # vendor's response, so anything else would put response data in the log
    if details is None:
        return {}
    if any(name not in names for name in details):
        raise RuntimeError(
            "The classifier's details name a dimension that was not asked for."
        )
    if not all(_facts(facts) for facts in details.values()):
        raise RuntimeError(
            "The classifier's details are not finite numbers, or lists of them, under short names."
        )
    return {
        name: {
            key: [float(item) for item in value]
            if isinstance(value, list)
            else float(value)
            for key, value in facts.items()
        }
        for name, facts in details.items()
    }


def _facts(facts: Mapping[str, float | list[float]]) -> bool:
    return all(
        bool(_DETAIL.fullmatch(key))
        and (all(map(finite, value)) if isinstance(value, list) else finite(value))
        for key, value in facts.items()
    )


def finite(value: object) -> bool:
    return (
        isinstance(value, int | float)
        and not isinstance(value, bool)
        and math.isfinite(value)
    )


def _count(value: object) -> bool:
    return value is None or (
        isinstance(value, int) and not isinstance(value, bool) and value >= 0
    )


def _version(value: object) -> bool:
    return value is None or (isinstance(value, str) and bool(_MODEL.fullmatch(value)))
