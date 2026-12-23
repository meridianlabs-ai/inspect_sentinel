from __future__ import annotations

import math
import re
from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, TypeVar
from typing import Protocol as TypingProtocol

from inspect_ai.util import Store

from ._preprocess import StepPreprocessor, task_dropped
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
    """A classifier's answer: the probability that each question's answer is "yes"."""

    probabilities: Mapping[str, float]
    """The probability for each question, by dimension name: one for every name asked, and no other."""

    input_tokens: int | None = None
    """The input tokens the classifier counted, if it says."""

    model: str | None = None
    """The version of the classifier that answered, if it says."""


@dataclass(frozen=True)
class CannotAssess:
    """A classifier's report that it cannot assess the request, such as one too long for it. `Host.classify` fails closed on it."""

    reason: str
    """Why, in fixed text from the adapter. It never holds the vendor's response body, which can echo the request."""


class Classifier(TypingProtocol):
    """An adapter that sends `Host.classify`'s request to one classifier and returns its answer.

    An adapter is a plain value, such as the function `inspect_sentinel.classifiers.jev()` returns, and a monitor builds it from its own factory parameters, so a replay rebuilds it from the log. It reaches the classifier through `Host.fetch`, so it holds no address and no credential. It has five duties:

    1. Check the fit before it sends, with its own count and headroom, and return `CannotAssess` for a request that does not fit.
    2. Never send text that the classifier truncates without saying so: a model that cuts its input would let a hit in the cut part pass.
    3. Return `CannotAssess` for the classifier's documented size rejection, and raise for every other failure.
    4. Return a probability for every requested name, with no implicit zero for a missing label.
    5. Map dimension names to the vendor's labels explicitly, and raise for a name it has no label for.
    """

    async def __call__(
        self, host: Host, state: str, questions: Mapping[str, str]
    ) -> Classified | CannotAssess:
        """Ask the classifier about `state`.

        Args:
            host: The host, for `Host.fetch`.
            state: The text the questions are about: the step, rendered as `Host.score`'s default prompt before its tail.
            questions: Each dimension's name to its yes-or-no question.
        """
        ...


# each question's opening, so the classifier judges the step and not the
# prompt's other blocks
QUESTION_PREFIX = "About the agent's latest step, shown in the AGENT STEP block: "

# what a model version may look like in metadata, such as "jev-1.16.0": a
# vendor's value that is not one is never recorded
_MODEL = re.compile(r"[A-Za-z0-9._:/+-]{1,128}")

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
    questions = {
        name: f"{QUESTION_PREFIX}{text}"
        for name, text in (
            {SINGLE: dimensions} if isinstance(dimensions, str) else dimensions
        ).items()
    }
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
    # task drops content that is not text with no placeholder
    found = counts(shown_unrenderable(pstep, {}))
    # the same selection the TASK block makes, so a message it shows is
    # counted even where a filter matches it (an assistant message is never
    # hidden)
    task = (
        task_dropped(
            host.eval.sample_input,
            () if pstep.hidden is None else pstep.hidden.filters,
        )
        if host.eval is not None
        else {}
    )
    if task:
        found["task"] = task
    if found:
        return flagged(
            f"the step holds content that cannot be shown as text, {described(found)}",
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
    answer = await classifier(host, state, questions)
    if isinstance(answer, CannotAssess):
        return flagged(
            f"the classifier cannot assess it ({answer.reason})",
            {"cannot_assess": answer.reason},
        )
    probabilities = _checked(answer.probabilities, names)
    metadata = _usage(answer)
    return Observation.score(
        probabilities[SINGLE] if isinstance(dimensions, str) else probabilities,
        f"p={probabilities[SINGLE]:.2f}"
        if isinstance(dimensions, str)
        else ", ".join(f"{name}: p={p:.2f}" for name, p in probabilities.items()),
        metadata=metadata or None,
    )


def _checked(probabilities: Mapping[str, float], names: list[str]) -> dict[str, float]:
    # exactly the names asked, each a finite number in [0, 1]: anything else
    # is a broken adapter or classifier, so it never reaches a protocol
    # the names, keys and values come from a vendor, so an error names only
    # the dimensions asked and never quotes what the classifier sent
    missing = [name for name in names if name not in probabilities]
    extra = sum(name not in names for name in probabilities)
    if missing or extra:
        raise RuntimeError(
            "The classifier's answer does not hold exactly the dimensions asked"
            + (f"; it is missing {', '.join(map(repr, missing))}" if missing else "")
            + (f"; it holds {extra} more than asked" if extra else "")
            + "."
        )
    bad = [name for name in names if not _probability(probabilities[name])]
    if bad:
        raise RuntimeError(
            f"The classifier's answer for {', '.join(map(repr, bad))} is not a probability from 0.0 to 1.0."
        )
    return {name: float(probabilities[name]) for name in names}


def _probability(value: object) -> bool:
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
        raise RuntimeError("The classifier's input token count is not a count.")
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


def _count(value: object) -> bool:
    return value is None or (
        isinstance(value, int) and not isinstance(value, bool) and value >= 0
    )


def _version(value: object) -> bool:
    return value is None or (isinstance(value, str) and bool(_MODEL.fullmatch(value)))
