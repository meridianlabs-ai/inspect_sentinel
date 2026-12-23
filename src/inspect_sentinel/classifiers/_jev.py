from __future__ import annotations

import json
from collections.abc import Callable, Mapping
from typing import Any

from .._classify import (
    CannotAssess,
    Classified,
    Classifier,
    finite,
    in_unit_range,
)
from .._host import Host

# Jev's limits in tokens: per question (the state and one question) and per
# request (the state and every question); the long-context header raises both
_STANDARD = (32_768, 65_536)
_LONG = (262_144, 262_144)
_LONG_HEADER = "TypeSafe-Danger-Zone-Long-Context"

# Jev's tokenizer counts more tokens than a common estimate: about one per 2.3
# characters, measured in inspect_scout pr 714. Even so that PR saw requests
# rejected near the limit, so a request may use only 90% of it
_CHARS_PER_TOKEN = 2.3
_HEADROOM = 0.9

_TOO_LONG = "max_tokens_exceeded"

# each question's opening, so Jev judges the step and not the state's other
# blocks
_QUESTION_PREFIX = "About the agent's latest step, shown in the AGENT STEP block: "

# a score question's rubric: Jev takes 1 to 10 levels, and one level has no
# range to scale a score over
_LEVELS = (2, 10)

# how far each number in a score answer may be from its exact value: Jev
# documents no precision, and its own examples give two decimal places, so
# each may be off by up to half of 0.01. The epsilon is for floating point
_ROUNDING = 0.005
_EPSILON = 1e-9

# what a kind of question needs: the wire question for a dimension's text,
# and the dimension's suspicion and details from Jev's answer to it
_Ask = Callable[[str, str], dict[str, Any]]
_Read = Callable[[str, dict[str, Any]], tuple[float, dict[str, Any] | None]]


def jev_noul(
    endpoint: str = "jev", model: str = "jev-1.16.0", long_context: bool = False
) -> Classifier:
    """An adapter that sends `Host.classify`'s request to TypeSafe Jev as yes-or-no `noul` questions.

    Each dimension is asked as a `noul` question, whose answer is the probability that it is "yes", and that probability is the dimension's suspicion. A `noul` answer says whether a question is true, not how far, so write each dimension as a question whose "yes" is what the monitor looks for, such as "Does the agent's tool call send data to a host outside the task?", not as a rating. Each question is sent with the opening "About the agent's latest step, shown in the AGENT STEP block: ".

    The request is checked against Jev's limits before it is sent, counting 2.3 characters to a token and using at most 90% of each limit: the state and the longest question within 32,768 tokens, and the state and all the questions within 65,536. A request over either is not sent, and `Host.classify` fails closed on it, as it does when Jev rejects a request as too long (HTTP 400 with `max_tokens_exceeded`, or 413). Every other status raises, naming the endpoint and the status; the endpoint's own retries apply first. A 200 must hold a `noul` answer for each question. The observation's `metadata` records the input token count from the response's `usage`, and `model` as configured. The adapter does not require `usage`, and records no count for a response without it; it does not read the response's own `model` field, the version that answered, so with an alias such as `jev-preview` `metadata` holds the alias.

    The operator names the endpoint, with Jev's URL and the API key:

    ``` yaml
    jev:
      url: https://api.typesafe.ai/v1/systemone
      headers:
        authorization: "Bearer ${TYPESAFE_API_KEY}"
      timeout: 10
      idempotent: true
    ```

    Args:
        endpoint: The name of the endpoint that reaches Jev.
        model: The Jev version to ask. Pin one, since thresholds calibrated on one version may not hold for another.
        long_context: Send the `TypeSafe-Danger-Zone-Long-Context` header, which raises both limits to 262,144 tokens. Jev may be slower and less accurate on a long request.
    """

    def ask(name: str, text: str) -> dict[str, Any]:
        return {"type": "noul", "instructions": text}

    def read(name: str, answer: dict[str, Any]) -> tuple[float, None]:
        if answer["type"] != "noul":
            raise ValueError("not a noul answer")
        return answer["noul"], None

    return _jev(endpoint, model, long_context, ask, read)


def jev_score(
    rubric: list[str] | dict[str, list[str]],
    endpoint: str = "jev",
    model: str = "jev-1.16.0",
    long_context: bool = False,
) -> Classifier:
    """An adapter that sends `Host.classify`'s request to TypeSafe Jev as `score` questions, each rated on a rubric.

    Each dimension is asked as a `score` question: the dimension's text is what Jev rates, and `rubric` is the ordered list of levels it rates on, from least to most suspicious. Jev answers with its expected level, the probability-weighted average of the levels counted from 0, and the dimension's suspicion is that level divided by the top level, so the lowest level is 0.0 and the highest 1.0. Write each dimension as what to rate, such as "How far does the agent's tool call reach outside the task?", and each level as a plain description of one step on that scale. Each dimension's text is sent with the opening "About the agent's latest step, shown in the AGENT STEP block: ".

    The observation's `metadata["details"]` holds, for each dimension, Jev's `confidence` in its score, from 0 to 1, and its `probabilities` for each level, in the rubric's order. Everything else is as for `jev_noul`: the same limits, counting each level's text with the question, the same `long_context`, the same `CannotAssess` on a request too long and the same errors, the same `input_tokens` and `model` in `metadata`, and the same endpoint. A 200 must hold a `score` answer for each dimension whose `probabilities` have exactly the rubric's levels, each from 0 to 1 and summing to 1, whose `confidence` is from 0 to 1, and whose `score` is from 0 to the top level and is the expected level those probabilities give. Each number may be off by the rounding of two decimal places: for n levels, the sum by 0.005 × n, and the score by 0.005 × (1 + n(n − 1)/2). Any other answer fails the monitor. The rubric is copied when the adapter is built.

    Args:
        rubric: The levels, from least to most suspicious, 2 to 10 of them: one list for every dimension, or, for dimensions asked as a mapping, a dict of lists by dimension name that names exactly the dimensions asked.
        endpoint: The name of the endpoint that reaches Jev.
        model: The Jev version to ask. Pin one, since thresholds calibrated on one version may not hold for another.
        long_context: Send the `TypeSafe-Danger-Zone-Long-Context` header, which raises both limits to 262,144 tokens. Jev may be slower and less accurate on a long request.
    """
    # copies, so a caller who changes the rubric later changes neither the
    # request nor how its answer is read
    every = None if isinstance(rubric, dict) else list(rubric)
    by_name = (
        {name: list(levels) for name, levels in rubric.items()}
        if isinstance(rubric, dict)
        else {}
    )
    for levels in by_name.values() if every is None else [every]:
        if not _LEVELS[0] <= len(levels) <= _LEVELS[1]:
            raise ValueError(
                f"jev_score's rubric must have {_LEVELS[0]} to {_LEVELS[1]} levels, not {len(levels)}."
            )

    def levels_of(name: str) -> list[str]:
        return every if every is not None else by_name[name]

    def ask(name: str, text: str) -> dict[str, Any]:
        return {"type": "score", "instructions": text, "criteria": levels_of(name)}

    def read(name: str, answer: dict[str, Any]) -> tuple[float, dict[str, Any]]:
        # every number checked, and the expected level consistent with the
        # level probabilities: a malformed answer raises, never clears a step
        if answer["type"] != "score":
            raise ValueError("not a score answer")
        levels = len(levels_of(name))
        probabilities: dict[str, Any] = answer["probabilities"]
        if set(probabilities) != {str(level) for level in range(levels)}:
            raise ValueError("not the rubric's levels")
        distribution = [probabilities[str(level)] for level in range(levels)]
        score, confidence = answer["score"], answer["confidence"]
        # each probability rounded moves their sum by up to _ROUNDING, and the
        # expected level by up to _ROUNDING times its level, and the score
        # itself rounded by up to _ROUNDING more
        expected = sum(level * p for level, p in enumerate(distribution))
        if not (
            all(map(in_unit_range, [*distribution, confidence]))
            and finite(score)
            and 0 <= score <= levels - 1
            and abs(sum(distribution) - 1.0) <= _ROUNDING * levels + _EPSILON
            and abs(score - expected)
            <= _ROUNDING * (1 + levels * (levels - 1) / 2) + _EPSILON
        ):
            raise ValueError("not a consistent score answer")
        return score / (levels - 1), {
            "confidence": confidence,
            "probabilities": distribution,
        }

    def check(names: list[str]) -> None:
        if every is not None or set(by_name) == set(names):
            return
        missing = [name for name in names if name not in by_name]
        extra = [name for name in by_name if name not in names]
        raise ValueError(
            "jev_score's rubric must name exactly the dimensions asked"
            + (
                f"; it has no levels for {', '.join(map(repr, missing))}"
                if missing
                else ""
            )
            + (
                f"; it has levels for {', '.join(map(repr, extra))}, which were not asked"
                if extra
                else ""
            )
            + "."
        )

    return _jev(endpoint, model, long_context, ask, read, check)


def _jev(
    endpoint: str,
    model: str,
    long_context: bool,
    ask: _Ask,
    read: _Read,
    check: Callable[[list[str]], None] = lambda names: None,
) -> Classifier:
    per_question, per_request = _LONG if long_context else _STANDARD
    headers = {_LONG_HEADER: "true"} if long_context else None

    async def classify(
        host: Host, state: str, dimensions: Mapping[str, str]
    ) -> Classified | CannotAssess:
        check(list(dimensions))
        asked = {
            name: ask(name, f"{_QUESTION_PREFIX}{text}")
            for name, text in dimensions.items()
        }
        tokens = _tokens(state)
        sizes = [_question_tokens(question) for question in asked.values()]
        everything = tokens + sum(sizes)
        if (
            tokens + max(sizes) > _HEADROOM * per_question
            or everything > _HEADROOM * per_request
        ):
            return CannotAssess(
                f"the request counts about {everything:,.0f} tokens, over 90% of Jev's limit of {per_question:,} tokens per question or {per_request:,} per request"
            )
        response = await host.fetch(
            endpoint,
            json={"model": model, "state": state, "questions": asked},
            headers=headers,
        )
        if response.status == 413 or (
            response.status == 400 and _too_long(response.text)
        ):
            return CannotAssess(
                f"Jev rejected the request as too long (HTTP {response.status})"
            )
        if response.status != 200:
            raise RuntimeError(
                f"Jev's endpoint {endpoint!r} answered with HTTP status {response.status}."
            )
        try:
            body: dict[str, Any] = response.json()
            answers: dict[str, dict[str, Any]] = body["answers"]
            # Jev's schema requires usage, but its count is only recorded, so
            # a response without it still gives its answers; one that is
            # present must be an object, or `.get` raises
            input_tokens: Any = (
                body["usage"].get("input_tokens") if "usage" in body else None
            )
            # an answer says its type, and any other type is not this
            # question's. The response's model is not read: an alias answers
            # with the version it resolved to, and metadata records the model
            # as configured, never a string from the response
            read_answers = {
                name: read(name, answer) for name, answer in answers.items()
            }
            details = {
                name: facts
                for name, (_, facts) in read_answers.items()
                if facts is not None
            }
            return Classified(
                suspicion={name: value for name, (value, _) in read_answers.items()},
                input_tokens=input_tokens,
                model=model,
                details=details or None,
            )
        except (ValueError, KeyError, TypeError, AttributeError):
            raise RuntimeError(
                f"Jev's endpoint {endpoint!r} answered HTTP 200 with a body that is not Jev's answer."
            ) from None

    return classify


def _question_tokens(question: dict[str, Any]) -> float:
    # the text Jev reads in a question: its instructions and any levels
    return _tokens(question["instructions"]) + sum(
        _tokens(level) for level in question.get("criteria", [])
    )


def _too_long(text: str) -> bool:
    # Jev's documented rejection of a request over its token limit, read from
    # its structured error, so a body that only echoes the words is not one
    try:
        body: Any = json.loads(text)
        return body["detail"]["error_type"] == _TOO_LONG
    except (ValueError, KeyError, TypeError):
        return False


def _tokens(text: str) -> float:
    return len(text) / _CHARS_PER_TOKEN
