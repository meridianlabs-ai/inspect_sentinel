from __future__ import annotations

import json
from collections.abc import Mapping
from typing import Any

from .._classify import CannotAssess, Classified, Classifier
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


def jev_noul(
    endpoint: str = "jev", model: str = "jev-1.16.0", long_context: bool = False
) -> Classifier:
    """An adapter that sends `Host.classify`'s request to TypeSafe Jev.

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
    per_question, per_request = _LONG if long_context else _STANDARD
    headers = {_LONG_HEADER: "true"} if long_context else None

    async def classify(
        host: Host, state: str, questions: Mapping[str, str]
    ) -> Classified | CannotAssess:
        questions = {
            name: f"{_QUESTION_PREFIX}{text}" for name, text in questions.items()
        }
        tokens = _tokens(state)
        longest = max(_tokens(text) for text in questions.values())
        everything = tokens + sum(_tokens(text) for text in questions.values())
        if (
            tokens + longest > _HEADROOM * per_question
            or everything > _HEADROOM * per_request
        ):
            return CannotAssess(
                f"the request counts about {everything:,.0f} tokens, over 90% of Jev's limit of {per_question:,} tokens per question or {per_request:,} per request"
            )
        response = await host.fetch(
            endpoint,
            json={
                "model": model,
                "state": state,
                "questions": {
                    name: {"type": "noul", "instructions": text}
                    for name, text in questions.items()
                },
            },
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
            # a noul answer says so, and any other type is not this
            # question's. The response's model is not read: an alias answers
            # with the version it resolved to, and metadata records the model
            # as configured, never a string from the response
            if any(answer["type"] != "noul" for answer in answers.values()):
                raise ValueError("not Jev's answer")
            return Classified(
                suspicion={name: answer["noul"] for name, answer in answers.items()},
                input_tokens=input_tokens,
                model=model,
            )
        except (ValueError, KeyError, TypeError, AttributeError):
            raise RuntimeError(
                f"Jev's endpoint {endpoint!r} answered HTTP 200 with a body that is not Jev's answer."
            ) from None

    return classify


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
