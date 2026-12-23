from __future__ import annotations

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


def jev(
    endpoint: str = "jev", model: str = "jev-1.16.0", long_context: bool = False
) -> Classifier:
    """An adapter that sends `Host.classify`'s request to TypeSafe Jev.

    Each question is asked as a `noul` question, whose answer is the probability that it is "yes". The request is checked against Jev's limits before it is sent, counting 2.3 characters to a token and using at most 90% of each limit: the state and the longest question within 32,768 tokens, and the state and all the questions within 65,536. A request over either is not sent, and `Host.classify` fails closed on it, as it does when Jev rejects a request as too long (HTTP 400 with `max_tokens_exceeded`, or 413). Every other status raises, naming the endpoint and the status; the endpoint's own retries apply first.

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
            response.status == 400 and _TOO_LONG in response.text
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
            answers: dict[str, dict[str, float]] = body["answers"]
            usage: dict[str, int | None] = body.get("usage") or {}
            return Classified(
                probabilities={
                    name: answer["noul"] for name, answer in answers.items()
                },
                input_tokens=usage.get("input_tokens"),
                model=body.get("model"),
            )
        except (ValueError, KeyError, TypeError, AttributeError):
            raise RuntimeError(
                f"Jev's endpoint {endpoint!r} answered HTTP 200 with a body that is not Jev's answer."
            ) from None

    return classify


def _tokens(text: str) -> float:
    return len(text) / _CHARS_PER_TOKEN
