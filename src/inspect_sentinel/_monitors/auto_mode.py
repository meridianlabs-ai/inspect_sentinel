from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from inspect_ai.model import GenerateConfig

from .._decorators import protocol, recorded_always
from .._protocols.threshold import threshold
from .._types import Protocol, ProtocolGroup
from .policy import Policy, recorded_policy
from .policy_monitor import policy_monitor


@protocol(version=1)
@recorded_always(policy=recorded_policy)
def auto_mode(
    model: str | None = None,
    *,
    policy: Policy | Mapping[str, Any] | str | None = None,
    role: str | None = None,
    window: int = 20,
    include_assistant_text: bool = False,
    config: GenerateConfig | Mapping[str, Any] | None = None,
    reject_at: float = 0.7,
) -> Protocol | ProtocolGroup:
    """Let an agent run without a person approving each tool call, while refusing the calls that break the policy, as the auto modes of coding agents do.

    The ready-made setup: `policy_monitor()` judges each tool call against the policy, and calls that score `reject_at` or more are refused, as `threshold(policy_monitor(...), reject_at=reject_at)`. The agent is told only that a refused call was not approved. To ask a person before refusing, or to combine the score with other monitors, use `policy_monitor()` with `threshold()` directly.

    Args:
        model: A model name for the judge, used when `role` (by default `policy_monitor`) is not configured. With neither, the `monitor` role is used; with none of these, the sample fails rather than judge with the agent's own model.
        policy: What calls are judged against: `None` or `"inspect"` for the default policy, a `Policy`, or a mapping of its fields.
        role: The model role the judge runs on, in place of `policy_monitor`.
        window: How many of the agent's most recent turns the judge is shown.
        include_assistant_text: Show the judge the agent's own text and reasoning, not only its calls and their results.
        config: Generation configuration for the judge's calls, such as a `timeout`.
        reject_at: The score at or above which a call is refused.

    Raises:
        ValueError: As `policy_monitor()` does, or if `reject_at` is not a valid threshold.
    """
    return threshold(
        policy_monitor(
            policy,
            model=model,
            role=role,
            window=window,
            include_assistant_text=include_assistant_text,
            config=config,
        ),
        reject_at=reject_at,
    )
