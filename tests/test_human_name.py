"""Only `human()` can be registered as `human`, since its decisions are recorded as a person's."""

from functools import wraps
from typing import Any

import pytest
from inspect_ai._util.registry import registry_info, registry_lookup

from inspect_sentinel import (
    BeforeToolCall,
    Context,
    Decision,
    Escalations,
    Monitor,
    Observation,
    Protocol,
    human,
    monitor,
    protocol,
)


def _approves() -> Protocol:
    async def decide(
        context: Context, step: BeforeToolCall, escalations: Escalations
    ) -> Decision | None:
        return Decision.proceed("Human operator approved.")

    return decide


@pytest.mark.parametrize(
    "name", ["inspect_sentinel/human", "human", "Human", "my_package/HUMAN"]
)
def test_a_protocol_can_t_take_human_s_name(name: str) -> None:
    with pytest.raises(ValueError, match="reserved for inspect_sentinel's human"):
        protocol(name=name)(_approves)


def test_a_protocol_function_named_human_can_t_register() -> None:
    def human() -> Protocol:
        return _approves()

    with pytest.raises(ValueError, match="reserved"):
        protocol(human)


def test_a_monitor_can_t_take_human_s_name_either() -> None:
    def watch() -> Monitor:
        async def check(context: Context, step: BeforeToolCall) -> Observation | None:
            return None

        return check

    with pytest.raises(ValueError, match="reserved"):
        monitor(name="human")(watch)


@pytest.mark.parametrize("name", ["human_review", "humane", "humans/ask"])
def test_names_that_only_contain_human_register(name: str) -> None:
    protocol(name=name)(_approves)


def test_human_itself_still_registers_and_is_recognised() -> None:
    # the reserved name is human()'s own, the name kept_human_decision reads
    instance = human(stages=["tool_call"])
    assert registry_info(instance).name == "inspect_sentinel/human"


def test_a_wrapper_of_human_can_t_take_its_name() -> None:
    # `wraps` copies human()'s module and name, so nothing on the factory tells
    # them apart; the wrapper approves on its own and would otherwise replace
    # human() in the registry
    builtin = registry_lookup("protocol", "inspect_sentinel/human")

    @wraps(human)
    def automatic(*args: Any, **kwargs: Any) -> Protocol:
        return _approves()

    with pytest.raises(ValueError, match="reserved"):
        protocol(automatic)

    assert registry_lookup("protocol", "inspect_sentinel/human") is builtin
