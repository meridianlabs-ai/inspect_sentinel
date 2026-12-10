from collections.abc import Generator

import pytest
from inspect_ai.model import GenerateConfig

from tests.sidecar._traffic import JUDGE_CALLS


@pytest.fixture
def judge_calls() -> Generator[list[tuple[str, GenerateConfig]]]:
    """The calls that reach a `noting/` judge model during the test: each model's name, and the config its call reached the provider with."""
    JUDGE_CALLS.clear()
    yield JUDGE_CALLS
    JUDGE_CALLS.clear()
