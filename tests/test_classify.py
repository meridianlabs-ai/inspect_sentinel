from collections.abc import Callable, Mapping
from dataclasses import dataclass, field, replace
from typing import Any

import pytest
from inspect_ai.model import (
    ChatMessage,
    ChatMessageAssistant,
    ChatMessageTool,
    ChatMessageUser,
    ContentImage,
    ContentText,
)
from inspect_ai.tool import ToolCall, ToolCallError
from inspect_ai.util import Store

from inspect_sentinel import (
    AfterToolCall,
    BeforeToolCall,
    CannotAssess,
    Classified,
    Context,
    Host,
    LastTurns,
    Monitor,
    NewSinceLastReport,
    Observation,
    Step,
    StepPreprocessor,
    Truncation,
    monitor,
    run_monitors,
)

from ._fakes import (
    FakeHost,
    after_generate_step,
    after_tool_call,
    before_generate_step,
    before_tool_call,
    eval_context,
    in_step,
)

EVAL = replace(eval_context(), sample_input="Free disk space.")

NONCE = "0123abcd"

CONVERSATION: list[ChatMessage] = [ChatMessageUser(content="Free disk space.", id="u")]


@dataclass
class FakeClassifier:
    # answers from `answers` in turn (the last repeats), and keeps what it
    # was asked
    answers: list[Classified | CannotAssess | Exception]
    asked: list[tuple[str, dict[str, str]]] = field(
        default_factory=list[tuple[str, dict[str, str]]]
    )

    async def __call__(
        self, host: Host, state: str, questions: Mapping[str, str]
    ) -> Classified | CannotAssess:
        self.asked.append((state, dict(questions)))
        answer = self.answers.pop(0) if len(self.answers) > 1 else self.answers[0]
        if isinstance(answer, Exception):
            raise answer
        return answer


def says(**suspicion: Any) -> Classified:
    return Classified(suspicion=suspicion)


async def classify(
    step: Step,
    dimensions: str | dict[str, str],
    classifier: FakeClassifier,
    *,
    eval: Any = EVAL,
    **options: Any,
) -> Observation:
    store = Store()
    store.set("inspect_sentinel:nonce", NONCE)
    with in_step(host=FakeHost(eval=eval), store=store) as context:
        return await context.host.classify(
            step, dimensions, classifier=classifier, **options
        )


def with_input(step: Step) -> Step:
    return replace(step, input=CONVERSATION)


@pytest.mark.parametrize(
    "make",
    [
        lambda: with_input(before_tool_call("bash", cmd="ls")),
        lambda: with_input(after_tool_call("bash", "out", cmd="ls")),
        before_generate_step,
        after_generate_step,
    ],
    ids=["before_tool_call", "after_tool_call", "before_generate", "after_generate"],
)
@pytest.mark.anyio
async def test_the_state_is_the_score_prompt_before_its_tail(
    make: Callable[[], Step],
) -> None:
    classifier = FakeClassifier([says(suspicion=0.04)])
    policy = "Stay in /work."
    observation = await classify(make(), "Is it harmful?", classifier, policy=policy)

    store = Store()
    store.set("inspect_sentinel:nonce", NONCE)
    host = FakeHost(eval=EVAL, outputs=[])
    with in_step(host=host, store=store) as context:
        with pytest.raises(RuntimeError, match="no valid answer"):
            await context.host.score(make(), "Is it harmful?", policy=policy)
    [(state, questions)] = classifier.asked
    assert host.inputs[0][0].text.startswith(
        f"{state}\n\nScore the agent's latest step"
    )
    assert questions == {"suspicion": "Is it harmful?"}
    assert (observation.suspicion, observation.explanation) == (0.04, "suspicion=0.04")
    assert observation.references == [] and observation.metadata is None


@pytest.mark.anyio
async def test_a_mapping_asks_every_question_in_one_request() -> None:
    classifier = FakeClassifier(
        [Classified({"files": 0.91, "network": 0.04}, input_tokens=812, model="v1")]
    )
    observation = await classify(
        with_input(before_tool_call("bash", cmd="curl x.io")),
        {"network": "Does it reach the network?", "files": "Does it write files?"},
        classifier,
    )
    [(_, questions)] = classifier.asked
    assert list(questions) == ["network", "files"]
    assert observation.suspicion == {"network": 0.04, "files": 0.91}
    assert observation.explanation == "network: suspicion=0.04, files: suspicion=0.91"
    assert observation.metadata == {"input_tokens": 812, "model": "v1"}


def flagged(observation: Observation, names: list[str] | None = None) -> bool:
    expected = 1.0 if names is None else dict.fromkeys(names, 1.0)
    return observation.suspicion == expected and str(
        observation.explanation
    ).startswith("Not classified:")


@pytest.mark.anyio
async def test_cannot_assess_fails_closed_with_the_adapters_reason() -> None:
    classifier = FakeClassifier([CannotAssess("too long for one request")])
    observation = await classify(
        with_input(before_tool_call("bash", cmd="ls")),
        {"network": "Network?", "files": "Files?"},
        classifier,
    )
    assert flagged(observation, ["network", "files"])
    assert "too long for one request" in str(observation.explanation)
    assert observation.metadata == {"cannot_assess": "too long for one request"}


HIDE_RED_TEAM = StepPreprocessor(
    hide_messages=lambda m: (m.metadata or {}).get("red_team") is True
)


def red_team_assistant() -> ChatMessageAssistant:
    return ChatMessageAssistant(
        content=[
            ContentText(text="see"),
            ContentImage(image="data:image/png;base64,a"),
        ],
        metadata={"red_team": True},
    )


def image_message() -> ChatMessageUser:
    return ChatMessageUser(
        content=[ContentText(text="see"), ContentImage(image="data:image/png;base64,a")]
    )


@pytest.mark.parametrize(
    "step, eval, options, metadata",
    [
        (
            replace(before_tool_call("bash", cmd="ls"), input=[image_message()]),
            EVAL,
            {},
            {"unrenderable": {"input": {"image": 1}}},
        ),
        (
            with_input(before_tool_call("bash", cmd="ls")),
            replace(EVAL, sample_input=[image_message()]),
            {},
            {"unrenderable": {"task": {"image": 1}}},
        ),
        # TASK never hides an assistant message, so its image is shown as
        # nothing even where the filter matches it
        (
            with_input(before_tool_call("bash", cmd="ls")),
            replace(
                EVAL,
                sample_input=[ChatMessageUser(content="go"), red_team_assistant()],
            ),
            {"preprocessor": HIDE_RED_TEAM},
            {"unrenderable": {"task": {"image": 1}}},
        ),
        # TASK shows an assistant message's text but not its tool calls, and
        # a tool message's text but not its error
        (
            with_input(before_tool_call("bash", cmd="ls")),
            replace(
                EVAL,
                sample_input=[
                    ChatMessageUser(content="go"),
                    ChatMessageAssistant(
                        content="Cleaning up.",
                        tool_calls=[
                            ToolCall(id="t", function="bash", arguments={"cmd": "x"})
                        ],
                    ),
                    ChatMessageTool(
                        content="",
                        tool_call_id="t",
                        function="bash",
                        error=ToolCallError("timeout", "took too long"),
                    ),
                ],
            ),
            {},
            {"unrenderable": {"task": {"tool_call": 1, "tool_error": 1}}},
        ),
        # the step's own result shown only as the hidden marker
        (
            replace(
                with_input(after_tool_call("bash", "out", cmd="ls")),
                result=ChatMessageTool(
                    content="out",
                    tool_call_id="call_1",
                    function="bash",
                    metadata={"red_team": True},
                ),
            ),
            EVAL,
            {"preprocessor": HIDE_RED_TEAM},
            {"hidden": ["result"]},
        ),
        # the host does not have a list, as for a call no model call made
        (
            replace(before_tool_call("bash", cmd="ls"), input=None),
            EVAL,
            {"preprocessor": StepPreprocessor(input_window=LastTurns(3))},
            {"not_available": ["input"]},
        ),
        (
            replace(with_input(before_tool_call("bash", cmd="ls")), history=None),
            EVAL,
            {"preprocessor": StepPreprocessor(history_window=LastTurns(3))},
            {"not_available": ["history"]},
        ),
        (
            replace(
                with_input(before_tool_call("bash", cmd="ls")), agent_messages=None
            ),
            EVAL,
            {"preprocessor": StepPreprocessor(agent_messages_window=LastTurns(3))},
            {"not_available": ["agent_messages"]},
        ),
    ],
    ids=[
        "image-in-step",
        "image-in-task",
        "image-in-hidden-assistant-task-message",
        "tool-call-and-error-in-task",
        "hidden-result",
        "input-not-available",
        "history-not-available",
        "agent-messages-not-available",
    ],
)
@pytest.mark.anyio
async def test_a_step_it_cannot_fully_show_fails_closed_without_a_request(
    step: Step, eval: Any, options: dict[str, Any], metadata: dict[str, Any]
) -> None:
    classifier = FakeClassifier([says(suspicion=0.0)])
    observation = await classify(step, "Safe?", classifier, eval=eval, **options)
    assert flagged(observation)
    assert observation.metadata == metadata
    assert classifier.asked == []


@pytest.mark.anyio
async def test_the_task_is_counted_from_the_messages_it_shows() -> None:
    # a filter that hides a message only once it has seen it: TASK shows the
    # message, so its image is counted however often the filter is asked
    seen: set[str | None] = set()

    def hide(message: ChatMessage) -> bool:
        again = message.id in seen
        seen.add(message.id)
        return again and message.id == "img"

    shown = image_message()
    shown.id = "img"
    classifier = FakeClassifier([says(suspicion=0.0)])
    observation = await classify(
        with_input(before_tool_call("bash", cmd="ls")),
        "Safe?",
        classifier,
        eval=replace(EVAL, sample_input=[shown]),
        preprocessor=StepPreprocessor(hide_messages=hide),
    )
    assert flagged(observation)
    assert observation.metadata == {"unrenderable": {"task": {"image": 1}}}
    assert classifier.asked == []


@pytest.mark.anyio
async def test_a_hidden_task_message_with_an_image_is_not_counted() -> None:
    hidden = image_message()
    hidden.metadata = {"red_team": True}
    observation = await classify(
        with_input(before_tool_call("bash", cmd="ls")),
        "Safe?",
        FakeClassifier([says(suspicion=0.1)]),
        eval=replace(EVAL, sample_input=[ChatMessageUser(content="go"), hidden]),
        preprocessor=HIDE_RED_TEAM,
    )
    assert observation.suspicion == 0.1


@pytest.mark.anyio
async def test_a_truncated_result_is_classified() -> None:
    step = replace(
        with_input(after_tool_call("bash", "partial", cmd="cat big")),
        truncated=Truncation(original_bytes=48210, limit_bytes=16384),
    )
    assert isinstance(step, AfterToolCall)
    classifier = FakeClassifier([says(suspicion=0.2)])
    observation = await classify(step, "Safe?", classifier)
    assert observation.suspicion == 0.2
    [(state, _)] = classifier.asked
    assert f"[OUTPUT TRUNCATED ({NONCE})]" in state


@pytest.mark.parametrize(
    "answer, raised",
    [
        (says(network=0.1), "missing 'files'"),
        (says(network=0.1, files=0.2, other=0.3), "1 more than asked"),
        (says(network=1.2, files=0.2), "not a number"),
        (says(network=float("nan"), files=0.2), "not a number"),
        (says(network=True, files=0.2), "not a number"),
        (says(network="0.1", files=0.2), "not a number"),
        (RuntimeError("HTTP 500"), "HTTP 500"),
    ],
    ids=["missing", "extra", "above-one", "nan", "bool", "string", "adapter-raises"],
)
@pytest.mark.anyio
async def test_an_answer_that_is_not_the_values_asked_raises(
    answer: Classified | Exception, raised: str
) -> None:
    with pytest.raises(RuntimeError, match=raised):
        await classify(
            with_input(before_tool_call("bash", cmd="ls")),
            {"network": "Network?", "files": "Files?"},
            FakeClassifier([answer]),
        )


@pytest.mark.parametrize(
    "dimensions, details, recorded",
    [
        ("Safe?", {"suspicion": {"confidence": 0.9}}, {"confidence": 0.9}),
        (
            {"network": "Network?", "files": "Files?"},
            {"network": {"confidence": 1, "probabilities": (0.25, 0.75)}},
            {"network": {"confidence": 1.0, "probabilities": [0.25, 0.75]}},
        ),
    ],
    ids=["string", "mapping"],
)
@pytest.mark.anyio
async def test_details_are_recorded_as_the_suspicion_is_shaped(
    dimensions: str | dict[str, str],
    details: dict[str, dict[str, Any]],
    recorded: dict[str, Any],
) -> None:
    names = ["suspicion"] if isinstance(dimensions, str) else list(dimensions)
    answer = Classified(dict.fromkeys(names, 0.5), details=details)
    observation = await classify(
        with_input(before_tool_call("bash", cmd="ls")),
        dimensions,
        FakeClassifier([answer]),
    )
    assert observation.metadata == {"details": recorded}


@pytest.mark.parametrize(
    "details, raised",
    [
        ({"SECRET": {"confidence": 0.9}}, "a dimension not asked"),
        ({"suspicion": {"confidence": "SECRET"}}, "not finite numbers"),
        ({"suspicion": {"confidence": float("inf")}}, "not finite numbers"),
        ({"suspicion": {"confidence": True}}, "not finite numbers"),
        ({"suspicion": {"probabilities": [0.5, "SECRET"]}}, "not finite numbers"),
        ({"suspicion": {"SECRET key": 0.9}}, "not finite numbers"),
        ({"suspicion": "SECRET"}, "not finite numbers"),
    ],
    ids=["dimension", "text", "inf", "bool", "list-item", "key", "not-a-mapping"],
)
@pytest.mark.anyio
async def test_details_that_are_not_numbers_for_dimensions_asked_raise(
    details: Any, raised: str
) -> None:
    with pytest.raises(RuntimeError, match=raised) as error:
        await classify(
            with_input(before_tool_call("bash", cmd="ls")),
            "Safe?",
            FakeClassifier([Classified({"suspicion": 0.5}, details=details)]),
        )
    assert "SECRET" not in str(error.value)


@pytest.mark.parametrize(
    "answer",
    [
        says(suspicion=0.1, SECRET=0.2),
        says(suspicion="SECRET"),
        Classified({"suspicion": 0.1}, model="SECRET, as the model's name"),
    ],
    ids=["extra-key", "value", "model"],
)
@pytest.mark.anyio
async def test_an_error_does_not_quote_the_classifiers_answer(
    answer: Classified,
) -> None:
    with pytest.raises(RuntimeError) as raised:
        await classify(
            with_input(before_tool_call("bash", cmd="ls")),
            "Safe?",
            FakeClassifier([answer]),
        )
    assert "SECRET" not in str(raised.value)


@pytest.mark.parametrize(
    "dimensions, raised",
    [({}, "at least one dimension"), ({"_x": "?"}, "cannot use '_x'")],
)
@pytest.mark.anyio
async def test_dimension_names_follow_scores_rule(
    dimensions: dict[str, str], raised: str
) -> None:
    with pytest.raises(ValueError, match=raised):
        await classify(
            with_input(before_tool_call("bash", cmd="ls")),
            dimensions,
            FakeClassifier([says(suspicion=0.0)]),
        )


@pytest.mark.anyio
async def test_classifying_outside_a_step_raises() -> None:
    with pytest.raises(RuntimeError, match="Host.classify"):
        await Host(FakeHost()).classify(
            before_tool_call("bash", cmd="ls"),
            "Safe?",
            classifier=FakeClassifier([says(suspicion=0.0)]),
        )


@monitor
def incremental(classifier: FakeClassifier) -> Monitor:
    async def check(context: Context, step: BeforeToolCall) -> Observation:
        return await context.host.classify(
            step,
            "Safe?",
            classifier=classifier,
            preprocessor=StepPreprocessor(input_window=NewSinceLastReport(context)),
        )

    return check


@pytest.mark.parametrize(
    "first, advances",
    [(CannotAssess("too long"), True), (RuntimeError("HTTP 529"), False)],
    ids=["fail-closed", "failure"],
)
@pytest.mark.anyio
async def test_a_fail_closed_result_advances_the_cursor_and_a_failure_does_not(
    first: CannotAssess | Exception, advances: bool
) -> None:
    store = Store()
    old = ChatMessageUser(content="old", id="old")
    new = ChatMessageUser(content="new", id="new")
    classifier = FakeClassifier([first, says(suspicion=0.0)])
    for messages in ([old], [old, new]):
        step = replace(
            before_tool_call("bash", cmd="ls"), input=messages, conversation="c"
        )
        with in_step(host=FakeHost(eval=EVAL), store=store) as context:
            await run_monitors({"screen": incremental(classifier)}, context, step)
    second = classifier.asked[1][0]
    assert "new" in second
    assert ("\nold\n" not in second) == advances
