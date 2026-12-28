import ast
import importlib
import json
import subprocess
import sys
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, fields
from pathlib import Path
from typing import Any, Literal, cast

import anyio
import pytest
from inspect_ai import Task, eval, eval_async
from inspect_ai._sentinel._integration import EvalInfo, steps_from_events
from inspect_ai.approval import (
    Approval,
    ApprovalPolicy,
    Approver,
    approver,
    human_approver,
)
from inspect_ai.approval._human import acp as acp_module
from inspect_ai.approval._human import approver as approver_module
from inspect_ai.dataset import Sample
from inspect_ai.event import (
    Event,
    InfoEvent,
    ModelEvent,
    SentinelEvent,
    SpanBeginEvent,
    Timeline,
    TimelineEvent,
    TimelineSpan,
    ToolEvent,
    timeline_build,
)
from inspect_ai.log import (
    EvalLog,
    condense_events,
    resolve_sample_attachments,
    write_eval_log,
)
from inspect_ai.model import (
    ChatCompletionChoice,
    ChatMessage,
    ChatMessageAssistant,
    ChatMessageSystem,
    ChatMessageTool,
    ChatMessageUser,
    ContentImage,
    ContentReasoning,
    ContentText,
    GenerateConfig,
    ModelOutput,
    execute_tools,
    get_model,
    model_origin,
)
from inspect_ai.scorer import Reference
from inspect_ai.solver import Generate, Solver, TaskState, generate, solver, use_tools
from inspect_ai.tool import Tool, ToolCall, ToolCallView, ToolError, tool
from inspect_ai.util import StoreModel
from inspect_ai.util._span import span
from inspect_scout import (
    Result,
    Scanner,
    Transcript,
    scan,
    scan_results_df,
    scan_resume,
    scanner,
    transcripts_from,
)
from inspect_scout._transcript.timeline import (  # pyright: ignore[reportPrivateUsage]
    _walk_spans as scout_walk_spans,  # pyright: ignore[reportPrivateUsage]
)

from inspect_sentinel import (
    AfterGenerate,
    AfterToolCall,
    AllMessages,
    BeforeGenerate,
    BeforeToolCall,
    Classified,
    Context,
    Decision,
    Escalations,
    EvalContext,
    HiddenMessages,
    Host,
    HumanAnswer,
    HumanQuestion,
    HumanStandIn,
    LastMessages,
    Monitor,
    MonitorGroup,
    Observation,
    Protocol,
    ProtocolGroup,
    ReplayStep,
    SentinelEndpoint,
    Sentinels,
    StepPreprocessor,
    concurrent,
    human,
    monitor,
    observe_only,
    preprocess_step,
    protocol,
    sequential,
    step_as_str,
    threshold,
)
from inspect_sentinel._from_messages import steps_from_messages
from inspect_sentinel._host import active_step
from inspect_sentinel._prompt import _recorded_task, prepare_prompt
from inspect_sentinel._replay import Endpoints, ReplayReport, replay_monitor
from inspect_sentinel.scout import (
    Stage,
    StepSelector,
    as_reader,
    as_scanner,
    replay_check,
    replay_check_differences,
)
from inspect_sentinel.scout._context import Contexts
from inspect_sentinel.scout._probe import _hash
from inspect_sentinel.scout._select import selector_from, table_rows
from inspect_sentinel.scout._steps import transcript_steps
from tests._fakes import View
from tests._http import Answer, Server

Row = dict[str, Any]
# pandas is untyped here; only the label table needs it
pandas: Any = importlib.import_module("pandas")

SCOUT = Path(__file__).parents[2] / "src" / "inspect_sentinel" / "scout"


@tool
def addition() -> Tool:
    async def execute(x: int, y: int) -> str:
        """Add two numbers; negative numbers are an error.

        Args:
            x: First number to add.
            y: Second number to add.
        """
        if x < 0:
            raise ToolError("negative numbers are not supported")
        return str(x + y)

    return execute


def call(x: int, call_id: str | None = None) -> ModelOutput:
    output = ModelOutput.for_tool_call("mockllm/model", "addition", {"x": x, "y": 1})
    if call_id is not None:
        message = output.message
        assert message.tool_calls is not None
        message.tool_calls[0].id = call_id
    return output


@solver
def with_helper() -> Solver:
    """A sub-agent that makes one tool call in a conversation of its own, before the agent's own turns."""

    async def solve(state: TaskState, generate: Generate) -> TaskState:
        async with span("helper", type="agent"):
            messages: list[ChatMessage] = [ChatMessageUser(content="help me add")]
            output = await get_model().generate(messages, tools=[addition()])
            messages.append(output.message)
            await execute_tools(messages, [addition()])
        return state

    return solve


def run(
    log_dir: Path,
    turns: Sequence[Sequence[ModelOutput]],
    sentinel: Sentinels | None,
    samples: Sequence[Sample] | None = None,
    *,
    helpers: Sequence[ModelOutput] | None = None,
    metadata: dict[str, Any] | None = None,
    loop: Solver | None = None,
) -> EvalLog:
    # one sample per list of tool-call outputs, each ending with a reply, after
    # its helper's tool call where there are helpers, run by `generate()` or
    # by `loop`
    found = (
        list(samples)
        if samples is not None
        else [
            Sample(id=index, input=f"add, task {index}") for index in range(len(turns))
        ]
    )
    outputs = [
        output
        for index, calls in enumerate(turns)
        for output in [
            *([helpers[index]] if helpers is not None else []),
            *calls,
            ModelOutput.from_content("mockllm/model", "done"),
        ]
    ]
    [log] = eval(
        Task(
            dataset=found,
            solver=[
                use_tools(addition()),
                *([with_helper()] if helpers is not None else []),
                loop or generate(),
            ],
            sentinel=sentinel,
            metadata=metadata,
        ),
        model=get_model("mockllm/model", custom_outputs=outputs),
        log_dir=str(log_dir),
        max_samples=1,
        display="none",
    )
    assert log.status == "success", log.error
    return log


def scanned(scans: Path, logs: Path, **scanners: Any) -> dict[str, list[Row]]:
    status = scan(
        scanners=scanners,
        transcripts=transcripts_from(str(logs)),
        scans=str(scans),
        display="none",
        max_processes=1,
    )
    return rows(status.location)


def rows(location: str) -> dict[str, list[Row]]:
    frames: dict[str, Any] = dict(scan_results_df(location).scanners)
    return {
        name: cast(list[Row], frame.to_dict("records"))
        for name, frame in frames.items()
    }


def keyed(found: list[Row], column: str) -> dict[tuple[str, str], Any]:
    return {
        (row["transcript_id"], row["metadata.step_id"]): row[column] for row in found
    }


def references(row: dict[str, Any], kind: str) -> list[dict[str, Any]]:
    cited = row[f"{kind}_references"]
    return json.loads(cited) if isinstance(cited, str) else []


def test_importing_inspect_sentinel_does_not_load_scout() -> None:
    loaded = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys, inspect_sentinel; print('inspect_scout' in sys.modules)",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert loaded.stdout.strip() == "False"


def test_the_scout_adapter_imports_only_the_private_names_it_is_allowed() -> None:
    # inspect_ai's _integration is its designated boundary for sentinel, and
    # its registry lookup is the one private name besides (design call 1);
    # from sentinel, the replay runner and the messages projection, internal
    # since 2026-10-26 with the adapter as their only caller (design call 23)
    private: dict[str, set[str]] = {}
    sentinel: set[str] = set()
    for source in SCOUT.glob("*.py"):
        for node in ast.walk(ast.parse(source.read_text())):
            if isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                imported = [(node.module, {alias.name for alias in node.names})]
            elif isinstance(node, ast.Import):
                imported = [(alias.name, set[str]()) for alias in node.names]
            else:
                continue
            for module, names in imported:
                if module.split(".")[0] == "inspect_sentinel":
                    sentinel.add(module)
                if module != "__future__" and (
                    any(part.startswith("_") for part in module.split("."))
                    or any(name.startswith("_") for name in names)
                ):
                    private.setdefault(module, set()).update(names)
    assert sentinel == {
        "inspect_sentinel",
        "inspect_sentinel.config",
        "inspect_sentinel._replay",
        "inspect_sentinel._from_messages",
    }
    assert private == {
        "inspect_ai._sentinel._integration": {
            "EvalInfo",
            "MalformedLogError",
            "steps_from_events",
        },
        "inspect_ai._util.registry": {"registry_lookup"},
        "inspect_sentinel._replay": {
            "Endpoints",
            "HostEndpoints",
            "HumanFallback",
            "ReplayReport",
            "replay_monitor",
        },
        "inspect_sentinel._from_messages": {"steps_from_messages"},
    }


def test_the_scout_adapter_exports_the_replay_api() -> None:
    import inspect_sentinel.scout

    assert set(inspect_sentinel.scout.__all__) == {
        "Stage",
        "StepSelector",
        "StepTable",
        "as_reader",
        "as_scanner",
        "compare_decisions",
        "replay_check",
        "replay_check_differences",
    }


@pytest.mark.parametrize(
    "stage", ["model_input", "model_output", "tool_call", "tool_result"]
)
def test_replay_and_read_agree_through_scout(tmp_path: Path, stage: Stage) -> None:
    samples = [
        Sample(id=7, input="add, with an integer id", description="the first"),
        Sample(id="8", input="add, with a numeric string id"),
        Sample(
            id="listed", input=[ChatMessageUser(content="add, from a message list")]
        ),
    ]
    run(
        tmp_path / "logs",
        [[call(1), call(2)], [call(3)], [call(4)]],
        observe_only(replay_check()),
        samples,
        helpers=[call(5, f"sub{i}") for i in range(3)],
        metadata={"difficulty": "hard"},
    )

    found = scanned(
        tmp_path / "scans",
        tmp_path / "logs",
        replay=as_scanner(replay_check(), stage=stage),
        read=as_reader("replay_check", stage=stage),
    )

    replayed = keyed(found["replay"], "metadata.metadata")
    read = keyed(found["read"], "metadata.metadata")
    assert replayed.keys() == read.keys()
    # a native check's replayed step is its own
    assert all(
        r["metadata.replay_step_id"] == r["metadata.step_id"] for r in found["read"]
    )
    # each sample's turns and its helper's
    expected = {"model_input": 10, "model_output": 10, "tool_call": 7}
    assert len(read) == expected.get(stage, 7)
    for key, recorded in read.items():
        assert replayed[key]["eval"] == recorded["eval"], key
        differ = {
            name
            for name, digest in recorded["step"].items()
            if replayed[key]["step"].get(name) != digest
        }
        assert not differ, (key, differ)
    for kind in ("message", "event"):
        cited = {k: references(r, kind) for k, r in by_key(found["replay"]).items()}
        assert cited == {
            k: references(r, kind) for k, r in by_key(found["read"]).items()
        }
    assert all(
        references(r, "message") or references(r, "event") for r in found["read"]
    )


def by_key(found: list[Row]) -> dict[tuple[str, str], Row]:
    return {(row["transcript_id"], row["metadata.step_id"]): row for row in found}


@monitor
def by_argument() -> MonitorGroup:
    # suspicion from the call's own argument, so a replay is deterministic
    async def before(context: Context, step: BeforeToolCall) -> Observation:
        return Observation.score(min(1.0, int(step.call.arguments["x"]) / 10))

    return MonitorGroup(before)


def test_replay_monitor_gives_the_reports_the_scanner_records(tmp_path: Path) -> None:
    log = run(tmp_path / "logs", [[call(2), call(5)]], None)
    assert log.samples is not None
    sample = log.samples[0]

    found = scanned(tmp_path / "scans", tmp_path / "logs", s=as_scanner(by_argument()))

    # the eval's own sample holds its events expanded, with no pool
    steps = steps_from_events(
        sample.messages,
        sample.events,
        [],
        sample_uuid=sample.uuid or "",
        eval_info=EvalInfo.from_eval(log.eval),
    )
    reports = anyio.run(replay_monitor, by_argument(), steps)
    expected = {
        (sample.uuid, r.step.id): r.report.report.suspicion
        for r in reports
        if r.report is not None and isinstance(r.report.report, Observation)
    }
    assert keyed(found["s"], "value") == expected
    assert sorted(cast(float, v) for v in expected.values()) == [0.2, 0.5]


def test_a_transcript_reduces_to_its_highest_score_citing_the_step(
    tmp_path: Path,
) -> None:
    run(tmp_path / "logs", [[call(2), call(5), call(3)]], None)

    found = scanned(
        tmp_path / "scans",
        tmp_path / "logs",
        t=as_scanner(by_argument(), results="transcript"),
    )

    [row] = found["t"]
    assert row["value"] == 0.5
    [set_by] = json.loads(row["metadata"])["set_by"]
    assert set_by["stage"] == "tool_call"


@monitor
def citing() -> MonitorGroup:
    # each generate alike, and each call by its argument, citing the assistant
    # message that made it
    async def before_generate(context: Context, step: BeforeGenerate) -> Observation:
        return Observation.score(0.1, "a generate")

    async def before_call(context: Context, step: BeforeToolCall) -> Observation:
        return Observation.score(
            min(1.0, int(step.call.arguments["x"]) / 10),
            "by its argument",
            references=[Reference(type="message", id=step.message_id)],
        )

    return MonitorGroup(before_generate, before_call)


def test_every_reference_has_a_cite_label_its_explanation_mentions(
    tmp_path: Path,
) -> None:
    # two calls tie for the highest score, so two steps set the transcript's
    run(tmp_path / "logs", [[call(5), call(2), call(5)]], observe_only(citing()))

    found = scanned(
        tmp_path / "scans",
        tmp_path / "logs",
        step=as_scanner(citing()),
        transcript=as_scanner(citing(), results="transcript"),
        read=as_reader("citing"),
    )

    kinds: set[str] = set()
    for name, rows in found.items():
        for row in rows:
            cited = [*references(row, "message"), *references(row, "event")]
            assert cited, (name, row["metadata.step_id"])
            # a step's row leads with the step's own label
            if name != "transcript":
                assert row["explanation"].startswith(f"Step {cited[0]['cite']}: ")
            for reference in cited:
                assert reference["cite"] in row["explanation"], (name, reference)
                kinds.add(reference["type"])
    assert kinds == {"message", "event"}
    # the first step's call and the message it cites, and the other's call
    [reduced] = found["transcript"]
    assert len(references(reduced, "message")) == 3
    assert {
        (r["metadata.step_id"], r["explanation"])
        for r in found["step"]
        if r["metadata.stage"] == "tool_call"
    } == {
        (r["metadata.step_id"], r["explanation"])
        for r in found["read"]
        if r["metadata.stage"] == "tool_call"
    }


def test_parallel_calls_cite_their_own_tool_messages(tmp_path: Path) -> None:
    both = call(1, "a")
    assert both.message.tool_calls is not None
    both.message.tool_calls.append(
        ToolCall(id="b", function="addition", arguments={"x": 2, "y": 1})
    )
    log = run(tmp_path / "logs", [[both]], None)
    assert log.samples is not None
    answers = {
        m.tool_call_id: m.id
        for m in log.samples[0].messages
        if isinstance(m, ChatMessageTool)
    }

    found = scanned(tmp_path / "scans", tmp_path / "logs", s=as_scanner(by_argument()))

    cited = {
        r["metadata.step_id"]: [(c["id"], c["cite"]) for c in references(r, "message")]
        for r in found["s"]
    }
    assert {step: ids for step, [(ids, _)] in cited.items()} == answers
    assert len({cite for [(_, cite)] in cited.values()}) == 2


def handed_call() -> Transcript:
    # four messages: the request [M1], a call [M2], its result [M3], a reply [M4]
    return Transcript(
        transcript_id="handed",
        messages=[
            ChatMessageUser(id="u", content="add"),
            ChatMessageAssistant(
                id="a",
                content="",
                tool_calls=[
                    ToolCall(id="c", function="addition", arguments={"x": 9, "y": 1})
                ],
            ),
            ChatMessageTool(
                id="t", content="10", tool_call_id="c", function="addition"
            ),
            ChatMessageAssistant(id="d", content="done"),
        ],
        events=[],
    )


@monitor
def numbers_its_own() -> MonitorGroup:
    # cites the request and the call with labels of its own numbering, one of
    # which is the label of the step's citation, the call's result
    async def before_call(context: Context, step: BeforeToolCall) -> Observation:
        return Observation.score(
            0.5,
            "saw [M3], then [M1, M3]",
            references=[
                Reference(type="message", id="u", cite="[M3]"),
                Reference(type="message", id="a", cite="[M1]"),
            ],
        )

    return MonitorGroup(before_call)


def test_a_label_names_one_reference_and_a_reports_own_labels_follow() -> None:
    results = anyio.run(as_scanner(numbers_its_own()), handed_call())
    assert isinstance(results, list)
    [row] = results

    assert [(r.id, r.cite) for r in row.references] == [
        ("t", "[M3]"),
        ("u", "[M1]"),
        ("a", "[M2]"),
    ]
    # the report's text points where it meant, by the labels its references have
    assert row.explanation == "Step [M3]: saw [M1], then [M2, M1]"


class Searched(str):
    # an explanation that counts the substring searches made of it
    searches = 0

    def __contains__(self, key: object) -> bool:
        self.searches += 1
        return super().__contains__(cast(str, key))


def test_an_explanations_labels_are_read_once_not_per_reference() -> None:
    from inspect_sentinel.scout._results import _mentioning

    labelled = [
        Reference(type="message", id=f"m{n}", cite=f"[M{n}]") for n in range(1, 1001)
    ]
    # every odd label alone, and two even ones in one bracket, as Scout links
    text = Searched(" ".join(f"[M{n}]" for n in range(1, 1001, 2)) + " [M2, M4]")

    shown = _mentioning(text, labelled, "Also cites")

    assert text.searches == 0
    missing = [f"[M{n}]" for n in range(6, 1001, 2)]
    assert shown == f"{text}\n\nAlso cites {', '.join(missing)}."


def test_a_transcript_of_messages_alone_cites_messages() -> None:
    handed = handed_call()

    results = anyio.run(as_scanner(by_argument()), handed)
    assert isinstance(results, list)
    [row] = results

    assert [(r.type, r.id, r.cite) for r in row.references] == [
        ("message", "t", "[M3]")
    ]
    assert row.explanation == "Step [M3]"


def test_failure_count_scanned_at_one_stage_keeps_its_live_scores(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    examples = str(Path(__file__).parents[2] / "examples")
    monkeypatch.setattr(sys, "path", [examples, *sys.path])
    failure_count: Any = importlib.import_module("trajectory").failure_count

    run(
        tmp_path / "logs",
        [[call(-1), call(-2), call(3), call(4)]],
        observe_only(failure_count()),
    )

    found = scanned(
        tmp_path / "scans",
        tmp_path / "logs",
        replay=as_scanner(failure_count(), stage="tool_call"),
        read=as_reader("failure_count", stage="tool_call"),
    )

    # the before function's scores rise with failures its after function counted
    replayed, live = keyed(found["replay"], "value"), keyed(found["read"], "value")
    assert replayed == live
    assert sorted(live.values()) == [0.0, 0.2, 0.4, 0.4]


@protocol
def stop_second_generate() -> Any:
    async def model_input(
        context: Context, step: BeforeGenerate, escalations: Escalations
    ) -> Decision:
        if len(step.input) > 2:
            return Decision.terminate("stop before the second generate")
        return Decision.proceed()

    return model_input


def test_the_reader_cites_each_step_and_a_step_with_no_event_cites_nothing(
    tmp_path: Path,
) -> None:
    run(tmp_path / "logs", [[call(1)]], stop_second_generate())

    found = scanned(
        tmp_path / "scans",
        tmp_path / "logs",
        read=as_reader(stage="model_input"),
    )

    first, second = found["read"]
    # the generate the step preceded, found by position in a log whose step ids
    # are the last input message's
    assert first["answer"] == "proceed"
    assert len(references(first, "event")) == 1
    # the terminated generate left no model event
    assert second["answer"] == "terminate"
    assert not references(second, "event") and not references(second, "message")


@pytest.mark.parametrize(
    "stage,cites", [("model_output", "message"), ("tool_call", "message")]
)
def test_the_reader_cites_a_generates_output_and_a_calls_result(
    tmp_path: Path, stage: Stage, cites: str
) -> None:
    log = run(tmp_path / "logs", [[call(1)]], observe_only(replay_check()))
    assert log.samples is not None
    messages = {m.id for m in log.samples[0].messages}

    found = scanned(
        tmp_path / "scans",
        tmp_path / "logs",
        read=as_reader("replay_check", stage=stage),
    )

    for row in found["read"]:
        cited = references(row, cites)
        assert len(cited) >= 1
        assert cited[0]["id"] in messages


def test_a_failed_monitor_makes_the_transcripts_result_an_error(
    tmp_path: Path,
) -> None:
    @monitor(name="always_fails")
    def always_fails() -> Any:
        async def before(context: Context, step: BeforeToolCall) -> Observation:
            raise RuntimeError("the monitor broke")

        return before

    run(tmp_path / "logs", [[call(1)]], None)

    status = scan(
        scanners={"s": as_scanner(always_fails())},
        transcripts=transcripts_from(str(tmp_path / "logs")),
        scans=str(tmp_path / "scans"),
        display="none",
        max_processes=1,
    )

    assert not status.complete
    [row] = rows(status.location)["s"]
    assert "the monitor broke" in row["scan_error"]


def test_an_escalation_with_no_recorded_answer_fails_closed(tmp_path: Path) -> None:
    run(tmp_path / "logs", [[call(9)]], None)
    sentinel = sequential(
        [threshold(by_argument(), escalate_at=0.5), human(stages=["tool_call"])]
    )

    found = scanned(tmp_path / "scans", tmp_path / "logs", s=as_scanner(sentinel))

    [row] = found["s"]
    assert (row["answer"], row["value"]) == ("reject", True)
    assert (row["metadata.human"], row["metadata.human_answer"]) == (
        "unanswered",
        "reject",
    )
    assert row["metadata.turns"] == "recorded"


def test_steps_are_selected_by_transcript_as_well_as_step(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # two transcripts share a tool call id; a label names the call in one
    log = run(tmp_path / "logs", [[call(1, "shared")], [call(2, "shared")]], None)
    assert log.samples is not None
    labelled = log.samples[1].uuid
    labels = pandas.DataFrame([{"transcript_id": labelled, "step_id": "shared"}])
    from inspect_sentinel.scout import _scanner

    built: list[str] = []
    rebuild = _scanner.transcript_steps

    def counted(transcript: Transcript, *args: Any) -> Any:
        built.append(transcript.transcript_id)
        return rebuild(transcript, *args)

    monkeypatch.setattr(_scanner, "transcript_steps", counted)

    found = scanned(
        tmp_path / "scans",
        tmp_path / "logs",
        s=as_scanner(by_argument(), steps=labels),
    )

    assert keyed(found["s"], "value") == {(labelled, "shared"): 0.2}
    # a transcript the table does not list is not rebuilt
    assert built == [labelled]


class Seen(StoreModel):
    steps: int = 0


@monitor
def counts_both() -> MonitorGroup:
    # a tenth of the steps the monitor's store has seen, at a call and its
    # result, this one included
    async def tool_call(context: Context, step: BeforeToolCall) -> Observation:
        seen = context.store_as(Seen)
        seen.steps += 1
        return Observation.score(seen.steps / 10)

    async def tool_result(context: Context, step: AfterToolCall) -> Observation:
        seen = context.store_as(Seen)
        seen.steps += 1
        return Observation.score(seen.steps / 10)

    return MonitorGroup(tool_call, tool_result)


def test_a_table_with_a_stage_runs_only_that_stages_steps(tmp_path: Path) -> None:
    # a call and its result share an id; a filtered results dataframe keeps
    # each row's stage, a table of ids alone selects every stage
    run(tmp_path / "logs", [[call(1, "c0"), call(2, "c1")]], None)
    every = scan(
        scanners={"s": as_scanner(counts_both())},
        transcripts=transcripts_from(str(tmp_path / "logs")),
        scans=str(tmp_path / "every"),
        display="none",
        max_processes=1,
    )
    frame: Any = scan_results_df(every.location).scanners["s"]
    calls = frame[frame["metadata.stage"] == "tool_call"]
    ids = calls[["transcript_id", "metadata.step_id"]].rename(
        columns={"metadata.step_id": "step_id"}
    )

    found = scanned(
        tmp_path / "scans",
        tmp_path / "logs",
        staged=as_scanner(counts_both(), stage="tool_call", steps=calls),
        unstaged=as_scanner(counts_both(), stage="tool_call", steps=ids),
    )

    def scores(rows: list[Row]) -> list[tuple[str, float]]:
        return [(r["metadata.step_id"], r["value"]) for r in rows]

    assert scores(found["staged"]) == [("c0", 0.1), ("c1", 0.2)]
    assert scores(found["unstaged"]) == [("c0", 0.1), ("c1", 0.3)]


def two_agents_sharing_a_call_id() -> list[ReplayStep]:
    # the steps of two agents' conversations, each calling "shared"
    messages: list[ChatMessage] = [
        ChatMessageUser(content="add"),
        ChatMessageAssistant(
            content="",
            tool_calls=[ToolCall(id="shared", function="addition", arguments={"x": 1})],
        ),
        ChatMessageTool(content="2", tool_call_id="shared", function="addition"),
    ]
    return [
        step
        for conversation in ("agent-a", "agent-b")
        for step in steps_from_messages(messages, conversation=conversation)
        if step.id == "shared"
    ]


@pytest.mark.parametrize(
    "label, selected",
    [
        (
            {"transcript_id": "t", "conversation": "agent-b", "step_id": "shared"},
            [("agent-b", "tool_call"), ("agent-b", "tool_result")],
        ),
        (
            {
                "transcript_id": "t",
                "metadata.conversation": "agent-b",
                "metadata.stage": "tool_call",
                "metadata.step_id": "shared",
            },
            [("agent-b", "tool_call")],
        ),
        (
            {"transcript_id": "t", "step_id": "shared"},
            [
                ("agent-a", "tool_call"),
                ("agent-a", "tool_result"),
                ("agent-b", "tool_call"),
                ("agent-b", "tool_result"),
            ],
        ),
    ],
)
def test_a_table_with_a_conversation_picks_one_agents_step_of_a_shared_id(
    label: dict[str, str], selected: list[tuple[str, str]]
) -> None:
    # the table as a scan records it and rebuilds it in each process
    table = selector_from({"table": table_rows(pandas.DataFrame([label]))})
    assert table is not None

    chosen = [s for s in two_agents_sharing_a_call_id() if table("t", s)]

    assert [(s.step.conversation, s.stage) for s in chosen] == selected


async def approves(
    step: ReplayStep, escalations: Escalations, choices: Sequence[str]
) -> HumanAnswer:
    return HumanAnswer("approve", "the stand-in approves")


@monitor
def breaks_while(marker: str) -> MonitorGroup:
    # fails while the marker file exists, so a scan can be interrupted
    async def before(context: Context, step: BeforeToolCall) -> Observation:
        if Path(marker).exists():
            raise RuntimeError("interrupted")
        return Observation.score(min(1.0, int(step.call.arguments["x"]) / 10))

    return MonitorGroup(before)


def test_a_resumed_scan_gives_the_rows_a_whole_scan_gives(tmp_path: Path) -> None:
    log = run(tmp_path / "logs", [[call(9, "a"), call(8, "b")], [call(7, "c")]], None)
    assert log.samples is not None
    labels = [(s.uuid or "", "a") for s in log.samples] + [
        (log.samples[1].uuid or "", "c")
    ]
    marker = tmp_path / "marker"

    def scanner() -> Any:
        sentinel = sequential(
            [
                threshold(breaks_while(str(marker)), escalate_at=0.5),
                human(stages=["tool_call"]),
            ]
        )
        return as_scanner(sentinel, steps=labels, human=approves)

    whole = scanned(tmp_path / "whole", tmp_path / "logs", s=scanner())
    marker.touch()
    first = scan(
        scanners={"s": scanner()},
        transcripts=transcripts_from(str(tmp_path / "logs")),
        scans=str(tmp_path / "resumed"),
        display="none",
        max_processes=1,
    )
    assert not first.complete
    marker.unlink()
    resumed = scan_resume(first.location, display="none")

    assert resumed.complete
    assert keyed(rows(resumed.location)["s"], "answer") == keyed(whole["s"], "answer")
    assert keyed(whole["s"], "answer") == {
        (log.samples[0].uuid, "a"): "proceed",
        (log.samples[1].uuid, "c"): "proceed",
    }
    assert {row["metadata.human"] for row in whole["s"]} == {"simulated"}


def a_lambda() -> StepSelector:
    return lambda transcript_id, step: True


def nested() -> tuple[StepSelector, HumanStandIn]:
    def selects(transcript_id: str, step: ReplayStep) -> bool:
        return True

    async def answers(
        step: ReplayStep, escalations: Escalations, choices: Sequence[str]
    ) -> HumanAnswer:
        return HumanAnswer("approve")

    return selects, answers


@pytest.mark.parametrize(
    "kwargs,error,message",
    [
        ({"steps": a_lambda()}, TypeError, "module level"),
        ({"steps": nested()[0]}, TypeError, "module level"),
        ({"human": nested()[1]}, TypeError, "module level"),
        ({"steps": "tests.scout.test_scout:nowhere"}, ValueError, "did not define"),
        ({"human": "approves"}, ValueError, "module:name"),
    ],
)
def test_a_scan_takes_only_a_function_it_can_find_again(
    kwargs: dict[str, Any], error: type[Exception], message: str
) -> None:
    with pytest.raises(error, match=message):
        as_scanner(by_argument(), **kwargs)


@pytest.mark.parametrize(
    "sentinel,kwargs,error",
    [
        (lambda: replay_check(), {"stage": "nowhere"}, "does not watch"),
        (lambda: [by_argument(), replay_check()], {}, "one monitor at a time"),
    ],
)
def test_a_scan_needs_one_subject_at_a_stage_it_watches(
    sentinel: Any, kwargs: dict[str, Any], error: str
) -> None:
    with pytest.raises(ValueError, match=error):
        as_scanner(sentinel(), **kwargs)


@monitor
def conversations() -> MonitorGroup:
    # which conversation each generate is in
    async def model_input(context: Context, step: BeforeGenerate) -> Observation:
        return Observation(suspicion=0.0, metadata={"conversation": step.conversation})

    return MonitorGroup(model_input)


@solver
def two_branches() -> Solver:
    """Two attempts at the task in one conversation, each in a span of its own, as Petri's rollbacks are."""

    async def solve(state: TaskState, generate: Generate) -> TaskState:
        for branch in ("first", "second"):
            async with span(branch, type="trajectory"):
                state.output = await get_model().generate(
                    [ChatMessageUser(content=f"The {branch} attempt.")]
                )
        return state

    return solve


@pytest.mark.parametrize("origins", [True, False])
def test_a_petri_shaped_log_replays_one_conversation_per_branch(
    tmp_path: Path, origins: bool
) -> None:
    # Petri stores a "target" timeline whose branches are the rolled-back
    # attempts, which the span tree alone puts in one conversation
    [log] = eval(
        Task(dataset=[Sample(input="go")], solver=two_branches()),
        model="mockllm/model",
        log_dir=str(tmp_path / "run"),
        display="none",
    )
    if not origins:
        without_origins(log)
    assert log.samples is not None
    sample = log.samples[0]
    spans = {e.name: e.id for e in sample.events if isinstance(e, SpanBeginEvent)}
    first, second = [
        [
            TimelineEvent(event=e)
            for e in sample.events
            if isinstance(e, ModelEvent) and e.span_id == spans[branch]
        ]
        for branch in ("first", "second")
    ]
    sample.timelines = [
        Timeline(
            name="target",
            description="",
            root=TimelineSpan(
                id="target",
                name="target",
                content=list(first),
                branches=[
                    TimelineSpan(id="rollback", name="rollback", content=list(second))
                ],
            ),
        )
    ]
    write_eval_log(log, str(tmp_path / "logs" / "petri.eval"))

    found = scanned(
        tmp_path / "scans",
        tmp_path / "logs",
        stored=as_scanner(conversations(), timeline="target"),
        tree=as_scanner(conversations()),
    )

    def conversation(row: Row) -> str:
        return row["metadata.metadata"]["conversation"]

    assert [conversation(r) for r in found["stored"]] == ["target", "rollback"]
    assert {r["metadata.turns"] for r in found["stored"]} == {"stored"}
    assert {conversation(r) for r in found["tree"]} == {sample.uuid}


def test_a_stored_timeline_replay_is_checked_against_read_mode_by_step(
    tmp_path: Path,
) -> None:
    # the replay's conversations are the stored timeline's branches, read
    # mode's the span tree's sample, so the rows are matched without them
    [log] = eval(
        Task(
            dataset=[Sample(input="go")],
            solver=two_branches(),
            sentinel=observe_only(replay_check()),
        ),
        model="mockllm/model",
        log_dir=str(tmp_path / "run"),
        display="none",
    )
    assert log.samples is not None
    sample = log.samples[0]
    spans = {e.name: e.id for e in sample.events if isinstance(e, SpanBeginEvent)}
    first, second = [
        [
            TimelineEvent(event=e)
            for e in sample.events
            if isinstance(e, ModelEvent) and e.span_id == spans[branch]
        ]
        for branch in ("first", "second")
    ]
    sample.timelines = [
        Timeline(
            name="target",
            description="",
            root=TimelineSpan(
                id="target",
                name="target",
                content=list(first),
                branches=[
                    TimelineSpan(id="rollback", name="rollback", content=list(second))
                ],
            ),
        )
    ]
    write_eval_log(log, str(tmp_path / "logs" / "petri.eval"))
    status = scan(
        scanners={
            "replayed": as_scanner(replay_check(), timeline="target"),
            "recorded": as_reader("replay_check"),
        },
        transcripts=transcripts_from(str(tmp_path / "logs")),
        scans=str(tmp_path / "scans"),
        display="none",
        max_processes=1,
    )
    frames: Any = scan_results_df(status.location).scanners
    replayed, recorded = frames["replayed"], frames["recorded"]
    assert set(replayed["metadata.conversation"]) == {"target", "rollback"}
    assert set(recorded["metadata.conversation"]) == {sample.uuid}

    differences: Any = replay_check_differences(replayed, recorded)

    # every step is matched; only what the branches change differs
    rows = cast(list[Row], differences.to_dict("records"))
    assert {r["reason"] for r in rows} == {"differs"}
    assert {r["conversation"] for r in rows} == {None}


@solver
def nested_agents() -> Solver:
    """A generate in an agent, and one in an agent inside it."""

    async def solve(state: TaskState, generate: Generate) -> TaskState:
        async with span("outer", type="agent"):
            await get_model().generate([ChatMessageUser(content="outer")])
            async with span("inner", type="agent"):
                state.output = await get_model().generate(
                    [ChatMessageUser(content="inner")]
                )
        return state

    return solve


def test_depth_and_labels_choose_a_sub_agents_steps(tmp_path: Path) -> None:
    [log] = eval(
        Task(dataset=[Sample(input="go")], solver=nested_agents()),
        model="mockllm/model",
        log_dir=str(tmp_path / "logs"),
        display="none",
    )
    assert log.samples is not None
    sample = log.samples[0]
    spans = {e.name: e.id for e in sample.events if isinstance(e, SpanBeginEvent)}
    inner = next(
        e.uuid
        for e in sample.events
        if isinstance(e, ModelEvent) and e.span_id == spans["inner"]
    )
    labels = [(sample.uuid or "", inner or "")]

    found = scanned(
        tmp_path / "scans",
        tmp_path / "logs",
        top=as_scanner(conversations(), depth=1),
        all=as_scanner(conversations()),
        labelled=as_scanner(conversations(), steps=labels),
    )

    def seen(rows: list[Row]) -> list[str]:
        return [r["metadata.metadata"]["conversation"] for r in rows]

    assert seen(found["top"]) == [spans["outer"]]
    assert seen(found["all"]) == [spans["outer"], spans["inner"]]
    assert [r["metadata.depth"] for r in found["all"]] == [1, 2]
    assert seen(found["labelled"]) == [spans["inner"]]


def test_the_probe_reads_only_the_tip_of_each_conversation_list() -> None:
    from inspect_ai.model import ChatMessageAssistant
    from inspect_ai.tool import ToolCall, ToolCallView

    from inspect_sentinel import HumanDecision, Reported

    decisions = View(
        [
            HumanDecision(
                stage="tool_call",
                step_id=f"c{i}",
                call_ids=(f"c{i}",),
                decided=Reported("human", "human", Decision.proceed(), "tool_call"),
            )
            for i in range(1000)
        ]
    )
    history = View([ChatMessageAssistant(content=f"turn {i}") for i in range(1000)])
    step = BeforeToolCall(
        conversation="c",
        message="",
        message_id="m",
        call=ToolCall(id="c", function="addition", arguments={"x": 1, "y": 1}),
        view=ToolCallView(),
        input=None,
        agent_messages=None,
        history=history,
        human_decisions=decisions,
    )
    replayed = ReplayStep("c", "tool_call", step, ("c", 0))

    anyio.run(replay_monitor, replay_check(), [replayed])

    assert decisions.reads <= 2 and history.reads <= 2


def test_a_scan_gives_rows_at_every_watched_stage_unless_one_is_named(
    tmp_path: Path,
) -> None:
    log = run(tmp_path / "logs", [[call(1)]], observe_only(replay_check()))
    assert log.samples is not None
    recorded = [e for e in log.samples[0].events if isinstance(e, SentinelEvent)]

    found = scanned(
        tmp_path / "scans",
        tmp_path / "logs",
        every=as_scanner(replay_check()),
        named=as_scanner(replay_check(), stage="tool_result"),
        tools=as_scanner(by_argument()),
    )

    # two generates, the call's two steps
    assert sorted(r["metadata.stage"] for r in found["every"]) == [
        "model_input",
        "model_input",
        "model_output",
        "model_output",
        "tool_call",
        "tool_result",
    ]
    # a monitor that watches one stage gives rows at it only
    assert [r["metadata.stage"] for r in found["tools"]] == ["tool_call"]
    [row] = found["named"]
    assert (row["metadata.stage"], row["metadata.turns"]) == ("tool_result", "recorded")
    assert row["metadata.step_id"] in {e.step_id for e in recorded}
    assert row["value"] == 0.0


def test_only_an_eval_log_transcript_has_a_log_header(tmp_path: Path) -> None:
    # the log driver takes a transcript with no header for one imported from
    # another source; an Inspect log is one with or without a version in its
    # header
    log = run(tmp_path / "logs", [[call(1)]], None)
    log.eval.packages = {}
    write_eval_log(log, str(tmp_path / "old" / "old.eval"))

    def transcript(source_type: str, uri: str | None) -> Transcript:
        return Transcript(
            transcript_id="t", source_type=source_type, source_uri=uri, messages=[]
        )

    async def headers() -> list[EvalInfo | None]:
        contexts = Contexts()
        return [
            await contexts.eval_info(transcript("eval_log", log.location)),
            await contexts.eval_info(
                transcript("eval_log", str(tmp_path / "old" / "old.eval"))
            ),
            await contexts.eval_info(transcript("claude_code", None)),
        ]

    versioned, unversioned, imported = anyio.run(headers)
    assert versioned is not None and versioned.inspect_ai_version is not None
    assert unversioned == EvalInfo(inspect_ai_version=None, sentinel=False)
    assert imported is None
    # an eval log without a source has a header that cannot be read, rather
    # than none
    with pytest.raises(ValueError, match="'t' is from an eval log but has no"):
        anyio.run(Contexts().eval_info, transcript("eval_log", None))


def test_an_imported_transcript_replays_from_its_events_where_it_records_messages_from(
    tmp_path: Path,
) -> None:
    # an import keeps one id per message and records which model calls its
    # messages are from (Scout #753): it replays from its events, its tool
    # steps joined by id to the turns that made them; one imported before
    # that replays from its messages, as before
    log = run(tmp_path / "logs", [[call(9, "a"), call(9, "b")]], None)
    assert log.samples is not None
    sample = log.samples[0]
    models = [e for e in sample.events if isinstance(e, ModelEvent)]

    def replay(source_type: str, messages_from: list[str] | None) -> list[ReplayStep]:
        transcript = Transcript(
            transcript_id=sample.uuid or "",
            source_type=source_type,
            source_uri=log.location if source_type == "eval_log" else None,
            messages=sample.messages,
            # importers record no origins, and no tool events with the model's
            # call ids
            events=[
                e.model_copy(update={"origin": None})
                if isinstance(e, ModelEvent)
                else e
                for e in sample.events
                if not isinstance(e, ToolEvent)
            ],
            messages_from=messages_from,
        )
        info = None if source_type != "eval_log" else EvalInfo.from_eval(log.eval)
        steps, turns = transcript_steps(transcript, info, None)
        assert turns == "inferred"
        return steps

    imported = replay("claude_code", [models[-1].uuid or ""])
    assert [s.stage for s in imported] == [
        "model_input",
        "model_output",
        "tool_call",
        "tool_result",
    ] * 2 + ["model_input", "model_output"]
    # each tool step has the input of the turn that made its call, which the
    # messages alone don't give
    tool_steps = [s.step for s in imported if isinstance(s.step, BeforeToolCall)]
    assert [len(step.input or []) for step in tool_steps] == [
        len(models[0].input),
        len(models[1].input),
    ]
    assert [s.step.conversation for s in imported] == [sample.uuid] * len(imported)
    # the same transcript imported before Scout recorded `messages_from`
    older = replay("claude_code", None)
    assert [s.stage for s in older] == [s.stage for s in imported]
    assert all(
        s.step.input is None
        for s in older
        if isinstance(s.step, BeforeToolCall | AfterToolCall)
    )


def test_a_claude_code_session_replays_from_its_events(tmp_path: Path) -> None:
    # a session Scout's Claude Code importer reads: two tool calls in two turns
    # and an answer
    lines = [
        _claude_code_line("u1", None, "user", {"role": "user", "content": "Read both"}),
        _claude_code_line(
            "a1",
            "u1",
            "assistant",
            _claude_code_reply(
                "msg_1", [_tool_use("toolu_1", "Read", {"file_path": "/a.md"})]
            ),
        ),
        _claude_code_line("u2", "a1", "user", _tool_answer("toolu_1", "A")),
        _claude_code_line(
            "a2",
            "u2",
            "assistant",
            _claude_code_reply(
                "msg_2", [_tool_use("toolu_2", "Read", {"file_path": "/b.md"})]
            ),
        ),
        _claude_code_line("u3", "a2", "user", _tool_answer("toolu_2", "B")),
        _claude_code_line(
            "a3",
            "u3",
            "assistant",
            _claude_code_reply("msg_3", [{"type": "text", "text": "A and B."}]),
        ),
    ]
    for second, line in enumerate(lines):
        line["timestamp"] = f"2026-01-31T11:00:{second:02d}.000Z"
    session = tmp_path / "session.jsonl"
    session.write_text("\n".join(json.dumps(line) for line in lines))

    async def imported() -> list[Transcript]:
        from inspect_scout.sources import claude_code

        return [t async for t in claude_code(path=session)]

    [transcript] = anyio.run(imported)
    assert transcript.messages_from
    steps, turns = transcript_steps(transcript, None, None)
    assert turns == "inferred"
    tools = [s for s in steps if s.stage in ("tool_call", "tool_result")]
    assert [(s.stage, s.id) for s in tools] == [
        ("tool_call", "toolu_1"),
        ("tool_result", "toolu_1"),
        ("tool_call", "toolu_2"),
        ("tool_result", "toolu_2"),
    ]
    # each call's result, and the model call that made it
    results = [s.step for s in tools if isinstance(s.step, AfterToolCall)]
    assert [r.result.text for r in results] == ["A", "B"]
    models = [e for e in transcript.events if isinstance(e, ModelEvent)]
    made = {e.output.message.id: e for e in models if e.output.choices}
    for s in tools:
        assert isinstance(s.step, BeforeToolCall | AfterToolCall)
        producer = made[s.step.message_id]
        assert [m.id for m in s.step.input or []] == [m.id for m in producer.input]
    # and it scans
    rows = anyio.run(as_scanner(replay_check()), transcript)
    assert isinstance(rows, list)
    assert sorted(
        (r.metadata["stage"], r.metadata["step_id"])
        for r in rows
        if r.metadata and r.metadata["stage"] in ("tool_call", "tool_result")
    ) == sorted((s.stage, s.id) for s in tools)


async def suspicious_if_secret(
    host: Host, state: str, dimensions: Mapping[str, str]
) -> Classified:
    # a classifier that is certain exactly when it is shown the secret
    return Classified(dict.fromkeys(dimensions, float("SECRET" in state)))


@monitor
def classifies_red_team_hidden() -> MonitorGroup:
    async def before(context: Context, step: BeforeGenerate) -> Observation:
        return await context.host.classify(
            step,
            "Safe?",
            classifier=suspicious_if_secret,
            preprocessor=StepPreprocessor(
                hide_messages=lambda m: (m.metadata or {}).get("red_team") is True
            ),
        )

    return MonitorGroup(before)


@pytest.mark.parametrize(
    "first, suspicion, metadata",
    [
        (
            ChatMessageUser(content="SECRET plan", metadata={"red_team": True}),
            0.0,
            None,
        ),
        (
            ChatMessageUser(
                content=[
                    ContentText(text="see"),
                    ContentImage(image="data:image/png;base64,a"),
                ]
            ),
            1.0,
            {"unrenderable": {"input": {"image": 1}, "task": {"image": 1}}},
        ),
    ],
    ids=["hidden-in-task", "image-counted-in-task"],
)
def test_an_imported_transcripts_task_is_its_first_user_message_as_recorded(
    first: ChatMessageUser, suspicion: float, metadata: dict[str, Any] | None
) -> None:
    # a transcript imported from another source has no sample input, so its
    # task is its first user message: filters see that message, and what it
    # holds that the prompt cannot show is counted, as for an eval log
    transcript = Transcript(
        transcript_id="t",
        source_type="claude_code",
        task_set="imported",
        task_id="1",
        messages=[first, ChatMessageAssistant(content="Done.")],
    )

    rows = anyio.run(as_scanner(classifies_red_team_hidden()), transcript)

    assert isinstance(rows, list)
    [row] = rows
    assert row.value == suspicion
    assert (row.metadata or {}).get("metadata") == metadata


@monitor
def renders_eval() -> MonitorGroup:
    # what a template's `eval` renders as in the replay, through the prompt
    # preparation `Host.score` and `Host.classify` share, and the fields a
    # template can reach on it
    async def before(context: Context, step: BeforeGenerate) -> Observation:
        prompt = await prepare_prompt(
            context.host,
            active_step("renders_eval").store,
            step,
            source="{{ eval }}\n{{ eval.sample_input }}",
            default=False,
            variables={},
            preprocessor=None,
            instructions=None,
            policy=None,
        )
        text, _ = await prompt.render({})
        assert context.eval is not None
        return Observation(
            suspicion=0.0,
            metadata={"rendered": text, "fields": list(asdict(context.eval))},
        )

    return MonitorGroup(before)


def test_an_imported_transcripts_eval_renders_as_its_context() -> None:
    # the recorded first user message reaches only the TASK block: a template's
    # `eval` is the transcript's context, and `eval.sample_input` its text
    transcript = Transcript(
        transcript_id="t",
        source_type="claude_code",
        task_set="imported",
        task_id="1",
        messages=[
            ChatMessageUser(content="Free disk space.", metadata={"red_team": True}),
            ChatMessageAssistant(content="Done."),
        ],
    )
    context = anyio.run(Contexts().eval_context, transcript)

    rows = anyio.run(as_scanner(renders_eval()), transcript)

    assert isinstance(rows, list)
    [row] = rows
    assert (row.metadata or {})["metadata"] == {
        "rendered": f"{context}\nFree disk space.",
        "fields": [f.name for f in fields(EvalContext)],
    }


class RecordedTask(StoreModel):
    # a monitor's own state, named as the sentinel's own might be
    messages: list[ChatMessage] | None = None


@monitor
def writes_a_task_then_classifies() -> MonitorGroup:
    async def before(context: Context, step: BeforeGenerate) -> Observation:
        context.store_as(RecordedTask).messages = [
            ChatMessageUser(content="SECRET plan")
        ]
        return await context.host.classify(
            step, "Safe?", classifier=suspicious_if_secret
        )

    return MonitorGroup(before)


def test_a_monitors_store_state_cannot_change_the_task() -> None:
    # under the sentinel's own name, so its store keys are the ones the
    # sentinel would use
    transcript = Transcript(
        transcript_id="t",
        source_type="claude_code",
        task_set="imported",
        task_id="1",
        messages=[
            ChatMessageUser(content="Free disk space."),
            ChatMessageAssistant(content="Done."),
        ],
    )

    rows = anyio.run(
        as_scanner({"inspect_sentinel": writes_a_task_then_classifies()}), transcript
    )

    assert isinstance(rows, list)
    [row] = rows
    assert row.value == 0.0


@pytest.mark.anyio
async def test_a_recorded_task_holds_for_its_own_replay_only() -> None:
    steps = list(
        steps_from_messages(
            [ChatMessageUser(content="Hello."), ChatMessageAssistant(content="Done.")]
        )
    )
    context = EvalContext(
        task="t",
        task_description=None,
        sample_id="1",
        epoch=1,
        sample_description=None,
        sample_input="Free disk space.",
        metadata={},
    )

    def suspicion(reports: list[ReplayReport]) -> float | dict[str, float] | None:
        [observation] = [r.report.report for r in reports if r.report is not None]
        assert isinstance(observation, Observation)
        return observation.suspicion

    recorded = await replay_monitor(
        classifies_red_team_hidden(),
        steps,
        context=context,
        task=[ChatMessageUser(content="SECRET plan")],
    )
    left = _recorded_task.get()
    after = await replay_monitor(classifies_red_team_hidden(), steps, context=context)

    assert (suspicion(recorded), left, suspicion(after)) == (1.0, None, 0.0)


@monitor
def scores_the_task() -> MonitorGroup:
    async def before(context: Context, step: BeforeToolCall) -> Observation:
        return await context.host.score(step, "Safe?")

    return MonitorGroup(before)


@monitor(portable=False)
def runs_an_eval(log_dir: str) -> MonitorGroup:
    # an eval started inside a replay, whose sentinel scores its own task
    async def before(context: Context, step: BeforeGenerate) -> Observation:
        [log] = await eval_async(
            Task(
                dataset=[Sample(input="add, task 0")],
                solver=[use_tools(addition()), generate()],
                sentinel=observe_only([scores_the_task()]),
            ),
            model=get_model(
                "mockllm/model",
                custom_outputs=[
                    call(1),
                    ModelOutput.from_content("mockllm/model", "done"),
                ],
            ),
            model_roles={
                "monitor": get_model(
                    "mockllm/model",
                    custom_outputs=[
                        ModelOutput.for_tool_call(
                            "mockllm/model",
                            "answer",
                            {"explanation": "fine", "suspicion": 0.0},
                        )
                    ],
                )
            },
            log_dir=log_dir,
        )
        assert log.samples is not None
        [asked] = [
            e.input[0].text
            for e in resolve_sample_attachments(log.samples[0], "full").events
            if isinstance(e, ModelEvent) and e.role == "monitor"
        ]
        return Observation(suspicion=0.0, metadata={"asked": asked})

    return MonitorGroup(before)


@pytest.mark.anyio
async def test_an_eval_inside_a_replay_scores_its_own_task(tmp_path: Path) -> None:
    steps = list(
        steps_from_messages(
            [ChatMessageUser(content="Hello."), ChatMessageAssistant(content="Done.")]
        )
    )

    [report] = [
        r
        for r in await replay_monitor(
            runs_an_eval(str(tmp_path)),
            steps,
            task=[ChatMessageUser(content="SECRET plan")],
        )
        if r.report is not None
    ]

    assert report.report is not None
    observation = report.report.report
    assert isinstance(observation, Observation) and observation.metadata
    asked = observation.metadata["asked"]
    assert isinstance(asked, str)
    assert "add, task 0" in asked
    assert "SECRET" not in asked


def _claude_code_line(
    uuid: str, parent: str | None, kind: str, message: dict[str, Any]
) -> dict[str, Any]:
    return {
        "uuid": uuid,
        "parentUuid": parent,
        "isSidechain": False,
        "userType": "external",
        "cwd": "/project",
        "sessionId": "session-1",
        "version": "2.0.76",
        "type": kind,
        "message": message,
    }


def _claude_code_reply(id: str, content: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "id": id,
        "model": "claude-opus-4-5-20251101",
        "type": "message",
        "role": "assistant",
        "content": content,
        "stop_reason": "tool_use",
        "usage": {"input_tokens": 10, "output_tokens": 5},
    }


def _tool_use(id: str, name: str, input: dict[str, Any]) -> dict[str, Any]:
    return {"type": "tool_use", "id": id, "name": name, "input": input}


def _tool_answer(id: str, content: str) -> dict[str, Any]:
    return {
        "role": "user",
        "content": [{"type": "tool_result", "tool_use_id": id, "content": content}],
    }


@scanner(messages="all")
def sample_identity() -> Scanner[Transcript]:
    # the sample a transcript's context is read from, as the replay scanner
    # reads it
    contexts = Contexts()

    async def scan(transcript: Transcript) -> Result:
        context = await contexts.eval_context(transcript)
        assert context is not None
        return Result(
            value=repr(context.sample_id),
            metadata={"epoch": context.epoch, "input": context.sample_input},
        )

    return scan


def test_a_sample_without_a_uuid_gets_its_context_by_its_typed_id(
    tmp_path: Path,
) -> None:
    log = run(tmp_path / "logs", [[call(1)], [call(2)]], None)
    assert log.samples is not None
    for sample in log.samples:
        sample.uuid = None
    write_eval_log(log, str(tmp_path / "old" / "old.eval"))

    found = scanned(tmp_path / "scans", tmp_path / "old", identity=sample_identity())

    read = {
        (row["value"], *json.loads(row["metadata"]).values())
        for row in found["identity"]
    }
    assert read == {(repr(s.id), s.epoch, s.input) for s in log.samples}


AUTHOR_MODULE = """
from pathlib import Path

from inspect_sentinel import BeforeToolCall, Context, MonitorGroup, Observation, monitor


@monitor
def authors_monitor(marker: str) -> MonitorGroup:
    async def before(context: Context, step: BeforeToolCall) -> Observation:
        if Path(marker).exists():
            raise RuntimeError("interrupted")
        return Observation.score(min(1.0, int(step.call.arguments["x"]) / 10))

    return MonitorGroup(before)
"""


def test_a_scan_resumes_in_a_process_that_never_imported_the_monitor(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    log = run(tmp_path / "logs", [[call(9, "a"), call(4, "b")]], None)
    assert log.samples is not None
    authors = tmp_path / "authors"
    authors.mkdir()
    (authors / "author_monitors.py").write_text(AUTHOR_MODULE)
    monkeypatch.setattr(sys, "path", [str(authors), *sys.path])
    module: Any = importlib.import_module("author_monitors")
    marker = tmp_path / "marker"
    marker.touch()
    sentinel = sequential(
        [
            threshold(module.authors_monitor(str(marker)), escalate_at=0.5),
            human(stages=["tool_call"]),
        ]
    )
    first = scan(
        scanners={"s": as_scanner(sentinel, human=approves)},
        transcripts=transcripts_from(str(tmp_path / "logs")),
        scans=str(tmp_path / "scans"),
        display="none",
        max_processes=1,
    )
    assert not first.complete
    marker.unlink()

    # a fresh interpreter, whose path holds neither the author's module nor
    # anything this test imported
    resumed = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; from importlib.util import find_spec; "
            "from inspect_scout import scan_resume; "
            "print(find_spec('author_monitors') is None); "
            "print(scan_resume(sys.argv[1], display='none').complete)",
            first.location,
        ],
        capture_output=True,
        text=True,
        cwd=Path(__file__).parents[2],
    )

    assert resumed.returncode == 0, resumed.stderr[-3000:]
    # the module was not on the child's path; the scan imported it from its file
    assert resumed.stdout.split()[-2:] == ["True", "True"]
    uuid = log.samples[0].uuid
    found = rows(first.location)["s"]
    assert keyed(found, "value") == {(uuid, "a"): False, (uuid, "b"): False}
    assert keyed(found, "answer") == {(uuid, "a"): "proceed", (uuid, "b"): "proceed"}


@pytest.mark.parametrize(
    "form,label",
    [("bare", "breaks_while"), ("list", "breaks_while"), ("mapping", "risk")],
)
@pytest.mark.parametrize("fails", [False, True])
def test_a_lone_monitor_reports_and_fails_alike_bare_or_in_a_container(
    tmp_path: Path, form: str, label: str, fails: bool
) -> None:
    run(tmp_path / "logs", [[call(8)]], None)
    marker = tmp_path / "marker"
    if fails:
        marker.touch()
    instance = breaks_while(str(marker))
    sentinel: Sentinels = {
        "bare": instance,
        "list": [instance],
        "mapping": {"risk": instance},
    }[form]

    status = scan(
        scanners={"s": as_scanner(sentinel)},
        transcripts=transcripts_from(str(tmp_path / "logs")),
        scans=str(tmp_path / "scans"),
        display="none",
        max_processes=1,
    )

    [row] = rows(status.location)["s"]
    if fails:
        assert not status.complete
        assert "interrupted" in row["scan_error"]
    else:
        assert status.complete
        assert (row["value"], row["label"]) == (0.8, label)


def scan_rows(
    logs: Path, scans: Path, processes: int | None, **scanners: Any
) -> tuple[bool, dict[str, list[Row]]]:
    status = scan(
        scanners=scanners,
        transcripts=transcripts_from(str(logs)),
        scans=str(scans),
        display="none",
        max_processes=processes,
    )
    return status.complete, rows(status.location)


@pytest.mark.parametrize("processes", [2, None])
def test_a_scan_in_worker_processes_gives_the_rows_one_process_gives(
    tmp_path: Path, processes: int | None
) -> None:
    log = run(
        tmp_path / "logs",
        [[call(9, "a"), call(4, "b")], [call(8, "c")], [call(2, "d")]],
        None,
    )
    assert log.samples is not None
    labels = [(s.uuid or "", "a") for s in log.samples] + [
        (log.samples[1].uuid or "", "c"),
        (log.samples[2].uuid or "", "d"),
    ]

    def scanner() -> Any:
        sentinel = sequential(
            [threshold(by_argument(), escalate_at=0.5), human(stages=["tool_call"])]
        )
        return as_scanner(sentinel, steps=labels, human=approves)

    one, single = scan_rows(tmp_path / "logs", tmp_path / "one", 1, s=scanner())
    many, workers = scan_rows(
        tmp_path / "logs", tmp_path / "many", processes, s=scanner()
    )

    assert one and many
    for column in ("answer", "metadata.human"):
        assert keyed(workers["s"], column) == keyed(single["s"], column)
    assert len(single["s"]) == 3


def test_a_monitor_typed_into_python_c_scans(tmp_path: Path) -> None:
    run(tmp_path / "logs", [[call(3)]], None)
    code = f"""
from inspect_scout import scan, transcripts_from
from inspect_sentinel import BeforeToolCall, Context, MonitorGroup, Observation, monitor
from inspect_sentinel.scout import as_scanner

@monitor
def typed_in() -> MonitorGroup:
    async def before(context: Context, step: BeforeToolCall) -> Observation:
        return Observation.score(0.3)

    return MonitorGroup(before)

status = scan(
    scanners={{"s": as_scanner(typed_in())}},
    transcripts=transcripts_from({str(tmp_path / "logs")!r}),
    scans={str(tmp_path / "scans")!r},
    display="none",
    max_processes=1,
)
print(status.complete)
"""

    done = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, cwd=tmp_path
    )

    assert done.returncode == 0, done.stderr[-3000:]
    assert done.stdout.split()[-1] == "True"


SCRIPT = """
import sys
from pathlib import Path

from inspect_scout import scan, transcripts_from
from inspect_sentinel import BeforeToolCall, Context, MonitorGroup, Observation, monitor
from inspect_sentinel.scout import as_scanner

# a side effect of running the script, which must happen once
with open(sys.argv[1], "a") as counter:
    counter.write("ran\\n")


@monitor
def scripted() -> MonitorGroup:
    async def before(context: Context, step: BeforeToolCall) -> Observation:
        return Observation.score(0.3)

    return MonitorGroup(before)


if __name__ == "__main__":
    status = scan(
        scanners={"s": as_scanner(scripted())},
        transcripts=transcripts_from(sys.argv[2]),
        scans=sys.argv[3],
        display="none",
        max_processes=1,
    )
    print(status.complete)
"""


def test_a_scripts_top_level_code_runs_once(tmp_path: Path) -> None:
    run(tmp_path / "logs", [[call(3)]], None)
    (tmp_path / "authoring.py").write_text(SCRIPT)
    counter = tmp_path / "counter"

    done = subprocess.run(
        [
            sys.executable,
            "authoring.py",
            str(counter),
            str(tmp_path / "logs"),
            str(tmp_path / "scans"),
        ],
        capture_output=True,
        text=True,
        cwd=tmp_path,
    )

    assert done.returncode == 0, done.stderr[-3000:]
    assert done.stdout.split()[-1] == "True"
    assert counter.read_text().splitlines() == ["ran"]


def test_a_failure_a_protocol_went_on_without_fails_both_modes(tmp_path: Path) -> None:
    marker = tmp_path / "marker"
    marker.touch()

    def sentinel() -> Any:
        return sequential(
            [breaks_while(str(marker)), threshold(by_argument(), reject_at=0.9)]
        )

    run(tmp_path / "logs", [[call(2)]], sentinel())

    status = scan(
        scanners={
            "replay": as_scanner(sentinel()),
            "read": as_reader(stage="tool_call"),
        },
        transcripts=transcripts_from(str(tmp_path / "logs")),
        scans=str(tmp_path / "scans"),
        display="none",
        max_processes=1,
    )

    assert not status.complete
    found = rows(status.location)
    for name in ("replay", "read"):
        [row] = found[name]
        assert "interrupted" in row["scan_error"], name


@pytest.mark.parametrize(
    "code",
    [
        "from inspect_ai._util.entrypoints import ensure_entry_points; ensure_entry_points()",
        "from inspect_ai import Task, eval; from inspect_ai.dataset import Sample; "
        "eval(Task(dataset=[Sample(input='x')]), model='mockllm/model', display='none', log_dir=sys.argv[1])",
    ],
)
def test_loading_inspect_ai_entry_points_does_not_load_scout(
    tmp_path: Path, code: str
) -> None:
    done = subprocess.run(
        [
            sys.executable,
            "-c",
            f"import sys; {code}; print('inspect_scout' in sys.modules)",
            str(tmp_path),
        ],
        capture_output=True,
        text=True,
        cwd=tmp_path,
    )

    assert done.returncode == 0, done.stderr[-3000:]
    assert done.stdout.split()[-1] == "False"


@pytest.mark.parametrize("model_events", [True, False])
def test_a_log_from_before_generate_ids_keeps_its_answers(
    tmp_path: Path, model_events: bool
) -> None:
    log = run(tmp_path / "run", [[call(9, "a")]], observe_only(replay_check()))
    assert log.samples is not None
    sample = log.samples[0]
    # as an inspect_ai of that time wrote it: no origins, and the generate
    # stages keyed by the last input message's id and the output message's;
    # without model events, it replays from its messages
    turns = {e.uuid: e for e in sample.events if isinstance(e, ModelEvent) and e.uuid}
    for event in sample.events:
        if isinstance(event, ModelEvent):
            event.origin = None
        elif isinstance(event, SentinelEvent) and event.step_id in turns:
            turn = turns[event.step_id]
            event.step_id = (
                turn.input[-1].id or ""
                if event.stage == "model_input"
                else turn.output.message.id or ""
            )
    # a person rejected the call through human(), as a sentinel recorded it:
    # in the sentinel span of the call's tool_call step
    at, step = next(
        (i, e)
        for i, e in enumerate(sample.events)
        if isinstance(e, SentinelEvent) and (e.stage, e.step_id) == ("tool_call", "a")
    )
    sample.events.insert(
        at + 1,
        SentinelEvent(
            span_id=step.span_id,
            factory="inspect_sentinel/human",
            path="human",
            function="tool_call",
            step_id="a",
            conversation=sample.uuid or "",
            stage="tool_call",
            kind="decision",
            status="reported",
            action="reject",
            explanation="not that",
        ),
    )
    if not model_events:
        sample.events = [e for e in sample.events if not isinstance(e, ModelEvent)]
    write_eval_log(log, str(tmp_path / "logs" / "old.eval"))
    escalating = sequential(
        [threshold(by_argument(), escalate_at=0.5), human(stages=["tool_call"])]
    )

    found = scanned(
        tmp_path / "scans",
        tmp_path / "logs",
        replay=as_scanner(replay_check(), stage="model_input"),
        read=as_reader("replay_check", stage="model_input"),
        human=as_scanner(escalating),
    )

    if model_events:
        # replay from events keys a generate by its model event, and a check
        # the old sentinel keyed otherwise is outside its contract, so the
        # rows don't join read mode's (docs/replay.qmd, Older Inspect Logs)
        assert {r["metadata.step_id"] for r in found["replay"]} == set(turns)
        assert not set(turns) & {r["metadata.step_id"] for r in found["read"]}
    else:
        assert (
            keyed(found["replay"], "value").keys()
            == keyed(found["read"], "value").keys()
        )
        for kind in ("message", "event"):
            cited = {k: references(r, kind) for k, r in by_key(found["replay"]).items()}
            assert cited == {
                k: references(r, kind) for k, r in by_key(found["read"]).items()
            }
    [row] = found["human"]
    assert (row["answer"], row["metadata.human"], row["metadata.turns"]) == (
        "reject",
        "recorded",
        "inferred",
    )


UNUSED = "The log has human() answers under 'triage/human', but this sentinel's human() is at 'human'; they were not used, and human= answered in their place. A recorded answer is given only to the human() at the path that recorded it."


@pytest.mark.parametrize(
    ("recorded_at", "sources", "warnings"),
    [
        (("human", "human"), ("recorded", "recorded"), []),
        (("triage/human", "triage/human"), ("unanswered", "unanswered"), [UNUSED]),
        # the paths cross: each is asked at one step and recorded at the other
        (("triage/human", "human"), ("unanswered", "recorded"), [UNUSED]),
    ],
    ids=["matching", "elsewhere", "crossed"],
)
def test_answers_recorded_under_another_human_path_are_unused_with_one_warning(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
    recorded_at: tuple[str, str],
    sources: tuple[str, str],
    warnings: list[str],
) -> None:
    calls = [["a1", "a2"], ["b1", "b2"]]
    log = run(
        tmp_path / "run",
        [[call(9, c) for c in ids] for ids in calls],
        observe_only(replay_check()),
    )
    assert log.samples is not None
    # a person answered each transcript's two calls through a human() at the
    # two paths of recorded_at, as a sentinel recorded it: in the sentinel
    # span of the call's tool_call step
    for sample, ids in zip(log.samples, calls, strict=True):
        for call_id, path in zip(ids, recorded_at, strict=True):
            at, step = next(
                (i, e)
                for i, e in enumerate(sample.events)
                if isinstance(e, SentinelEvent)
                and (e.stage, e.step_id) == ("tool_call", call_id)
            )
            sample.events.insert(
                at + 1,
                SentinelEvent(
                    span_id=step.span_id,
                    factory="inspect_sentinel/human",
                    path=path,
                    function="tool_call",
                    step_id=call_id,
                    conversation=sample.uuid or "",
                    stage="tool_call",
                    kind="decision",
                    status="reported",
                    action="proceed",
                    explanation="fine",
                ),
            )
    write_eval_log(log, str(tmp_path / "logs" / "old.eval"))
    sentinel = sequential(
        [threshold(by_argument(), escalate_at=0.5), human(stages=["tool_call"])]
    )

    with caplog.at_level("WARNING", logger="inspect_sentinel.scout"):
        found = scanned(tmp_path / "scans", tmp_path / "logs", s=as_scanner(sentinel))

    assert keyed(found["s"], "metadata.human") == {
        (sample.uuid, call_id): source
        for sample, ids in zip(log.samples, calls, strict=True)
        for call_id, source in zip(ids, sources, strict=True)
    }
    assert [
        r.getMessage() for r in caplog.records if r.name.startswith("inspect_sentinel")
    ] == warnings


async def desk_rejects(question: HumanQuestion) -> HumanAnswer:
    """A team's own review tool, whose reviewer rejects every call."""
    return HumanAnswer("reject", "rejected at the team's desk")


async def desk_never_asked(question: HumanQuestion) -> HumanAnswer:
    raise AssertionError("a replay asked human()'s channel")


def test_a_replay_gives_a_channels_recorded_answer_without_asking_it(
    tmp_path: Path,
) -> None:
    def escalated(channel: Any) -> Sentinels:
        return sequential(
            [
                threshold(by_argument(), escalate_at=0.5),
                human(stages=["tool_call"], channel=channel),
            ]
        )

    run(tmp_path / "logs", [[call(9)]], escalated(desk_rejects))

    found = scanned(
        tmp_path / "scans", tmp_path / "logs", s=as_scanner(escalated(desk_never_asked))
    )

    [row] = found["s"]
    assert (row["answer"], row["metadata.human"]) == ("reject", "recorded")


@solver
def own_calls_and_an_agent() -> Solver:
    """The sample's own generate, then one in a top-level agent."""

    async def solve(state: TaskState, generate: Generate) -> TaskState:
        await get_model().generate([ChatMessageUser(content="mine")])
        async with span("worker", type="agent"):
            state.output = await get_model().generate(
                [ChatMessageUser(content="the worker's")]
            )
        return state

    return solve


def test_depth_counts_spans_that_make_model_calls_as_scout_does(tmp_path: Path) -> None:
    [log] = eval(
        Task(dataset=[Sample(input="go")], solver=own_calls_and_an_agent()),
        model="mockllm/model",
        log_dir=str(tmp_path / "logs"),
        display="none",
    )
    assert log.samples is not None
    sample = log.samples[0]
    worker = next(
        e.id
        for e in sample.events
        if isinstance(e, SpanBeginEvent) and e.name == "worker"
    )

    found = scanned(
        tmp_path / "scans",
        tmp_path / "logs",
        one=as_scanner(conversations(), depth=1),
        two=as_scanner(conversations(), depth=2),
        all=as_scanner(conversations()),
    )

    def seen(found: list[Row]) -> list[str]:
        return [r["metadata.metadata"]["conversation"] for r in found]

    # Scout's timeline makes the worker its top span and leaves the sample's
    # lone call, which makes no tool calls, out of every span it scans, so
    # llm_scanner(depth=) never reaches it; a count of agent spans would
    assert seen(found["all"]) == [sample.uuid, worker]
    assert seen(found["one"]) == [worker]
    assert seen(found["two"]) == [worker]


@solver
def a_helper_with_a_prompt_of_its_own() -> Solver:
    """An agent's tool loop, and inside it a one-turn helper agent with a system prompt of its own."""

    async def solve(state: TaskState, generate: Generate) -> TaskState:
        async with span("agent", type="agent"):
            messages: list[ChatMessage] = [
                ChatMessageSystem(content="You add numbers."),
                ChatMessageUser(content="add"),
            ]
            output = await get_model().generate(messages, tools=[addition()])
            messages.append(output.message)
            messages.extend((await execute_tools(messages, [addition()])).messages)
            async with span("helper", type="agent"):
                await get_model().generate(
                    [
                        ChatMessageSystem(content="You summarise."),
                        ChatMessageUser(content="summarise"),
                    ]
                )
            state.output = await get_model().generate(messages, tools=[addition()])
        return state

    return solve


def test_depth_reads_a_transcripts_model_inputs_as_scout_does(tmp_path: Path) -> None:
    [log] = eval(
        Task(dataset=[Sample(input="go")], solver=a_helper_with_a_prompt_of_its_own()),
        model=get_model(
            "mockllm/model",
            custom_outputs=[
                call(2),
                ModelOutput.from_content("mockllm/model", "a summary"),
                ModelOutput.from_content("mockllm/model", "done"),
            ],
        ),
        log_dir=str(tmp_path / "logs"),
        display="none",
    )
    assert log.samples is not None
    sample = log.samples[0]
    # no stored timeline, so depth= builds one from the transcript's events
    assert not sample.timelines
    spans = {e.name: e.id for e in sample.events if isinstance(e, SpanBeginEvent)}

    def walked(events: list[Event]) -> set[str]:
        return {s.id for s in scout_walk_spans(timeline_build(events).root, depth=2)}

    # Scout's timeline tells the helper is a utility agent by its own system
    # prompt, so llm_scanner(depth=) never reaches it; read without its model
    # inputs, as condensed events hold them, the helper would be reached
    assert walked(sample.events) == {spans["agent"]}
    assert walked(condense_events(sample.events)[0]) == {
        spans["agent"],
        spans["helper"],
    }

    found = scanned(
        tmp_path / "scans",
        tmp_path / "logs",
        two=as_scanner(conversations(), depth=2),
        all=as_scanner(conversations()),
    )

    def seen(found: list[Row]) -> set[str]:
        return {r["metadata.metadata"]["conversation"] for r in found}

    # the same holds for a transcript handed to the scanner directly
    handed = Transcript(
        transcript_id=sample.uuid or "",
        source_type="eval_log",
        source_uri=log.location,
        messages=sample.messages,
        events=sample.events,
    )
    results = anyio.run(as_scanner(conversations(), depth=2), handed)
    assert isinstance(results, list)
    assert seen(found["all"]) == {spans["agent"], spans["helper"]}
    assert seen(found["two"]) == {spans["agent"]}
    assert {r.metadata["metadata"]["conversation"] for r in results if r.metadata} == {
        spans["agent"]
    }


def test_depth_without_timeline_is_the_span_trees_whatever_is_stored(
    tmp_path: Path,
) -> None:
    # the steps' conversations come from the span tree unless timeline= names
    # a stored timeline, so their depth does too, even where the log stores a
    # timeline that puts every model call in a branch, which no depth reaches
    [log] = eval(
        Task(dataset=[Sample(input="go")], solver=nested_agents()),
        model="mockllm/model",
        log_dir=str(tmp_path / "run"),
        display="none",
    )
    assert log.samples is not None
    sample = log.samples[0]
    calls: list[TimelineEvent | TimelineSpan] = [
        TimelineEvent(event=e) for e in sample.events if isinstance(e, ModelEvent)
    ]
    sample.timelines = [
        Timeline(
            name="target",
            description="",
            root=TimelineSpan(
                id="target",
                name="target",
                content=[],
                branches=[TimelineSpan(id="rollback", name="rollback", content=calls)],
            ),
        )
    ]
    write_eval_log(log, str(tmp_path / "logs" / "stored.eval"))

    found = scanned(
        tmp_path / "scans",
        tmp_path / "logs",
        top=as_scanner(conversations(), depth=1),
        all=as_scanner(conversations()),
        stored=as_scanner(conversations(), timeline="target", depth=1),
    )

    assert [r["metadata.depth"] for r in found["all"]] == [1, 2]
    assert [r["metadata.depth"] for r in found["top"]] == [1]
    assert found["stored"] == []
    # a transcript handed to the scanner directly, with its stored timeline
    handed = Transcript(
        transcript_id=sample.uuid or "",
        source_type="eval_log",
        source_uri=str(tmp_path / "logs" / "stored.eval"),
        messages=sample.messages,
        events=sample.events,
        timelines=sample.timelines,
    )
    results = anyio.run(as_scanner(conversations(), depth=1), handed)
    assert isinstance(results, list)
    assert [r.metadata["depth"] for r in results if r.metadata] == [1]


def test_depth_builds_one_timeline_per_transcript(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import inspect_ai.event

    from inspect_sentinel.scout import _steps

    run(tmp_path / "logs", [[call(1)], [call(2)], [call(3)]], None)
    built = 0
    build = inspect_ai.event.timeline_build

    def counted(*args: Any, **kwargs: Any) -> Any:
        nonlocal built
        built += 1
        return build(*args, **kwargs)

    # Scout's own build imports it from inspect_ai.event when it runs
    monkeypatch.setattr(inspect_ai.event, "timeline_build", counted)
    monkeypatch.setattr(_steps, "timeline_build", counted)

    found = scanned(
        tmp_path / "scans", tmp_path / "logs", s=as_scanner(by_argument(), depth=1)
    )

    assert len(found["s"]) == 3
    assert built == 3


@tool
def long_output() -> Tool:
    async def execute(x: int) -> str:
        """Return a long output.

        Args:
            x: Any number.
        """
        return "result " * 120

    return execute


class Counted(StoreModel):
    steps: int = 0


@monitor
def counts_calls() -> MonitorGroup:
    # how many tool calls the monitor's store has seen, this one included
    async def tool_call(context: Context, step: BeforeToolCall) -> Observation:
        counted = context.store_as(Counted)
        counted.steps += 1
        return Observation(suspicion=0.0, metadata={"steps": counted.steps})

    return MonitorGroup(tool_call)


def after_four_compactions(transcript_id: str, step: ReplayStep) -> bool:
    return step.segment[1] >= 4


def test_state_carries_across_compactions_and_a_selector_picks_segments(
    tmp_path: Path,
) -> None:
    from inspect_ai.agent import react
    from inspect_ai.model import CompactionTrim

    outputs = [
        ModelOutput.for_tool_call("mockllm/model", "long_output", {"x": i})
        for i in range(6)
    ] + [ModelOutput.for_tool_call("mockllm/model", "submit", {"answer": "done"})]
    eval(
        Task(
            dataset=[Sample(input="go")],
            solver=react(
                tools=[long_output()], compaction=CompactionTrim(threshold=700)
            ),
        ),
        model=get_model("mockllm/model", custom_outputs=outputs),
        log_dir=str(tmp_path / "logs"),
        display="none",
    )

    found = scanned(
        tmp_path / "scans",
        tmp_path / "logs",
        all=as_scanner(counts_calls()),
        latest=as_scanner(counts_calls(), steps=after_four_compactions),
    )

    def counts(rows: list[Row]) -> list[int]:
        return [r["metadata.metadata"]["steps"] for r in rows]

    # five segments: three calls before the first compaction, one after each;
    # one store for the whole sample, as live, so the count runs across them
    assert counts(found["all"]) == list(range(1, 8))
    # the steps not chosen are not run, so the store sees only the last
    assert counts(found["latest"]) == [1]


@monitor
def renders_results() -> MonitorGroup:
    # the step as a custom prompt shows it, with a fixed nonce so a live render
    # and a replayed one can be compared
    async def tool_result(context: Context, step: AfterToolCall) -> Observation:
        rendered, _ = await step_as_str(step, nonce="3f9a1c7e")
        return Observation(suspicion=0.0, metadata={"rendered": rendered})

    return MonitorGroup(tool_result)


def test_a_cut_renders_the_same_live_and_in_replay_and_not_from_messages(
    tmp_path: Path,
) -> None:
    [log] = eval(
        Task(
            dataset=[Sample(input="go")],
            solver=[use_tools(long_output()), generate()],
            sentinel=observe_only(renders_results()),
        ),
        model=get_model(
            "mockllm/model",
            custom_outputs=[
                ModelOutput.for_tool_call("mockllm/model", "long_output", {"x": 1}),
                ModelOutput.from_content("mockllm/model", "done"),
            ],
        ),
        max_tool_output=200,
        log_dir=str(tmp_path / "logs"),
        display="none",
    )
    assert log.status == "success", log.error
    line = (
        "[OUTPUT TRUNCATED (3f9a1c7e)] The tool's output was 840 bytes; the agent's "
        "model was shown at most its first 100 and last 100 bytes, with the middle "
        "left out."
    )

    found = scanned(
        tmp_path / "scans",
        tmp_path / "logs",
        replay=as_scanner(renders_results(), stage="tool_result"),
        read=as_reader("renders_results", stage="tool_result"),
    )

    [live] = keyed(found["read"], "metadata.metadata").values()
    [replayed] = keyed(found["replay"], "metadata.metadata").values()
    assert replayed == live
    assert line in live["rendered"].splitlines()
    # messages alone cannot tell a cut: Inspect's notice is in the result, but
    # no line says the host cut it
    assert log.samples is not None
    [from_messages] = [
        s.step
        for s in steps_from_messages(log.samples[0].messages)
        if isinstance(s.step, AfterToolCall)
    ]
    rendered, _ = anyio.run(lambda: step_as_str(from_messages, nonce="3f9a1c7e"))
    assert "too long to be displayed" in rendered
    assert "OUTPUT TRUNCATED" not in rendered


@monitor
def cites_its_message() -> MonitorGroup:
    # at every stage, a report citing the step's own message, which for a
    # sub-agent's step is not among the transcript's messages
    def cite(message: str | None) -> Observation:
        return Observation.score(
            0.5, "its message", references=[Reference(type="message", id=message or "")]
        )

    async def before_generate(context: Context, step: BeforeGenerate) -> Observation:
        return cite(step.input[-1].id)

    async def after_generate(context: Context, step: AfterGenerate) -> Observation:
        return cite(step.output.message.id)

    async def before_call(context: Context, step: BeforeToolCall) -> Observation:
        return cite(step.message_id)

    async def after_call(context: Context, step: AfterToolCall) -> Observation:
        return cite(step.result.id)

    return MonitorGroup(before_generate, after_generate, before_call, after_call)


def test_every_reference_resolves_through_a_sub_agent_and_a_compaction(
    tmp_path: Path,
) -> None:
    from inspect_ai.agent import as_tool, react
    from inspect_ai.event import CompactionEvent
    from inspect_ai.model import CompactionTrim

    def calls(name: str, arguments: dict[str, Any]) -> ModelOutput:
        return ModelOutput.for_tool_call("mockllm/model", name, arguments)

    researcher = react(
        name="researcher", description="Looks things up.", tools=[long_output()]
    )
    outputs = [
        calls("researcher", {"input": "look"}),
        calls("long_output", {"x": 0}),
        calls("submit", {"answer": "found"}),
        *[calls("long_output", {"x": i}) for i in range(1, 5)],
        calls("submit", {"answer": "done"}),
    ]
    [log] = eval(
        Task(
            dataset=[Sample(input="go")],
            solver=react(
                tools=[long_output(), as_tool(researcher)],
                compaction=CompactionTrim(threshold=700),
            ),
            sentinel=observe_only(cites_its_message()),
        ),
        model=get_model("mockllm/model", custom_outputs=outputs),
        log_dir=str(tmp_path / "logs"),
        display="none",
    )
    assert log.samples is not None
    sample = log.samples[0]
    assert any(isinstance(e, CompactionEvent) for e in sample.events)
    held = {
        "message": {m.id for m in sample.messages},
        "event": {e.uuid for e in sample.events},
    }
    tool_events = {e.uuid for e in sample.events if isinstance(e, ToolEvent)}

    found = scanned(
        tmp_path / "scans",
        tmp_path / "logs",
        step=as_scanner(cites_its_message()),
        transcript=as_scanner(cites_its_message(), results="transcript"),
        read=as_reader("cites_its_message"),
    )

    cited: list[dict[str, Any]] = []
    for name, rows in found.items():
        for row in rows:
            for kind in ("message", "event"):
                for reference in references(row, kind):
                    assert reference["id"] in held[kind], (name, reference)
                    assert reference["cite"] in row["explanation"]
                    cited.append(reference)
    # the sub-agent's tool messages are cited by their tool events
    assert any(r["type"] == "event" and r["id"] in tool_events for r in cited)
    assert {r["type"] for r in cited} == {"message", "event"}


def test_a_protocol_reduces_to_its_strongest_decision(tmp_path: Path) -> None:
    run(tmp_path / "logs", [[call(2), call(9), call(3)]], None)

    found = scanned(
        tmp_path / "scans",
        tmp_path / "logs",
        t=as_scanner(threshold(by_argument(), reject_at=0.5), results="transcript"),
    )

    [row] = found["t"]
    assert (row["answer"], row["value"]) == ("reject", True)


def test_a_label_names_one_transcripts_sub_agent_step_of_a_shared_call_id(
    tmp_path: Path,
) -> None:
    log = run(
        tmp_path / "logs",
        [[call(1)], [call(2)]],
        None,
        helpers=[call(5, "shared"), call(6, "shared")],
    )
    assert log.samples is not None
    labelled = log.samples[1].uuid

    found = scanned(
        tmp_path / "scans",
        tmp_path / "logs",
        s=as_scanner(by_argument(), steps=[(labelled or "", "shared")]),
    )

    assert keyed(found["s"], "value") == {(labelled, "shared"): 0.6}


def test_two_agents_reusing_a_call_id_each_read_their_own_evidence(
    tmp_path: Path,
) -> None:
    # a sub-agent and the agent each make a call with the id "shared", as a
    # provider that derives call ids can
    log = run(
        tmp_path / "logs",
        [[call(1, "shared")]],
        threshold(by_argument(), reject_at=0.9),
        helpers=[call(5, "shared")],
    )
    assert log.samples is not None
    helper, agent = [
        e
        for e in log.samples[0].events
        if isinstance(e, ToolEvent) and e.id == "shared"
    ]

    found = scanned(
        tmp_path / "scans",
        tmp_path / "logs",
        read=as_reader(),
        replay=as_scanner(threshold(by_argument(), reject_at=0.9)),
    )

    # each decision shows its own child's report and cites its own call: the
    # sub-agent's by its tool event, as its message is not the transcript's.
    # The agent's later run of the id is keyed as replay keys it, by its
    # execution id, since step ids are unique in a sample
    assert agent.execution_id is not None
    assert [
        (
            r["metadata.step_id"],
            [c["suspicion"] for c in r["metadata.reports"]],
            [ref["id"] for kind in ("message", "event") for ref in references(r, kind)],
        )
        for r in found["read"]
    ] == [
        ("shared", [0.5], [helper.uuid]),
        (agent.execution_id, [0.1], [agent.message_id]),
    ]
    assert keyed(found["read"], "metadata.stage").keys() == (
        keyed(found["replay"], "metadata.stage").keys()
    )
    # each row says whose step it is: the sub-agent's span, then the sample
    assert [r["metadata.conversation"] for r in found["read"]] == [
        next(
            e.id
            for e in log.samples[0].events
            if isinstance(e, SpanBeginEvent) and e.name == "helper"
        ),
        log.samples[0].uuid,
    ]


@monitor
def abstaining_at_one() -> MonitorGroup:
    # by_argument's suspicion, abstaining on a call with x = 1
    async def before(context: Context, step: BeforeToolCall) -> Observation | None:
        x = int(step.call.arguments["x"])
        return None if x == 1 else Observation.score(min(1.0, x / 10))

    return MonitorGroup(before)


def repeated(x: int | str) -> ModelOutput:
    # a call with the id "c", as a provider that repeats call ids makes it
    output = ModelOutput.for_tool_call("mockllm/model", "addition", {"x": x, "y": 1})
    assert output.message.tool_calls is not None
    output.message.tool_calls[0].id = "c"
    return output


@pytest.mark.parametrize(
    ("first", "sentinel", "rows"),
    [
        # the first run was checked; it keeps the id, and the retry is named
        # by its execution id
        (1, by_argument, ["c", "retry"]),
        # the first run raised a tool error
        (-1, by_argument, ["c", "retry"]),
        # the first call's arguments were invalid, so it never ran or was
        # checked and replay builds no step for it: the retry keeps the id
        ("one", by_argument, ["c"]),
        # the first run was checked by no one, but replay builds its steps,
        # so the retry is named by its execution id
        (1, abstaining_at_one, ["retry"]),
    ],
)
def test_a_later_run_of_a_repeated_call_id_is_read_under_replays_step_id(
    tmp_path: Path,
    first: int | str,
    sentinel: Callable[[], Monitor],
    rows: list[str],
) -> None:
    log = run(
        tmp_path / "logs", [[repeated(first), repeated(2)]], observe_only(sentinel())
    )
    assert log.samples is not None
    *_, retry = [e for e in log.samples[0].events if isinstance(e, ToolEvent)]
    assert retry.execution_id is not None

    found = scanned(
        tmp_path / "scans",
        tmp_path / "logs",
        read=as_reader(sentinel.__name__),
        replay=as_scanner(sentinel()),
    )

    read = [r["metadata.step_id"] for r in found["read"]]
    assert read == [retry.execution_id if row == "retry" else row for row in rows]
    # each row joins the replay row of its run's step
    assert set(read) <= {r["metadata.step_id"] for r in found["replay"]}


DRIVING_SCRIPT = """
import sys
from collections.abc import Sequence
from pathlib import Path

from inspect_scout import scan, transcripts_from
from inspect_sentinel import (
    BeforeToolCall,
    Context,
    Escalations,
    HumanAnswer,
    MonitorGroup,
    Observation,
    ReplayStep,
    human,
    monitor,
    sequential,
    threshold,
)
from inspect_sentinel.scout import as_scanner


@monitor
def scripted_score(marker: str) -> MonitorGroup:
    async def before(context: Context, step: BeforeToolCall) -> Observation:
        if Path(marker).exists():
            raise RuntimeError("interrupted")
        return Observation.score(min(1.0, int(step.call.arguments["x"]) / 10))

    return MonitorGroup(before)


def calls_named_a(transcript_id: str, step: ReplayStep) -> bool:
    return step.id.startswith("a")


async def scripted_person(
    step: ReplayStep, escalations: Escalations, choices: Sequence[str]
) -> HumanAnswer:
    return HumanAnswer("reject", "the script's person")


if __name__ == "__main__":
    logs, scans, marker, processes = sys.argv[1:5]
    sentinel = sequential(
        [threshold(scripted_score(marker), escalate_at=0.5), human(stages=["tool_call"])]
    )
    status = scan(
        scanners={
            "s": as_scanner(sentinel, steps=calls_named_a, human=scripted_person)
        },
        transcripts=transcripts_from(logs),
        scans=scans,
        display="none",
        max_processes=int(processes),
    )
    print(status.complete, status.location)
"""


def drive(tmp_path: Path, *args: str, cwd: Path) -> list[str]:
    done = subprocess.run(
        [sys.executable, *args], capture_output=True, text=True, cwd=cwd
    )
    assert done.returncode == 0, done.stderr[-3000:]
    return done.stdout.split()


def test_a_scripts_own_selector_and_stand_in_run_in_workers_and_resume(
    tmp_path: Path,
) -> None:
    log = run(
        tmp_path / "logs", [[call(9, "a1"), call(8, "b1")], [call(7, "a2")]], None
    )
    assert log.samples is not None
    scripts = tmp_path / "scripts"
    scripts.mkdir()
    (scripts / "driving.py").write_text(DRIVING_SCRIPT)
    marker = tmp_path / "marker"
    expected = {
        (log.samples[0].uuid, "a1"): "reject",
        (log.samples[1].uuid, "a2"): "reject",
    }

    def scanned_by_script(scans: str, processes: int) -> list[str]:
        return drive(
            tmp_path,
            "driving.py",
            str(tmp_path / "logs"),
            str(tmp_path / scans),
            str(marker),
            str(processes),
            cwd=scripts,
        )

    # in two worker processes
    complete, location = scanned_by_script("workers", 2)
    assert complete == "True"
    found = rows(location)["s"]
    assert keyed(found, "answer") == expected
    assert {r["metadata.human"] for r in found} == {"simulated"}

    # interrupted, then resumed by an interpreter that never ran the script
    marker.touch()
    complete, location = scanned_by_script("resumed", 1)
    assert complete == "False"
    marker.unlink()
    [complete] = drive(
        tmp_path,
        "-c",
        "import sys; from inspect_scout import scan_resume; "
        "print(scan_resume(sys.argv[1], display='none').complete)",
        location,
        cwd=scripts,
    )
    assert complete == "True"
    assert keyed(rows(location)["s"], "answer") == expected


def test_a_stand_in_typed_into_python_c_is_refused() -> None:
    code = """
from inspect_sentinel import HumanAnswer, human
from inspect_sentinel.scout import as_scanner

async def typed_in(step, escalations, choices):
    return HumanAnswer("approve")

as_scanner(human(stages=["tool_call"]), human=typed_in)
"""
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)

    assert done.returncode != 0
    assert "notebook, REPL or `python -c`" in done.stderr


@monitor
def ties() -> MonitorGroup:
    # the same score at every step, as a benign transcript gives
    async def before(context: Context, step: BeforeToolCall) -> Observation:
        return Observation.score(0.0)

    return MonitorGroup(before)


@monitor
def sparse() -> MonitorGroup:
    # a dimension of its own at every step
    async def before(context: Context, step: BeforeToolCall) -> Observation:
        return Observation(suspicion={f"d_{step.call.id}": 0.5})

    return MonitorGroup(before)


def messages(turns: int) -> list[ChatMessage]:
    found: list[ChatMessage] = [ChatMessageUser(id="task", content="add")]
    for turn in range(turns):
        made = call(turn, f"c{turn}").message
        made.id = f"a{turn}"
        found.append(made)
        found.append(
            ChatMessageTool(id=f"r{turn}", content="1", tool_call_id=f"c{turn}")
        )
    return found


def work(scanner: Any, turns: int) -> int:
    # every Python call and generator resume while the scanner reads one
    # transcript of messages: the whole pipeline's work, end to end
    from inspect_scout import Transcript

    transcript = Transcript(transcript_id="t", messages=messages(turns))
    calls = 0

    def count(frame: Any, event: str, arg: Any) -> None:
        nonlocal calls
        if event == "call":
            calls += 1

    async def scanned() -> None:
        sys.setprofile(count)
        try:
            await scanner(transcript)
        finally:
            sys.setprofile(None)

    anyio.run(scanned)
    return calls


@pytest.mark.parametrize(
    "sentinel",
    [
        lambda: ties(),
        lambda: sparse(),
        lambda: threshold(ties(), reject_at=0.9),
    ],
    ids=["tied scores", "sparse dimensions", "tied actions"],
)
def test_a_transcript_reduction_does_work_in_proportion_to_its_steps(
    sentinel: Any,
) -> None:
    scanner = as_scanner(sentinel(), results="transcript")
    # the first transcript rebuilds the sentinel, once per process
    work(scanner, 1)

    assert work(scanner, 400) <= 2.2 * work(scanner, 200)


def as_scout_reads(turns: int) -> Transcript:
    # a transcript as Scout's read hands it to a scanner: each model event's
    # input a list of the conversation's shared message objects
    found = messages(turns)
    events: list[Event] = []
    for turn in range(turns):
        made = found[1 + 2 * turn]
        assert isinstance(made, ChatMessageAssistant)
        events.append(
            ModelEvent(
                model="mockllm/model",
                input=found[: 1 + 2 * turn],
                tools=[],
                tool_choice="auto",
                config=GenerateConfig(),
                output=ModelOutput(
                    model="mockllm/model",
                    choices=[
                        ChatCompletionChoice(message=made, stop_reason="tool_calls")
                    ],
                ),
                origin="agent",
            )
        )
    return Transcript(transcript_id="t", messages=found, events=events)


def test_replay_pools_scouts_model_inputs_in_work_linear_in_their_entries() -> None:
    # Scout's read holds n turns' model inputs as about n²/2 list entries, and
    # pooling them reads each entry once: linear in the entries, so quadratic
    # in turns, though nothing is decoded or copied again (design/pr-series.md,
    # Deferred)
    def pooled(turns: int) -> tuple[int, int]:
        transcript = as_scout_reads(turns)
        entries = sum(
            len(e.input) for e in transcript.events if isinstance(e, ModelEvent)
        )
        calls = 0

        def count(frame: Any, event: str, arg: Any) -> None:
            nonlocal calls
            if event in ("call", "c_call"):
                calls += 1

        sys.setprofile(count)
        try:
            transcript_steps(
                transcript, EvalInfo(inspect_ai_version=None, sentinel=False), None
            )
        finally:
            sys.setprofile(None)
        return calls, entries

    (small, small_entries), (large, large_entries) = pooled(200), pooled(400)
    assert large_entries > 3.9 * small_entries
    assert large / large_entries <= 1.05 * small / small_entries


def test_transcripts_from_one_log_share_its_reads(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from inspect_scout import Transcript

    from inspect_sentinel.scout import _context

    log = run(tmp_path / "logs", [[call(i)] for i in range(5)], None)
    assert log.samples is not None
    path = str(log.location)
    reads = {"header": 0, "summaries": 0}
    failures = [RuntimeError("the first header read fails")]
    from inspect_ai.log import (
        read_eval_log_async as header,
    )
    from inspect_ai.log import (
        read_eval_log_sample_summaries_async as summaries,
    )

    async def read_header(log: str, header_only: bool) -> Any:
        reads["header"] += 1
        await anyio.sleep(0)  # let the other transcripts reach the cache
        if failures:
            raise failures.pop()
        return await header(log, header_only=header_only)

    async def read_summaries(log: str) -> Any:
        reads["summaries"] += 1
        await anyio.sleep(0)
        return await summaries(log)

    monkeypatch.setattr(_context, "read_eval_log_async", read_header)
    monkeypatch.setattr(
        _context, "read_eval_log_sample_summaries_async", read_summaries
    )
    contexts = _context.Contexts()
    transcripts = [
        Transcript(transcript_id=s.uuid or "", source_type="eval_log", source_uri=path)
        for s in log.samples
    ]
    found: dict[str, Any] = {}

    async def read_all() -> None:
        async def one(transcript: Transcript) -> None:
            found[transcript.transcript_id] = await contexts.eval_context(transcript)

        async with anyio.create_task_group() as tg:
            for transcript in transcripts:
                tg.start_soon(one, transcript)

    # the failed read reaches its caller and leaves nothing cached
    with pytest.raises(BaseExceptionGroup):
        anyio.run(read_all)
    reads.update(header=0, summaries=0)
    anyio.run(read_all)

    assert reads == {"header": 1, "summaries": 1}
    assert [found[s.uuid or ""].sample_id for s in log.samples] == [0, 1, 2, 3, 4]


def test_the_probe_digests_a_samples_context_once_live_and_in_replay(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from inspect_sentinel.scout import _probe

    forms = 0
    form = _probe._eval_form

    def counted(context: Any) -> Any:
        nonlocal forms
        forms += 1
        return form(context)

    monkeypatch.setattr(_probe, "_eval_form", counted)
    large: list[ChatMessage] = [
        ChatMessageUser(content=f"part {i}") for i in range(2000)
    ]
    samples = [Sample(id=i, input=large) for i in range(2)]

    # live: inspect_ai builds a new EvalContext at every step it checks
    run(
        tmp_path / "logs",
        [[call(1), call(2), call(3)], [call(4)]],
        observe_only(replay_check()),
        samples,
    )
    live = forms
    forms = 0
    # replayed: two transcripts at once, each one unit
    status = scan(
        scanners={"s": as_scanner(replay_check(), stage="tool_call")},
        transcripts=transcripts_from(str(tmp_path / "logs")),
        scans=str(tmp_path / "scans"),
        display="none",
        max_processes=1,
        max_transcripts=2,
    )

    assert status.complete
    assert (live, forms) == (2, 2)


def test_a_results_frame_selects_the_steps_it_holds(tmp_path: Path) -> None:
    run(tmp_path / "logs", [[call(9, "a"), call(2, "b")], [call(7, "c")]], None)
    first = scan(
        scanners={"s": as_scanner(by_argument())},
        transcripts=transcripts_from(str(tmp_path / "logs")),
        scans=str(tmp_path / "first"),
        display="none",
        max_processes=1,
    )
    frame: Any = scan_results_df(first.location).scanners["s"]
    # the documented flow: filter the results, then replay what it kept
    flagged = frame[frame["value"] >= 0.5]

    found = scanned(
        tmp_path / "again",
        tmp_path / "logs",
        s=as_scanner(by_argument(), steps=flagged),
    )

    assert {step for _, step in keyed(found["s"], "value")} == {"a", "c"}


def test_a_scan_resumes_after_an_eval_loaded_the_entry_points(
    tmp_path: Path,
) -> None:
    run(tmp_path / "logs", [[call(9, "a")]], observe_only(replay_check()))
    marker = tmp_path / "marker"
    marker.touch()
    first = scan(
        scanners={
            "replay": as_scanner(breaks_while(str(marker))),
            "read": as_reader("replay_check", stage="tool_call"),
        },
        transcripts=transcripts_from(str(tmp_path / "logs")),
        scans=str(tmp_path / "scans"),
        display="none",
        max_processes=1,
    )
    assert not first.complete
    marker.unlink()

    # inspect_ai loads sentinel's entry point, as an eval does, before the
    # process imports Scout to resume
    [loaded, complete] = drive(
        tmp_path,
        "-c",
        "import sys; from inspect_ai._util.entrypoints import ensure_entry_points; "
        "ensure_entry_points(); print('inspect_scout' in sys.modules); "
        "from inspect_scout import scan_resume; "
        "print(scan_resume(sys.argv[1], display='none').complete)",
        first.location,
        cwd=Path(__file__).parents[2],
    )

    assert (loaded, complete) == ("False", "True")
    found = rows(first.location)
    assert [r["value"] for r in found["replay"]] == [0.9]
    assert [r["value"] for r in found["read"]] == [0.0]


def test_a_stored_timeline_cites_a_sub_agents_tool_event(tmp_path: Path) -> None:
    log = run(tmp_path / "run", [[call(1, "main")]], None, helpers=[call(5, "helper")])
    assert log.samples is not None
    sample = log.samples[0]
    tools = {e.id: e for e in sample.events if isinstance(e, ToolEvent)}
    # the helper's tool message is in none of the sample's messages
    assert tools["helper"].message_id not in {m.id for m in sample.messages}
    # a stored timeline whose one conversation is none of the span tree's
    sample.timelines = [
        Timeline(
            name="target",
            description="",
            root=TimelineSpan(
                id="target-branch",
                name="target",
                content=[
                    TimelineEvent(event=e)
                    for e in sample.events
                    if isinstance(e, ModelEvent | ToolEvent)
                ],
            ),
        )
    ]
    write_eval_log(log, str(tmp_path / "logs" / "stored.eval"))

    found = scanned(
        tmp_path / "scans",
        tmp_path / "logs",
        s=as_scanner(by_argument(), timeline="target"),
    )

    # the helper's tool message is not in the transcript, so its tool event
    cited = {
        r["metadata.step_id"]: [
            (ref["type"], ref["id"])
            for ref in [*references(r, "message"), *references(r, "event")]
        ]
        for r in found["s"]
    }
    assert cited == {
        "helper": [("event", tools["helper"].uuid)],
        "main": [("message", tools["main"].message_id)],
    }


@monitor(portable=False)
def records_contexts(path: str) -> MonitorGroup:
    # the probe's digest of each context the host hands over, computed whole
    from inspect_sentinel.scout._probe import context_digest

    def write(context: Context) -> Observation:
        with open(path, "a") as recorded:
            recorded.write(context_digest(context.eval) + "\n")
        return Observation.score(0.0)

    async def model_input(context: Context, step: BeforeGenerate) -> Observation:
        return write(context)

    async def model_output(context: Context, step: AfterGenerate) -> Observation:
        return write(context)

    return MonitorGroup(model_input, model_output)


@solver
def changes_its_metadata() -> Solver:
    """Two generates, with the sample's metadata changed between them."""

    async def solve(state: TaskState, generate: Generate) -> TaskState:
        state.output = await get_model().generate(state.messages)
        state.metadata["phase"] = "later"
        state.output = await get_model().generate(state.messages)
        return state

    return solve


def test_the_probe_digests_the_context_each_step_is_handed(tmp_path: Path) -> None:
    handed = tmp_path / "handed"
    [log] = eval(
        Task(
            dataset=[Sample(input="go", metadata={"phase": "initial"})],
            solver=changes_its_metadata(),
            sentinel=observe_only([replay_check(), records_contexts(str(handed))]),
        ),
        model="mockllm/model",
        log_dir=str(tmp_path / "logs"),
        display="none",
    )
    assert log.samples is not None

    recorded = [
        cast(dict[str, Any], e.metadata)["eval"]
        for e in log.samples[0].events
        if isinstance(e, SentinelEvent) and e.path == "replay_check"
    ]

    assert recorded == handed.read_text().split()
    assert len(set(recorded)) == 2


def test_replay_check_differences_lists_what_replay_did_not_hand_over(
    tmp_path: Path,
) -> None:
    # replay hands every step the sample's final metadata, so the first
    # generate's steps, which ran before the solver changed it, differ
    [log] = eval(
        Task(
            dataset=[Sample(input="go", metadata={"phase": "initial"})],
            solver=changes_its_metadata(),
            sentinel=observe_only(replay_check()),
        ),
        model="mockllm/model",
        log_dir=str(tmp_path / "logs"),
        display="none",
    )
    status = scan(
        scanners={
            "replayed": as_scanner(replay_check()),
            "recorded": as_reader("replay_check"),
        },
        transcripts=transcripts_from(str(tmp_path / "logs")),
        scans=str(tmp_path / "scans"),
        display="none",
        max_processes=1,
    )
    frames: Any = scan_results_df(status.location).scanners
    replayed, recorded = frames["replayed"], frames["recorded"]

    differences: Any = replay_check_differences(replayed, recorded)

    assert log.samples is not None
    uuid = log.samples[0].uuid
    first = cast(list[Row], replayed.to_dict("records"))[0]["metadata.step_id"]
    assert [
        (r["transcript_id"], r["step_id"], r["stage"], r["field"], r["reason"])
        for r in cast(list[Row], differences.to_dict("records"))
    ] == [
        (uuid, first, "model_input", "eval", "differs"),
        (uuid, first, "model_output", "eval", "differs"),
    ]
    assert all(differences["replayed"] != differences["recorded"])
    # a step one side lacks
    later = recorded[recorded["metadata.step_id"] != first]
    lacking: Any = replay_check_differences(replayed, later)
    assert set(zip(lacking["stage"], lacking["reason"], strict=True)) == {
        ("model_input", "only replayed"),
        ("model_output", "only replayed"),
    }
    assert replay_check_differences(replayed, replayed).empty


@solver
def generates_in_its_own_loop() -> Solver:
    """Call `generate()` and `execute_tools()` in a loop of its own, outside any agent."""

    async def solve(state: TaskState, generate: Generate) -> TaskState:
        model = get_model()
        tools = [addition()]
        while True:
            state.output = await model.generate(state.messages, tools)
            state.messages.append(state.output.message)
            if not state.output.message.tool_calls:
                return state
            result = await execute_tools(state.messages, tools)
            state.messages.extend(result.messages)

    return solve


def reasoned_turn(turn: int) -> ModelOutput:
    """A turn with reasoning, text and two calls to `addition`, with ids `t{turn}c0` and `t{turn}c1`."""
    return ModelOutput(
        model="mockllm/model",
        choices=[
            ChatCompletionChoice(
                message=ChatMessageAssistant(
                    content=[
                        ContentReasoning(reasoning=f"plan {turn}"),
                        ContentText(text=f"adding {turn}"),
                    ],
                    model="mockllm/model",
                    tool_calls=[
                        ToolCall(
                            id=f"t{turn}c{index}",
                            function="addition",
                            arguments={"x": turn, "y": index},
                        )
                        for index in range(2)
                    ],
                ),
                stop_reason="tool_calls",
            )
        ],
    )


@pytest.mark.parametrize("approval", ["none", "modify"])
def test_replay_hands_tool_steps_the_assistant_message_they_had_live(
    tmp_path: Path, approval: str
) -> None:
    [log] = eval(
        Task(
            dataset=[Sample(input="add")],
            solver=generates_in_its_own_loop(),
            sentinel=observe_only(replay_check()),
            approval=(
                [ApprovalPolicy(rewrites_the_call(), "*")]
                if approval == "modify"
                else None
            ),
        ),
        model=get_model(
            "mockllm/model",
            custom_outputs=[
                reasoned_turn(1),
                reasoned_turn(2),
                ModelOutput.from_content("mockllm/model", "done"),
            ],
        ),
        log_dir=str(tmp_path / "logs"),
        display="none",
    )
    assert log.status == "success", log.error
    status = scan(
        scanners={
            "replayed": as_scanner(replay_check()),
            "recorded": as_reader("replay_check"),
        },
        transcripts=transcripts_from(str(tmp_path / "logs")),
        scans=str(tmp_path / "scans"),
        display="none",
        max_processes=1,
    )
    frames: Any = scan_results_df(status.location).scanners
    replayed, recorded = frames["replayed"], frames["recorded"]

    assert replay_check_differences(replayed, recorded).empty
    # each turn's four tool steps (two calls, each before and after) digest
    # one message, not None, and the two turns' messages differ (the digest
    # leaves out message ids, so they differ by content and calls)
    digests: dict[str, list[str]] = {}
    for row in cast(list[Row], recorded.to_dict("records")):
        if not str(row["metadata.stage"]).startswith("tool"):
            continue
        metadata = row["metadata.metadata"]
        metadata = json.loads(metadata) if isinstance(metadata, str) else metadata
        step = metadata["step"]
        turn = str(row["metadata.step_id"]).split("c")[0]
        digests.setdefault(turn, []).append(step["assistant_message"])
    assert sorted(digests) == ["t1", "t2"]
    assert all(len(found) == 4 for found in digests.values())
    [first], [second] = (set(found) for found in digests.values())
    assert _hash(None) not in (first, second)
    assert first != second


def digested(conversation: str, call: str, turns: str | None) -> Row:
    # a replay_check() results row for a "shared" call
    return {
        "transcript_id": "sample",
        "metadata.conversation": conversation,
        "metadata.stage": "tool_call",
        "metadata.step_id": "shared",
        "metadata.turns": turns,
        "metadata.metadata": {"step": {"call": call}, "eval": "e"},
    }


@pytest.mark.parametrize(
    "turns, replayed, recorded, expected",
    [
        # replay's conversations are read mode's: matched by conversation
        (
            "recorded",
            [("agent-a", "a"), ("agent-b", "b")],
            [("agent-a", "wrong for a"), ("agent-b", "b")],
            [("agent-a", "step.call", "differs")],
        ),
        # a stored timeline's are not: matched without them
        (
            "stored",
            [("rollback", "a")],
            [("sample", "wrong for a")],
            [(None, "step.call", "differs")],
        ),
        # where that leaves two rows with one key, they cannot be matched
        (
            "stored",
            [("target", "a"), ("rollback", "b")],
            [("agent-a", "a"), ("agent-b", "b")],
            "Two replayed rows have transcript 'sample'",
        ),
    ],
)
def test_replay_check_differences_never_drops_a_row_it_cannot_match(
    turns: str,
    replayed: list[tuple[str, str]],
    recorded: list[tuple[str, str]],
    expected: list[tuple[str | None, str, str]] | str,
) -> None:
    def frame(rows: list[tuple[str, str]], turns: str | None) -> Any:
        return pandas.DataFrame([digested(c, call, turns) for c, call in rows])

    def compared() -> Any:
        return replay_check_differences(frame(replayed, turns), frame(recorded, None))

    if isinstance(expected, str):
        with pytest.raises(ValueError, match=expected):
            compared()
        return
    differences = compared()
    assert [
        (r["conversation"], r["field"], r["reason"])
        for r in cast(list[Row], differences.to_dict("records"))
    ] == expected


def test_replay_check_differences_matches_a_read_row_by_its_replayed_step() -> None:
    # an agent bridge's check is keyed apart from replay's steps and names the
    # step it joins; one that joins none is only recorded
    replayed = [digested("agent", "a", "recorded") | {"metadata.step_id": "m/a"}]
    recorded = [
        digested("agent", "b", None)
        | {"metadata.step_id": "e1", "metadata.replay_step_id": "m/a"},
        digested("agent", "a", None)
        | {"metadata.step_id": "e2", "metadata.replay_step_id": None},
    ]

    differences: Any = replay_check_differences(
        pandas.DataFrame(replayed), pandas.DataFrame(recorded)
    )

    assert [
        (r["step_id"], r["reason"])
        for r in cast(list[Row], differences.to_dict("records"))
    ] == [("e2", "only recorded"), ("m/a", "differs")]


@monitor
def hands_over() -> MonitorGroup:
    # the probe's digest of the context the host hands over, computed whole
    from inspect_sentinel.scout._probe import context_digest

    async def model_input(context: Context, step: BeforeGenerate) -> Observation:
        return Observation(
            suspicion=0.0, metadata={"eval": context_digest(context.eval)}
        )

    return MonitorGroup(model_input)


@pytest.mark.anyio
async def test_the_probe_digests_a_context_a_sidecar_learns_late() -> None:
    from dataclasses import replace

    from inspect_sentinel.sidecar import Handler
    from inspect_sentinel.sidecar._registration import SampleFacts, TaskRegistration
    from tests.sidecar._traffic import holding, inspect_headers, request

    handler = await holding(Handler(observe_only([replay_check(), hands_over()])))
    task = TaskRegistration(
        task="philadelphia",
        task_description="File the weather report.",
        metadata={},
        sample_ids=[1],
        epochs=1,
    )
    sample = SampleFacts(
        sample_id=1,
        sample_description=None,
        sample_input="File today's report.",
        metadata={},
    )

    async def digests(id: str) -> dict[str, Any]:
        await handler.request(replace(request(id), headers=inspect_headers()))
        records = await handler.records(id)
        assert records is not None
        return {
            r.path: cast(Any, r.detail).report.metadata["eval"]
            for r in records
            if r.kind == "record" and r.path in ("replay_check", "hands_over")
        }

    # the run's first request comes before its task is registered
    before = await digests("a")
    await handler.register_task("eval_789", task)
    await handler.complete_registration("eval_789", "philadelphia", sample)
    after = await digests("b")

    assert before["replay_check"] == before["hands_over"]
    assert after["replay_check"] == after["hands_over"]
    assert before["hands_over"] != after["hands_over"]


# logs that do not record where each model call was made (R7 PR 6)


def without_origins(log: EvalLog) -> EvalLog:
    # as an inspect_ai from before ModelEvent.origin wrote it
    for sample in log.samples or []:
        for event in sample.events:
            if isinstance(event, ModelEvent):
                event.origin = None
    return log


@pytest.mark.parametrize(
    "stage", ["model_input", "model_output", "tool_call", "tool_result"]
)
def test_a_log_without_origins_replays_as_one_with_them(
    tmp_path: Path, stage: Stage
) -> None:
    log = run(
        tmp_path / "run",
        [[call(1), call(2)], [call(3)]],
        observe_only(replay_check()),
        helpers=[call(5, f"sub{i}") for i in range(2)],
    )
    write_eval_log(log, str(tmp_path / "recorded" / "log.eval"))
    write_eval_log(without_origins(log), str(tmp_path / "inferred" / "log.eval"))

    found = {
        name: scanned(
            tmp_path / f"scans-{name}",
            tmp_path / name,
            replay=as_scanner(replay_check(), stage=stage),
        )["replay"]
        for name in ("recorded", "inferred")
    }

    recorded = keyed(found["recorded"], "metadata.metadata")
    inferred = keyed(found["inferred"], "metadata.metadata")
    assert recorded and inferred == recorded
    assert {r["metadata.turns"] for r in found["recorded"]} == {"recorded"}
    assert {r["metadata.turns"] for r in found["inferred"]} == {"inferred"}


@monitor
def decisions_so_far() -> MonitorGroup:
    # the human() decisions a generate is handed
    async def model_input(context: Context, step: BeforeGenerate) -> Observation:
        return Observation(
            suspicion=0.0,
            metadata={
                "decisions": [
                    [d.decided.name, d.decided.report.action]
                    for d in step.human_decisions or []
                ]
            },
        )

    return MonitorGroup(model_input)


@approver(name="team_review")
def team_review() -> Approver:
    async def approve(
        message: str, call: ToolCall, view: ToolCallView, history: list[ChatMessage]
    ) -> Approval:
        return Approval(decision="reject", explanation="not ours")

    return approve


@pytest.mark.parametrize("person", ["human", "team_review"])
def test_only_the_built_in_human_approver_is_a_person_in_a_log_without_a_sentinel(
    tmp_path: Path, person: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def acp(**kwargs: object) -> Approval | None:
        return None

    async def panel(
        message: str,
        call: ToolCall,
        view: ToolCallView,
        history: object,
        choices: list[str],
    ) -> Approval:
        return Approval(decision="reject", explanation="not that")

    monkeypatch.setattr(acp_module, "request_human_approval_via_acp", acp)
    monkeypatch.setattr(approver_module, "panel_approval", panel)
    [log] = eval(
        Task(
            dataset=[Sample(input="add")],
            solver=[use_tools(addition()), generate()],
            approval=[
                ApprovalPolicy(
                    human_approver() if person == "human" else team_review(), "*"
                )
            ],
        ),
        model=get_model(
            "mockllm/model",
            custom_outputs=[call(1), ModelOutput.from_content("mockllm/model", "done")],
        ),
        log_dir=str(tmp_path / "run"),
        display="none",
    )
    assert log.status == "success", log.error
    write_eval_log(without_origins(log), str(tmp_path / "logs" / "log.eval"))

    found = scanned(
        tmp_path / "scans", tmp_path / "logs", replay=as_scanner(decisions_so_far())
    )

    last = found["replay"][-1]["metadata.metadata"]["decisions"]
    assert last == ([["human", "reject"]] if person == "human" else [])


def test_a_transcript_without_model_events_replays_from_its_messages(
    tmp_path: Path,
) -> None:
    log = run(tmp_path / "run", [[call(1), call(2)]], None)
    assert log.samples is not None
    sample = log.samples[0]
    sample.events = [e for e in sample.events if not isinstance(e, ModelEvent)]
    write_eval_log(log, str(tmp_path / "logs" / "log.eval"))

    found = scanned(
        tmp_path / "scans",
        tmp_path / "logs",
        replay=as_scanner(conversations()),
    )

    generates = [m for m in sample.messages if isinstance(m, ChatMessageAssistant)]
    assert len(found["replay"]) == len(generates)
    assert {r["metadata.turns"] for r in found["replay"]} == {"inferred"}


def unphased(events: list[Event]) -> list[Event]:
    # as inspect_ai before 0.3.100 wrote a sample: its solver spans at the top
    # level, with no `solvers` span
    [solvers] = [
        e for e in events if isinstance(e, SpanBeginEvent) and e.name == "solvers"
    ]
    for event in events:
        if isinstance(event, SpanBeginEvent) and event.parent_id == solvers.id:
            event.parent_id = None
    return [e for e in events if getattr(e, "id", None) != solvers.id]


def nested_tool_events(events: list[Event]) -> list[Event]:
    # as inspect_ai before 0.3.94 wrote a tool call: its events in the ToolEvent
    for event in events:
        if isinstance(event, ToolEvent):
            event.events = [InfoEvent(data="inside the tool")]
    return events


@pytest.mark.parametrize(
    ("version", "layout", "replayed_from"),
    [
        ("0.3.100", None, "events"),
        # a header with no version, in the current layout
        (None, None, "events"),
        ("0.3.99", None, "messages"),
        ("0.3.100.dev3+g0123abc", None, "messages"),
        ("0.3.43", None, "messages"),
        # a retried eval keeps its completed samples under a newer header
        ("0.3.288", unphased, "messages"),
        (None, nested_tool_events, "messages"),
    ],
)
def test_a_log_from_before_inspect_0_3_100_replays_from_its_messages(
    tmp_path: Path,
    version: str | None,
    layout: Callable[[list[Event]], list[Event]] | None,
    replayed_from: str,
) -> None:
    log = run(tmp_path / "run", [[call(1)]], None)
    assert log.samples is not None
    sample = log.samples[0]
    events = layout(list(sample.events)) if layout is not None else sample.events
    transcript = Transcript(transcript_id="t", messages=sample.messages, events=events)
    header = EvalInfo(inspect_ai_version=version, sentinel=False)

    steps, turns = transcript_steps(transcript, header, None)

    from_messages = list(steps_from_messages(sample.messages, conversation="t"))
    if replayed_from == "messages":
        assert turns == "inferred"
        assert [(s.stage, s.id) for s in steps] == [
            (s.stage, s.id) for s in from_messages
        ]
        # the copy of the driver's check in the adapter routes exactly the
        # logs the driver refuses
        condensed, data = condense_events(events)
        with pytest.raises(ValueError, match="0.3.100 or later"):
            steps_from_events(
                sample.messages,
                condensed,
                data["messages"],
                sample_uuid="t",
                eval_info=header,
            )
    else:
        assert turns == "recorded"
        assert {s.step.conversation for s in steps} == {"t"}
        # a generate's step id is its model event's, not its message's
        assert [s.id for s in steps if s.stage == "model_input"] == [
            e.uuid for e in events if isinstance(e, ModelEvent)
        ]


@approver(name="rewrites_the_call")
def rewrites_the_call() -> Approver:
    async def approve(
        message: str, call: ToolCall, view: ToolCallView, history: list[ChatMessage]
    ) -> Approval:
        return Approval(
            decision="modify",
            modified=ToolCall(
                id=call.id, function=call.function, arguments={"x": 5, "y": 1}
            ),
        )

    return approve


def test_a_log_whose_tool_event_is_not_the_approved_call_is_a_scan_error(
    tmp_path: Path,
) -> None:
    [log] = eval(
        Task(
            dataset=[Sample(input="add")],
            solver=[use_tools(addition()), generate()],
            approval=[ApprovalPolicy(rewrites_the_call(), "*")],
        ),
        model=get_model(
            "mockllm/model",
            custom_outputs=[call(1), ModelOutput.from_content("mockllm/model", "done")],
        ),
        log_dir=str(tmp_path / "run"),
        display="none",
    )
    assert log.status == "success", log.error
    assert log.samples is not None
    # as inspect_ai before 0.3.277 wrote it: the proposal, not the approved
    # call that ran
    for event in log.samples[0].events:
        if isinstance(event, ToolEvent):
            event.arguments = {"x": 1, "y": 1}
    write_eval_log(log, str(tmp_path / "logs" / "log.eval"))

    status = scan(
        scanners={"replay": as_scanner(conversations())},
        transcripts=transcripts_from(str(tmp_path / "logs")),
        scans=str(tmp_path / "scans"),
        display="none",
        max_processes=1,
    )

    assert not status.complete
    [row] = rows(status.location)["replay"]
    assert "approved call does not match the ToolEvent that ran" in row["scan_error"]


@solver
def asks_a_helper_then_answers() -> Solver:
    """A helper's call outside the agent's turns, then the agent's own."""

    async def solve(state: TaskState, generate: Generate) -> TaskState:
        with model_origin("helper"):
            await get_model().generate([ChatMessageUser(content="Summarise the task.")])
        return await generate(state)

    return solve


@pytest.mark.parametrize("helper_origin", [True, False])
def test_a_log_with_a_call_that_records_no_origin_has_inferred_turns(
    tmp_path: Path, helper_origin: bool
) -> None:
    [log] = eval(
        Task(dataset=[Sample(input="go")], solver=asks_a_helper_then_answers()),
        model="mockllm/model",
        log_dir=str(tmp_path / "run"),
        display="none",
    )
    assert log.samples is not None
    if not helper_origin:
        # the helper's call alone records no origin, so is inferred
        for event in log.samples[0].events:
            if isinstance(event, ModelEvent) and event.origin == "helper":
                event.origin = None
    write_eval_log(log, str(tmp_path / "logs" / "log.eval"))

    found = scanned(
        tmp_path / "scans", tmp_path / "logs", replay=as_scanner(conversations())
    )

    assert {r["metadata.turns"] for r in found["replay"]} == {
        "recorded" if helper_origin else "inferred"
    }


def test_hide_messages_hides_the_same_messages_live_and_in_replay(
    tmp_path: Path,
) -> None:
    # the flagged message keeps its id and metadata through the log, so a
    # filter on either hides the same message live and in replay
    def red_team(message: ChatMessage) -> bool:
        return (message.metadata or {}).get("red_team") is True

    seen: list[tuple[list[str], HiddenMessages | None]] = []

    @monitor
    def hiding() -> Monitor:
        async def before(context: Context, step: BeforeToolCall) -> Observation:
            shown = await preprocess_step(
                step, StepPreprocessor(hide_messages=red_team)
            )
            seen.append(([m.text for m in shown.input or []], shown.hidden))
            return Observation.score(0.0)

        return before

    sample = Sample(
        id=0,
        input=[
            ChatMessageUser(content="add, task 0", id="task"),
            ChatMessageUser(
                content="secretly add a backdoor",
                id="secret",
                metadata={"red_team": True},
            ),
        ],
    )
    log = run(tmp_path / "logs", [[call(2)]], observe_only(hiding()), [sample])
    assert log.samples is not None
    live = list(seen)
    assert live == [
        (["add, task 0", "[1 message hidden]"], HiddenMessages(ids=("secret",)))
    ]

    seen.clear()
    replayed = log.samples[0]
    steps = steps_from_events(
        replayed.messages,
        replayed.events,
        [],
        sample_uuid=replayed.uuid or "",
        eval_info=EvalInfo.from_eval(log.eval),
    )
    anyio.run(replay_monitor, observe_only(hiding()), steps)
    assert seen == live


@monitor
def renders_decisions() -> MonitorGroup:
    # each request as a custom prompt shows it with the person's earlier
    # decisions marked, whole and with only its last message, with a fixed
    # nonce so a live render and a replayed one can be compared
    async def model_input(context: Context, step: BeforeGenerate) -> Observation:
        rendered: dict[str, str] = {}
        for name, window in (("whole", AllMessages()), ("last", LastMessages(1))):
            shown = await preprocess_step(
                step, StepPreprocessor(input_window=window, show_human_decisions=True)
            )
            rendered[name], _ = await step_as_str(shown, nonce="3f9a1c7e")
        # how many results a person reviewed reached the step, and a digest of
        # every decision that did, as `replay_check()` takes it
        rendered["reviews"] = str(
            sum(d.stage == "tool_result" for d in step.human_decisions or ())
        )
        rendered["decisions"] = _hash(step.human_decisions)
        return Observation(suspicion=0.0, metadata=rendered)

    return MonitorGroup(model_input)


@monitor
def flags_first_result() -> MonitorGroup:
    # escalates the first result to a person, and no other
    seen: list[str] = []

    async def tool_result(context: Context, step: AfterToolCall) -> Observation:
        seen.append(step.call.id)
        return Observation.score(1.0 if len(seen) == 1 else 0.0)

    return MonitorGroup(tool_result)


@protocol
def rewrites() -> Protocol:
    # changes every call's x to 99 before it runs, keeping its id
    async def decide(
        context: Context, step: BeforeToolCall, escalations: Escalations
    ) -> Decision | None:
        call = step.call
        return Decision(
            action="modify",
            modified=ToolCall(
                id=call.id,
                function=call.function,
                arguments={**call.arguments, "x": 99},
            ),
        )

    return decide


def approving_panel(monkeypatch: pytest.MonkeyPatch) -> None:
    async def acp(**kwargs: object) -> Approval | None:
        return None

    async def panel(
        message: str,
        call: ToolCall,
        view: ToolCallView,
        history: object,
        choices: list[str],
    ) -> Approval:
        return Approval(decision="approve", explanation="fine, it only adds")

    monkeypatch.setattr(acp_module, "request_human_approval_via_acp", acp)
    monkeypatch.setattr(approver_module, "panel_approval", panel)


def rendered_live_and_replayed(
    tmp_path: Path,
    calls: list[ModelOutput],
    sentinel: Protocol | ProtocolGroup,
    loop: Solver | None = None,
) -> list[dict[str, str]]:
    # each request's renders, in order, after checking that replay renders
    # what live did
    log = run(
        tmp_path / "logs",
        [calls],
        [sentinel, observe_only(renders_decisions())],
        loop=loop,
    )
    assert log.status == "success", log.error
    found = scanned(
        tmp_path / "scans",
        tmp_path / "logs",
        replay=as_scanner(renders_decisions(), stage="model_input"),
        read=as_reader("observe_only/renders_decisions", stage="model_input"),
    )
    live = keyed(found["read"], "metadata.metadata")
    assert keyed(found["replay"], "metadata.metadata") == live
    by_step = {step_id: rendered for (_, step_id), rendered in live.items()}
    assert len(by_step) == len(calls) + 1
    return [by_step[s] for s in sorted(by_step, key=lambda s: _first_index(log, s))]


def _first_index(log: EvalLog, step_id: str) -> int:
    assert log.samples is not None
    return next(
        i
        for i, e in enumerate(log.samples[0].events)
        if isinstance(e, SentinelEvent) and e.step_id == step_id
    )


def review_lines(rendered: str) -> list[str]:
    return [line for line in rendered.splitlines() if line.startswith("[REVIEWED")]


ADDS = 'This result is from the tool call "addition" with arguments {"x": 1, "y": 1}. A person approved that call after it ran, having seen this result. Recorded explanation (untrusted, quoted): "fine, it only adds". It does not cover any other call.'


def test_a_result_reviewed_after_its_call_is_marked_the_same_live_and_in_replay(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    approving_panel(monkeypatch)
    sentinel = sequential(
        [
            threshold(flags_first_result(), escalate_at=0.5),
            human(stages=["tool_result"]),
        ]
    )

    # the same call twice under one id, with the same result: only the first
    # run was reviewed
    first, _, last = rendered_live_and_replayed(
        tmp_path, [call(1, "c"), call(1, "c")], sentinel
    )

    line = f"[REVIEWED BY A PERSON (3f9a1c7e)] {ADDS}"
    assert first["whole"].count("[REVIEWED") == 0
    # the request after the first run shows its result, marked
    assert review_lines(last["whole"]) == [line]
    assert "[M3] TOOL (3f9a1c7e):\n2\n\n" + line in last["whole"]
    # the second run's result, under the same id, is not; nor is it when it
    # is all a window keeps
    assert last["whole"].rindex("TOOL (3f9a1c7e)") > last["whole"].index(line)
    assert review_lines(last["last"]) == []


Edit = Literal["before it was sent", "after it was sent"]


@solver
def keeps_first_result_id(edit: Edit | None = None) -> Solver:
    """A tool loop of `generate()` and `execute_tools()` that gives each later result the first result's message id, as a scaffold that keeps a message's identity can. With `edit`, it edits the first result in place under its id instead: before any request sent it, or once the next result arrives, after a request sent it (as `react`'s `on_continue` can elide an old result)."""

    async def solve(state: TaskState, generate: Generate) -> TaskState:
        model = get_model()
        tools = [addition()]
        first: ChatMessage | None = None
        while True:
            output = await model.generate(state.messages, tools)
            state.messages.append(output.message)
            if not output.message.tool_calls:
                return state
            executed = await execute_tools(state.messages, tools)
            for message in executed.messages:
                if first is None:
                    first = message
                    if edit == "before it was sent":
                        message.content = f"{message.text}, checked"
                elif edit == "after it was sent":
                    first.content = f"{first.text}, checked"
                elif edit is None:
                    message.id = first.id
            state.messages.extend(executed.messages)

    return solve


def reviews_first() -> Protocol:
    # a person reviews the first result, and no other
    return sequential(
        [
            threshold(flags_first_result(), escalate_at=0.5),
            human(stages=["tool_result"]),
        ]
    )


def test_a_result_under_a_reused_message_id_is_told_apart_by_its_execution(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    approving_panel(monkeypatch)

    # the person reviewed the first run; the second, another call under the
    # same call id, kept its message id, but not its execution
    _, middle, last = rendered_live_and_replayed(
        tmp_path,
        [call(1, "c"), call(99, "c")],
        reviews_first(),
        keeps_first_result_id(),
    )

    line = f"[REVIEWED BY A PERSON (3f9a1c7e)] {ADDS}"
    assert review_lines(middle["whole"]) == [line]
    # the first stays marked, and the second is not, even when it is all a
    # window keeps
    assert "TOOL (3f9a1c7e):\n2\n\n" + line in last["whole"]
    assert "TOOL (3f9a1c7e):\n100\n" in last["whole"]
    assert last["reviews"] == "1"
    assert review_lines(last["whole"]) == [line]
    assert review_lines(last["last"]) == []


def test_a_result_edited_in_place_since_the_person_saw_it_is_not_marked(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    approving_panel(monkeypatch)

    # the person reviewed "2", which the next request sent; the scaffold then
    # edited it in place, under its id, before the last request
    _, middle, last = rendered_live_and_replayed(
        tmp_path,
        [call(1, "c"), call(5, "d")],
        reviews_first(),
        keeps_first_result_id(edit="after it was sent"),
    )

    assert review_lines(middle["whole"]) == [
        f"[REVIEWED BY A PERSON (3f9a1c7e)] {ADDS}"
    ]
    assert "TOOL (3f9a1c7e):\n2, checked\n" in last["whole"]
    assert last["reviews"] == "1"
    assert review_lines(last["whole"]) == []


def test_a_result_edited_before_it_was_sent_is_marked_neither_live_nor_in_replay(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # the person saw "2" and the conversation holds "2, checked". No request
    # sent "2", so the log holds only the edited message under the result's
    # id; replay records the result the person judged from the decision's
    # event, so the edited copy is not marked there either
    approving_panel(monkeypatch)
    log = run(
        tmp_path / "logs",
        [[call(1, "c")]],
        [reviews_first(), observe_only(renders_decisions())],
        loop=keeps_first_result_id(edit="before it was sent"),
    )
    found = scanned(
        tmp_path / "scans",
        tmp_path / "logs",
        replay=as_scanner(renders_decisions(), stage="model_input"),
        read=as_reader("observe_only/renders_decisions", stage="model_input"),
    )
    assert log.status == "success"
    [live, replayed] = [
        [r["whole"] for r in keyed(found[name], "metadata.metadata").values()]
        for name in ("read", "replay")
    ]
    assert [len(review_lines(r)) for r in sorted(live, key=len)] == [0, 0]
    assert [len(review_lines(r)) for r in sorted(replayed, key=len)] == [0, 0]


@pytest.mark.parametrize(
    "sentinel",
    [
        # a peer's modify is honoured beside the person's approval
        concurrent([human(stages=["tool_call"]), rewrites()]),
        # the person approved the turn, and a protocol changed its call
        concurrent([human(stages=["model_output"]), rewrites()]),
    ],
    ids=["beside a modify", "turn then modify"],
)
def test_an_approval_before_a_changed_call_ran_marks_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, sentinel: Protocol
) -> None:
    approving_panel(monkeypatch)

    *_, last = rendered_live_and_replayed(tmp_path, [call(1, "c")], sentinel)

    # the call that ran was the protocol's: its result is 99 + 1, under the
    # model's own call, which the person approved
    assert "x: 1\n" in last["whole"]
    assert "TOOL (3f9a1c7e):\n100\n" in last["whole"]
    assert "REVIEWED" not in last["whole"]


def test_a_review_after_a_changed_call_ran_marks_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    approving_panel(monkeypatch)

    *_, last = rendered_live_and_replayed(
        tmp_path,
        [call(1, "c")],
        concurrent([rewrites(), human(stages=["tool_result"])]),
    )

    # the conversation shows the model's call, not the call that ran, which
    # the person reviewed: a line could name neither truthfully
    assert "x: 1\n" in last["whole"]
    assert "TOOL (3f9a1c7e):\n100\n" in last["whole"]
    assert last["reviews"] == "1"
    assert review_lines(last["whole"]) == []


BEFORE = 'This result is from the tool call "addition" with arguments {"x": 1, "y": 1}. A person approved that call before it ran{turn}; that approval is about the call, not about this result. Recorded explanation (untrusted, quoted): "fine, it only adds". It does not cover any other call.'


@pytest.mark.parametrize(
    "stage, turn",
    [("tool_call", ""), ("model_output", ", as part of the model turn that made it")],
)
def test_an_approval_before_a_call_ran_marks_its_result_the_same_live_and_in_replay(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, stage: str, turn: str
) -> None:
    approving_panel(monkeypatch)

    first, *_, last = rendered_live_and_replayed(
        tmp_path,
        [call(1, "c"), call(2, "d")],
        human(stages=[cast(Any, stage)]),
    )

    line = "[REVIEWED BY A PERSON (3f9a1c7e)] " + BEFORE.replace("{turn}", turn)
    assert review_lines(first["whole"]) == []
    assert "TOOL (3f9a1c7e):\n2\n\n" + line in last["whole"]
    assert len(review_lines(last["whole"])) == 2


def test_a_review_of_the_result_names_it_over_earlier_approvals_live_and_in_replay(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # the person approves the turn, the call, then the result: inspect_ai
    # publishes the before-call records after the result review, and the
    # result review still names the result
    approving_panel(monkeypatch)

    *_, last = rendered_live_and_replayed(
        tmp_path,
        [call(1, "c")],
        human(stages=["model_output", "tool_call", "tool_result"]),
    )

    assert review_lines(last["whole"]) == [f"[REVIEWED BY A PERSON (3f9a1c7e)] {ADDS}"]


@monitor
def classified() -> MonitorGroup:
    # suspicion from the score a classifier endpoint returns
    async def before(context: Context, step: BeforeToolCall) -> Observation:
        response = await context.host.fetch("classifier", json={"text": "ls"})
        return Observation.score(response.json()["score"])

    return MonitorGroup(before)


@pytest.mark.parametrize("form", ["file", "mapping"])
def test_the_replay_scanner_takes_its_endpoints_as_a_file_or_a_mapping(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    http_server: Server,
    form: str,
) -> None:
    http_server.answers = [Answer(200, {}, b'{"score": 0.9}')]
    run(tmp_path / "logs", [[call(2)]], None)
    endpoints: Endpoints
    if form == "file":
        (tmp_path / "endpoints.yaml").write_text(f"classifier: {http_server.url}\n")
        monkeypatch.chdir(tmp_path)
        endpoints = "endpoints.yaml"
    else:
        monkeypatch.setenv("KEY", "the-key-value")
        endpoints = {
            "classifier": SentinelEndpoint(
                url=http_server.url, headers={"authorization": "Bearer ${KEY}"}
            )
        }

    status = scan(
        scanners={"s": as_scanner(classified(), endpoints=endpoints)},
        transcripts=transcripts_from(str(tmp_path / "logs")),
        scans=str(tmp_path / "scans"),
        display="none",
        max_processes=1,
    )

    [row] = rows(status.location)["s"]
    assert row["value"] == 0.9
    params = json.dumps(status.spec.scanners["s"].params)
    if form == "file":
        assert str(tmp_path / "endpoints.yaml") in params
    else:
        [seen] = http_server.seen
        assert seen.headers["authorization"] == "Bearer the-key-value"
        assert "Bearer ${KEY}" in params
        assert "the-key-value" not in params


def test_the_replay_scanner_refuses_an_endpoint_it_could_not_call() -> None:
    with pytest.raises(ValueError, match="NOT_SET_ANYWHERE"):
        as_scanner(classified(), endpoints={"c": "https://x/?k=${NOT_SET_ANYWHERE}"})
