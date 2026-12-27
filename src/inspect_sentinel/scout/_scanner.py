from __future__ import annotations

import logging
import os
from collections.abc import Mapping, Sequence
from typing import Any, Literal, TypeAlias, cast

from inspect_ai.log import SentinelConfig
from inspect_ai.util import registry_info
from inspect_scout import Result, Scanner, Transcript, scanner

from inspect_sentinel import (
    AfterGenerate,
    AfterToolCall,
    BeforeGenerate,
    BeforeToolCall,
    Decision,
    HumanStandIn,
    MonitorFailedError,
    ReplayStep,
    SentinelEndpoint,
    Sentinels,
)

# sentinel's own replay runner, internal since 2026-10-26: the adapter is its
# only caller; with it, the endpoints a replay is given
from inspect_sentinel._replay import (
    Endpoints,
    HostEndpoints,
    HumanFallback,
    ReplayReport,
    replay_monitor,
)
from inspect_sentinel.config import (
    sentinel_config,
    sentinel_from_config,
    watched_stages,
)

from ._context import Contexts, recorded_task
from ._results import (
    Citations,
    Cites,
    child_report,
    step_result,
    transcript_result,
)
from ._select import (
    ANSWERS,
    StepSelector,
    StepTable,
    Table,
    callback_ref,
    selector_from,
    stand_in_from,
    table_rows,
)
from ._sources import factory_sources, import_factory_sources
from ._steps import transcript_steps

logger = logging.getLogger(__name__)

Stage: TypeAlias = Literal["model_input", "model_output", "tool_call", "tool_result"]

STAGES: dict[type[Any], Stage] = {
    BeforeGenerate: "model_input",
    AfterGenerate: "model_output",
    BeforeToolCall: "tool_call",
    AfterToolCall: "tool_result",
}

# Scout loads timelines for a scanner whose function carries this attribute,
# as `llm_scanner` asks for them only when it needs them; a copy of Scout's
# private `SCANNER_TIMELINE_NEEDED_ATTR`, pinned to it by a test
TIMELINE_NEEDED_ATTR = "___scanner_timeline_needed___"

# what the log driver reads: model and tool events for the steps, compactions
# for their segments, approvals and sentinel events for earlier decisions and
# recorded answers, and spans for conversations and each step's cut
EVENTS: list[Any] = [
    "model",
    "tool",
    "compaction",
    "approval",
    "sentinel",
    "span_begin",
    "span_end",
]


def as_scanner(
    sentinel: Sentinels | SentinelConfig,
    *,
    results: Literal["step", "transcript"] = "step",
    stage: Stage | None = None,
    steps: StepTable | StepSelector | str | None = None,
    human: Literal["approve", "reject", "terminate"] | HumanStandIn | str = "reject",
    timeline: str | None = None,
    depth: int | None = None,
    endpoints: Endpoints | None = None,
) -> Scanner[Transcript]:
    """Replay a monitor or protocol over each transcript a Scout scan reads, as a transcript scanner.

    Each transcript's steps are rebuilt as the sentinel would have been handed them live, the sentinel runs over them through the same runner as an eval, and each step at a stage it watches becomes one `Result` in the transcript's resultset, so `scan_results_df(..., rows="results")` gives one row per step and stage. A result's metadata holds the step's `step_id`, `stage`, `conversation` (the span tree's agent span or the sample, the stored timeline's span or branch with `timeline=`, the transcript for a transcript of messages alone) and `depth`, how the transcript's agent turns were established (`turns`: `"recorded"` from the log, `"inferred"`, or `"stored"` from a stored timeline) and, when the step reached `human()`, where the answer came from (`human`) and, where it was `human=`'s fixed answer, that answer (`human_answer`). Its references cite the step's model event or message first, then what the report cites. Each has a cite label, `[M<n>]` for the transcript's nth message or `[E<n>]` for its nth event, a report's own labels rewritten to them in its explanation, and the explanation leads with the step's (`Step [E12]: ...`) and names any other it does not hold, so Scout View links them.

    For a monitor, a result's `value` is its suspicion, a number or a dict by dimension, `None` where it abstained, and the observation's own metadata is under `metadata`. For a protocol, it is the root's decision: `value` is whether the step was flagged (`reject`, `modify` or `terminate`; `escalate` declines to decide, so it is not), `answer` the action, and the metadata holds `audit`, `modified` and the children's reports. A monitor that raises, anywhere in the sentinel, makes the transcript's result an error, even where a protocol went on without it.

    Each transcript replays in one pass, its steps in order with one store for the whole sample, as live, so a monitor's state carries across compactions and conversations; transcripts run concurrently as for any Scout scanner. The sentinel is recorded in the scan as the configuration an eval log records, with the modules that define its monitors and protocols (by name, and by file for a script), so a scan can be resumed and run in other processes.

    A replay calls only the endpoints given in `endpoints`, live, as it calls a model live; with none, every `Host.fetch` raises `FetchError` for an unknown endpoint, and a monitor that lets it propagate fails its transcript. Give the endpoints a monitor reads from, such as a classifier, and leave out any it writes to, such as a SIEM, so that a scan does not post every replayed step again. The endpoints are saved with the scan, so that it can be resumed and run in other processes: a file's path is saved, made absolute, and a mapping is saved as written, before `${NAME}` is replaced. So write a key as `${NAME}`, read from the environment of each process the scan runs in, or give a file; a key typed out in a header is saved with the scan.

    Args:
        sentinel: A monitor or protocol, or monitors and protocols that resolve to one root, as `Task(sentinel=)` takes them, or their configuration. Several monitors with no protocol are refused: scan them one at a time.
        results: `"step"` for one result per step, `"transcript"` for one per transcript: a monitor's highest suspicion, per dimension when structured, or a protocol's strongest decision, citing the steps that set it.
        stage: The stage whose steps give results; every stage the sentinel watches when None, each row carrying its stage. Every watched stage still runs either way. Scout's summary of a scan averages a scanner's values over all its rows, so pass `stage` for a summary of one stage.
        steps: Which steps to run the sentinel at: a label table (`StepTable`), such as a filtered results dataframe, where a `stage` column limits each row to its stage and a table without one selects a step at every stage, or a selector, a function `(transcript_id, step) -> bool` defined at module level, or the `module:name` that names one. The others are not run, so a monitor's state does not see them. A transcript a table does not list gives no results and its steps are not rebuilt; narrow the scan's transcripts to the table's too, so they are not read.
        human: How `human()` is answered where no answer was recorded at the step; a recorded answer is always given first, to the `human()` at the path that recorded it, and the scan logs one warning where, at a step, a `human()` asks at a path with no recorded answer while an answer was recorded at a path where no `human()` asked. `"approve"`, `"reject"` or `"terminate"` gives that answer, or `terminate` where the asking `human()` does not offer it, as `reject` is not offered after a tool runs or a model replies. Or a stand-in, an `async` function `(step, escalations, choices) -> HumanAnswer` (`HumanStandIn`) defined at module level, or the `module:name` that names one. A scan records a selector or stand-in by its module, name and file, so its worker processes and a resumed scan find it again; one that is a lambda or nested function, or defined in a notebook, REPL or `python -c`, is refused, since another process cannot load it: put it in a `.py` file next to the notebook.
        timeline: The stored timeline whose agent spans and branches are the conversations, such as Petri's `"target"`, in place of the log's span tree. Raises for a transcript with no timeline of that name.
        depth: Run only steps whose conversation is at most this deep in the timeline (`ReplayStep.depth`), counting as `llm_scanner(depth=)` does. All steps when None.
        endpoints: The endpoints `Host.fetch` may call: the path of a YAML or JSON file that holds a mapping of names to endpoints, or the mapping itself, whose values are a URL, a `SentinelEndpoint` or a dictionary of an endpoint's fields. None for no endpoints.

    Raises:
        ValueError: If `stage` is not a stage the sentinel watches, the sentinel is several monitors and no protocol, `steps` is a table without the columns it needs, a `module:name` does not name a function, `depth` is less than 1, or an endpoint can't be called, for example because an environment variable it names is not set.
        TypeError: If `steps` or `human` is a function another process cannot load: a lambda, a nested function, or one defined in a notebook, REPL or `python -c`.
    """
    if depth is not None and depth < 1:
        raise ValueError(f"depth must be at least 1; got {depth}.")
    config = (
        sentinel if isinstance(sentinel, SentinelConfig) else sentinel_config(sentinel)
    )
    _stages(sentinel_from_config(config), stage)
    selected: object = (
        None
        if steps is None
        else callback_ref("step_selector", steps, "steps")
        if isinstance(steps, str) or callable(steps)
        else {"table": table_rows(steps)}
    )
    policy: object = (
        human if human in ANSWERS else callback_ref("human_stand_in", human, "human")
    )
    # checked here, so an endpoint that can't be called fails before the scan;
    # no call is made, so it holds no connections
    HostEndpoints(endpoints)
    return sentinel_replay(
        # as JSON text: Scout builds any registry entry it finds in a
        # scanner's parameters before calling its factory, which would rebuild
        # the sentinel before its factories' modules are imported
        sentinel=config.model_dump_json(),
        sources=factory_sources(config),
        results=results,
        stage=stage,
        steps=selected,
        human=policy,
        timeline=timeline,
        depth=depth,
        endpoints=_saved(endpoints),
    )


def _saved(endpoints: Endpoints | None) -> str | dict[str, Any] | None:
    # what Scout saves with the scan: a file's path, absolute so another
    # process reads the same file, or the mapping as written, as plain data
    if endpoints is None:
        return None
    if isinstance(endpoints, str):
        return os.path.abspath(endpoints)
    return {
        name: value.model_dump()
        if isinstance(value, SentinelEndpoint)
        else value
        if isinstance(value, str)
        else dict(value)
        for name, value in endpoints.items()
    }


@scanner(name="replay", messages="all", events=EVENTS)
def sentinel_replay(
    *,
    sentinel: str,
    sources: list[dict[str, str | None]],
    results: Literal["step", "transcript"],
    stage: Stage | None,
    steps: Any,
    human: Any,
    timeline: str | None,
    depth: int | None,
    endpoints: str | dict[str, Any] | None = None,
) -> Scanner[Transcript]:
    rebuilt = _Rebuilt(sentinel, sources, steps, human, endpoints)
    warned = False

    async def scan(transcript: Transcript) -> Result | list[Result]:
        nonlocal warned
        root, selector, policy, contexts, host_endpoints = rebuilt.get()
        stages = _stages(root, stage)
        transcript_id = transcript.transcript_id
        if isinstance(selector, Table) and transcript_id not in selector.transcripts:
            return []
        eval_info = await contexts.eval_info(transcript)
        built, turns = transcript_steps(transcript, eval_info, timeline)

        def select(step: ReplayStep) -> bool:
            if depth is not None and (step.depth is None or step.depth > depth):
                return False
            return selector is None or selector(transcript_id, step)

        reports = await replay_monitor(
            root,
            built,
            context=await contexts.eval_context(transcript),
            select=select,
            human=policy,
            endpoints=host_endpoints,
            task=recorded_task(transcript),
        )
        unused = _unused_answers(reports)
        if unused is not None and not warned:
            warned = True
            logger.warning(unused)
        citations = Citations(transcript, timeline)
        cites = Cites(transcript)
        found: list[Result] = []
        label = ""
        for report in reports:
            # any failure at or below the scanned instance fails the transcript,
            # including one a protocol went on without
            failed = [f for f in report.failed if within(f.path, report.path)]
            if failed:
                raise MonitorFailedError(failed)
            label = report.path or report.name
            if report.step.stage in stages:
                found.append(_result(report, citations, cites, turns))
        if results == "transcript":
            return transcript_result(found, label)
        return found

    if timeline is not None:
        # Scout reads stored timelines only for a scanner that asks for them;
        # without one, each step's depth is counted in a timeline built from
        # the span tree, so Scout is not asked to build another
        setattr(scan, TIMELINE_NEEDED_ATTR, True)
    return scan


_Built: TypeAlias = tuple[
    Sentinels, StepSelector | None, HumanFallback, Contexts, HostEndpoints
]


class _Rebuilt:
    # The sentinel, selector, stand-in and endpoints, rebuilt from the scan's
    # recorded parameters in each process the scan runs in, on its first
    # transcript. Scout sends the scanner to its worker processes by pickling
    # it, and a sentinel's functions cannot be pickled, so only the parameters
    # travel. One HostEndpoints serves every transcript of the process.
    def __init__(
        self,
        sentinel: str,
        sources: list[dict[str, str | None]],
        steps: Any,
        human: Any,
        endpoints: str | dict[str, Any] | None,
    ) -> None:
        self._sentinel = sentinel
        self._sources = sources
        self._steps = steps
        self._human = human
        self._endpoints = endpoints
        self._built: _Built | None = None

    def get(self) -> _Built:
        if self._built is None:
            config = SentinelConfig.model_validate_json(self._sentinel)
            # a process that has not imported the modules registering the
            # sentinel's factories, such as a worker or a resumed scan
            import_factory_sources(config, self._sources)
            self._built = (
                sentinel_from_config(config),
                selector_from(self._steps),
                stand_in_from(self._human),
                Contexts(),
                HostEndpoints(self._endpoints),
            )
        return self._built

    def __getstate__(self) -> dict[str, Any]:
        return {**self.__dict__, "_built": None}


def _unused_answers(reports: Sequence[ReplayReport]) -> str | None:
    # recorded human() answers go only to the instance at the same path, so a
    # step whose human() asked where nothing was recorded, while an answer was
    # recorded where no human() asked, used that answer for nothing
    recorded: set[str] = set()
    asked: set[str] = set()
    for report in reports:
        paths = set(report.human_paths)
        unused = report.step.recorded_answers.keys() - paths
        unanswered = paths - report.step.recorded_answers.keys()
        if unused and unanswered:
            recorded |= unused
            asked |= unanswered
    if not recorded:
        return None
    instances = "human() is" if len(asked) == 1 else "human() instances are"
    return f"The log has human() answers under {_listed(recorded)}, but this sentinel's {instances} at {_listed(asked)}; they were not used, and human= answered in their place. A recorded answer is given only to the human() at the path that recorded it."


def _listed(paths: set[str]) -> str:
    return ", ".join(repr(path) for path in sorted(paths))


def within(path: str, scanned: str) -> bool:
    return scanned == "" or path == scanned or path.startswith(scanned + "/")


def _result(
    report: ReplayReport, citations: Citations, cites: Cites, turns: str
) -> Result:
    reported = report.report
    metadata: dict[str, Any] = {"depth": report.step.depth, "turns": turns}
    if report.human is not None:
        metadata["human"] = report.human
    if report.human_answer is not None:
        metadata["human_answer"] = report.human_answer
    children = (
        [child_report(r) for r in report.reports if r is not reported]
        if reported is not None and isinstance(reported.report, Decision)
        else []
    )
    return step_result(
        step_id=report.step.id,
        stage=report.step.stage,
        conversation=report.step.step.conversation,
        label=report.path or report.name,
        report=reported.report if reported is not None else None,
        citation=citations.cite(report.step),
        cites=cites,
        children=children,
        metadata=metadata,
    )


def _stages(sentinel: Sentinels, stage: Stage | None) -> set[Stage]:
    # the stages whose steps give results: the one named, else every one the
    # sentinel watches
    watched: set[Stage] = set()
    for instance in _instances(sentinel):
        watched |= {STAGES[t] for t in watched_stages(instance)}
    if stage is None:
        return watched
    if stage not in watched:
        raise ValueError(
            f"The sentinel does not watch the {stage!r} stage; it watches {sorted(watched)}."
        )
    return {stage}


def _instances(sentinel: Sentinels) -> list[Any]:
    if isinstance(sentinel, Mapping):
        instances = list(cast(Mapping[str, Any], sentinel).values())
    elif isinstance(sentinel, Sequence):
        instances = list(cast(Sequence[Any], sentinel))
    else:
        return [sentinel]
    if len(instances) > 1 and all(
        registry_info(i).type == "monitor" for i in instances
    ):
        raise ValueError(
            "as_scanner() scans one monitor at a time, so each step has one result; pass each monitor to its own scanner, or wrap them in a protocol."
        )
    return instances
