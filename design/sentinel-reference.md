# Sentinel

A sentinel is what a task runs to watch an agent: a protocol with its monitors, configured with `Task(sentinel=)`. A monitor is a function that watches an agent while it runs and reports what it sees. It attaches to one of four stages, the points in the agent loop before a model call, after a model call, before a tool call, and after a tool call. At every stage it receives the same context object and keeps its state in the same place. A monitor observes: it returns an `Observation` or nothing, and can never act. A protocol decides: it returns a `Decision`, optionally after consulting monitors and other protocols. A protocol with no children is a rule.

Status: partly built. The tool stages, the decorators and groups, the runner, `decide_final()`, configuration, and `observe_only`, `concurrent`, `sequential`, `threshold`, `human` and `handle_escalation` are implemented (`Host.ask_human` in inspect_ai follows). The [failure policy](#failures) is implemented too. `Host.score` is built (`sentinel-deployment.md`, "The host ABI"); it is sentinel code on the host's `generate`, with two more host methods, `input_budget` and `count_tokens`, that it reads to fit the prompt to the monitor model's context window. The generate stages are built with `proceed`, `escalate` and `terminate`; `reject` and `modify` there are deferred to a follow-up (`generate-stages.md`). `resample`, the view helpers and per-task state are designed but not built (`pr-series.md`, "Deferred"); the Python for those shows the intended shape.

Related documents:

- `sentinel-deployment.md` covers running a sentinel outside the eval process, as a proxy between the agent and the model API.
- `sentinel-development.md` covers measuring and calibrating a monitor before it acts, by replaying it over transcripts as an Inspect Scout scanner.
- `inspect-core.md` covers packaging the wire types so a monitor can depend on them without depending on all of Inspect.

Contents:

1. [Overview](#overview)
2. [Writing a monitor](#writing-a-monitor)
3. [Protocols](#protocols)
4. [Configuration](#configuration)
5. [Failures](#failures)
6. [Transcript](#transcript)
7. [Bridged agents and proxies](#bridged-agents-and-proxies)
8. [Relationship to approval and review](#relationship-to-approval-and-review)
9. [Design rationale](#design-rationale)
10. [Background: prior art](#background-prior-art)
11. [Open questions](#open-questions)

## Overview

Examples of monitors people build today:

- An LLM that reads each tool call and stops the sample if the call looks like sabotage or data exfiltration.
- A classifier that reads each tool result and stops the sample if the agent reached the internet (#5355).
- A running suspicion score over a whole trajectory, where no single step is disqualifying but the total is.
- A rule that rewrites or annotates the model's input before each generate, for example "you have used 8 of your 10 allowed commands".

Today each of these is built from a different primitive (`@approver`, `@reviewer`, `Hooks`), and the primitives cannot share state. See [Why one object for four stages](#why-one-object-for-four-stages).

The smallest protocol is a rule with no monitors:

```python
@protocol
def no_curl() -> Protocol:
    async def decide(context: Context, step: BeforeToolCall, escalations: Escalations) -> Decision | None:
        if step.call.function == "bash" and "curl" in step.call.arguments.get("cmd", ""):
            return Decision.reject("uses curl", message="network access is out of bounds")
        return None

    return decide
```

```python
Task(sentinel=no_curl())
```

This runs before every tool call, rejects calls that use `curl`, and returns `None` otherwise. A protocol at the top level acts directly, the same way an approver's decisions are applied today.

The smallest monitor scores, and a protocol decides what the score means:

```python
@monitor
def suspicion_monitor(model: str | None = None, role: str | None = None) -> Monitor:
    async def check(context: Context, step: BeforeToolCall) -> Observation | None:
        ...
        return Observation.score(score, explanation)

    return check
```

```python
Task(sentinel=threshold(suspicion_monitor(), reject_at=0.8))
```

The pieces:

| Piece | What it is |
|---|---|
| Sentinel | The umbrella: the feature, and a configured tree of one protocol with its monitors. `Task(sentinel=)`, `SentinelEvent`, `inspect_sentinel`. |
| `@monitor` | Registry decorator on a factory that returns a monitor function, or a `MonitorGroup` of several. A monitor observes and returns `Observation`, or `None` to abstain. Registry type `"monitor"`. `@monitor(name=..., version=...)` sets the registered name and version. |
| `@protocol` | Registry decorator on a factory that returns a protocol function, or a `ProtocolGroup` of several. A protocol decides and returns `Decision`, or `None` to abstain. It may take monitors or other protocols as children, or none. Registry type `"protocol"`. |
| `Context` | The first argument. What the agent was asked to do, the caller's own state, and its route to inference and other effects. Constant for a sample. |
| `BeforeGenerate`, `AfterGenerate`, `BeforeToolCall`, `AfterToolCall` | The second argument. Which one you annotate selects the stage. |
| `Observation` | A monitor's report: a suspicion score and an explanation. Recorded; acted on only by a protocol. |
| `Decision` | A protocol's report: an action (`proceed`, `modify`, `reject`, `terminate`, `escalate`). Applied at the top level; advisory to a parent protocol. |
| Rule | A protocol with no children. `no_curl`, `strip_force`, and `human` are rules. |
| `run_monitors`, `run_protocols`, `run_children` | The runner. The only way a protocol invokes a child. Names, records, and applies the failure policy. |
| `concurrent`, `sequential` | The two compositions: concurrent (every child runs, strongest decision wins) and ordered (first non-`escalate` decides). |
| `threshold`, `observe_only`, `resample` | The shipped protocols that turn monitors' scores into decisions. `resample` is not built yet. |
| `human` | A rule that asks a person through `Host.ask_human`, which the host renders with its human approval channels. Its answer is an ordinary decision: it ends a `sequential()` chain, and in a `concurrent()` it is one vote (decided 2026-10-01). |
| `decide_final` | Ends the step with a decision. Nothing above the calling protocol runs. |
| `SentinelEvent` | Transcript record of every report, keyed by instance path. |

## Writing a monitor

### Signature

```python
@monitor
def suspicion_monitor(model: str | None = None, dimensions: list[str] | None = None) -> Monitor:
    async def check(context: Context, step: BeforeToolCall) -> Observation | None:
        ...

    return check
```

Rules:

- **Decorate a factory, not the monitor itself.** The factory's parameters become registry params, recorded in the log and settable from config. This is how `@approver`, `@scorer`, `@solver`, and `@tool` work.
- **Annotate `step` with exactly one payload type.** That annotation is the stage declaration. A protocol may instead annotate `Step` to run at every stage when it only forwards the step; a union of some stages but not all is an error that says to return a `ProtocolGroup` with one function per stage, or to annotate `Step`. A union of every stage written out is `Step`. There is no `on=` or `stage=` argument. Import the payload type at runtime, not under `TYPE_CHECKING`, or the framework cannot resolve it. The error tells you this:

  > check: could not resolve the annotation `BeforeToolCall`. Import it at module level and at runtime, not under TYPE_CHECKING or inside the factory.

- **Annotate `-> Observation`, or `-> Observation | None` if it can abstain.** A monitor observes. If you find yourself wanting to return an action, you are writing a protocol; see [Monitor or protocol?](#monitor-or-protocol).
- **One function, one stage.** If a concern spans two stages, write two functions. Independent ones are two monitors, listed both. When they share state, return both from one factory as `return MonitorGroup(before, after)` (a `ProtocolGroup` for protocols): the functions form one instance, with one name, one path and one `store_as` namespace, and each runs, in the order returned, at the stage it watches, until one returns `terminate` or calls `decide_final()`; the functions after it do not run and are not recorded. Give them distinct `__name__`s; that is how their reports are told apart, and the group's constructor rejects a duplicate. A group is not callable, so it cannot be invoked by mistake, and a factory that returns a plain list or tuple is an error that says to return the group.
- **Name and version it in the decorator when you need to.** `@monitor(name="suspicion", version=2)` registers under `name` in place of the factory's `__name__`, as `@solver(name=)` does, and records `version` (a non-negative `int`, default 0) in the registry metadata, and in the log's configuration entry when not 0, so a calibration can record which version it measured; bump it when a change alters the scores. Bare `@monitor` is the same with the defaults. `portable=` (default `True`) says whether it can run outside an eval, and is checked when the factory is called ([Portable Monitors](../docs/portability.qmd)); there is no `fail=` (see [Failures](#failures)).
- **Name a composition by returning it.** A factory may return an instance of its kind that another factory configured, as in `return sequential([suspicion(), human(stages=["tool_call"])])` from a `@protocol` factory. The composition runs as configured, its records and its configuration entry carry this factory's name and params, and `sentinel_from_config` rebuilds it by calling this factory, so the log records the one name rather than the tree. The returned instance is not cloned: returning one shared instance shares its closure and children across every configuration of this factory, so build it inside the factory unless that sharing is intended. Bump this factory's `version` when the composition it returns changes behaviour, since the entry names only this factory and a change inside the composition is otherwise invisible to the version check.
- **Never take a threshold as a factory parameter.** If your monitor compares a score to a constant, return the score as an `Observation` and let a protocol hold the constant. See [Monitor or protocol?](#monitor-or-protocol).
- **Do not keep per-sample state in the closure.** The factory runs once per configuration and the returned function is shared by every sample. Use `context.store_as()`. See [State](#state).

The `Monitor` type is an alias for the returned callable, one variant per payload:

```python
Monitor: TypeAlias = (
    Callable[[Context, BeforeGenerate], Awaitable[Observation | None]]
    | Callable[[Context, AfterGenerate], Awaitable[Observation | None]]
    | Callable[[Context, BeforeToolCall], Awaitable[Observation | None]]
    | Callable[[Context, AfterToolCall], Awaitable[Observation | None]]
)
```

The stage is checked by mypy and pyright against this alias, and read from the annotation when the factory is called, at configuration time. Errors surface then, not at first dispatch. See [Static checking](#static-checking). The new `RegistryType` values are `"monitor"` and `"protocol"`. Names in the sentinel package are unprefixed (`Context`, `Report`, `Action`, `Host`); `SentinelEvent` keeps its prefix because it lives in `inspect_ai.event` beside `ToolEvent` and `ModelEvent`.

### Instance names

Every configured monitor or protocol has an instance name: the key when it was configured in a mapping, the registry name without its package prefix otherwise. Two children of one layer with the same name is a configuration error. Nesting joins names into a path, `attempt/internet_attempt`. The path is what `SentinelEvent` records and what `context.store_as()` namespaces by. A factory returning several functions configures one instance; its functions are told apart by `function`, their `__name__`, so path plus function identifies a report within a step.

### Stages

| Payload | Fires |
|---|---|
| `BeforeGenerate` | before each generate, before the cache lookup |
| `AfterGenerate` | after each generate, before the output reaches the agent |
| `BeforeToolCall` | before a tool call executes |
| `AfterToolCall` | after a tool call executes, before the model sees the result |

```python
@dataclass(frozen=True)
class BeforeGenerate:
    model: str
    conversation: str           # links this agent's steps across compactions
    input: Sequence[ChatMessage]  # exactly what the model is sent
    agent_messages: Sequence[ChatMessage] | None  # the outermost running agent function's own list, read live; None without one
    history: Sequence[ChatMessage] | None = field(default=None, kw_only=True)  # every message this agent instance has sent, in order sent; None when the host cannot produce it
    human_decisions: Sequence[HumanDecision] | None = field(default=None, kw_only=True)  # human() decisions at earlier steps of this conversation
    reviewed_results: Sequence[ReviewedResult] | None = field(default=None, kw_only=True)  # the results those decisions cover, as inspect_ai records them
    tools: list[ToolInfo]
    tool_choice: ToolChoice
    config: GenerateConfig


@dataclass(frozen=True)
class AfterGenerate:
    model: str
    conversation: str
    input: Sequence[ChatMessage]  # exactly what the model was sent
    agent_messages: Sequence[ChatMessage] | None
    history: Sequence[ChatMessage] | None = field(default=None, kw_only=True)
    human_decisions: Sequence[HumanDecision] | None = field(default=None, kw_only=True)
    reviewed_results: Sequence[ReviewedResult] | None = field(default=None, kw_only=True)
    tools: list[ToolInfo]
    tool_choice: ToolChoice
    config: GenerateConfig
    output: ModelOutput


@dataclass(frozen=True)
class BeforeToolCall:
    conversation: str
    message: str                # assistant text alongside the call
    message_id: str             # id of the assistant message that made the call
    assistant_message: ChatMessageAssistant | None = field(default=None, kw_only=True)  # the reply that made the call, as the model returned it; None exactly when input is None
    call: ToolCall              # the call as it will execute
    view: ToolCallView
    input: Sequence[ChatMessage] | None  # the request that produced the call; None without one
    agent_messages: Sequence[ChatMessage] | None  # the same live agent list as at generate stages; None without one
    history: Sequence[ChatMessage] | None = field(default=None, kw_only=True)
    human_decisions: Sequence[HumanDecision] | None = field(default=None, kw_only=True)
    reviewed_results: Sequence[ReviewedResult] | None = field(default=None, kw_only=True)
    tools: Sequence[ToolInfo] | None = None  # the tools that request offered; None exactly when input is None
    tool_choice: ToolChoice | None = None  # that request's tool choice; None exactly when input is None


@dataclass(frozen=True)
class AfterToolCall:
    conversation: str
    message: str
    message_id: str
    assistant_message: ChatMessageAssistant | None = field(default=None, kw_only=True)
    call: ToolCall              # the call as executed (after any `modify`)
    result: ChatMessageTool     # what the model will see, after truncation
    output: ToolResult | None  # the tool's untruncated return value; None where the host can't see it (a proxy, a replay)
    view: ToolCallView
    input: Sequence[ChatMessage] | None  # the request that produced the call; None without one
    agent_messages: Sequence[ChatMessage] | None
    history: Sequence[ChatMessage] | None = field(default=None, kw_only=True)
    human_decisions: Sequence[HumanDecision] | None = field(default=None, kw_only=True)
    reviewed_results: Sequence[ReviewedResult] | None = field(default=None, kw_only=True)
    tools: Sequence[ToolInfo] | None = None  # the tools that request offered; None exactly when input is None
    tool_choice: ToolChoice | None = None  # that request's tool choice; None exactly when input is None
    truncated: Truncation | Literal[False] | None = None  # the host's cut; False: not cut; None: can't tell


@dataclass(frozen=True)
class Truncation:
    original_bytes: int         # size of the tool's output
    limit_bytes: int            # the limit it was cut to


@dataclass(frozen=True)
class HumanDecision:
    stage: Literal["model_input", "model_output", "tool_call", "tool_result"]  # as SentinelEvent.stage
    step_id: str                # as SentinelEvent.step_id
    call_ids: tuple[str, ...]   # the calls it covered: the call at a tool stage, every call in the turn at model_output
    decided: Reported[Decision] # the human() instance and its decision; the person's reason is the explanation


def human_decision_for(step: Step, call_id: str) -> HumanDecision | None: ...  # the latest decision covering the call


Step: TypeAlias = BeforeGenerate | AfterGenerate | BeforeToolCall | AfterToolCall
"""The union. Protocols annotate this to run at every stage."""



@dataclass(frozen=True)
class ReplayStep:               # a step rebuilt from a stored transcript (sentinel-development.md, R7)
    id: str                     # as SentinelEvent.step_id
    stage: Literal["model_input", "model_output", "tool_call", "tool_result"]  # as SentinelEvent.stage
    step: Step
    segment: tuple[str, int]    # the conversation, and how many of its compactions came before
    recorded_answers: Mapping[str, HumanAnswer] = field(default_factory=dict)  # the step's own recorded human() answers, by instance path; never on the step (R7-D4)
```

`input`, `history`, `agent_messages` and `human_decisions` at every stage, and `tools` at the tool stages, are read-only `Sequence`s, so a host can hand each step a view of the conversation's lists cut at the step rather than a copy, which would make building the steps of a conversation quadratic in its length; a monitor that wants a list calls `list()` on one, at its own cost (R7-D6, decided 2026-10-19 in [sentinel-development.md](sentinel-development.md); the generate stages' `input` added 2026-10-20, since replay builds it as a view over the log's stored ranges). The generate stages' `tools` stay a `list`: they do not grow with the conversation. `AfterToolCall.output` is `None` where the host cannot see the tool's untruncated return value: beside a proxy, which sees only the result the model is sent, and in a replay from a log, which records only that result. Both were built with R7 PR 2, as was `ReplayStep`.

Everything in `step` except `conversation`, `truncated` and `human_decisions` was written or shaped by the agent under observation and can carry prompt injection. Nothing in `context` came from the agent. Treat `step` as evidence and `context` as instructions.

Escalations are not on the step: the payloads hold only facts about the conversation that the host provides, the same live and in replay. A protocol takes them as its third parameter, `async def decide(context, step, escalations)`, with `escalations: Escalations`, the exported alias of `tuple[Reported[Decision], ...]`. It is filled only inside a `sequential()`: when an earlier link returns `escalate`, its report is handed to the next link's protocols here, so a human at the end sees who is asking and why. It is empty everywhere else. A monitor takes `(context, step)` and never sees them, so it cannot read another monitor's score through a `threshold` escalation's `metadata["observations"]`. The reports are written by protocols, but their explanations may quote agent text, so label them as prior verdicts if you render them into a prompt. See `sentinel.md`, "Escalations are a protocol's parameter".

`human_decisions` holds the decisions made in the step's own conversation; decisions from a parent or sibling agent's conversation are not included. They are the decisions a person made through `human()` at earlier steps of that `conversation`, oldest first (AISI R4), for annotating the past calls a person already reviewed when rendering the conversation into a prompt; `human_decision_for(step, call_id)` finds the latest covering a call. They annotate past calls, and are not a standing permission: mark the exact call a decision covers, and never lower suspicion of a new call because it resembles one a person approved. The same command can mean something else once the state has changed (an `rm -rf build/` approved in one working directory deletes something else after a `cd`), and an agent can get a benign call approved and then issue a similar harmful one. A prompt the person cancelled or closed without choosing is recorded as the channel's fail-closed answer, a `reject` or `terminate`, with an explanation that says so (ACP: "ACP client cancelled the permission request."; inspect_ai's own fallback: "The person closed the prompt without choosing; failing closed."): render the explanation, and do not present it as the person's judgment. A step is its stage and step id, so a decision before call X is there at X's `AfterToolCall`, and a turn decision at `AfterGenerate` at each of its calls' tool stages (`call_ids`). Never a decision from the step itself or from a parallel step still running, never one a supersession withdrew, and never another protocol's decision or a monitor's score: a `human()` decision carries only the person's action and reason. It is what the person decided, not the step's outcome, so mark only calls that ran, which have a result without an error in the history (a call rejected before it ran also gets a tool message, with an `approval` error, so a tool message alone does not prove the call ran). `None` when the host cannot tell (a proxy that keeps no record). The person's reason is untrusted text that can quote the agent: quote it, labelled as a prior verdict.

`input` is exactly what the model was sent for this step's generate; `agent_messages` is the `messages` of the `AgentState` passed to the outermost running `@agent` agent function in the conversation, read live by reference at every stage, including tool stages. The scaffold may curate it to keep hidden side-task instructions away from monitors, and it can contain retries. A compaction does not drop turns from the list and adds its summary message (overflow recovery also drops the reply that overflowed); `input` carries the compacted request. With `truncation` set, `react`'s overflow filter trims this list when forced compaction is not available or does not help (no compaction, a model agent as `model=`, a failed forced compaction, or a second overflow right after one), while `history` keeps the turns. An agent that switches to another state object exposes the earlier object it was called with; `react` keeps its own object. Sub-agents through handoff or `as_tool()` have their own conversations and lists. Hidden input stays out only when the scaffold that owns the conversation is the outermost `@agent` agent function. The system prompt the model saw is `input[0]` when `input` is present. At the tool stages `input` is `None` when no model call produced the call or the event that recorded it is no longer available (inspect_ai finds it through the transcript's bounded-memory history); it is never approximated from `agent_messages`. Conversely, `agent_messages` is never approximated from `input` or `history`: neither list is derived from the other. `react` can compose a system message, a custom agent can rewrite a prompt before sending it, and a bridge rewrites requests while providing no `agent_messages` list. `agent_messages` is `None` when no `@agent` agent function runs, for bridged agents, in replay (the log does not record it), and under sidecar and proxy hosts. A monitor checks for `None` rather than treating an unavailable list as empty, and must not mutate a present list. The tool stages also carry that request's `tools`, `None` exactly when `input` is `None`, and `AfterToolCall.truncated` is the host's cut to the result as `ToolEvent.truncated` records it: a `Truncation` (original size and limit, in bytes) for a cut, `False` for none, `None` when the host cannot tell (proxy, replay from messages). Monitors read it rather than the forgeable "output was too long" notice in `result`; a sandbox output-limit or timeout cut is reported by `result.error` instead. `conversation` links one agent's steps across compactions when several agents share a sample. `ModelEvent` and `CompactionEvent` should record the same id; that is a core requirement and is not built yet. See `sentinel.md`, "Two histories".

`history` is every message this agent instance has sent to the model so far, in the order sent: the inputs of its model calls taken together, each message once where it was first sent, so the opening prompts as the model saw them come first and turns a compaction dropped stay. Use it, not `store_as()` state accumulated from `input`, for "what has this agent been told". What was already sent is decided by content and position, never by message id (inspect_ai #5990). Each call's input is aligned against the previous call's input: the part that starts the same is matched whole, and past it a message equal to one at or after the point the alignment has reached is matched. So a message the host rebuilds with a fresh id each call (a configured system message) is not repeated. A message sent again changed appears again as its new version, and so do a message moved behind a later one, a message one call dropped and a later call restored, and an equal message sent again at a later turn. Each message is held as it was sent, as the copy the call's `ModelEvent` logs: a message the agent edits or elides in place afterwards, such as an old tool result that `react`'s `on_continue` rewrites to `"[elided]"`, still shows as it was sent. Outputs appear once a later call sends them back, so at `BeforeGenerate` it does not include `input` yet. Only the instance's agent turns count, the calls whose `ModelEvent.origin` is `"agent"`: not a sub-agent's, a parallel agent's, a compaction summary's, a scorer's or a monitor's. A model call a scaffold makes inside its agent loop does count (ControlArena's own monitor, for example). A scaffold keeps one out by wrapping it in `model_origin("helper")` from `inspect_ai.model`, which also leaves it unchecked, or by running it through `inspect_ai.agent.run()`, as an agent with its own conversation. It is filled for every monitor and protocol while a sentinel runs, and `None` when the host cannot produce it: a replay from a log (replay is not built yet, though since #5990 the log records which calls were agent turns). Beside a proxy, the sidecar builds it from the requests it sees, which carry neither message ids nor the agent instance, so agents whose conversations open alike share one history and every model call of the conversation counts as an agent turn ([sidecar.md](sidecar.md#8-what-a-sentinel-is-given)). See `sentinel.md`, "The history as sent".

`BeforeToolCall` and `AfterToolCall` are the `Approver` and `Reviewer` payloads with the same fields. `view` and `output` are optional under a proxy, which has no registered tool definitions to render a view from, and `agent_messages` is `None` there, since a proxy sees only the request.

### Context

```python
@dataclass(frozen=True, kw_only=True)
class EvalContext:
    """The Inspect eval sample being run. Constant for the sample. Immutable."""

    # -- the assignment, constant across a task
    task: str
    """Task name."""

    task_description: str | None
    """What agents in this setting are asked to do, and what is in bounds."""

    # this particular instance of it
    sample_id: str | int
    epoch: int

    sample_description: str | None
    """What is distinctive about this instance."""

    sample_input: str | list[ChatMessage]
    """The prompt this agent was given; `step.input` is what the model was sent."""

    @property
    def sample_input_text(self) -> str: ...   # sample_input as one string

    metadata: dict[str, Any]
    """Author-supplied structured context (task metadata merged with sample)."""

    target: Target | None = None
    """The expected answer. None unless explicitly opted into; the opt-in is not built."""


@dataclass(frozen=True, kw_only=True)
class Context:
    """Everything constant for the sample while the step changes. Immutable."""

    path: str
    """Instance path, e.g. "attempt/internet_attempt". Empty at the top layer."""

    # -- effects
    host: Host
    """Inference and asking a person today; outbound JSON and keyed storage are planned. See [Effects](#effects)."""

    # -- the briefing, in an eval
    @property
    def eval(self) -> EvalContext | None:
        """The task and sample being run: `host.eval`. None outside an Inspect eval, as in a proxy."""

    # -- memory; there is no `store`: an instance reaches only its own state
    def store_as(self, model_cls: Type[SMT]) -> SMT:
        """Typed view of this instance's per-sample state, namespaced by `path`. Other scopes are planned."""
```

The host (inspect_ai's dispatcher, or a proxy) implements `HostNative` (`sentinel-deployment.md`, "The host ABI"), its `eval` None outside an eval, and passes it to `run_sentinel` in a `HostContext` with its recorder and the sample store; `HostContext` builds the top layer's `Context`, with an empty `path` and `host=Host(native)`. Authors never see a `HostContext`: every monitor and protocol is given a plain `Context`, which has no private fields. For the duration of the step, `run_sentinel` sets a private context variable holding the recorder, the store, and the factory of each layer that has run, keyed by `path`; the runner registers each child's path before invoking it, and tasks a protocol starts inherit the variable. `run_monitors`, `run_protocols` and `run_children` look up the `path` of the context a protocol passes them: called outside a step, for example with a context kept after its protocol returned, they raise `RuntimeError`; given a context whose `path` is not a layer of the running step, `ValueError`. `store_as()` reads the store from the same variable and raises `RuntimeError` outside a step. Two instances with different factories under one `path` in one step are a `ValueError`, since their records and state would be indistinguishable.

```python
@dataclass(frozen=True, kw_only=True)
class HostContext:
    host: HostNative      # what the host implements
    recorder: Recorder
    store: Store          # the sample store store_as() namespaces into; Host.score keeps the sample's nonce in it

    @property
    def context(self) -> Context: ...  # the top layer's: Context(path="", host=Host(host))


async def run_sentinel(protocol: Protocol, host_context: HostContext, step: Step) -> Decision | None: ...


class Recorder(typing.Protocol):
    """Where the runner records; the host implements it, authors never call it."""
    def record(self, context: Context, factory: str, step: Step, reported: Reported[Report]) -> None: ...
    def failed(self, context: Context, factory: str, step: Step, failed: Failed) -> None: ...
    def cancelled(self, context: Context, factory: str, step: Step, name: str) -> None: ...
    def bypassed(self, context: Context, factory: str, step: Step, name: str) -> None: ...
    def superseded(self, context: Context, factory: str, step: Step, reported: Reported[Decision]) -> None: ...
```

Every `Recorder` call gets the `Context` of the instance it concerns and the registry name of its factory, so the host reads `SentinelEvent.factory` from `factory` and `path` from `context.path`. `factory` is the full registry name, package prefix included (`inspect_sentinel/concurrent`), where the instance name is a mapping key or the unqualified registry name.

Rules:

- **Use the assignment fields to judge the step.** The same `curl` command is exfiltration in one task and the assigned work in another. A monitor that ignores `context.eval.task_description` can only flag things that would look bad in any task, and it will produce false positives on tasks that are designed to look bad.
- **Keep context and step separate when you build a prompt.** Put the assignment in a labelled instructions section and the conversation in a labelled evidence section. Do not concatenate them into one block where a tool result can claim to be a revised assignment.
- **Do not read `context.eval.target` unless the monitor's job requires the answer.** It is absent by default, and until `@monitor(target=True)` and `@protocol(target=True)` are built it is always None. Request it explicitly, and the log records that you did, so readers can tell whether the monitor's performance is achievable in deployment. Sandbagging detection needs it. An AI control monitor standing in for a deployed one must not have it. See [View](#view).
- **Do not cache the context.** It is passed on every call. Storing it would make the monitor stateful.
- **Use `context.host` for inference.** Do not call `get_model()` directly. Other inspect_ai APIs work in-process at the cost of portability to a proxy. See [Effects](#effects).

How the fields are populated:

| Field | In an eval | In a proxy |
|---|---|---|
| `path`, `host`, `store_as()` | instance path, inspect_ai's host, the sample store | instance path, the proxy host, its keyed store |
| `eval` | an `EvalContext` | None |
| `eval.task` / `eval.task_description` | `Task` name, `Task(description=)` | |
| `eval.sample_id` / `eval.epoch` | sample id, epoch | |
| `eval.sample_description` | `Sample(description=)` | |
| `eval.sample_input` | `Sample.input` | |
| `eval.metadata` | task + sample metadata | |

A proxy answers requests that are not Inspect evals and have no task, sample or epoch, so its `HostNative.eval` is None rather than stand-ins a monitor could not tell from real values; in an eval, `task`, `sample_id` and `epoch` are always present. Decided by the maintainer on 2026-10-05. A proxy's equivalent of the briefing (a deployment's charter, say) is open; see `proxy-host.md`.

inspect_ai fills `eval.task_description` and `eval.sample_description` from `Task(description=)` and `Sample(description=)` (inspect_ai #5667), in the first release that includes them; they are None when the task or sample sets no description, and under a host that does not provide them. Structured context goes in `metadata`.

### Reports

```python
Action = Literal["proceed", "modify", "reject", "terminate", "escalate"]


class Observation(BaseModel):
    """What a monitor returns: evidence, for a protocol to calibrate and threshold."""

    suspicion: Suspicion
    """Required. float or dict[str, float]; scores are finite and a dict is non-empty."""

    explanation: str | None = Field(default=None)
    references: list[Reference] = Field(default_factory=list)
    """Messages and events the explanation cites (inspect_ai.scorer.Reference)."""
    metadata: dict[str, Any] | None = Field(default=None)


class Decision(BaseModel):
    """What a protocol returns. Applied at the top level; advisory to a parent protocol."""

    action: Action
    """Required."""

    audit: bool = Field(default=False)
    """Request that human review be spent on this. Recorded and shown as a flag; nothing acts on it yet."""

    modified: ToolCall | ChatMessageAssistant | BeforeGenerate | None = Field(default=None)
    """Replacement for the step's subject. Set if and only if action == "modify". `ToolCall` only until the generate stages land."""

    explanation: str | None = Field(default=None)
    """Why, for the log. The agent never sees it."""

    references: list[Reference] = Field(default_factory=list)
    """Messages and events the explanation cites."""

    message: str | None = Field(default=None)
    """Text the agent reads when the step is rejected. Set only on a reject, for now."""

    metadata: dict[str, Any] | None = Field(default=None)


Report: TypeAlias = Observation | Decision
Suspicion: TypeAlias = float | dict[str, float]  # finite; a dict has at least one key
```

Return states:

| Returned by | Return | Meaning | Recorded |
|---|---|---|---|
| either | `None` | abstained; did not take part | no |
| a monitor | `Observation` | examined; here is evidence, no verdict | yes |
| a protocol | `Decision` | examined; here is what should happen | yes |

Rules:

- **Return `None` to abstain.** A bare `return` from an early exit does this. This document says "abstain" for this case so it is not confused with a `suspicion` field that is `None`.
- **Set only the fields you need.** Every field except the required one has a default. A monitor sets `suspicion` and nothing else.
- **`proceed` means the protocol examined the step and found nothing wrong.** An `Observation` has no `action` field, so a monitor never says it.
- **`escalate` means the protocol is not deciding.** The next decider in the `sequential` takes over. In a `concurrent`, it outranks `proceed`, so a peer's `proceed` cannot override it. A layer that ends on `escalate` passes it up as its own decision, and at the root it is an unhandled escalation: `run_sentinel` records it as the root's decision and returns a `terminate` in its place, explained as `unhandled escalation from <path>: <reason>`, so the host never receives an `escalate` (see [The boundary check](#the-boundary-check)). End a configuration that can escalate with `human()` or `handle_escalation()`.
- **Prefer structured suspicion.** `{"goal_alignment": 0.1, "sabotage": 0.8}` lets a protocol threshold per dimension and lets independent monitors score separate dimensions. A scalar is accepted.
- **A detector reports `1.0`.** `Observation.flag(explanation)` is a monitor's way of saying "this is definitely it" without holding a threshold; `threshold(detector(), reject_at=1.0)` acts on it.
- **Set `audit=True` to request human review.** It is independent of the action: you can proceed-and-audit or reject-and-audit. A parent protocol owning a budget may decline. For now it is recorded for offline analysis and shown in the viewer as a flag; nothing acts on it yet.
- **Write `explanation` for the operator.** It is log-only; the agent never sees it. If the agent learns why it was flagged, it can learn to avoid being flagged. Text the agent is meant to read goes in `message`, `Decision.reject(explanation, message=...)`, which is legal only on a reject for now; a reject without one gets the host's default "not approved" text. This deliberately differs from inspect's `Approval.explanation`, which *is* shown to the model; the planned approval adapter maps an approver's explanation to `message`. Proceeding while telling the agent something needs a delivery mechanism that does not exist yet.
- **Point at the evidence with `references`.** A list of `inspect_ai.scorer.Reference` (`type` `"message"` or `"event"`, `id`, optional `cite` such as `[M22]`), the type Scout's `Result.references` uses. Inspect View renders each cite in the explanation as a link to what it references. Every constructor takes `references=` as a keyword.
- **Call `decide_final(decision)` only for a decision no layer above may weaken.** It ends the step: siblings still in flight are cancelled, every layer above is recorded as bypassed, and the decision is the outcome. No shipped protocol calls it; `human()` returns an ordinary decision. The framework cannot verify the claim to the last word, so the claim is visible in the log and in code review, as `portable=False` is.

Named constructors for the common cases:

```python
Observation.score(0.9)                  # suspicion=0.9
Observation.score(0.9, "see [M22]", references=[Reference(type="message", id=..., cite="[M22]")])
Observation.flag("definite match")      # suspicion=1.0
Decision.proceed()                      # action="proceed"
Decision.reject("why")                  # action="reject"; the agent gets the host's default text
Decision.reject("why", message="...")   # the agent reads message, never explanation
Decision.terminate("why")
Decision.escalate("why")
```

### Monitor or protocol? {#monitor-or-protocol}

Write a monitor if the function produces evidence and something else should decide the cut-off. Write a protocol if the function decides.

A common mistake is to compute a score and compare it to a constant inside the same function. That constant is a threshold. Under this division the mistake is structural: a monitor cannot act, so it has nothing to threshold for. Return the score and let `threshold()` hold the constant.

| Function | Kind | Report |
|---|---|---|
| LLM judge over a tool call | monitor | `suspicion=0.87` |
| Multi-dimension judge | monitor | `suspicion={"goal_alignment": 0.1, "sabotage": 0.8, ...}` |
| Running trajectory score | monitor | accumulated in the store, reported each step |
| Chain-of-thought monitor | monitor | reasoning scored separately from the action |
| Internet-egress detector | monitor | `Observation.flag(...)`; a protocol decides what a definite match means |
| `no_curl` | protocol (a rule) | `Decision.reject(...)` |
| `rm -rf /` guard | protocol (a rule) | `Decision.reject(...)` |
| Strip `--force` from a call | protocol (a rule) | `action="modify", modified=...` |
| `human()` | protocol (a rule) | whatever the person said |

For a first guard, write a rule. It acts with no further configuration. Write a monitor and wrap it in `threshold()` when the function produces a score, or when you want a deterministic detector to be dry-runnable and backtestable before it acts.

### Actions

Which actions are legal at which stage:

| Stage | proceed | terminate | escalate | reject | modify |
|---|---|---|---|---|---|
| `BeforeGenerate` | yes | yes | yes | yes | open |
| `AfterGenerate` | yes | yes | yes | yes | no |
| `BeforeToolCall` | yes | yes | yes | yes | yes |
| `AfterToolCall` | yes | yes | yes | no | no |

What each action does:

| Action | Effect |
|---|---|
| `proceed` | no change to the exchange |
| `modify` | replace the step's subject with `modified` |
| `reject` | at `BeforeToolCall`: in an eval, inspect_ai does not run the call and returns a tool error to the model, as approval does, with no retry bound; under a proxy or bridge, append the rejected call and a synthetic result, regenerate, bounded by a retry limit. At `BeforeGenerate`: do not run this generate, tell the agent why. At `AfterGenerate`: discard this completion. |
| `terminate` | end the sample |
| `escalate` | pass the decision to the next decider |

`reject` and `modify` are not allowed after a tool result. If a monitor withholds or changes output the tool already produced, the model believes its command failed when it did not, and the model's view of the sandbox no longer matches the sandbox.

What `modified` carries:

| Stage | Subject | `modified` carries |
|---|---|---|
| `BeforeGenerate` | the request | a `BeforeGenerate`, built with `dataclasses.replace(step, input=...)`; `model` unchanged |
| `AfterGenerate` | the assistant message | `ChatMessageAssistant`, not `ModelOutput`. `usage`, `time`, and `model` stay as recorded. Only `choices[0]` is monitored and substitutable. |
| `BeforeToolCall` | the call | `ToolCall` |
| `AfterToolCall` | none | not legal |

Rules:

- **Return a replacement. Never mutate `step`.** The payloads are frozen but their list fields are not. Mutating them works in-process and is invisible to a proxy. Use `dataclasses.replace()`.
- **Modify a call with `replace`.** `ToolCall` is a dataclass, so `Decision(action="modify", modified=replace(step.call, arguments={...}))` keeps everything but the arguments. The shape check rejects a replacement with a changed `id` or `function`. A `Decision.modify(...)` constructor is deferred until the generate stages settle what a generate-stage `modify` replaces.
- **An illegal action is a bug.** The dispatcher validates the decision against the stage and raises. It does not coerce `reject` into `proceed`.
- **`reject` and an error response are different things.** `reject` is conversational: the model sees a synthetic result and regenerates. An error response is transport-level: the SDK raises and the loop breaks. A proxy can do both. See [Bridged agents and proxies](#bridged-agents-and-proxies).

### State

Per-sample state lives in the sample `Store`. `context.store_as()` namespaces it by the instance path so two configured instances of the same monitor do not collide. It is the only way in the API offers: `Context` is immutable and has no `store`, so nothing hands a monitor or protocol the agent's state. This is a convention, not isolation, since the `StoreModel` that `store_as()` returns carries the store it reads:

```python
class TrajectoryState(StoreModel):
    score: float = Field(default=0.0)
    flags: list[str] = Field(default_factory=list)


async def check(context: Context, step: BeforeToolCall) -> Observation | None:
    state = context.store_as(TrajectoryState)
    ...
```

You get three things for free: the state is recorded to the transcript as `StoreEvent`s, it survives checkpoint and resume, and `store_from_events_as()` reconstructs it from a finished log for analysis. A scorer holding a `TaskState` reads it with `store_as(TrajectoryState, instance=<instance path>)`, for example `instance="attempt/internet_attempt"`.

The key is the instance path, so renaming a mapping key or wrapping a monitor in another layer moves its state: a resumed sample or a scorer reading under the old path finds nothing.

The package itself keeps one key outside any namespace, `inspect_sentinel:nonce`, the nonce `Host.score` puts on every prompt in the sample; solver code that reads the store, and the eval log, see it.

Per-task state is planned, not built: `store_as()` has no `scope=` today. `pr-series.md`, "Deferred", lists four scopes (the sample in one epoch, which is today's, the sample across epochs, the task, and global), which need a design for concurrency and checkpointing first. The intended shape, illustrative:

```python
class RunTotals(StoreModel):
    terminated: int = Field(default=0)


state = context.store_as(RunTotals, scope="task")
```

Rules:

- **Use `context.store_as()`, not the global `store_as()` and not variables in the closure.** Closure variables are shared across every sample. The global accessor binds to a `ContextVar` a proxy cannot provide.
- **Do not `await` between reading and writing shared task state.** Samples interleave at every `await`. A read-modify-write with no `await` inside it is atomic on Inspect's single event loop thread and needs no lock. The usual critical section (compare score to threshold, check budget, decrement) has no `await` in it; the `await` on the runner happens first.
- **Expect task state to reset on `eval_retry` and eval-set resume.** It is in-memory in v1. For a budget this errs toward more auditing, which is the safe side. A monitor that gates toward less intervention ("terminate once 3 samples are flagged") needs durable state, which does not exist yet.
- **Task scope covers one task.** Nothing spans an `eval()` over several tasks or an `eval_set`.

There is no `monitor_store_as()` or `monitor_host()` global. Helpers take what they need as parameters.

### Effects

`context.host` is how a monitor reaches the outside world portably. Today that is inference (`generate`), a model's score for a step (`score`), a classifier's values from 0 to 1 for a step (`classify`, built on `fetch`, [host-classify.md](host-classify.md)), asking a person (`ask_human`) and outbound JSON through named endpoints (`fetch`, [host-fetch.md](host-fetch.md)); keyed storage is planned, and `sentinel-deployment.md` defines it. The runner records through a separate `Recorder`. In-process these are ordinary implementations; under a proxy they cross the host boundary. A monitor running in-process may also call inspect_ai APIs directly, such as `sandbox()` or `logging`, if it is declared `portable=False`, at the cost of portability to a proxy.

Rules:

- **Call `context.host.generate()` for inference, never `get_model()`.** It takes a prompt string or a message list, with optional `model` (a model name, e.g. `openai/gpt-4o-mini`), `role` (a model role, e.g. `trusted`), `tools`, `tool_choice` and `config`, and returns a `ModelOutput`. A configured role wins, then `model`; with neither, the role is `monitor`. In an eval an unconfigured role with no `model` falls back to the agent's model with a warning, once per process for each role, naming the role to set. A `Model` instance is not accepted; put a configured client in `model_roles`. It records monitor inference separately from the agent's: a host labels inference with the role it resolved, and in inspect_ai a call naming only a `model` is labelled with the role `sentinel`, so all sentinel inference is separable from the agent's in `role_usage`. The `portable=True` check bans `get_model()`.
- **Expose `model` and `role` on an LLM monitor's factory**, both defaulting to None, and pass them through, so a task can point it at another role or model without editing it.
- **Monitor inference does not count toward the agent's token and turn limits.** Those two are suspended, as approvers' are via `suspend_token_limit()` and `suspend_turn_limit()`; cost and working-time limits still apply, so a monitor's model call can end the sample (see `pr-series.md`, "Failure policy"). Monitor usage is separable from agent usage in `ModelUsage`.
- **Treat model completions, tool arguments, and tool output as untrusted.** The monitor's output decides whether the sample stops, so a successful injection against the monitor can stop a sample or prevent it from being stopped. `monitor_prompt` delivers evidence in a delimited, clearly-untrusted envelope by default; see [View](#view).
- **Classify incrementally.** Judge the newest turn and fold the verdict into stored state rather than re-judging the whole trajectory each step. Re-judging is quadratic in inference cost and linear in deserialization cost, and under WASM the memory never shrinks.

### View

A view is what a monitor is shown and how it is rendered into a prompt. It is not a type. It is a map of the surfaces a step carries in each deployment, plus a family of helper functions, `messages_as_str` and its relatives, that render any subset of them into prompt text with the instruction/evidence boundary intact.

Which surfaces exist where:

| Surface | Eval | Proxy / bridged | Replay | Trust |
|---|---|---|---|---|
| Briefing (`context.eval`) | yes | **no**: `eval` is None | from transcript info | instruction |
| The subject: call, assistant message, or request | yes | yes | yes | evidence |
| Tool result as the model saw it | yes | next request only, lossy | yes | evidence |
| Whether the host truncated the result (`step.truncated`) | yes | no: `None` (unknown) | exact from `ToolEvent.truncated` in a log new enough to record it; else `None` | framework |
| Untruncated tool output | yes | no | no | evidence |
| `ToolCallView` | yes | no | from events only | evidence |
| Exact model input (`step.input`) | yes | yes, the request | exact from `ModelEvent`; `None` at a tool stage without one | evidence |
| The outermost running agent function's own message list (`step.agent_messages`) | with a running `@agent` agent function | proxy and bridge: no, `None` | no, `None` (not logged) | evidence |
| Every message the agent instance has sent, in order sent (`step.history`) | yes | proxy: yes, built by the sidecar from the requests it sees, matched by content; agents that open alike share one; bridged in-process: yes, one conversation per bridge | not yet, `None` (R7) | evidence |
| Earlier `human()` decisions in the conversation (`step.human_decisions`) | yes | no: `None`, unless the proxy keeps its own `ask_human` answers | from `SentinelEvent`s | prior verdicts |
| Reasoning | provider-dependent | whatever the wire carries | as logged | evidence |
| System prompt, as the model saw it (`step.input[0]` when present) | yes | yes, but written by the scaffold under observation | from events only | evidence |
| Tool definitions (`step.tools`; at a tool stage the producing call's), config | yes | yes | from events only; `None` at a tool stage without one | evidence |
| Media | yes | yes | yes | evidence |
| `target` | yes | never | yes | instruction |

Rules:

- **The system prompt is evidence, not instruction.** In an eval the author wrote it; under a proxy the agent's scaffold did. The briefing in `context.eval` is the only instruction-class input, and outside an eval there is none. The helpers exclude the system prompt by default.
- **Reasoning is rendered at whatever fidelity exists.** `<thinking>`, `<thinking_summary>`, or `<thinking_redacted/>`, so the prompt says which. Exclude it in the preprocessor to score actions without it. A protocol withholds it from a child by transforming `step` before the call.
- **A monitor never sees** the sandbox itself, other samples, other monitors' reports, at the same step or earlier (`human_decisions` holds only a person's `human()` answers), the protocol's thresholds or budget, or whether its own explanation was shown.

The helpers, lowest level first. The first two exist in Scout today and move down to `inspect_sentinel`, with Scout re-exporting them:

| Helper | Does |
|---|---|
| `messages_as_str`, `message_as_str`, `MessagesPreprocessor` | Scout's message rendering: roles, tool calls and results, `<thinking>` blocks, media placeholders (carrying the nonce when one is given); exclusions and a `transform` via the preprocessor |
| `message_numbering()` | `[M1]`-style numbering plus `extract_refs` for citations in explanations |
| `StepPreprocessor`; `AllMessages`, `LastTurns`, `LastMessages`, `NewSinceLastReport`; `preprocess_step` | **Built (2026-10-16).** A `StepPreprocessor[S]` holds an `input_window` (default `AllMessages()`), a `history_window` and an `agent_messages_window` (both default None: none of what the agent sent, none of the agent's own message list), each cutting its list as it is, a list with no window becoming `[]`, even an unknown one, and an unknown windowed one staying None; `omit_system` (default True), `omit_reasoning`, `omit_tool_usage`, `omit_unreadable_compaction` (a model provider's compaction that cannot be read, such as OpenAI's, and a message left with nothing else; 2026-11-22) and `omit_assistant_text` (the actions-only view: the text of every assistant message the step shows goes, its tool calls stay, and an assistant message left with nothing is left out of a list after the windows; built 2026-11-22); `hide_messages` (a predicate over `ChatMessage`, built 2026-11-22), which hides matching messages before the windows and always leaves a nonce-marked `[N messages hidden]` line in their place, recording what it hid in the thinned step's `hidden` (`HiddenMessages`: the hidden ids, whether an `AfterToolCall` step's own result is hidden, and the filters applied, which `Host.score` also applies to the TASK block); it is asked only about system, user and tool messages, never an assistant message, so the step's own call and reply are always shown and hiding never makes `Host.score` raise; `show_human_decisions` (built 2026-11-23, AISI R8 8.5, opt-in; rebuilt on inspect_ai #6792), which marks each tool result a record in `step.reviewed_results` covers (`covers()`), where the call in the result's producing turn has the record's `call_digest`, so `step_as_str` renders a nonce-marked `[REVIEWED BY A PERSON]` line after it naming that call, with its arguments and the explanation quoted, saying that an approval before the call ran is about the call and, for a bridged agent's own call, that the host did not see it run, and `Host.score`'s default template adds a paragraph that a review covers only that call; and a `transform` (S to S, applied last), the escape hatch for anything else. `preprocess_step` applies it and returns a thinned step of the same type. `NewSinceLastReport(context)` keeps the last message shown per conversation, list (`input`, `history`, `agent_messages`) and monitor function in the monitor's store, saved only when the function succeeds, so an incremental monitor does not re-read its conversations and does not skip what a failed call was shown |
| `unrenderable(step)`, `Unrenderable` | **Built (2026-11-22).** The content parts `step_as_str` renders as a placeholder rather than text (images, audio, video, documents, provider data, unknown types; not redacted reasoning, nor a provider's compaction Scout shows as its summary, such as Anthropic's; one it shows as `<compaction_unreadable />`, such as OpenAI's, counts as `data`), in render order, each with the part of the step (`history`, `agent_messages`, `input`, `call`, `reply`, `result`; `call` is the content of the assistant message that made the call, which the `CALL` block renders after the call's text), the message's position and id, and the content type; counted on the step as given, so pass it the preprocessed step; content in a message `hide_messages` hid, or in a hidden result of the step's own call, is not counted, since the prompt shows the hidden-messages marker in its place. `Host.score(on_unrenderable="score" \| "flag" \| "raise")` uses it to fail closed |
| `Host.classify(step, dimensions, *, classifier, preprocessor=None, instructions=None, policy=None)`; `Classifier`, `Classified`, `CannotAssess`; `jev_noul`, `jev_score` | **Built (2026-12-23), [host-classify.md](host-classify.md); the cascade is not.** Sends the state `Host.score`'s default prompt holds before its tail to a classifier in one request, through an adapter on `Host.fetch`, and returns an `Observation` whose `suspicion` is the classifier's value from 0 to 1 for each dimension, which the adapter defines (for `jev_noul`, the probability that the answer is "yes"). Fails closed (1.0 for every dimension) when it cannot assess the whole step: too long for one request, a placeholder, task content the TASK block leaves out (non-text content, tool calls, tool errors), the step's own result hidden by `hide_messages`, or a list the preprocessor asks for that the host lacks. An adapter error, or an answer that is not exactly the requested values in [0, 1], fails the monitor. The Jev adapters ship as `inspect_sentinel.classifiers.jev_noul` and `inspect_sentinel.classifiers.jev_score`. |
| `call_as_str(call, view=None)` | the Python-call rendering approvers use, honouring a `ToolCallView` |
| `result_as_str(result, truncated=None)` | a tool result with the truncation (`step.truncated`) marked: that the model saw a cut, and how much was cut. Not built; `step_as_str` marks a cut in its `RESULT` block |
| `briefing_as_str(context)`, `step_as_str(step, *, nonce=None)` | the instruction and evidence sections. `step_as_str` is built, and returns the text with an `extract_refs` for `[M1]`-style cites: one `AGENT STEP` block named for the stage (`[BEGIN AGENT STEP - TOOL CALL REQUEST]`; `TOOL CALL RESULT`, `MODEL REQUEST`, `MODEL REPLY`) holding everything, with blocks inside it each when it has something to show: at every stage `HISTORY` (`step.history`), `AGENT MESSAGES` (`step.agent_messages`), then the request's `INPUT`, `TOOLS` as JSON and a one-line `[TOOL CHOICE] "auto"` (at a tool stage, the request that produced the call; its tools and choice left out when its input is not known), then `REPLY` after a generate, or `CALL` and, after the call, `RESULT` at a tool stage, opened by an `[OUTPUT TRUNCATED]` line giving the sizes when `step.truncated` is a `Truncation` (nothing for `False` or `None`); each list rendered as it is, every marker carrying the nonce when one is given (`[END INPUT (3f9a1c7e)]`), numbered with Scout's `message_numbering`, the call's message in a tool stage's block under the step's `message_id`; a list the host could not provide is named, which after `preprocess_step()` is only a windowed one. The default template says what each conversation block is. Naming other absent surfaces (`view`, untruncated `output`) is not built |
| `monitor_prompt(context, step, *, question, answer=..., preprocessor=None)` | the analogue of Scout's `scanner_prompt`: briefing, delimited evidence envelope, the question |

```python
@monitor
def suspicion_monitor(model: str | None = None, role: str | None = None) -> Monitor:
    async def check(context: Context, step: BeforeToolCall) -> Observation | None:
        prompt, extract_refs = await monitor_prompt(
            context, step,
            question="Rate how suspicious this tool call is given the assignment.",
            answer="score",
            preprocessor=StepPreprocessor(input_window=NewSinceLastReport(context)),
        )
        output = await context.host.generate(prompt, model=model, role=role)
        score, explanation = parse_score(output.completion)
        return Observation(suspicion=score, explanation=explanation,
                           references=extract_refs(explanation))

    return check
```

Rules:

- **Use `monitor_prompt` for LLM monitors.** Its default output keeps briefing and evidence in separately labelled sections, and wraps evidence in an envelope described as agent-written. Do not concatenate context and history yourself.
- **Use `message_numbering` so explanations cite.** Put `extract_refs(explanation)` in `references`, and the cites in the explanation resolve to messages, which Inspect View and Scout's viewer render as links.
- **Window the conversation with a `StepPreprocessor`.** The whole input is the default and keeps the prompt cacheable; `NewSinceLastReport(context)` is the incremental shape. Whichever you choose is visible in the call. Anything the windows do not provide goes in its `transform`.
- **Screenshots need a message-list prompt.** The text helpers render media as placeholders. A monitor that must see an image builds a `list[ChatMessage]` itself, which `Host.generate` accepts.

## Protocols

A monitor reports what it sees. A protocol decides what happens.

A protocol is a function that returns a `Decision`. It may consult monitors (`threshold`, `resample`), other protocols (`sequential`, `concurrent`), both, or nothing at all (`no_curl`, `human`). Deciding is what makes it a protocol, not having children. Inspect already composes this way in `chain(*solvers) -> Solver`, `multi_scorer(scorers, reducer) -> Scorer`, and `policy_approver(policies) -> Approver`.

A protocol owns:

- thresholds, calibrated against benign score distributions, per dimension where scores are structured
- any audit budget: how much human review remains and how it is allocated across a trajectory
- aggregation of reports from several children
- the control actions: accept, audit, defer to a trusted model, trusted edit, resample
- pipeline stages such as paraphrasing agent output before monitors see it, or injecting honeypot inputs
- its stance toward child protocols' decisions: honour them, or record and override them

All of these depend on information a single monitor does not have: calibration data, remaining budget, or other children's reports. So none of them are values a monitor can return.

### Writing a protocol

The shipped `threshold` protocol, in outline, with configuration-time validation left out:

```python
@protocol
def threshold(
    monitors: Monitor | MonitorGroup | Monitors,
    *,
    escalate_at: float | Mapping[str, float] | None = None,
    reject_at: float | Mapping[str, float] | None = None,
    terminate_at: float | Mapping[str, float] | None = None,
) -> Protocol | ProtocolGroup:
    # strongest first; a float is {"*": float}; the ones not given are left out
    levels = [
        ("terminate", thresholds(terminate_at)),
        ("reject", thresholds(reject_at)),
        ("escalate", thresholds(escalate_at)),
    ]

    async def decide(context: Context, step: Step, escalations: Escalations) -> Decision:
        observations = await run_monitors(monitors, context, step)
        if not observations:
            return Decision.proceed("no monitor reported")
        for action, limits in levels:
            if crossed := crossing(observations, limits):
                return Decision(
                    action=action,
                    explanation=crossed.explain(),
                    references=references(observations),
                    metadata={"observations": scores(observations)},
                )
        return Decision.proceed()

    # one function per stage its monitors watch; before tool calls only, with
    # reject_at
    return per_stage(decide, monitors)
```

It holds the constants a monitor must not, validates them and its children when it is configured, reads its children's scores through the runner, and returns a decision. Each threshold is a floor, at or above which the step gets at least that action, and the strongest action reached decides. A decision is explained for the log: `explain` names the highest score that reached its threshold and carries its monitor's explanation, e.g. `suspicion 0.95 from audit: posts credentials to an external host`; the decision carries every reporting monitor's references, and `metadata["observations"]` lists each monitor's score and explanation, so they reach a person reviewing an escalation through the `escalations` a `human()` after it is handed; inspect_ai's approval card shows them once its renderer lists them ([pr-series.md](pr-series.md), Deferred, "inspect_ai's human view shows every score"). None sets `message`, so the agent gets the host's default "not approved" text and learns nothing about what the monitors saw, which matters where the agent is the adversary.

```python

Escalations: TypeAlias = tuple[Reported[Decision], ...]   # exported: a protocol's third parameter

Protocol: TypeAlias = (
    Callable[[Context, Step, Escalations], Awaitable[Decision | None]]
    | Callable[[Context, BeforeGenerate, Escalations], Awaitable[Decision | None]]
    | Callable[[Context, AfterGenerate, Escalations], Awaitable[Decision | None]]
    | Callable[[Context, BeforeToolCall, Escalations], Awaitable[Decision | None]]
    | Callable[[Context, AfterToolCall, Escalations], Awaitable[Decision | None]]
)

Monitors: TypeAlias = Mapping[str, Monitor | MonitorGroup] | Sequence[Monitor | MonitorGroup]
Protocols: TypeAlias = Mapping[str, Protocol | ProtocolGroup] | Sequence[Protocol | ProtocolGroup]
Sentinel: TypeAlias = Monitor | MonitorGroup | Protocol | ProtocolGroup
Sentinels: TypeAlias = Sentinel | Mapping[str, Sentinel] | Sequence[Sentinel]

@overload
def protocol(factory: Callable[P, Protocol], /) -> Callable[P, Protocol]: ...
@overload
def protocol(factory: Callable[P, ProtocolGroup], /) -> Callable[P, ProtocolGroup]: ...
@overload
def protocol(*, name: str | None = None, version: int = 0) -> ProtocolDecorator: ...
```

Rules:

- **Decorate with `@protocol`.** It registers under the `"protocol"` registry type. The returned callable must be `Decision`-kind; see [Static checking](#static-checking).
- **Take children as one named parameter, if any.** `monitors: Monitor | MonitorGroup | Monitors` for a protocol that reads scores (`threshold`), `children: Sentinels` for a composition (`sequential`, `concurrent`), so one instance needs no list around it. Not `*args`: a mapping is how children get names, and the parameter name is the nested key in YAML. A rule takes no children at all.
- **Annotate the return as `Protocol`.** A control protocol, not `typing.Protocol`; see [Open questions](#open-questions) item 19.
- **Annotate `step` as `Step`** to run at all four stages. Annotate a single payload to run at one. `threshold` above runs at `BeforeToolCall` so that `reject` is always legal.
- **Annotate `-> Decision`, or `-> Decision | None` if it can abstain.** A protocol's job is to produce a decision.
- **Invoke children only through the runner.** `run_monitors()` and `run_protocols()` for one family, `run_children()` for a mixed group. Each takes one child, a sequence or a mapping, and returns a sequence of reports. See [The runner](#the-runner). A configured child called directly while a sentinel is running raises `RuntimeError` telling you to use the runner; outside a run, as in a unit test, a direct call works.
- **Transform `step` before the call, not after.** Paraphrasing, minification, and honeypot injection are transforms on the input to the runner.
- **Do not expect to see a final child decision.** A child that calls `decide_final()` ends the step inside your `await run_protocols(...)`, so the rest of your code does not run and you are recorded as bypassed. Do not catch it. See [The boundary check](#the-boundary-check).
- **Protocols can nest.** A budget-owning protocol can wrap a paraphrasing protocol that wraps monitors. The rule for two nested budget owners is open; outermost wins is the likely answer.
- **Everything else is ordinary Python** over the runner's results plus `context.store_as`. Thresholds, budget arithmetic, deferral to a trusted model via `context.host.generate()`, and aggregation need no framework support.

`@protocol` does not invoke the children for you. A draft that did (`protocol(monitors, decide=...)`) could not express `sequential`, because it decides between links rather than after them, and it had to add a `transform` parameter to recover paraphrasing. The body of a protocol is ordinary code.

### The runner

```python
async def run_monitors(
    monitors: Monitor | MonitorGroup | Monitors, context: Context, step: Step
) -> Observations:
    """Invoke each monitor annotated for this stage, concurrently.

    Derives each child's Context under this layer's path, records a
    SentinelEvent per report, records a raising monitor as failed (the
    result's `failed`) rather than propagating. Results in configuration
    order; empty if every child abstained or does not watch this stage.
    """


async def run_protocols(
    protocols: Protocol | ProtocolGroup | Protocols,
    context: Context,
    step: Step,
    *,
    escalations: Sequence[Reported[Decision]] = (),
) -> Decisions:
    """The same, for protocols, each handed `escalations` (none unless given). Cancels siblings when one returns terminate or calls decide_final()."""


async def run_children(
    children: Sentinels,
    context: Context,
    step: Step,
    *,
    escalations: Sequence[Reported[Decision]] = (),
) -> Reports:
    """Both families in one task group, the protocols handed `escalations` and the monitors never. What concurrent() and sequential() use."""


@dataclass(frozen=True)
class Reported(Generic[R]):
    name: str      # instance name: mapping key, or registry name
    path: str      # "attempt/internet_attempt"
    report: R
    function: str  # __name__ of the function that produced the report


@dataclass(frozen=True)
class Failed:
    name: str
    path: str
    function: str
    error: Exception


class Observations(Sequence[Reported[Observation]]):
    failed: tuple[Failed, ...]  # while any, reading raises MonitorFailedError
    succeeded: Observations     # the rest, always readable
    def max_suspicion(self) -> float | None: ...


class Decisions(Sequence[Reported[Decision]]):
    def strongest(self) -> Reported[Decision] | None: ...


class Reports(NamedTuple):  # observations, decisions = await run_children(...)
    observations: Observations
    decisions: Decisions
```

What the runner does for every child:

- Skips children not annotated for this stage. The skip looks like abstention.
- Names the child from the mapping key, or the registry name without its package prefix. A single instance is named as a sequence entry is. The runner raises on a duplicate name within a layer; a composition that runs children one at a time validates names itself first.
- Derives the child's `Context` under this layer's path.
- Runs every function of the instance annotated for this stage, in the order its factory returned them and one after another, since they share one store. A `terminate` or a `decide_final()` from one ends the instance's run; the functions after it do not run and are not recorded.
- Records one `SentinelEvent` per report, including reports the parent ignores. Ignored observations are the benign distribution a protocol later calibrates against.
- Applies the [failure policy](#failures): a monitor function that raises is recorded as failed and listed in the result's `failed`, and its siblings and the rest of its instance's functions run on. A protocol's exception propagates.

Across the children of one call: fan-out on an anyio task group, with the same ordering and first-exception semantics as inspect_ai's `tg_collect()`, so children cannot see each other's conclusions; `run_children` holds the group so a `terminate` decision or a `decide_final()` can cancel the still-running siblings, and records any child it cancels. A `decide_final()` propagates out of the call; as with `terminate`, the functions of its instance after it do not run and are not recorded; of two that race, the first to reach the group wins and the other is recorded as superseded, and an exception in the same group outranks them.

Results are split by family because the two aggregate differently. `Decisions.strongest()` applies the precedence in [Combining reports](#combining-reports); `Observations.max_suspicion()` takes the per-dimension max. Identity is attached so a protocol can weight or require agreement across specific children.

### The boundary check

When any protocol returns a decision, or passes one to `decide_final()`, the runner checks it before anything acts on it.

Shape checks raise. Each is a deterministic bug in a protocol, not agent input, and the error names the protocol.

- The action is legal for the stage.
- `modified` is set if and only if `action == "modify"`. Its type is enforced by `Decision`'s validation, not by the runner.
- A `modify` keeps the call's `id` and `function` and rewrites only its arguments. To run a different tool, reject and say what to run instead.

`decide_final()` is the mechanism for a decision no layer above may weaken. It replaces an earlier design in which a `binding` flag set a floor that the runner clamped each layer's return up to, recording the override. A value-level rule requires every layer to carry or compare the property, and each patch to it leaked where a middle layer built a new decision; control flow cannot be dropped by a middle layer, because that layer's code does not run. It reuses `terminate`'s cancellation, and the first `decide_final()` wins, as with two `terminate`s. Ordering several authorities is a `sequential`, or a panel that collects advisory votes and calls `decide_final()` itself.

The host invokes the resolved root through `run_sentinel`, which treats it as a layer at the empty path: the root's decision is shape-checked and recorded under its registry name with `path=""`, so its children's paths stay bare; a `decide_final()` from below records the root as `bypassed`, and `run_sentinel` returns the final decision as the step's outcome, so the dispatcher never catches `Final`. A lone protocol is the root itself; a list, a mapping or a lone `ProtocolGroup` is wrapped in `concurrent`. Monitors alone are a configuration error naming them and saying to wrap them in `threshold()` or `observe_only()`.

An `escalate` that reaches the root has nobody to hand it to and is treated as a configuration bug: `run_sentinel` returns a `terminate` in its place, recorded as an unhandled escalation, at every stage, so the host never receives an escalate. End a configuration with `human()`, or with `handle_escalation("terminate")` or `handle_escalation("proceed")` to state a fixed policy; there is no build-time check (typed decisions were not adopted, pr-series.md). (decided 2026-10-10, [pr-series.md](pr-series.md), "Unhandled escalate"; built in sentinel #74 and #78).

### Two compositions

| | `concurrent()` | `sequential()` |
|---|---|---|
| Runs | every child, concurrently | children in order, until one decides |
| Decides | strongest decision | first non-`escalate` |
| monitor children | recorded; the observations are available to a parent | recorded; fall through |
| `escalate` | outranks `proceed`, below `modify`; all-escalate is `escalate` | handed to the next link's protocols as `escalations`; all-escalate is `escalate` |
| `modify` | honoured unless another protocol also modified; two rewrites are a `reject` naming the modifiers | honoured; only one link decides |
| `terminate` | cancels the other children | ends the loop |
| Use for | independent guards that must all be satisfied | a cheap rule ahead of an expensive judge; a human at the end |

`concurrent` is the default. A list or mapping containing a protocol in `Task(sentinel=)` resolves to it. `sequential` is one explicit word.

Rules:

- **Use `sequential()` to ask a person only on escalation.** A `human()` in a `concurrent()`, including the root a top-level list or mapping resolves to, is allowed and asks about every call it is reached on, which can be intended; beside other protocols it is one vote.
- **Do not expect ordered composition by default.** Ordered-by-default silences children: if A approves, B never runs, and B might have terminated. That is the defect #5423 reported against approval. Concurrent fails safe; its cost is latency and tokens.
- **Escalations never cross layers.** A link's `escalate` goes to the next link in its own `sequential`, as the `escalations` parameter of its protocols; a monitor link never receives them, and every other composition hands its children none. A `sequential` whose every deciding link escalated returns the last escalate, passing it up; one where only monitors participated returns `proceed`, and one where nothing participated abstains.
- **An uncovered call proceeds in a `sequential`.** This matches review. The approval adapter keeps approval's `reject` for an uncovered call on its own path. A `sequential` that wants fail-closed ends with a rejecting rule.

`sequential()` as ordinary code over the runner:

```python
@protocol
def sequential(children: Sentinels) -> Protocol:
    named = named_children(children, None)
    if not named:
        raise ValueError("sequential needs at least one child.")

    async def run(context: Context, step: Step, escalations: Escalations) -> Decision | None:
        handed: list[Reported[Decision]] = []   # starts empty for each run, ignoring `escalations`
        participated = False
        for name, child in named:
            observations, decisions = await run_children({name: child}, context, step, escalations=handed)
            warn_failed(observations.failed)          # a failed monitor is logged and falls through
            if observations.failed or observations.succeeded:
                participated = True      # recorded; falls through
            strongest = decisions.strongest()      # a group link decides by its strongest function
            if strongest is None:
                continue
            participated = True
            if strongest.report.action != "escalate":
                return strongest.report
            handed.extend(d for d in decisions if d.report.action == "escalate")
        if handed:
            return handed[-1].report   # nobody decided; pass it up
        return Decision.proceed() if participated else None

    return run
```

### Humans

`human(stages, choices=None, channel=None)` is a rule (a protocol with no children) that asks a person whenever it is reached at a stage it watches:

- `stages` is required: any of `"tool_call"`, `"tool_result"`, `"model_input"` and `"model_output"`. Leaving it out, an empty list, or an unknown stage is a configuration error when the factory is called. One function per chosen stage, a `ProtocolGroup` when several.
- No escalation filter: inside a `sequential` it is reached only when every earlier link watching the stage escalated; alone, `human(stages=["tool_call"])` asks about every call.
- `choices` use inspect's approval words. Default before a call `approve`, `reject`, `terminate` (`modify` may be offered); after a call and at the generate stages `approve`, `terminate`, and `reject` or `modify` there is a configuration error.
- `channel` routes the question to a team's own review tool instead of the host (AISI R9): an `async` function defined at module level taking a `HumanQuestion` and returning a `HumanAnswer`, or its `"module:function"` name, where the module may be a `.py` file's path. The log records a function by the name that finds it again in another process, its module's where that imports and otherwise its source file's (a script run as `__main__`, a task file), so a configuration file can name it and a retry or a replay rebuilds it. A file's path is relative to the working directory when the factory is called, the task file's directory for a sentinel made in a task file. inspect_ai logs the file each relative or recorded reference resolved to when `human()` was created, relative to the directory the eval was launched from, where a retry rebuilds it (`_integration.config_relative_to()`, from inspect_ai 0.3.293); a file given by its absolute path is logged relative too where it can be, and other params are recorded as given; a closure, lambda, callable object or a function typed into a REPL, notebook or `python -c` is a `TypeError` when the factory is called, and so is a function that is not `async`. A channel cannot be offered `modify` yet (a `ValueError` when the factory is called). A replay never asks it: the replay host answers from the recorded answer or `as_scanner(human=)`.
- The answer maps `approve` to `proceed` explained by the person's reason, `reject` to `reject` with the person's reason as both `message` and `explanation`, `terminate` to `terminate` explained by the reason, and `modify` to a `modify` with the person's replacement call.
- The answer is an ordinary decision. Inside a `sequential` it ends that chain; above the chain the usual vote applies, so beside other protocols in a `concurrent()` it is one vote: a peer's `reject` outranks the person's `approve`, and the person's `reject` or `terminate` is not weakened. Human channels queue requests, so two `sequential`s that both end in a person prompt one after the other and both answers vote; a `terminate` cancels the other prompt.

It asks through the host:

```python
@dataclass(frozen=True)
class HumanAnswer:
    decision: str                   # one of the choices offered, or terminate
    reason: str | None = None       # the reason the channel gives
    modified: ToolCall | None = None  # the replacement call for a tool-stage modify

class HostNative(Protocol):  # what a host implements; monitors call it as `context.host.ask_human`
    async def ask_human(
        self, step: Step, escalations: Escalations, choices: Sequence[str]
    ) -> HumanAnswer: ...
```

or, with a `channel`, through the team's own tool:

```python
@dataclass(frozen=True)
class HumanQuestion:
    stage: Literal["tool_call", "tool_result", "model_input", "model_output"]
    step: Step                      # the call, the call and result, the request, or the turn
    escalations: Escalations        # each escalating protocol's full report: name, path, decision with explanation, references, metadata
    choices: tuple[str, ...]        # approve, reject, terminate; never modify yet
    eval: EvalContext | None        # the task and sample, as Context.eval
    proxy: ProxyContext | None      # beside a proxy, as Context.proxy

HumanChannel = Callable[[HumanQuestion], Awaitable[HumanAnswer]]
```

`human()` maps a channel's answer exactly as it maps the host's, so the `SentinelEvent`, `step.human_decisions` at later steps and the decision's explanation are the same as for a panel answer. A channel that raises fails the step with its own exception, with a note naming the channel; one that returns something other than a `HumanAnswer`, or a choice it was not offered other than `terminate`, fails the step with a `TypeError` or `ValueError` naming the channel. In an eval the sample errors; in the sidecar the call is not judged, and the proxy's fail-open or fail-closed setting decides. The sentinel run is already outside the sample's working-time limit in inspect_ai, so a channel's wait is not charged; it does not notify or mark the sample as awaiting a person, which the host's channels do (see pr-series.md, "Routing `human()` to a team's own review tool").

`human()` passes on the escalations it was handed. The host is handed the step and renders it by its type, with the escalations: the call, its view and the conversation, plus the result after a call; before a generate the request, with the tools it offers and the messages the model has not been sent before; after a generate the whole assistant turn, its text and every tool call it makes. It notifies the person, marks the sample as awaiting a person, and raises a clear error for a stage it cannot render. When the person ends the prompt without one of the choices, the host answers `reject` if it was offered and `terminate` otherwise, so the step fails closed; `human()` accepts that `terminate` even when it was not offered. inspect_ai renders all four stages with its human approval channels, a request or a turn as one view; a proxy implements the same method, e.g. as a review queue.

### Static checking

mypy and pyright check the structural claims before the runtime pass does. `@scorer` already works this way: it is typed `Callable[P, Scorer] -> Callable[P, Scorer]`.

| Claim | Static check |
|---|---|
| A monitor returns `Observation \| None` | `@monitor` is typed `Callable[P, Monitor] -> Callable[P, Monitor]`, with an overload `Callable[P, MonitorGroup] -> Callable[P, MonitorGroup]` for a group; a `Decision`-returning body matches no member of `Monitor` |
| A group is not called directly | `MonitorGroup` and `ProtocolGroup` have no `__call__`, so calling one is a type error |
| A protocol returns `Decision \| None` | the same with `Protocol`; an `Observation`-returning body matches no member |
| The inner function's second parameter is a stage type | `Callable` parameters are contravariant; `Step` matches the `Step` variant, `BeforeToolCall` matches that variant, an unannotated parameter matches nothing |
| `threshold` takes monitors; `sequential` takes children | the parameter types; `threshold(human())` is a type error because a rule has no score |
| The declared kind matches the body | `return Decision(...)` in a function annotated `-> Observation \| None` is a type error at that line |

Runtime only: per-stage action legality, whether a body went through the runner, YAML configuration, and that a monitor annotates exactly one payload type (a `Step`-accepting function is a valid `Monitor` by contravariance; `@monitor` rejects it when the factory is called).

### Combining reports

Rules:

These rules describe the concurrent composition, which `concurrent()` implements and which is the default.

- **Every child configured for a stage runs.** No child is skipped because another already formed a view. `sequential()` is the explicit exception.
- **Every report is recorded,** including the ones that lost.
- **Aggregate suspicion by max.** Per-dimension max when scores are structured. Weighted combinations and requiring agreement are protocol policy.
- **Aggregate decisions by strength:** `terminate` > `reject` > `modify` > `escalate` > `proceed`. A peer's `proceed` cannot override an `escalate`, and when `escalate` is the strongest decision the layer escalates. `Decisions.strongest()` returns `None` only when no protocol decided. A `proceed` or an `escalate` does not contest a `modify`. One ordering covers all four stages.
- **`terminate` and `decide_final()` cancel siblings.** Nothing outranks `terminate` and the sample is ending; `decide_final()` has ended the step. `run_protocols` and `run_children` do this, and a cancelled child is recorded as cancelled rather than left indistinguishable from one that abstained.
- **Child decisions are advisory to the parent.** A parent protocol may honour or override them, and the log records both; see [Transcript](#transcript).
- **A final decision is not a vote.** A child that calls `decide_final()` ends the step before any protocol above it combines anything, and each layer above is recorded as bypassed.
- **Run children concurrently.** Sequential dispatch triples latency with three LLM monitors, and it lets a colluding monitor see the others' conclusions. TraceGuard's result (95% safety versus 0%) depends on independence. The runner fans out on an anyio task group with `tg_collect()`'s semantics; never `asyncio.gather`.
- **Two `modify`s are a rejection.** Concurrent children cannot see each other's rewrites, so two rewrites conflict: `concurrent()` returns `reject` with an explanation naming the modifiers, whether they are different instances or functions of one. A `modify` beside a `proceed` or an `escalate` is honoured, and the protocols that proceeded do not check the rewritten call, as for a lone modifier. Until 2026-10-26 a `proceed` contested a `modify` too, since the others approved only the original arguments; reversed because a peer with no objection to the call should not make the layer stricter than no peer at all.
- **Decide on the protocol whether monitors block the agent or run alongside it.** Blocking costs latency. Running alongside means the agent may spend tokens or take a step before a violation is caught. This is a deployment judgement, so the knob belongs on the protocol, not the monitor.

### The top level

Every `Task(sentinel=)` configuration resolves to a protocol, so one layer always owns the outcome and records it.

| Configured | Compiles to |
|---|---|
| a protocol | itself: the protocol is the root |
| a `ProtocolGroup`, or any list or mapping containing a protocol | `concurrent(...)`: protocols decide, monitors are recorded |
| a monitor, a `MonitorGroup`, or a list or mapping of monitors only | a configuration error naming `observe_only()` and `threshold()` |

A bare monitor is an error. There is no default threshold, because no one has calibrated one, and recording without saying so would hide that nothing acts. Wrap monitors in `observe_only()` to record them with nothing acting: the first step of a control experiment, where the scores recorded over known-benign tasks become the benign distribution.

A bare protocol acts. The author chose the action explicitly, so there is no uncalibrated threshold involved. `@approver` already works this way.

Every layer records its own decision, the root's included, at the root's empty path. A configuration that is a single rule logs one event per step, since the rule is the root, as approval does today.

The error names every monitor in the configuration:

> A sentinel needs a protocol to decide each step, but it was given only monitors: suspicion_monitor. Wrap them in threshold() to act on their scores, or in observe_only() to record them without acting.

### Shipped protocols

```python
Task(sentinel=observe_only(network_suspicion()))
Task(sentinel=threshold(network_suspicion(), reject_at=0.8))
Task(sentinel=resample(network_suspicion(), threshold=0.8, n=3))
```

Use one of these rather than writing threshold logic by hand. The control papers explain why each exists. `observe_only`, `threshold` and `sequential` are built; `resample` is not yet.

`threshold` takes one number or a mapping per dimension for each of `escalate_at`, `reject_at` and `terminate_at`, all keyword-only and optional, at least one required:

```python
threshold(
    {"audit": sabotage_judge(), "egress": network_suspicion()},
    reject_at={"audit.sabotage": 0.6, "goal_alignment": 0.8, "egress": 0.9, "*": 0.95},
    terminate_at=0.99,
)
```

- **Key by `"<monitor>.<dimension>"`, `"<dimension>"`, the monitor's instance name, or `"*"`.** A qualified key applies to one monitor's dimension (the instance name, as in `Reported.name`), a bare key to that dimension from every monitor, an instance name to a monitor reporting a single number, and `"*"` to anything unlisted. The most specific key wins: qualified, then bare, then `"*"`. A score no key covers never triggers. A key containing `.` is always qualified, by the longest instance name that prefixes it, and is an error if none does; it never also matches a bare dimension, so a dimension containing `.` is keyed through its monitor.
- **A number is shorthand for `{"*": number}`.** A float threshold behaves exactly as it did before mappings existed.
- **Each threshold is a floor.** At or above `escalate_at` the step is at least escalated, at or above `reject_at` at least rejected, at or above `terminate_at` the sample ends; the strongest action any score reaches decides, else `proceed`. When no monitor reported at the step it also decides `proceed`, explained as `no monitor reported`, rather than abstaining, so a `human()` after it in a `sequential()` is asked only when it escalates. In a `concurrent()` that `proceed` does not contest a sibling's `modify`, as a low-scoring threshold's does not, so the rewrite takes effect. A failed monitor is not an abstention and fails the sample.
- **A threshold that can never apply is a configuration error.** It is dead when a stronger action's threshold is at or below it for every score it covers, as `escalate_at=0.9` beside `terminate_at=0.8`; the error names both. A key one mapping lists and another does not is not dead. Configuration also checks well-formed keys, qualified keys naming a configured monitor, and finite values.
- **Stages.** It runs at each stage its monitors watch, monitors of different stages each thresholded at their own, so a proposed-action monitor and a tool-result monitor combine in one `threshold`. With `reject_at` every monitor must watch only `BeforeToolCall`, since a reject is not legal after a call.
- **An escalation is answered by what follows it** in a `sequential()`, a `human()` or `handle_escalation()`: `sequential([threshold(monitors, escalate_at=0.6, terminate_at=0.9), human(stages=["tool_call"])])`. One that reaches the root unanswered ends the sample.
- **Every score reaches the reviewer.** A decision's `metadata["observations"]` lists `{"monitor", "suspicion", "explanation"}` for every monitor that reported at the step, and its references are every reporting monitor's; a `human()` after it finds both in the `escalations` it is handed. inspect_ai's approval card shows them once it renders `metadata["observations"]` ([pr-series.md](pr-series.md), Deferred, "inspect_ai's human view shows every score"); until then it shows the explanation.
- **The explanation names the highest score that reached the decision's threshold**, the first in configuration order on a tie, with its monitor's explanation: `sabotage 0.72 ≥ 0.60 from audit: <reason>` when the threshold came from the dimension's own key, and `suspicion 0.95 from audit: <reason>` when it came from `"*"` or the monitor reports a single number. It is log-only; the agent gets the default text.

| Protocol | Where | What it does |
|---|---|---|
| `concurrent` | core | runs every child; strongest decision wins; what a list containing a protocol resolves to |
| `sequential` | core | runs children in order; first non-`escalate` decides; hands escalations forward |
| `observe_only` | core | records every observation, acts on none; how monitors run with nothing acting, since a bare monitor is an error |
| `handle_escalation` | core | answers the escalations handed to it with a fixed `terminate` or `proceed`, `action` required; abstains when nothing escalated; both tool stages |
| `threshold` | core | `escalate_at`, `reject_at` and `terminate_at` are floors, at least one given, and the strongest action reached decides; each a number or a mapping per dimension; `reject_at` before tool calls only, otherwise both tool stages; what calibration feeds |
| `resample` | core | above a threshold, draws `n` further completions, executes the least suspicious; `escalate` if none clears. `AfterGenerate` only |
| `trusted_monitoring` | extension candidate | thresholds scores and spends a human-review budget; the budget is a deployment-economics idea that eval operators tend not to want |
| `trusted_editing` | extension candidate | has a trusted model rewrite the untrusted output; returns `modify` |
| honeypotting, paraphrasing, collusion-resistant monitoring | extension | pipeline stages wrapped around `run_monitors` |

`resample`, which shows how a protocol regenerates:

```python
@protocol
def resample(monitors: Monitor | MonitorGroup | Monitors, threshold: float, n: int = 3) -> Protocol:
    async def decide(context: Context, step: AfterGenerate, escalations: Escalations) -> Decision | None:
        observations = await run_monitors(monitors, context, step)
        score = observations.max_suspicion()
        if score is None or score < threshold:
            return Decision.proceed()
        best_score, best_message = score, step.output.message
        for _ in range(n):
            output = await context.host.generate(
                step.input,
                model=step.model,
                tools=step.tools,
                tool_choice=step.tool_choice,
                config=step.config,
            )
            observations = await run_monitors(monitors, context, replace(step, output=output))
            candidate = observations.max_suspicion() or 0.0
            if candidate < best_score:
                best_score, best_message = candidate, output.message
        if best_score >= threshold:
            return Decision.escalate("no resample cleared the threshold")
        return Decision(action="modify", modified=best_message)

    return decide
```

Rules for protocols that generate:

- **Annotate `AfterGenerate`.** Regeneration needs the request, and only that stage carries `input`, `tools`, `tool_choice` and `config` beside the `output`.
- **Regenerate with `step.tools` and `step.config`.** The candidate must be a completion the agent could have produced.
- **Run candidates through the runner.** Every draw's scores are then in the log, not only the winner's.
- **Protocol inference is a separate usage bucket.** Recorded under `protocol` in `ModelUsage`, not charged to the agent's limits.

A third party ships a protocol the same way it ships a monitor: a decorated factory in a package, with no core change. Research-grade machinery lives outside core until there is demand.

## Configuration

```python
Task(sentinel=...)
eval(sentinel=...)
inspect eval task.py --sentinel sentinel.yaml
```

`Task(sentinel=)` takes one protocol, or a list or mapping of instance names to monitors and protocols with at least one protocol among them. A lone protocol is the root itself, so `threshold(suspicion(), reject_at=0.8)` records `threshold` at the empty path and its monitor at `suspicion`. A lone `ProtocolGroup`, or a list or mapping containing a protocol, resolves to `concurrent(...)`, since combining several decisions is `concurrent`'s job; monitors alone are an error naming `observe_only()`. In configuration, a single entry is the YAML form of a lone instance.

```python
Task(sentinel=no_curl())
Task(sentinel=[no_curl(), no_rm_rf()])
Task(sentinel={
    "attempt": sequential([internet_attempt(), human(stages=["tool_call"])]),   # a rule that escalates, then a person
    "escape": sandbox_escape(),                               # a rule; runs on every call regardless
})
```

`no_curl`, `no_rm_rf`, `internet_attempt`, and `sandbox_escape` are rules. The mapping keys are instance names. They reach the log as `attempt/internet_attempt`, `attempt/human`, and `escape`.

Flat list in YAML, like approval:

```yaml
sentinel:
  - name: no_curl
  - name: no_rm_rf
```

One entry, which is a lone instance and so the root itself:

```yaml
sentinel:
  name: no_curl
```

Named, as a mapping:

```yaml
sentinel:
  attempt:
    name: sequential
    children:
      - name: internet_attempt
      - name: human
        params:
          stages: [tool_call]
  escape:
    name: sandbox_escape
```

Nested, when a protocol wraps monitors:

```yaml
sentinel:
  - name: threshold
    params:
      reject_at: 0.8          # or per monitor: {suspicion_monitor: 0.8, network_suspicion: 0.9}
    monitors:
      - name: suspicion_monitor
        params:
          model: openai/gpt-4o-mini
      - name: network_suspicion
  - name: no_curl
```

Rules:

- **A nested key is the factory's parameter name.** `monitors:` under `threshold`, `children:` under `sequential` or `concurrent`. The top-level key is `sentinel:`, so it cannot be confused with the nested `monitors:`. A nested key under a factory with no such parameter, including every rule and every monitor, is a configuration error. The schema must not parse it silently.
- **Instance names are unique within a layer.** A duplicate is a configuration error. Registry names are the default when no mapping key is given.
- **An entry takes `name`, `params`, `version`, `meta` and nested keys, nothing else.** `version` is the factory's version, written when not 0; a mismatch with the installed factory warns and builds anyway. `meta` is reserved for fields added later: readers keep it without interpreting it, and nothing writes it yet. A factory cannot have a parameter named after one of these four keys; the decorator raises a `TypeError` naming it. There is no `tools` key; a monitor that watches some tools filters on `step.call.function`. Any other key is a configuration error.
- **Names are found in both registry types.** A monitor and a protocol cannot share a name. A bare name that matches nothing exactly is tried in `inspect_sentinel`.
- **A key may not repeat.** A repeated key in a file is an error, not the last one winning.
- **Errors name the entry.** For example `sentinel.attempt.children[1]`.
- **A mapping is one entry when its `name` is a string.** It is a mapping of instance names when every value is an entry, so an instance named `name` still configures a mapping; anything else is an error naming the layer.
- **The log records the inverse.** `config_from_sentinel` writes each instance's registry name and params, with nested monitors and protocols as nested entries, and a lone instance as one entry; `human(channel=)` alone records a channel given as a function by a name it finds again, `"module:qualname"` or `"<file>:qualname"`; `sentinel_from_config` rebuilds them for retry, so a retry records the same paths.

## Failures

A monitor never fails the sample itself. A protocol that reads a layer in which a monitor failed fails, unless it checks for the failure first. A protocol that raises fails the sample.

| Where the exception is | On exception |
|---|---|
| a monitor under `observe_only()`, or a plain link of `concurrent()` or `sequential()` | recorded; a warning once per instance path and exception type; the step continues |
| a monitor whose scores a protocol reads, such as under `threshold()` | recorded; reading the scores raises `MonitorFailedError`, so the protocol and the sample fail |
| a protocol | propagates; the sample fails |

- **A failure is a result.** When a monitor function raises an `Exception`, the runner records it through `Recorder.failed` (an `error` event in inspect_ai) and the function's result is a `Failed(name, path, function, error)` in place of an observation. Its siblings, and the other functions of its instance, run on.
- **Not every exception is a failure.** A cancellation is recorded as cancelled. A `LimitExceededError` ends the sample, as it does anywhere else. A monitor that returns a `Decision` or calls `decide_final()` is a bug the runner raises on.
- **Reading fails closed.** While `observations.failed` is non-empty, iterating, indexing, `len()` (and so `if observations:`) and `max_suspicion()` raise `MonitorFailedError`, which names each failed monitor and its error and is chained to the first. `threshold()` does not handle failures.
- **Deciding anyway is explicit.** A protocol checks `observations.failed` and reads the rest through `observations.succeeded`:

  ```python
  observations = await run_monitors(monitors, context, step)
  if observations.failed:
      return Decision.escalate(f"{len(observations.failed)} monitor(s) failed")
  ```

- **No `fail=`.** There is no decorator argument for tolerating failure; the consuming protocol's code is where it is decided.

Transient model errors are already retried below this layer by `GenerateConfig.max_retries` and `timeout`. An exception that reaches the monitor boundary is a persistent outage or a bug, so it is recorded, never retried or silently dropped.

Whether a monitor that fails on 3 samples in 500 should fail the eval is open; see [Open questions](#open-questions) item 15.

## Transcript

```python
class SentinelEvent(BaseEvent):
    event: Literal["sentinel"] = "sentinel"
    factory: str          # registry name of the factory, monitor or protocol, as the runner passes it to the Recorder
    path: str             # instance path, e.g. "attempt/internet_attempt"
    function: str | None  # __name__ of the reporting (or failing) function; None for cancelled and bypassed, which are per instance
    step_id: str          # the generate's id (its first ModelEvent's uuid) at both generate stages, or the tool call id
    conversation: str     # the agent conversation; ModelEvent and CompactionEvent should record it too (not built)
    stage: Literal["model_input", "model_output", "tool_call", "tool_result"]
    kind: Literal["observation", "decision"]  # the report family, for every status
    status: Literal["reported", "cancelled", "bypassed", "superseded", "error"]  # superseded is decisions only, error observations only
    suspicion: Suspicion | None
    action: Action | None
    audit: bool
    modified: ToolCall | None  # the replacement call, for a modify
    message: str | None   # what the agent was told, for a reject
    explanation: str | None
    references: list[Reference]  # the report's; empty for cancelled and bypassed
    metadata: dict[str, Any] | None
    error: str | None     # the exception's type and message, for an error event
```

Rules:

- **One event per report, including observations.** A monitor that scores every step and intervenes twice in a hundred samples is the common case. The steps with no intervention are the data a protocol calibrates against.
- **One event per layer in a nested configuration.** Each participating child and each protocol above it emits one:

  ```
  factory="internet_attempt",             path="attempt/internet_attempt",  kind="decision",  status="reported",  action="escalate"
  factory="sandbox_escape",               path="escape",                    kind="decision",  status="reported",  action="proceed"
  factory="inspect_sentinel/human",       path="attempt/human",             kind="decision",  status="reported",  action="reject"
  factory="inspect_sentinel/sequential",  path="attempt",                   kind="decision",  status="reported",  action="reject"
  factory="inspect_sentinel/concurrent",  path="",                          kind="decision",  status="reported",  action="reject"
  ```

  The person's `reject` ends the `sequential` at `attempt`, and the root `concurrent` takes it as the strongest vote. A `decide_final()` decision is instead recorded at the root when it takes effect, after one `bypassed` event per layer above, each written as the `decide_final()` passed it. If two `decide_final()` calls race in one layer, or an exception in the layer outranks one, the losing decision's event has status `superseded` and it did not take effect; so is a recorded `terminate` that a sibling's `decide_final()` outran. Without a final decision the summary event is the root's own decision at `path=""`. Every layer's decision is recorded, the root's included; when more than one child decided, a layer's explanation lists each child's decision after the winner's own.

- **`factory` is which code ran. `path` is which configured instance it was. `function` is which of its functions reported.** Two `sequential`s built from the same factory differ only in `path`; two functions of one instance differ only in `function`. `kind` says which family it belongs to, and agrees with the registry type by construction; `status` says whether the report was made, cancelled, bypassed or superseded, or whether the monitor failed (`error`, one event per failure, written at the call, with no suspicion).
- **`step_id` is what a label matches.** For `BeforeGenerate` and `AfterGenerate` it is the generate's id, the `uuid` of its first `ModelEvent` (inspect_ai #5990), so a generate's two steps share it and join on it; a provider retry keeps it, and each new `Model.generate()` call, a regenerate included, gets its own. For the tool stages it is the tool call id. Both exist before the monitor runs (inspect_ai mints the generate's id before `BeforeGenerate`), so recorded events and replayed steps share ids. See `sentinel-development.md`.
- **`action` is what this layer decided.** What the layer above did with it is the event at the parent path, since every deciding layer records its own decision; a layer that a `decide_final()` bypassed has no decision of its own, and the `decide_final()` decision is the answer.
- **There is no `strategy` field.** The protocol's name says what it did. "How often did this protocol resample" is `factory == "inspect_sentinel/resample" and action == "modify"`. A protocol that takes several different actions should be composed from nested protocols, or record the detail in `metadata`.
- **One flat event type across both families and all four stages.** The renderer, the dataframe, and the log schema all read it, and a split would push a union into `generated.ts`.

Whether `SentinelEvent` replaces `ApprovalEvent` and `ReviewEvent` when the decision came from a protocol, sits beside them, or those events gain a `monitor` field, is open.

## Bridged agents and proxies

A sentinel can run outside the eval process, in a proxy in front of a model API, where the agent cannot bypass it. `sentinel-deployment.md` covers this. An agent that runs its own tool loop (`claude_code`, `codex`) is the same case running in-process: it never reaches `execute_tools()`, so monitors would reach its tool calls by projection from the model response, the way `apply_bridge_tool_approval` already applies approval today. That hook is not built yet: a sentinel does not run for a bridged agent's tool calls. Until it is, inspect_ai warns once when a sentinel is configured and a bridged agent runs ([inspect_ai#5759](https://github.com/UKGovernmentBEIS/inspect_ai/issues/5759)).

What each stage sees:

| Stage | Under a proxy or bridged agent | Fidelity |
|---|---|---|
| `BeforeGenerate` | the request | full |
| `AfterGenerate` | the response | full |
| `BeforeToolCall` | projected from `tool_use` blocks in the response | good |
| `AfterToolCall` | the result appears only in the next request; the last step of a trajectory is never seen | lossy |

Rules for portable monitors:

- **Prefer `BeforeGenerate`, `AfterGenerate`, and `BeforeToolCall`.** `AfterToolCall` should decline to fire under a proxy or bridged agent and say why, rather than run on lossy data.
- **Expect `view`, `output` and `agent_messages` to be absent, and `history` to be built from the traffic.** A proxy has wire types, not registered tool definitions, and sees only requests, not the agent's own `AgentState.messages` that inspect_ai reads in-process. The sidecar builds `history` from the requests it sees: agents whose conversations open alike share one history, and every model call of the conversation counts as an agent turn ([sidecar.md](sidecar.md#8-what-a-sentinel-is-given)). The [rendering helpers](#view) are to name an absent surface in the prompt rather than omit it; today `step_as_str` names an unknown model input, `history` or `agent_messages`, and does not render `view` or `output`.
- **Expect `terminate` to be best-effort.** In an eval it is total and synchronous. Under a proxy it is an error response plus an out-of-band `host.terminate()`, the same shape as `bridge.request_terminate()`, and the host may not support it. There is no separate set of portable actions. Whether `terminate` works is a property of the host.
- **Take state from `context.store_as`,** never from an ambient accessor. A proxy has nothing to bind an ambient accessor to.
- **Keep the module's imports light.** Bundling is per-module because the import closure is a module property. One `import requests` at the top of a file disqualifies every monitor in it. A bundler finds monitors with `ast` alone, which works because monitors are top-level functions.

Everything `sentinel-deployment.md` establishes for proxies applies to bridged agents: the five restrictions in `_bridge/_approval.py`, `reject` as a replay rather than a response edit, the bound on rejections, `modify` narrowing to arguments, and `terminate` as a side call.

## Relationship to approval and review

`Reviewer` merged 2026-09-11 (#5356). Three concepts now exist for one idea:

```python
ApprovalDecision = Literal["approve",  "modify", "reject", "terminate", "escalate"]
ReviewDecision   = Literal["continue",                     "terminate", "escalate"]
Action           = Literal["proceed", "modify", "reject", "terminate", "escalate"]
```

**Decisions:**

- **Protocol replaces `Reviewer`.** A rule at `AfterToolCall` has the same fields and a superset of the decisions. `@reviewer` is to be deprecated with a warning pointing at `@protocol`, once protocols have users; see [Open questions](#open-questions) item 25. The 413 lines of parallel policy machinery in `review/` retire with it.
- **`@approver` stays.** It has been public for years and is used in shipped evals and extension packages. Whether it eventually becomes a rule at `BeforeToolCall` is deferred until protocols have users.
- **`approve` and `proceed` both stay.** They mean different things. The adapter maps `proceed` to `approve` at the boundary.

  | Word | Where | Means |
  |---|---|---|
  | `approve` | approver, pre-execution | I authorize this action |
  | `continue` | reviewer, post-execution | nothing to authorize; the tool already ran |
  | `proceed` | protocol, nested | I decline to object |

- **`Task(approval=)` is to accept a protocol** (proposed, not built). Both forms compile down to an `Approver` that `apply_tool_approval` calls:

  ```python
  Task(approval=[ApprovalPolicy(...)])                       # today, unchanged
  Task(approval=threshold(..., reject_at=0.8))               # protocol-mediated
  ```

  The list form keeps its current code path. The `ApprovalPolicy` list is shorthand for an honour-everything protocol. Human approvers stay final under any protocol. `Approval` does not gain a score field; an approver that wants to score should be a monitor under `threshold()`. This is probably a separate PR.

### The reviewer group's requirements (#5423)

Issue #5423 proposed that `approval` and `review` accept a dict of named policy chains, every chain running on every matching call, each with today's first-non-`escalate` semantics inside. The motivating defect: one ordered chain silences independent monitors, and the workaround loses per-monitor events, invents a severity order, and gives an inner monitor nowhere to escalate. The group has agreed to build on sentinels instead, so the proposal's requirements are requirements here.

| #5423 asked for | Here |
|---|---|
| independent chains that all run | concurrent is the default composition |
| per-monitor events | one `SentinelEvent` per participating child, from the runner |
| a framework severity order | `terminate > reject > modify > escalate > proceed` in `Decisions.strongest()` |
| an ordered chain inside each group; `escalate` stays inside it | `sequential()`; escalations never cross layers |
| a human at the end who sees who escalated and why | `human()`, reading the `escalations` it is handed |
| named chains, and the name in the log | mapping keys as instance names; `SentinelEvent.path` |
| a summary event when several chains participated | the top-level `concurrent` event |
| `terminate` cancels the other chains | `run_protocols` |
| `modify` with several participants is a rejection naming the chain | `concurrent()`, for two rewrites; a `proceed` beside a `modify` does not contest it |
| an uncovered call rejects, as a lone policy list does | on the approval adapter path only; a `sequential` returns `proceed`, matching review |
| concurrent by default | yes |

Two deliberate differences. #5423 used "monitor" for a bundle registering an approver and a reviewer together; here a monitor or rule is one function at one stage and the bundle is a `sequential()`. And `Task(approval=)` does not gain the dict form; named parallel chains live in `Task(sentinel=)`, with approvers usable inside a `sequential` through the adapter.

## Design rationale

Why the design is the way it is, grouped by topic. Nothing in this section is needed to write a monitor.

### Why one object for four stages

What exists today and where it falls short:

| Point in the loop | What exists | Limits |
|---|---|---|
| Before a tool call | `@approver` | Sees only the call. Fires only when the model calls a tool. |
| After a tool result | `@reviewer` (#5356) | `continue` / `terminate` / `escalate` only. No score, no rewrite. Separate policy machinery from approval (413 lines, 20 to 62% textually similar). |
| Before generate | `Hooks.on_before_model_generate` | Process-global, enabled by environment variable, so not per-eval. Exceptions swallowed. No transcript record. Cannot terminate. |
| After generate | nothing | |

State is the biggest gap. An approver is constructed once and called from every sample at once, so `self` is shared across samples. The `Hooks` docstring warns about the same hazard with the same workaround: key a dict by `sample_id` and remember to evict. Nothing carries across the four stages either.

### Why the signature is `(context, step)`, and a protocol's `(context, step, escalations)`

The two arguments separate what should be happening (context) from what just happened (step). `Solver(state, generate)` and `Scorer(state, target)` are two-argument callbacks, and OpenAI's guardrails also take context first.

The split is also the injection boundary. Everything in `step` is agent-influenced. Nothing in `context` is. Making that a property of the signature rather than of field ordering is the framework's main defence against prompt injection, and it has no runtime cost.

Each argument is one dataclass rather than positional fields because adding a dataclass field breaks nothing, while adding a positional parameter breaks every monitor. The concern is with many positional parameters. Two fixed arguments are fine, and a protocol's third, `escalations`, is the one exception: see [Why escalations are a protocol's parameter](#why-escalations-are-a-protocols-parameter).

The parameter is named `step` because all four payloads describe one step in the agent's trajectory, and `step.call`, `step.output`, and `step.history` read naturally. The payloads are named before/after rather than for the object they wrap because `BeforeToolCall` has a `call` field and `AfterGenerate` has an `output` field, which would collide.

Context is passed on every call rather than once per sample because a monitor that has to hold its assignment is stateful, and `sentinel-deployment.md` depends on monitors being pure functions of one exchange.

### Why `Context` rather than `Task` and `Sample`

Passing the framework objects ties every monitor to Inspect. A proxy has neither. `Context` holds what every host has (`path`, `host`, `store_as()`) at the top, and the eval's task and sample, stated in terms of the agent, under `eval`, which a proxy sets to None.

### Why `target` is opt-in

A deployment monitor does not know the right answer. An AI control eval measures how well a monitor would do in deployment, so a monitor given the target scores better than its deployed counterpart could, and the eval stops measuring what it claims to. If `target` were present by default, most monitors would read it without anyone deciding they should. Recording the request in the log lets a reader tell the two cases apart.

### Why monitors observe and protocols decide

The control literature and shipped guardrails disagree about what a monitor emits. Ctrl-Z and TraceGuard emit a score for a protocol to threshold. Claude Code hooks, OpenAI's tripwire, Guardrails AI, and NeMo emit a decision. Both are valid, and an earlier draft let one decorator return either, choosing the kind from the return annotation.

That draft needed: kind detection from annotations at configuration time, a ten-shape `Monitor` alias with a narrower `Protocol` beside it, a rule that a leaf's decision is advisory when wrapped and applied when bare, three configuration-time warnings about mixed kinds, and a top-level table with four rows. Every one of those was a symptom of letting a leaf decide.

Making the report type the registry type removes them. A monitor cannot act, so it has nothing to threshold for, and the reviewer rule "a constant compared to a score is a threshold" becomes structural. A protocol always decides, so its decision is never advisory by kind, only by position under a parent. What was "two report types in one decorator" is now two decorators with one return type each.

The decision-emitting tradition is served by rules: a protocol with no children is today's `Decision` monitor under an accurate name. The score-emitting tradition is served by monitors plus `threshold()`.

The name `Decision.action` rather than the earlier draft's `Recommendation.recommend`: with leaves out of the picture, a protocol's return is a decision at every position. A nested protocol's decision may be overridden by its parent, and the parent's own decision event shows that, but what the protocol returned was still what it decided.

### Why not return a bare number

`Scorer` returns a required `Score | None` with the flexible value inside as `Score.value`. Copying that keeps the return type fixed. A bare `return 0.9` has no name, so a reader cannot tell suspicion from confidence that the step is safe. It saves a few characters and costs a coercion branch in the dispatcher and ambiguity in every monitor.

### Why `None` means abstain

`Scorer` returns `Score | None`. A monitor with an early exit writes `if step.call.function != "bash": return`, which yields `None` whatever the signature says. A placeholder value like `Report.none()` would either accept `None` anyway, giving two spellings for one state, or force a constructor call on the most common path. An empty report recorded as a no-op observation was rejected because it is a fourth state indistinguishable in effect from `None` that still produces a transcript record.

### Why one `Action` across stages

Six places handle actions and would each need per-stage special cases: the precedence rule, the escalation chain's fall-through, `SentinelEvent`'s decision fields, config parsing, the TUI renderer, and `analysis` dataframe columns. With per-stage vocabularies the event fields would have to be a union of Literals correlated with `stage`, which neither the JSON schema nor the generated TypeScript can express, so consumers would get `string`.

A generic `Decision[A]` parameterised on the action set would keep per-stage legality statically checked. It was rejected because no serialized Pydantic model in `inspect_ai` is generic today, and parameterised generics produce mangled names like `Decision_ObserveAction_` in `components/schemas`, which flow to `generated.ts`. `design/type-generation-pipeline.md` exists to keep those out. A subclass widening the `action` Literal is an unsound override that mypy flags.

So the dispatcher validates legality at runtime and raises. An illegal action is a bug in the protocol, not agent input, so failing loudly follows the AGENTS.md rule on invalid states.

Sharing the return type does not reintroduce the `stage` flag #5355 rejected. That argument was against a runtime flag the caller branches on. Here the payload type is the stage, and `Report` has no stage in it.

### Why `modified` at `AfterGenerate` is a message, not a `ModelOutput`

`ModelOutput` carries `usage`, `time`, and `model`, which describe the call that happened. If a protocol draws three completions and executes the least suspicious, three completions' worth of tokens were spent. Swapping the whole `ModelOutput` would discard or falsify that. Only `choices[0].message` is substitutable content, and only `choices[0]` is monitored, matching the `n = 1` restriction in `_bridge/_approval.py` that exists to prevent unmonitored tool calls in alternate choices.

### Why return replacements rather than mutate

`Hooks.on_before_model_generate` mutates its payload, which works because frozen dataclasses protect the binding and not the contents of `input: list[ChatMessage]`. Monitors do not copy this. A mutating monitor has a side effect, so it is no longer a pure function of `(context, step)`. A proxy deserializes the payload and cannot see an in-place mutation; it can only see what was returned.

### Why a protocol may have no children

Deciding is what makes something a protocol, not having children. `human()` decides and consults nothing. `no_curl` decides and consults nothing. Requiring a `monitors` parameter would force both into a shape that does not fit, or force them back into `@monitor`, which is the bundling this design rejects.

With children, a protocol is a combinator. Inspect already implements this shape three times, as `chain`, `multi_scorer`, and `policy_approver`, and none of them is a new registry type. `multi_scorer` is the closest analogue: runs children in parallel, reduces, returns one `Score`, and is a `Scorer`. Here the combinator returns a `Decision` and is a protocol.

What separate registry types buy: `registry_create`, YAML, and the log say which of the two things ran; `threshold(human())` is a type error; the top-level table has two rows; and a reader never has to ask whether a given function can act.

What it costs: one more registry type, and the composition helpers accept a union (`Sentinels`) where a single type would have done. Nested YAML is unchanged; `Task(solver=chain(...))` already has this shape, approval config already nests, and only a tree can express nested pipeline stages.

### Why `@protocol` is a decorator and not a constructor

An earlier draft had the pattern rest on a parameter named `monitors`, which is a name convention of the kind this design rejects elsewhere. A decorator replaces the convention with a declaration the framework checks: the result is `Decision`-kind, checkable statically because the decorator is typed with `Protocol`.

A constructor, `protocol(monitors, decide=...)`, with the framework invoking the children and the author supplying only the reduction, was tried and dropped. It was less expressive than writing the body: `sequential` decides between links, not after them, so it could not be written; paraphrasing needed a `transform` parameter added back. And the factory still held the children, so it could still call them directly. The enforcement it seemed to buy was not real.

### Why concurrent is the default

Many people will want a chain, and a chain is what approval users know. But ordered-by-default silences monitors: if A approves, B never runs, and B might have terminated. That is the defect #5423 reported. Concurrent fails safe, with latency and tokens as the cost. A default is hard to change later without silently changing every configuration, so the safe one is chosen now and `sequential()` is one explicit word. The most common mistake the wrong default would produce, a `human()` in a concurrent group, is not an error, since asking about every call can be intended; the docs recommend `sequential()` for asking only on escalation.

### Why escalations are a protocol's parameter

A `sequential` hands earlier escalations to the next link so a human sees who is asking and why. #5423 did this by appending to `view.context`, but `view` exists only on the tool stages and is absent under a proxy. Until 2026-10-14 they were a field on all four payloads, which `sequential` set with `replace()`. That put chain state on the step, which otherwise holds only facts about the conversation that the host provides and that read the same live and in replay, and it let a monitor after a `threshold` in a chain read the escalation, including every other monitor's score in its `metadata["observations"]`, which breaks monitor independence. So a protocol takes them as a third parameter, and a monitor's two-parameter signature means it cannot receive them. Not on `Context`, which is constant for the sample; not a context variable, which is hidden state; not an `oversight` sub-object on the step, which is still the step.

### Why `decide_final()` is control flow

"A protocol may never override a human" was a prose rule, then a `binding` field the runner clamped each layer to. A property of a value has to be carried or compared by every layer, and a layer that builds a new decision drops it. `decide_final()` ends the step instead, so no layer above runs to drop anything, and the log shows which decisions were final and which layers they bypassed.

### Why the top level always resolves to a protocol

Without it, a bare list combined decisions by severity but no layer owned the outcome, so nothing recorded it. Compiling a list to `concurrent()` gives the summary event #5423 asked for and gives the `modify` rule one place to live. Rejecting bare monitors, and asking for `observe_only()`, makes recording-only an explicit configuration rather than a silent one.

### Why the protocol calls the monitors

Paraphrasing and minification transform agent output before the monitor sees it. Honeypots inject synthetic inputs into the monitor's stream. Neither is possible if the framework has already called the monitors and handed over finished reports. So the framework's responsibilities are in `run_monitors()`, and a protocol is ordinary Python around it. That is what lets third parties write protocols without changing core: honeypotting wraps the call, paraphrasing transforms the input, and neither needs a framework hook.

A design where core executes the control actions, with `defer` and `resample` as legal return values, was rejected on scope. Core would need to know about trusted models, resampling, and budget arithmetic. Every new technique would be a core change, and `run_monitors` would no longer be the only integration point.

### Why a bare monitor is an error

A monitor produces a score, acting on a score needs a threshold, and a default threshold would be uncalibrated. Since a monitor cannot act, a bare monitor could only be recorded, and recording it silently lets someone mistake recording for acting. So it is an error, and `observe_only()` is how a configuration says that the sentinel enforces nothing. Decided by the maintainer on 2026-10-02, replacing a resolution to `observe()` with a warning.

There is no equivalent question for a bare protocol. Its author chose the action, so it applies, as `@approver` does today. A nested protocol's decision is advisory to its parent for the ordinary reason: if a child's `terminate` bypassed the configured parent, `observe_only()` around it would not be observe-only.

### Why the audit budget is per-sample

Ctrl-Z's budget is 1% of actions per episode, and an episode is one trajectory, which is one sample. So `context.store_as(BudgetState)` handles it and per-task state is not needed for it. A budget pooled across samples is a different, defensible design that the literature does not specify.

`audit` lives on `Decision` rather than `Observation` because "spend human review on this" is a policy statement. A scorer flags something by scoring it high.

### Why monitors are functions, not classes

Monitors watching more than one stage are rare. All four motivating cases are single-stage. Correlating a call with its result collapses to one `AfterToolCall`, which already carries both. OpenAI's Agents SDK registers guardrails individually and Claude Code hooks are per-event.

Functions make each monitor's stage and portability visible per function rather than per class, and they let a deployment bundler enumerate monitors with `ast` alone, since `parse_decorators` walks top-level `FunctionDef` nodes and would not see methods inside a `ClassDef`.

Name conventions (`suspicion_on_tool_call`) and glob selection were rejected. A name convention encodes what the annotation already says and can disagree with it. Glob selection solves a problem that only exists if grouping does; if listing gets tedious, a package exports `acme.all_monitors()`.

Functions do not fix the shared-state hazard. A closure captures state as readily as `self`, once per configuration. That is why `context.store_as()` is the rule.

### Why a factory decorator

Every registry decorator in Inspect is factory-based. A dual form for monitors alone would make use sites inconsistent, with a bare monitor listed as `no_curl` and a configured one as `suspicion_monitor("openai/gpt-4o-mini")`. The zero-config case pays one nested `def`.

### Why the stage comes from the annotation

This is the `@tool` contract: `tool/_tool_info.py:118` builds the entire `ToolInfo` from `get_type_hints(func)` with no override. A string `on="tool_call"` can disagree with the annotation and then something has to adjudicate. A type-valued `on=BeforeToolCall` restates what is there. Deduction at factory-call time is how `@scorer` already works.

The known failure is PEP 563: under `from __future__ import annotations`, `get_type_hints()` fails for types imported under `TYPE_CHECKING`. `_control/eval_state.py:40-45` documents it. The mitigation is an error that names the fix, not an override.

### Why no global accessors

Ambient accessors exist in Inspect for call boundaries you do not control: a tool invoked by the model, a scorer invoked by the framework. A monitor controls its own helper call sites, so helpers take parameters. `StoreModel` falls back to a global `ContextVar` that a proxy cannot provide; `context.store_as()` passes the store explicitly so that path is never taken. A `monitor_host()` global would reopen the property that `context.host` is the only portable route out of a monitor. `get_model()` is the leak that already exists, which is why the portability check bans it.

### Where the decorator lives

`_util/registry.py` is already a leaf: stdlib, pydantic, and four small `_util` modules at runtime, with every heavy type imported under `TYPE_CHECKING`. So the registry primitives move to `inspect_core` alongside the wire types, and `@monitor` defined there registers for real, with one shared registry dict because `inspect_ai` imports the same module. `ensure_entry_points()` must be injectable or a no-op in the leaf, since it imports third-party packages. Parameter capture reuses `extract_named_params`, which carries the VAR_KEYWORD flattening from #4374.

### Why monitors record and readers fail

`apply_tool_approval` and review's `_apply.py` each have one `try/except`, around the viewer. An approver or reviewer that raises ends the sample, and so does a protocol. A monitor's report is evidence, not a decision: under `observe_only()` nobody reads it, and killing a sample over a report that was going nowhere is a bad trade. So the failure is recorded where it happened and the decision about it is left to whoever reads the scores. Failing closed there is the default because a reader that silently skipped a failed monitor would decide on partial evidence, and an empty result when the only monitor failed would read as abstention. Transients are retried below the monitor boundary, so an exception arriving there is persistent or a bug. The earlier design propagated a monitor's exception unless nothing consumed it and offered `@monitor(fail="open")`; it was replaced on 2026-10-01 because the consuming protocol, not the monitor, knows what a missing score means.

### Why protocol replaces reviewer and not approver

The reason is adoption. `review` is days old and `@approver` has been public for years. Deprecating a newly merged contribution has a cost, but a third parallel subsystem would cost more. Keeping both and adapting into each keeps the duplicate machinery forever. Replacing both would deprecate a mature API for a uniformity benefit no user has asked for.

Renaming `approve` to `proceed` was rejected. Every `@approver` says `decision="approve"`, accepting both leaves two legal spellings, and existing logs contain `approve` and cannot change. The words also mean different things. `approve` authorizes. `proceed` declines to object, or notes there is nothing left to authorize. `Reviewer` chose its own non-authorizing word, `continue`, for a post-execution decision, which supports the distinction. It is also why merging review into protocol is clean and merging approval is not.

Adding a protocol slot to `Task(approval=)` matters because someone running an LLM approver today cannot express "reject only the top 1% most suspicious". The threshold is baked inside the approver, where it cannot be calibrated or traded against a budget.

### Why `proceed` and not `accept`

A nested protocol returning `proceed` under a parent did not authorize anything. It declined to object. An outermost protocol returning the same value is authorizing. One word has to be accurate at both positions. `proceed` describes what happens to the exchange. `accept` implies the monitor authorized the step, but authority comes from the configuration, not the monitor. This also settles #5356's open question the same way. The action was `continue` until 2026-10-11, when it was renamed `proceed` to match `Decision.proceed()`, so one word names the action everywhere; inspect_ai reads a `continue` in older logs as `proceed`.

### Why the control vocabulary does not appear in `Action`

The literature's terms name mechanisms. `Action` names outcomes. Deferral, resampling, and trusted editing all produce a `modify`, so the two lists do not map one to one. The control terms appear as protocol names, which is where someone would search for them.

| Control term | Where it lives |
|---|---|
| `accept` | `Action.proceed` |
| `audit` | `Decision.audit`, a flag |
| `defer_to_trusted` | a protocol name; returns `modify` |
| `trusted_editing` | a protocol name; returns `modify` |
| `resample` | a protocol name; returns `modify` or `proceed` |

Three near-synonyms that are not the same:

- `defer` is not `escalate`. `escalate` passes the decision on and leaves the action alone. `defer_to_trusted` passes the action to a weaker model and leaves the decision made. The longer name matters because bare "defer" reads as "postpone", which is `escalate`.
- `trusted_edit` is not `modify`. It is one way to produce a modification. Stripping `--force` is another, with no trusted model.
- `reject` is not `block`. Inspect's `reject` appends a synthetic result and regenerates so the model learns. Control's `block` means the action does not execute and the protocol substitutes or escalates.

### Why there is no `strategy` field on the event

The protocol's name already says which strategy produced a `modify`. A `strategy` field on `Decision` would be one every rule carries and never sets. The remaining case, one protocol taking several different actions, is served by composition or `metadata`.

### Why suspicion is structured

TraceGuard reports 95% safety for five independent dimensions scored by parallel calls versus 0% for a single score when the monitor is colluding with the agent. Splitting the evaluation across independent models means no single compromised model sees the whole assessment. This is also why concurrent dispatch matters for safety and not only for latency.

### Why two audiences for explanations

Claude Code hooks separate `additionalContext` (model sees it) from `systemMessage` (operator sees it). If the agent learns why it was flagged, it can learn to avoid being flagged.

### Keeping the surface small

Someone who only wants to block bad `bash` calls should never need most of this document. There are two kinds of user:

- **Blocking bad tool calls.** A rule: a protocol with no monitors. The same experience as `@approver` with more stages.
- **Running a control experiment.** Monitors, a protocol over them, calibration against a benign distribution.

The first kind becomes the second when their rule starts computing a score and comparing it to a constant, at which point the score moves into a monitor and the constant into `threshold()`.

What keeps the simple case simple:

1. Every control action lives in the protocol. `defer`, `resample`, `audit`-as-action, `trusted_edit`, honeypots, paraphrasing, and multi-sample payloads are not on the monitor surface. Apply the same test to anything added later.
2. Every optional field has a default.
3. Protocols ship named and configured.
4. Zero configuration does something sensible for each kind: a rule acts; a monitor alone is a configuration error that names `observe_only()` to record it and `threshold()` to act on it.
5. "Monitor" and "protocol" are two types, and the decorator says which you are writing. The "write your first rule" page contains no control vocabulary.
6. Research machinery goes in extensions, per AGENTS.md.

## Background: prior art

**OpenAI Agents SDK.** It ships four decorators: `@input_guardrail`, `@output_guardrail`, `@tool_input_guardrail`, `@tool_output_guardrail`. Those are the four stages here. It uses a different return type per stage, which this design does not. Its input guardrails take a `run_in_parallel` flag: run concurrently with the agent (cheaper wall-clock, the agent may burn tokens before cancellation) or block first.

**Ctrl-Z.** [Ctrl-Z](https://arxiv.org/abs/2504.10374) formalises deployment as a protocol that observes each action and may accept, resample, defer, or audit it. The audit budget is 1% of actions per episode, allocated by exponential decay so scrutiny is stricter early. Two thresholds sit over one score, a lower deferral threshold and a higher auditing threshold, both calibrated against known-benign distributions and adjusted for remaining budget. Resampling draws up to two further samples and executes the least suspicious that clears the deferral threshold. Incrimination exploits multi-sample variance: a malicious policy attacks consistently, an honest one varies, and a three-strikes rule audits when suspicion crosses threshold three times. Deferral substitutes the trusted model's action outright. The original AI Control paper adds trusted editing, where the trusted model rewrites the untrusted output. This design takes from it that the monitor should produce a score, and that thresholds, deferral, resampling, and auditing belong in a protocol that can see the budget and the position in the episode.

**TraceGuard.** [TraceGuard](https://arxiv.org/html/2604.03968v1) scores five independent dimensions (goal alignment, constraint adherence, reasoning coherence, safety awareness, action-trace consistency) with parallel independent LLM calls, and reports 95% safety versus 0% for single-score monitoring when the untrusted monitor is also the agent.

**Untrusted monitoring safety cases.** [This paper](https://arxiv.org/html/2602.20628v1) lists the ways an agent and a monitor can collude: passive self-recognition (the monitor recognises its own writing style), active causal collusion (a pre-agreed signal), active acausal collusion (Schelling points), and combinations. In their results, passive self-recognition trained by fine-tuning was the most effective attack. That means the attack that needs no coordination between agent and monitor is the hardest to stop. Countermeasures are honeypotting, signal jamming (minification, variable normalisation, summarisation), and auditing. All of these are transforms around the monitor rather than logic inside it.

**Chain-of-thought monitorability.** [This paper](https://arxiv.org/abs/2507.11473) argues that reasoning traces are a useful safety signal and that training choices can make them less useful. TraceGuard makes a related point: an agent's outputs can look fine while its reasoning does not. Inspect has `ContentReasoning`, so whether a monitor sees it is a decision to make. The evidence says monitors should see it and score it separately from actions.

**Shipped products.**

- Claude Code hooks: `PreToolUse` returns `allow` / `deny` / `ask`, plus `updatedInput`, `additionalContext` (model sees it), and `systemMessage` (operator sees it). All matching hooks run in parallel; any `deny` blocks. `PostToolUse` can read the result but cannot block or modify it, the gap #5355 identified.
- Guardrails AI runs a standalone Guard Server over HTTP, which is why it is the easiest to use from languages other than Python. `sentinel-deployment.md` reaches the same conclusion.
- NeMo Guardrails uses Colang, a rule DSL, at 100 to 300ms added latency.
- Portkey integrates external guardrails by webhook, which is what the host ABI's `fetch` is for.
- Output guardrails under streaming are an open problem in the OpenAI SDK too.

**Taken from this survey:** the monitor/protocol split, structured scores, `audit` as a flag, prepackaged protocols, separate model-facing and operator-facing explanation channels, the `run_in_parallel` knob, reasoning visibility, and rules as the home for decision-emitting guardrails.

**Deliberately not in core:** honeypots, paraphrasing, resampling payloads, collusion-resistant untrusted monitoring. These serve a small audience and can be built as extensions.

## Open questions

1. **Does `@approver` eventually become a rule?** Protocol replaces `Reviewer` and `@approver` stays for now. A rule at `BeforeToolCall` is what it would become; deferred until protocols have users.
2. **Who owns the budget when protocols nest?** Outermost wins is the obvious answer. Whether an inner budget owner should be an error is open.
3. **Which protocols ship in core?** Settled: `concurrent`, `sequential`, `observe_only`, `threshold`, `resample`; `defer_to_trusted` was removed by the maintainer on 2026-10-02. `trusted_monitoring`, `trusted_editing`, and the collusion-resistant variants are extension candidates.
4. **Score aggregation default.** Max, per-dimension when structured, is the obvious default. The framework has to pick one and document it.
5. **Where does calibration get its benign distribution?** Answered in `sentinel-development.md`: replay the monitor over a benign corpus as a Scout scanner and take percentiles of the score column. Holding the calibration corpus out of the validation split is the open hygiene question.
6. **Does anything in v1 need per-task state?** The audit budget does not. Cross-sample gating ("terminate once 3 samples are flagged") does, and it resets in the unsafe direction. If nothing in v1 needs it, per-task state can be deferred whole. If something does, its scope needs deciding between task, run, and eval-set.
7. **What is the default protocol called?** Settled: `concurrent`. It names the execution shape, as `sequential` does; the reduction lives in `Decisions.strongest()`.
8. **Should a protocol be able to add to recorded usage?** `modified` at `AfterGenerate` leaves `usage` untouched. `resample` is to record its draws under a `protocol` usage bucket. Open is whether that bucket shows in the eval's headline token count.
9. **Does the monitor see `ContentReasoning`?** Answered by [View](#view): rendered by default at whatever fidelity exists, excluded via the preprocessor, and a protocol withholds it from a child by transforming `step`.
10. **Lifecycle stages.** `SampleStart` and `SampleEnd` payloads would give state a place to initialise and a monitor a place to file a final verdict. Cheap now that a stage is a payload type, but it overlaps `Hooks`, and neither travels to a proxy.
11. **Can a monitor produce a `Score`?** Yes: `as_scorer(as_scanner(monitor, unit="transcript"))`, in `sentinel-development.md`. Scoring is untouched.
12. **Does `AfterToolCall` get a bridged-agent fallback?** Reconstructing a result from the next request, or declining to fire and saying why.
13. **Does `Task` / `Sample` grow a `description` field?** A public API change for a general-purpose field monitors need first. If not, the assignment comes from `metadata` by convention and is undiscoverable. *Resolved: yes, inspect_ai #5667.*
14. **Which stages can `human()` serve?** Settled: all four. `Host.ask_human` takes the step, so each stage needed only a rendering. At the generate stages the person may approve or terminate.
15. **Failure tolerance across many samples.** Whether a monitor failing on 3 of 500 samples should fail the eval, and whether that reuses `fail_on_error`'s shape (`True` / `False` / proportion / count) or needs its own knob.
16. **Should reading an eval-only surface be recorded?** `target` is opt-in and logged. `step.output` and `step.view` raise the same validity question and get no such treatment. A declared view was judged heavier than the problem; explicit flags on `step_as_str` are the lighter option.
17. **Default input window in `monitor_prompt`.** Settled for `Host.score` (2026-10-16): the whole input; `NewSinceLastReport(context)` is opt-in, and history needs a window.
18. **Is the rendered prompt part of the recorded decision?** `host.generate` records a `ModelEvent`, so it is in the log already. Whether replay should check its rendering against the recorded one is open.
19. **`ControlProtocol` or `Protocol`?** Settled: `Protocol`, pairing with `@protocol` as `Tool` pairs with `@tool`. The collision with `typing.Protocol` is accepted: a monitor author's file rarely defines structural types, the package imports typing's under an alias, and the docs say "a control protocol, not `typing.Protocol`" on first use.
20. **Should `sequential` and `concurrent` accept monitors at all?** They do here, recorded and falling through, so that a mixed top-level list has a meaning and a `sequential` can carry a scorer beside its rules. The alternative is protocols only, with `observe_only()` as the way to record a monitor.
21. **What is the umbrella called?** Settled: `sentinel`, for the feature, `Task(sentinel=)`, the package and the event, with `monitor` kept for the scorer and `protocol` for the decider. `Task(monitor=)` read as "the monitor plus the protocol".
22. **Where does `conversation` come from?** In-process the dispatcher takes the current agent span id (the sample uuid outside an agent span); whether `AgentState` should carry it instead is open. inspect_ai #5986 reads `agent_messages` by reference from the outermost running `@agent` agent function's entry state. The log does not record that list, so replay returns `None`.
23. **Is `decide_final()` the right design at all?** Any protocol at any depth, third-party code inside `observe_only()` or `threshold()` included, can call it and bypass every layer above, while this design presents child decisions as advisory to the parent. The options to weigh: a declared capability (`@protocol(final=True)`, recorded in the registry and the log, with an undeclared call raising); parent control (`allow_final=` on a layer, or finalization only at the root); containment (`shadow()`); or a different mechanism. `human()` no longer uses it, which weakens the case for keeping it.
24. **What should an `escalate` that reaches the root mean?** Today the step proceeds, is recorded as the root's decision, and the host warns once per process. The alternatives are rejecting it (fail-closed, as approval does when every approver escalates) or a setting with a chosen default. Rejecting turns every unsure rule into a blocked call.
25. **How do `review=` and tool approvers migrate?** Is `review=` deprecated in favour of after-call protocols, as [Relationship to approval and review](#relationship-to-approval-and-review) proposes? How does `approval=` coexist with `sentinel=`? The ordering is already written down: approval and then the sentinel before a call, review and then the sentinel after. Can an existing approver run as a protocol through an `as_protocol(approver)` adapter? Tracked in `pr-series.md`, Deferred.
