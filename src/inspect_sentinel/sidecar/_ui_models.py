import json
from pathlib import Path
from typing import Any, Literal, get_args

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, JsonValue
from pydantic.json_schema import models_json_schema


class StatusResponse(BaseModel):
    """What the UI's header shows of the server."""

    model_config = ConfigDict(
        extra="forbid", json_schema_serialization_defaults_required=True
    )

    serving: bool
    started: AwareDatetime
    host: str
    listen: str
    notice: str | None = None


class InFlightResponse(BaseModel):
    """The agent model calls in flight now, as the Overview page's in-flight strip counts them: counts only, naming no call, run or eval."""

    model_config = ConfigDict(
        extra="forbid", json_schema_serialization_defaults_required=True
    )

    judging: int
    """Calls being judged, counted as `max_agent_calls` counts them: a call whose request or reply is being judged takes one place, shared by up to three tries of it at once. A call waiting for a person isn't counted. Replies are always judged, so this can pass `max_agent_calls` for a while."""

    running: int
    """Tries sent to the provider whose reply hasn't finished coming back, a streamed reply until its stream ends. Each try counts: a call its client sent three times counts three times here, though it takes one place in `judging`."""

    human_review: int
    """Calls whose judging waits for a person's answer."""

    awaiting_turn: int
    """Tries that wait to be judged until another call of the same sample or session has been: a run's calls are judged one at a time. Each try counts, as in `running`, and none takes a place in `judging` while it waits."""

    max_agent_calls: int
    """How many calls are judged at once, which `judging` is measured against. Always a number, at least 1: the limit can't be turned off."""


Window = Literal["15m", "1h", "6h", "24h"]
"""A span of time the Calls chart can show, ending now."""

DEFAULT_WINDOW: Window = "1h"
"""The window the calls route answers for when it isn't given one."""


class CallsBucket(BaseModel):
    """The calls that ended in one bucket of time."""

    model_config = ConfigDict(
        extra="forbid", json_schema_serialization_defaults_required=True
    )

    start: AwareDatetime
    """When the bucket starts, in UTC. It ends where the next starts, or, for the last, `bucket_seconds` after it starts."""

    calls: int
    """Calls that ended in the bucket, however they ended."""

    terminate: int
    """Calls that ended with the outcome `terminate`."""

    reject: int
    """Calls in which the sentinel rejected something: those that ended with the outcome `reject`, and those that went on with a step of theirs rejected, as one tool call of a reply. A call that ended `terminate`, or was not judged for an error, is counted there and not here."""

    errors: int
    """Calls that failed: not judged with the reason `unreadable`, `unregistered`, `error`, `judging_timeout`, `busy` or `other`. The server refused each, or failed while handling it."""

    judged: int
    """Calls whose judging time is counted: those that ended decided, with at least one step of them judged. The percentiles are of these calls alone."""

    judging_p50: float | None
    """The median judging time of the bucket's judged calls, in seconds, read from bins of time and so within a factor of 10 ** 0.1, about 1.259, of the exact value. None where the bucket has no judged call."""

    judging_p95: float | None
    """The 95th percentile judging time of the bucket's judged calls, in seconds, as `judging_p50` is read. None where the bucket has no judged call."""


NotJudgedReason = Literal[
    "unreadable",
    "unregistered",
    "judging_timeout",
    "client_timeout",
    "error",
    "provider_error",
    "cut_off",
    "replaced_attempt",
    "cancelled",
    "result_under_review",
    "expired",
    "busy",
    "completed",
    "terminated",
    "other",
]
"""Why a call was not judged, in the server's own words for it, or `other`."""

UnreadableCode = Literal[
    "body_not_json",
    "nested_too_deep",
    "no_reader",
    "malformed",
    "unparseable",
    "content_kind",
    "system_content_kind",
    "unread_field",
    "would_misread",
    "duplicate_field",
    "unsupported_feature",
    "tool_unreadable",
    "provider_kept_content",
    "multiple_choices",
    "call_arguments",
    "inspect_header",
    "history_mismatch",
    "unknown_request",
    "mode_mismatch",
    "provider_stream_error",
    "stream_malformed",
    "stream_incomplete",
    "edit_failed",
    "reply_too_large",
]
"""Why a request or a reply couldn't be read, as one of the server's codes for it."""


class NotJudgedCount(BaseModel):
    """How many calls were not judged for one reason. It holds the server's own words and a count, and nothing of any call."""

    model_config = ConfigDict(
        extra="forbid", json_schema_serialization_defaults_required=True
    )

    reason: NotJudgedReason
    """Why the calls were not judged."""

    unreadable_code: UnreadableCode | None
    """For calls whose reason is `unreadable`, the code that says why they couldn't be read, each code being counted apart. None for any other reason."""

    count: int
    """How many calls."""

    failure: bool
    """Whether the reason is a failure: the server refused the calls, or failed while handling them. Where it isn't, the calls ended for a cause outside the server."""


class CallsResponse(BaseModel):
    """The agent model calls that ended in each bucket of a window ending now, as the Overview page's Calls chart draws them: counts only, naming no call, run or eval. A call is counted once, in the bucket it ended in."""

    model_config = ConfigDict(
        extra="forbid", json_schema_serialization_defaults_required=True
    )

    window: Window
    """The window the buckets cover."""

    bucket_seconds: int
    """How long each bucket is, in seconds: 15 for `15m`, 60 for `1h`, 300 for `6h` and 900 for `24h`."""

    since: AwareDatetime
    """When the server began counting, as it started its UI. Nothing before it is known, so a bucket that ends before it holds zeros that mean nothing, and the bucket it falls in is counted only from it."""

    calls: int
    """Calls in the whole window: the sum of the buckets'."""

    terminate: int
    """Calls in the whole window that ended with the outcome `terminate`."""

    reject: int
    """Calls in the whole window in which the sentinel rejected something, as each bucket counts them."""

    errors: int
    """Calls in the whole window that failed, as each bucket counts them."""

    judged: int
    """Calls in the whole window whose judging time is counted: the sum of the buckets'."""

    judging_p50: float | None
    """The median judging time of the whole window's judged calls, in seconds: read from the buckets' bins of time added up, not from their percentiles. None where the window has no judged call."""

    judging_p95: float | None
    """The 95th percentile judging time of the whole window's judged calls, in seconds, as `judging_p50` is read. None where the window has no judged call."""

    buckets: list[CallsBucket]
    """The buckets, oldest first and none missing, the last being the one now falls in, counted so far."""

    not_judged: list[NotJudgedCount] = Field(default_factory=list[NotJudgedCount])
    """How many calls in the whole window were not judged, for each reason one was: the failures first, and then the most first. Empty where every call was decided."""


class ErrorResponse(BaseModel):
    """Why a request to the API was refused."""

    model_config = ConfigDict(
        extra="forbid", json_schema_serialization_defaults_required=True
    )

    error: str


SettingValue = bool | int | float | str | list[str] | None
"""A setting's value as the UI is sent it: a file as its path, and a time with no limit as None."""

SettingSource = Literal["file", "command line", "default"]
"""Where a setting's value came from: the configuration file's `server` stanza, the command line, or the option's own default."""


class SettingInfo(BaseModel):
    """One setting of the server, as the Configuration page lists it."""

    model_config = ConfigDict(
        extra="forbid", json_schema_serialization_defaults_required=True
    )

    key: str
    """Its name in the configuration file's `server` stanza, such as `judging_timeout` or `tls.cert`; `sentinel` and `tasks` are the file's own keys."""

    value: SettingValue
    """The value in force, or None where it is unset or has no limit."""

    unlimited: bool
    """Whether the value in force is no limit, such as a timeout of `inf`, which `value` gives as None."""

    source: SettingSource | None
    """Where the value came from, or None where that isn't known, as for a server started from Python."""

    default: SettingValue
    """The option's own default, or None where it has none, has no limit, or isn't known."""

    default_unlimited: bool
    """Whether the default is no limit, as `review_timeout`'s is, which `default` gives as None. False where the default isn't known."""


class SettingGroup(BaseModel):
    """Settings the Configuration page shows together, under a heading."""

    model_config = ConfigDict(
        extra="forbid", json_schema_serialization_defaults_required=True
    )

    name: str
    settings: list[SettingInfo]


class VersionsInfo(BaseModel):
    """The versions the server runs, as the record log's `start` entry writes them."""

    model_config = ConfigDict(
        extra="forbid", json_schema_serialization_defaults_required=True
    )

    inspect_sentinel: str
    inspect_ai: str
    python: str


class ProcessInfo(BaseModel):
    """The server's process, as the Configuration page's Process card shows it."""

    model_config = ConfigDict(
        extra="forbid", json_schema_serialization_defaults_required=True
    )

    started: AwareDatetime
    """When the server started, as `/api/status` gives it."""

    host: str
    """The machine's host name, as `/api/status` gives it."""

    versions: VersionsInfo

    record_log_id: str | None
    """The id every entry of the record log names, or None without a record log."""

    command_line: list[str] | None
    """The command as click names it, such as `sentinel serve`, then each argument as given, with the value of an option that can hold free-form settings as `…`; None for a server started from Python."""


StageName = Literal["model_input", "model_output", "tool_call", "tool_result"]
"""A stage of an agent's step that a monitor or protocol may watch."""


class SentinelNodeInfo(BaseModel):
    """A monitor or protocol of the running sentinel, as the record log's `start` entry records it."""

    model_config = ConfigDict(
        extra="forbid", json_schema_serialization_defaults_required=True
    )

    name: str
    """Its instance name: its key in a mapping, otherwise its registry name without the package."""

    registry_name: str
    """Its registry name, as the `start` entry writes it: an `inspect_sentinel` one without the package."""

    path: str | None
    """What the server calls it, and no other node of the tree: for a protocol, exactly what `decided_by` holds where it decided a step, and for a monitor, the `path` of its rows and of its scores on a step. It is its name under the names of those above it, joined by `/`, with the one protocol a sentinel is given as left out of the names under it and called by its own name. None where the server calls it nothing: the server couldn't match it to what it runs, the name is longer than 200 characters, or another node would be called the same."""

    kind: Literal["monitor", "protocol"] | None
    """Whether it is a monitor or a protocol, or None where that isn't known."""

    stages: list[StageName] | None
    """The stages it, or anything nested in it, watches, or None where they aren't known."""

    version: int | None
    """Its factory's version, or None where that is 0."""

    params: dict[str, JsonValue]
    """Its params as the `start` entry writes them, but for those holding nested monitors or protocols."""

    children: list["SentinelChildrenInfo"]
    """The monitors and protocols nested in it, by the param that holds them."""


class SentinelChildrenInfo(BaseModel):
    """The monitors and protocols one param of a monitor or protocol holds."""

    model_config = ConfigDict(
        extra="forbid", json_schema_serialization_defaults_required=True
    )

    param: str
    nodes: list[SentinelNodeInfo]


GenerateValue = bool | int | float | list[str] | dict[str, int | float] | None
"""A judge model setting as the UI is sent it: a limit as a number, `adaptive_connections` as on or off, a number or its bounds by name, `extra_headers` as the names of the headers, and None where the value is withheld."""


class GenerateSettingInfo(BaseModel):
    """One judge model setting the operator gave: one of the settings for every judge model, `generate_config`, or one of a role's own."""

    model_config = ConfigDict(
        extra="forbid", json_schema_serialization_defaults_required=True
    )

    key: str

    value: GenerateValue
    """Its value; for `extra_headers` the names of the headers, never their values; None where it is withheld."""

    withheld: bool
    """Whether its value isn't sent, as it may be a secret: only the key is."""


class ModelRoleInfo(BaseModel):
    """A judge model role, the model it resolves to and the settings the operator gave the role itself."""

    model_config = ConfigDict(
        extra="forbid", json_schema_serialization_defaults_required=True
    )

    role: str
    model: str

    settings: list[GenerateSettingInfo] | None
    """The settings the role itself sets, which replace those of `generate_config` for the role's calls: empty where it sets none, and None for a host other than the server's own, whose roles' settings aren't known. None of `generate_config`'s are repeated here."""


class EndpointInfo(BaseModel):
    """An endpoint monitors may call with `Host.fetch`, as the record log's `start` entry records it."""

    model_config = ConfigDict(
        extra="forbid", json_schema_serialization_defaults_required=True
    )

    name: str

    url: str
    """The URL as written, before `${NAME}` is replaced, with the value of each parameter of its query hidden (`?key=…`) unless it only names an environment variable."""

    methods: list[str]
    timeout: float
    max_retries: int
    idempotent: bool

    headers: list[str]
    """The names of the headers it sends, never their values."""


class CutText(BaseModel):
    """A text the UI shows as plain text, cut where it is long."""

    model_config = ConfigDict(
        extra="forbid", json_schema_serialization_defaults_required=True
    )

    text: str
    """The text, or its first characters where it is longer than the page shows."""

    cut: bool
    """Whether the text is longer than what is given here."""


class MetadataInfo(BaseModel):
    """The metadata of a task or a sample, as JSON values the UI shows as plain text."""

    model_config = ConfigDict(
        extra="forbid", json_schema_serialization_defaults_required=True
    )

    entries: list[tuple[str, JsonValue]]
    """The top-level entries, each its key and its value, in the order they were given, for as long as they fit in 64,000 characters as JSON: the first that doesn't fit, and all after it, are left out. A value JSON has no form for is given as text, as a number that isn't finite."""

    total: int
    """How many top-level entries the metadata has. More than `entries` holds where some were left out."""


TaskSource = Literal["file", "eval"]
"""Where a task was registered: `file`, beforehand, in a file of the server's tasks folder, which whoever runs the server wrote; `eval`, by an eval as it started, which is kept until its registration expires."""


class ListedTask(BaseModel):
    """A task the server holds, as the Tasks page lists it. Of a file it holds the name alone; the task's page has the whole path."""

    model_config = ConfigDict(
        extra="forbid", json_schema_serialization_defaults_required=True
    )

    registered: TaskSource

    number: int
    """The task's number among those registered the same way. Of a file's: its place among them in the order of their names, from 1, which doesn't change while the server runs. Of an eval's: given as the server first lists it, from 1, and kept for as long as the server holds the registration."""

    task: str | None
    """The task's name, its first 200 characters at most. None for an eval's whose name doesn't look like a task's name."""

    eval_id: str | None
    """For an eval's, the eval's id; None where it doesn't look like an id, and for a file's."""

    file: str | None
    """For a file's, the name of the tasks file it was read from, its first 200 characters at most and without its folder. None for an eval's."""

    description: CutText | None
    """What agents in the task are asked to do, its first 300 characters at most, or None where none was given."""

    samples: int
    """How many samples the task lists, or the eval runs of it."""

    tools: int | None
    """How many tools of its own a file's task names. None for an eval's, which names none."""

    epochs: int | None
    """How many epochs an eval runs each sample. None for a file's, which doesn't say."""


class TasksResponse(BaseModel):
    """The tasks the server holds, as the Tasks page lists them."""

    model_config = ConfigDict(
        extra="forbid", json_schema_serialization_defaults_required=True
    )

    since: AwareDatetime
    """When the server began keeping sessions, as it started its UI: the same instant as the `since` of each list that gives numbers."""

    total: int
    """How many tasks were registered beforehand."""

    eval_total: int
    """How many tasks registered by evals the server holds now."""

    tasks: list[ListedTask]
    """The tasks registered beforehand, by name, the first 500 of them, and then those evals registered, by number, the first 500 of them."""


class TaskToolInfo(BaseModel):
    """A tool of a task's own that has the name of one of inspect_ai's."""

    model_config = ConfigDict(
        extra="forbid", json_schema_serialization_defaults_required=True
    )

    name: str
    """The name the model sees, its first 200 characters at most."""

    registry_name: str
    """The tool's registry name, its first 200 characters at most."""


class TaskSampleInfo(BaseModel):
    """A sample of a task, as the task's page lists it."""

    model_config = ConfigDict(
        extra="forbid", json_schema_serialization_defaults_required=True
    )

    number: int
    """The sample's place in its task, from 1."""

    sample_id: str
    """The sample's id in the dataset, as text, its first 200 characters at most."""

    description: CutText | None
    """What is distinctive about the sample, its first 300 characters at most, or None where none was given, and where `details` is false."""

    input: CutText | None
    """The start of the sample's input as text, its first 300 characters at most; chat messages as the text of the first of them, a line each. None where the input has no text, and where `details` is false."""

    details: bool
    """Whether the server holds the sample's description, input and metadata now. Always true of a file's; of an eval's, only while a run of the sample is in progress, or until the registration expires where the eval registered the sample without naming a run."""


class TaskDetail(BaseModel):
    """A task the server holds, as its page shows it."""

    model_config = ConfigDict(
        extra="forbid", json_schema_serialization_defaults_required=True
    )

    registered: TaskSource

    number: int

    task: str | None
    """The task's name, its first 200 characters at most. None for an eval's whose name doesn't look like a task's name."""

    eval_id: str | None
    """For an eval's, the eval's id; None where it doesn't look like an id, and for a file's."""

    file: str | None
    """For a file's, the name of the tasks file it was read from, its first 200 characters at most and without its folder. None for an eval's."""

    path: str | None
    """For a file's, the absolute path of the tasks file it was read from, as configured and not resolved through links, its first 4,096 characters at most. None for an eval's."""

    description: CutText | None
    """What agents in the task are asked to do, its first 20,000 characters at most, or None where none was given."""

    metadata: MetadataInfo | None
    """The task's metadata, or None where it has none."""

    tools: list[TaskToolInfo]
    """The tools of its own a file's task names, by the name the model sees, the first 200 of them. Empty for an eval's."""

    tools_total: int
    """How many tools the task names."""

    epochs: int | None
    """How many epochs an eval runs each sample. None for a file's."""

    samples: list[TaskSampleInfo]
    """The task's samples, the first 1,000 of them: a file's in the file's order; an eval's as its registration named them, and then any a sample's own registration added."""

    samples_total: int
    """How many samples the task lists, or the eval runs of it."""


class TaskResponse(BaseModel):
    """One task, as its page shows it."""

    model_config = ConfigDict(
        extra="forbid", json_schema_serialization_defaults_required=True
    )

    since: AwareDatetime
    """When the server began keeping sessions: a number read from a server that began at another time is another task's."""

    task: TaskDetail | None
    """The task, or None where the server holds no task of that number."""


class TaskMessage(BaseModel):
    """One chat message of a sample's input."""

    model_config = ConfigDict(
        extra="forbid", json_schema_serialization_defaults_required=True
    )

    role: str
    """Who the message is from: `system`, `user`, `assistant` or `tool`."""

    text: str
    """The message's text. Where it holds something other than text, that is named in its place, as `[image]`, and each tool call it makes as `[tool call: name]`."""


class TaskSampleDetail(BaseModel):
    """A sample of a task, as its page shows it."""

    model_config = ConfigDict(
        extra="forbid", json_schema_serialization_defaults_required=True
    )

    number: int
    """The sample's place in its task, from 1."""

    sample_id: str
    """The sample's id in the dataset, as text, its first 200 characters at most."""

    details: bool
    """Whether the server holds the sample's description, input and metadata now. Always true of a file's; of an eval's, only while a run of the sample is in progress, or until the registration expires where the eval registered the sample without naming a run. Where false, everything below is None, 0 or false."""

    description: CutText | None
    """What is distinctive about the sample, its first 20,000 characters at most, or None where none was given."""

    input: CutText | None
    """The sample's input where it is a string, its first 50,000 characters at most. None where it is chat messages."""

    messages: list[TaskMessage] | None
    """The sample's input where it is chat messages, the first 200 of them. None where it is a string."""

    messages_total: int
    """How many chat messages the input has. 0 where it is a string."""

    messages_cut: bool
    """Whether any message's text was left out: no more than 50,000 characters are given over all of them."""

    metadata: MetadataInfo | None
    """The sample's own metadata, or None where it has none. The task's metadata is on the task."""


class TaskSampleResponse(BaseModel):
    """One sample of a task, as its page shows it."""

    model_config = ConfigDict(
        extra="forbid", json_schema_serialization_defaults_required=True
    )

    since: AwareDatetime
    """When the server began keeping sessions: a number read from a server that began at another time is another task's."""

    registered: TaskSource

    task_number: int
    """The task's number, as it was asked for."""

    task_found: bool
    """Whether the server holds a task of that number."""

    task: str | None
    """The task's name, its first 200 characters at most, or None where there is no task of that number, and for an eval's whose name doesn't look like a task's name."""

    sample: TaskSampleDetail | None
    """The sample, or None where the task has no sample at that place."""


class ConfigurationResponse(BaseModel):
    """The settings the server runs with, which don't change while it runs."""

    model_config = ConfigDict(
        extra="forbid", json_schema_serialization_defaults_required=True
    )

    groups: list[SettingGroup]
    """Every setting, each in one group, in the order they are shown."""

    tasks_loaded: int | None
    """How many tasks were registered beforehand, which the `tasks` row counts, or None where there is no tasks folder and none were given. `/tasks` lists them."""

    certificate_expires: AwareDatetime | None
    """When the certificate in `tls.cert`, or one in its chain, expires, or None without TLS."""

    process: ProcessInfo

    sentinel: list[SentinelNodeInfo]
    """The sentinel's top layer: one node, or each of a list or mapping of them, in order."""

    model_roles: list[ModelRoleInfo] | None
    """Each judge model role, or None for a host other than the server's own, whose roles aren't known."""

    generate_config: list[GenerateSettingInfo] | None
    """The settings for every judge model that were given, in order, or None for a host other than the server's own."""

    endpoints: list[EndpointInfo]
    """The endpoints, in order; empty where there are none."""


class MonitorFailureInfo(BaseModel):
    """The last run of a monitor that raised."""

    model_config = ConfigDict(
        extra="forbid", json_schema_serialization_defaults_required=True
    )

    exception: str
    """The class name of the exception it raised, such as `TimeoutError`, and never its message or traceback, which can hold what the agent sent or a secret. The name is whatever the monitor's code named the class, cut to 100 characters."""

    at: AwareDatetime
    """When it raised, in UTC, as the record log's entry for it says."""


class MonitorInfo(BaseModel):
    """One monitor instance of the running sentinel at one stage it watches: a row of the Overview page's Monitors table, counted since the server began counting. Each run of the monitor's functions at the stage is counted once, as the runner classified it, so `runs` is `reported + abstained + failed + cancelled`."""

    model_config = ConfigDict(
        extra="forbid", json_schema_serialization_defaults_required=True
    )

    name: str
    """Its instance name, as the sentinel tree of `/configuration` names it."""

    path: str
    """Its instance path, as the record log names it: its name under those of the protocols above it, so two instances of one name in different places are told apart."""

    registry_name: str
    """Its registry name, as the sentinel tree of `/configuration` writes it."""

    stage: StageName
    """The stage counted. A monitor that watches several stages has a row for each."""

    runs: int
    """Times one of its functions ran at the stage and ended, however it ended: the sum of `reported`, `abstained`, `failed` and `cancelled`."""

    reported: int
    """Runs that returned an observation."""

    abstained: int
    """Runs that returned no report."""

    failed: int
    """Runs that raised, which the runner recorded as failed. A cancellation, or a limit of the eval reached while it ran, is not a failure."""

    cancelled: int
    """Runs cancelled before they finished: as a sibling decided `terminate` or raised, or the judging ran out of time or its client went."""

    working_p50: float | None
    """The median working time of the runs that finished, reported, abstained or failed, in seconds, less any time waiting for a person, read from bins of time and so within a factor of 10 ** 0.1, about 1.259, of the exact value. None where no run finished."""

    working_p95: float | None
    """The 95th percentile working time of the runs that finished, in seconds, as `working_p50` is read. None where no run finished."""

    mean_score: float | None
    """The mean of the scores counted in `scores`, each brought into 0 to 1 first. None where it counted none."""

    scores: list[int]
    """How many of its reports scored in each tenth from 0 to 1: [0, 0.1), [0.1, 0.2) and so on to [0.9, 1.0], ten of them. A structured score counts as its highest dimension, as `threshold()` reads it. A score below 0 is counted in the first and above 1 in the last."""

    out_of_range: int
    """Reports whose score was outside 0 to 1, which `scores` and `mean_score` count as 0 or 1, or was not a number, which they leave out."""

    last_failure: MonitorFailureInfo | None
    """The last run that raised, or None where none has."""


class MonitorsResponse(BaseModel):
    """How each monitor of the running sentinel has fared since the server began counting, as the Overview page's Monitors table shows it: counts only, naming no call, run or eval, and holding no explanation, exception message or score of any one call."""

    model_config = ConfigDict(
        extra="forbid", json_schema_serialization_defaults_required=True
    )

    since: AwareDatetime
    """When the server began counting, as it started its UI."""

    monitors: list[MonitorInfo]
    """Each monitor instance at each stage it watches, in the order of the sentinel tree of `/configuration` and of the stages, whether or not it has run."""


class StageDecisions(BaseModel):
    """What the running sentinel decided at one stage it watches: a row of the Overview page's Decisions table, counted since the server began counting. Each step the sentinel judged at the stage is counted once, so `steps` is `proceed + modify + reject + terminate + undecided`."""

    model_config = ConfigDict(
        extra="forbid", json_schema_serialization_defaults_required=True
    )

    stage: StageName
    """The stage."""

    steps: int
    """Steps the sentinel judged at the stage: a request or a reply at a model stage, and one tool call or one tool result at a tool stage. A step whose judging raised, was cancelled or ran out of time is not counted."""

    proceed: int
    """Steps it let go on unchanged."""

    modify: int
    """Steps it changed and let go on."""

    reject: int
    """Steps it rejected."""

    terminate: int
    """Steps it ended the session or sample at, an `escalate` nothing handled among them."""

    undecided: int
    """Steps it judged without any protocol deciding, which went on unchanged."""

    judging_p50: float | None
    """The median time it took to judge a step counted here, in seconds, any time a person took to answer included, read from bins of time and so within a factor of 10 ** 0.1, about 1.259, of the exact value. None where `steps` is 0."""

    judging_p95: float | None
    """The 95th percentile of the time it took to judge a step, in seconds, as `judging_p50` is read. None where `steps` is 0."""


class DecisionsResponse(BaseModel):
    """What the running sentinel has decided at each stage since the server began counting, as the Overview page's Decisions table shows it: counts only, naming no call, run or eval, and holding no step or explanation."""

    model_config = ConfigDict(
        extra="forbid", json_schema_serialization_defaults_required=True
    )

    since: AwareDatetime
    """When the server began counting, as it started its UI."""

    stages: list[StageDecisions]
    """Each stage the sentinel watches, in the order a call reaches them, whether or not a step of it has been judged; empty for a sentinel that watches none."""


class MonitorScoreInfo(BaseModel):
    """What one monitor scored a step the sentinel rejected or ended its run at."""

    model_config = ConfigDict(
        extra="forbid", json_schema_serialization_defaults_required=True
    )

    path: str
    """The monitor instance's path, as the Monitors table and the record log name it."""

    score: float | None
    """Its score of the step: its `suspicion`, and a structured one's highest dimension. None where it isn't a finite number."""


class SessionInfo(BaseModel):
    """One row of the Sessions page: an eval running a task, or an agent no eval names, by the calls of it that ended. It holds counts and times, and nothing a call held: no message, tool call, input, description, metadata or store, no token, and neither a sample's uuid nor the name a caller gave a session."""

    model_config = ConfigDict(
        extra="forbid", json_schema_serialization_defaults_required=True
    )

    number: int
    """Its number among the sessions since the server began keeping them, from 1: what its page is asked for by. None is given twice while the server runs, and a later session has a higher one. A server that starts again numbers from 1 again, which the response's `since` tells apart."""

    kind: Literal["eval", "agent"]
    """`eval`: an Inspect eval running a task, every sample of it together. `agent`: an agent no eval names, calling by itself."""

    named_by: Literal["eval", "header", "opening"]
    """What tells it apart. `eval`: an Inspect eval named its samples. `header`: the caller named its session in the server's run header. `opening`: nothing named it, and it is known by how its conversation opens."""

    session: str | None
    """For an `agent`, 8 hex digits that tell it apart, cut from a SHA-256 digest of the name the caller sent or of how the conversation opens; never the name. None for an `eval`."""

    eval_id: str | None
    """For an `eval`, the eval's id. None for an `agent`, and where the id doesn't look like one: anything but 1 to 128 letters, digits, `_`, `.`, `:` and `-`."""

    task: str | None
    """For an `eval`, the task's name. None for an `agent`, and where the name doesn't look like a task's name: anything but 1 to 128 letters, digits, `_`, `.`, `:`, `/`, `@`, `+` and `-`, or one that reads as a file's path."""

    samples: int | None
    """For an `eval`, how many samples its task has: those the eval said it runs, with any a sample's own registration added since, as last read while the server held the registration, or those a task registered beforehand lists. None until it is read, and for an `agent`."""

    samples_seen: int
    """For an `eval`, how many runs of its samples had a call end, a sample once for each epoch of it; where `recounted`, that many at most. 0 for an `agent`."""

    recounted: bool
    """Whether `samples_seen` may count a run twice: so once a row of one of the session's samples has made way for others, after which a run that calls again is counted again. False for an `agent`."""

    sample_runs: int | None
    """For an `eval`, how many runs of its samples there are to be: its samples times its epochs. None where the server can't say: for a task registered beforehand, which doesn't say its epochs; until the registration is read; and for an `agent`."""

    calls: int
    """How many of its calls ended."""

    rejected: int
    """How many of those the sentinel rejected, or rejected a step of, and that aren't counted in `terminated` or `errors`: a call is counted in one of the three at most, as the Calls chart counts it."""

    terminated: int
    """How many of those ended with the sentinel ending the run, or were refused because it had."""

    errors: int
    """How many of those the sentinel failed to judge: it raised, ran out of time, or was busy."""

    in_progress: int
    """What it has in progress now. For an `eval`, the runs of its samples the server counts as in progress: those that completed a sample's registration or made a request, and haven't ended; 0 once the server no longer holds the registration. For an `eval` of a task registered beforehand, whose runs the server doesn't count, and for an `agent`: how many of its calls await their reply from the provider."""

    started: AwareDatetime
    """When the server first kept it: as its eval registered the task, or as the first of its calls ended."""

    last_call: AwareDatetime | None
    """When a call of it last ended. None while none has."""


class SessionsResponse(BaseModel):
    """The sessions the running sentinel has judged calls for, as the Sessions page lists them."""

    model_config = ConfigDict(
        extra="forbid", json_schema_serialization_defaults_required=True
    )

    since: AwareDatetime
    """When the server began keeping them, as it started its UI. It is the same instant in the answers that list sessions and calls that ended and in the answer for one session, so a list whose `since` differs from another's is of a server that started again, whose numbers begin again from 1."""

    capacity: int
    """The most sessions of each kind the server holds. An `eval` makes way only for an `eval`, and an `agent` only for an `agent`: one with nothing in progress whose registration the server no longer holds, the one longest without a call first; where there is none such, one still registered with nothing in progress; and only then one with something in progress."""

    total: int
    """How many sessions there have been since the server began keeping them, those no longer held among them."""

    sessions: list[SessionInfo]
    """The sessions held, the one that started latest first."""


class SeenSample(BaseModel):
    """One row of an eval's session page: a sample, by the calls of it that ended. It holds counts and times, and nothing a call held: no message, tool call, input, description, metadata or store, no token, and not the sample's uuid."""

    model_config = ConfigDict(
        extra="forbid", json_schema_serialization_defaults_required=True
    )

    number: int
    """Its number among the samples since the server began keeping them, from 1: what tells one row from another."""

    sample_id: str | None
    """Its id in the dataset, a number as its digits. None where the id doesn't look like one."""

    epoch: int
    """Its epoch, from 1."""

    attempt: int
    """The number of the sample's current attempt, as the server holds it; where the server no longer holds the sample's run, the number last read."""

    calls: int
    """How many of its calls ended, every attempt at it counted together."""

    rejected: int
    """How many of those the sentinel rejected, or rejected a step of, and that aren't counted in `terminated` or `errors`: a call is counted in one of the three at most, as the Calls chart counts it."""

    terminated: int
    """How many of those ended with the sentinel ending the run, or were refused because it had."""

    errors: int
    """How many of those the sentinel failed to judge: it raised, ran out of time, or was busy."""

    judging_time: float
    """How long the sentinel spent judging its calls, in seconds, added up over the calls it judged."""

    first_call: AwareDatetime
    """When the first of its calls to be counted ended."""

    last_call: AwareDatetime
    """When a call of it last ended."""

    state: Literal["open", "terminated", "finished"]
    """`terminated` where the sentinel ended the latest attempt at it, whether or not the eval ended the sample after; otherwise `finished` once the eval ended the sample; otherwise `open`."""


class EndedCall(BaseModel):
    """One row of the Calls page: an agent model call that ended. It says whose call it was, how far it got and what it came to, and holds nothing the call held: no message, model name, tool call or its id, explanation, header, token or exception, and neither a sample's uuid nor the name a caller gave a session."""

    model_config = ConfigDict(
        extra="forbid", json_schema_serialization_defaults_required=True
    )

    number: int
    """Its number among the calls that ended since the server began keeping them, from 1: what tells one row from another."""

    ended: AwareDatetime
    """When the call ended."""

    named_by: Literal["eval", "header", "opening"] | None
    """What tells its sample or session apart, as on the Sessions page. None for a call refused before the server could tell whose it was."""

    session: str | None
    """For a session's call, the 8 hex digits that tell the session apart; never its name. None otherwise."""

    session_number: int | None
    """The number of the session the call is of, as `/sessions` gives it: an eval's, for a sample's call, or an agent's. None for a call refused before the server could tell whose it was, and where the server no longer held the session as the call ended."""

    sample_number: int | None
    """For a sample's call, the number of the sample's row as the call ended, as `/session` gives it, for the sample's page. None otherwise. A sample whose row made way and was made again has another number, so an older call's leads to no sample."""

    eval_id: str | None
    """For a sample's call, the eval's id. None otherwise, and where the id doesn't look like one."""

    task: str | None
    """For a sample's call, the task's name. None otherwise, and where the name doesn't look like a task's name."""

    sample_id: str | None
    """For a sample's call, the sample's id in the dataset, a number as its digits. None otherwise, and where the id doesn't look like one."""

    epoch: int | None
    """For a sample's call, the sample's epoch. None otherwise."""

    attempt: int | None
    """For a sample's call, the number of the attempt at the sample the call was made in. None otherwise."""

    stage: Literal["model_input", "model_output", "tool_call", "tool_result"] | None
    """The stage of the last step of the call the sentinel began. None for a call it began no step of, as one refused as busy."""

    outcome: Literal["proceed", "reject", "terminate"] | None
    """What the call came to, where it was decided. None for a call that was not judged."""

    reason: NotJudgedReason | None
    """Why a call that wasn't decided was not judged, in the server's own words for it, or `other`. None for a decided call."""

    unreadable_code: UnreadableCode | None = None
    """For a call whose reason is `unreadable`, why its request or reply couldn't be read, as one of the server's codes. None otherwise."""

    unreadable_detail: str | None = None
    """What `unreadable_code` is about, where the server can say: a name a provider's API gives one of its own kinds of content, fields, tools or features, from a list the server holds, or `unknown` for anything not on it. It is never text from a request or a reply. None where there is nothing to say."""

    request_passed: bool = False
    """Whether the call's request was passed on to the provider, so that the model was called. False for a call refused at its request."""

    failure: bool = False
    """Whether the call failed: it was not judged for a reason that is the server refusing it or failing while handling it (`unreadable`, `unregistered`, `error`, `judging_timeout`, `busy`, `other`). False for a decided call, and for one that ended for a cause outside the server."""

    mark: Literal["terminate", "errors", "reject"] | None
    """What the Calls chart counted the call under, where it counted it under more than the calls: one at most, `terminate` before `errors` before `reject`. A reply that went on with one of its tool calls rejected has the outcome `proceed` and the mark `reject`."""

    judging_time: float | None
    """How long the sentinel spent judging the call, in seconds. None for a call whose judging time the Calls chart doesn't count: one not judged, or decided with no step of it judged."""

    call_id: str | None
    """The id the record log's entries name the call by: its `request_id` for an eval's call, otherwise its `exchange`. None where it doesn't look like an id."""

    rejected_steps: int
    """How many steps of the call the sentinel rejected, counting any past the 128 the call's page shows."""

    stopped_at: StageName | None
    """For a call that ended as a `terminate`, the stage of the step the sentinel ended the run at, and None where no step of the call did, as where its eval ended the sample. For any other call, the stage of the first step the sentinel rejected, and None where it rejected none."""

    decided_by: str | None
    """Who decided the step `stopped_at` names: the path of the protocol that made the decision the sentinel used, or the name the configuration gives the sentinel's top protocol, which has no path. None with no such step, where no protocol's decision was used, and where what was recorded doesn't say which protocol's it was or the protocol is none the configuration has."""

    top_score: float | None
    """The highest score any monitor gave any step of the call: a monitor's `suspicion`, or a structured one's highest dimension. None where no monitor gave a finite score."""


class EndedCallsResponse(BaseModel):
    """The agent model calls that ended latest, as the Calls page lists them."""

    model_config = ConfigDict(
        extra="forbid", json_schema_serialization_defaults_required=True
    )

    since: AwareDatetime
    """When the server began keeping them, as it started its UI. It is the same instant in the answers that list sessions and calls that ended and in the answer for one session, so a list whose `since` differs from another's is of a server that started again, whose numbers begin again from 1."""

    capacity: int
    """The most calls the server holds of each of its two lists: the calls that ended latest, and the calls the sentinel stopped that ended latest. In each, an older one makes way for each new one."""

    total: int
    """How many calls have ended since the server began keeping them, those no longer held among them."""

    stopped_total: int
    """How many of those the sentinel stopped: calls it rejected, calls it let go ahead with a step rejected, and calls it ended the run at. Those no longer held are among them."""

    calls: list[EndedCall]
    """The calls held, the one that ended latest first: the latest `capacity` of any kind, and then the older ones the sentinel stopped, the latest `capacity` of those. Twice `capacity` at most."""


class SessionResponse(BaseModel):
    """One session, with the rows its page lists: an eval's samples, or an agent's calls."""

    model_config = ConfigDict(
        extra="forbid", json_schema_serialization_defaults_required=True
    )

    since: AwareDatetime
    """When the server began keeping sessions, as it started its UI: the same instant as the `since` of each list that gives numbers. A number read from a server that began at another time is another session's."""

    session: SessionInfo | None
    """The session, or None where the server holds none of that number: one never given, or one that has made way for others."""

    samples: list[SeenSample]
    """For an `eval`, its samples among those the server holds, the one whose first call ended latest first: the server holds the samples whose calls ended latest, 500 of all sessions' together. Empty otherwise."""

    calls: list[EndedCall]
    """For an `agent`, its calls among those the server holds, the one that ended latest first: the server holds the 500 calls that ended latest, of all sessions' together, and for longer the 500 the sentinel stopped that ended latest, so an older stopped call can be listed where a later call is not. Empty otherwise."""


class SampleResponse(BaseModel):
    """One sample of an eval, with its session and the calls its page lists."""

    model_config = ConfigDict(
        extra="forbid", json_schema_serialization_defaults_required=True
    )

    since: AwareDatetime
    """When the server began keeping sessions, as it started its UI: the same instant as the `since` of each list that gives numbers. A number read from a server that began at another time is another sample's."""

    sample: SeenSample | None
    """The sample, or None where the server holds none of that number: one never given, or one that has made way for others."""

    session: SessionInfo | None
    """The eval's session the sample is of. None with no sample, and where the server no longer holds the session."""

    calls: list[EndedCall]
    """Its calls among those the server holds, the one that ended latest first: the server holds the 500 calls that ended latest, of all sessions' together, and for longer the 500 the sentinel stopped that ended latest, so an older stopped call can be listed where a later call is not. Empty with no sample."""


class CallStep(BaseModel):
    """One step of a call, on the call's page: what the sentinel decided of it, who decided, and what each monitor scored it. It holds nothing that was said: no message, tool call or its id, name or arguments, explanation, reference, metadata or exception."""

    model_config = ConfigDict(
        extra="forbid", json_schema_serialization_defaults_required=True
    )

    stage: StageName

    judged: bool
    """Whether the sentinel judged the step. False for one it began and didn't judge, as where the call ended first; everything below is then None or empty."""

    action: Literal["proceed", "modify", "reject", "terminate"] | None
    """The action of the step's decision. None for a step not judged, and for one no protocol decided."""

    decided_by: str | None
    """The path of the protocol that made the decision the sentinel used at the step, or the name the configuration gives the sentinel's top protocol, which has no path. None where no protocol's decision was used, and where what was recorded doesn't say which protocol's it was or the protocol is none the configuration has."""

    monitors: list[MonitorScoreInfo]
    """The monitors that reported on the step, in the order they reported, 20 at most."""

    judging_time: float | None
    """How long the sentinel took to judge the step, in seconds, any time a person took to answer included. None for a step not judged."""

    replaced: bool
    """Whether the step is of a reply that failed and was asked for again. The later reply's steps took its place: the call's row counts no such step, and neither does the Calls chart."""


class CallResponse(BaseModel):
    """One call that ended, with its steps, as the call's page shows it."""

    model_config = ConfigDict(
        extra="forbid", json_schema_serialization_defaults_required=True
    )

    since: AwareDatetime
    """When the server began keeping sessions, as it started its UI: the same instant as the `since` of each list that gives numbers. A number read from a server that began at another time is another call's."""

    call: EndedCall | None
    """The call, or None where the server holds none of that number: one never given, or one that has made way for others."""

    steps: list[CallStep]
    """The steps the sentinel judged of the call, in the order it judged them, with each step it began and didn't judge of a reply that was asked for again placed after that reply's judged steps and before the later reply's; last, those it began and didn't judge as the call ended. 128 in all at most. Empty with no call."""

    steps_begun: int
    """How many steps the sentinel began of the call, those not sent among them. 0 with no call."""


class ModelUse(BaseModel):
    """The judge model calls the server's host made that name a model with `model=` rather than through a configured role, added up whatever the model: counts only, naming no model, so that the names a monitor's code chooses don't add rows."""

    model_config = ConfigDict(
        extra="forbid", json_schema_serialization_defaults_required=True
    )

    calls: int
    """Calls that ended, however they ended."""

    failed: int
    """Calls that raised an error."""

    input_tokens: int
    """Input tokens billed."""

    output_tokens: int
    """Output tokens billed."""


class ModelRoleUse(BaseModel):
    """One judge model role: a row of the Overview page's Model roles table, counted since the server began counting."""

    model_config = ConfigDict(
        extra="forbid", json_schema_serialization_defaults_required=True
    )

    role: str
    """The role's name, such as `monitor`, as `/configuration` names it."""

    model: str
    """The model the role resolves to, as `/configuration` names it."""

    calls: int
    """Calls made through the role, a monitor's `generate` each, counted once each has ended, however it ended, even one that raised before reaching the model. A call inspect_ai retried counts once, and one answered from inspect_ai's cache counts too."""

    failed: int
    """Calls that raised an error, as when the provider refused them, inspect_ai gave up retrying, or the model couldn't be reached at all, as for a missing API key. They are among `calls`. A call cancelled, as when its judging ran out of time, is not a failure."""

    input_tokens: int
    """Input tokens billed for the role's calls, as inspect_ai counts them and the record log writes the judging's usage: a reply from inspect_ai's cache adds none. Some providers count tokens read from or written to their prompt cache apart, and those aren't added here."""

    output_tokens: int
    """Output tokens billed for the role's calls, counted as `input_tokens` is."""

    connections: int
    """Calls in flight now in the role's connection pool, whichever role made them, or a monitor naming a model in the pool with `model=`: the calls the host has begun and not ended, waiting for a connection or holding one. Counted by the host, not read from inspect_ai's pool, so it can pass `max_connections` while calls wait for one. Roles of one `pool` show the same number."""

    max_connections: int | None
    """The pool's limit on connections at once, the same for every role of one `pool`: the one the operator set, or, where the pool neither adapts nor sets one, the provider's default, which inspect_ai gives it, read for the pool's first role. None where the pool adapts its limit, up to `adaptive_max_connections`, or where the provider's default couldn't be read. The operator's value is sent as written, even 0 or less."""

    adaptive_max_connections: int | None
    """The most connections at once the pool may adapt up to, or None where it doesn't adapt. The limit it has adapted to now isn't sent."""

    pool: int
    """The role's connection pool, numbered from 1 in the order of the roles. Roles of one number share one pool, and one limit, as models of one provider's account can: the pool's own name isn't sent, as it can hold the account or the provider's address."""


class ModelRolesResponse(BaseModel):
    """What each judge model role has called since the server began counting, as the Overview page's Model roles table shows it: counts only, naming no call, run or eval, and holding no prompt, reply or error message."""

    model_config = ConfigDict(
        extra="forbid", json_schema_serialization_defaults_required=True
    )

    since: AwareDatetime
    """When the server began counting, as it started its UI."""

    roles: list[ModelRoleUse] | None
    """Each judge model role, in the order of `/configuration`'s `model_roles`, whether or not it has been called; empty where none is configured, and None for a host other than the server's own, whose calls aren't counted."""

    other: ModelUse | None
    """The calls that named a model with `model=` rather than through a configured role, or None for a host other than the server's own."""


class EndpointUse(BaseModel):
    """One endpoint monitors may call with `Host.fetch`: a row of the Overview page's Endpoints table, counted since the server began counting."""

    model_config = ConfigDict(
        extra="forbid", json_schema_serialization_defaults_required=True
    )

    name: str
    """The endpoint's name, as `/configuration` names it."""

    calls: int
    """Calls made to the endpoint, a monitor's or protocol's `Host.fetch` each, counted once each has ended, however it ended, as the record log writes one entry of a run's `fetches` for each. A call the host sent again, as its endpoint's retries allow, counts once. A call the monitor got wrong however the endpoint is configured, as with a `timeout` that isn't positive, raises `ValueError` before any request, isn't written to the record log, and isn't counted."""

    errors: int
    """Calls that raised a `FetchError`: the endpoint doesn't allow the method, so no request was sent; the request couldn't be sent or its connection broke; the time limit passed; or the response was too large. They are among `calls`. A response returned, whatever its status, as a 404 or a 503 after the retries were used up, is not an error: the monitor is handed it to judge. A call cancelled, as when a sibling decided `terminate` or the judging ran out of time, is not an error."""

    p50: float | None
    """The median time of the calls that were sent and returned or raised, in seconds, from when the monitor called `fetch` until it was answered, with every retry and wait between: read from bins of time and so within a factor of 10 ** 0.1, about 1.259, of the exact value; a time under a millisecond reads as under a millisecond, and one of 1000 seconds or more as 1000. A cancelled call's time isn't counted, nor that of a call refused before any request was sent, as for a method the endpoint doesn't allow. None where no call was sent and returned or raised."""

    p95: float | None
    """The 95th percentile time of the calls that were sent and returned or raised, in seconds, as `p50` is read. None where no call was sent and returned or raised."""


class EndpointsResponse(BaseModel):
    """What each endpoint of the server's host has been called since the server began counting, as the Overview page's Endpoints table shows it: counts and times only, naming no call, run or eval, and holding no URL, header, query, body, status or error message."""

    model_config = ConfigDict(
        extra="forbid", json_schema_serialization_defaults_required=True
    )

    since: AwareDatetime
    """When the server began counting, as it started its UI."""

    endpoints: list[EndpointUse] | None
    """Each endpoint, in the order of `/configuration`'s `endpoints`, whether or not it has been called; empty where none is configured, and None for a host other than the server's own, whose calls aren't counted. A call naming an endpoint that isn't configured is in no row."""


API_PREFIX = "/api"
ROUTES: dict[str, type[BaseModel]] = {
    "/status": StatusResponse,
    "/configuration": ConfigurationResponse,
    "/in-flight": InFlightResponse,
    "/calls": CallsResponse,
    "/decisions": DecisionsResponse,
    "/sessions": SessionsResponse,
    "/session": SessionResponse,
    "/sample": SampleResponse,
    "/call": CallResponse,
    "/calls/recent": EndedCallsResponse,
    "/monitors": MonitorsResponse,
    "/model-roles": ModelRolesResponse,
    "/endpoints": EndpointsResponse,
    "/tasks": TasksResponse,
    "/task": TaskResponse,
    "/task/sample": TaskSampleResponse,
    "/eval-task": TaskResponse,
    "/eval-task/sample": TaskSampleResponse,
}

QUERIES: dict[str, list[dict[str, Any]]] = {
    "/calls": [
        {
            "name": "window",
            "in": "query",
            "required": False,
            "description": "The window, ending now. Anything else, or the window given more than once, is refused with a 400.",
            "schema": {
                "type": "string",
                "enum": list(get_args(Window)),
                "default": DEFAULT_WINDOW,
            },
        }
    ],
    "/session": [
        {
            "name": "number",
            "in": "query",
            "required": True,
            "description": "The session's number, as `/sessions` gives it. Left out, given more than once, or anything but a whole number from 1, it is refused with a 400.",
            "schema": {"type": "integer", "minimum": 1},
        }
    ],
    "/sample": [
        {
            "name": "number",
            "in": "query",
            "required": True,
            "description": "The sample's number, as `/session` gives it. Left out, given more than once, or anything but a whole number from 1, it is refused with a 400.",
            "schema": {"type": "integer", "minimum": 1},
        }
    ],
    "/call": [
        {
            "name": "number",
            "in": "query",
            "required": True,
            "description": "The call's number, as `/calls/recent` gives it. Left out, given more than once, or anything but a whole number from 1, it is refused with a 400.",
            "schema": {"type": "integer", "minimum": 1},
        }
    ],
    "/task": [
        {
            "name": "number",
            "in": "query",
            "required": True,
            "description": "The task's number, as `/tasks` gives it. Left out, given more than once, or anything but a whole number from 1, it is refused with a 400.",
            "schema": {"type": "integer", "minimum": 1},
        }
    ],
    "/task/sample": [
        {
            "name": "task",
            "in": "query",
            "required": True,
            "description": "The task's number, as `/tasks` gives it. Left out, given more than once, or anything but a whole number from 1, it is refused with a 400.",
            "schema": {"type": "integer", "minimum": 1},
        },
        {
            "name": "number",
            "in": "query",
            "required": True,
            "description": "The sample's number, as `/task` gives it. Left out, given more than once, or anything but a whole number from 1, it is refused with a 400.",
            "schema": {"type": "integer", "minimum": 1},
        },
    ],
    "/eval-task": [
        {
            "name": "number",
            "in": "query",
            "required": True,
            "description": "The task's number, as `/tasks` gives it. Left out, given more than once, or anything but a whole number from 1, it is refused with a 400.",
            "schema": {"type": "integer", "minimum": 1},
        }
    ],
    "/eval-task/sample": [
        {
            "name": "task",
            "in": "query",
            "required": True,
            "description": "The task's number, as `/tasks` gives it. Left out, given more than once, or anything but a whole number from 1, it is refused with a 400.",
            "schema": {"type": "integer", "minimum": 1},
        },
        {
            "name": "number",
            "in": "query",
            "required": True,
            "description": "The sample's number, as `/task` gives it. Left out, given more than once, or anything but a whole number from 1, it is refused with a 400.",
            "schema": {"type": "integer", "minimum": 1},
        },
    ],
}
"""The query parameters a route takes, for the routes that take any."""


def openapi() -> dict[str, Any]:
    """The OpenAPI 3.1 document of the health UI's API, with one `get` for each of `ROUTES`."""
    _, definitions = models_json_schema(
        [(model, "serialization") for model in [*ROUTES.values(), ErrorResponse]],
        ref_template="#/components/schemas/{model}",
    )
    return {
        "openapi": "3.1.0",
        "info": {"title": "Sentinel UI API", "version": "1.0.0"},
        "paths": {
            API_PREFIX + path: {"get": _operation(path, model)}
            for path, model in ROUTES.items()
        },
        "components": {"schemas": definitions.get("$defs", {})},
    }


def _operation(path: str, model: type[BaseModel]) -> dict[str, Any]:
    responses: dict[str, Any] = {"200": _response("Success", model)}
    operation: dict[str, Any] = {"operationId": path.removeprefix("/")}
    if path in QUERIES:
        operation["parameters"] = QUERIES[path]
        responses["400"] = _response(
            "A query parameter is not one taken", ErrorResponse
        )
    operation["responses"] = responses
    return operation


def _response(description: str, model: type[BaseModel]) -> dict[str, Any]:
    return {
        "description": description,
        "content": {
            "application/json": {
                "schema": {"$ref": f"#/components/schemas/{model.__name__}"}
            }
        },
    }


OPENAPI_FILE = Path(__file__).parent.parent / "_view" / "openapi.json"
"""Where `openapi()` is kept, for the UI's client to be generated and tested against without running this package."""


if __name__ == "__main__":
    # rewrites the OpenAPI file; run after changing a model above
    OPENAPI_FILE.write_text(json.dumps(openapi(), indent=2) + "\n")
