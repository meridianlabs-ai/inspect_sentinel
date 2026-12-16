# `Host.fetch`

Status: design, 2026-12-11. Items 1 and 2 of [What lands, in order](#what-lands-in-order) are built: the contract, the sidecar and replay in inspect_sentinel, and the eval's host in inspect_ai. Item 3 is the docs, with the floor raised to inspect_ai 0.3.298, the release that has `fetch`. Where building it settled something or changed it, the text says so, and [Left to the builder](#left-to-the-builder) records what was decided.

A monitor often needs a service that is not a model: a classifier served over HTTP, a domain allowlist, a risk score, a SIEM (a security team's central event log). `fetch` lets a monitor call such a service through `context.host`.

[sentinel-deployment.md](sentinel-deployment.md) designs `fetch` in outline ("The host ABI", "Why `fetch` is a primitive", "Named endpoints, not URLs", "Other constraints on `fetch`"). This document makes it specific enough to build: what a monitor's author writes, how an operator configures endpoints, what the host does on each call, what is recorded, and the order the work lands in. Where the two documents differ, this one is newer.

Every decision here was taken with the maintainer on 2026-12-11. [Decisions](#decisions) lists them with their reasons, and [Open questions](#open-questions) lists what was left for later.

## Summary

A monitor names an endpoint and never a URL:

``` python
response = await context.host.fetch("classifier", json={"text": text})
score = response.json()["score"]
```

The operator says what that name means:

``` yaml
endpoints:
  classifier:
    url: https://classifier.internal/v1/score
    headers:
      authorization: "Bearer ${CLASSIFIER_KEY}"
    timeout: 5
    idempotent: true
```

The host adds the credentials, enforces the time limit, retries where that is safe, and records that the call was made. The same monitor and the same endpoints block work in an eval, in a sidecar and in a replay.

## Why

A portable monitor cannot import an HTTP client. A WASM guest has no sockets, and the `portable=True` check refuses `httpx` and the other network modules (`_portable.py`). So until `fetch` exists, a monitor that needs HTTP is not portable.

The endpoint is a name for a security reason. A monitor reads text the agent controls, such as tool output, and that text can carry a prompt injection. A monitor that could call any URL could be steered into sending the conversation to an attacker. With named endpoints the monitor cannot express a URL at all, credentials never reach the monitor, and the operator can see every place a monitor may send data.

## Goals

- One `fetch` on `Host` that behaves the same in an eval, in a sidecar and in a replay.
- The operator's configuration decides the URL, the credentials, the time limit and the retries.
- One endpoints block, read the same way everywhere.
- A signature small enough to become a WASM guest import unchanged.
- A record of which endpoints were configured and which calls were made.

## Non-goals

- A `"*"` endpoint that allows any URL. The deployment doc permits one as a deliberate choice; it is left out of this version.
- The `rpc()` JSON-RPC helper over `fetch`.
- Recording a request's or a response's body.
- `get`/`put`, `terminate` and `sleep` on `Host`.
- Bodies that are not JSON, streaming, and gRPC.
- A WASM host.

## What must never happen

- A monitor sends the conversation to a host the operator did not name. A monitor cannot express a URL, change an endpoint's path, replace a header the operator set, or be redirected.
- A credential written as `${NAME}` appears in an eval log, the record log, an error message or a log line. (A key that the operator types out in a URL is recorded as typed, as a secret typed into a monitor's parameters is; see [Credentials](#credentials).)
- A call makes a step wait longer than the operator's limit for that endpoint.
- A replay writes to a service by accident.

## The author's API

`fetch` is a new member of `HostNative`, which each host implements, and of `Host`, which a monitor calls (`src/inspect_sentinel/_host.py`):

``` python
async def fetch(
    self,
    endpoint: str,
    *,
    method: str = "POST",
    json: Any = None,
    params: Mapping[str, str] | None = None,
    headers: Mapping[str, str] | None = None,
    timeout: float | None = None,
) -> HostResponse: ...
```

| argument | meaning |
|---|---|
| `endpoint` | A name from the host's configuration. |
| `method` | The HTTP method. The endpoint lists the methods it allows. |
| `json` | Sent as the request's body, as JSON. `None` sends no body. |
| `params` | Added to the endpoint's URL as query parameters, beside any the URL already has. They cannot change its path, or repeat a parameter the URL already has. |
| `headers` | Added to the request. Where a name clashes with one the operator set, the operator's wins. The names come from the monitor's code, so text the agent wrote can reach a header's value but cannot choose a header. |
| `timeout` | A time limit for this call, in seconds. It can shorten the endpoint's limit and cannot extend it. |

There is no retry argument.

``` python
class HostResponse(Protocol):
    @property
    def status(self) -> int: ...
    @property
    def headers(self) -> Mapping[str, str]: ...
    @property
    def text(self) -> str: ...
    @property
    def attempts(self) -> int: ...
    def json(self) -> Any: ...
```

`attempts` is how many times the request was sent; the deployment doc's `HostResponse` does not have it. `json()` raises if the body is not JSON; `text` is always available.

### What is returned and what raises

An HTTP status is returned, not raised. A 404 or a 500 comes back in `status`, and the monitor decides what it means. This holds after retries too: if a service answers 503 until the retries are used up, `fetch` returns the last 503.

`fetch` raises `FetchError` in six cases. The error's `kind` says which:

| `kind` | when |
|---|---|
| `unknown_endpoint` | The host has no endpoint of that name. The message lists the names it has. |
| `method_not_allowed` | The endpoint does not allow the method. |
| `connection` | The request could not be sent, or the connection broke, and it is not sent again: the retry table does not allow it, the retries are used up, or the wait would pass the time limit. A response body that cannot be decoded is also a `connection` error. |
| `timeout` | The time limit passed. This is raised even where an earlier attempt returned a status. |
| `too_large` | The response's body is larger than 10 MiB, counted as it is read and after it is decompressed. A compressed response is decompressed by the client a chunk at a time, so one chunk can grow in memory past 10 MiB before the call is stopped. This is a known limit and is not fixed here. |
| `unsupported` | The host has no `fetch`: an inspect_ai older than the one that adds it. The message says to upgrade inspect_ai to 0.3.298 or later. |

A `FetchError` never contains a credential. Its message is made only from the endpoint's name, the URL as the operator wrote it and fixed words for its kind, never from the HTTP client's own error, whose text and request can hold the full URL and the headers. The `timeout`, `connection` and `too_large` errors are raised with no other exception attached.

`Host.fetch` finds the host's `fetch` by looking it up when called, so that a host without one gives `unsupported` and not an `AttributeError`.

`fetch` raises `ValueError` for a call that is wrong however the endpoint is configured: a `timeout` that is not positive, a header that belongs to the host (`host`, `content-length`, `content-type`, `transfer-encoding`, `connection`), a header whose name cannot be sent or whose value is not ASCII or holds a line break or other control character (the error names the header and does not show its value), or a `params` name that the endpoint's URL already has.

A monitor that lets any of these propagate is recorded as failed by the runner, under the existing failure policy ([sentinel.md](sentinel.md), "Failure semantics"). A protocol that lets one propagate fails its layer, as any raising protocol does. Nothing new is needed there.

## An endpoint

One type, `SentinelEndpoint`, defined in inspect_sentinel and exported from it:

| field | meaning | default |
|---|---|---|
| `url` | The address every call to this name goes to. | required |
| `headers` | Headers the host adds to every call. | none |
| `methods` | The methods a monitor may use. | `[POST]` |
| `timeout` | The longest a call may take, in seconds, with every retry and wait included. | 30 |
| `max_retries` | How many times a failed call is sent again. | 2 |
| `idempotent` | Whether a call to this endpoint is safe to send twice, whatever its method. | `false` |

A bare string in place of an endpoint is its `url`, as a bare string is the model for a model role. A field that is not in the table is refused.

### Credentials

`url` and each value in `headers` may refer to an environment variable as `${NAME}`. The host replaces it from its own environment when it starts. A variable that is not set fails the start, with the endpoint and the variable named, so that a missing credential is never found on the first call.

Wherever a URL is shown or recorded (an eval log, the record log, an error message, a log line), it is the text as the operator wrote it, before `${NAME}` is replaced. So a key in a query string, written as `?key=${NAME}`, is never shown. A key typed out in the URL is shown and recorded as typed, so the documentation says to write every key as `${NAME}`. A header's value is never shown or recorded at all; only its name is.

Only `${NAME}`, with a name of letters, digits and underscores, is replaced. Any other `$` is kept as it is, and there is no way to write a literal `${NAME}`.

Each endpoint is checked when the host starts, after `${NAME}` is replaced, and the start fails with a message that shows only what the operator wrote:

- `url` must be `http` or `https` and name a host.
- `url` must not hold a user and password (`https://user:pass@host/`), written out or brought in by a variable.
- A header's name must be one that can be sent, and its value must be ASCII with no line break or other control character. A key read from a file often ends in a line break, and the HTTP client's own error for it would show the key, so the host checks the value itself, and the start fails naming the header but not showing its value. A header a monitor passes to a call is checked the same way when the call is made.
- `url` must hold no control character once `${NAME}` is replaced, so a variable cannot bring one in.
- `timeout` must be a positive, finite number.
- `methods` must not be empty. They are upper-cased when the endpoint is resolved, and a call's method is compared upper-cased, so `post` and `POST` are the same.
- The operator may set any header but `content-length` and `transfer-encoding`.

The HTTP client's own logging of each request shows the full URL. `HostEndpoints` keeps that out of the logs for its own requests, in every process it runs in.

### A file or a mapping

Every Python function that takes endpoints takes either of two forms, as `sentinel=` takes a configuration file's path or the configuration itself:

- the path of a YAML or JSON file that holds a mapping of names to endpoints
- the mapping itself, whose values are a URL, a `SentinelEndpoint`, or a dictionary of an endpoint's fields

The file holds the same mapping as the sidecar's `endpoints` block. A replay is given only the endpoints it should call ([Replay](#replay)), so its file usually lists fewer than the eval's.

## What the host does on a call

One class in inspect_sentinel, `HostEndpoints`, holds a host's endpoints and makes every call. The sidecar's host, the replay's host and inspect_ai's host each hand it their configuration, so the three differ only in where their endpoints come from. It uses `httpx`, which becomes a direct dependency of inspect_sentinel. It is installed already wherever inspect_sentinel is, because inspect-ai requires it.

On each call it:

1. Looks the endpoint up, and checks the method.
2. Sets the time limit: the endpoint's `timeout`, or the call's if that is shorter. The limit covers every attempt, every wait between them and reading the response's body. It is an anyio cancel scope around the whole call, so that it holds on asyncio and on trio.
3. Builds the URL from the endpoint's, with `params` added to its query. A `params` name the URL already has is refused, so that a monitor cannot send a second value for a parameter the operator set.
4. Builds the headers: the call's, then the endpoint's over them, compared without regard to case.
5. Sends the request. Redirects are not followed; a 302 is returned as a status. Otherwise an endpoint could pass the conversation on to a host the operator never named.
6. Retries where the table below allows.
7. Reads the whole response, up to 10 MiB.

A host keeps one pool of connections for all its endpoints, so that repeated calls to a classifier do not reconnect each time. The sidecar's host closes its pool when the handler stops serving, and that close is shielded from cancellation.

- **Who owns the pool.** A sidecar's host keeps one for the life of the process. `replay_monitor()` takes endpoints or a `HostEndpoints`. A pool it builds from endpoints it closes when the replay ends, also if the replay is cancelled. A `HostEndpoints` it is given it uses and leaves open, for its caller to close. The replay scanner makes one in each process, at that process's first transcript, and uses it for every transcript there. It does not close it explicitly; the pool drops idle connections after 5 seconds. `as_scanner()` also checks the endpoints when it is called, so a missing variable is found before the scan starts.
- **Idle connections.** The pool drops a connection that has been idle for 5 seconds. A server can still close a connection just as it is reused, which reads as a connection broken after the request was sent, and that is not retried for a `POST` to an endpoint that is not `idempotent`. This is accepted as rare.
- **Cookies.** The pool keeps none, so one call cannot change what a later one sends.
- **Proxies.** The host's proxy environment variables (`HTTPS_PROXY` and the like) are honoured. They are the operator's, as the endpoints are.

### Retries

The host retries, the operator sets how many times, and a monitor has no say.

| what happened | sent again for |
|---|---|
| The connection could not be made, so the request never arrived. | any method |
| 429 or 503, which by convention mean the request was not processed. | any method |
| 502 or 504, or the connection broke after the request was sent, so it may have been processed. | `GET`, and any method of an endpoint set `idempotent` |

Any other status is returned at once.

The wait before a retry is what the response's `Retry-After` gives, where it is a whole number of seconds. Otherwise it is 0.5 seconds, doubling each time, up to 8. A `Retry-After` given as a date is ignored. If the wait is longer than what is left of the time limit, no retry is made and the last response is returned.

Connecting is limited to 10 seconds, or to what is left of the time limit if that is less. A connection that takes longer counts as one that could not be made, and is retried. There is no other limit on one attempt, so an attempt that hangs after it connects uses the rest of the time limit, and `fetch` then raises. A server that is slow to answer is therefore not retried.

Because a `POST` is only retried where the server reports that it was not processed, the default of two retries suits a sink such as a SIEM. A gateway can answer 503 for a request its service did process, so an operator for whom one duplicate matters sets `max_retries: 0`. A classifier is called with `POST` and is safe to send twice, so its operator sets `idempotent: true` and gets a retry on a 502 or 504 as well.

## Configuring endpoints

### In a sidecar

A new `endpoints` key in the `server` stanza of the sidecar's configuration file (`ServerSettings` in `sidecar/_serve.py`), beside `model_roles`:

``` yaml
sentinel:
  name: risk_rules/domain_check
server:
  port: 8900
  model_roles:
    monitor: anthropic/claude-haiku-4-5
  endpoints:
    classifier:
      url: https://classifier.internal/v1/score
      headers:
        authorization: "Bearer ${CLASSIFIER_KEY}"
      timeout: 5
      idempotent: true
    siem: https://siem.internal/events
```

It is set in the file only, and it is a mapping, not the path of another file. There is no command-line option, because a nested mapping does not fit one. A `server` stanza that is refused gives an error that does not show the values it was given, for any key, so that a header's value cannot appear in it. `sentinel serve` hands every other key of the stanza to click as the default of the command-line option of its name (`default_map`), which has no place for a key with no option. So `endpoints` is taken out of those defaults, kept on the command's context as the file is read, and handed to the host directly.

### In an eval

Endpoints are given beside `model_roles`, and work as model roles do. That keeps what a monitor does (the sentinel configuration, which is versioned with the monitor) apart from where a deployment sends it, which differs between development and production.

``` python
from inspect_sentinel import SentinelEndpoint

Task(..., sentinel=..., sentinel_endpoints={
    "classifier": "https://classifier.internal/v1/score",
    "siem": SentinelEndpoint(
        url="https://siem.internal/events",
        headers={"authorization": "Bearer ${SIEM_TOKEN}"},
    ),
})

eval(task, sentinel_endpoints="endpoints.yaml")
```

``` bash
inspect eval task.py --sentinel sentinel.yaml --sentinel-endpoints endpoints.yaml
```

- `eval()`'s endpoints are merged with the task's by name, and `eval()`'s wins on a clash, as `_merge_model_roles` does for model roles.
- `Task`, `eval()` and `eval_set()` take `sentinel_endpoints` beside `sentinel`, and the `inspect eval` and `eval-set` commands take `--sentinel-endpoints`. `eval_retry()` and `eval-retry` take them too, though they take no `sentinel` and read it from the log: they already take `model_roles` and `sentinel_proxy` on the same footing.
- A retried eval reads its endpoints from the log and replaces each `${NAME}` from its own environment. The log holds no header values, so the caller gives the headers again through `eval_retry(sentinel_endpoints=...)`, as `_fill_model_roles` refills a model role's redacted credentials. An endpoint the caller gives replaces the logged one of that name whole. A logged endpoint that had headers, and that the caller does not give, fails the retry at its start, naming the endpoint and the headers, so that it is never called without its credentials. An endpoint on a task that the retry reloads is replaced whole by the logged or given endpoint of the same name, so it takes part only under a name the log does not have, such as one added to the task's code since the first run.

inspect_ai imports inspect_sentinel only when a sentinel is in use, and `import inspect_ai` must keep working without it. So:

- inspect_ai's signatures declare the parameter with a type of their own, as `_sentinel/_config.py` does for `Sentinels`.
- The argument and the `--sentinel-endpoints` file become inspect_sentinel's type only after `_require_sentinel()`, where the sentinel configuration is resolved today.
- What the log records is a plain inspect_ai type, so that a log loads without inspect_sentinel.

### Names

| where | name |
|---|---|
| the sidecar's configuration | `endpoints` |
| `replay_monitor()`, `as_scanner()` | `endpoints` |
| `Task()`, `eval()`, `eval_set()`, `eval_retry()` | `sentinel_endpoints` |
| the command line | `--sentinel-endpoints` |
| `EvalSpec` | `sentinel_endpoints` |
| `SentinelEvent` | `fetches` |

inspect_ai's names carry the `sentinel_` prefix because there a bare `endpoints` could be read as a model provider's address, and the log's other sentinel fields are prefixed (`sentinel`, `sentinel_proxy`, `sentinel_stats`).

## What is recorded

Two things: the endpoints that were configured, and each call that was made. A request's and a response's body, headers and query parameters are not recorded. The request is built from a step the log already holds, and a response may hold something the service did not mean to be kept.

### The configuration

Recorded once, where each host already records what it runs. For each endpoint: its name, its `url` as written, `methods`, `timeout`, `max_retries`, `idempotent`, and the names of its headers.

- **A sidecar** writes it in the `start` entry of its record log, as `endpoints`, beside `sentinel_config`.
- **An eval** writes it in the eval log, as `EvalSpec.sentinel_endpoints`, beside `model_roles`.

These are the endpoints of the eval's own host. Where a sidecar judged the eval's model calls, the sidecar's endpoints are in the sidecar's record log and not in the eval log, though the eval log's `SentinelEvent.fetches` name them.

### Each call

| field | meaning |
|---|---|
| `endpoint` | The name the monitor asked for. |
| `method` | The method. |
| `status` | The status returned. None where `fetch` raised. |
| `error` | The `FetchError`'s `kind`, where `fetch` raised, or `cancelled` where the call was cancelled before it ended, as when a sibling decided `terminate`. |
| `attempts` | How many times the request was sent. 0 for an unknown endpoint or a method not allowed, and 0 for a call that was cancelled, because `Host.fetch` cannot know how many times the host sent it. |
| `time` | How long the call took, in seconds, with its retries and waits. |

A call is recorded with the monitor or protocol function that made it, as that function's times already are. `Host.fetch`, which is the same code for every host, notes each call against the function that is running. The runner hands a function's calls to the recorder with its times (`FunctionTimes`), so a recorder that takes times receives them without a new method. A monitor that fails still has its calls recorded, with its `failed` record, and a function that is cancelled has its calls recorded with the `cancelled` record. A function that returns None after making calls has an `abstained` record that carries them. A failure is recorded only for a monitor: a protocol that raises, or returns something other than a decision or None, makes no record, and neither does a monitor that reaches a limit (`LimitExceededError`), so their calls are recorded nowhere. A call whose host raises anything but `FetchError`, or a cancellation, such as a `ValueError` for a header that cannot be sent, leaves no record.

- A call is noted against the innermost function running, and not against the protocols around it.
- A function's calls go with the first record made of that function's run. A later record of the same run, such as a `superseded` one or a final decision recorded again at the root, carries none, so that no call is counted twice. The calls are handed over once, with the first times computed for that run.
- A `cancelled` or `bypassed` record, which spans an instance's functions, carries the calls of all of them.
- A function that returns None and made at least one call has a record of its own, `abstained`, which carries its calls and no report. One that returns None and made no call makes no record, as before. So a monitor that posts each step to a service and reports nothing still shows where it sent data, under `observe_only()` too, and each function's calls are with its own record, never with the record of the protocol that ran it.
- `abstained` is a method of its own, on an optional protocol, `AbstainedRecorder`, beside `TimedRecorder`. Adding it to `Recorder` or `TimedRecorder` would make a recorder written before it, as a released inspect_ai's, fail the `isinstance` check that tells the runner what it can call. The runner calls `abstained` only on a recorder that has it and takes times. With any other recorder, the calls of a function that returns None are not recorded.
- The record names the instance and the function, as `Reported.function` does. Its report family is its factory's, `observation` for a monitor and `decision` for a protocol, as inspect_ai's own recorder gives a `cancelled` record's.
- A call that raised `ValueError` was never made, and is not recorded.
- A `fetch` made when no function is running, as from a task that outlived its function, raises as `Host.score` does there.
- The replay's recorder takes times, as the runner's recorders do.

- **A sidecar** writes them as `fetches` in the function's `record` entry of the record log, and in the record that `request_result` returns to an eval. An older inspect_ai ignores the new key. Where the sidecar returns an eval only the step's decision (`--withhold-results`), the eval gets no calls, and they are in the record log alone.
- **A sidecar's `abstained` record** is a `record` entry of the record log with `status` `abstained`, its `kind`, `function`, times and `fetches`, and no report. An eval is sent it too, as a record of kind `abstained` with its `family` (`observation` or `decision`, its factory's), and writes it as an `abstained` sentinel event. An inspect_ai from before `fetch` reads a record kind it does not know as an observation with no suspicion and fails to log it; the sidecar has had no users, so no such pairing is kept working.
- **An eval** writes them as `SentinelEvent.fetches`, whether the monitor ran in the eval or in a sidecar.
- **An eval** writes a `SentinelEvent` with status `abstained`, the calls in `fetches`, and no report. The event names no function: an Inspect from before this status reads a status it does not know as recording no report and refuses a function on it, so a function-less event is one it can still read. inspect_ai's recorder gains the method in the same release that gains `fetch`.
- **A replay** returns them in `ReplayReport.fetches`, every call made at the step that a record carries, those of a function that returned None included. They are grouped by the record that carries them, each record's calls in the order made, and are not in the order made overall: where monitors run concurrently, each monitor's calls stay together, in the order the monitors report, and are not interleaved by when each call was made.

### The eval log's types

Two additions to inspect_ai's log, both optional, so that existing logs load unchanged:

``` python
class EvalSpec(BaseModel):
    ...
    sentinel_endpoints: dict[str, SentinelEndpointConfig] | None = None


class SentinelEndpointConfig(BaseModel):
    url: str                  # as written, with ${NAME} not replaced
    methods: list[str]
    timeout: float
    max_retries: int
    idempotent: bool
    headers: list[str]        # names only


class SentinelEvent(BaseEvent):
    ...
    fetches: list[SentinelFetch] | None = None


class SentinelFetch(BaseModel):
    endpoint: str
    method: str
    status: int | None = None
    error: str | None = None
    attempts: int
    time: float
```

Nothing else in the log changes:

- `EvalConfig` keeps the sentinel configuration where it is.
- `EvalSample` and its summary get no new field. A sample's calls are found through its events.
- No new event type is added. A new one would have to be handled by the viewer, by Scout and by everything else that reads a transcript.
- `sentinel_stats` is unchanged. Counting calls there can be added later.

The viewer does not show the new fields until it is updated. They are in the log, and readable from Python, from the start.

A sidecar's model calls are recorded once for the step (`SentinelEvent.remote.models`). A sidecar's `fetch` calls are recorded for the function that made them, as an eval's are, so that the two read the same.

## Replay

A replay can `fetch`. Scoring a step with a classifier is a main use of `fetch`, and replaying that monitor over stored transcripts is how its threshold is calibrated, so a replay has to reach the classifier.

A replay calls only the endpoints that the person running it names:

``` python
replay_monitor(sentinel, steps, endpoints={"classifier": "https://classifier.internal/v1/score"})
as_scanner(sentinel, endpoints="endpoints.yaml")
```

An endpoint named there is called live, as a replay calls a model live. With none given, which is the default, every `fetch` raises `FetchError` for an unknown endpoint. A monitor that lets it propagate is recorded as failed. A protocol that lets it propagate fails the replay, as any protocol's error does.

The default is no endpoints so that a replay never writes by accident. A monitor that posts each step to a SIEM would otherwise post every replayed step again, with real credentials. Someone replaying a monitor that reads from a classifier gives the classifier's endpoint and leaves the sink out.

Because responses are not recorded, a replayed decision can differ from the live one where the service's answer has changed. That is already true of a replayed model call.

### What Scout saves

Scout saves a scanner's arguments with the scan, so that the scan can be resumed and run in other processes.

- A file's path is saved as a path, made absolute so that another process reads the same file.
- A mapping is saved as written, before `${NAME}` is replaced. A key written as `${NAME}` is not saved. A key typed out in a header is.

The scanner's documentation says to write a key as `${NAME}`, or to give a file.

## Versions and release order

The work spans two repositories, which depend on each other in a fixed way: inspect_sentinel requires inspect-ai, and inspect_ai imports inspect_sentinel only when a sentinel is in use. The shared code lives in inspect_sentinel, and inspect_ai imports it from `inspect_sentinel._integration`, where it already imports `HostContext` and `run_sentinel`.

- **inspect_sentinel releases first.** A new inspect_sentinel can then run with an inspect_ai that has no `fetch` yet, since inspect_sentinel's floor allows it. There `Host.fetch` raises `FetchError` with the kind `unsupported`.
- **inspect_ai follows.** The PR that adds its `fetch` raises its inspect_sentinel floor, both `SENTINEL_MIN_VERSION` and the `dev` extra, and moves its `uv.lock`. `_require_sentinel()` then refuses an older inspect_sentinel.
- **Have the inspect_ai PR ready before inspect_sentinel is released.** `fetch` is a required member of `HostNative`, as `input_budget` and `count_tokens` became (#156; there inspect_ai's side merged first, which is not possible here, since inspect_ai's side needs the shared code). inspect_ai's `_HostNative` is a plain class that is checked against `HostNative` where it is passed to `HostContext`. Dependabot proposes inspect_ai's lock bump the day after a release, and that bump fails inspect_ai's type check there, and holds up the other packages in its group, until inspect_ai's host has `fetch`.
- inspect_sentinel's dependency on inspect-ai stays a PyPI floor, never a git reference (AGENTS.md).

## What lands, in order

1. **inspect_sentinel: the contract, the sidecar and replay.** Built.
   - `fetch` on `HostNative` and `Host`, with `HostResponse` and `FetchError`
   - `SentinelEndpoint`, `HostEndpoints` and reading an endpoints file
   - each call noted against its function, and handed to the recorder
   - `SidecarHost.fetch`, `RunHost.fetch`, and `endpoints` in the `server` stanza
   - the record log's `endpoints` and `fetches`, and `fetches` in what `request_result` returns
   - `endpoints` on `replay_monitor()` and `as_scanner()`, and `ReplayReport.fetches`
2. **inspect_ai: the eval's host.** Built.
   - `_HostNative.fetch`
   - `sentinel_endpoints` on `Task`, `eval()`, `eval_set()` and `eval_retry()`, and `--sentinel-endpoints` on their commands
   - `EvalSpec.sentinel_endpoints` and `SentinelEvent.fetches`, written for a monitor in the eval and read from a sidecar's records
   - the raised floor and the lock bump
3. **inspect_sentinel: the docs,** once its inspect-ai floor includes PR 2.
   - the user docs under `docs/`
   - the inspect_ai release named in the `unsupported` error
   - the "fetch is planned" wording in the other design documents
   - the limits listed for portable monitors

## Testing

Each host is tested against a real local HTTP server, not a mocked client, through `context.host.fetch` from a monitor.

**The call**

- the operator's headers reach the server, and a monitor's header of the same name does not
- `params` join a query the URL already has, and a name the URL already has is refused
- a monitor's `timeout` shortens the limit and cannot extend it
- a 404 and a 500 are returned, not raised
- a redirect is returned, and the server it points to sees nothing
- a body that is not JSON has `text`, and its `json()` raises
- a body over the size limit raises

**Retries**

- each row of the retry table, with `idempotent` set and not, with the attempts counted at the server
- retries stop at `max_retries`, and the last response is returned
- `Retry-After` sets the wait
- a retry whose wait would pass the time limit is not made
- an attempt that hangs raises at the time limit and is not retried

**Credentials**

- a `${NAME}` that is not set fails the start
- a `${NAME}` in a `url` reaches the server replaced, and is shown as written in an error and in each record
- a failed call's error holds no credential, in its message or in an exception attached to it, for a connection that fails and for a header the client refuses
- a header's value with a line break fails the start, and the message does not show it
- nothing logged during a call shows a `${NAME}`'s value
- no record holds a header's value

**Hosts**

- an unknown endpoint raises, and the monitor is recorded as failed
- a host with no `fetch` raises the `unsupported` error
- a sidecar with no endpoints starts, and reads its endpoints from the `server` stanza when it has them
- a replay with no endpoints raises on `fetch`, and with one named calls it, from a file and from a mapping
- a scan saves `${NAME}` and not its value

**Records**

- the record log's `start` entry holds the endpoints, and a function's `record` entry holds its calls
- an eval is returned the calls with the record that made them
- a function that fails has its calls recorded, and one that is cancelled during a call has it recorded as `cancelled`
- a call made by a monitor under a protocol is recorded once, with the monitor
- a function that returns None after a call has an `abstained` record with only its own calls, under `observe_only()` and nested in a protocol that returns None; one that made no call has no record; a recorder without `abstained` records nothing and does not fail

## Decisions

Taken with the maintainer on 2026-12-11.

| decision | reason |
|---|---|
| Endpoints are configured beside `model_roles`, not in the sentinel configuration. | What a monitor does is versioned with the monitor. Where it sends data belongs to the deployment. |
| The host retries; a monitor has no retry argument. | A portable monitor cannot wait between tries, because `Host` has no `sleep`. The operator owns how long a step waits. Each argument is a commitment in inspect_sentinel, in inspect_ai and later in the WASM interface, and one can be added later but not removed. |
| An operator sets `max_retries` and `idempotent`, and nothing else about retries. | The time limit already bounds the wait. Whether a call is safe to send twice is a fact about the endpoint. |
| A status is returned, not raised, after retries too. | The monitor decides what a status means. |
| The shared HTTP code lives in inspect_sentinel. | The sidecar needs it without waiting for an inspect_ai release, and it is policy for `fetch`, not general HTTP. inspect_ai's `_util/httpx.py` decides a retry from the exception alone, with no notion of method. |
| `fetch` is a required member of `HostNative`. | As `input_budget` and `count_tokens` are. The cost is the release order above. |
| A monitor may set headers, and there is no list of header names an operator allows. | A header's name comes from the monitor's code, which the operator chose to run, and not from text the agent wrote. An allowlist can be added to an endpoint later if a deployment needs one. |
| Endpoints are a file's path or a mapping, everywhere. | As `sentinel=` is. |
| A replay calls only the endpoints it is given, and calls them live. | A replay has to reach a classifier, and must not write to a sink by accident. |
| The configuration and each call are recorded; bodies are not. | An operator needs to see where a monitor sent data. What is safe to keep of a response is not yet decided. |
| A call is recorded with the function that made it. | More exact than once for the step, and the same for an eval and a sidecar. |
| A function that returns None after a call has an `abstained` record, through an optional `AbstainedRecorder`. | A monitor that only sends data would otherwise leave its calls unrecorded, as under `observe_only()`. Moving them to the record of the function above put them on the wrong function and still lost them where every function returned None. A separate protocol keeps a released inspect_ai's recorder a `TimedRecorder`. |
| inspect_ai's names carry `sentinel_`. | A bare `endpoints` is ambiguous there. If named endpoints become a general Inspect feature, the name is revisited before the log's field is relied on. |
| Three PRs. | The sidecar's half ships alone, and the docs wait for the inspect_ai release they describe. |

## Open questions

- **A limit on calls at once.** A judge model's connection pool has `max_connections`; an endpoint has nothing like it. A classifier with limited capacity, called by a replay over many transcripts, may need one, so that calls queue and do not fail on a 429 once the retries are used up. It waits on knowing how the first such classifier is served.
- **A time limit for one attempt.** An `attempt_timeout` on the endpoint, as `GenerateConfig` has for a model call, would let a slow answer be retried.
- **Recording a response.** Open question 7 of the deployment doc. A replay could then answer from the record and not call the service.
- **Counting calls in `sentinel_stats`.**
- **Showing calls in the viewer.**

## Left to the builder

All three were decided in building item 1:

- The names of the new modules. The endpoint code is `_endpoints.py`, and the times code that notes a function's calls is `_times.py`.
- How the sidecar's JSON schema file for the endpoint for evals takes the new field. `fetches` is not a new field of the schema. It is described in the `recorded` field's description, and the schema file is regenerated from it.
- Whether the record log's version changes for fields that are only added. It does not.
