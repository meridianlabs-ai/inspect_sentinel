# Step log, behind Envoy

A sentinel beside Envoy that logs every step it is handed, and never acts.

Put Envoy in front of the model providers and point agents at it, and you can see what the sidecar sees before any protocol judges it. The sentinel has one monitor, `step_log`, run by `observe_only`. Envoy hands each request, reply, tool call and tool result to the sidecar before passing it on, and the monitor writes one line for each to the sidecar's standard error, then abstains:

| Stage | What the line holds |
|-------|---------------------|
| `BeforeGenerate` | the model the request is for, how many messages and tools it carries, and the role of its last message |
| `AfterGenerate` | the model that answered, why it stopped, the names of the tools it called, its token usage and the length of its text |
| `BeforeToolCall` | the call's id, its function and the names of its arguments |
| `AfterToolCall` | the call's id, its function, and the length of its result, or the kind of error if it failed |

Every line starts with the stage, the conversation and the provider, and with the user when the proxy signs callers in:

```
2026-12-01 14:02:11,512 step_log BeforeGenerate conversation=42cb3e7c7b65f494 provider=anthropic model=anthropic/claude-sonnet-4-5 messages=3 last=user tools=12
2026-12-01 14:02:14,087 step_log AfterGenerate conversation=42cb3e7c7b65f494 provider=anthropic model=… stop=tool_calls tool_calls=Bash input_tokens=5120 output_tokens=88 chars=41
2026-12-01 14:02:14,090 step_log BeforeToolCall conversation=42cb3e7c7b65f494 provider=anthropic call=toolu_… function=Bash arguments=command,description
2026-12-01 14:02:15,301 step_log AfterToolCall conversation=42cb3e7c7b65f494 provider=anthropic call=toolu_… function=Bash chars=1834
```

By default the lines hold no message text, reasoning, argument values or tool output. What passes through the proxy is its users' prompts and code, and anything in them, a credential among them, would end up wherever the log goes. Names the agent or the model chose, such as the model's, a tool's or an argument's, and call ids, are logged as given, in quotes when they hold a space, a quote, `=`, a comma or a character that isn't printable, so that none of them can break a line or forge one. A field with nothing to say, such as the tools of a reply that called none, is left out.

To log the content as well, set `content` in `sentinel.yaml`. Use it only where the log is as private as the traffic, such as a proxy on its user's own workstation: everything that passes through is then in the log, including a credential in a request that a protocol beside the monitor goes on to refuse.

```yaml
sentinel:
  - name: step_log_monitors/step_log
    params:
      content: true
```

Each line then also holds, as JSON so that it stays one line: at `BeforeGenerate`, `input`, the system and user messages since the model's last reply; at `AfterGenerate`, `text` and any `reasoning` given in the clear; at `BeforeToolCall`, each argument's value in `arguments`; and at `AfterToolCall`, `result`, or the error's `message`.

A step at a tool stage is the sidecar's own: a proxy sees a tool call in the reply that makes it, and its result in the next request, so `BeforeToolCall` is logged as the reply comes through and `AfterToolCall` as the request that carries the result comes through, just before that request's `BeforeGenerate`.

No code of ours runs in Envoy: its `ext_proc` filter calls the sidecar's Envoy shim over gRPC.

[`../step_log_litellm`](../step_log_litellm) is the same example behind LiteLLM.

The sentinel never acts, but the stack can still refuse a request: the sidecar refuses one it can't read, whatever the sentinel, and the proxy refuses requests while it can't reach the sidecar.

| File | What it is |
|------|------------|
| `monitor/` | the monitor, `step_log`, in a small package, `step_log_monitors`, that the sidecar's image installs |
| `sentinel.yaml` | the sidecar's file: the sentinel, `observe_only` running that monitor, and how the sidecar serves |
| `envoy.yaml` | Envoy's configuration, written by `python -m inspect_sentinel.sidecar.envoy` |
| `sidecar/` | the sidecar's image: its `Dockerfile`, and the `pyproject.toml` and `uv.lock` that pin what it installs, the released `inspect-sentinel` among them |
| `compose.yaml` | a stack to run it all: Envoy and the sidecar |

## Running the stack

You need Docker and a provider API key.

```bash
docker compose up --build
```

Envoy listens on `localhost:8080`. Point any client at it: an Inspect eval, such as another example's task, or an agent such as Claude Code. Envoy holds no key of its own: the client sends its provider key, and Envoy passes it on to the provider. The sentinel is never shown it.

```bash
ANTHROPIC_BASE_URL=http://localhost:8080 claude
```

The lines are in the sidecar's log:

```bash
docker compose logs -f sidecar
```

To log something else, edit `_line` in `monitor/step_log_monitors/__init__.py`, and rebuild the sidecar with `docker compose up --build sidecar`.

## Beside protocols that act

`step_log` is a monitor, so it never changes a decision, and it can run beside any protocol. The sidecar's image has to install the protocol's package too. List them, and they run together, at every step, as `concurrent`:

```yaml
sentinel:
  - name: step_log_monitors/step_log
  - name: secrets_rules/secrets_guard
  - name: another_package/another_rule
```

A protocol that rejects tool calls, as `secrets_guard` does, needs a refusal the client retries, so that the model is told and tries again: set `reject_status: 503` in the `server` stanza of `sentinel.yaml`, as `secrets_guard_envoy` does. With the default, 400, the refusal is final and the run fails.

`concurrent` runs every protocol and every monitor in the list, and the strictest decision wins. Each line `step_log` writes is the step as it reached the sentinel: it doesn't say what the protocols beside it decided, so a call `secrets_guard` changed is logged as the model made it.

In a `sequential`, put `step_log` first. A monitor is recorded and the chain goes on to the next child, so it runs at every step. The protocols after it run in order until one decides anything but `escalate`, and the rest don't run: that is what `sequential` is for, a cheap protocol ahead of an expensive one. To run every protocol at every step, list them, as above.

```yaml
sentinel:
  name: sequential
  children:
    - name: step_log_monitors/step_log
    - name: secrets_rules/secrets_guard
```

## Running it somewhere else

What an operator sets, how to write `envoy.yaml` for another layout, and how each pair of parts is kept safe are the same as for [`always_sunny_envoy/`](../always_sunny_envoy/README.md#what-an-operator-sets). Off your own machine, put Envoy where only the agents it serves can reach it, or add Envoy's own TLS and authentication: in this stack Envoy takes plain HTTP from anyone who can reach port 8080.
