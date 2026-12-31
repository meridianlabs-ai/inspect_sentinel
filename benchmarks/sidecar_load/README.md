# Sidecar load test

Our own measurement of how a sidecar copes with many agent model calls at once. It is internal: it is not part of the package, and CI does not run it. The figures in [design/sidecar.md](../../design/sidecar.md), section 10, and on the docs page [Timeouts and Concurrency](../../docs/timeouts-concurrency.qmd) come from it. Run it again before changing the defaults of `--max-agent-calls` or `adaptive_connections`, or after a change to how the sidecar reads or judges traffic.

Nothing is spent: the judge model is a stand-in that answers after a fixed delay, so no provider is called and no rate limit is reached.

## Running it

Set up the development environment as `CONTRIBUTING.md` describes. Then, from the repository root:

``` bash
python -m benchmarks.sidecar_load --clients 50 200 --judge-delay 3
```

It takes about a minute for each number of clients, after a 20 second warm-up. It prints a table, and writes `summary.md`, `results.json` and each process's log to `benchmarks/sidecar_load/results/`.

| Option | What it sets | Default |
|---|---|---|
| `--clients` | How many clients send calls at once. Each number given is measured in turn. | 50 200 |
| `--seconds` | How long each measurement lasts. | 60 |
| `--judge-delay` | How long the stand-in judge model takes over each call, in seconds. | 3 |
| `--max-agent-calls` | The sidecar's `--max-agent-calls`. | the sidecar's own |
| `--adaptive-connections` | The most connections a judge model's pool adapts up to, as the sidecar's `generate_config`. | the sidecar's own |
| `--tool-calls` | The tool calls in each reply. | 2 |
| `--warm-up` | How long five clients send calls first, so that the judge model's pool has grown. | 20 |
| `--clients-per-run` | How many clients are agents of one run, as a sample's subagents are. | each call a run of its own |

## What it runs

Three kinds of process, so that the sidecar has a core to itself:

- **The sidecar** (`sidecar.py`), with a sentinel of two monitors under `threshold()`. Each monitor (`monitors.py`) calls `context.host.score()` for each tool call, as `examples/llm_suspicion.py` does.
- **The stand-in judge model** (`judge.py`), an OpenAI Chat Completions server that answers each call after the delay with the tool call `score()` asks for.
- **The clients** (`clients.py`), in the command's own process. Each sends one agent model call after another to the endpoint for proxies, as a proxy hook does: a `judge_request` with a fresh ten-turn conversation, then a `judge_reply` whose turn makes the tool calls. So each agent call has four judge model calls by default. A request refused with a 429 is sent again after the refusal's `retry_after`, twice at most, as a provider's SDK does by default. A call refused a third time is given up on.

By default each call is a run of its own, so no two calls share anything the sidecar keeps. That measures how many calls a sidecar takes at once, and not what calls of one run cost each other. With `--clients-per-run`, the sidecar names a request's run by a header (`agent_session_header`), and the clients are agents of shared runs, that many to a run. Each client then keeps one conversation, which each call whose reply is passed adds a turn to, as a subagent's does. So `--clients 8 --clients-per-run 8` is one run with eight agents, and `--clients 48 --clients-per-run 8` is six such runs.

## Reading the table

- **Completed agent calls/s** and the **agent-call times** are of calls whose reply was judged. A call's time runs from its first request, so it includes any wait after a busy refusal.
- **Refused as busy** is how many times a request got a 429, and **given up as busy** the calls refused three times in a row, which a provider's SDK then fails. With the sidecar's own limit, more clients than the limit show here, not as longer times.
- A measurement ends when the calls begun within `--seconds` have finished, so its rates are over that whole time.
- **Judge calls/s** and the **most judge calls at once** are the stand-in's own counts. The most at once is what the judge model's connection pool allowed.
- **Sidecar CPU** is of one core, as `ps` reports it. Near 100, the sidecar's one core is the limit.
