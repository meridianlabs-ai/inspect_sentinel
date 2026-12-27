# Inspect Sentinel

Monitors and control protocols that watch agents and intervene in their execution.

A **monitor** observes a step of an agent's execution and reports a suspicion score; it never acts. A **protocol** decides what happens at that step, optionally after consulting monitors, and a protocol with no monitors is a rule. Both run at four stages: before and after each call to the agent's model, and before and after each tool call. The same monitor runs inside an Inspect eval, offline over recorded transcripts with Inspect Scout for validation and calibration, and in a sidecar beside a model proxy (Envoy or LiteLLM), which judges the traffic of an Inspect eval or of an agent running without one.

```bash
pip install inspect-sentinel
```

It requires Python 3.11 or later and `inspect-ai` 0.3.295 or later. The sidecar needs the `sidecar` extra and the extra for each provider whose traffic it reads (`pip install "inspect-sentinel[sidecar,anthropic,openai]"`), and the `envoy` extra behind Envoy. The LiteLLM guardrail is its own package, in [`src/proxies/litellm`](src/proxies/litellm/).

The package is under active design. The design documents are in [`design/`](design/); start with [`sentinel-overview.md`](design/sentinel-overview.md).

Runnable examples are in [`examples/`](examples/).

Documentation: <https://meridianlabs-ai.github.io/inspect_sentinel>.
