# Inspect Sentinel guardrail for LiteLLM

A guardrail for the LiteLLM proxy. LiteLLM runs the guardrail, and the guardrail calls a remote [Inspect Sentinel](https://github.com/meridianlabs-ai/inspect_sentinel) server over HTTPS and applies its answer: pass, replace or refuse.

Inspect Sentinel does not run in LiteLLM. Only this guardrail does. It needs only LiteLLM and what LiteLLM's proxy already has.

## Using it

Install it into LiteLLM's image:

```bash
pip install inspect_sentinel_litellm
```

Then add it to LiteLLM's config:

```yaml
guardrails:
  - guardrail_name: inspect-sentinel
    litellm_params:
      guardrail: inspect_sentinel_litellm.LiteLLMGuardrail
      mode: [pre_call, post_call]
      default_on: true
      api_base: https://<sentinel host>:8900
```

| Setting | Meaning |
| --- | --- |
| `api_base` | the sentinel server's address. The sentinel server listens on port 8900 unless it is started with another |
| `mode` | both `pre_call` and `post_call`. A sentinel judges the tool calls in a reply, so the guardrail has to be shown replies as well as requests |
| `default_on` | `true` to judge every request. Without it, LiteLLM judges only a request or a key that names the guardrail |
| `unreachable_fallback` | optional: `fail_closed` refuses a call when the sentinel server gives no usable answer, and `fail_open` lets it through. A replaced request that LiteLLM can't take counts as no usable answer, and with `fail_open` its reply goes on unjudged. `fail_closed` unless set |
| `timeout` | optional: how many seconds the sentinel server may take to answer. For a streamed reply, it counts from when the sentinel server has the whole reply, so neither a slow provider nor a caller slow to read is held to it. No limit unless set, because a sentinel may ask a person |
| `sentinel_headers` | optional: request headers to show the sentinel besides Inspect's own, as a list of names, or prefixes ending in `*`. `sidecar_headers`, its name before 0.5.0, is still read for one release, with a warning |
| `max_reply_bytes` | optional: the largest reply that is held to be judged. 32 MiB unless set |

An older LiteLLM loads a guardrail only from a file beside its config, and stops with `Could not find module file`. There, put this one line in a file named `sentinel_guardrail.py` beside the config, and name the class as `sentinel_guardrail.LiteLLMGuardrail`:

```python
from inspect_sentinel_litellm import LiteLLMGuardrail as LiteLLMGuardrail
```

## What it reads

Requests to LiteLLM's `/v1/messages`, `/chat/completions`, `/responses` and `/responses/compact` routes, and their replies, streamed or not. A request to another route goes on unread.

A request on those routes is refused, whatever `unreachable_fallback` says, when it sets a field that LiteLLM rewrites the request from after the sentinel server has judged it, since the provider would be sent something the sentinel server never saw. These are `extra_body`, which the provider's SDK merges over the request; `ensure_alternating_roles` and the continue messages it inserts; the fields that load a stored prompt, such as `prompt_id`; `litellm_system_prompt`; the custom prompt template fields, such as `roles` and `final_prompt_value`; and `supports_system_message`. A client that calls through a provider's SDK sends none of them: the SDK merges its own `extra_body` into the request before sending it. A deployment that relies on LiteLLM's prompt management can't use it through the guardrail. The list is kept by hand for the LiteLLM versions the guardrail is tested with, named under [What LiteLLM decides](#what-litellm-decides).

A request with an MCP tool that LiteLLM's own MCP gateway would run is refused too, whatever `unreachable_fallback` says. LiteLLM runs the model's calls to such a tool itself, and sends the provider follow-up requests that no guardrail is shown. The guardrail asks LiteLLM's own test, so it refuses what the installed LiteLLM would hand to its gateway: a `server_url` of `litellm_proxy`, or one ending in `/mcp/<name>`. An MCP tool that the provider calls itself goes to the sentinel server as usual.

A streamed reply is handed to the sentinel server as LiteLLM yields it, and the caller is sent what the sentinel server releases. By default the sentinel server holds the whole reply until it is judged, so a reply that is refused is refused before any of it has gone out. A sentinel server started with `--stream-release early` releases the text and reasoning before the turn's first tool call as they arrive, and the rest of the turn once it is judged; a reply refused after some of it has gone out ends with an error event that the provider's SDK raises on. `unreachable_fallback` decides what happens when the sentinel server gives no usable answer, or doesn't judge the reply, only while none of the reply has gone out, keepalives aside; after that, the reply ends with an error event. While the turn is held, the sentinel server sends a keepalive the caller's SDK skips, so that a quiet connection isn't closed. LiteLLM 1.83 can't pass one on for `/chat/completions` or `/responses`, so with that version only `/v1/messages` replies get them. A stream that answers a request for a whole reply, or one that left `stream` out, is held whole with no keepalives, and is unreadable once it has ended (below).

The guardrail begins handing a streamed reply over once its first chunk has come, because LiteLLM has the provider's headers only then. A provider can be silent for a long time before that chunk, so where the sentinel server said it will release the reply early and the route can carry a keepalive, the guardrail waits 5 seconds for it. It then begins handing the reply over without it, and the sentinel server's keepalives reach the caller while the provider is silent.

- **How the guardrail knows:** the sentinel server says how it will release a request's reply when it lets the request through, as `release` in its answer to `judge_request`: `whole` or `early`. It says `early` only when it was started with `--stream-release early` and the request asked for a stream and is not a compaction. A sentinel server that doesn't say, such as an earlier version, is taken to hold replies whole, and the guardrail then waits for the first chunk however long it takes.
- **What a reply begun this way lacks:** the provider's headers, where LiteLLM doesn't have them yet. That is so for a provider LiteLLM calls only when the stream is first read.

## What it sends

Each request and each reply that isn't streamed is one JSON-RPC 2.0 call to the sentinel server, `judge_request` or `judge_reply`. A streamed reply is a reply stream: `begin_reply`, a `reply_chunk` call for what has arrived each time the last one is answered, and `end_reply`, while a `next_release` call waits beside them for what to send the caller. A call carries the route's format, the model's name in LiteLLM, the user's id, the request's or the reply's body, and some of the request's headers:

- An Inspect eval's own two, `x-inspect-context` and `x-irid`, which say which sample a request is for. The guardrail passes them on without reading them, and removes them from what LiteLLM sends the provider.
- Any listed in `sentinel_headers`.
- The caller's SDK headers that say how long it waits and how often it has tried: `x-stainless-timeout`, `x-stainless-read-timeout` and `x-stainless-retry-count`. They go in a field of their own, `sdk_headers`, whatever `sentinel_headers` lists, so that the sentinel server judges a call for no longer than its caller waits. The sentinel is shown them only if `sentinel_headers` lists them too.

A call never carries a credential, and it leaves out the notes LiteLLM keeps on the caller.

Each exchange has an `id` the guardrail makes, a fresh UUID, and not LiteLLM's call id, which a caller can set. The guardrail writes it into LiteLLM's `spend_logs_metadata`, under `inspect_sentinel_id`, in `litellm_metadata` on a route that has it and in `metadata` on the others, keeping whatever else the caller put there and replacing a value the caller set under that name. The guardrail writes it before anything else, so a request it refuses itself carries it too. LiteLLM's logging callbacks then carry it for every call on a route the guardrail judges, and its spend logs for every such call but one refused on `/v1/messages`, whose spend-log row LiteLLM builds from `metadata` alone. `judge_request` also carries LiteLLM's call id, as `proxy_call_id`, which a sentinel server older than that field ignores. The sentinel server's [record log](https://meridianlabs-ai.github.io/inspect_sentinel/logging.html) holds both, so that a reader can find each call in LiteLLM's own logs ([Matching the Proxy's Log](https://meridianlabs-ai.github.io/inspect_sentinel/proxies.html#matching-the-proxys-log)).

A reply also carries the headers the provider sent with it, where LiteLLM kept them. On `/chat/completions` and `/responses` it keeps them with the reply or the stream, and on `/v1/messages` with its log of the call when Anthropic's own API served it. A stream that another callback has wrapped first carries none on the OpenAI routes. They never include a cookie, a credential or one of LiteLLM's own headers. The sentinel server keeps them with the reply of a model call that waited for a person, which an Inspect eval then reads as the provider's own.

The sentinel server reads each reply the way the caller's request asked for it: as a stream when the request has `stream: true`, and whole when `stream` is false, null or absent. A compaction, a request to `/responses/compact`, is the exception: its reply is always read whole, whichever mode its `stream` asks for. The sentinel server refuses a request that has any other `stream`, unless it has already failed to read the request for another reason. A reply that comes in the other mode is unreadable, so `unreachable_fallback` decides (above): the call is refused unless it is `fail_open`. A model with `stream: true` in its `litellm_params` makes LiteLLM send a stream to a caller that left `stream` out of a `/v1/messages` or `/responses` request. That reply is unreadable, because the caller reads it whole. So leave `stream` off the model, or have callers send `stream` themselves.

A request that the sentinel server let through and that then came to an error is told to the sentinel server as well, as a `judge_reply` with the error, so that the sentinel server doesn't go on waiting for a reply:

- The status is the one LiteLLM answers its caller with. For a provider it could not reach, that is the status LiteLLM gives such an error, such as 500 or 408.
- The headers are the provider's, where it replied and LiteLLM kept them. They can say whether the call may be tried again, as `retry-after` does.
- The body is what LiteLLM kept of the provider's error. Where LiteLLM's error holds the provider's response or its parsed body, that is the provider's own body. Otherwise it is LiteLLM's account of the error as text, which holds the provider's. No route is sure to give the provider's own: on `/v1/messages` too, LiteLLM 1.105 gives its own account for a model it reaches through its router.

A streamed request counts as one that came to an error when its stream fails before its first chunk. For some providers, such as Gemini and Vertex, LiteLLM makes the call only when the stream is first read, so that is where their error comes. A stream that fails after its first chunk is told to the sentinel server as a reply that was cut off. A stream that fails at its first read after the guardrail has begun handing the reply over, as above, is told as an error all the same. The caller gets the error's own status unless a keepalive has gone out, after which LiteLLM writes the error into the stream. On `/v1/messages` and `/chat/completions`, LiteLLM 1.105 writes an error the provider's SDK raises on. LiteLLM 1.83 writes it on `/v1/messages` as a frame with no `event:` line, which Anthropic's SDK doesn't raise on, so a client there sees the stream end with no error. This takes a sentinel server started with `--stream-release early`, which an Inspect eval refuses to work with, so it reaches only other clients. On `/responses` LiteLLM would write a `response.failed` event that the OpenAI SDK doesn't raise on, so there the guardrail ends the stream with a `response.failed` event of its own, as for a refusal, whose error code follows the provider's status.

The caller is answered with LiteLLM's own error whatever the sentinel server says. That holds for a sentinel server whose record log has failed and that hands nothing on from then (`record_log_fallback: fail_closed`) too: the caller of a call its provider failed gets the provider's error, as the call had failed anyway.

A caller that goes away before a reply comes is not a provider's error, and is told to the sentinel server as a reply that never came, which an Inspect eval treats as a connection that was lost. The guardrail says so wherever LiteLLM lets it know:

- **A streamed call whose first chunk LiteLLM stops waiting for.** LiteLLM 1.105 cancels that wait when the caller disconnects.
- **A call LiteLLM cancels under its `cancel_on_disconnect` setting.** LiteLLM 1.105 has this setting, and LiteLLM 1.83 does not. LiteLLM reports it as an error of its own with status 499, which the sentinel server is never handed as an error.
- **A stream the caller leaves part way.** The guardrail stops handing it over and tells the sentinel server at once, and the sentinel server records it as cut off.

Where LiteLLM goes on with the provider's call after its caller has gone, the reply is put to the sentinel server as any reply is.

The body is what LiteLLM is about to send, with one thing put right. LiteLLM writes a Claude model's thinking, asked for through `/responses`, as a `reasoning` item that OpenAI's own types reject. A client that sends that item back in a later request sends one the sentinel server can't read, so the guardrail corrects the item in what it sends the sentinel server. LiteLLM is still sent the item as the client sent it.

The calls and their results are described by [`proxy_endpoint.schema.json`](https://github.com/meridianlabs-ai/inspect_sentinel/blob/main/src/inspect_sentinel/sidecar/proxy_endpoint.schema.json).

## How a refusal reaches the caller

Every client, an Inspect eval included, is sent the reply as the sentinel server left it, or the refusal, in the provider's own format. An Inspect eval asks the sentinel server what was decided of each of its requests, through the route below.

- A request the sentinel server refuses because it is judging as many model calls as it takes at once is answered with a 429 and the sentinel server's `Retry-After`, a few seconds, which the caller's SDK waits before it sends the request again. On `/chat/completions` and `/responses` LiteLLM answers with the status and the header (checked with LiteLLM 1.83 and 1.105). On `/v1/messages` it writes the error with its own headers, so the caller gets the 429 without the delay, and its SDK waits its own backoff before it tries again.
- A refused reply that isn't streamed is answered with LiteLLM's own error, with the sentinel's message.
- A refused stream on `/v1/messages` or `/chat/completions` is answered with an error event in place of the reply, which LiteLLM sends the caller as an error, as JSON under the refusal's status.
- A refused Responses stream is answered with a `response.failed` event, which the guardrail sends in place of LiteLLM's own. The event has an error at its top as well as the response's own, holding the same message and code: the OpenAI SDK raises an `APIError` on that error, where without it a client of the SDK would read the event as one more of the reply's. Its error code follows the refusal's status as LiteLLM's own would, so a client tries again only after a server error.

## The sentinel server's routes for evals

An Inspect eval knows only the base URL of the model API it calls, which here is LiteLLM's. So the guardrail adds a route to LiteLLM's app: everything under `/sentinel/` is passed on to the sentinel server at `api_base`, which is where the eval talks to the sentinel server. Nothing else needs setting up.

LiteLLM checks the caller's key on these routes as it does on its model routes, and a key that may call LiteLLM's OpenAI routes may call these too. The sentinel server is never sent the key.

- **What the sentinel server is sent:** the request's body, its `content-type`, and Inspect's own `x-irid` and `x-inspect-context` headers. No other header of the caller's is passed on. The guardrail adds `accept-encoding: identity`, so that the sentinel server's answer comes uncompressed.
- **What the eval is sent back:** the sentinel server's status, its headers and its body. The headers of one hop, such as `content-length` and `connection`, are LiteLLM's own. An event stream is passed on as it arrives.

An eval also gets a judged reply this way. When a sentinel asks a person about a tool call, the sentinel server holds the provider's reply until the person decides. Once the turn may go on, Inspect sends the model call's request to `/sentinel/v1/judged-reply`, under the call's `x-irid`. The sentinel server answers with the provider's reply as it held it, so LiteLLM doesn't call the provider again.

## What LiteLLM decides

The guardrail is tested with LiteLLM 1.83 and 1.105.

The fields it refuses were found by reading those two versions. A later LiteLLM can add a field that it rewrites a request from after the guardrail has run, and the guardrail lets that field through until its list is brought up to date. Where the sentinel server must judge exactly what the provider is sent, run one of the versions named here.

LiteLLM writes the error a caller is sent when the guardrail refuses. With LiteLLM 1.83 and 1.105, a refusal has the sentinel's message and its status, as JSON, streamed or not. The one exception is a streamed `/responses` reply, which is answered with status 200 and a `response.failed` event that holds the message, and which the OpenAI SDK raises on.

With LiteLLM 1.83, more of the replies that LiteLLM converts from another provider's format can't be read. On its `/v1/messages` route, a refused reply that isn't streamed is answered with an error whose message starts with the status.
