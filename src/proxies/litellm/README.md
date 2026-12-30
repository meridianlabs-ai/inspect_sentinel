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
| `mode` | both `pre_call` and `post_call`, as a list. A sentinel judges the tool calls in a reply, so the guardrail has to be shown replies as well as requests. LiteLLM's mode by tag (`tags` and `default`) is refused, since which hooks run would then turn on each request's tags |
| `default_on` | `true` for LiteLLM to show the guardrail every request it shows a guardrail, whether or not the request or its key names this one, as far as the rest of LiteLLM's configuration allows. Without it, LiteLLM shows the guardrail only a request or a key that names it |
| `unreachable_fallback` | optional: `fail_closed` refuses a call when the sentinel server gives no usable answer, and `fail_open` lets it through. A replaced request that LiteLLM can't take counts as no usable answer, and with `fail_open` its reply goes on unjudged. `fail_closed` unless set |
| `timeout` | optional: how many seconds the sentinel server may take to answer. For a streamed reply, it counts from when the sentinel server has the whole reply, so neither a slow provider nor a caller slow to read is held to it. No limit unless set, because a sentinel may ask a person |
| `sentinel_headers` | optional: request headers to show the sentinel besides Inspect's own, as a list of names, or prefixes ending in `*`, or one comma-separated string. A mapping, which earlier releases read as its keys, is refused. `sidecar_headers`, its name before 0.5.0, is still read for one release, with a warning |
| `max_reply_bytes` | optional: the largest reply that is held to be judged. 32 MiB unless set |
| `pass_unjudged` | optional: LiteLLM call types the guardrail doesn't judge that are let through unjudged, as a list of names, such as `aembedding` for `/v1/embeddings`. Naming a type the guardrail judges, such as `acompletion`, is an error. None unless set, so every call of a type it doesn't judge is refused |

A setting the guardrail can't use stops LiteLLM starting, with an error that names it: the guardrail raises `inspect_sentinel_litellm.SettingsError`, which LiteLLM doesn't catch. LiteLLM checks some settings itself before it makes the guardrail, among them `mode` being set and `unreachable_fallback` being `fail_closed` or `fail_open`. When one of those fails, LiteLLM logs that the proxy is starting without the guardrail, and then serves every route with no sentinel. So check, after LiteLLM starts, that its log has no line saying it is "starting WITHOUT this guardrail", and that `/sentinel/info` answers through LiteLLM, which it does only when the guardrail was made.

## Serving only what the sentinel judges

LiteLLM serves some routes without showing a guardrail the request, so the guardrail can't refuse a call to one. They include the Assistants and threads routes (`/v1/assistants`, `/v1/threads/...`), `/queue/chat/completions`, which LiteLLM lets only a proxy admin call, and the `/azure/...` and `/vllm/...` pass-through routes when the request names one of the proxy's own models. Which routes they are depends on the LiteLLM version. So the guardrail can't by itself stop a client that chooses its own route. A route allow-list in LiteLLM does, and LiteLLM has two.

### On each key given to a client

Set `allowed_routes` when the key is made, with `/key/generate`. It needs LiteLLM's database, as every virtual key does.

```json
"allowed_routes": ["/v1/chat/completions", "/chat/completions", "/v1/messages", "/v1/responses", "/responses", "/sentinel"]
```

An entry admits its own path and any path under it, so `/v1/responses` admits `/v1/responses/compact`. LiteLLM answers a request to any other route that takes a key with a 403. `/sentinel` admits [the sentinel server's routes for evals](#the-sentinel-servers-routes-for-evals): leave it out when no Inspect eval goes through this LiteLLM. The list leaves two things open:

- **The master key.** LiteLLM's master key is not bound by it. A client must never hold the master key.
- **Token counting.** `/v1/messages/count_tokens` still answers, as a path under `/v1/messages`, and so does `/v1/responses/input_tokens` in LiteLLM 1.105. Token counting generates nothing.

### For the whole proxy

Set `general_settings.allowed_routes` in LiteLLM's config. It needs no database, and it binds every key, the master key included, so LiteLLM's admin routes, such as `/key/generate`, are refused too unless they are listed.

```yaml
general_settings:
  allowed_routes:
    - /v1/chat/completions
    - /chat/completions
    - /v1/messages
    - /v1/responses
    - /responses
    - /v1/responses/compact
    - /responses/compact
    - /sentinel/info
    - /sentinel/v1
    - /sentinel/v1/judged-reply
```

It matches a request's path exactly, so each path is listed, and token counting is refused with every other route that takes a key. LiteLLM's public health probes (`/health/liveliness`, `/health/liveness`, `/health/readiness`) still answer, under either list, and generate nothing. The three `/sentinel/...` paths are the ones an Inspect eval uses: leave them out when none goes through this LiteLLM. LiteLLM labels this setting an Enterprise feature. With no licence set it logs that, and enforces the list all the same. Whether to use it without a licence is between the operator and LiteLLM.

## What it reads

Requests to LiteLLM's `/v1/messages`, `/chat/completions`, `/responses` and `/responses/compact` routes, and their replies, streamed or not. A call of any other kind that LiteLLM shows the guardrail, such as one to `/v1/embeddings`, is refused with a message that names its LiteLLM call type, whatever `unreachable_fallback` says, unless `pass_unjudged` names that type. On an HTTP route the refusal is a 400. On LiteLLM's realtime websocket route, LiteLLM accepts the socket, sends an error and closes it, and on LiteLLM 1.105.x, 1.106.x and 1.108.x up to 1.108.33 it does the same for the websocket form of `/v1/responses`. Releases from 1.109.0, through 1.114.1, open that socket without showing the guardrail and show it each turn that asks for a reply instead, as a `/responses` call that didn't come through LiteLLM's own handling of requests, so its record of the request is the caller's. The guardrail refuses a call of a kind it judges that has no record made by that handling, whatever `unreachable_fallback` says, so LiteLLM answers each such turn with an error on the open socket. The socket itself is not refused: LiteLLM answers some turns itself, such as a warm-up that asks for no reply, without showing the guardrail, and on some providers it connects to the provider when the socket opens, before the first turn is judged; no turn's request reaches the provider unjudged. A batch's rows are refused the same way: with file uploads let through, by naming `acreate_file` in `pass_unjudged`, LiteLLM shows the guardrail each chat or Responses row of an uploaded batch file without such a record, so the guardrail refuses it. LiteLLM drops each refused row and submits the file with the rows left, and refuses the upload only when no row is left, so a batch can be submitted with rows missing rather than refused: where LiteLLM changed the file, its answer to the upload has a `litellm_batch_guardrail` field whose `submitted_records` says how many rows it submitted. A sampling request from an MCP server behind LiteLLM's MCP gateway, which LiteLLM shows the guardrail as a chat call, is refused too. A call let through by `pass_unjudged` is not judged, its reply is not shown to the sentinel, and the sentinel server's record log has no entry for it. LiteLLM serves some routes without showing the guardrail the request at all, which [a route allow-list](#serving-only-what-the-sentinel-judges) closes.

LiteLLM's own Gemini routes, `/v1beta/models/<model>:generateContent` and `:streamGenerateContent`, are not judged. A call to one is refused with a 400 like any other call the guardrail doesn't judge, unless `pass_unjudged` names its call type, `agenerate_content` or `agenerate_content_stream`, and then it goes through without being judged. On these routes LiteLLM writes the request again after the guardrail has run, so the sentinel server would judge something other than what the model is sent: for a model of another provider it writes a chat completion that leaves out part of the request, such as the parameters of a tool that google-genai declares, and for a Gemini model it takes the generation settings from other fields than Gemini's own. Use a Gemini model through `/chat/completions` or `/v1/messages`, which the guardrail judges.

On LiteLLM's passthrough routes to Gemini and Vertex AI, `/gemini/`, `/vertex_ai/` and `/vertex-ai/`, the guardrail refuses every request except those known to ask no model for a reply. It does so whatever `unreachable_fallback` says, and even when `pass_unjudged` names `pass_through_endpoint`. LiteLLM sends the reply on those routes straight to the caller and never shows it to the guardrail, so the sentinel server could not judge it. The refusal is a 400, and the request doesn't reach Google. These are the requests let through, by their path after the version and, on Vertex AI, the project and location. The guardrail isn't shown a passthrough request's HTTP method, so each path is let through whatever the method, such as a model's update or a file's deletion:

- **Models**: `models`, `models/<model>`, `publishers/<publisher>/models`, `publishers/<publisher>/models/<model>`, `tunedModels` and `tunedModels/<id>`.
- **Tokens counted and text embedded**: `:countTokens`, `:computeTokens`, `:embedContent` and `:batchEmbedContents`, on a model, a tuned model or a Vertex AI endpoint, and Vertex AI's OpenAI-compatible embeddings, `endpoints/openapi/embeddings`.
- **Files and cached content**: `files`, `files/<id>`, `cachedContents` and `cachedContents/<id>`. A file can't be downloaded, since it may be a model's output. LiteLLM's Gemini route sends its own key and none of the caller's headers, so files can't be uploaded or registered through it, and those paths are refused too.
- **The Gemini API's OpenAI-compatible models and embeddings**: `openai/models`, `openai/models/<model>` and `openai/embeddings`.

Everything else on these routes is refused. That includes Gemini's `:generateContent`, `:streamGenerateContent` and `:batchGenerateContent`, the Interactions API, the OpenAI-compatible chat completions, completions, Responses and batch paths, the Gemini API's `batches`, whose lookup returns a batch's replies, and the Live API's websocket at `/vertex_ai/live`. It also includes Vertex AI's prediction methods, such as `:predict` and `:rawPredict`, and its batch prediction jobs, which serve embeddings and image models but also other providers' models, such as Claude. To embed text with `:predict`, use LiteLLM's `/embeddings` route and name `aembedding` in `pass_unjudged`. On the Live API's websocket LiteLLM has accepted the socket by then, so the caller gets no 400: the guardrail refuses before LiteLLM connects to Google.

A request that is let through is a passthrough call like any other: it is refused with a 400 unless `pass_unjudged` names `pass_through_endpoint`, and then it goes through without being judged. The sentinel server never hears of a refused request, so it has no `inspect_sentinel_id` (below). LiteLLM runs the guardrail on its passthrough routes only when the guardrail has `default_on: true`. Send model requests to `/chat/completions` or `/v1/messages` instead.

A request on the routes the guardrail judges is refused, whatever `unreachable_fallback` says, when it sets a field that LiteLLM rewrites the request from after the sentinel server has judged it, since the provider would be sent something the sentinel server never saw. These are `extra_body`, which the provider's SDK merges over the request; `ensure_alternating_roles` and the continue messages it inserts; the fields that load a stored prompt, such as `prompt_id`; `litellm_system_prompt`; the custom prompt template fields, such as `roles` and `final_prompt_value`; and `supports_system_message`. A client that calls through a provider's SDK sends none of them: the SDK merges its own `extra_body` into the request before sending it. A deployment that relies on LiteLLM's prompt management can't use it through the guardrail. The list is kept by hand for the LiteLLM version the guardrail is tested with, named under [What LiteLLM decides](#what-litellm-decides).

A request with an MCP tool that LiteLLM's own MCP gateway would run is refused too, whatever `unreachable_fallback` says. LiteLLM runs the model's calls to such a tool itself, and sends the provider follow-up requests that no guardrail is shown. The guardrail asks LiteLLM's own test, so it refuses what the installed LiteLLM would hand to its gateway: a `server_url` of `litellm_proxy`, or one ending in `/mcp/<name>`. An MCP tool that the provider calls itself goes to the sentinel server as usual.

A request that LiteLLM adds content to after the sentinel server has judged it is refused too, whatever `unreachable_fallback` says, since the sentinel server judges a request once, before it goes to a provider. There are two such cases. LiteLLM retrieves context from a vector store named by the request, on the chat and Responses routes, after the guardrail has judged the request, and shows the guardrail each message it adds; the guardrail refuses the request with a 400, the provider is not called, and the sentinel server is told how the request ended. And LiteLLM adds the text of a skill it keeps itself, named in the request's `container.skills` by an id beginning `litellm_skill_`, to the request among its pre-call hooks, and may add a code-execution tool it runs itself; the guardrail refuses such a request with a 400 before the sentinel server is asked. A provider's own skills, with other ids, go to the sentinel server as usual.

A streamed reply is handed to the sentinel server as LiteLLM yields it, and the caller is sent what the sentinel server releases. By default the sentinel server holds the whole reply until it is judged, so a reply that is refused is refused before any of it has gone out. A sentinel server started with `--stream-release early` releases the text and reasoning before the turn's first tool call as they arrive, and the rest of the turn once it is judged; a reply refused after some of it has gone out ends with an error event that the provider's SDK raises on. `unreachable_fallback` decides what happens when the sentinel server gives no usable answer, or doesn't judge the reply, only while none of the reply has gone out, keepalives aside; after that, the reply ends with an error event. While the turn is held, the sentinel server sends a keepalive the caller's SDK skips, so that a quiet connection isn't closed. A stream that answers a request for a whole reply, or one that left `stream` out, is held whole with no keepalives, and is unreadable once it has ended (below).

The guardrail begins handing a streamed reply over once its first chunk has come, because LiteLLM has the provider's headers only then. A provider can be silent for a long time before that chunk, so where the sentinel server said it will release the reply early and the route can carry a keepalive, the guardrail waits 5 seconds for it. It then begins handing the reply over without it, and the sentinel server's keepalives reach the caller while the provider is silent.

- **How the guardrail knows:** the sentinel server says how it will release a request's reply when it lets the request through, as `release` in its answer to `judge_request`: `whole` or `early`. It says `early` only when it was started with `--stream-release early` and the request asked for a stream and is not a compaction. A sentinel server that doesn't say, such as an earlier version, is taken to hold replies whole, and the guardrail then waits for the first chunk however long it takes.
- **What a reply begun this way lacks:** the provider's headers, where LiteLLM doesn't have them yet. That is so for a provider LiteLLM calls only when the stream is first read.

## What it sends

Each request and each reply that isn't streamed is one JSON-RPC 2.0 call to the sentinel server, `judge_request` or `judge_reply`. A streamed reply is a reply stream: `begin_reply`, a `reply_chunk` call for what has arrived each time the last one is answered, and `end_reply`, while a `next_release` call waits beside them for what to send the caller. A call carries the route's format, the model's name in LiteLLM, the user's id, the request's or the reply's body, and some of the request's headers:

- An Inspect eval's own two, `x-inspect-context` and `x-irid`, which say which sample a request is for. The guardrail passes them on without reading them, and removes them from what LiteLLM sends the provider. A pass-through call that `pass_unjudged` lets through can still carry them to the provider, because LiteLLM copies the caller's headers before the guardrail runs and sends the provider that copy. Routes that do so include LiteLLM's built-in `/anthropic/...` route and a pass-through route set up with `forward_headers`.
- Any listed in `sentinel_headers`.
- The caller's SDK headers that say how long it waits and how often it has tried: `x-stainless-timeout`, `x-stainless-read-timeout` and `x-stainless-retry-count`. They go in a field of their own, `sdk_headers`, whatever `sentinel_headers` lists, so that the sentinel server judges a call for no longer than its caller waits. The sentinel is shown them only if `sentinel_headers` lists them too.

A call never carries a credential, and it leaves out the notes LiteLLM keeps on the caller.

Each exchange has an `id` the guardrail makes, a fresh UUID, and not LiteLLM's call id, which a caller can set. The guardrail writes it into LiteLLM's `spend_logs_metadata`, under `inspect_sentinel_id`, in `litellm_metadata` on a route that has it and in `metadata` on the others, keeping whatever else the caller put there and replacing a value the caller set under that name. The guardrail writes it before anything else, so a request it refuses itself carries it too. What LiteLLM then logs is up to LiteLLM: its logging callbacks and spend logs carry the id for many calls, but can lack it, as on some refused calls, and can carry a value the caller set instead. A call of a kind the guardrail doesn't judge gets no id from it, and one it lets through unjudged under `fail_open` still has one. So an `inspect_sentinel_id` in LiteLLM's logs helps find a record log entry's call there, where LiteLLM kept it, and is not proof that the sentinel judged the call. `judge_request` also carries LiteLLM's call id, as `proxy_call_id`, which a sentinel server older than that field ignores. The sentinel server's [record log](https://meridianlabs-ai.github.io/inspect_sentinel/logging.html) holds both ([Matching the Proxy's Log](https://meridianlabs-ai.github.io/inspect_sentinel/proxies.html#matching-the-proxys-log)).

A reply also carries the headers the provider sent with it, where LiteLLM kept them. On `/chat/completions` and `/responses` it keeps them with the reply or the stream, and on `/v1/messages` with its log of the call when Anthropic's own API served it. A stream that another callback has wrapped first carries none on the OpenAI routes. They never include a cookie, a credential or one of LiteLLM's own headers. The sentinel server keeps them with the reply of a model call that waited for a person, which an Inspect eval then reads as the provider's own.

The sentinel server reads each reply the way the caller's request asked for it: as a stream when the request has `stream: true`, and whole when `stream` is false, null or absent. A compaction, a request to `/responses/compact`, is the exception: its reply is always read whole, whichever mode its `stream` asks for. The sentinel server refuses a request that has any other `stream`, unless it has already failed to read the request for another reason. A reply that comes in the other mode is unreadable, so `unreachable_fallback` decides (above): the call is refused unless it is `fail_open`. A model with `stream: true` in its `litellm_params` makes LiteLLM send a stream to a caller that left `stream` out of a `/v1/messages` or `/responses` request. That reply is unreadable, because the caller reads it whole. So leave `stream` off the model, or have callers send `stream` themselves.

A request that the sentinel server let through and that then came to an error is told to the sentinel server as well, as a `judge_reply` with the error, so that the sentinel server doesn't go on waiting for a reply:

- The status is the one LiteLLM answers its caller with. For a provider it could not reach, that is the status LiteLLM gives such an error, such as 500 or 408.
- The headers are the provider's, where it replied and LiteLLM kept them. They can say whether the call may be tried again, as `retry-after` does.
- The body is what LiteLLM kept of the provider's error. Where LiteLLM's error holds the provider's response or its parsed body, that is the provider's own body. Otherwise it is LiteLLM's account of the error as text, which holds the provider's. No route is sure to give the provider's own: on `/v1/messages` too, LiteLLM 1.105 gives its own account for a model it reaches through its router.

A streamed request counts as one that came to an error when its stream fails before its first chunk. For some providers, such as Gemini and Vertex, LiteLLM makes the call only when the stream is first read, so that is where their error comes. A stream that fails after its first chunk is told to the sentinel server as a reply that was cut off. A stream that fails at its first read after the guardrail has begun handing the reply over, as above, is told as an error all the same. The caller gets the error's own status unless a keepalive has gone out, after which LiteLLM writes the error into the stream. On `/v1/messages` and `/chat/completions`, LiteLLM 1.105 writes an error the provider's SDK raises on. This takes a sentinel server started with `--stream-release early`, which an Inspect eval refuses to work with, so it reaches only other clients. On `/responses` LiteLLM would write a `response.failed` event that the OpenAI SDK doesn't raise on, so there the guardrail ends the stream with a `response.failed` event of its own, as for a refusal, whose error code follows the provider's status.

The caller is answered with LiteLLM's own error whatever the sentinel server says. That holds for a sentinel server whose record log has failed and that lets no call through from then (`record_log_fallback: fail_closed`) too: the caller of a call its provider failed gets the provider's error, as the call had failed anyway.

A caller that goes away before a reply comes is not a provider's error, and is told to the sentinel server as a reply that never came, which an Inspect eval treats as a connection that was lost. The guardrail says so wherever LiteLLM lets it know:

- **A streamed call whose first chunk LiteLLM stops waiting for.** LiteLLM 1.105 cancels that wait when the caller disconnects.
- **A call LiteLLM cancels under its `cancel_on_disconnect` setting.** LiteLLM 1.105 has this setting, and reports the call as an error of its own with status 499, which the sentinel server is never handed as an error.
- **A stream the caller leaves part way.** The guardrail stops handing it over and tells the sentinel server at once, and the sentinel server records it as cut off.

Where LiteLLM goes on with the provider's call after its caller has gone, the reply is put to the sentinel server as any reply is.

The body is what LiteLLM is about to send, with one thing put right. LiteLLM writes a Claude model's thinking, asked for through `/responses`, as a `reasoning` item that OpenAI's own types reject. A client that sends that item back in a later request sends one the sentinel server can't read, so the guardrail corrects the item in what it sends the sentinel server. LiteLLM is still sent the item as the client sent it.

The calls and their results are described by [`proxy_endpoint.schema.json`](https://github.com/meridianlabs-ai/inspect_sentinel/blob/main/src/inspect_sentinel/sidecar/proxy_endpoint.schema.json).

## How a refusal reaches the caller

Every client, an Inspect eval included, is sent the reply as the sentinel server left it, or the refusal, in the provider's own format. An Inspect eval asks the sentinel server what was decided of each of its requests, through the route below.

- A request the sentinel server refuses because it is already judging as many model calls as it allows at once is answered with a 429 and the sentinel server's `Retry-After`, a few seconds, which the caller's SDK waits before it sends the request again. On `/chat/completions` and `/responses` LiteLLM answers with the status and the header (checked with LiteLLM 1.105). On `/v1/messages` it writes the error with its own headers, so the caller gets the 429 without the delay, and its SDK waits its own backoff before it tries again.
- A refused reply that isn't streamed is answered with LiteLLM's own error, with the sentinel's message.
- A refused stream on `/v1/messages` or `/chat/completions` is answered with an error event in place of the reply, which LiteLLM sends the caller as an error, as JSON under the refusal's status.
- A refused Responses stream is answered with a `response.failed` event, which the guardrail sends in place of LiteLLM's own. The event has an error at its top as well as the response's own, holding the same message and code: the OpenAI SDK raises an `APIError` on that error, where without it a client of the SDK would read the event as one more of the reply's. Its error code follows the refusal's status as LiteLLM's own would, so a client tries again only after a server error.

## The sentinel server's routes for evals

An Inspect eval knows only the base URL of the model API it calls, which here is LiteLLM's. So the guardrail adds a route to LiteLLM's app: everything under `/sentinel/` is passed on to the sentinel server at `api_base`, which is where the eval talks to the sentinel server. Nothing else needs setting up.

LiteLLM checks the caller's key on these routes as it does on its model routes, and a key that may call LiteLLM's OpenAI routes may call these too, unless its own `allowed_routes` list lacks `/sentinel`, or the proxy-wide `general_settings.allowed_routes` list lacks the eval paths ([Serving only what the sentinel judges](#serving-only-what-the-sentinel-judges)). The sentinel server is never sent the key.

- **What the sentinel server is sent:** the request's body, its `content-type`, and Inspect's own `x-irid` and `x-inspect-context` headers. No other header of the caller's is passed on. The guardrail adds `accept-encoding: identity`, so that the sentinel server's answer comes uncompressed.
- **What the eval is sent back:** the sentinel server's status, its headers and its body. The headers of one hop, such as `content-length` and `connection`, are LiteLLM's own. An event stream is passed on as it arrives.

An eval also gets a judged reply this way. When a sentinel asks a person about a tool call, the sentinel server holds the provider's reply until the person decides. Once the turn may go on, Inspect sends the model call's request to `/sentinel/v1/judged-reply`, under the call's `x-irid`. The sentinel server answers with the provider's reply as it held it, so LiteLLM doesn't call the provider again.

## Where to switch it on

Switch the guardrail on for the whole proxy (`default_on`), for a key or team, by the request, or on the model a request asks for. On the image generation, moderation, speech and rerank routes LiteLLM applies a model's guardrails only as it sends the call to the model, so there switch it on in one of the other ways; switched on only for the model, it refuses those calls with an error that names the call type. LiteLLM then shows the guardrail the request once, before it sends any attempt at a model, and the reply it sends the caller once, whichever model wrote it, through its retries and fallbacks. The sentinel server judges both as one exchange. A provider's error that ends the request is shown to the server as how the request ended.

A guardrail switched on only for a model that a request reaches by a fallback is never shown the request, and LiteLLM may run none of its reply hooks. So the guardrail refuses that attempt, with an error that says how to switch it on, and the fallback model isn't called. What the caller is then answered is LiteLLM's to decide. Where a later fallback answers, the caller gets its reply. Where the refused fallback was the last, LiteLLM answers with the error of the model that failed first, such as its 429, and names the refused fallback in that error's message (LiteLLM 1.105.0 and 1.113.6). This is a limitation: a guardrail switched on only for a model is not enforced on every attempt LiteLLM makes. To enforce the sentinel, switch it on for the whole proxy, for a key or team, or by the request.

## More than one guardrail

Two Sentinel guardrails with different names on one LiteLLM each judge every request and reply they are shown, each with its own sentinel server. On a streamed reply, though, a refusal by one can reach the caller from the other as a 503, or as the other's replacement, because LiteLLM nests the two streams and the other is handed the refusal as the reply.

LiteLLM treats `guardrails` entries that share a `guardrail_name` as copies of one guardrail. Which copies run depends on the release, not on one version: LiteLLM 1.105.0 and 1.113.5 register one copy and can run a request's pre-call hook on one copy and its reply hooks on another, while 1.108.33, 1.113.6 and 1.114.x register and run every copy. Either way a request is one exchange per name: the first copy whose sentinel server answers judges it, any other copy of that name lets it through without asking again, and the reply goes to the copy that judged the request, and so to the sentinel server that was asked about it. A copy whose sentinel server gives no usable answer, and lets the request through under `fail_open`, leaves it to the next copy, where LiteLLM runs every copy. Copies should differ only in `api_base`: the guardrail logs a warning when LiteLLM makes a copy that differs in anything else, and each copy still runs as it is set. The routes for evals are added once, for the first copy LiteLLM makes, so an eval's registration and its other calls to `/sentinel/` reach only that copy's sentinel server, and an eval's request that LiteLLM gives another copy reaches a server that holds no token for the eval, which refuses it. So point every copy of a name at the same sentinel server.

## What LiteLLM decides

The guardrail needs LiteLLM 1.105.0 or later, because earlier releases don't show a guardrail every request it has to judge. It is tested with LiteLLM 1.105.0.

The sentinel server judges each request as it stands when LiteLLM runs the guardrail, before LiteLLM sends it to a provider, and each reply as the caller is sent it. It doesn't judge what LiteLLM writes for the provider in between. These can make that differ from what was judged:

- **The order of LiteLLM's guardrails.** LiteLLM runs a request's policy pipelines first, and then the guardrails outside any pipeline, one after another in the order of the config's `guardrails` list (LiteLLM 1.105.0 and 1.113.6). The sentinel server is shown the fields the caller sent, with the values an earlier guardrail left in them: after one that masks text, such as Presidio, it judges the masked request, which is what the provider is sent. A guardrail that runs after the sentinel's changes the request after it was judged, and the sentinel server never sees the change. So where the sentinel's guardrail is in a pipeline, put a guardrail that masks text before it in the same pipeline, since one outside the pipeline runs after it, and give the masking step `on_pass: next` and `pass_data: true`. A step's default, `on_pass: allow`, ends the pipeline before the sentinel runs, and without `pass_data` the sentinel isn't given the masked text (LiteLLM 1.113.6). Where it is outside any pipeline, list it after every guardrail that changes a request. The request's `stream` is always the caller's own value.
- **A field LiteLLM rewrites the request from** after the guardrail has run. The guardrail refuses the ones found by reading the version it is tested with. A later LiteLLM can add such a field, and the guardrail lets it through until its list is brought up to date, so run the version it is tested with.
- **A model of another provider than the route's own**, such as a Claude model on `/chat/completions`, for which LiteLLM writes the request again in that provider's API. The guardrail lets the call through, and what LiteLLM writes has not been measured against what the sentinel server judged.

LiteLLM writes the error a caller is sent when the guardrail refuses. With LiteLLM 1.105, a refusal on an HTTP route has the sentinel's message and its status, as JSON, streamed or not. The one exception there is a streamed `/responses` reply, which is answered with status 200 and a `response.failed` event that holds the message, and which the OpenAI SDK raises on.
