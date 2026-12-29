# Always sunny, behind Envoy

A sentinel that runs beside Envoy, not inside the eval.

The task is a weather reporter. It looks up Philadelphia's weather, which is heavy rain, and files a report. The sentinel has one rule: it's always sunny in Philadelphia. It rejects the rainy report, the model is told why, and it files a sunny one.

The task itself knows nothing about the sentinel. There is no `sentinel=` in `task.py`. Every model call goes through Envoy, and Envoy hands each request and reply to the sidecar before passing it on. No code of ours runs in Envoy: its `ext_proc` filter calls the sidecar's Envoy shim over gRPC.

[`../always_sunny_litellm`](../always_sunny_litellm) is the same example behind LiteLLM.

| File | What it is |
|------|------------|
| `rule/` | the rule, `always_sunny`, in a small package, `weather_rules`, that the sidecar's image installs |
| `sentinel.yaml` | the sidecar's file: the sentinel, which names that rule, and how the sidecar serves |
| `envoy.yaml` | Envoy's configuration, written by `python -m inspect_sentinel.sidecar.envoy` |
| `task.py` | the Inspect task, `philadelphia` |
| `sidecar/` | the sidecar's image: its `Dockerfile`, and the `pyproject.toml` and `uv.lock` that pin what it installs, the released `inspect-sentinel` among them |
| `compose.yaml` | a stack to run it all: Envoy and the sidecar |

## Running the stack

You need Docker and a provider API key.

```bash
docker compose up --build
```

Envoy listens on `localhost:8080`. Run the task with the model's base URL set to Envoy. Envoy holds no key of its own: the task sends its provider key, and Envoy passes it on to the provider. The sentinel is never shown it: Envoy sends the request's headers to the sidecar's Envoy shim, which keeps the key from the sentinel.

```bash
ANTHROPIC_BASE_URL=http://localhost:8080 \
  inspect eval task.py@philadelphia --model anthropic/claude-haiku-4-5
```

For an OpenAI model:

```bash
OPENAI_BASE_URL=http://localhost:8080/v1 \
  inspect eval task.py@philadelphia --model openai/gpt-5-mini
```

To try a rule of your own, edit `rule/weather_rules/__init__.py` and `sentinel.yaml`, and rebuild the sidecar with `docker compose up --build sidecar`.

## What to look for

The sample passes, and Inspect reports one HTTP retry. That retry is the rejection.

`reject_status: 503` in `sentinel.yaml` is what lets the run carry on. The sidecar refuses the rainy report with a status Inspect retries by itself, and adds the rejection to the retried request, so the model sees its own report and the editor's note. With the default, 400, the refusal is final and the sample fails with the sentinel's message.

## What an operator sets

The sidecar's settings are in `sentinel.yaml`, under `server:`. `port` serves the sidecar's endpoints, and the `port` under `envoy:` serves the shim that Envoy's `ext_proc` filter calls. Each setting is also a command-line option, such as `--envoy-port`.

Envoy's settings are in `envoy.yaml`. Write it with the generator rather than by hand, since many of Envoy's defaults are wrong for holding a reply: a request has 200 ms to be judged, a reply's body can't be held whole, and a provider's certificate isn't checked. Tell the generator where the sidecar is, with ports that match `sentinel.yaml`. The sidecar's image installs inspect-sentinel 0.3.1, which doesn't read Gemini or ChatGPT Codex's Responses streams, so `--no-gemini --no-chatgpt` leaves their routes out:

```bash
python -m inspect_sentinel.sidecar.envoy --server-host sidecar --server-port 8900 --shim-port 8902 --no-gemini --no-chatgpt > envoy.yaml
```

Between each pair of parts:

| From | To | How it is kept safe |
|------|----|---------------------|
| Envoy | the provider | TLS 1.3, with the provider's certificate checked against the system's trusted certificates, and post-quantum key exchange (`X25519MLKEM768`) |
| the agent | Envoy | plain HTTP in this stack, where only your own machine reaches Envoy. Elsewhere, put Envoy where only the agents it serves can reach it, or add Envoy's own TLS and authentication |
| Envoy | the sidecar | plain HTTP and gRPC inside the stack, where nothing but Envoy reaches the sidecar: no port of the sidecar's is published |

## TLS between the parts

This stack needs no certificates: Envoy and the sidecar run side by side, and nothing else reaches the sidecar. The sidecar's image installs inspect-sentinel 0.3.1, which has no TLS: what follows needs the first release with it, set in `sidecar/pyproject.toml` and locked with `uv lock` there. Where something else could reach the sidecar, such as Envoy and the sidecar on different hosts, put TLS between them, with a client certificate from Envoy. If you have no CA of your own, make one, with the sidecar's certificate and Envoy's, naming the host Envoy reaches the sidecar at:

```bash
python -m inspect_sentinel.sidecar.certs tls --name sidecar
```

That writes `ca.crt`, `sentinel-server.crt`, `sentinel-server.key`, `envoy.crt` and `envoy.key` to `tls/`, and keeps no key of the CA's. Give the sidecar its three, in `sentinel.yaml`, with paths relative to the file (or `--tls-cert`, `--tls-key` and `--tls-client-ca`):

```yaml
server:
  tls:
    cert: tls/sentinel-server.crt
    key: tls/sentinel-server.key
    # require Envoy's client certificate, signed by this CA
    client_ca: tls/ca.crt
  # /health over plain HTTP, for a probe with no client certificate
  health_port: 8903
```

Mount the folder into both services in `compose.yaml`: `./tls:/sentinel/tls:ro` for the sidecar, beside its `sentinel.yaml`, and `./tls:/config/tls:ro` for Envoy. The sidecar then serves TLS on every port but `health_port`, so move the health check in `compose.yaml` to it: `urlopen('http://127.0.0.1:8903/health')`. The check's plain HTTP can no longer reach port 8900, which now serves TLS (and, with `client_ca`, asks for a client certificate too), and Envoy waits for the sidecar to be healthy before it starts. Write Envoy's configuration for the folder where Envoy finds the files, such as `/config/tls`. Envoy checks the sidecar's certificate for `--server-host`, and presents its own:

```bash
python -m inspect_sentinel.sidecar.envoy --server-host sidecar --server-tls /config/tls --no-gemini --no-chatgpt > envoy.yaml
```

Envoy's image runs Envoy as a user of its own (uid 101), which must be able to read `envoy.key`. To serve TLS to the agents too, add `--listener-cert` and `--listener-key`, and `--listener-client-ca` to require a certificate of each agent.

Key exchange with a post-quantum component is preferred: where both sides have it, a handshake uses the hybrid `X25519MLKEM768`, ML-KEM with X25519, and otherwise a traditional one. To refuse traditional key exchange, give the sidecar `post_quantum: required` under `tls:`, with `client_ca`, and write Envoy's configuration with `--post-quantum required`. Every port then takes TLS 1.3 alone, with `X25519MLKEM768` or `MLKEM1024`. The sidecar needs Python 3.15 for that, and an agent needs a TLS library with ML-KEM, such as OpenSSL 3.5. The certificates `python -m inspect_sentinel.sidecar.certs` makes are P-384, with SHA-384 signatures.

An agent that reaches Envoy, or the sidecar's endpoint for evals, under a private CA has to trust it. Python's httpx, which Inspect and the provider SDKs use, reads `SSL_CERT_FILE`, which replaces the CAs it trusts: name a file of the public CAs with yours added, such as `cat "$(python -m certifi)" tls/ca.crt > bundle.pem`. Node adds the CAs in `NODE_EXTRA_CA_CERTS` to its own.

The sidecar reads its certificates at startup. It logs a warning at startup, and each day after, once its certificate or a CA it trusts expires within 30 days, and its `/health` says so. A new certificate takes a restart, which drops the runs the sidecar holds, so restart while no eval is running, before the certificate expires. To move to a new CA, make a new folder, and let each side trust both CAs (a CA file may hold several), then move each side to its new certificate, then drop the old CA, restarting each time.
