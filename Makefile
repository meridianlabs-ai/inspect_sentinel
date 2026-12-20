.PHONY: typecheck
typecheck:
	pyright

.PHONY: check
check: typecheck
	ruff check --fix
	ruff format

.PHONY: test
test:
	pytest

# The LiteLLM guardrail is a package of its own, tested and checked in an
# environment of its own with one LiteLLM version, which this repository's
# environment never has. Its tests start a real sidecar from this repository's
# environment, `.venv`, so set that up first (CONTRIBUTING.md). `uv run
# --isolated --no-project` never reads or installs this repository's project.
# `--no-config` keeps the cooldown in `pyproject.toml` off this environment:
# the nightly canary (meridianlabs-ai/canaries) runs `make test-litellm` and
# `make check-litellm` with the newest LiteLLM, and `make test-litellm
# LITELLM=<version>` tries any newer one; a new LiteLLM is often less than 7
# days old. It also skips the user's uv config, so this
# environment has no cooldown. CI builds the same environment with the shared
# install-python-dependencies action (build.yaml, litellm-guardrail).
#
# Raising this version, or the one in build.yaml, takes a review that no test
# makes: read what the new LiteLLM changed in how it reads a request on its
# chat, Responses and Messages routes, add any field it rewrites the request
# from to `_REWRITTEN_FROM` in the guardrail, and name the version in the
# guardrail's README and design/sidecar.md (#119).
LITELLM ?= 1.105.0
# opentelemetry-api 1.46 made get_logger()'s arguments after the name
# keyword-only, and FastAPI 0.165.1 passes them by position, so LiteLLM's
# proxy fails on every request; capped until FastAPI is fixed (#320).
# build.yaml caps it too.
LITELLM_ENV = cd src/proxies/litellm && uv run --isolated --no-project --no-config \
	--with "litellm[proxy]==$(LITELLM)" --with-editable . \
	--with pytest --with pytest-timeout --with pytest-xdist --with jsonschema \
	--with httpx --with "anthropic>=2" --with google-genai \
	--with "opentelemetry-api<1.46"

# in parallel, since many of the tests start a sidecar of their own
.PHONY: test-litellm
test-litellm:
	$(LITELLM_ENV) pytest -n auto

.PHONY: check-litellm
check-litellm:
	$(LITELLM_ENV) --with pyright pyright

# The Envoy shim's gRPC code, generated from Envoy's protos into
# src/inspect_sentinel/sidecar/envoy/_proto. The versions of grpcio-tools and
# its protoc are the floors of the `envoy` extra: generated code needs a
# runtime at least as new as what generated it.
.PHONY: envoy-protos
envoy-protos:
	uv run --python 3.13 --isolated --no-project \
		--with grpcio-tools==1.74.0 --with mypy-protobuf==5.1.0 \
		python scripts/generate_envoy_protos.py

# The docs tools are in the `doc` extra, which `dev` leaves out, so install it
# first, from uv.lock, keeping the `dev` extra.
.PHONY: docs
docs:
	uv sync --locked --extra dev --extra doc
	cd docs && PATH="$(CURDIR)/.venv/bin:$$PATH" ../.venv/bin/quarto render
