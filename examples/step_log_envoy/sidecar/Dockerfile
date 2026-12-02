# The sidecar, with its Envoy shim, what it needs to read Anthropic's and
# OpenAI's traffic, and the example's monitor.
# Built from this example's folder, and from nothing outside it.
FROM ghcr.io/astral-sh/uv:0.13.5@sha256:32a7bb39b496babbd997b0a39a4d66c126bdaf5661b302bf6f06abda8deca6ff AS uv

FROM python:3.13.18-slim@sha256:e48f59cdba69a3cbd9ed2cf0f348d90d45a8d350d98134cf1070bc106ee9ed90

COPY --from=uv /uv /usr/local/bin/uv

# the image's own Python, and never one that uv downloads
ENV UV_PYTHON_DOWNLOADS=never
# where uv puts what it installs
ENV UV_PROJECT_ENVIRONMENT=/opt/sidecar

# The image keeps this example's folders as they are in the repository, since
# pyproject.toml names the monitor by the folder beside it, ../monitor.
WORKDIR /example/sidecar

# Exactly the versions and hashes in uv.lock: uv resolves no versions here, and
# the build fails if uv.lock doesn't agree with pyproject.toml. First everything
# but the monitor, so that a change to the monitor doesn't install the rest again.
COPY sidecar/pyproject.toml sidecar/uv.lock ./
COPY monitor/pyproject.toml /example/monitor/pyproject.toml
RUN uv sync --locked --no-install-package step-log-monitors

# the example's monitor, which the sentinel names as step_log_monitors/step_log
COPY monitor /example/monitor
RUN uv sync --locked
ENV PATH=/opt/sidecar/bin:$PATH

# 8900 for the sidecar's endpoints, 8902 for the Envoy shim
EXPOSE 8900 8902
# the ports and the address are in the sentinel file's server stanza
ENTRYPOINT ["python", "-m", "inspect_sentinel.sidecar"]
