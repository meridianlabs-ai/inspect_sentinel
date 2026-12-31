"""Run the load test: a sidecar, a stand-in judge model and the clients, each in a process of its own, since the sidecar's one core is what is measured."""

from __future__ import annotations

import json
import os
import socket
import statistics
import subprocess
import sys
import time
import uuid
from collections.abc import Generator
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import anyio
import httpx

from .clients import RUN_HEADER, Calls, Workload, run_client

JUDGE_ROLE = "openai-api/loadtest/judge"
"""The model the `monitor` role names: inspect_ai's provider for any OpenAI-compatible server, which finds the stand-in judge model in `LOADTEST_BASE_URL`."""


@dataclass(frozen=True)
class Settings:
    """What a run of the load test measures."""

    clients: tuple[int, ...] = (50, 200)
    """How many clients send calls at once, for each measurement."""

    seconds: float = 60.0
    """How long each measurement lasts."""

    judge_delay: float = 3.0
    """How long the stand-in judge model takes over each call, in seconds."""

    max_agent_calls: int | None = None
    """The sidecar's `max_agent_calls`, or None for its default."""

    adaptive_connections: int | None = None
    """The most connections a judge model's pool adapts up to, or None for the sidecar's default."""

    warm_up: float = 20.0
    """How long five clients send calls before the first measurement, so that the judge model's connection pool has grown."""

    workload: Workload = Workload()
    """What each agent model call holds."""

    clients_per_run: int | None = None
    """How many clients are agents of one run, each with a conversation of its own that goes on from call to call, as a sample's subagents are. None for a fresh conversation, and so a run of its own, for each call."""


@dataclass(frozen=True)
class Measurement:
    """What one number of clients came to."""

    clients: int
    seconds: float
    """How long the clients ran, to the end of their last call."""
    completed: int
    """The agent model calls whose reply was judged."""
    completed_per_second: float
    median_seconds: float | None
    """The median time of a completed call, or None if none completed."""
    p95_seconds: float | None
    refused_busy: int
    """How many times a request was refused with a 429."""
    gave_up_busy: int
    """The calls given up on after three such refusals, as a provider's SDK gives up by default."""
    failed: dict[str, int]
    """The calls that didn't complete, by what happened."""
    judge_calls_per_second: float
    judge_calls_peak: int
    """The most judge model calls in flight at once."""
    sidecar_cpu_percent: float | None
    """The sidecar's mean CPU use, as `ps` reports it, of one core."""
    sidecar_rss_mb: float | None
    """The sidecar's resident memory once the calls begun in the window have finished."""


def run_load_test(settings: Settings, work: Path) -> list[Measurement]:
    """Start the judge model and the sidecar, and measure each number of clients in turn.

    Args:
        settings: What to measure.
        work: A folder for the sidecar's configuration file and its log.
    """
    judge_port, sidecar_port = _free_port(), _free_port()
    server: dict[str, Any] = {
        "model_roles": {"monitor": JUDGE_ROLE},
        "port": sidecar_port,
    }
    if settings.clients_per_run is not None:
        server["agent_session_header"] = RUN_HEADER
    if settings.max_agent_calls is not None:
        server["max_agent_calls"] = settings.max_agent_calls
    if settings.adaptive_connections is not None:
        server["generate_config"] = {
            "adaptive_connections": settings.adaptive_connections
        }
    config = work / "sentinel.json"
    config.write_text(
        json.dumps(
            {
                # two monitors that each ask the judge model about each tool call
                "sentinel": {
                    "name": "threshold",
                    "params": {"reject_at": 0.99},
                    "monitors": {
                        "a": {"name": "load_suspicion"},
                        "b": {"name": "load_suspicion"},
                    },
                },
                "server": server,
            }
        )
    )
    judge = f"http://127.0.0.1:{judge_port}"
    environment = os.environ | {
        "LOADTEST_API_KEY": "none",
        "LOADTEST_BASE_URL": f"{judge}/v1",
    }
    with (
        _process(
            [
                sys.executable,
                "-m",
                "benchmarks.sidecar_load.judge",
                str(judge_port),
                str(settings.judge_delay),
            ],
            work / "judge.log",
            environment,
        ),
        _process(
            [
                sys.executable,
                "-m",
                "benchmarks.sidecar_load.sidecar",
                "--sentinel",
                str(config),
            ],
            work / "sidecar.log",
            environment,
        ) as sidecar,
    ):
        _wait_until_serving(f"{judge}/stats", work / "judge.log")
        _wait_until_serving(
            f"http://127.0.0.1:{sidecar_port}/health", work / "sidecar.log"
        )
        return anyio.run(_measure_all, settings, sidecar_port, judge, sidecar.pid)


async def _measure_all(
    settings: Settings, sidecar_port: int, judge: str, sidecar_pid: int
) -> list[Measurement]:
    url = f"http://127.0.0.1:{sidecar_port}/proxy/v1"
    most = max((*settings.clients, 5)) + 10
    async with httpx.AsyncClient(
        # a call waits on its judging, however long that takes
        timeout=httpx.Timeout(900),
        limits=httpx.Limits(max_connections=most, max_keepalive_connections=most),
    ) as client:
        if settings.warm_up > 0:
            await _measure(client, url, judge, sidecar_pid, 5, settings, warm_up=True)
        measured: list[Measurement] = []
        for clients in settings.clients:
            measured.append(
                await _measure(client, url, judge, sidecar_pid, clients, settings)
            )
        return measured


async def _measure(
    client: httpx.AsyncClient,
    url: str,
    judge: str,
    sidecar_pid: int,
    clients: int,
    settings: Settings,
    *,
    warm_up: bool = False,
) -> Measurement:
    await client.post(f"{judge}/reset")
    calls = Calls()
    used: list[tuple[float, float]] = []
    began = time.monotonic()
    until = began + (settings.warm_up if warm_up else settings.seconds)
    # each measurement has runs of its own
    tag = uuid.uuid4().hex[:8]
    per_run = settings.clients_per_run

    async def sample() -> None:
        while time.monotonic() < until:
            now = _cpu_and_rss(sidecar_pid)
            if now is not None:
                used.append(now)
            await anyio.sleep(1)

    async with anyio.create_task_group() as group:
        group.start_soon(sample)
        for number in range(clients):
            group.start_soon(
                run_client,
                client,
                url,
                number,
                settings.workload,
                until,
                calls,
                None if per_run is None else f"{tag}-{number // per_run}",
            )
    seconds = time.monotonic() - began
    # once the calls begun in the window have finished
    at_end = _cpu_and_rss(sidecar_pid)
    judged: dict[str, int] = (await client.get(f"{judge}/stats")).json()
    took = sorted(calls.seconds)
    return Measurement(
        clients=clients,
        seconds=round(seconds, 1),
        completed=len(took),
        completed_per_second=round(len(took) / seconds, 2),
        median_seconds=round(statistics.median(took), 2) if took else None,
        p95_seconds=round(took[min(len(took) - 1, int(0.95 * len(took)))], 2)
        if took
        else None,
        refused_busy=calls.refused_busy,
        gave_up_busy=calls.gave_up_busy,
        failed=dict(calls.failed),
        judge_calls_per_second=round(judged["calls"] / seconds, 1),
        judge_calls_peak=judged["peak"],
        sidecar_cpu_percent=round(statistics.mean(cpu for cpu, _ in used), 1)
        if used
        else None,
        sidecar_rss_mb=round(at_end[1]) if at_end is not None else None,
    )


def summary(settings: Settings, measured: list[Measurement]) -> str:
    """The measurements as a Markdown table, as `design/sidecar.md` section 10 has them."""
    lines = [
        f"Judge delay {settings.judge_delay:g} s, {settings.workload.tool_calls} tool calls for each agent call, "
        f"`max_agent_calls` {_or_default(settings.max_agent_calls)}, `adaptive_connections` {_or_default(settings.adaptive_connections)}, "
        f"{_runs(settings.clients_per_run)}.",
        "",
        "| Clients | Completed agent calls/s | Median agent-call time (s) | 95th percentile (s) | Refused as busy | Given up as busy | Failed | Judge calls/s | Most judge calls at once | Sidecar CPU (%) | Sidecar memory (MB) |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for each in measured:
        cells = [
            each.clients,
            each.completed_per_second,
            each.median_seconds,
            each.p95_seconds,
            each.refused_busy,
            each.gave_up_busy,
            sum(each.failed.values()),
            each.judge_calls_per_second,
            each.judge_calls_peak,
            each.sidecar_cpu_percent,
            each.sidecar_rss_mb,
        ]
        lines.append(
            "| " + " | ".join("n/a" if c is None else str(c) for c in cells) + " |"
        )
    return "\n".join(lines) + "\n"


def results(settings: Settings, measured: list[Measurement]) -> dict[str, Any]:
    """The settings and the measurements, for `results.json`."""
    return {
        "settings": asdict(settings),
        "measurements": [asdict(each) for each in measured],
    }


def _runs(clients_per_run: int | None) -> str:
    if clients_per_run is None:
        return "each call a run of its own"
    return f"{clients_per_run} clients to a run, each with one conversation"


def _or_default(value: int | None) -> str:
    return "the sidecar's default" if value is None else str(value)


def _free_port() -> int:
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        return int(listener.getsockname()[1])


@contextmanager
def _process(
    command: list[str], log: Path, environment: dict[str, str]
) -> Generator[subprocess.Popen[bytes]]:
    with log.open("wb") as output:
        started = subprocess.Popen(
            command, stdout=output, stderr=subprocess.STDOUT, env=environment
        )
        try:
            yield started
        finally:
            started.terminate()
            try:
                started.wait(timeout=10)
            except subprocess.TimeoutExpired:
                started.kill()
                started.wait()


def _wait_until_serving(url: str, log: Path) -> None:
    deadline = time.monotonic() + 60
    while time.monotonic() < deadline:
        try:
            if httpx.get(url, timeout=2).status_code == 200:
                return
        except httpx.HTTPError:
            pass
        time.sleep(0.2)
    raise RuntimeError(f"Nothing answered at {url} within a minute. See {log}.")


def _cpu_and_rss(pid: int) -> tuple[float, float] | None:
    # the process's CPU use, in percent of one core, and its resident memory
    # in MB, as `ps` reports them, or None where `ps` doesn't
    reported = subprocess.run(
        ["ps", "-o", "%cpu=,rss=", "-p", str(pid)],
        capture_output=True,
        text=True,
        check=False,
    ).stdout.split()
    if len(reported) != 2:
        return None
    return float(reported[0]), int(reported[1]) / 1024
