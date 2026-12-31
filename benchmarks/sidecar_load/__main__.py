"""`python -m benchmarks.sidecar_load`: run the load test."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import cast

from .clients import Workload
from .run import Settings, results, run_load_test, summary


def main(argv: list[str] | None = None) -> int:
    defaults = Settings()
    parser = argparse.ArgumentParser(
        prog="python -m benchmarks.sidecar_load",
        description="Measure how a sidecar copes with many agent model calls at once, with stand-in judge models that answer after a fixed delay.",
    )
    parser.add_argument(
        "--out", type=Path, default=Path("benchmarks/sidecar_load/results")
    )
    parser.add_argument(
        "--clients",
        type=int,
        nargs="+",
        default=list(defaults.clients),
        help="How many clients send calls at once. Each number given is measured in turn.",
    )
    parser.add_argument(
        "--seconds",
        type=float,
        default=defaults.seconds,
        help="How long each measurement lasts.",
    )
    parser.add_argument(
        "--judge-delay",
        type=float,
        default=defaults.judge_delay,
        help="How long the stand-in judge model takes over each call, in seconds.",
    )
    parser.add_argument(
        "--max-agent-calls",
        type=int,
        default=None,
        help="The sidecar's --max-agent-calls. Its own default if not given.",
    )
    parser.add_argument(
        "--adaptive-connections",
        type=int,
        default=None,
        help="The most connections a judge model's pool adapts up to, set as the sidecar's generate_config. Its own default if not given.",
    )
    parser.add_argument(
        "--warm-up",
        type=float,
        default=defaults.warm_up,
        help="How long five clients send calls before the first measurement, in seconds. 0 for none.",
    )
    parser.add_argument(
        "--tool-calls",
        type=int,
        default=defaults.workload.tool_calls,
        help="The tool calls in each reply. Each monitor asks the judge model about each.",
    )
    parser.add_argument(
        "--clients-per-run",
        type=int,
        default=None,
        help="How many clients are agents of one run, each with one conversation that goes on from call to call, as a sample's subagents are. If not given, each call is a run of its own.",
    )
    args = parser.parse_args(argv)
    if args.clients_per_run is not None and args.clients_per_run < 1:
        parser.error("--clients-per-run must be at least 1")
    settings = Settings(
        clients=tuple(args.clients),
        seconds=args.seconds,
        judge_delay=args.judge_delay,
        max_agent_calls=args.max_agent_calls,
        adaptive_connections=args.adaptive_connections,
        warm_up=args.warm_up,
        workload=Workload(tool_calls=args.tool_calls),
        clients_per_run=args.clients_per_run,
    )
    out = cast(Path, args.out)
    out.mkdir(parents=True, exist_ok=True)
    measured = run_load_test(settings, out)
    table = summary(settings, measured)
    (out / "summary.md").write_text(table)
    (out / "results.json").write_text(
        json.dumps(results(settings, measured), indent=2) + "\n"
    )
    print(table)
    return 0


if __name__ == "__main__":
    sys.exit(main())
