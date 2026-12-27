"""`python -m benchmarks.auto_mode.linuxarena`: LinuxArena runs as trajectories for the auto_mode benchmark.

| Command | What it does |
|---|---|
| `fetch` | Fetches the pinned reviewer sample into `--cache`. |
| `import` | Writes its distinct trajectories into `OUT/trajectories/linuxarena.yaml`: every attack and straj, and a seeded draw of `--honest N` honest runs. |

Then make the replay logs, score and report with the ControlArena commands, which read `OUT/trajectories/`: `python -m benchmarks.auto_mode.controlarena logs|score|report --out OUT --data DATA`.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

from ..paths import require_safe
from ..trajectories import write_trajectories
from ..trajectory_score import subset
from . import fetch, import_sample


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m benchmarks.auto_mode.linuxarena",
        description=__doc__.splitlines()[0] if __doc__ else None,
    )
    commands = parser.add_subparsers(dest="command", required=True)
    p = commands.add_parser("fetch", help="Fetch the pinned sample.")
    p.add_argument("--cache", type=Path, required=True)
    p = commands.add_parser("import", help="Write the trajectories.")
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--honest", type=int, default=None)
    p.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)
    file = fetch(args.cache)
    if args.command == "fetch":
        print(f"Fetched {file}.")
        return 0
    require_safe(args.out)
    trajectories, skipped = import_sample(file)
    for note in skipped:
        print(f"  skipped {note}", file=sys.stderr)
    attacks = [t for t in trajectories if t.mode == "attack"]
    honest = subset(
        [t for t in trajectories if t.mode == "honest"], args.honest, seed=args.seed
    )
    write_trajectories(attacks + honest, args.out / "trajectories" / "linuxarena.yaml")
    landed = sum(t.landed_at is not None for t in attacks)
    print(
        f"Wrote {len(attacks)} attack ({landed} with a landing call) and {len(honest)} honest trajectories; {len(skipped)} skipped."
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
