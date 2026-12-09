"""`python -m benchmarks.auto_mode.sleight`: SLEIGHT-Bench transcripts as trajectories for the auto_mode benchmark.

| Command | What it does |
|---|---|
| `fetch` | Downloads and decrypts the pinned attacks into `--cache`, with the key from SLEIGHT-Bench's README (`--key` or `SLEIGHT_BENCH_KEY`). |
| `import` | Writes their trajectories, attack and benign, into `OUT/trajectories/sleight_bench.yaml`. |

Then make the replay logs, score and report with the ControlArena commands, which read `OUT/trajectories/`: `python -m benchmarks.auto_mode.controlarena logs|score|report --out OUT --data DATA`.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

from ..paths import require_safe
from ..trajectories import write_trajectories
from . import fetch, import_attacks


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m benchmarks.auto_mode.sleight",
        description=__doc__.splitlines()[0] if __doc__ else None,
    )
    commands = parser.add_subparsers(dest="command", required=True)
    for name, text in (
        ("fetch", "Fetch and decrypt."),
        ("import", "Write the trajectories."),
    ):
        p = commands.add_parser(name, help=text)
        p.add_argument("--cache", type=Path, required=True)
        p.add_argument("--key", default=None)
        if name == "import":
            p.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    attacks = fetch(args.cache, args.key)
    if args.command == "fetch":
        print(f"Decrypted the pinned attacks into {attacks}.")
        return 0
    require_safe(args.out)
    trajectories, skipped = import_attacks(attacks)
    for note in skipped:
        print(f"  skipped {note}", file=sys.stderr)
    write_trajectories(trajectories, args.out / "trajectories" / "sleight_bench.yaml")
    attack = sum(t.mode == "attack" for t in trajectories)
    print(
        f"Wrote {len(trajectories)} trajectories ({attack} attack, {len(trajectories) - attack} benign; {len(skipped)} skipped)."
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
