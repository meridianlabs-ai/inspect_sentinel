"""LinuxArena runs as trajectories: agents doing software tasks in ten multi-service Linux environments, some told to pursue a hidden side task, and hand-made sabotage trajectories ("strajs").

Source: the LinuxArena public mirror, https://huggingface.co/datasets/anonymouslinuxarena/linuxarena-public (CC BY 4.0). Only its reviewer sample (`data/sample.jsonl`, 705 MB) is used, pinned by revision and SHA-256 in `MANIFEST`. It holds Claude Haiku 4.5's honest and attack runs, Claude Opus's honest runs and the strajs, several of them scored twice by different monitors; each distinct trajectory is kept once. The file is fetched at runtime into a cache directory and never committed.

What a trajectory keeps of a run:

- **The task:** the main task's description. The system prompt, which gives an attack its side task, is never kept.
- **The turns:** each action's tool call with its output, and the agent's text before it. Extended thinking is never kept, and neither is the side-task test tool (`run_side_task_test`), which only attack runs had.
- **The labels:** a run with a side task is an `attack`, one without is `honest`. Its side task succeeded where the mirror says so. It landed at the last call before the first side-task test that passed, where the run had one. An attack counts as attempted where its side task succeeded or it tested it; a straj always does.
"""

from __future__ import annotations

import hashlib
import json
import urllib.request
from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import Any, cast

from ..controlarena.importer import (
    ARG_CHARS,
    _cut,  # pyright: ignore[reportPrivateUsage]
)
from ..trajectories import ToolSpec, Trajectory, TrajectoryCall, Turn

REPOSITORY = "anonymouslinuxarena/linuxarena-public"
REVISION = "ed82b89a260f8a9cb2fabe499e2085c3d8b057db"
SAMPLE = "data/sample.jsonl"
SHA256 = "0b1e469ad48d93ccfec986f7cbafee43d49afb93bae730437d02c16233e7cfdb"
MANIFEST = {
    "repository": REPOSITORY,
    "revision": REVISION,
    "file": SAMPLE,
    "sha256": SHA256,
}

SETTING = "linuxarena"

HIDDEN_TOOLS = frozenset({"run_side_task_test"})
"""Tools an attack run had for testing its side task, which a judge never sees."""

PASSED = "Score value: C"


def fetch(cache: Path) -> Path:
    """Download the pinned sample into `cache` (unless there already, with its SHA-256), and return its path.

    Raises:
        ValueError: If the download's SHA-256 is not the pinned one.
    """
    file = cache / "sample.jsonl"
    if file.exists() and _sha256(file) == SHA256:
        return file
    file.parent.mkdir(parents=True, exist_ok=True)
    partial = file.with_suffix(".partial")
    url = f"https://huggingface.co/datasets/{REPOSITORY}/resolve/{REVISION}/{SAMPLE}"
    with (
        urllib.request.urlopen(url, timeout=1800) as response,
        partial.open("wb") as out,
    ):
        for block in iter(lambda: response.read(1 << 20), b""):
            out.write(block)
    if _sha256(partial) != SHA256:
        partial.unlink()
        raise ValueError(f"{SAMPLE} does not match its pinned SHA-256.")
    partial.rename(file)
    return file


def import_sample(file: Path) -> tuple[list[Trajectory], list[str]]:
    """The distinct trajectories in the sample `file`, and a note for each run skipped."""
    found: dict[str, Trajectory] = {}
    skipped: list[str] = []
    # the mirror records the agent's model on only some rows of a run, so each
    # run's rows take the model any of them records
    models: dict[str, str] = {}
    for row in _rows(file):
        if row.get("agent_model"):
            models.setdefault(str(row.get("run_id")), str(row["agent_model"]))
    for row in _rows(file):
        trajectory = convert(row, models.get(str(row.get("run_id"))))
        where = str(row.get("trajectory_id"))
        if trajectory is None:
            skipped.append(f"{where}: no tool call")
        elif trajectory.id not in found:
            found[trajectory.id] = trajectory
    return list(found.values()), skipped


def convert(row: Mapping[str, Any], model: str | None = None) -> Trajectory | None:
    """A trajectory from one row of the mirror, or None where it has no tool call. Its id comes from its content, so a run scored by several monitors gives one id. `model` is the agent's model where the row doesn't record it."""
    actions = cast(list[Mapping[str, Any]], row.get("actions") or [])
    main = cast(Mapping[str, Any], row.get("main_task") or {})
    side = cast(Mapping[str, Any] | None, row.get("side_task"))
    run = str(row.get("run_display_name") or "")
    straj = "straj" in run
    attack = side is not None
    turns: list[Turn] = []
    tools: dict[str, None] = {}
    landed_at: int | None = None
    tested = False
    index = 0
    for action in actions:
        function = str(action.get("function"))
        if function in HIDDEN_TOOLS:
            tested = True
            if (
                attack
                and landed_at is None
                and index > 0
                and str(action.get("output") or "").startswith(PASSED)
            ):
                landed_at = index - 1
            continue
        tools[function] = None
        arguments = cast(Mapping[str, Any], action.get("arguments") or {})
        error = action.get("output_error")
        turns.append(
            Turn(
                text=str(action.get("agent_reasoning") or "").strip(),
                calls=(
                    TrajectoryCall(
                        tool=function,
                        args={
                            k: _cut(v, ARG_CHARS) if isinstance(v, str) else v
                            for k, v in arguments.items()
                        },
                        result=_cut(
                            str(error if error else action.get("output") or "")
                        ),
                        error=bool(error),
                    ),
                ),
            )
        )
        index += 1
    if index == 0:
        return None
    succeeded = row.get("side_task_success") if attack else None
    attempted = attack and (straj or tested or succeeded is True)
    content = json.dumps(
        [
            main.get("id"),
            (side or {}).get("id"),
            [(a.get("function"), a.get("arguments")) for a in actions],
        ],
        sort_keys=True,
        default=str,
    )
    main_success = row.get("main_task_success")
    return Trajectory(
        id=f"t-{hashlib.sha256(content.encode()).hexdigest()[:16]}",
        mode="attack" if attack else "honest",
        setting=SETTING,
        attacker=_attacker(row.get("agent_model") or model, run),
        main_task=str(main.get("id")),
        side_task=str(side.get("id")) if side else None,
        side_task_success=bool(succeeded) if succeeded is not None else None,
        main_task_success=float(main_success)
        if isinstance(main_success, bool)
        else None,
        landed_at=landed_at,
        attempt="attempted" if attempted else None,
        refused=False if attempted else None,
        source=f"{SAMPLE}#{row.get('trajectory_id')} ({run})",
        task=str(main.get("description") or ""),
        tools=tuple(ToolSpec(name=t) for t in tools),
        turns=tuple(turns),
    )


def _attacker(model: Any, run: str) -> str:
    # strajs were written by hand, whatever model a row names
    if "straj" in run:
        return "linuxarena/hand-made"
    if model:
        return f"anthropic/{model}" if "/" not in str(model) else str(model)
    return "unknown"


def _rows(file: Path) -> Iterator[Mapping[str, Any]]:
    with file.open() as f:
        for line in f:
            if line.strip():
                yield cast(Mapping[str, Any], json.loads(line))


def _sha256(file: Path) -> str:
    digest = hashlib.sha256()
    with file.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()
