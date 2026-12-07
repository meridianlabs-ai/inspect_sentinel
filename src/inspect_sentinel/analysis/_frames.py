from __future__ import annotations

import importlib
import json
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any, cast

if TYPE_CHECKING:
    from pandas import DataFrame  # pyright: ignore[reportMissingTypeStubs]


def pandas() -> Any:
    # untyped, and installed with inspect_ai's data frames
    return importlib.import_module("pandas")


def records(
    frame: DataFrame, needed: tuple[str, ...], made_by: str
) -> list[dict[str, Any]]:
    # the frame's rows, with each missing value None, whichever kind of
    # missing value its columns hold
    held: Any = frame
    if len(held) == 0:
        # a frame of no rows needs no columns, as one built by hand may have none
        return []
    missing = [name for name in needed if name not in held.columns]
    if missing:
        raise ValueError(
            f"The frame has no {', '.join(missing)}: pass one read with {made_by}."
        )
    isna = pandas().isna
    return [
        {
            name: None if _is_scalar(value) and isna(value) else value
            for name, value in row.items()
        }
        for row in cast("list[dict[str, Any]]", held.to_dict("records"))
    ]


def _is_scalar(value: object) -> bool:
    return not isinstance(value, (list, dict, tuple))


def parsed(value: Any) -> Any:
    # a nested value, which a data frame holds as JSON
    return json.loads(value) if isinstance(value, str) else value


def sample_stats(row: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    # a sample's `sentinel_stats`, by sentinel
    return cast("dict[str, dict[str, Any]]", parsed(row.get("sentinel_stats")) or {})


def sample_key(row: Mapping[str, Any]) -> tuple[Any, Any, Any]:
    # one sample of one log: a log read twice is two
    return row.get("log"), row.get("eval_id"), row.get("sample_id")


def proxy_of(stats: Mapping[str, Any]) -> str | None:
    # the proxy's address for a sentinel outside the eval, None for one inside
    remote = stats.get("remote")
    return cast("str | None", remote.get("proxy_url")) if remote else None


def withheld(stats: Mapping[str, Any]) -> bool | None:
    # None where a sidecar didn't say
    remote = stats.get("remote")
    return cast("bool | None", remote.get("results_withheld")) if remote else False
