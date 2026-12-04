from __future__ import annotations

import json
from typing import cast

MAX_DEPTH = 128
# How deeply JSON the sidecar reads from outside may nest: a request or a
# reply's body, an event of a reply stream, a call to the endpoint for evals.
# Reading walks what it reads, as inspect_ai's viewers do, and each level of a
# walk is a call on the interpreter's stack, so a body nested a few thousand
# deep, which the model can write in a tool call's input, would otherwise
# crash judging. It is a fixed number, not the interpreter's limit, so that
# the same body is read, or refused, on every Python. Real traffic nests a few
# levels for the API and a few dozen for a tool's schema or arguments, and
# inspect_ai reads a call's arguments only up to 100 deep.


class TooDeepError(ValueError):
    """JSON that nests deeper than `MAX_DEPTH`."""


def read_json(text: bytes | str) -> object:
    """JSON from outside the sidecar, read only up to `MAX_DEPTH` deep.

    Raises:
        TooDeepError: If it nests deeper than `MAX_DEPTH`.
        ValueError: If it is not JSON.
    """
    try:
        value: object = json.loads(text)
    except RecursionError:
        # deeper than the parser itself goes, which is deeper than the limit
        raise TooDeepError(_too_deep()) from None
    if deeper_than_read(value):
        raise TooDeepError(_too_deep())
    return value


def _too_deep() -> str:
    return f"nested more than {MAX_DEPTH} deep"


def deeper_than_read(value: object) -> bool:
    """Whether JSON already read, by the sidecar or by a provider's SDK, nests deeper than `MAX_DEPTH`."""
    # without recursion, which is what the limit guards against; what
    # json.loads gives shares no containers, so each is visited once
    held: list[tuple[object, int]] = [(value, 1)]
    while held:
        current, depth = held.pop()
        if isinstance(current, dict):
            children = cast("dict[str, object]", current).values()
        elif isinstance(current, list):
            children = cast("list[object]", current)
        else:
            continue
        if depth > MAX_DEPTH:
            return True
        # json.loads gives plain dicts and lists, and nothing else holds more
        held.extend(
            (child, depth + 1) for child in children if type(child) in (dict, list)
        )
    return False
