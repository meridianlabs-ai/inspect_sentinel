from __future__ import annotations

import json
from typing import cast

MAX_DEPTH = 128
# How deeply JSON the sidecar reads from outside may nest: a request or a
# reply's body, an event of a reply stream, a call to an endpoint. Reading
# walks what it reads, as inspect_ai's viewers do, and each level of a walk is
# a call on the interpreter's stack, so a body nested a few thousand deep would
# otherwise crash judging. It is a fixed number, not the interpreter's limit,
# so that the same body is read, or refused, on every Python. Real traffic
# nests a few levels for the API and a few dozen for a tool's schema.

ARGUMENTS_DEPTH = 100
# How deeply a call's arguments may nest, which the model writes: inspect_ai's
# limit for arguments it parses from a string. It is below `MAX_DEPTH`, so that
# a later request that holds the call, or the sidecar's own amendment of one,
# stays within `MAX_DEPTH` with the levels the API puts around it.


class TooDeepError(ValueError):
    """JSON that nests deeper than `MAX_DEPTH`."""


def read_json(text: bytes | str, limit: int = MAX_DEPTH) -> object:
    """JSON from outside the sidecar, read only up to `limit` deep.

    Bytes are read as UTF-8, and as no other encoding.

    Raises:
        TooDeepError: If it nests deeper than `limit`.
        ValueError: If it is not JSON, or is bytes that are not UTF-8.
    """
    if not isinstance(text, str):
        # json.loads guesses the encoding of bytes: it also reads UTF-16 and
        # UTF-32, and skips a byte order mark. A reader that takes the same
        # bytes as UTF-8, as a reply stream's does, would then read a body
        # other than the one judged here.
        text = text.decode("utf-8")
    try:
        value: object = json.loads(text)
    except RecursionError:
        # deeper than the parser itself goes, which is deeper than the limit
        raise TooDeepError(_too_deep(limit)) from None
    if deeper_than(value, limit):
        raise TooDeepError(_too_deep(limit))
    return value


def _too_deep(limit: int) -> str:
    return f"nested more than {limit} deep"


def deeper_than(value: object, limit: int = MAX_DEPTH) -> bool:
    """Whether JSON already read, by the sidecar or by a provider's SDK, nests deeper than `limit`."""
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
        if depth > limit:
            return True
        # json.loads gives plain dicts and lists, and nothing else holds more
        held.extend(
            (child, depth + 1) for child in children if type(child) in (dict, list)
        )
    return False
