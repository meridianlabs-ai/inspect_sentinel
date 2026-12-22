import json
from collections.abc import Callable, Iterator
from datetime import datetime, timezone
from typing import Any, cast

import anyio
import pytest

from inspect_sentinel import FetchError, SentinelEndpoint
from inspect_sentinel._context import Context
from inspect_sentinel._decorators import protocol
from inspect_sentinel._report import Decision, Escalations
from inspect_sentinel._step import BeforeGenerate
from inspect_sentinel._types import Protocol
from inspect_sentinel.sidecar import Handler, SidecarHost
from inspect_sentinel.sidecar._host import RunHost
from inspect_sentinel.sidecar._ui_api import read_endpoint_calls
from inspect_sentinel.sidecar._ui_calls import TIME_EDGES
from inspect_sentinel.sidecar._ui_endpoints import EndpointCounts
from inspect_sentinel.sidecar._ui_models import EndpointsResponse, EndpointUse
from tests._http import Answer, Server, closed_port
from tests.sidecar._traffic import message, reply, request, weather

STARTED = datetime(2026, 12, 20, 10, 15, 7, tzinfo=timezone.utc)
MARKER = "MARKER-5d2b"
"""Planted in an endpoint's URL as written, which a `FetchError`'s message holds, and which the route must never send."""
SECRET = "s3cret-7a1f"
"""Planted in an endpoint's header and URL through `${KEY}`, which the route must never send."""
LIMIT = 10 * 1024 * 1024


def _counting(
    host: SidecarHost, clock: Callable[[], float] | None = None
) -> EndpointCounts:
    counts = (
        EndpointCounts(list(host.endpoints), wall=lambda: STARTED.timestamp())
        if clock is None
        else EndpointCounts(
            list(host.endpoints), clock=clock, wall=lambda: STARTED.timestamp()
        )
    )
    host.count_endpoints(counts)
    return counts


def _read(counts: EndpointCounts | None) -> EndpointsResponse:
    return read_endpoint_calls(counts, STARTED)


def _row(read: EndpointsResponse, name: str) -> EndpointUse:
    assert read.endpoints is not None
    (row,) = [r for r in read.endpoints if r.name == name]
    return row


def _tally(read: EndpointsResponse, name: str) -> tuple[int, int]:
    row = _row(read, name)
    return (row.calls, row.errors)


async def _fetch(host: SidecarHost, endpoint: str, **kwargs: Any) -> Any:
    return await RunHost(host, eval=None).fetch(endpoint, **kwargs)


async def _raised(host: SidecarHost, endpoint: str, **kwargs: Any) -> tuple[Any, ...]:
    # what a monitor sees of the error a fetch raises
    try:
        await _fetch(host, endpoint, **kwargs)
    except Exception as ex:
        return (
            type(ex),
            str(ex),
            getattr(ex, "kind", None),
            getattr(ex, "attempts", None),
            ex.__cause__,
            ex.__context__,
        )
    finally:
        await host.aclose()
    raise AssertionError("the fetch returned")


@pytest.mark.anyio
async def test_each_endpoints_calls_are_counted_apart_in_configuration_order(
    http_server: Server, other_server: Server
) -> None:
    host = SidecarHost(
        endpoints={"scorer": other_server.url, "classifier": http_server.url}
    )
    counts = _counting(host)
    try:
        await _fetch(host, "classifier")
        await _fetch(host, "classifier")
        await _fetch(host, "scorer")
        # no row of its own, and no other row's
        with pytest.raises(FetchError, match="no endpoint named"):
            await _fetch(host, "made-up")
    finally:
        await host.aclose()

    read = _read(counts)
    assert read.since == STARTED
    assert read.endpoints is not None
    assert [r.name for r in read.endpoints] == ["scorer", "classifier"]
    assert _tally(read, "classifier") == (2, 0)
    assert _tally(read, "scorer") == (1, 0)


@pytest.mark.anyio
@pytest.mark.parametrize("status", [404, 500])
async def test_a_status_returned_is_a_call_and_not_an_error(
    http_server: Server, status: int
) -> None:
    http_server.answers = [Answer(status)]
    host = SidecarHost(endpoints={"classifier": http_server.url})
    counts = _counting(host)
    try:
        response = await _fetch(host, "classifier")
    finally:
        await host.aclose()

    assert response.status == status
    assert _tally(_read(counts), "classifier") == (1, 0)


@pytest.mark.anyio
async def test_a_call_the_host_retried_counts_once(http_server: Server) -> None:
    # retried at once, as the server asks
    again = Answer(503, headers={"retry-after": "0"})
    http_server.answers = [again, again, Answer(503)]
    host = SidecarHost(
        endpoints={
            "classifier": SentinelEndpoint(url=http_server.url, max_retries=2),
            "scorer": SentinelEndpoint(url=http_server.url, max_retries=2),
        }
    )
    counts = _counting(host)
    try:
        # retried until the retries are used up: the last 503 is returned
        used_up = await _fetch(host, "classifier")
        http_server.answers = [again, Answer(200)]
        recovered = await _fetch(host, "scorer")
    finally:
        await host.aclose()

    assert (used_up.status, used_up.attempts) == (503, 3)
    assert (recovered.status, recovered.attempts) == (200, 2)
    assert len(http_server.seen) == 5
    read = _read(counts)
    assert _tally(read, "classifier") == (1, 0)
    assert _tally(read, "scorer") == (1, 0)


def _endpoint(server: Server, kind: str, port: int) -> SentinelEndpoint:
    match kind:
        case "connection":
            return SentinelEndpoint(
                url=f"http://127.0.0.1:{port}/{MARKER}", max_retries=0
            )
        case "timeout":
            server.answers = [Answer(delay=1.0)]
            return SentinelEndpoint(url=f"{server.url}/{MARKER}", timeout=0.1)
        case "too_large":
            server.answers = [Answer(body=b"x" * (LIMIT + 1))]
            return SentinelEndpoint(url=f"{server.url}/{MARKER}")
        case _:
            # a method the endpoint doesn't allow: refused before any request
            return SentinelEndpoint(url=f"{server.url}/{MARKER}", methods=["GET"])


@pytest.mark.anyio
@pytest.mark.parametrize(
    "kind", ["method_not_allowed", "connection", "timeout", "too_large"]
)
async def test_a_fetch_error_is_a_call_and_an_error_and_raises_unchanged(
    http_server: Server, kind: str
) -> None:
    port = closed_port()
    uncounted = await _raised(
        SidecarHost(endpoints={"classifier": _endpoint(http_server, kind, port)}),
        "classifier",
    )
    host = SidecarHost(endpoints={"classifier": _endpoint(http_server, kind, port)})
    counts = _counting(host)

    counted = await _raised(host, "classifier")

    assert counted == uncounted
    assert counted[0] is FetchError and counted[2] == kind
    read = _read(counts)
    assert _tally(read, "classifier") == (1, 1)
    # the error's message names the URL as written; the answer doesn't
    assert MARKER in counted[1]
    assert MARKER not in read.model_dump_json()
    # a call refused before any request is sent adds no time
    timed = _row(read, "classifier").p95 is not None
    assert timed == (counted[3] > 0) == (kind != "method_not_allowed")


@pytest.mark.anyio
async def test_a_call_the_monitor_got_wrong_is_not_a_call(
    http_server: Server,
) -> None:
    # never made, as the record log has it
    asked = {"timeout": 0}
    uncounted = await _raised(
        SidecarHost(endpoints={"classifier": http_server.url}), "classifier", **asked
    )
    host = SidecarHost(endpoints={"classifier": http_server.url})
    counts = _counting(host)

    counted = await _raised(host, "classifier", **asked)

    assert counted == uncounted
    assert counted[0] is ValueError
    assert http_server.seen == []
    assert _tally(_read(counts), "classifier") == (0, 0)


@pytest.mark.anyio
async def test_a_cancelled_call_is_a_call_but_not_an_error_nor_timed(
    http_server: Server,
) -> None:
    http_server.answers = [Answer(delay=1.0)]
    host = SidecarHost(endpoints={"classifier": http_server.url})
    counts = _counting(host)
    try:
        with anyio.move_on_after(0.1) as scope:
            await _fetch(host, "classifier")
    finally:
        await host.aclose()

    assert scope.cancelled_caught
    row = _row(_read(counts), "classifier")
    assert (row.calls, row.errors, row.p50, row.p95) == (1, 0, None, None)


def _ticks(durations: list[float]) -> Iterator[float]:
    # each call reads the clock as it begins and as it ends
    now = 100.0
    for duration in durations:
        yield now
        now += duration
        yield now
        now += 7.0


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("durations", "p50", "p95"),
    [
        # every call took 0.2 seconds
        pytest.param([0.2] * 20, 0.2, 0.2, id="alike"),
        # the 19th of 20 is the slowest but one
        pytest.param([0.01] * 19 + [5.0], 0.01, 0.01, id="one slow"),
        pytest.param([0.01] * 18 + [5.0] * 2, 0.01, 5.0, id="two slow"),
    ],
)
async def test_the_percentiles_are_of_the_whole_calls_times(
    http_server: Server, durations: list[float], p50: float, p95: float
) -> None:
    host = SidecarHost(endpoints={"classifier": http_server.url})
    ticks = _ticks(durations)
    counts = _counting(host, clock=lambda: next(ticks))
    try:
        for _ in durations:
            await _fetch(host, "classifier")
    finally:
        await host.aclose()

    row = _row(_read(counts), "classifier")
    assert row.calls == len(durations)
    # read from bins ten a decade, so within a bin's width of the true time
    width = TIME_EDGES[1] / TIME_EDGES[0]
    assert row.p50 is not None and p50 / width <= row.p50 <= p50 * width
    assert row.p95 is not None and p95 / width <= row.p95 <= p95 * width


@pytest.mark.anyio
async def test_an_endpoint_not_called_has_no_times(http_server: Server) -> None:
    host = SidecarHost(endpoints={"classifier": http_server.url})
    counts = _counting(host)

    assert _read(counts).endpoints == [
        EndpointUse(name="classifier", calls=0, errors=0, p50=None, p95=None)
    ]


@pytest.mark.anyio
async def test_a_host_with_no_endpoints_has_no_rows() -> None:
    host = SidecarHost()
    counts = _counting(host)

    with pytest.raises(FetchError, match="no endpoint named"):
        await _fetch(host, "classifier")

    assert _read(counts).endpoints == []


def test_a_host_other_than_the_servers_own_is_not_counted() -> None:
    assert _read(None) == EndpointsResponse(since=STARTED, endpoints=None)


@pytest.mark.anyio
async def test_a_host_counts_no_call_until_told_where(http_server: Server) -> None:
    host = SidecarHost(endpoints={"classifier": http_server.url})
    try:
        await _fetch(host, "classifier")
        counts = _counting(host)
        await _fetch(host, "classifier")
    finally:
        await host.aclose()

    assert _tally(_read(counts), "classifier") == (1, 0)
    with pytest.raises(ValueError, match="already counts"):
        host.count_endpoints(EndpointCounts([]))


# --- through the handler ---


@protocol
def _fetches() -> Protocol:
    async def decide(
        context: Context, step: BeforeGenerate, escalations: Escalations
    ) -> Decision | None:
        await context.host.fetch("classifier", json={"t": 1})
        # refused before any request: a call and an error
        try:
            await context.host.fetch("classifier", method="DELETE")
        except FetchError:
            pass
        # no row: written to the record log, counted nowhere
        try:
            await context.host.fetch("made-up")
        except FetchError:
            pass
        # got wrong by the monitor: neither written nor counted
        try:
            await context.host.fetch("classifier", timeout=0)
        except ValueError:
            pass
        # cancelled: a call, and not an error
        with anyio.move_on_after(0.05):
            await context.host.fetch("slow")
        return None

    return decide


class _Lines:
    def __init__(self) -> None:
        self.lines: list[str] = []

    def write(self, entry: str) -> None:
        self.lines.append(entry)

    def entries(self, handler: Handler) -> list[dict[str, Any]]:
        assert handler.flush_record_log(5)
        return [json.loads(line) for line in self.lines]


_CLOCKED = frozenset(
    {
        "time",
        "judging_time",
        "record_log",
        "timestamp",
        "completed",
        "working_time",
    }
)
"""The only keys of the record log's entries that differ between two runs of the same traffic, counted or not: when each entry was written, when each function began and completed and how long it worked, how long each call's judging and each fetch took, and the id of each run's record log. Every other key, and the entries' order, is compared."""


def _steady(entry: Any) -> Any:
    if isinstance(entry, dict):
        return {
            key: None if key in _CLOCKED else _steady(value)
            for key, value in cast(dict[str, Any], entry).items()
        }
    if isinstance(entry, list):
        return [_steady(item) for item in cast(list[Any], entry)]
    return entry


def _logged(fetched: list[dict[str, Any]], name: str) -> tuple[int, int]:
    # the record log's fetches to `name`, and those that raised a `FetchError`
    of = [f for f in fetched if f["endpoint"] == name]
    failed = [f for f in of if f.get("error", "cancelled") != "cancelled"]
    return (len(of), len(failed))


@pytest.mark.anyio
async def test_counting_endpoints_leaves_the_outcomes_and_the_record_log_in_order_but_for_its_clock(
    http_server: Server, other_server: Server
) -> None:
    other_server.answers = [Answer(delay=0.5)]
    runs: list[tuple[list[str], list[str]]] = []
    for counting in (False, True):
        lines = _Lines()
        host = SidecarHost(
            endpoints={"classifier": http_server.url, "slow": other_server.url}
        )
        counts = _counting(host) if counting else None
        handler = Handler(_fetches(), record_log=lines, host=host)
        answers: list[str] = []
        try:
            for n in range(3):
                answers.append(
                    repr(await handler.request(request(f"c-{n}", user_text=f"Hi {n}")))
                )
                answers.append(
                    repr(
                        await handler.reply(
                            reply(message(weather("Oslo")), id=f"c-{n}")
                        )
                    )
                )
        finally:
            await host.aclose()
        entries = lines.entries(handler)
        runs.append((answers, [json.dumps(_steady(e)) for e in entries]))
        if counts is not None:
            fetched = [f for e in entries for f in e.get("fetches", [])]
            # the route's calls and errors are the record log's fetches to a
            # configured endpoint; a fetch naming an unknown endpoint has no row
            read = _read(counts)
            assert read.endpoints is not None
            assert [r.name for r in read.endpoints] == ["classifier", "slow"]
            assert (
                _tally(read, "classifier") == _logged(fetched, "classifier") == (6, 3)
            )
            assert _tally(read, "slow") == _logged(fetched, "slow") == (3, 0)
            assert _logged(fetched, "made-up") == (3, 3)

    (without, logged_without), (counted, logged_counted) = runs
    assert counted == without
    assert logged_counted == logged_without
    assert any("fetches" in line for line in logged_counted)


@pytest.mark.anyio
async def test_the_answer_holds_counts_and_nothing_else(
    http_server: Server, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("KEY", SECRET)
    http_server.answers = [Answer(500, body=f'{{"said": "{MARKER}"}}'.encode())]
    host = SidecarHost(
        endpoints={
            "classifier": SentinelEndpoint(
                url=f"{http_server.url}/{MARKER}?key=${{KEY}}",
                headers={"x-api-key": "${KEY}"},
                methods=["POST"],
            )
        }
    )
    counts = _counting(host)
    try:
        await _fetch(host, "classifier", params={"q": MARKER})
        with pytest.raises(FetchError, match=MARKER):
            await _fetch(host, "classifier", method="GET")
    finally:
        await host.aclose()

    # as the route sends it
    sent = _read(counts).model_dump_json()
    body = json.loads(sent)
    assert set(body) == {"since", "endpoints"}
    assert body["since"] == "2026-12-20T10:15:07Z"
    (row,) = body["endpoints"]
    assert set(row) == {"name", "calls", "errors", "p50", "p95"}
    assert (row["name"], row["calls"], row["errors"]) == ("classifier", 2, 1)
    for never in (MARKER, SECRET, "x-api-key", "127.0.0.1", "http", "said", "POST"):
        assert never not in sent
