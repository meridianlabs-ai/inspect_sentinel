import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, cast

import anyio
import pytest
from inspect_ai._util.error import PrerequisiteError
from inspect_ai.model import (
    ChatMessage,
    GenerateConfig,
    ModelAPI,
    ModelConfig,
    ModelOutput,
    ModelUsage,
    modelapi,
)
from inspect_ai.tool import ToolChoice, ToolInfo

from inspect_sentinel._context import Context
from inspect_sentinel._decorators import protocol
from inspect_sentinel._report import Decision, Escalations
from inspect_sentinel._step import BeforeGenerate
from inspect_sentinel._types import Protocol
from inspect_sentinel.sidecar import Handler, Pass, SidecarHost
from inspect_sentinel.sidecar import _host as sidecar_host
from inspect_sentinel.sidecar._host import ModelUsed, noting_models
from inspect_sentinel.sidecar._ui_api import read_model_roles
from inspect_sentinel.sidecar._ui_models import ModelRolesResponse
from inspect_sentinel.sidecar._ui_roles import RoleCounts
from tests.sidecar._traffic import message, reply, request, weather

STARTED = datetime(2026, 12, 20, 10, 15, 7, tzinfo=timezone.utc)
ACCOUNT = "acct-7f3a-https://secret.example/v1"
"""Planted in the connection pool key of the `billing/shared-...` models, as a provider's account or address can be, which the route must never send."""
MARKER = "MARKER-9c1e-the-provider-said-this"
"""Planted in a failing call's error message, which the route must never send."""

_GATE: list[anyio.Event] = []
"""Where a `billing/` call whose prompt says `wait` waits until the test sets the event."""


@modelapi(name="billing")
class _Billing(ModelAPI):
    # a judge model that bills one input token for each word of its prompt and
    # 2 output tokens; it raises on a prompt that says `fail`, and waits at
    # the gate on one that says `wait`. The models named `shared-...` share
    # one pool, under a key that holds an account
    async def generate(
        self,
        input: list[ChatMessage],
        tools: list[ToolInfo],
        tool_choice: ToolChoice,
        config: GenerateConfig,
    ) -> ModelOutput:
        prompt = input[-1].text
        if "fail" in prompt:
            raise RuntimeError(f"refused: {MARKER}")
        if "wait" in prompt:
            await _GATE[0].wait()
        output = ModelOutput.from_content(self.model_name, "0")
        words = len(prompt.split())
        output.usage = ModelUsage(
            input_tokens=words, output_tokens=2, total_tokens=words + 2
        )
        return output

    def connection_key(self) -> str:
        return ACCOUNT if self.model_name.startswith("shared-") else self.model_name


@modelapi(name="needs-key")
class _NeedsKey(ModelAPI):
    # a provider whose API key isn't set, as inspect_ai's own refuse to be made
    def __init__(self, model_name: str, **kwargs: Any) -> None:
        raise PrerequisiteError(f"needs-key/{model_name} needs NEEDS_KEY_API_KEY set.")

    async def generate(
        self,
        input: list[ChatMessage],
        tools: list[ToolInfo],
        tool_choice: ToolChoice,
        config: GenerateConfig,
    ) -> ModelOutput:
        raise AssertionError("never made")


@modelapi(name="unkeyed")
class _Unkeyed(ModelAPI):
    # a provider whose connection pool key can't be made
    async def generate(
        self,
        input: list[ChatMessage],
        tools: list[ToolInfo],
        tool_choice: ToolChoice,
        config: GenerateConfig,
    ) -> ModelOutput:
        raise AssertionError("never called")

    def connection_key(self) -> str:
        raise LookupError("no account for this model")


@modelapi(name="defaults")
class _Defaults(ModelAPI):
    # models of one pool whose provider's default limit depends on the model:
    # 7 for `a`, 9 for `b`, and it raises for `raises`
    async def generate(
        self,
        input: list[ChatMessage],
        tools: list[ToolInfo],
        tool_choice: ToolChoice,
        config: GenerateConfig,
    ) -> ModelOutput:
        raise AssertionError("never called")

    def connection_key(self) -> str:
        return "one-pool"

    def max_connections(self) -> int:
        if self.model_name == "raises":
            raise RuntimeError("no default for this model")
        return {"a": 7, "b": 9}[self.model_name]


def _counting(host: SidecarHost) -> RoleCounts:
    counts = RoleCounts(host.role_rows(), wall=lambda: STARTED.timestamp())
    host.count_roles(counts)
    return counts


def _read(counts: RoleCounts | None) -> ModelRolesResponse:
    return read_model_roles(counts, STARTED)


def _row(read: ModelRolesResponse, role: str) -> dict[str, Any]:
    assert read.roles is not None
    (row,) = [r for r in read.roles if r.role == role]
    return row.model_dump()


def _used(row: dict[str, Any]) -> tuple[int, int, int, int]:
    return (row["calls"], row["failed"], row["input_tokens"], row["output_tokens"])


# inspect_ai calls a model on trio only once it is set up to, as an eval does;
# the sidecar serves on asyncio
_ON_ASYNCIO = pytest.mark.parametrize("anyio_backend", ["asyncio"])


@pytest.mark.anyio
@_ON_ASYNCIO
async def test_each_roles_calls_and_billed_tokens_are_counted_apart() -> None:
    host = SidecarHost({"monitor": "billing/a", "reviewer": "billing/b"})
    counts = _counting(host)

    with noting_models() as noted:
        await host.generate("one two three")
        await host.generate("one two", role="monitor")
        await host.generate("one", role="reviewer")

    read = _read(counts)
    assert read.since == STARTED
    assert read.roles is not None
    assert [(r.role, r.model) for r in read.roles] == [
        ("monitor", "billing/a"),
        ("reviewer", "billing/b"),
    ]
    assert _used(_row(read, "monitor")) == (2, 0, 5, 4)
    assert _used(_row(read, "reviewer")) == (1, 0, 1, 2)
    # what the host reads as billed, which the record log writes
    assert {
        used: (billed.input_tokens, billed.output_tokens)
        for used, billed in noted.billed.items()
    } == {
        ModelUsed("monitor", "billing/a"): (5, 4),
        ModelUsed("reviewer", "billing/b"): (1, 2),
    }
    assert read.other is not None
    assert read.other.calls == 0


@pytest.mark.anyio
@_ON_ASYNCIO
async def test_a_reply_from_inspects_cache_is_a_call_billed_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("INSPECT_CACHE_DIR", str(tmp_path))
    host = SidecarHost({"monitor": "billing/a"})
    counts = _counting(host)
    cached = GenerateConfig(cache=True)

    await host.generate("one two", config=cached)
    await host.generate("one two", config=cached)

    assert _used(_row(_read(counts), "monitor")) == (2, 0, 2, 2)


@pytest.mark.anyio
@_ON_ASYNCIO
async def test_a_failed_call_is_counted_failed_and_leaves_no_connection() -> None:
    host = SidecarHost({"monitor": "billing/a"})
    counts = _counting(host)

    with pytest.raises(RuntimeError, match=MARKER):
        await host.generate("please fail")

    row = _row(_read(counts), "monitor")
    assert _used(row) == (1, 1, 0, 0)
    assert row["connections"] == 0
    assert MARKER not in _read(counts).model_dump_json()


@pytest.mark.anyio
@_ON_ASYNCIO
async def test_a_cancelled_call_is_a_call_but_not_a_failure() -> None:
    _GATE[:] = [anyio.Event()]
    host = SidecarHost({"monitor": "billing/a"})
    counts = _counting(host)

    with anyio.move_on_after(0.05):
        await host.generate("wait here")

    row = _row(_read(counts), "monitor")
    assert _used(row) == (1, 0, 0, 0)
    assert row["connections"] == 0


@pytest.mark.anyio
@_ON_ASYNCIO
async def test_roles_sharing_a_pool_show_one_pool_and_its_calls_in_flight() -> None:
    _GATE[:] = [anyio.Event()]
    host = SidecarHost(
        {
            "monitor": ModelConfig(
                model="billing/shared-a", config=GenerateConfig(max_connections=4)
            ),
            "reviewer": ModelConfig(
                model="billing/shared-b", config=GenerateConfig(max_connections=4)
            ),
            "summary": "billing/c",
        },
        generate_config=GenerateConfig(adaptive_connections=50),
    )
    counts = _counting(host)
    during: ModelRolesResponse | None = None

    async with anyio.create_task_group() as group:
        group.start_soon(lambda: host.generate("wait one", role="monitor"))
        group.start_soon(lambda: host.generate("wait two", role="reviewer"))
        # a model of the pool named without a role uses the pool too
        group.start_soon(lambda: host.generate("wait three", model="billing/shared-c"))
        group.start_soon(lambda: host.generate("wait four", role="summary"))
        await anyio.wait_all_tasks_blocked()
        during = _read(counts)
        _GATE[0].set()
    after = _read(counts)

    assert during is not None and during.roles is not None
    assert [
        (r.role, r.pool, r.connections, r.max_connections, r.adaptive_max_connections)
        for r in during.roles
    ] == [
        ("monitor", 1, 3, 4, None),
        ("reviewer", 1, 3, 4, None),
        ("summary", 2, 1, None, 50),
    ]
    assert after.roles is not None
    assert [r.connections for r in after.roles] == [0, 0, 0]
    assert [r.calls for r in after.roles] == [1, 1, 1]
    # the call made through no role is counted apart, never by its model
    assert after.other is not None
    assert (after.other.calls, after.other.input_tokens) == (1, 2)
    assert "shared-c" not in after.model_dump_json()
    assert "secret" not in after.model_dump_json()


async def _raised(host: SidecarHost, **named: Any) -> tuple[type, str]:
    with pytest.raises(Exception) as raised:
        await host.generate("one two", **named)
    return type(raised.value), str(raised.value)


@pytest.mark.anyio
@_ON_ASYNCIO
@pytest.mark.parametrize(
    "named",
    [
        pytest.param({"role": "made-up"}, id="a role not configured"),
        pytest.param({"model": "no-such-provider/x"}, id="an unknown provider"),
        pytest.param({"model": "needs-key/x"}, id="a missing API key"),
        pytest.param({"model": "unkeyed/x"}, id="a pool key that raises"),
    ],
)
async def test_a_call_that_never_reaches_a_model_is_counted_failed_and_raises_unchanged(
    named: dict[str, Any],
) -> None:
    uncounted = await _raised(SidecarHost({"monitor": "billing/a"}), **named)
    host = SidecarHost({"monitor": "billing/a"})
    counts = _counting(host)

    counted = await _raised(host, **named)

    assert counted == uncounted
    read = _read(counts)
    assert read.other is not None
    assert (read.other.calls, read.other.failed) == (1, 1)
    assert _used(_row(read, "monitor")) == (0, 0, 0, 0)
    assert _row(read, "monitor")["connections"] == 0


@pytest.mark.anyio
@_ON_ASYNCIO
async def test_a_call_ends_out_of_flight_even_if_adding_its_usage_raises(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def refuses(*args: Any) -> None:
        raise RuntimeError("usage refused")

    monkeypatch.setattr(sidecar_host, "add_usage", refuses)
    host = SidecarHost({"monitor": "billing/a"})
    counts = _counting(host)

    with noting_models(), pytest.raises(RuntimeError, match="usage refused"):
        await host.generate("one two")

    row = _row(_read(counts), "monitor")
    assert row["connections"] == 0
    # the model's call itself returned, billed, before the host's own
    # bookkeeping raised
    assert _used(row) == (1, 0, 2, 2)


@pytest.mark.anyio
@_ON_ASYNCIO
async def test_a_call_cancelled_after_it_was_billed_adds_what_it_was_billed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import inspect_ai.hooks._hooks as hooks

    billed = anyio.Event()

    async def held(**kwargs: Any) -> None:
        # inspect_ai has counted the call's usage, and tells its hooks of it
        billed.set()
        await anyio.sleep_forever()

    monkeypatch.setattr(hooks, "emit_model_usage", held)
    host = SidecarHost({"monitor": "billing/a"})
    counts = _counting(host)

    with noting_models() as noted:
        async with anyio.create_task_group() as group:
            group.start_soon(lambda: host.generate("one two three"))
            await billed.wait()
            group.cancel_scope.cancel()

    row = _row(_read(counts), "monitor")
    assert _used(row) == (1, 0, 3, 2)
    assert row["connections"] == 0
    # as the record log has it
    usage = noted.billed[ModelUsed("monitor", "billing/a")]
    assert (usage.input_tokens, usage.output_tokens) == (3, 2)


@pytest.mark.anyio
@_ON_ASYNCIO
async def test_connections_pass_the_limit_while_calls_wait_for_one() -> None:
    _GATE[:] = [anyio.Event()]
    host = SidecarHost(
        {
            "monitor": ModelConfig(
                model="billing/one-at-a-time", config=GenerateConfig(max_connections=1)
            )
        }
    )
    counts = _counting(host)
    during: ModelRolesResponse | None = None

    async with anyio.create_task_group() as group:
        for n in range(3):
            group.start_soon(host.generate, f"wait {n}")
        await anyio.wait_all_tasks_blocked()
        during = _read(counts)
        _GATE[0].set()

    assert during is not None
    row = _row(during, "monitor")
    assert (row["connections"], row["max_connections"]) == (3, 1)
    assert _row(_read(counts), "monitor")["connections"] == 0


@pytest.mark.parametrize(
    ("connections", "limit", "adaptive"),
    [
        pytest.param({"max_connections": 6}, 6, None, id="set by the operator"),
        pytest.param(
            {"adaptive_connections": False}, 10, None, id="the provider's default"
        ),
        pytest.param({"adaptive_connections": 40}, None, 40, id="adapting"),
    ],
)
def test_a_pools_limit_is_the_operators_the_providers_or_adapting(
    connections: dict[str, Any], limit: int | None, adaptive: int | None
) -> None:
    host = SidecarHost(
        {
            "monitor": ModelConfig(
                model="billing/a", config=GenerateConfig(**connections)
            )
        }
    )

    (row,) = host.role_rows()

    # inspect_ai's default for a provider that sets none of its own
    assert (row.max_connections, row.adaptive_max_connections) == (limit, adaptive)


@pytest.mark.parametrize("default", [RuntimeError("no default"), 0])
def test_a_providers_default_that_cant_be_read_is_no_limit(
    default: BaseException | int, monkeypatch: pytest.MonkeyPatch
) -> None:
    def read(self: ModelAPI) -> int:
        if isinstance(default, BaseException):
            raise default
        return default

    host = SidecarHost(
        {
            "monitor": ModelConfig(
                model="billing/a", config=GenerateConfig(adaptive_connections=False)
            )
        }
    )
    monkeypatch.setattr(ModelAPI, "max_connections", read)

    (row,) = host.role_rows()

    assert row.max_connections is None


@pytest.mark.anyio
@_ON_ASYNCIO
async def test_a_role_not_configured_adds_no_row() -> None:
    host = SidecarHost({"monitor": "billing/a"})
    counts = _counting(host)

    await host.generate("one two", role="made-up", model="billing/elsewhere")

    read = _read(counts)
    assert read.roles is not None
    assert [r.role for r in read.roles] == ["monitor"]
    assert read.roles[0].calls == 0
    assert read.other is not None
    assert (read.other.calls, read.other.input_tokens) == (1, 2)


@pytest.mark.anyio
@_ON_ASYNCIO
async def test_a_host_with_no_roles_has_no_rows() -> None:
    host = SidecarHost()
    counts = _counting(host)

    await host.generate("one", model="billing/a")

    read = _read(counts)
    assert read.roles == []
    assert read.other is not None
    assert read.other.calls == 1


def test_a_host_other_than_the_servers_own_is_not_counted() -> None:
    assert _read(None) == ModelRolesResponse(since=STARTED, roles=None, other=None)


@pytest.mark.anyio
@_ON_ASYNCIO
async def test_a_host_counts_no_call_until_told_where() -> None:
    host = SidecarHost({"monitor": "billing/a"})
    await host.generate("before")
    counts = _counting(host)
    await host.generate("after")

    assert _row(_read(counts), "monitor")["calls"] == 1
    with pytest.raises(ValueError, match="already counts"):
        host.count_roles(RoleCounts([]))


# --- through the handler and the route ---


@protocol
def _asks(prompt: str) -> Protocol:
    async def decide(
        context: Context, step: BeforeGenerate, escalations: Escalations
    ) -> Decision | None:
        await context.host.generate(prompt)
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


_CLOCKED = frozenset({"time", "judging_time", "record_log"})
"""The only keys of the record log's entries that differ between two runs of the same traffic, counted or not: when each entry was written, how long the judging took, and the id of each run's record log. Every other key, and the entries' order, is compared."""


def _steady(entry: Any) -> Any:
    if isinstance(entry, dict):
        return {
            key: None if key in _CLOCKED else _steady(value)
            for key, value in cast(dict[str, Any], entry).items()
        }
    if isinstance(entry, list):
        return [_steady(item) for item in cast(list[Any], entry)]
    return entry


@pytest.mark.anyio
@_ON_ASYNCIO
async def test_counting_roles_leaves_the_outcomes_and_the_record_log_in_order_but_for_its_clock() -> (
    None
):
    # the same traffic, uncounted and counted: the entries are compared in the
    # order written, with only the keys in _CLOCKED masked
    runs: list[tuple[list[str], list[str]]] = []
    billed: list[tuple[int, int]] = []
    for counting in (False, True):
        lines = _Lines()
        host = SidecarHost({"monitor": "billing/a"})
        counts = _counting(host) if counting else None
        handler = Handler(_asks("one two three"), record_log=lines, host=host)
        answers: list[str] = []
        for n in range(3):
            answers.append(
                repr(await handler.request(request(f"c-{n}", user_text=f"Hi {n}")))
            )
            # the call ends as its reply is handed over
            answers.append(
                repr(await handler.reply(reply(message(weather("Oslo")), id=f"c-{n}")))
            )
        entries = lines.entries(handler)
        runs.append((answers, [json.dumps(_steady(e)) for e in entries]))
        if counts is not None:
            row = _row(_read(counts), "monitor")
            billed.append((row["input_tokens"], row["output_tokens"]))
            usage = [
                u["usage"]
                for e in entries
                for u in e.get("judging_usage", [])
                if u["role"] == "monitor"
            ]
            billed.append(
                (
                    sum(u["input_tokens"] for u in usage),
                    sum(u["output_tokens"] for u in usage),
                )
            )

    (without, logged_without), (counted, logged_counted) = runs
    assert counted == without == [repr(Pass())] * 6
    assert logged_counted == logged_without
    # the route's tokens are those the record log writes as the judging's
    counted_tokens, logged_tokens = billed
    assert counted_tokens == logged_tokens == (9, 6)


@pytest.mark.anyio
@_ON_ASYNCIO
async def test_the_answer_holds_counts_and_nothing_else() -> None:
    host = SidecarHost(
        {
            "monitor": "billing/shared-a",
            "reviewer": ModelConfig(
                model="billing/b", config=GenerateConfig(max_connections=8)
            ),
        }
    )
    counts = _counting(host)
    handler = Handler(_asks("please fail"), host=host)

    # a protocol that raises fails the layer, as its judge model's error
    with pytest.raises(RuntimeError, match=MARKER):
        await handler.request(request("a", user_text="Hi"))

    # as the route sends it
    sent = _read(counts).model_dump_json()
    body = json.loads(sent)
    assert set(body) == {"since", "roles", "other"}
    assert body["since"] == "2026-12-20T10:15:07Z"
    assert body["other"] == {
        "calls": 0,
        "failed": 0,
        "input_tokens": 0,
        "output_tokens": 0,
    }
    assert body["roles"] == [
        {
            "role": "monitor",
            "model": "billing/shared-a",
            "calls": 1,
            "failed": 1,
            "input_tokens": 0,
            "output_tokens": 0,
            "connections": 0,
            "max_connections": None,
            "adaptive_max_connections": 300,
            "pool": 1,
        },
        {
            "role": "reviewer",
            "model": "billing/b",
            "calls": 0,
            "failed": 0,
            "input_tokens": 0,
            "output_tokens": 0,
            "connections": 0,
            "max_connections": 8,
            "adaptive_max_connections": None,
            "pool": 2,
        },
    ]
    # no error message, nor the pool's key
    assert MARKER not in sent
    assert "secret" not in sent
    assert "acct" not in sent


@pytest.mark.parametrize(
    ("first", "second", "limit"),
    [
        pytest.param("a", "b", 7, id="defaults differing by model"),
        pytest.param("a", "raises", 7, id="the second's default raising"),
        pytest.param("raises", "a", None, id="the first's default raising"),
    ],
)
def test_roles_of_one_pool_have_its_one_limit_from_its_first_role(
    first: str, second: str, limit: int | None
) -> None:
    unset = GenerateConfig(adaptive_connections=False)
    host = SidecarHost(
        {
            "monitor": ModelConfig(model=f"defaults/{first}", config=unset),
            "reviewer": ModelConfig(model=f"defaults/{second}", config=unset),
        }
    )

    rows = host.role_rows()

    assert [(row.pool, row.max_connections) for row in rows] == [
        (1, limit),
        (1, limit),
    ]
