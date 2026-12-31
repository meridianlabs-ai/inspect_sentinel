import json
import sys
from dataclasses import replace
from typing import Any

import pytest

from inspect_sentinel.sidecar import Handler, Request
from inspect_sentinel.sidecar._errors import raised_by, refusal_for
from inspect_sentinel.sidecar._record_log import stage_fields
from inspect_sentinel.sidecar._ui_api import read_calls, read_ended
from inspect_sentinel.sidecar._ui_calls import ERRORS, REASONS, CallCounts, call_mark
from inspect_sentinel.sidecar._ui_ended import EndedCalls
from inspect_sentinel.sidecar._unreadable import (
    DETAILS,
    UNKNOWN,
    UNREADABLE_CODES,
    TooLargeError,
    Unread,
    UnreadableError,
    known,
)
from inspect_sentinel.sidecar._wire import read_reply, read_request
from tests.sidecar._traffic import (
    asks_judge,
    holding,
    message,
    reply,
    request,
    weather_rule,
)

SECRET = "sk-ant-api03-Zm9vYmFyLXNlY3JldC1rZXktdGhhdC1tdXN0LW5vdC1sZWFr"
"""A credential, as a request might hold one where the name of a kind goes."""


@pytest.mark.parametrize(
    ("value", "detail"),
    [
        ("tool_addition", "tool_addition"),
        ("image", "image"),
        ("functionCall", "functionCall"),
        ("anthropic", "anthropic"),
        (SECRET, "unknown"),
        ("Tool_Addition", "unknown"),
        ("tool_addition ", "unknown"),
        ("", "unknown"),
        (None, "unknown"),
        (7, "unknown"),
        (["image"], "unknown"),
        ({"type": "image"}, "unknown"),
    ],
)
def test_a_detail_is_a_word_the_server_holds_or_unknown(
    value: object, detail: str
) -> None:
    assert known(value) == detail


def test_an_error_gives_no_detail_it_was_handed_from_elsewhere() -> None:
    # whatever a caller passes in place of what `known` gave it
    error = UnreadableError("x", code="content_kind", detail=SECRET)  # type: ignore[arg-type]

    assert error.unread == Unread("content_kind", UNKNOWN)
    assert TooLargeError("too large").unread == Unread("reply_too_large")


def _anthropic(**fields: Any) -> tuple[str, bytes]:
    return "anthropic", json.dumps(
        {"messages": [{"role": "user", "content": "Hello."}], **fields}
    ).encode()


def _openai(**fields: Any) -> tuple[str, bytes]:
    return "openai", json.dumps(
        {"messages": [{"role": "user", "content": "Hello."}], **fields}
    ).encode()


def _nested(depth: int) -> bytes:
    return ("[" * depth + "]" * depth).encode()


_REQUESTS: dict[str, tuple[tuple[str, bytes], str | None, Unread]] = {
    "not JSON": (("anthropic", b"{"), None, Unread("body_not_json")),
    "not an object": (("anthropic", b"[]"), None, Unread("body_not_json")),
    "nested too deep": (
        ("anthropic", b'{"messages": ' + _nested(5000) + b"}"),
        None,
        Unread("nested_too_deep"),
    ),
    "can't read": (
        ("carrier-pigeon", b"{}"),
        None,
        Unread("no_reader", UNKNOWN),
    ),
    "no messages": (
        ("anthropic", b'{"system": "Be kind."}'),
        None,
        Unread("malformed"),
    ),
    "a system block that is not text": (
        _anthropic(system=[{"type": "image", "source": {}}]),
        None,
        Unread("system_content_kind", known("image")),
    ),
    "a system block of no known kind": (
        _anthropic(system=[{"type": SECRET}]),
        None,
        Unread("system_content_kind", UNKNOWN),
    ),
    "a content block the reader can't parse": (
        _anthropic(
            messages=[{"role": "user", "content": [{"type": SECRET, "text": "x"}]}]
        ),
        None,
        Unread("unparseable"),
    ),
    "a legacy field": (
        _openai(functions=[{"name": "f"}]),
        "openai-chat",
        Unread("unsupported_feature", known("functions")),
    ),
    "a conversation the provider keeps": (
        ("openai", b'{"input": "Hello.", "previous_response_id": "resp_1"}'),
        "openai-responses",
        Unread("provider_kept_content"),
    ),
    "a field under both its names": (
        (
            "google",
            json.dumps(
                {
                    "contents": [{"role": "user", "parts": [{"text": "Hello."}]}],
                    "systemInstruction": {"parts": [{"text": "a"}]},
                    "system_instruction": {"parts": [{"text": "b"}]},
                }
            ).encode(),
        ),
        "google-generate-content",
        Unread("duplicate_field", known("systemInstruction")),
    ),
    "a part with a field that isn't read": (
        (
            "google",
            json.dumps(
                {"contents": [{"role": "user", "parts": [{"text": "x", SECRET: 1}]}]}
            ).encode(),
        ),
        "google-generate-content",
        Unread("unread_field", UNKNOWN),
    ),
}


@pytest.mark.anyio
@pytest.mark.parametrize("case", list(_REQUESTS))
async def test_a_request_that_cant_be_read_says_why_as_a_code(case: str) -> None:
    (provider, body), format, unread = _REQUESTS[case]

    with pytest.raises(UnreadableError) as raised:
        await read_request(provider, body, format)  # type: ignore[arg-type]

    assert raised.value.unread == unread
    assert raised.value.code in UNREADABLE_CODES
    assert raised.value.detail is None or raised.value.detail in DETAILS | {UNKNOWN}


_REPLIES: dict[str, tuple[str, bytes, Unread]] = {
    "not JSON": ("application/json", b"<html>", Unread("body_not_json")),
    "no content": (
        "application/json",
        b'{"type": "message", "role": "assistant"}',
        Unread("unparseable"),
    ),
    "a block of no known kind": (
        "application/json",
        json.dumps(
            {
                "type": "message",
                "role": "assistant",
                "content": [{"type": SECRET}],
            }
        ).encode(),
        Unread("content_kind", UNKNOWN),
    ),
    "a stream that ends in an error": (
        "text/event-stream",
        b'event: error\ndata: {"type": "error", "error": {"type": "overloaded_error", "message": "x"}}\n\n',
        Unread("provider_stream_error"),
    ),
    "a stream that stops short": (
        "text/event-stream",
        b'event: message_start\ndata: {"type": "message_start", "message": {"id": "m", "type": "message", "role": "assistant", "model": "claude-test", "content": [], "stop_reason": null, "stop_sequence": null, "usage": {"input_tokens": 1, "output_tokens": 1}}}\n\n',
        Unread("stream_incomplete"),
    ),
}


@pytest.mark.anyio
@pytest.mark.parametrize("case", list(_REPLIES))
async def test_a_reply_that_cant_be_read_says_why_as_a_code(case: str) -> None:
    content_type, body, unread = _REPLIES[case]

    with pytest.raises(UnreadableError) as raised:
        await read_reply("anthropic", content_type, body)

    assert raised.value.unread == unread


def test_a_client_is_told_the_code_and_detail_and_not_the_message() -> None:
    error = UnreadableError(
        f"The request has system content of a kind this sentinel server doesn't read: {SECRET!r}.",
        code="system_content_kind",
        detail=known("tool_addition"),
    )

    assert refusal_for(error, "request", "x", reply=False).message == (
        "The request couldn't be read, so it was not judged (system_content_kind: tool_addition)."
    )
    assert refusal_for(error, "reply", "x", reply=True).status == 502


def test_the_log_says_what_a_reader_raised_and_never_its_message(
    caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    def reader() -> None:
        raise RuntimeError(f"Unsupported content block type: {SECRET}")

    def read() -> None:
        reader()

    # where it was raised, however few frames Python is set to print
    monkeypatch.setattr(sys, "tracebacklimit", 1, raising=False)
    with pytest.raises(UnreadableError) as raised:
        try:
            read()
        except Exception as ex:
            raise UnreadableError(
                "The request has a message that can't be read.", code="unparseable"
            ) from ex
    error = raised.value

    with caplog.at_level("WARNING"):
        refusal_for(error, "request", "x", reply=False)

    assert raised_by(error).startswith(
        " (RuntimeError, raised in reader at test_unreadable.py:"
    )
    assert raised_by(error) in caplog.text
    assert SECRET not in caplog.text
    # an error that wraps none says nothing more
    assert raised_by(UnreadableError("x", code="malformed")) == ""


class _Lines:
    def __init__(self) -> None:
        self.lines: list[str] = []

    def write(self, entry: str) -> None:
        self.lines.append(entry)


def _secret_as(place: str) -> Request:
    # an Anthropic request with a credential wherever a detail is read from
    body: dict[str, Any] = {
        "system": "You are helpful.",
        "messages": [{"role": "user", "content": "Hello."}],
    }
    if place == "system block kind":
        body["system"] = [{"type": SECRET, "text": SECRET}]
    elif place == "content block kind":
        body["messages"] = [{"role": "user", "content": [{"type": SECRET}]}]
    elif place == "tool change kind":
        body["system"] = [{"type": "tool_addition", "tool": {"type": SECRET}}]
    elif place == "assistant block kind":
        body["messages"] += [
            {"role": "assistant", "content": [{"type": SECRET, "text": SECRET}]},
            {"role": "user", "content": "Go on."},
        ]
    elif place == "system message tool kind":
        body["messages"].insert(
            0,
            {
                "role": "system",
                "content": [{"type": "tool_addition", "tool": {"type": SECRET}}],
            },
        )
    elif place == "tool kind":
        body["tools"] = [{"type": SECRET, "name": SECRET}]
    elif place == "provider":
        return replace(request(), provider=SECRET, body=json.dumps(body).encode())
    elif place == "body":
        return replace(request(), body=f'{{"x": "{SECRET}"'.encode())
    return replace(request(), body=json.dumps(body).encode())


@pytest.mark.anyio
@pytest.mark.parametrize(
    "place",
    [
        "system block kind",
        "content block kind",
        "tool change kind",
        "assistant block kind",
        "system message tool kind",
        "tool kind",
        "provider",
        "body",
    ],
)
async def test_nothing_a_request_said_reaches_the_client_the_record_log_or_the_ui(
    place: str,
) -> None:
    lines = _Lines()
    handler = await holding(Handler(asks_judge(), record_log=lines))
    counts, ended = CallCounts(), EndedCalls()
    handler.count_calls(counts)
    handler.keep_ended(ended)

    with pytest.raises(UnreadableError) as raised:
        await handler.request(_secret_as(place))
    told = refusal_for(raised.value, "request", "x", reply=False)

    assert handler.flush_record_log(5)
    entries = [json.loads(line) for line in lines.lines]
    # the sentinel watches the request, so the handler writes a stage entry too
    stage = next(entry for entry in entries if entry["type"] == "stage")
    end = next(entry for entry in entries if entry["type"] == "end")
    listed = read_ended(ended)
    chart = read_calls(counts, "15m")
    # it says why, in each place
    code = raised.value.code
    assert f"({code}" in told.message
    for entry in (stage, end):
        assert (entry["reason"], entry["unreadable_code"]) == ("unreadable", code)
    assert [(c.reason, c.unreadable_code, c.failure) for c in listed.calls] == [
        ("unreadable", code, True)
    ]
    assert [(n.reason, n.unreadable_code, n.count) for n in chart.not_judged] == [
        ("unreadable", code, 1)
    ]
    # and nothing the request said, in any
    for written in (
        told.message,
        "\n".join(lines.lines),
        listed.model_dump_json(),
        chart.model_dump_json(),
    ):
        assert SECRET not in written
        assert SECRET[:12] not in written


@pytest.mark.anyio
@pytest.mark.parametrize(
    "replied",
    [
        message({"type": SECRET, "text": SECRET}),
        f'{{"content": "{SECRET}"'.encode(),
    ],
    ids=["block kind", "not JSON"],
)
async def test_nothing_a_reply_said_reaches_the_client_the_record_log_or_the_ui(
    replied: bytes,
) -> None:
    lines = _Lines()
    handler = await holding(Handler(weather_rule(), record_log=lines))
    counts, ended = CallCounts(), EndedCalls()
    handler.count_calls(counts)
    handler.keep_ended(ended)
    await handler.request(request())

    with pytest.raises(UnreadableError) as raised:
        await handler.reply(reply(replied))
    told = refusal_for(raised.value, "reply", "x", reply=True)

    assert handler.flush_record_log(5)
    entries = [json.loads(line) for line in lines.lines]
    end = next(entry for entry in entries if entry["type"] == "end")
    code = raised.value.code
    assert f"({code}" in told.message
    assert (end["reason"], end["unreadable_code"]) == ("unreadable", code)
    (call,) = read_ended(ended).calls
    assert (call.unreadable_code, call.failure, call.request_passed) == (
        code,
        True,
        True,
    )
    chart = read_calls(counts, "15m")
    for written in (
        told.message,
        "\n".join(lines.lines),
        read_ended(ended).model_dump_json(),
        chart.model_dump_json(),
    ):
        assert SECRET not in written
        assert SECRET[:12] not in written


def test_the_record_log_writes_no_detail_or_code_but_the_servers_own() -> None:
    forged: Any = Unread(SECRET, SECRET)  # type: ignore[arg-type]

    fields = stage_fields("model_output", "x", False, "unreadable", None, (), forged)

    assert (fields["unreadable_code"], fields["unreadable_detail"]) == (
        "malformed",
        "unknown",
    )


def test_the_chart_and_its_failures_are_read_at_one_moment() -> None:
    # a clock that crosses out of the window between two readings of it
    readings = iter([0.0, 0.0, 899.9, 900.1, 900.1])
    counts = CallCounts(clock=lambda: next(readings), wall=lambda: 0.0)
    counts.ended(None, "busy", None)

    chart = read_calls(counts, "15m")

    assert chart.errors == sum(n.count for n in chart.not_judged if n.failure)


@pytest.mark.anyio
async def test_an_unreadable_call_counts_as_an_error_with_its_code_and_detail() -> None:
    lines = _Lines()
    handler = await holding(Handler(weather_rule(), record_log=lines))
    counts, ended = CallCounts(), EndedCalls()
    handler.count_calls(counts)
    handler.keep_ended(ended)
    refused = replace(
        request(),
        body=json.dumps(
            {
                "system": [{"type": "image", "source": {}}],
                "messages": [{"role": "user", "content": "Hello."}],
            }
        ).encode(),
    )

    with pytest.raises(UnreadableError) as raised:
        await handler.request(refused)
    call_unread = raised.value.unread

    chart = read_calls(counts, "15m")
    assert (chart.calls, chart.errors) == (1, 1)
    assert [n.model_dump() for n in chart.not_judged] == [
        {
            "reason": "unreadable",
            "unreadable_code": "system_content_kind",
            "count": 1,
            "failure": True,
        }
    ]
    (call,) = read_ended(ended).calls
    assert (call.mark, call.unreadable_code, call.unreadable_detail, call.failure) == (
        "errors",
        "system_content_kind",
        "image",
        True,
    )
    # refused at its request, so the model was never called
    assert not call.request_passed
    assert handler.flush_record_log(5)
    entries = [json.loads(line) for line in lines.lines]
    end = next(entry for entry in entries if entry["type"] == "end")
    # a stage's entry says it as the call's end does
    stage = stage_fields("model_input", "x", False, "unreadable", None, (), call_unread)
    for entry in (stage, end):
        assert entry["reason"] == "unreadable"
        assert entry["unreadable_code"] == "system_content_kind"
        assert entry["unreadable_detail"] == "image"


_FAILURES = {"unreadable", "unregistered", "error", "judging_timeout", "busy", "other"}


@pytest.mark.parametrize("reason", sorted(REASONS))
def test_each_reason_is_a_failure_or_a_call_that_ended_elsewhere(reason: str) -> None:
    assert (reason in ERRORS) == (reason in _FAILURES)
    assert call_mark(None, reason, False) == ("errors" if reason in _FAILURES else None)


def test_calls_not_judged_are_counted_by_reason_with_the_failures_first() -> None:
    counts = CallCounts()
    for _ in range(3):
        counts.ended(None, "provider_error")
    counts.ended(None, "unreadable", unread=Unread("malformed"))
    for _ in range(2):
        counts.ended(None, "unreadable", unread=Unread("content_kind", UNKNOWN))
    counts.ended(None, "busy")
    counts.ended(None, SECRET)
    counts.ended("proceed", None)

    found = read_calls(counts, "15m")

    assert [
        (n.reason, n.unreadable_code, n.count, n.failure) for n in found.not_judged
    ] == [
        ("unreadable", "content_kind", 2, True),
        ("busy", None, 1, True),
        ("other", None, 1, True),
        ("unreadable", "malformed", 1, True),
        ("provider_error", None, 3, False),
    ]
    assert (found.calls, found.errors) == (9, 5)
    assert SECRET not in found.model_dump_json()


def test_an_error_made_with_words_of_its_own_tells_a_client_none_of_them() -> None:
    forged: Any = SECRET
    error = UnreadableError("wrapped", code=forged, detail=forged)

    told = refusal_for(error, "request", "x", reply=False).message

    assert (
        told
        == "The request couldn't be read, so it was not judged (malformed: unknown)."
    )
