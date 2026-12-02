from __future__ import annotations

import json
import logging
import sys
import time
import uuid
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any, Literal, Protocol, TextIO, TypeAlias

from .._context import Context, InspectSample
from .._report import Decision, Failed, Report, Reported
from .._step import Step
from .._times import FunctionTimes
from ._host import ListRecorder, Record, Stage
from ._review import Review

logger = logging.getLogger(__name__)

RECORD_LOG_VERSION = 1
"""The version of the record log's entries, which every entry carries as `version`."""

RecordLogFallback: TypeAlias = Literal["fail_open", "fail_closed"]
"""What becomes of a call whose entry can't be written to the record log: `fail_open` lets it go ahead, with a warning, and `fail_closed` refuses it as a call the sentinel couldn't judge, with the reason `unlogged`. As the LiteLLM guardrail's `unreachable_fallback` names its two choices."""


class RecordLogError(Exception):
    """An entry couldn't be written to the record log: its destination failed, or the entry couldn't be written as JSON."""


class RecordLog(Protocol):
    """Where the sidecar writes its record log: a destination that takes each entry as it is made, and gives the sidecar no way to change or delete one.

    Keeping what was written from being rewritten is the destination's own, and the operator's: the sidecar only adds. Only the one implementation exists, `StdoutRecordLog`. Another destination, such as write-once cloud storage, implements this too.
    """

    def write(self, entry: str) -> None:
        """Write one entry, as soon as it is made.

        Args:
            entry: The entry, as one line of JSON without its line end.

        Raises:
            RecordLogError: If the entry couldn't be written.
        """
        ...


class StdoutRecordLog:
    """The record log as lines of JSON on the sidecar's standard output, each written and flushed as it is made. The operator's log system keeps them."""

    def __init__(self, stream: TextIO | None = None) -> None:
        """Create the destination.

        Args:
            stream: Where to write, for a test. The process's standard output, as it is at each write, if None.
        """
        self._stream = stream

    def write(self, entry: str) -> None:
        """Write one entry and flush it, so that it leaves the sidecar at once.

        Raises:
            RecordLogError: If standard output is closed, or its reader has gone, as with a broken pipe.
        """
        stream = self._stream if self._stream is not None else sys.stdout
        try:
            stream.write(entry + "\n")
            stream.flush()
        except (OSError, ValueError) as ex:
            # ValueError: a stream that was closed
            raise RecordLogError(
                f"Standard output can't be written to: {type(ex).__name__}: {ex}"
            ) from ex


@dataclass
class Where:
    """The call an entry is about, as the sidecar knows it at the time. The handler fills it in as it learns more, and a model call paused for a person moves it to each try the proxy passes on."""

    exchange: str
    """The proxy's id for the exchange, as its hook sent it as `id`."""
    proxy_call_id: str | None = None
    """The proxy's own id for the call, where its hook sent one, such as LiteLLM's call id or Envoy's `x-request-id`."""
    run: str | None = None
    """The sidecar's key for the call's run, once it is known."""
    conversation: str | None = None
    """The sidecar's key for the call's conversation, once it is known."""
    sample: InspectSample | None = None
    """The sample an Inspect eval named, for a request whose header passed the check."""
    request_id: str | None = None
    """The eval's id for the call, its `x-irid`."""
    unlogged: bool = False
    """Whether an entry about the call couldn't be written while the exchange was judged."""

    @property
    def generate_id(self) -> str:
        """What a generate stage's entries name its step by: the call's `x-irid` for an eval's call, which a retry by the provider's SDK keeps, otherwise the proxy's id for the exchange, which the request and its reply share. The sidecar never learns the generate's own id in Inspect."""
        return self.request_id if self.request_id is not None else self.exchange


class EntryWriter:
    """Numbers each entry of the sidecar's record log and writes it to its destination, as it is made.

    Every entry names the log, a fresh id made when the sidecar starts, and has a number from 1, so that a reader can see that one is missing. An entry that can't be written keeps its number, and a warning goes to the sidecar's own log. Whether the call it is about goes ahead is the `fallback`'s to say.
    """

    def __init__(
        self, log: RecordLog, sentinel: str, fallback: RecordLogFallback
    ) -> None:
        """Create the writer, with a new id for its log.

        Args:
            log: The destination.
            sentinel: The name of the sentinel the sidecar runs, which every entry carries.
            fallback: What becomes of a call whose entry can't be written.
        """
        self.id = uuid.uuid4().hex
        """The log's id, made when the sidecar starts."""
        self.fallback: RecordLogFallback = fallback
        self._log = log
        self._sentinel = sentinel
        self._sequence = 0
        # the number of the first entry lost since entries were last written
        self._lost_from: int | None = None

    def write(
        self,
        entry_type: Literal["record", "stage", "review"],
        where: Where,
        fields: Callable[[], Mapping[str, Any]],
    ) -> bool:
        """Write one entry about a call.

        Args:
            entry_type: What the entry is.
            where: The call it is about. It is marked `unlogged` if the entry can't be written.
            fields: The entry's own fields, made here so that a field that can't be written as JSON fails the entry, and not the caller.

        Returns:
            Whether the entry was written.
        """
        self._sequence += 1
        sequence = self._sequence
        try:
            entry = {
                "record_log": self.id,
                "version": RECORD_LOG_VERSION,
                "sequence": sequence,
                "time": time.time(),
                "type": entry_type,
                "sentinel": self._sentinel,
                **_where(where),
                **fields(),
            }
            line = json.dumps(entry, allow_nan=False)
            self._log.write(line)
        except (RecordLogError, TypeError, ValueError) as ex:
            # Logged and gone on from, unless the fallback refuses the call:
            # an agent shouldn't stop because its log broke. The entry's
            # number is left out of the log, which shows the gap.
            where.unlogged = True
            if self._lost_from is None:
                self._lost_from = sequence
                logger.warning(
                    "The record log %s couldn't be written from entry %d on, which was about the exchange %r (%s: %s). %s",
                    self.id,
                    sequence,
                    where.exchange,
                    type(ex).__name__,
                    ex,
                    "Calls whose entries can't be written are refused."
                    if self.fallback == "fail_closed"
                    else "Calls go ahead without their entries.",
                )
            return False
        if self._lost_from is not None:
            logger.warning(
                "The record log %s is written again from entry %d. Entries %d to %d were lost.",
                self.id,
                sequence,
                self._lost_from,
                sequence - 1,
            )
            self._lost_from = None
        return True


def _where(where: Where) -> dict[str, Any]:
    named: dict[str, Any] = {
        "run": where.run,
        "conversation": where.conversation,
        "exchange": where.exchange,
    }
    if where.proxy_call_id is not None:
        named["proxy_call_id"] = where.proxy_call_id
    sample = where.sample
    if sample is not None:
        named |= {
            "eval_id": sample.eval_id,
            "task": sample.task,
            "sample_id": sample.sample_id,
            "epoch": sample.epoch,
            "sample_uuid": sample.sample_uuid,
            "attempt": sample.attempt,
            "attempt_number": sample.attempt_number,
            "request_id": where.request_id,
        }
    return named


def record_fields(record: Record, step_id: str) -> dict[str, Any]:
    """A record, under the names a `SentinelEvent` gives its fields, as Inspect's sidecar client writes one into an eval's log, with when its monitor or protocol ran on the step.

    Args:
        record: The record.
        step_id: The step's id: the tool call's at a tool stage, and at a generate stage what `Where.generate_id` gives.
    """
    fields: dict[str, Any] = {
        "stage": record.stage,
        "step_id": step_id,
        "factory": record.factory,
        "path": record.path,
    }
    detail = record.detail
    if isinstance(detail, Failed):
        fields |= {
            "kind": "observation",
            "status": "error",
            "function": detail.function,
            "error": f"{type(detail.error).__name__}: {detail.error}",
        }
    elif isinstance(detail, Reported):
        report: Report = detail.report
        fields |= {
            "kind": "decision" if isinstance(report, Decision) else "observation",
            "status": "superseded" if record.kind == "superseded" else "reported",
            "function": detail.function,
            # made as the entry is, so that a report that can't be written
            # as JSON fails the entry
            **report.model_dump(mode="json", exclude_defaults=True),
        }
    else:
        # a protocol is bypassed; a cancelled monitor's kind isn't recorded
        fields |= {
            "kind": "decision" if record.kind == "bypassed" else "observation",
            "status": record.kind,
        }
    if record.timestamp is not None:
        fields |= {
            "timestamp": record.timestamp,
            "completed": record.completed,
            "working_time": record.working_time,
        }
    return fields


def stage_fields(
    stage: Stage,
    step_id: str,
    judged: bool,
    reason: str | None,
    action: str | None,
) -> dict[str, Any]:
    """What became of one stage of a call, as `request_result`'s `stages` say it, with the action its decision took where it was judged.

    Args:
        stage: The stage.
        step_id: The step's id, as `record_fields` takes it.
        judged: Whether the sentinel judged the step.
        reason: Why it wasn't, where it wasn't.
        action: The action of the step's decision, where a protocol decided.
    """
    fields: dict[str, Any] = {"stage": stage, "step_id": step_id, "judged": judged}
    if reason is not None:
        fields["reason"] = reason
    if action is not None:
        fields["action"] = action
    return fields


def review_fields(review: Review, step_id: str, try_number: int) -> dict[str, Any]:
    """A question a sentinel asked a person, as `request_result`'s `reviews` say it, with the call named by its step's id.

    Args:
        review: The question's record, as it stands.
        step_id: The step's id, as `record_fields` takes it.
        try_number: The number of the try of the call that asked, from 1.
    """
    return {
        "stage": review.stage,
        "step_id": step_id,
        "id": review.id,
        "try_number": try_number,
        "asked": review.asked,
        "decision": review.decision,
        "reason": review.reason,
        "answered": review.answered,
        "resolution": review.resolution,
        "cause": review.cause,
        "resolved": review.resolved,
    }


class LoggedRecorder:
    """Keeps what the runner records in a `ListRecorder`, as the sidecar does without a record log, and hands each record on to be written as an entry as soon as it is kept."""

    takes_times = True

    def __init__(
        self, recorder: ListRecorder, kept: Callable[[Record], object]
    ) -> None:
        self._recorder = recorder
        self._kept = kept

    def record(
        self,
        context: Context,
        factory: str,
        step: Step,
        reported: Reported[Report],
        *,
        times: FunctionTimes | None = None,
    ) -> None:
        self._recorder.record(context, factory, step, reported, times=times)
        self._kept(self._recorder.records[-1])

    def failed(
        self,
        context: Context,
        factory: str,
        step: Step,
        failed: Failed,
        *,
        times: FunctionTimes | None = None,
    ) -> None:
        self._recorder.failed(context, factory, step, failed, times=times)
        self._kept(self._recorder.records[-1])

    def cancelled(
        self,
        context: Context,
        factory: str,
        step: Step,
        name: str,
        *,
        times: FunctionTimes | None = None,
    ) -> None:
        self._recorder.cancelled(context, factory, step, name, times=times)
        self._kept(self._recorder.records[-1])

    def bypassed(
        self,
        context: Context,
        factory: str,
        step: Step,
        name: str,
        *,
        times: FunctionTimes | None = None,
    ) -> None:
        self._recorder.bypassed(context, factory, step, name, times=times)
        self._kept(self._recorder.records[-1])

    def superseded(
        self,
        context: Context,
        factory: str,
        step: Step,
        reported: Reported[Decision],
        *,
        times: FunctionTimes | None = None,
    ) -> None:
        self._recorder.superseded(context, factory, step, reported, times=times)
        self._kept(self._recorder.records[-1])
