import dataclasses
from collections.abc import Mapping
from typing import Any, get_type_hints

from inspect_ai.model import ModelUsage
from inspect_ai.scorer import Target
from inspect_ai.util import Store
from pydantic import TypeAdapter
from pydantic_core import (
    PydanticSerializationError,
    from_json,
    to_json,
    to_jsonable_python,
)

from .._context import EvalContext
from .._report import Decision
from ._host import ModelUsed
from ._inspect_client import Exchange, Judged, Withheld, report_json
from ._load import Budget, TimeLeft
from ._review import Question, Receipt, Review
from ._state import Attempt, Conversation, Run, Tried
from ._ui_ended import CallDetail

_CONVERSATION = TypeAdapter(Conversation)


def write_conversation(conversation: Conversation) -> bytes:
    """A conversation as the JSON it is saved as, which `read_conversation` reads back. Each message it keeps is written once, in its pool."""
    return _CONVERSATION.dump_json(conversation)


def read_conversation(written: bytes) -> Conversation:
    """The conversation that `write_conversation` wrote: equal to the one written, and written again as the same JSON."""
    return _CONVERSATION.validate_json(written)


def write_run(run: Run) -> bytes:
    """A run as the JSON it is saved as, which `read_run` reads back: all it keeps but its conversations, which `write_conversation` writes one by one, and its sentinel's store. Two things kept on a try are not written: what the health UI keeps of its call's steps, and the function a question's record calls as its wait ends."""
    return to_json(
        {
            **_written(run, _RUN),
            "requests": {
                request: [_written_try(tried) for tried in tries]
                for request, tries in run.requests.items()
            },
            "eval": None if run.eval is None else _written_eval(run.eval),
        }
    )


def read_run(written: bytes) -> Run:
    """The run that `write_run` wrote, with no conversation and an empty store, which are kept apart from it. Its other fields are equal to those written, and it is written again as the same JSON."""
    kept: dict[str, Any] = from_json(written)
    return Run(
        **_read(kept, _RUN),
        requests={
            request: [_read_try(tried) for tried in tries]
            for request, tries in kept["requests"].items()
        },
        eval=None if kept["eval"] is None else _read_eval(kept["eval"]),
    )


def write_question(question: Question) -> bytes:
    """A question a sentinel asked a person as the JSON it is saved as, which `read_question` reads back: all of it but its record, the `Review`. The try that asked keeps that record, and it is written once, with the try (`write_run`)."""
    return to_json(_written(question, _QUESTION))


def read_question(written: bytes, review: Review) -> Question:
    """The question that `write_question` wrote: equal to the one written, and written again as the same JSON.

    Args:
        written: What `write_question` wrote.
        review: The question's record, as the try that asked keeps it, so that an answer goes on the one record.
    """
    question = Question(**_read(from_json(written), _QUESTION))
    question.review = review
    return question


def write_receipt(receipt: Receipt) -> bytes:
    """The receipt of an answer as the JSON it is saved as, which `read_receipt` reads back."""
    return _RECEIPT.dump_json(receipt)


def read_receipt(written: bytes) -> Receipt:
    """The receipt that `write_receipt` wrote: equal to the one written."""
    return _RECEIPT.validate_json(written)


def write_exchange(exchange: Exchange) -> bytes:
    """What was decided during an exchange as the JSON it is saved as, which `read_exchange` reads back. A decision is written as an eval is sent it, so one whose `metadata` can't be written as JSON is written with a note in its place."""
    return to_json(_written_exchange(exchange))


def read_exchange(written: bytes) -> Exchange:
    """What `write_exchange` wrote: an eval is told the same of it as of the one written, and it is written again as the same JSON."""
    return _read_exchange(from_json(written))


def write_attempt(attempt: Attempt) -> bytes:
    """A try of an eval's request as the JSON it is saved as, which `read_attempt` reads back: its state, what it reached and decided, and the questions it asked. What belongs to the process that judges it is not written: where the record log has it, whether its end is to be told, and how many judgings of it run."""
    return to_json(
        {
            **_written(attempt, _ATTEMPT),
            "judged": None
            if attempt.judged is None
            else _written_exchange(attempt.judged),
            "tried": _written_try(attempt.tried),
            "judging_usage": _BILLED.dump_python(
                list(attempt.judging_usage.items()), mode="json"
            ),
            "unshown": [_written(review, _REVIEW) for review in attempt.unshown],
        }
    )


def read_attempt(written: bytes) -> Attempt:
    """The try that `write_attempt` wrote: equal to the one written, with the questions it asked through a team's own tool, and written again as the same JSON. It is one no judging of this process runs, and whose end this process hasn't been asked to tell."""
    kept: dict[str, Any] = from_json(written)
    return Attempt(
        **_read(kept, _ATTEMPT),
        judged=None if kept["judged"] is None else _read_exchange(kept["judged"]),
        tried=_read_try(kept["tried"]),
        judging_usage=dict(_BILLED.validate_python(kept["judging_usage"])),
        unshown=[Review(**_read(review, _REVIEW)) for review in kept["unshown"]],
    )


def write_budget(budget: Budget) -> bytes:
    """What the clocks of a try have left as the JSON it is saved as, which `read_budget` reads back: how much judging the operator's clock has counted, and the moment the client's runs out, by the wall clock."""
    return _TIME_LEFT.dump_json(budget.left())


def read_budget(written: bytes) -> Budget:
    """The clocks of the try that `write_budget` wrote, as this process goes on with them: with as much judging left, and a client's clock that runs out at the same moment. Written again while nothing judges the try, they are the same JSON."""
    return Budget.resume(_TIME_LEFT.validate_json(written))


class UnsavableError(TypeError):
    """Raised when something a monitor or protocol kept in the sentinel's store can't be written as JSON, so the store can't be saved."""

    def __init__(self, key: str, why: str) -> None:
        super().__init__(
            f"What the sentinel's store keeps under {key!r} can't be written as JSON, so it can't be saved: {why}"
        )
        self.key = key
        """The key the value is kept under, which names the monitor or protocol and its field."""


def write_store(store: Store) -> bytes:
    """A sentinel's store as the JSON it is saved as, which `read_store` reads back: what its monitors and protocols keep with `store_as()`.

    A model, a dataclass, a date or a set is written as the JSON pydantic writes for it, so it is read back as a dict, a string or a list. A monitor that reads its state through `store_as()` is given it as the type its model declares.

    Raises:
        UnsavableError: If a value can't be written as JSON. It names the key the value is kept under.
    """
    written: dict[str, Any] = {}
    for key, value in store.items():
        try:
            written[key] = to_jsonable_python(value)
        except PydanticSerializationError as error:
            raise UnsavableError(key, str(error)) from error
    return to_json(written)


def read_store(written: bytes) -> Store:
    """The store that `write_store` wrote, each value as JSON holds it. It is written again as the same JSON."""
    return Store(from_json(written))


def _adapters(kind: type, *apart: str) -> dict[str, TypeAdapter[Any]]:
    # how each field of a dataclass is written, by its type, but for those
    # written apart
    hints = get_type_hints(
        kind, localns={"CallDetail": CallDetail}, include_extras=True
    )
    return {
        field.name: TypeAdapter(hints[field.name])
        for field in dataclasses.fields(kind)
        if field.name not in apart
    }


def _written(kept: object, adapters: Mapping[str, TypeAdapter[Any]]) -> dict[str, Any]:
    return {
        name: adapter.dump_python(getattr(kept, name), mode="json")
        for name, adapter in adapters.items()
    }


def _read(
    written: Mapping[str, Any], adapters: Mapping[str, TypeAdapter[Any]]
) -> dict[str, Any]:
    return {
        name: adapter.validate_python(written[name])
        for name, adapter in adapters.items()
    }


_RUN = _adapters(Run, "store", "conversations", "requests", "eval")
_TRIED = _adapters(Tried, "detail", "judging_usage", "reviews")
_REVIEW = _adapters(Review, "on_resolved")
_QUESTION = _adapters(Question, "review")
_RECEIPT = TypeAdapter(Receipt)
_EVAL = _adapters(EvalContext, "target")
_ATTEMPT = _adapters(
    Attempt,
    "judged",
    "tried",
    "judging_usage",
    "unshown",
    # the process's own
    "where",
    "end_wanted",
    "judgings",
)
_EXCHANGE = _adapters(Exchange, "judged", "withheld", "proposed")
_JUDGED = _adapters(Judged, "decision")
_WITHHELD = _adapters(Withheld, "redacted")
_TIME_LEFT = TypeAdapter(TimeLeft)
# JSON has no keys but strings, so what each model was billed is written as
# pairs, in the order kept
_BILLED = TypeAdapter(list[tuple[ModelUsed, ModelUsage]])


def _written_try(tried: Tried) -> dict[str, Any]:
    billed = list(tried.judging_usage.items())
    return {
        **_written(tried, _TRIED),
        "judging_usage": _BILLED.dump_python(billed, mode="json"),
        "reviews": [_written(review, _REVIEW) for review in tried.reviews],
    }


def _read_try(written: Mapping[str, Any]) -> Tried:
    billed = _BILLED.validate_python(written["judging_usage"])
    return Tried(
        **_read(written, _TRIED),
        judging_usage=dict(billed),
        reviews=[Review(**_read(review, _REVIEW)) for review in written["reviews"]],
    )


def _written_exchange(exchange: Exchange) -> dict[str, Any]:
    return {
        **_written(exchange, _EXCHANGE),
        "judged": [
            {
                **_written(step, _JUDGED),
                "decision": None
                if step.decision is None
                else report_json(step.decision),
            }
            for step in exchange.judged
        ],
        "withheld": _written_turn(exchange.withheld),
        "proposed": _written_turn(exchange.proposed),
    }


def _read_exchange(written: Mapping[str, Any]) -> Exchange:
    return Exchange(
        **_read(written, _EXCHANGE),
        judged=[
            Judged(
                **_read(step, _JUDGED),
                decision=None
                if step["decision"] is None
                else Decision.model_validate(step["decision"]),
            )
            for step in written["judged"]
        ],
        withheld=_read_turn(written["withheld"]),
        proposed=_read_turn(written["proposed"]),
    )


def _written_turn(turn: Withheld | None) -> dict[str, Any] | None:
    if turn is None:
        return None
    # in order, so that what is written depends only on what the set holds
    return {**_written(turn, _WITHHELD), "redacted": sorted(turn.redacted)}


def _read_turn(written: Mapping[str, Any] | None) -> Withheld | None:
    if written is None:
        return None
    return Withheld(
        **_read(written, _WITHHELD), redacted=frozenset(written["redacted"])
    )


def _written_eval(eval: EvalContext) -> dict[str, Any]:
    # a target is a sequence of strings of a class of its own
    target = None if eval.target is None else list(eval.target)
    return {**_written(eval, _EVAL), "target": target}


def _read_eval(written: Mapping[str, Any]) -> EvalContext:
    target = written["target"]
    return EvalContext(
        **_read(written, _EVAL), target=None if target is None else Target(target)
    )
