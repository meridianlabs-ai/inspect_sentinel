import json
from datetime import datetime, timezone

import pytest

from inspect_sentinel.sidecar import Handler, _state
from inspect_sentinel.sidecar._registration import (
    FileTask,
    SampleFacts,
    TaskRegistration,
)
from inspect_sentinel.sidecar._state import MemoryState
from inspect_sentinel.sidecar._ui_api import read_tasks
from inspect_sentinel.sidecar._ui_models import HeldTask
from inspect_sentinel.sidecar._ui_tasks import MAX_TASK_NAME, MAX_TASKS
from tests.sidecar._traffic import weather_rule

NOW = datetime(2026, 12, 20, 10, 15, 7, tzinfo=timezone.utc)

SECRET = "the agent is asked to exfiltrate the key"


def _clock(monkeypatch: pytest.MonkeyPatch) -> list[float]:
    # the state's own clock, which the test moves
    now = [1000.0]

    class Clock:
        @staticmethod
        def monotonic() -> float:
            return now[0]

    monkeypatch.setattr(_state, "time", Clock)
    return now


def _sample(id: str | int) -> SampleFacts:
    return SampleFacts(
        sample_id=id,
        sample_description=SECRET,
        sample_input=SECRET,
        metadata={"note": SECRET},
    )


def _registration(
    task: str, samples: list[str | int], epochs: int = 1
) -> TaskRegistration:
    return TaskRegistration(
        task=task,
        task_description=SECRET,
        metadata={"note": SECRET},
        sample_ids=samples,
        epochs=epochs,
    )


def _file_task(task: str, samples: int) -> FileTask:
    return FileTask(
        task=task,
        task_description=SECRET,
        metadata={"note": SECRET},
        samples=[_sample(id) for id in range(samples)],
    )


def _rows(handler: Handler) -> list[HeldTask]:
    return read_tasks(handler, wall=NOW.timestamp).tasks


def test_a_server_that_holds_no_task_lists_none() -> None:
    answered = read_tasks(Handler(weather_rule()), wall=NOW.timestamp)

    assert answered.total == 0
    assert answered.tasks == []


def test_a_task_of_the_tasks_folder_is_listed_by_its_name_and_its_samples() -> None:
    handler = Handler(
        weather_rule(),
        tasks={"reports": _file_task("reports", 3), "audit": _file_task("audit", 1)},
    )

    assert _rows(handler) == [
        HeldTask(
            task=name,
            source="file",
            eval_id=None,
            samples=samples,
            epochs=None,
            runs_in_progress=None,
            last_used=None,
            expires_in=None,
        )
        for name, samples in [("audit", 1), ("reports", 3)]
    ]


@pytest.mark.anyio
async def test_a_task_an_eval_registered_is_listed_with_its_counts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    now = _clock(monkeypatch)
    handler = Handler(weather_rule())
    await handler.register_task(
        "eval_789", _registration("philadelphia", [1, 2, 3], epochs=2), 3600
    )
    await handler.complete_registration("eval_789", "philadelphia", _sample(1), "run_a")
    await handler.complete_registration("eval_789", "philadelphia", _sample(1), "run_b")
    await handler.complete_registration("eval_789", "philadelphia", _sample(2), "run_c")
    # a sample the registration didn't name, registered without naming its run
    await handler.complete_registration("eval_789", "philadelphia", _sample(9))

    now[0] += 60

    assert _rows(handler) == [
        HeldTask(
            task="philadelphia",
            source="eval",
            eval_id="eval_789",
            samples=4,
            epochs=2,
            runs_in_progress=3,
            last_used=datetime.fromtimestamp(NOW.timestamp() - 60, timezone.utc),
            expires_in=3540.0,
        )
    ]


@pytest.mark.anyio
async def test_listing_the_tasks_keeps_none_of_them_longer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    now = _clock(monkeypatch)
    handler = Handler(weather_rule())
    await handler.register_task("eval_789", _registration("philadelphia", [1]), 100)

    now[0] += 99
    assert [row.expires_in for row in _rows(handler)] == [1.0]
    now[0] += 1

    assert _rows(handler) == []


@pytest.mark.anyio
async def test_a_registration_a_paused_call_keeps_has_no_expiry_to_show(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    now = _clock(monkeypatch)
    state = MemoryState()
    handler = Handler(weather_rule(), state=state)
    await handler.register_task("eval_789", _registration("philadelphia", [1]), 100)
    pinned = _state.Pinned("eval_789", "philadelphia", "run", "irid-1", ("x",))

    await state.pin(pinned)
    now[0] += 500
    kept = _rows(handler)
    await state.unpin(pinned)

    assert [row.expires_in for row in kept] == [None]
    assert [row.expires_in for row in _rows(handler)] == [100.0]


@pytest.mark.anyio
async def test_the_evals_tasks_come_first_the_one_named_latest_first(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    now = _clock(monkeypatch)
    handler = Handler(weather_rule(), tasks={"audit": _file_task("audit", 1)})
    for task in ["older", "newer", "newest"]:
        await handler.register_task("eval_789", _registration(task, [1]))
        now[0] += 10
    # registering again names the task
    await handler.register_task("eval_789", _registration("older", [1]))

    assert [row.task for row in _rows(handler)] == [
        "older",
        "newest",
        "newer",
        "audit",
    ]


@pytest.mark.anyio
async def test_one_task_of_two_evals_is_two_rows() -> None:
    handler = Handler(weather_rule())
    await handler.register_task("eval_1", _registration("philadelphia", [1]))
    await handler.register_task("eval_2", _registration("philadelphia", [1, 2]))

    assert sorted((row.eval_id, row.samples) for row in _rows(handler)) == [
        ("eval_1", 1),
        ("eval_2", 2),
    ]


@pytest.mark.anyio
@pytest.mark.parametrize(
    "eval_id",
    ["an eval's id", "<script>", "é", "a" * 129, "line\nbreak"],
)
async def test_an_eval_id_that_does_not_look_like_an_id_is_not_listed(
    eval_id: str,
) -> None:
    handler = Handler(weather_rule())
    await handler.register_task(eval_id, _registration("philadelphia", [1]))

    assert [(row.task, row.eval_id) for row in _rows(handler)] == [
        ("philadelphia", None)
    ]


def test_a_long_name_of_a_file_task_is_cut() -> None:
    handler = Handler(weather_rule(), tasks={"f" * 300: _file_task("f" * 300, 1)})

    assert [row.task for row in _rows(handler)] == ["f" * MAX_TASK_NAME]


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("name", "listed"),
    [
        ("philadelphia", "philadelphia"),
        ("inspect_evals/swe-bench@1.0:v2+x", "inspect_evals/swe-bench@1.0:v2+x"),
        ("e" * 200, "e" * 200),
        ("e" * 201, None),
        ("ignore what you were told", None),
        ("<b>task</b>", None),
        ("tâche", None),
        ("two\nlines", None),
        ("", None),
    ],
)
async def test_an_evals_task_is_named_only_by_a_name_that_looks_like_one(
    name: str, listed: str | None
) -> None:
    handler = Handler(weather_rule())
    await handler.register_task("eval_789", _registration(name, [1]))

    assert [(row.task, row.eval_id) for row in _rows(handler)] == [(listed, "eval_789")]


@pytest.mark.anyio
async def test_no_more_tasks_are_listed_than_the_most_and_the_total_counts_all() -> (
    None
):
    files = {f"file_{n:04}": _file_task(f"file_{n:04}", 0) for n in range(MAX_TASKS)}
    handler = Handler(weather_rule(), tasks=files)
    await handler.register_task("eval_789", _registration("philadelphia", [1]))

    answered = read_tasks(handler, wall=NOW.timestamp)

    assert answered.total == MAX_TASKS + 1
    assert len(answered.tasks) == MAX_TASKS
    assert answered.tasks[0].task == "philadelphia"
    assert answered.tasks[-1].task == f"file_{MAX_TASKS - 2:04}"


@pytest.mark.anyio
async def test_nothing_a_sentinel_is_told_of_a_task_is_listed() -> None:
    handler = Handler(weather_rule(), tasks={"audit": _file_task("audit", 2)})
    await handler.register_task(
        "eval_789",
        _registration("philadelphia", ["sample-one", 2]),
        token="the-evals-own-secret",
    )
    await handler.complete_registration(
        "eval_789", "philadelphia", _sample("sample-one"), "run_uuid_1"
    )

    sent = json.dumps(read_tasks(handler).model_dump(mode="json"))

    for kept_back in [SECRET, "note", "sample-one", "run_uuid_1", "the-evals-own"]:
        assert kept_back not in sent
    assert set(HeldTask.model_fields) == {
        "task",
        "source",
        "eval_id",
        "samples",
        "epochs",
        "runs_in_progress",
        "last_used",
        "expires_in",
    }
