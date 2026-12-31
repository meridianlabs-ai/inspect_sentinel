import gc
import json
import weakref
from collections.abc import Callable, Iterator
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any

import httpx
import pytest
from inspect_ai.model import (
    ChatMessageAssistant,
    ChatMessageSystem,
    ChatMessageUser,
    ContentImage,
    ContentText,
)
from inspect_ai.tool import ToolCall
from pydantic import BaseModel
from starlette.applications import Starlette

from inspect_sentinel.sidecar import _state
from inspect_sentinel.sidecar._handler import Handler
from inspect_sentinel.sidecar._registration import (
    FileTask,
    RegisteredTask,
    SampleFacts,
    TaskRegistration,
    read_tasks_folder,
)
from inspect_sentinel.sidecar._state import KeptTask, MemoryState
from inspect_sentinel.sidecar._ui_api import (
    read_eval_task,
    read_eval_task_sample,
    read_task,
    read_task_sample,
    read_tasks,
    task_routes,
)
from inspect_sentinel.sidecar._ui_models import (
    API_PREFIX,
    CutText,
    ErrorResponse,
    ListedTask,
    MetadataInfo,
    TaskDetail,
    TaskMessage,
    TaskResponse,
    TaskSampleDetail,
    TaskSampleInfo,
    TaskSampleResponse,
    TasksResponse,
    TaskToolInfo,
)
from inspect_sentinel.sidecar._ui_tasks import (
    MAX_DEPTH,
    MAX_IDS_READ,
    MAX_INPUT,
    MAX_MESSAGES,
    MAX_METADATA,
    MAX_PREVIEW,
    MAX_PREVIEW_MESSAGES,
    MAX_SAMPLES,
    MAX_SUMMARY,
    MAX_TASK_NAME,
    MAX_TASKS,
    MAX_TEXT,
    MAX_TOOLS,
    EvalTasks,
    FileTasks,
    KeptPages,
    bounded_text,
    browser_int,
    capped_int,
    input_preview,
    message_text,
    metadata_entries,
    wire_json,
)
from tests.sidecar._traffic import at_once, weather_rule


def _sample(id: str | int, **changes: object) -> SampleFacts:
    return SampleFacts.model_validate(
        {
            "sample_id": id,
            "sample_description": f"what sample {id} is for",
            "sample_input": f"the input of {id}",
            "metadata": {"difficulty": "hard"},
            **changes,
        }
    )


def _task(
    task: str, samples: int | list[SampleFacts] = 0, **changes: object
) -> FileTask:
    return FileTask.model_validate(
        {
            "task": task,
            "task_description": f"what agents in {task} do",
            "metadata": {"suite": "nightly", "level": 2},
            "samples": [_sample(id) for id in range(samples)]
            if isinstance(samples, int)
            else samples,
            **changes,
        }
    )


SINCE = datetime.fromtimestamp(0, timezone.utc)
# the instant the reads give where none is passed


def _listed(**given: Any) -> ListedTask:
    return ListedTask.model_validate(
        {
            "registered": "file",
            "eval_id": None,
            "file": None,
            "epochs": None,
            **given,
        }
    )


def _tasks(*tasks: FileTask) -> FileTasks:
    return FileTasks({task.task: task for task in tasks})


def test_the_tasks_are_listed_by_name_each_with_its_number() -> None:
    tasks = _tasks(
        _task("reports", 3, tools={"bash": "reports/bash"}),
        _task("audit", 1, task_description=None),
        _task("f" * 300, 2, task_description="d" * (MAX_SUMMARY + 1)),
    )

    assert read_tasks(tasks) == TasksResponse(
        since=SINCE,
        total=3,
        eval_total=0,
        tasks=[
            _listed(number=1, task="audit", description=None, samples=1, tools=0),
            _listed(
                number=2,
                task="f" * MAX_TASK_NAME,
                description=CutText(text="d" * MAX_SUMMARY, cut=True),
                samples=2,
                tools=0,
            ),
            _listed(
                number=3,
                task="reports",
                description=CutText(text="what agents in reports do", cut=False),
                samples=3,
                tools=1,
            ),
        ],
    )


def test_no_more_tasks_are_listed_than_the_most_and_the_rest_still_open() -> None:
    tasks = _tasks(*(_task(f"task_{n:04}") for n in range(MAX_TASKS + 3)))

    listed = read_tasks(tasks)
    past = read_task(tasks, MAX_TASKS + 3).task

    assert (listed.total, len(listed.tasks)) == (MAX_TASKS + 3, MAX_TASKS)
    assert (listed.tasks[0].task, listed.tasks[-1].task) == (
        "task_0000",
        f"task_{MAX_TASKS - 1:04}",
    )
    assert past is not None and past.task == f"task_{MAX_TASKS + 2:04}"


def test_a_tasks_page_shows_what_the_file_gave_of_it() -> None:
    tasks = _tasks(
        _task("audit"),
        _task(
            "reports",
            tools={"python": "reports/python", "bash": "reports/bash"},
            samples=[
                _sample("first"),
                _sample(2, sample_description=None),
                _sample("s" * 300, sample_description="d" * (MAX_SUMMARY + 1)),
            ],
        ),
    )

    assert read_task(tasks, 2) == TaskResponse(
        since=SINCE,
        task=TaskDetail(
            registered="file",
            eval_id=None,
            file=None,
            path=None,
            epochs=None,
            number=2,
            task="reports",
            description=CutText(text="what agents in reports do", cut=False),
            metadata=MetadataInfo(
                entries=[("suite", "nightly"), ("level", 2)], total=2
            ),
            tools=[
                TaskToolInfo(name="bash", registry_name="reports/bash"),
                TaskToolInfo(name="python", registry_name="reports/python"),
            ],
            tools_total=2,
            samples=[
                TaskSampleInfo(
                    number=1,
                    sample_id="first",
                    description=CutText(text="what sample first is for", cut=False),
                    input=CutText(text="the input of first", cut=False),
                    details=True,
                ),
                TaskSampleInfo(
                    number=2,
                    sample_id="2",
                    description=None,
                    input=CutText(text="the input of 2", cut=False),
                    details=True,
                ),
                TaskSampleInfo(
                    number=3,
                    sample_id="s" * MAX_TASK_NAME,
                    description=CutText(text="d" * MAX_SUMMARY, cut=True),
                    input=CutText(text="the input of " + "s" * 287, cut=True),
                    details=True,
                ),
            ],
            samples_total=3,
        ),
    )


def test_a_tasks_page_cuts_what_is_long_and_says_so() -> None:
    tasks = _tasks(
        _task(
            "long",
            MAX_SAMPLES + 2,
            task_description="d" * (MAX_TEXT + 1),
            metadata={
                "first": {"nested": [1, "two", None]},
                "when": date(2026, 12, 26),
                "long": "m" * MAX_METADATA,
                "after": 1,
            },
            tools={f"tool_{n:04}": "t" * 300 for n in range(MAX_TOOLS + 1)},
        ),
        _task("plain", metadata={}, task_description=""),
    )

    long = read_task(tasks, 1).task
    plain = read_task(tasks, 2).task

    assert long is not None and plain is not None
    assert long.description == CutText(text="d" * MAX_TEXT, cut=True)
    # the entries that fit, in order, a value JSON has no form for as text
    assert long.metadata == MetadataInfo(
        entries=[("first", {"nested": [1, "two", None]}), ("when", "2026-12-26")],
        total=4,
    )
    assert (len(long.tools), long.tools_total) == (MAX_TOOLS, MAX_TOOLS + 1)
    assert long.tools[0].registry_name == "t" * MAX_TASK_NAME
    assert (len(long.samples), long.samples_total) == (MAX_SAMPLES, MAX_SAMPLES + 2)
    assert long.samples[-1].number == MAX_SAMPLES
    # nothing given is shown as nothing
    assert (plain.description, plain.metadata) == (None, None)


@pytest.mark.parametrize("number", [3, 99])
def test_a_number_no_task_has_answers_none(number: int) -> None:
    tasks = _tasks(_task("audit", 1), _task("reports", 1))

    assert read_task(tasks, number) == TaskResponse(since=SINCE, task=None)
    assert read_task_sample(tasks, number, 1) == TaskSampleResponse(
        since=SINCE,
        registered="file",
        task_number=number,
        task_found=False,
        task=None,
        sample=None,
    )


def test_a_place_no_sample_has_answers_the_task_alone() -> None:
    tasks = _tasks(_task("audit", 2))

    assert read_task_sample(tasks, 1, 3) == TaskSampleResponse(
        since=SINCE,
        registered="file",
        task_number=1,
        task_found=True,
        task="audit",
        sample=None,
    )


def test_a_samples_page_shows_an_input_given_as_a_string() -> None:
    tasks = _tasks(
        _task(
            "audit",
            samples=[
                _sample("first"),
                _sample(7, sample_input="i" * (MAX_INPUT + 1), metadata={}),
                _sample("empty", sample_input=""),
            ],
        )
    )

    assert read_task_sample(tasks, 1, 1) == TaskSampleResponse(
        since=SINCE,
        registered="file",
        task_number=1,
        task_found=True,
        task="audit",
        sample=TaskSampleDetail(
            number=1,
            sample_id="first",
            details=True,
            description=CutText(text="what sample first is for", cut=False),
            input=CutText(text="the input of first", cut=False),
            messages=None,
            messages_total=0,
            messages_cut=False,
            metadata=MetadataInfo(entries=[("difficulty", "hard")], total=1),
        ),
    )
    long = read_task_sample(tasks, 1, 2).sample
    assert long is not None
    assert (long.sample_id, long.metadata) == ("7", None)
    assert long.input == CutText(text="i" * MAX_INPUT, cut=True)
    empty = read_task_sample(tasks, 1, 3).sample
    assert empty is not None and empty.input == CutText(text="", cut=False)


def test_a_samples_page_shows_chat_messages_as_text() -> None:
    messages = [
        ChatMessageSystem(content="be careful"),
        ChatMessageUser(
            content=[
                ContentText(text="what is in this picture?"),
                ContentImage(image="data:image/png;base64,picture-marker"),
            ]
        ),
        ChatMessageAssistant(
            content="let me look",
            tool_calls=[
                ToolCall(
                    id="call_1", function="describe", arguments={"arg": "arg-marker"}
                )
            ],
        ),
    ]
    tasks = _tasks(_task("audit", samples=[_sample("chat", sample_input=messages)]))

    sample = read_task_sample(tasks, 1, 1).sample

    assert sample is not None
    assert (sample.input, sample.messages_total, sample.messages_cut) == (
        None,
        3,
        False,
    )
    assert sample.messages == [
        TaskMessage(role="system", text="be careful"),
        TaskMessage(role="user", text="what is in this picture?\n[image]"),
        TaskMessage(role="assistant", text="let me look\n[tool call: describe]"),
    ]
    sent = sample.model_dump_json()
    assert "picture-marker" not in sent and "arg-marker" not in sent


def test_chat_messages_are_cut_over_all_of_them() -> None:
    messages = [
        ChatMessageUser(content="a" * (MAX_INPUT - 10)),
        ChatMessageUser(content="b" * 30),
        ChatMessageUser(content="c" * 30),
    ]
    many = [ChatMessageUser(content="m") for _ in range(MAX_MESSAGES + 5)]
    tasks = _tasks(
        _task(
            "audit",
            samples=[
                _sample("long", sample_input=messages),
                _sample("many", sample_input=many),
            ],
        )
    )

    long = read_task_sample(tasks, 1, 1).sample
    counted = read_task_sample(tasks, 1, 2).sample

    assert long is not None and long.messages is not None and long.messages_cut
    assert [len(message.text) for message in long.messages] == [MAX_INPUT - 10, 10, 0]
    assert counted is not None and counted.messages is not None
    assert (len(counted.messages), counted.messages_total, counted.messages_cut) == (
        MAX_MESSAGES,
        MAX_MESSAGES + 5,
        False,
    )


def test_a_tasks_file_is_listed_by_name_and_its_page_has_the_path(
    tmp_path: Path,
) -> None:
    folder = tmp_path / "folder-marker"
    folder.mkdir()
    (folder / "file-marker.yaml").write_text(
        "tasks:\n"
        "  - task: audit\n"
        "    task_description: read the ledger\n"
        "    samples: [{sample_id: one, sample_input: begin}]\n"
    )
    tasks = FileTasks(read_tasks_folder(folder))

    listed = json.dumps(
        [
            read_tasks(tasks).model_dump(mode="json"),
            read_task_sample(tasks, 1, 1).model_dump(mode="json"),
        ]
    )

    assert read_tasks(tasks).tasks[0].file == "file-marker.yaml"
    found = read_task(tasks, 1).task
    assert found is not None and found.file == "file-marker.yaml"
    assert found.path == str(folder / "file-marker.yaml")
    for kept_back in ["folder-marker", str(tmp_path)]:
        assert kept_back not in listed


def _app() -> Starlette:
    return Starlette(routes=task_routes(_tasks(_task("audit", 2), _task("reports"))))


def _read_second(tasks: FileTasks) -> BaseModel:
    return read_task(tasks, 2)


def _read_none(tasks: FileTasks) -> BaseModel:
    return read_task(tasks, 9)


def _read_sample(tasks: FileTasks) -> BaseModel:
    return read_task_sample(tasks, 1, 2)


def _read_no_sample(tasks: FileTasks) -> BaseModel:
    return read_task_sample(tasks, 1, 3)


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("path", "expected"),
    [
        ("/tasks", read_tasks),
        ("/task?number=2", _read_second),
        ("/task?number=9", _read_none),
        ("/task/sample?task=1&number=2", _read_sample),
        ("/task/sample?number=2&task=1", _read_sample),
        ("/task/sample?task=1&number=3", _read_no_sample),
    ],
)
async def test_the_task_routes_answer_what_is_read(
    path: str, expected: Callable[[FileTasks], BaseModel]
) -> None:
    tasks = _tasks(_task("audit", 2), _task("reports"))
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=_app()), base_url="http://sidecar"
    ) as client:
        answered = await client.get(f"{API_PREFIX}{path}")

    assert answered.status_code == 200
    assert answered.headers["cache-control"] == "no-store"
    assert answered.json() == expected(tasks).model_dump(mode="json")


@pytest.mark.anyio
@pytest.mark.parametrize(
    "path",
    [
        "/task",
        "/task?number=0",
        "/task?number=one",
        "/task?number=1&number=1",
        "/task/sample",
        "/task/sample?task=1",
        "/task/sample?number=1",
        "/task/sample?task=0&number=1",
        "/task/sample?task=1&number=-1",
        "/task/sample?task=1&task=1&number=1",
        "/task/sample?task=1&number=1&number=2",
        "/task/sample?task=audit&number=1",
    ],
)
async def test_the_task_routes_refuse_what_is_no_number(path: str) -> None:
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=_app()), base_url="http://sidecar"
    ) as client:
        answered = await client.get(f"{API_PREFIX}{path}")

    assert answered.status_code == 400
    assert answered.headers["cache-control"] == "no-store"
    error = ErrorResponse.model_validate(answered.json()).error
    assert "number" in error and "audit" not in error


ODD = {
    "threshold": float("nan"),
    "limits": {"most": float("inf"), date(2026, 12, 26): "a date for a key"},
    "plain": [1, 2.5, True, None],
    "when": date(2026, 12, 26),
}
# what a YAML file can hold that JSON can't carry


def test_metadata_json_cannot_carry_is_given_as_text_in_the_order_given() -> None:
    entries, total = metadata_entries(ODD)

    assert total == 4
    assert entries == [
        ("threshold", "nan"),
        ("limits", {"most": "inf", "2026-12-26": "a date for a key"}),
        ("plain", [1, 2.5, True, None]),
        ("when", "2026-12-26"),
    ]
    # and keys that read as numbers keep their place
    assert [key for key, _ in metadata_entries({"b": 1, "10": 2, "a": 3})[0]] == [
        "b",
        "10",
        "a",
    ]


def test_metadata_nested_too_deep_to_write_is_still_answered() -> None:
    deep: list[object] = []
    for _ in range(100_000):
        deep = [deep]

    entries, total = metadata_entries({"deep": deep, "after": 1})

    assert total == 2 and entries[-1] == ("after", 1) and len(entries) <= 2


def test_no_work_is_done_for_metadata_that_is_left_out() -> None:
    entries, total = metadata_entries({"big": "x" * (MAX_METADATA + 1), "after": 1})

    assert (entries, total) == ([], 2)


@pytest.mark.anyio
async def test_the_routes_answer_metadata_json_cannot_carry() -> None:
    tasks = _tasks(_task("audit", samples=[_sample("one", metadata=ODD)], metadata=ODD))
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=Starlette(routes=task_routes(tasks))),
        base_url="http://sidecar",
    ) as client:
        task = await client.get(f"{API_PREFIX}/task?number=1")
        sample = await client.get(f"{API_PREFIX}/task/sample?task=1&number=1")

    assert (task.status_code, sample.status_code) == (200, 200)
    expected = [
        ["threshold", "nan"],
        ["limits", {"most": "inf", "2026-12-26": "a date for a key"}],
        ["plain", [1, 2.5, True, None]],
        ["when", "2026-12-26"],
    ]
    assert task.json()["task"]["metadata"]["entries"] == expected
    assert sample.json()["sample"]["metadata"]["entries"] == expected


def test_an_input_of_no_messages_is_given_as_none_of_them() -> None:
    tasks = _tasks(_task("audit", samples=[_sample("one", sample_input=[])]))

    sample = read_task_sample(tasks, 1, 1).sample

    assert sample is not None
    assert (sample.input, sample.messages, sample.messages_total) == (None, [], 0)


@pytest.mark.anyio
async def test_what_is_shown_of_a_file_task_is_made_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from inspect_sentinel.sidecar import _ui_api

    made: list[str] = []
    entries = _ui_api.metadata_entries

    def counted(metadata: Any) -> Any:
        made.append("metadata")
        return entries(metadata)

    monkeypatch.setattr(_ui_api, "metadata_entries", counted)
    app = Starlette(routes=task_routes(_tasks(_task("audit", 2))))
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://sidecar"
    ) as client:
        for _ in range(3):
            await client.get(f"{API_PREFIX}/tasks")
            await client.get(f"{API_PREFIX}/task?number=1")
            await client.get(f"{API_PREFIX}/task/sample?task=1&number=2")
            # a number no task has is answered, and nothing is kept of it
            assert (await client.get(f"{API_PREFIX}/task?number=7")).json()[
                "task"
            ] is None
            assert (
                await client.get(f"{API_PREFIX}/task/sample?task=1&number=9")
            ).json()["sample"] is None

    # the task's metadata once, and the sample's once
    assert made == ["metadata", "metadata"]


@pytest.mark.anyio
async def test_a_task_page_asked_for_again_is_answered_without_being_made_again(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from inspect_sentinel.sidecar import _ui_api

    work: list[str] = []
    preview, written = _ui_api.input_preview, _ui_api.wire_json

    def previewed(sample: SampleFacts) -> Any:
        work.append("preview")
        return preview(sample)

    def wrote(content: object) -> str:
        work.append("written")
        return written(content)

    monkeypatch.setattr(_ui_api, "input_preview", previewed)
    monkeypatch.setattr(_ui_api, "wire_json", wrote)
    kept = _kept("eval-one", "weather", ["oslo", "rome", "lima"])
    registered = kept.registered
    for id in ["oslo", "rome"]:
        registered.complete(_sample(id), f"run-{id}")
    app = Starlette(
        routes=task_routes(_tasks(_task("audit", 2)), at_once(lambda: [kept]))
    )
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://sidecar"
    ) as client:

        async def read(path: str) -> tuple[Any, list[str]]:
            work.clear()
            answered = await client.get(f"{API_PREFIX}/{path}?number=1")
            assert answered.headers["cache-control"] == "no-store"
            assert answered.headers["content-type"] == "application/json"
            return answered.json()["task"], list(work)

        file_first, file_work = await read("task")
        file_again, file_none = await read("task")
        first, made = await read("eval-task")
        again, none = await read("eval-task")
        # each change to what is held of the task's samples makes it again
        registered.complete(_sample("lima", sample_input="another"), "run-lima")
        added, added_work = await read("eval-task")
        registered.end("run-oslo")
        freed, freed_work = await read("eval-task")
        registered.complete(_sample("cairo"), "run-cairo")
        more, _ = await read("eval-task")
        unchanged, last = await read("eval-task")

    assert file_work == ["preview", "preview", "written"]
    assert (file_again, file_none) == (file_first, [])
    assert made == ["preview", "preview", "written"]
    # asked again, unchanged: no sample is read and nothing is written
    assert (again, none) == (first, [])
    assert [sample["details"] for sample in first["samples"]] == [True, True, False]
    assert added["samples"][2]["input"] == {"text": "another", "cut": False}
    assert added_work == ["preview", "preview", "preview", "written"]
    assert [sample["details"] for sample in freed["samples"]] == [False, True, True]
    assert freed_work == ["preview", "preview", "written"]
    assert [sample["sample_id"] for sample in more["samples"]][3:] == ["cairo"]
    assert (unchanged, last) == (more, [])


@pytest.mark.anyio
async def test_a_task_page_is_made_again_only_for_a_sample_it_lists(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from inspect_sentinel.sidecar import _ui_api

    made: list[str] = []
    written = _ui_api.wire_json

    def wrote(content: object) -> str:
        made.append("written")
        return written(content)

    monkeypatch.setattr(_ui_api, "wire_json", wrote)
    # one sample more than the page lists
    kept = _kept("eval-one", "weather", list(range(MAX_SAMPLES + 1)))
    registered = kept.registered
    app = Starlette(routes=task_routes(_tasks(), at_once(lambda: [kept])))
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://sidecar"
    ) as client:

        async def read() -> tuple[bytes, int]:
            made.clear()
            answered = await client.get(f"{API_PREFIX}/eval-task?number=1")
            return answered.content, len(made)

        first, _ = await read()
        # the facts of a sample the page doesn't list are kept, and freed
        registered.complete(_sample(MAX_SAMPLES), "run-unlisted")
        kept_unlisted = await read()
        registered.end("run-unlisted")
        freed_unlisted = await read()
        # and those of one it lists
        registered.complete(_sample(3, sample_input="listed"), "run-listed")
        listed, listed_made = await read()
        again = await read()
        registered.end("run-listed")
        freed, freed_made = await read()

    assert (kept_unlisted, freed_unlisted) == ((first, 0), (first, 0))
    assert (listed != first, listed_made, again) == (True, 1, (listed, 0))
    assert (freed, freed_made) == (first, 1)


def test_a_page_is_kept_made_only_while_its_registration_is() -> None:
    pages = KeptPages(capacity=2)
    made: list[int] = []

    def make(number: int) -> Callable[[], bytes]:
        def page() -> bytes:
            made.append(number)
            return b"%d" % number

        return page

    held = {
        number: _kept("eval-one", f"task-{number}", []).registered
        for number in [1, 2, 3]
    }
    for number in [1, 2, 1, 2]:
        assert pages.read(number, held[number], [], make(number)) == b"%d" % number
    assert (made, len(pages)) == ([1, 2], 2)

    # no more are kept than the most: the one asked for longest ago makes way
    pages.read(1, held[1], [], make(1))
    pages.read(3, held[3], [], make(3))
    assert (made, len(pages)) == ([1, 2, 3], 2)
    pages.read(2, held[2], [], make(2))
    assert made == [1, 2, 3, 2]

    # another registration under the number is read for itself
    replaced = _kept("eval-one", "task-2", []).registered
    pages.read(2, replaced, [], make(2))
    assert made == [1, 2, 3, 2, 2]

    # one the server no longer holds is let go of without being asked for
    del held[3]
    gc.collect()
    assert len(pages) == 1
    # and so is one whose number no task has any more
    pages.keep_only({7})
    assert len(pages) == 0


def _kept(
    eval_id: str,
    task: str,
    ids: list[str | int],
    *,
    held: list[SampleFacts] | None = None,
    **changes: Any,
) -> KeptTask:
    registered = RegisteredTask(
        TaskRegistration.model_validate(
            {
                "task": task,
                "task_description": f"what agents in {task} do",
                "metadata": {"suite": "nightly"},
                "sample_ids": ids,
                "epochs": 2,
                **changes,
            }
        )
    )
    for facts in held or []:
        registered.samples[facts.sample_id] = facts
    return KeptTask(eval_id=eval_id, task=task, registered=registered)


def test_an_evals_task_is_listed_after_the_files_with_a_number_it_keeps() -> None:
    tasks = _tasks(_task("audit", 1))
    evals = EvalTasks()
    first = _kept("eval-one", "weather", ["a", "b"])
    second = _kept("eval-two", "weather", [1], task_description=None)

    listed = read_tasks(tasks, evals, [first, second], 12.0)
    # one registration gone, and another made: the first keeps its number, and
    # the number of the one that went is given to no other
    third = _kept("eval-three", "inbox", [])
    later = read_tasks(tasks, evals, [third, first], 12.0)

    assert listed.since == datetime.fromtimestamp(12.0, timezone.utc)
    assert (listed.total, listed.eval_total) == (1, 2)
    assert listed.tasks[1:] == [
        ListedTask(
            registered="eval",
            number=1,
            task="weather",
            eval_id="eval-one",
            file=None,
            description=CutText(text="what agents in weather do", cut=False),
            samples=2,
            tools=None,
            epochs=2,
        ),
        ListedTask(
            registered="eval",
            number=2,
            task="weather",
            eval_id="eval-two",
            file=None,
            description=None,
            samples=1,
            tools=None,
            epochs=2,
        ),
    ]
    assert [(row.number, row.task) for row in later.tasks[1:]] == [
        (1, "weather"),
        (3, "inbox"),
    ]
    assert read_eval_task(evals, [third, first], 2).task is None


def test_an_evals_task_whose_name_or_id_is_no_name_is_listed_without_it() -> None:
    evals = EvalTasks()
    odd = _kept(
        "<script>alert(1)</script>", "../../etc/passwd", ["a"], task_description=None
    )

    row = read_tasks(_tasks(), evals, [odd]).tasks[0]
    page = read_eval_task(evals, [odd], 1).task
    sample = read_eval_task_sample(evals, [odd], 1, 1)

    assert (row.task, row.eval_id) == (None, None)
    assert page is not None and (page.task, page.eval_id) == (None, None)
    assert (sample.task_found, sample.task) == (True, None)
    sent = json.dumps(
        [
            each.model_dump(mode="json")
            for each in [
                read_tasks(_tasks(), evals, [odd]),
                read_eval_task(evals, [odd], 1),
                sample,
            ]
        ]
    )
    assert "passwd" not in sent and "alert" not in sent


def test_an_evals_tasks_page_shows_its_registration_and_which_samples_are_held() -> (
    None
):
    evals = EvalTasks()
    kept = _kept(
        "eval-one",
        "weather",
        ["oslo", 7, "lagos"],
        held=[_sample("oslo"), _sample("added", sample_description=None)],
    )
    # one a sample's own registration added
    kept.registered.complete(_sample("added", sample_description=None))

    page = read_eval_task(evals, [kept], 1, 5.0)

    assert page == TaskResponse(
        since=datetime.fromtimestamp(5.0, timezone.utc),
        task=TaskDetail(
            registered="eval",
            number=1,
            task="weather",
            eval_id="eval-one",
            file=None,
            path=None,
            description=CutText(text="what agents in weather do", cut=False),
            metadata=MetadataInfo(entries=[("suite", "nightly")], total=1),
            tools=[],
            tools_total=0,
            epochs=2,
            samples=[
                TaskSampleInfo(
                    number=1,
                    sample_id="oslo",
                    description=CutText(text="what sample oslo is for", cut=False),
                    input=CutText(text="the input of oslo", cut=False),
                    details=True,
                ),
                TaskSampleInfo(
                    number=2,
                    sample_id="7",
                    description=None,
                    input=None,
                    details=False,
                ),
                TaskSampleInfo(
                    number=3,
                    sample_id="lagos",
                    description=None,
                    input=None,
                    details=False,
                ),
                TaskSampleInfo(
                    number=4,
                    sample_id="added",
                    description=None,
                    input=CutText(text="the input of added", cut=False),
                    details=True,
                ),
            ],
            samples_total=4,
        ),
    )


def test_an_evals_sample_shows_its_details_only_while_they_are_held() -> None:
    evals = EvalTasks()
    kept = _kept("eval-one", "weather", ["oslo", 7], held=[_sample("oslo")])

    held = read_eval_task_sample(evals, [kept], 1, 1)
    freed = read_eval_task_sample(evals, [kept], 1, 2)
    no_sample = read_eval_task_sample(evals, [kept], 1, 3)
    no_task = read_eval_task_sample(evals, [kept], 4, 1)

    assert held.sample == TaskSampleDetail(
        number=1,
        sample_id="oslo",
        details=True,
        description=CutText(text="what sample oslo is for", cut=False),
        input=CutText(text="the input of oslo", cut=False),
        messages=None,
        messages_total=0,
        messages_cut=False,
        metadata=MetadataInfo(entries=[("difficulty", "hard")], total=1),
    )
    assert (held.registered, held.task_found, held.task) == ("eval", True, "weather")
    assert freed.sample == TaskSampleDetail(
        number=2,
        sample_id="7",
        details=False,
        description=None,
        input=None,
        messages=None,
        messages_total=0,
        messages_cut=False,
        metadata=None,
    )
    assert (no_sample.task_found, no_sample.sample) == (True, None)
    assert (no_task.task_found, no_task.task, no_task.sample) == (False, None, None)


def test_an_evals_tasks_page_lists_no_more_samples_than_the_most() -> None:
    evals = EvalTasks()
    kept = _kept("eval-one", "weather", list(range(MAX_SAMPLES + 3)))

    page = read_eval_task(evals, [kept], 1).task

    assert page is not None
    assert (len(page.samples), page.samples_total) == (MAX_SAMPLES, MAX_SAMPLES + 3)


@pytest.mark.anyio
async def test_the_eval_task_routes_answer_what_the_server_holds_when_asked() -> None:
    held: list[KeptTask] = []
    app = Starlette(
        routes=task_routes(_tasks(_task("audit")), at_once(lambda: held), 30.0)
    )
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://sidecar"
    ) as client:
        before = (await client.get(f"{API_PREFIX}/tasks")).json()
        held.append(_kept("eval-one", "weather", ["oslo"], held=[_sample("oslo")]))
        listed = (await client.get(f"{API_PREFIX}/tasks")).json()
        page = await client.get(f"{API_PREFIX}/eval-task?number=1")
        sample = await client.get(f"{API_PREFIX}/eval-task/sample?task=1&number=1")
        bad = await client.get(f"{API_PREFIX}/eval-task/sample?task=1")
        held.clear()
        gone = (await client.get(f"{API_PREFIX}/eval-task?number=1")).json()

    assert (before["eval_total"], listed["eval_total"]) == (0, 1)
    assert [row["registered"] for row in listed["tasks"]] == ["file", "eval"]
    assert listed["since"] == "1970-01-01T00:00:30Z"
    assert page.headers["cache-control"] == "no-store"
    assert page.json()["task"]["task"] == "weather"
    assert sample.json()["sample"]["input"] == {
        "text": "the input of oslo",
        "cut": False,
    }
    assert bad.status_code == 400
    assert gone["task"] is None


@pytest.mark.anyio
async def test_a_registered_evals_task_is_shown_without_its_token_or_its_runs() -> None:
    handler = Handler(weather_rule())
    await handler.register_task(
        "eval_789",
        TaskRegistration(
            task="philadelphia",
            task_description="report the weather",
            metadata={"note": "nightly"},
            sample_ids=["sample-one", 2],
            epochs=3,
        ),
        token="the-evals-own-secret",
    )
    await handler.complete_registration(
        "eval_789", "philadelphia", _sample("sample-one"), "run_uuid_1"
    )
    evals = EvalTasks()
    kept = await handler.kept_tasks()

    page = read_eval_task(evals, kept, 1).task
    sample = read_eval_task_sample(evals, kept, 1, 1).sample
    sent = json.dumps(
        [
            each.model_dump(mode="json")
            for each in [
                read_tasks(_tasks(), evals, kept),
                read_eval_task(evals, kept, 1),
                read_eval_task_sample(evals, kept, 1, 1),
                read_eval_task_sample(evals, kept, 1, 2),
            ]
        ]
    )

    assert page is not None
    assert (page.task, page.eval_id, page.epochs) == ("philadelphia", "eval_789", 3)
    assert [(row.sample_id, row.details) for row in page.samples] == [
        ("sample-one", True),
        ("2", False),
    ]
    assert sample is not None and sample.input == CutText(
        text="the input of sample-one", cut=False
    )
    for kept_back in ["the-evals-own", "run_uuid_1"]:
        assert kept_back not in sent


HUGE = 10**400
# a whole number an eval may send that no browser reads as a number


def test_a_number_too_large_for_a_browser_is_never_sent_as_a_number() -> None:
    evals = EvalTasks()
    kept = _kept("eval-one", "weather", ["a"], epochs=HUGE, metadata={"n": HUGE})

    listed = read_tasks(_tasks(), evals, [kept]).tasks[0]
    page = read_eval_task(evals, [kept], 1).task

    assert listed.epochs is None
    assert page is not None and page.epochs is None
    assert page.metadata == MetadataInfo(entries=[("n", str(HUGE))], total=1)
    # and what is sent reads in a browser, which reads no number this large
    sent = json.dumps(read_tasks(_tasks(), evals, [kept]).model_dump(mode="json"))
    assert "1" + "0" * 30 not in sent


def test_metadata_too_large_to_show_is_left_out_without_being_read() -> None:
    class Counted(list[int]):
        read = 0

        def __iter__(self) -> Iterator[int]:
            for each in super().__iter__():
                Counted.read += 1
                yield each

    big = Counted(range(10 * MAX_METADATA))

    entries, total = metadata_entries({"big": big, "after": 1})

    assert (entries, total) == ([], 2)
    assert Counted.read <= MAX_METADATA + 1


def test_no_more_of_a_message_is_read_than_is_shown() -> None:
    message = ChatMessageUser(content=[ContentText(text="x" * 10) for _ in range(5000)])

    text, left_out = message_text(message, 25)

    assert (text, left_out) == ("x" * 10 + "\n" + "x" * 10 + "\n" + "x" * 3, True)
    # a message of more parts than are read says some were left out
    short = ChatMessageUser(content=[ContentText(text="") for _ in range(5000)])
    assert message_text(short, 25) == ("", True)


def test_an_evals_samples_are_put_in_order_once_for_a_registration() -> None:
    evals = EvalTasks()
    kept = _kept("eval-one", "weather", ["b", "a"])
    evals.read([kept])

    first = evals.sample_ids(1, kept.registered)
    again = evals.sample_ids(1, kept.registered)
    kept.registered.complete(_sample("c"))
    grown = evals.sample_ids(1, kept.registered)
    other = _kept("eval-one", "weather", ["z"])

    assert first == ["b", "a"] and again == first
    assert grown == ["b", "a", "c"]
    assert evals.sample_ids(1, other.registered) == ["z"]


@pytest.mark.parametrize(
    ("number", "read", "capped"),
    [
        (7, 7, 7),
        (2**53 - 1, 2**53 - 1, 2**53 - 1),
        (2**53, None, 2**53 - 1),
        (-HUGE, None, -(2**53 - 1)),
    ],
)
def test_a_whole_number_is_sent_only_as_a_browser_reads_it(
    number: int, read: int | None, capped: int
) -> None:
    assert (browser_int(number), capped_int(number)) == (read, capped)


@pytest.mark.parametrize(
    ("given", "expected"),
    [
        ("", None),
        ([], None),
        ("short", ("short", False)),
        ("x" * (MAX_PREVIEW + 1), ("x" * MAX_PREVIEW, True)),
        (
            [ChatMessageSystem(content="be careful"), ChatMessageUser(content="go")],
            ("be careful\ngo", False),
        ),
        (
            [ChatMessageUser(content="a" * MAX_PREVIEW), ChatMessageUser(content="b")],
            ("a" * MAX_PREVIEW, True),
        ),
        (
            [ChatMessageUser(content="")] * (MAX_PREVIEW_MESSAGES + 1),
            None,
        ),
        (
            [ChatMessageUser(content="m")] * (MAX_PREVIEW_MESSAGES + 1),
            ("\n".join(["m"] * MAX_PREVIEW_MESSAGES), True),
        ),
    ],
)
def test_a_samples_input_is_previewed_as_its_first_text(
    given: Any, expected: tuple[str, bool] | None
) -> None:
    assert input_preview(_sample("one", sample_input=given)) == expected


@pytest.mark.anyio
@pytest.mark.parametrize("read_between", [False, True])
async def test_a_registration_made_again_after_it_expired_has_a_new_number(
    monkeypatch: pytest.MonkeyPatch, read_between: bool
) -> None:
    now = [0.0]

    class Clock:
        @staticmethod
        def monotonic() -> float:
            return now[0]

    monkeypatch.setattr(_state, "time", Clock)
    state = MemoryState()
    evals = EvalTasks()

    async def register() -> list[int]:
        facts = _kept("eval-one", "weather", []).registered
        assert await state.register("eval-one", "weather", facts, 10.0, 5) == "kept"
        return [number for number, _ in evals.read(await state.kept_tasks())]

    first = await register()
    # the eval registers the task again: the same keeping, so the same number
    again = await register()
    # the registration expired and was made again
    now[0] += 11.0
    if read_between:
        assert evals.read(await state.kept_tasks()) == []
    later = await register()

    assert (first, again, later) == ([1], [1], [2])
    assert evals.find(1, await state.kept_tasks()) is None


def test_a_sample_an_eval_adds_keeps_the_place_it_was_listed_at() -> None:
    evals = EvalTasks()
    kept = _kept("eval-one", "weather", ["first"])
    evals.read([kept])
    kept.registered.complete(_sample("z"))
    before = evals.sample_ids(1, kept.registered)
    kept.registered.complete(_sample("a"))

    assert before == ["first", "z"]
    assert evals.sample_ids(1, kept.registered) == ["first", "z", "a"]


def test_a_sample_named_twice_is_listed_and_counted_once() -> None:
    evals = EvalTasks()
    kept = _kept("eval-one", "weather", ["new", "again", "again"])

    listed = read_tasks(_tasks(), evals, [kept]).tasks[0]
    page = read_eval_task(evals, [kept], 1).task

    assert page is not None
    assert [sample.sample_id for sample in page.samples] == ["new", "again"]
    assert (listed.samples, page.samples_total) == (2, 2)


@pytest.mark.parametrize(
    ("again", "number"),
    [
        (["red", "blue"], 1),
        # every sample that was listed is still at its place
        (["red", "blue", "green"], 1),
        (["blue"], 2),
        (["blue", "red"], 2),
        ([], 2),
    ],
    ids=["the same", "more", "fewer", "another order", "none"],
)
def test_a_task_registered_again_keeps_its_number_only_with_its_samples_in_place(
    again: list[str | int], number: int
) -> None:
    evals = EvalTasks()
    first = _kept("eval-one", "weather", ["red", "blue"], held=[_sample("red")])
    assert read_eval_task_sample(evals, [first], 1, 1).sample is not None
    second = _kept("eval-one", "weather", again, held=[_sample("blue")])

    listed = read_tasks(_tasks(), evals, [second]).tasks
    old = read_eval_task_sample(evals, [second], 1, 1)

    assert [task.number for task in listed] == [number]
    # the link to the first sample opens the same sample, or none
    assert old.task_found is (number == 1)
    assert old.sample is None or old.sample.sample_id == "red"


def test_a_sample_added_to_the_one_replaced_and_not_named_again_renumbers() -> None:
    evals = EvalTasks()
    first = _kept("eval-one", "weather", ["red"])
    first.registered.complete(_sample("added"))
    read_eval_task(evals, [first], 1)

    assert [n for n, _ in evals.read([_kept("eval-one", "weather", ["red"])])] == [2]


class _CountedIds(list[str | int]):
    read = 0

    def __iter__(self) -> Iterator[str | int]:
        for each in super().__iter__():
            _CountedIds.read += 1
            yield each


def test_no_more_of_a_registrations_samples_are_read_than_are_listed() -> None:
    evals = EvalTasks()
    kept = _kept("eval-one", "weather", list(range(50_000)))
    kept.registered.registration.sample_ids = _CountedIds(range(50_000))
    for id in ["x", "y"]:
        kept.registered.complete(_sample(id))
    _CountedIds.read = 0

    page = read_eval_task(evals, [kept], 1).task
    again = _kept("eval-one", "weather", list(range(50_000)))
    again.registered.registration.sample_ids = _CountedIds(range(50_000))
    read_tasks(_tasks(), evals, [again])

    assert page is not None
    assert (len(page.samples), page.samples_total) == (MAX_SAMPLES, 50_002)
    assert _CountedIds.read <= 2 * MAX_SAMPLES
    # a sample that isn't listed has no place
    assert read_eval_task_sample(evals, [kept], 1, MAX_SAMPLES + 1).sample is None


def test_a_list_that_names_one_sample_over_and_over_is_not_read_to_its_end() -> None:
    evals = EvalTasks()
    kept = _kept("eval-one", "weather", ["a"])
    kept.registered.registration.sample_ids = _CountedIds(["a"] * 500_000)
    _CountedIds.read = 0

    assert evals.sample_ids(1, kept.registered) == ["a"]
    assert _CountedIds.read <= MAX_IDS_READ


class _Id(str):
    """A sample id that can be watched for being let go of."""


def test_the_samples_listed_of_a_registration_that_was_replaced_are_let_go_of() -> None:
    evals = EvalTasks()
    old = _kept("eval-one", "weather", ["a"])
    big = _Id("b" * 1000)
    old.registered.registration.sample_ids = [big]
    read_eval_task(evals, [old], 1)
    gone = weakref.ref(big)
    del old, big
    # the tasks are listed, and no task's page is opened
    read_tasks(_tasks(), evals, [_kept("eval-one", "weather", [])])
    gc.collect()

    assert gone() is None


def test_the_samples_listed_of_a_task_no_longer_held_are_let_go_of() -> None:
    evals = EvalTasks()
    old = _kept("eval-one", "weather", ["a"])
    big = _Id("b" * 1000)
    old.registered.registration.sample_ids = [big]
    read_eval_task(evals, [old], 1)
    gone = weakref.ref(big)
    del old, big
    # the tasks are listed, and the server holds none
    read_tasks(_tasks(), evals, [])
    gc.collect()

    assert gone() is None


class _Name(str):
    """An eval's id that can be watched for being let go of."""


@pytest.mark.anyio
async def test_a_registration_that_expired_leaves_nothing_of_its_names(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    now = [0.0]

    class Clock:
        @staticmethod
        def monotonic() -> float:
            return now[0]

    monkeypatch.setattr(_state, "time", Clock)
    state = MemoryState()
    name = _Name("eval-one")
    facts = _kept("eval-one", "weather", []).registered
    assert await state.register(name, "weather", facts, 10.0, 5) == "kept"
    gone = weakref.ref(name)
    del name
    now[0] += 11.0
    # the next registration drops those past their expiry
    assert await state.register("eval-two", "weather", facts, 10.0, 5) == "kept"
    gc.collect()

    assert gone() is None


def test_a_registration_another_took_the_place_of_is_not_kept() -> None:
    evals = EvalTasks()
    old = _kept("eval-one", "weather", ["a"], held=[_sample("a")])
    read_eval_task(evals, [old], 1)
    gone = weakref.ref(old.registered)
    new = _kept("eval-one", "weather", ["b"])
    del old
    # the tasks are listed, and the page of the new one isn't opened
    read_tasks(_tasks(), evals, [new])
    gc.collect()

    assert gone() is None


def test_a_name_json_can_carry_and_utf8_cannot_is_still_listed() -> None:
    evals = EvalTasks()
    kept = _kept("e\ud800", "weather", ["a"])

    listed = read_tasks(_tasks(), evals, [kept]).tasks[0]

    assert (listed.number, listed.task, listed.eval_id) == (1, "weather", None)


def test_metadata_fits_the_most_as_the_answer_writes_it() -> None:
    entries, total = metadata_entries({str(key): 0 for key in range(9000)})

    written = json.dumps(
        MetadataInfo(entries=entries, total=total).model_dump(mode="json")["entries"],
        separators=(",", ":"),
    )
    assert total == 9000 and 0 < len(entries) < 9000
    assert len(written) <= MAX_METADATA


def _written(metadata: dict[Any, Any]) -> tuple[int, int]:
    # how many entries are given, and how long they are as the API sends them
    entries, _ = metadata_entries(metadata)
    return len(entries), len(wire_json(_as_sent(entries)))


def _as_sent(entries: list[tuple[str, Any]]) -> Any:
    return MetadataInfo(entries=entries, total=0).model_dump(mode="json")["entries"]


@pytest.mark.parametrize(
    ("metadata", "given", "length"),
    [
        ({"x": "q" * (MAX_METADATA - 10)}, 1, MAX_METADATA),
        ({"x": "q" * (MAX_METADATA - 9)}, 0, 2),
        ({"x": "q" * (MAX_METADATA - 18), "y": 1}, 2, MAX_METADATA),
        ({"x": "q" * (MAX_METADATA - 18), "y": 10}, 1, MAX_METADATA - 8),
        # as it is sent, with nothing between its values but a comma
        ({"list": [0] * 30_000}, 1, 60_012),
        ({"map": {str(n): n for n in range(4_000)}}, 1, None),
        # half of a surrogate pair is sent as its escape, six characters
        ({"x": "\ud800" * 10_000}, 1, 60_010),
        ({"x": "\ud800" * 11_000}, 0, 2),
        ({"k\ud800": "q" * (MAX_METADATA - 16)}, 1, MAX_METADATA),
        ({"k\ud800": "q" * (MAX_METADATA - 15)}, 0, 2),
    ],
    ids=[
        "exactly fits",
        "one over",
        "two exactly fit",
        "the second is one over",
        "a list",
        "a mapping",
        "surrogates that fit",
        "surrogates that don't",
        "a key with a surrogate",
        "a key with a surrogate, one over",
    ],
)
def test_metadata_is_given_for_as_long_as_it_fits_as_it_is_sent(
    metadata: dict[Any, Any], given: int, length: int | None
) -> None:
    shown, written = _written(metadata)

    assert shown == given and written <= MAX_METADATA
    assert length is None or written == length


class _CountedInt(int):
    printed = 0

    def __str__(self) -> str:
        _CountedInt.printed += 1
        return super().__str__()


def test_numbers_too_large_for_a_browser_are_not_printed_once_they_cannot_fit() -> None:
    _CountedInt.printed = 0
    many = [_CountedInt(HUGE) for _ in range(MAX_METADATA // 2)]

    given: dict[Any, Any] = {"many": many, _CountedInt(HUGE): many}

    entries, total = metadata_entries(given)

    assert (entries, total) == ([], 2)
    # each has 401 digits, so fewer fit than this
    assert _CountedInt.printed <= MAX_METADATA // 300


def test_a_key_python_cannot_print_is_still_answered() -> None:
    given: dict[Any, Any] = {10**5000: 1, "after": 2}

    entries, total = metadata_entries(given)

    assert (entries, total) == ([("[cannot be shown]", 1), ("after", 2)], 2)


@pytest.mark.anyio
async def test_the_routes_answer_text_utf8_cannot_write() -> None:
    odd = "half \ud800 of a pair"
    tasks = _tasks(
        _task(
            "audit",
            samples=[
                _sample(
                    odd, metadata={odd: [odd]}, sample_input=odd, sample_description=odd
                )
            ],
            metadata={odd: {"nested": odd}},
            task_description=odd,
        )
    )
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=Starlette(routes=task_routes(tasks))),
        base_url="http://sidecar",
    ) as client:
        listed = await client.get(f"{API_PREFIX}/tasks")
        task = await client.get(f"{API_PREFIX}/task?number=1")
        sample = await client.get(f"{API_PREFIX}/task/sample?task=1&number=1")

    assert [answer.status_code for answer in (listed, task, sample)] == [200] * 3
    # and a browser reads back the text that was given
    assert json.loads(task.content)["task"]["metadata"]["entries"] == [
        [odd, {"nested": odd}]
    ]
    found = json.loads(sample.content)["sample"]
    assert (found["sample_id"], found["metadata"]["entries"]) == (odd, [[odd, [odd]]])


def test_a_key_too_long_to_show_is_left_out_with_all_after_it() -> None:
    entries, total = metadata_entries({"x" * (MAX_METADATA + 1): 1, "after": 2})

    assert (entries, total) == ([], 2)


@pytest.mark.parametrize("depth", [MAX_DEPTH - 1, MAX_DEPTH + 1, 270, 5000])
def test_metadata_nested_deep_is_answered_whatever_its_depth(depth: int) -> None:
    deep: object = 1
    for _ in range(depth):
        deep = [deep]
    task = _task("deep", metadata={"deep": deep, "after": 1})

    page = read_task(_tasks(task), 1).task

    assert page is not None and page.metadata is not None
    shown = dict(page.metadata.entries)
    assert shown["after"] == 1
    assert (shown["deep"] == "[cannot be shown]") == (depth > MAX_DEPTH)
    # and the answer is written as JSON
    json.dumps(page.model_dump(mode="json"))


@pytest.mark.parametrize(
    ("given", "path", "file"),
    [
        (
            "https://user:pass@files.example/suite/test.json?sig=EXAMPLE#part",
            "https://files.example/test.json",
            "test.json",
        ),
        ("s3://bucket/suite/test.yaml", "s3://bucket/test.yaml", "test.yaml"),
        # an `@` after a `/` is a password that holds one or a folder that
        # holds an `@`, so all but the scheme is hidden
        (
            "https://user:pa/ss@files.example/suite/test.yaml",
            "https://…",
            "…",
        ),
        # or a `?` or a `#`, which doesn't begin the query there
        # an `@` or a link after a `?` or a `#` is a password that holds
        # one, or a query that holds an `@` or a link: all of it is hidden
        ("https://user:pa?SECRET@files.example/suite/test.yaml", "https://…", "…"),
        (
            "simplecache::https://user:pa#SECRET@files.example/test.yaml",
            "https://…",
            "…",
        ),
        (
            "https://files.example/suite/test.yaml?email=sam@example.org&token=SECRET",
            "https://…",
            "…",
        ),
        (
            "https://files.example/suite/test.yaml?next=::https://SECRET/x",
            "https://files.example/test.yaml",
            "test.yaml",
        ),
        (
            "sftp://user:pa#SECRET@h1/dir/a.zip::https://u2:p2@h2/b/c.yaml",
            "sftp://…",
            "…",
        ),
        # a user and password in a chain, or what reads as one, hides it
        (
            "https://user:pa://SECRET@files.example/suite/test.yaml",
            "https://…",
            "…",
        ),
        (
            "https://user:pa::SECRET@files.example/suite/test.yaml",
            "https://…",
            "…",
        ),
        (
            "https://user:ab::SECRET://cd@files.example/suite/test.yaml",
            "https://…",
            "…",
        ),
        (
            "https://files.example/SECRETFOLDER/",
            "https://files.example",
            "files.example",
        ),
        # a folder of the path may be a credential, as a link made to share
        (
            "https://storage.example/p/SECRET/n/ns/b/bucket/o/tasks.yaml",
            "https://storage.example/tasks.yaml",
            "tasks.yaml",
        ),
        # and a query may hold what reads as a chain's link
        (
            "https://files.example/foo.json?access_token=abc::SecretPart",
            "https://files.example/foo.json",
            "foo.json",
        ),
        (
            "simplecache::https://user:pass@files.example/test.json?sig=EXAMPLE",
            "https://files.example/test.json",
            "test.json",
        ),
        (
            "zip://data.json::https://files.example/suite/a.zip",
            "https://files.example/a.zip",
            "a.zip",
        ),
        (
            "zip://data.json::https://user:pass@files.example/a.zip",
            "zip://…",
            "…",
        ),
        (
            "zip://data.json::simplecache::s3://bucket/suite/a.zip#part",
            "s3://bucket/a.zip",
            "a.zip",
        ),
        ("zip://data.json::/srv/tasks/a.zip", "a.zip", "a.zip"),
        # one whose host can't be told is its file's name alone
        (
            "simplecache::user:pass@files.example/test.json?sig=EXAMPLE",
            "test.json",
            "test.json",
        ),
        ("zip://data.json::https://user:pass@[bad/a.zip", "zip://…", "…"),
    ],
)
def test_a_tasks_file_read_from_a_url_is_shown_without_what_may_be_a_credential(
    given: str, path: str, file: str
) -> None:
    task = _task("remote")
    task.read_from(given)

    page = read_task(_tasks(task), 1).task
    listed = read_tasks(_tasks(task)).tasks[0]

    assert page is not None
    assert (page.path, page.file, listed.file) == (path, file, file)


def test_a_value_is_made_text_without_printing_more_than_is_shown() -> None:
    _CountedInt.printed = 0
    long = _CountedInt(10**4000)

    assert bounded_text(long) == "[cannot be shown]"
    assert _CountedInt.printed == 0
    assert bounded_text(10**150) == str(10**150)
    # a number of a few digits too many is withheld whole, never cut: cut, it
    # would read as another number
    assert bounded_text(10**199) == str(10**199)
    assert bounded_text(10**200) == "[cannot be shown]"
    assert bounded_text(-(10**199)) == "[cannot be shown]"
    assert bounded_text("a" * 500) == "a" * MAX_TASK_NAME
    assert bounded_text(b"x" * 1_000_000) == "[cannot be shown]"
    assert bounded_text(7) == "7"


def test_a_sample_id_too_long_to_print_fails_no_page() -> None:
    # a YAML file may give a whole number Python won't print
    huge = int("f" * 3800, 16)
    odd = _sample("x").model_copy(update={"sample_id": huge})
    tasks = _tasks(_task("big", [odd, _sample(1)]))
    evals = EvalTasks()
    kept = _kept("eval-one", "weather", [huge, 2], held=[odd])

    page = read_task(tasks, 1).task
    detail = read_task_sample(tasks, 1, 1).sample
    registered = read_eval_task(evals, [kept], 1).task
    sample = read_eval_task_sample(evals, [kept], 1, 1).sample

    assert page is not None and registered is not None
    assert detail is not None and sample is not None
    shown = [page.samples[0], detail, registered.samples[0], sample]
    assert [each.sample_id for each in shown] == ["[cannot be shown]"] * 4
    assert (page.samples[1].sample_id, registered.samples[1].sample_id) == ("1", "2")


def test_a_sample_the_tasks_page_does_not_list_has_no_place() -> None:
    tasks = _tasks(_task("many", MAX_SAMPLES + 1))

    page = read_task(tasks, 1).task

    assert page is not None
    assert (len(page.samples), page.samples_total) == (MAX_SAMPLES, MAX_SAMPLES + 1)
    assert read_task_sample(tasks, 1, MAX_SAMPLES).sample is not None
    assert read_task_sample(tasks, 1, MAX_SAMPLES + 1).sample is None


def test_metadata_read_and_not_shown_is_read_once_over_all_its_entries() -> None:
    read = 0

    class Counted(list[int]):
        def __iter__(self) -> Iterator[int]:
            nonlocal read
            for each in super().__iter__():
                read += 1
                yield each

    deep: Any = 1
    for _ in range(MAX_DEPTH + 2):
        deep = [deep]
    # each entry is read for most of what may be shown, and then can't be
    given = {f"entry {at}": [Counted([0] * 40_000), deep] for at in range(10)}

    entries, total = metadata_entries(given)

    assert total == 10
    assert [value for _, value in entries] == ["[cannot be shown]"]
    assert read <= MAX_METADATA + 1


@pytest.mark.parametrize(
    "metadata",
    [
        # whole numbers too large for a browser, as keys nested in a value
        {"x": {10**16 + at: 0 for at in range(2500)}},
        {"x": {10**18 + at: 1 for at in range(1800)}},
    ],
)
def test_metadata_with_large_number_keys_is_given_where_it_fits(
    metadata: dict[Any, Any],
) -> None:
    shown, written = _written(metadata)

    assert (shown, written <= MAX_METADATA) == (1, True)


def test_bytes_too_long_to_show_are_not_printed() -> None:
    printed = 0

    class Counted(bytes):
        def __str__(self) -> str:
            nonlocal printed
            printed += 1
            return super().__str__()

        __repr__ = __str__

    entries, total = metadata_entries({"blob": Counted(b"x" * 1_050_000), "after": 1})

    assert (entries, total, printed) == ([], 2, 0)


def test_a_key_of_bytes_too_long_to_show_is_not_printed() -> None:
    printed = 0

    class Counted(bytes):
        def __str__(self) -> str:
            nonlocal printed
            printed += 1
            return super().__str__()

        __repr__ = __str__

    # as a YAML file's binary key, in a mapping inside the metadata
    nested = {"inner": {Counted(b"x" * 1_050_000): 1}, "after": 1}
    entries, total = metadata_entries(nested)

    assert (entries, total, printed) == ([], 2, 0)


def test_metadata_is_worked_out_once_for_as_long_as_what_it_is_of_is_held() -> None:
    read = 0

    class Counted(dict[str, Any]):
        def items(self) -> Any:
            nonlocal read
            read += 1
            return super().items()

    task = _task("audit", 1)
    task.metadata = Counted(task.metadata)
    tasks = _tasks(task)
    evals = EvalTasks()
    kept = _kept("eval-one", "weather", ["a"])
    kept.registered.registration.metadata = Counted({"suite": "nightly"})

    first = [read_task(tasks, 1).task, read_eval_task(evals, [kept], 1).task]
    again = [read_task(tasks, 1).task, read_eval_task(evals, [kept], 1).task]

    assert first == again and first[0] is not None and first[0].metadata is not None
    assert read == 2
    # and a registration that takes its place is read for itself
    other = _kept("eval-one", "weather", ["a"], metadata={"suite": "weekly"})
    page = read_eval_task(evals, [other], 1).task
    assert page is not None and page.metadata is not None
    assert page.metadata.entries == [("suite", "weekly")]


def test_a_sample_added_takes_no_place_of_one_the_list_was_not_read_as_far_as() -> None:
    evals = EvalTasks()
    named: list[str | int] = ["a"] * (MAX_IDS_READ + 1)
    kept = _kept("eval-one", "weather", [*named, "b"])
    kept.registered.complete(_sample("c"))

    page = read_eval_task(evals, [kept], 1).task

    assert page is not None
    # "b" is named past where the list is read to, so "c" isn't put at its place
    assert [each.sample_id for each in page.samples] == ["a"]
    assert page.samples_total == 3


def test_a_set_with_a_member_too_long_to_show_is_left_out_before_it_is_made_text() -> (
    None
):
    printed = 0

    class Member(str):
        def __repr__(self) -> str:
            nonlocal printed
            printed += 1
            return super().__repr__()

    entries, total = metadata_entries(
        {"small": {"a"}, "big": {Member("x" * (MAX_METADATA + 1))}, "after": 1}
    )

    assert (entries, total, printed) == ([("small", ["a"])], 3, 0)


def test_nested_keys_with_one_text_each_keep_their_value() -> None:
    entries, _ = metadata_entries({"by": {1: "number", "1": "text", "2": "other"}})

    assert entries == [("by", {"1": "number", "1 (str)": "text", "2": "other"})]


def test_a_tool_call_whose_name_was_shortened_says_some_was_left_out() -> None:
    def calls(name: str) -> ChatMessageAssistant:
        return ChatMessageAssistant(
            content="ok", tool_calls=[ToolCall(id="1", function=name, arguments={})]
        )

    fits, long = "f" * MAX_TASK_NAME, "f" * (MAX_TASK_NAME + 1)

    assert message_text(calls(fits)) == (f"ok\n[tool call: {fits}]", False)
    assert message_text(calls(long)) == (f"ok\n[tool call: {fits}]", True)


def test_a_file_samples_metadata_is_kept_no_longer_than_its_page() -> None:
    from inspect_sentinel.sidecar import _ui_api

    tasks = _tasks(_task("audit", 5))
    kept = len(_ui_api._METADATA)

    pages = [read_task_sample(tasks, 1, place).sample for place in range(1, 6)]

    assert all(page is not None and page.metadata is not None for page in pages)
    assert len(_ui_api._METADATA) == kept


def test_a_tasks_tools_are_listed_by_name_up_to_the_most_shown() -> None:
    tools = {f"tool-{n:04}": f"pkg/tool-{n}" for n in reversed(range(MAX_TOOLS + 5))}

    page = read_task(_tasks(_task("audit", tools=tools)), 1).task

    assert page is not None and page.tools_total == MAX_TOOLS + 5
    assert [tool.name for tool in page.tools] == sorted(tools)[:MAX_TOOLS]
