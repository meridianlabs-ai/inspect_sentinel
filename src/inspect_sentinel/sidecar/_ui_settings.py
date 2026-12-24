import math
import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, cast

import click
from click.core import ParameterSource

from ._handler import Handler
from ._state import RUN_EXPIRY
from ._tls import ServerTls
from ._ui_details import (
    read_endpoints,
    read_generate_config,
    read_model_roles,
    read_process,
    read_sentinel,
    shown_command_line,
)
from ._ui_models import (
    ConfigurationResponse,
    FileTaskInfo,
    SettingGroup,
    SettingInfo,
    SettingSource,
    SettingValue,
)
from ._ui_tasks import file_task_rows

SETTING_GROUPS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("Files", ("sentinel", "tasks", "tls.cert", "tls.key", "tls.client_ca")),
    (
        "Network",
        (
            "host",
            "port",
            "ui_host",
            "ui_port",
            "envoy.port",
            "envoy.headers",
            "health_port",
            "eval_port",
            "tls.post_quantum",
            "max_body_bytes",
        ),
    ),
    (
        "Judging",
        (
            "judging_timeout",
            "max_agent_calls",
            "review_timeout",
            "stream_release",
            "keepalive",
            "reject_status",
        ),
    ),
    (
        "Evals and tasks",
        (
            "strictness",
            "runtime_task_registration",
            "withhold_results",
            "task_expiry",
            "max_task_registrations",
            "timestamp_window",
        ),
    ),
    ("Samples and sessions", ("agent_session_header", "sample_expiry")),
    ("Record log", ("record_log", "record_log_fallback")),
)
"""Every setting the Configuration page lists, by the key the configuration file gives it, in its group: a setting added to the server is added here too."""

# a setting's options that aren't its key with underscores, the current one
# first, then the deprecated one whose value it takes when it isn't given
_RENAMED: dict[str, tuple[str, ...]] = {
    "tasks": ("tasks_folder",),
    "envoy.headers": ("envoy_header",),
    "stream_release": ("stream_release", "release"),
    "withhold_results": ("withhold_results", "eval_results"),
    "agent_session_header": ("agent_session_header", "run_header"),
    "sample_expiry": ("sample_expiry", "run_expiry"),
}

SETTING_OPTIONS: dict[str, tuple[str, ...]] = {
    key: _RENAMED.get(key, (key.replace(".", "_"),))
    for _, keys in SETTING_GROUPS
    for key in keys
}
"""The parameters of `sentinel serve` that set each setting, the current one first."""

_FILES = frozenset({"tasks", "tls.cert", "tls.key", "tls.client_ca"})

# the settings the handler holds, as it is running with them
_HANDLER = (
    "stream_release",
    "reject_status",
    "judging_timeout",
    "max_agent_calls",
    "withhold_results",
    "strictness",
    "review_timeout",
    "agent_session_header",
    "record_log_fallback",
    "keepalive",
    "timestamp_window",
    "runtime_task_registration",
    "task_expiry",
    "max_task_registrations",
    "sample_expiry",
    "record_log",
)

# settings whose None is no limit: no expiry for a question
_NONE_IS_NO_LIMIT = frozenset({"review_timeout"})

# what an option's default stands for, where the option itself has none or
# None, so that the command can tell a value given from none
_DEFAULTS: dict[str, Any] = {
    "sentinel": None,
    "tasks": None,
    "envoy.headers": [],
    "stream_release": "whole",
    "withhold_results": False,
    "sample_expiry": RUN_EXPIRY,
}

_SOURCES: dict[ParameterSource, SettingSource] = {
    ParameterSource.COMMANDLINE: "command line",
    ParameterSource.DEFAULT_MAP: "file",
    ParameterSource.DEFAULT: "default",
}


@dataclass(frozen=True)
class StartedWith:
    """What the server was started with that its listeners aren't otherwise told, for the health UI to show."""

    values: Mapping[str, Any] = field(default_factory=dict[str, Any])
    """Settings' values, by key, that only the caller knows, such as the configuration file's path."""

    sources: Mapping[str, SettingSource | None] = field(
        default_factory=dict[str, SettingSource | None]
    )
    """Where each setting's value came from, by key, as `sentinel serve`'s command line has it; empty when the server was started from Python."""

    defaults: Mapping[str, Any] = field(default_factory=dict[str, Any])
    """Each option's own default, by key; empty when the server was started from Python."""

    command_line: Sequence[str] | None = None
    """The command line as the health UI shows it, as `shown_command_line` gives it; None when the server was started from Python."""


def command_line_settings(
    ctx: click.Context, sentinel: str, arguments: Sequence[str]
) -> StartedWith:
    """Where each setting of `sentinel serve` came from, and its default, as click recorded them, and its command line.

    Args:
        ctx: The command's context, once its options are settled.
        sentinel: `--sentinel` as given: a configuration file, or a registered name.
        arguments: The command's arguments as given.
    """
    options = {param.name: param for param in ctx.command.params}
    sources: dict[str, SettingSource | None] = {}
    defaults: dict[str, Any] = {}
    for key, names in SETTING_OPTIONS.items():
        found = [ctx.get_parameter_source(name) for name in names]
        # a value given under the old name stands where the new one isn't given
        given = next(
            (source for source in found if source is not ParameterSource.DEFAULT),
            ParameterSource.DEFAULT,
        )
        # no option reads the environment or prompts, so no other source is
        # named; one that did would be shown as unknown
        sources[key] = _SOURCES.get(given) if given is not None else None
        option = options[names[0]]
        default = _DEFAULTS[key] if key in _DEFAULTS else option.default
        if default is not None and not option.multiple:
            # as the option's own values are, so that 60 is 60.0 where they are
            default = option.type(default, option, ctx)
        defaults[key] = default
    return StartedWith(
        values={
            # as it was given, made absolute, not resolved through a link
            "sentinel": os.path.abspath(sentinel)
            if Path(sentinel).is_file()
            else sentinel,
            "tasks": ctx.params["tasks_folder"],
        },
        sources=sources,
        defaults=defaults,
        command_line=shown_command_line(ctx.command_path, arguments),
    )


def read_settings(
    handler: Handler,
    served: Mapping[str, Any],
    tls: ServerTls | None,
    started_with: StartedWith | None,
    started: datetime,
) -> ConfigurationResponse:
    """The settings the server runs with, and the rest of what the Configuration page shows, as the health UI shows them.

    Args:
        handler: The handler the server runs.
        served: The settings the listeners are built with, by key.
        tls: The certificates the server serves with, or None.
        started_with: What the server was started with beyond those, or None.
        started: When the server started.
    """
    given = started_with if started_with is not None else StartedWith()
    held = handler.settings
    values: dict[str, Any] = {
        # unknown unless the caller says
        "sentinel": None,
        "tasks": None,
        "envoy.port": None,
        "envoy.headers": None,
        "tls.cert": tls.cert if tls is not None else None,
        "tls.key": tls.key if tls is not None else None,
        "tls.client_ca": tls.client_ca if tls is not None else None,
        "tls.post_quantum": tls.post_quantum if tls is not None else None,
        **{key: held[key] for key in _HANDLER},
        **served,
        **given.values,
    }
    if values["keepalive"] is None:
        # keepalives off, which the command line gives as 0
        values["keepalive"] = 0.0
    for key in _FILES:
        if values[key] is not None:
            # as configured, made absolute: a link, such as a mounted
            # secret's, is shown as itself rather than what it points to
            values[key] = os.path.abspath(values[key])
    groups = [
        SettingGroup(
            name=name,
            settings=[_setting(key, values[key], given) for key in keys],
        )
        for name, keys in SETTING_GROUPS
    ]
    tasks: list[str] = held["tasks"]
    # no more of the sentinel, its roles and its endpoints than the record
    # log's start entry holds, whether or not one is written
    start = handler.start_entry()
    return ConfigurationResponse(
        groups=groups,
        tasks_loaded=len(tasks) if values["tasks"] is not None or tasks else None,
        tasks=[
            FileTaskInfo(task=row.task, samples=row.samples)
            for row in file_task_rows(handler.held_tasks()[0])
        ],
        certificate_expires=tls.cert_expires if tls is not None else None,
        process=read_process(handler, start, started, given.command_line),
        sentinel=read_sentinel(handler, start),
        model_roles=read_model_roles(start),
        generate_config=read_generate_config(handler),
        endpoints=read_endpoints(start),
    )


def _setting(key: str, value: Any, given: StartedWith) -> SettingInfo:
    default = given.defaults.get(key)
    if (
        isinstance(default, float)
        and isinstance(value, int)
        and not isinstance(value, bool)
    ):
        value = float(value)
    return SettingInfo(
        key=key,
        value=_shown(value),
        unlimited=_unlimited(key, value),
        source=given.sources.get(key),
        default=_shown(default),
        default_unlimited=key in given.defaults and _unlimited(key, default),
    )


def _unlimited(key: str, value: Any) -> bool:
    if isinstance(value, float) and math.isinf(value):
        return True
    return value is None and key in _NONE_IS_NO_LIMIT


def _shown(value: Any) -> SettingValue:
    # a time with no limit is None, as the record log writes it
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, tuple | list):
        return [str(each) for each in cast("Sequence[Any]", value)]
    if isinstance(value, Path):
        return str(value)
    return value
