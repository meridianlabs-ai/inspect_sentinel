from collections.abc import Callable, Mapping, Sequence
from datetime import datetime
from pathlib import Path
from typing import Any, Literal, cast

from inspect_ai._util.registry import (
    is_registry_object,
    registry_info,
    registry_unqualified_name,
)
from inspect_ai.log import SentinelConfig, SentinelEntry
from inspect_ai.model import GenerateConfig

from .._config import config_name
from .._decorators import CHILDREN_ATTR, watched_stages
from .._step import AfterGenerate, AfterToolCall, BeforeGenerate, BeforeToolCall
from .._types import Group
from ._handler import Handler
from ._host import SidecarHost, model_role_option
from ._ui_models import (
    EndpointInfo,
    GenerateSettingInfo,
    ModelRoleInfo,
    ProcessInfo,
    SentinelChildrenInfo,
    SentinelNodeInfo,
    StageName,
    VersionsInfo,
)
from ._ui_monitors import MonitorRow

HIDDEN = "…"
"""What the command line shows in place of a value that may hold a secret."""

_STAGES: dict[type[Any], StageName] = {
    BeforeGenerate: "model_input",
    AfterGenerate: "model_output",
    BeforeToolCall: "tool_call",
    AfterToolCall: "tool_result",
}

# the settings for every judge model whose values are limits, never a secret;
# any other is sent by its key alone
_SHOWN_SETTINGS = frozenset(
    {
        "max_connections",
        "adaptive_connections",
        "max_retries",
        "timeout",
        "attempt_timeout",
        "stream_idle_timeout",
    }
)


def _free_form_role(value: str) -> bool:
    # anything but ROLE=MODEL, as `sentinel serve` reads it: the mapping form
    # holds the role's settings
    split = model_role_option(value)
    return split is None or split[2]


def _not_a_file(value: str) -> bool:
    return not Path(value).is_file()


# the options whose value can hold free-form settings, and so a header or a
# key, with when a value is one
_FREE_FORM: dict[str, Callable[[str], bool]] = {
    "--model-role": _free_form_role,
    "--generate-config": _not_a_file,
}


def shown_command_line(command: str, arguments: Sequence[str]) -> list[str]:
    """The command line as the health UI shows it: the command, then each argument as given, but `HIDDEN` for the value of an option that can hold free-form settings.

    Args:
        command: The command as click names it, such as `sentinel serve`.
        arguments: The command's arguments as given.
    """
    shown = [command]
    hides: Callable[[str], bool] | None = None
    for argument in arguments:
        if hides is not None:
            # the value of the option before it
            shown.append(HIDDEN if hides(argument) else argument)
            hides = None
            continue
        option, sep, value = argument.partition("=")
        found = _FREE_FORM.get(option)
        if found is not None and sep:
            shown.append(f"{option}={HIDDEN}" if found(value) else argument)
            continue
        shown.append(argument)
        hides = found
    return shown


def read_process(
    handler: Handler,
    start: Mapping[str, Any],
    started: datetime,
    command_line: Sequence[str] | None,
) -> ProcessInfo:
    return ProcessInfo(
        started=started,
        host=start["host"],
        versions=VersionsInfo.model_validate(start["versions"]),
        record_log_id=handler.record_log_id,
        command_line=list(command_line) if command_line is not None else None,
    )


def read_sentinel(handler: Handler, start: Mapping[str, Any]) -> list[SentinelNodeInfo]:
    # the configuration as the start entry writes it, beside the instances it
    # was recorded from, which alone know what each watches
    config = SentinelConfig.model_validate(start["sentinel_config"])
    return _layer(config.root, handler.sentinel)


def monitor_rows(handler: Handler) -> list[MonitorRow]:
    """The rows of the Overview page's Monitors table: each monitor instance of the running sentinel, in configuration order, at each stage it watches, with the path the runner records it at.

    They are found from the instances themselves, as the sentinel tree's nodes are given their kind and stages, and named as the tree names them. A monitor given alone to a protocol's param, as in `threshold(suspicion())`, has a row too, though the `start` entry, and so the tree, records it as a param's value rather than a node of its own.
    """
    rows: list[MonitorRow] = []
    given = handler.sentinel
    if _given_root(given):
        _instance_rows(given, "", rows)
    else:
        for name, child in _named(given):
            _instance_rows(child, name, rows)
    return rows


def instance_paths(handler: Handler) -> dict[str, str]:
    """The registry name of the factory of each monitor and protocol of the running sentinel, by the path the runner records it at, as its configuration gives them: the paths the sentinel tree of `/api/configuration` has. A protocol may run others under names it makes as it runs, which are not among them, or are another's."""
    paths: dict[str, str] = {}
    given = handler.sentinel
    if _given_root(given):
        _instance_paths(given, "", paths)
    else:
        for name, child in _named(given):
            _instance_paths(child, name, paths)
    return paths


def top_protocol(handler: Handler) -> str | None:
    """The name the sentinel tree of `/api/configuration` gives the running sentinel's top protocol, or None where the top protocol is no node of that tree: a sentinel given as a list, a mapping or a monitor runs under a `concurrent()` of the runner's own."""
    given = handler.sentinel
    if not _given_root(given):
        return None
    return registry_unqualified_name(registry_info(given))


def _instance_paths(instance: object, path: str, paths: dict[str, str]) -> None:
    if path:
        paths[path] = registry_info(instance).name
    children: Mapping[str, object] = getattr(instance, CHILDREN_ATTR, {})
    for layer in children.values():
        for name, child in _named(layer):
            _instance_paths(child, f"{path}/{name}" if path else name, paths)


def _given_root(given: object) -> bool:
    # whether the one protocol given is the root, at the empty path, as
    # resolve_sentinel takes it; any other configuration is run under a
    # concurrent() of its own, so its top layer's paths are their names
    return (
        is_registry_object(given)
        and not isinstance(given, Group)
        and registry_info(given).type == "protocol"
    )


def _named(layer: object) -> list[tuple[str, object]]:
    # a layer's instances by the names the runner gives them: a mapping's
    # keys, otherwise registry names without the package
    if isinstance(layer, Mapping):
        mapping = cast(Mapping[object, object], layer)
        return [(str(k), v) for k, v in mapping.items() if is_registry_object(v)]
    items: list[object] = (
        list(cast(Sequence[object], layer))
        if isinstance(layer, Sequence) and not isinstance(layer, str)
        else [layer]
    )
    return [
        (registry_unqualified_name(registry_info(item)), item)
        for item in items
        if is_registry_object(item)
    ]


def _instance_rows(instance: object, path: str, rows: list[MonitorRow]) -> None:
    info = registry_info(instance)
    if info.type == "monitor":
        name = path.rpartition("/")[2]
        rows.extend(
            MonitorRow(path, name, config_name(info.name), stage)
            for stage in _stages(instance)
        )
    children: Mapping[str, object] = getattr(instance, CHILDREN_ATTR, {})
    for layer in children.values():
        for name, child in _named(layer):
            _instance_rows(child, f"{path}/{name}" if path else name, rows)


def _layer(
    layer: SentinelEntry | list[SentinelEntry] | dict[str, SentinelEntry],
    given: object,
) -> list[SentinelNodeInfo]:
    if isinstance(layer, SentinelEntry):
        return [_node(registry_unqualified_name(layer.name), layer, given)]
    if isinstance(layer, list):
        items = (
            list(cast(Sequence[object], given))
            if isinstance(given, Sequence) and not isinstance(given, str)
            else []
        )
        if len(items) != len(layer):
            items = [None] * len(layer)
        return [
            _node(registry_unqualified_name(entry.name), entry, item)
            for entry, item in zip(layer, items, strict=True)
        ]
    named: Mapping[str, object] = (
        cast(Mapping[str, object], given) if isinstance(given, Mapping) else {}
    )
    return [_node(name, entry, named.get(name)) for name, entry in layer.items()]


def _node(name: str, entry: SentinelEntry, instance: object) -> SentinelNodeInfo:
    known = instance is not None and hasattr(instance, CHILDREN_ATTR)
    children: Mapping[str, object] = getattr(instance, CHILDREN_ATTR) if known else {}
    return SentinelNodeInfo(
        name=name,
        registry_name=entry.name,
        kind=cast(Literal["monitor", "protocol"], registry_info(instance).type)
        if known
        else None,
        stages=_stages(instance) if known else None,
        version=entry.version,
        params=entry.params,
        children=[
            SentinelChildrenInfo(
                param=param, nodes=_layer(layer.root, children.get(param))
            )
            for param, layer in entry.nested.items()
        ],
    )


def _stages(instance: object) -> list[StageName]:
    watched = watched_stages(cast(Any, instance))
    return [stage for step, stage in _STAGES.items() if step in watched]


def read_model_roles(
    handler: Handler, start: Mapping[str, Any]
) -> list[ModelRoleInfo] | None:
    roles: dict[str, str] | None = start["settings"]["model_roles"]
    if roles is None:
        return None
    host = handler.host
    own = host.role_settings if isinstance(host, SidecarHost) else None
    return [
        ModelRoleInfo(
            role=role,
            model=model,
            settings=_generate_settings(own[role]) if own is not None else None,
        )
        for role, model in roles.items()
    ]


def read_generate_config(handler: Handler) -> list[GenerateSettingInfo] | None:
    host = handler.host
    if not isinstance(host, SidecarHost):
        return None
    return _generate_settings(host.generate_config)


def _generate_settings(config: GenerateConfig) -> list[GenerateSettingInfo]:
    given = config.model_dump(mode="json", exclude_none=True)
    return [_generate_setting(key, value) for key, value in given.items()]


def _generate_setting(key: str, value: Any) -> GenerateSettingInfo:
    if key in _SHOWN_SETTINGS:
        return GenerateSettingInfo(key=key, value=value, withheld=False)
    if key == "extra_headers":
        # as an endpoint's headers are shown: by name
        names = sorted(cast(Mapping[str, Any], value))
        return GenerateSettingInfo(key=key, value=list(names), withheld=False)
    return GenerateSettingInfo(key=key, value=None, withheld=True)


def read_endpoints(start: Mapping[str, Any]) -> list[EndpointInfo]:
    endpoints: dict[str, dict[str, Any]] = start.get("endpoints", {})
    return [
        EndpointInfo.model_validate({"name": name, **described})
        for name, described in endpoints.items()
    ]
