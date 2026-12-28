import re
from collections.abc import Callable, Mapping, Sequence
from datetime import datetime
from pathlib import Path
from typing import Any, Final, Literal, cast

from inspect_ai._util.registry import (
    is_registry_object,
    registry_info,
    registry_lookup,
    registry_unqualified_name,
)
from inspect_ai.log import SentinelConfig, SentinelEntry
from inspect_ai.model import GenerateConfig

from .._config import config_name
from .._decorators import CHILDREN_ATTR, VERSION, watched_stages
from .._step import AfterGenerate, AfterToolCall, BeforeGenerate, BeforeToolCall
from .._types import Group
from ._handler import Handler
from ._host import SidecarHost, model_role_option
from ._registration import shown_url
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
from ._ui_steps import MAX_NAME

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
            shown.append(HIDDEN if hides(argument) else without_credentials(argument))
            hides = None
            continue
        option, sep, value = argument.partition("=")
        found = _FREE_FORM.get(option)
        if found is not None and sep:
            shown.append(
                f"{option}={HIDDEN}" if found(value) else without_credentials(argument)
            )
            continue
        shown.append(without_credentials(argument))
        hides = found
    return shown


def without_credentials(text: str) -> str:
    """A location as the health UI shows it. Of one that is or holds a URL, or a chain of them (`simplecache::https://host/folder/file`), only what can't hold a credential is shown: the scheme, the host and the file's name, without a user and password, the folders of its path, a query or a fragment. One that can't be read without a risk of showing a credential is shown as its scheme alone (see `shown_url`). Anything else is as given."""
    read = shown_url(text)
    if read is None:
        return text
    head = text[: read.start]
    if read.scheme is None or read.host is None:
        # a chain that ends in a local path is hidden too: what reads as
        # one may be a host written with `::` and the folders after it
        first = text[read.start :].partition("://")[0]
        return f"{head}{first}://{HIDDEN}"
    return (
        f"{head}{read.scheme}://{read.host}/{read.name}"
        if read.name
        else f"{head}{read.scheme}://{read.host}"
    )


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
    given = handler.sentinel
    root = _given_root(given)
    nodes = _layer(config.root, given, None if root else "")
    # A path is one node's alone. Two instances of one name in a list run at
    # one path, and the one protocol given as the root, which has no path and
    # goes by its name, may share that name with a protocol under it: neither
    # of such a pair can be told from the other by the path.
    paths: dict[str, int] = {}
    _count_paths(nodes, paths)
    if root and len(nodes) == 1 and paths.get(nodes[0].path or "", 0) > 1:
        # the protocol under it keeps the path, which is where it runs
        paths[nodes[0].path or ""] -= 1
        nodes[0].path = None
    _drop_shared_paths(nodes, paths)
    return nodes


def _count_paths(nodes: list[SentinelNodeInfo], paths: dict[str, int]) -> None:
    for node in nodes:
        if node.path is not None:
            paths[node.path] = paths.get(node.path, 0) + 1
        for group in node.children:
            _count_paths(group.nodes, paths)


def _drop_shared_paths(nodes: list[SentinelNodeInfo], paths: dict[str, int]) -> None:
    for node in nodes:
        if node.path is not None and paths[node.path] > 1:
            node.path = None
        for group in node.children:
            _drop_shared_paths(group.nodes, paths)


def named_protocols(nodes: list[SentinelNodeInfo]) -> frozenset[str]:
    """The path of each protocol of the sentinel tree that has one: every name a step may give as who decided it."""
    found: set[str] = set()
    _protocol_paths(nodes, found)
    return frozenset(found)


def _protocol_paths(nodes: list[SentinelNodeInfo], found: set[str]) -> None:
    for node in nodes:
        if node.path is not None and node.kind == "protocol":
            found.add(node.path)
        for group in node.children:
            _protocol_paths(group.nodes, found)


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


def instance_paths(handler: Handler) -> dict[str, object]:
    """Each monitor and protocol of the running sentinel, by the path the runner records it at, as its configuration gives them. A protocol may run others under names it makes as it runs, which are not among them, or are another's: only the instance itself tells."""
    paths: dict[str, object] = {}
    given = handler.sentinel
    if _given_root(given):
        _instance_paths(given, "", paths)
    else:
        for name, child in _named(given):
            _instance_paths(child, name, paths)
    return paths


def top_protocol(handler: Handler, nodes: list[SentinelNodeInfo]) -> str | None:
    """The path the sentinel tree gives the running sentinel's top protocol, which is its name, or None where it has none: a sentinel given as a list, a mapping or a monitor runs under a `concurrent()` of the runner's own, which is no node of the tree, and a top protocol whose name is the path of a protocol under it is not named."""
    if not _given_root(handler.sentinel) or len(nodes) != 1:
        return None
    return nodes[0].path


def _instance_paths(instance: object, path: str, paths: dict[str, object]) -> None:
    if path:
        # two of one name run at one path, which then tells neither
        paths[path] = instance if paths.get(path, instance) is instance else None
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
    above: str | None,
) -> list[SentinelNodeInfo]:
    # `above` is the path of the instance the layer is under, "" at the top,
    # and None for the one protocol given as the root, which has no path
    if isinstance(layer, SentinelEntry):
        return [_node(registry_unqualified_name(layer.name), layer, given, above)]
    if isinstance(layer, list):
        items = (
            list(cast(Sequence[object], given))
            if isinstance(given, Sequence) and not isinstance(given, str)
            else []
        )
        if len(items) != len(layer):
            items = [None] * len(layer)
        return [
            _node(registry_unqualified_name(entry.name), entry, item, above)
            for entry, item in zip(layer, items, strict=True)
        ]
    named: Mapping[str, object] = (
        cast(Mapping[str, object], given) if isinstance(given, Mapping) else {}
    )
    return [_node(name, entry, named.get(name), above) for name, entry in layer.items()]


def _node(
    name: str, entry: SentinelEntry, instance: object, above: str | None
) -> SentinelNodeInfo:
    known = instance is not None and hasattr(instance, CHILDREN_ATTR)
    children: Mapping[str, object] = getattr(instance, CHILDREN_ATTR) if known else {}
    # where the runner records it: the root has no path and goes by its name
    ran_at = "" if above is None else f"{above}/{name}" if above else name
    path = name if above is None else ran_at
    groups = [
        SentinelChildrenInfo(
            param=param, nodes=_layer(layer.root, children.get(param), ran_at)
        )
        for param, layer in entry.nested.items()
    ]
    # A monitor or protocol given alone to a param, as in
    # `threshold(suspicion())`, is written as the param's value. It runs under
    # this one all the same, so it is drawn under it too.
    params = dict(entry.params)
    for param, layer in children.items():
        if param in entry.nested or param not in params:
            continue
        nodes = _written_as_values(params[param], layer, ran_at)
        if nodes is not None:
            del params[param]
            groups.append(SentinelChildrenInfo(param=param, nodes=nodes))
    return SentinelNodeInfo(
        name=name,
        path=path if known and len(path) <= MAX_NAME else None,
        registry_name=entry.name,
        kind=cast(Literal["monitor", "protocol"], registry_info(instance).type)
        if known
        else None,
        stages=_stages(instance) if known else None,
        version=entry.version,
        params=params,
        children=groups,
    )


def _written(value: object) -> SentinelEntry | None:
    # a monitor or protocol as a param's value holds it: its kind, its
    # registry name and its own params
    if not isinstance(value, dict):
        return None
    held = cast(dict[str, Any], value)
    if held.get("type") not in ("monitor", "protocol"):
        return None
    name, params = held.get("name"), held.get("params", {})
    if not isinstance(name, str) or not isinstance(params, dict):
        return None
    version = held.get("version")
    if not isinstance(version, int):
        # a param's value doesn't write the version, so it comes from the
        # factory it names, as a nested layer's does
        factory = registry_lookup(held["type"], name)
        version = (
            None
            if factory is None
            else cast("int | None", registry_info(factory).metadata.get(VERSION))
        )
    return SentinelEntry(
        name=config_name(name),
        params=cast(dict[str, Any], params),
        version=version,
    )


def _written_as_values(
    value: object, layer: object, above: str
) -> list[SentinelNodeInfo] | None:
    # the nodes of the instances a param holds, where its value writes one
    # for each of them and nothing else; None otherwise, and the value stays
    # a param
    one = _written(value)
    values: list[object] = (
        [value]
        if one is not None
        else list(cast(dict[object, object], value).values())
        if isinstance(value, dict)
        else cast(list[object], value)
        if isinstance(value, list)
        else []
    )
    entries = [_written(each) for each in values]
    instances = _named(layer)
    if not entries or len(entries) != len(instances):
        return None
    nodes: list[SentinelNodeInfo] = []
    for entry, (name, instance) in zip(entries, instances, strict=True):
        if entry is None:
            return None
        nodes.append(_node(name, entry, instance, above))
    return nodes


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
            model=without_credentials(model),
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


_REFERENCE: Final = re.compile(r"\$\{[A-Za-z_][A-Za-z0-9_]*\}")
# a value that only names an environment variable

_PARAMETER: Final = re.compile(r"[\w.\-\[\]]*")
# a query parameter's name


def without_query_values(url: str) -> str:
    """An endpoint's URL as the health UI shows it: as written up to its query, then each parameter of the query by name with its value hidden (`?api-version=…&key=…`), as a key may be written there. A value that only names an environment variable (`${NAME}`) is shown, as nothing of the variable is in it. A parameter with no `=` is hidden whole, and a fragment is dropped."""
    base, asked, query = url.partition("#")[0].partition("?")
    if not asked:
        return base
    shown: list[str] = []
    # a parameter ends at an `&` or a `;`
    for part in re.split(r"([&;])", query):
        name, given, value = part.partition("=")
        if part in ("&", ";", ""):
            shown.append(part)
        elif not given or not _PARAMETER.fullmatch(name):
            # no name to tell from a value
            shown.append(HIDDEN)
        elif _REFERENCE.fullmatch(value):
            shown.append(part)
        else:
            shown.append(f"{name}={HIDDEN}")
    return f"{base}?{''.join(shown)}"


def read_endpoints(start: Mapping[str, Any]) -> list[EndpointInfo]:
    endpoints: dict[str, dict[str, Any]] = start.get("endpoints", {})
    return [
        EndpointInfo.model_validate(
            {"name": name, **described, "url": without_query_values(described["url"])}
        )
        for name, described in endpoints.items()
    ]
