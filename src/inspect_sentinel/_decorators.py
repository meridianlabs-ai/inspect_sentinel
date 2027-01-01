from __future__ import annotations

import inspect
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextvars import ContextVar
from functools import wraps
from pathlib import Path
from typing import (
    Any,
    NamedTuple,
    ParamSpec,
    TypeAlias,
    TypeVar,
    cast,
    get_args,
    get_type_hints,
    overload,
)
from typing import Protocol as TypingProtocol

from inspect_ai._util.registry import (
    REGISTRY_INFO,
    REGISTRY_PARAMS,
    RegistryInfo,
    RegistryType,
    is_registry_object,
    registry_add,
    registry_has,
    registry_info,
    registry_name,
    registry_tag,
)

from ._portable import check_portable
from ._report import Decision, Observation, Report
from ._sources import is_source_reference, reference_origin
from ._step import Step
from ._types import (
    Group,
    Monitor,
    MonitorGroup,
    Protocol,
    ProtocolGroup,
    Sentinel,
    SentinelFunction,
)

P = ParamSpec("P")
F = TypeVar("F", bound=Callable[..., Any])

_STEP_TYPES = frozenset(get_args(Step))
# an attribute rather than registry metadata: per-member stages live in groups,
# and registry metadata would need a name<->class mapping
STEP_TYPES_ATTR = "__sentinel_step_types__"
# the stages an instance or any instance passed to its factory watches, so the
# host can skip a stage nothing in the tree watches
WATCHED_ATTR = "__sentinel_watched__"
# the configured monitors and protocols passed to an instance's factory, by
# the param they were passed as, for the health UI to show what each watches
CHILDREN_ATTR = "__sentinel_children__"
# the registered names declared `portable=False` in an instance's tree: its own,
# those of instances passed to its factory, and those its factory built
EVAL_ONLY_ATTR = "__sentinel_eval_only__"
# set on a composition's function, which only forwards the step to its children
_FORWARDS_ATTR = "__sentinel_forwards__"
# set on a function that only answers escalations from earlier links, so it
# watches no stage of its own
_ANSWERS_ATTR = "__sentinel_answers__"
# the function a configured function guards, so configuring it again guards the
# original rather than the guard
_GUARDED_ATTR = "__sentinel_guarded__"
# what configuring an instance again replaces: the outer factory's registry
# identity and params, and the step types it recomputes; any other attribute of
# the configured instance, such as dispatch metadata, carries over
_REPLACED = frozenset({REGISTRY_INFO, REGISTRY_PARAMS, STEP_TYPES_ATTR})
# a protocol is also handed the escalations of earlier links; a monitor is not
_PARAMETERS: dict[RegistryType, tuple[str, ...]] = {
    "monitor": ("context", "step"),
    "protocol": ("context", "step", "escalations"),
}
VERSION = "version"
PORTABLE = "portable"
ENTRY_FIELDS = ("name", "params", VERSION, "meta")


class _Outside:
    pass


_OUTSIDE = _Outside()

# the function the runner is invoking; None inside its body, _OUTSIDE when no
# runner is invoking anything, so a direct call outside a run still works
_invoking: ContextVar[object] = ContextVar("sentinel_invoking", default=_OUTSIDE)


async def invoke(function: SentinelFunction, *args: object) -> Report | None:
    token = _invoking.set(function)
    try:
        return await function(*args)
    finally:
        _invoking.reset(token)


class Member(NamedTuple):
    function: SentinelFunction
    accepted: frozenset[type[Any]]


def members(sentinel: Sentinel) -> tuple[Member, ...]:
    functions: tuple[object, ...] = (
        sentinel.functions if isinstance(sentinel, Group) else (sentinel,)
    )
    return tuple(
        Member(cast(SentinelFunction, function), step_types(cast(Any, function)))
        for function in functions
    )


class _MonitorDecorator(TypingProtocol):
    @overload
    def __call__(self, factory: Callable[P, Monitor]) -> Callable[P, Monitor]: ...
    @overload
    def __call__(
        self, factory: Callable[P, MonitorGroup]
    ) -> Callable[P, MonitorGroup]: ...


class _ProtocolDecorator(TypingProtocol):
    @overload
    def __call__(self, factory: Callable[P, Protocol]) -> Callable[P, Protocol]: ...
    @overload
    def __call__(
        self, factory: Callable[P, ProtocolGroup]
    ) -> Callable[P, ProtocolGroup]: ...
    @overload
    def __call__(
        self, factory: Callable[P, Protocol | ProtocolGroup]
    ) -> Callable[P, Protocol | ProtocolGroup]: ...


@overload
def monitor(factory: Callable[P, Monitor], /) -> Callable[P, Monitor]: ...
@overload
def monitor(factory: Callable[P, MonitorGroup], /) -> Callable[P, MonitorGroup]: ...
@overload
def monitor(
    *, name: str | None = None, version: int = 0, portable: bool = True
) -> _MonitorDecorator: ...
def monitor(
    factory: Callable[P, Monitor | MonitorGroup] | None = None,
    /,
    *,
    name: str | None = None,
    version: int = 0,
    portable: bool = True,
) -> Callable[P, Monitor | MonitorGroup] | _MonitorDecorator:
    """Register a monitor factory.

    Use as `@monitor`, or as `@monitor(name=..., version=..., portable=...)`. The factory returns a function that must be `async`, take `(context, step)`, annotate `step` with exactly one stage payload, and be annotated `-> Observation`, or `-> Observation | None` if it can abstain. These are checked when the factory is called. Each function watches one stage, so `Step` or any other union is rejected; to watch several, return a `MonitorGroup` of functions, which together are one configured instance. The factory must return fresh functions on each call; a shared function would make two configured instances indistinguishable in the log and the store. A factory may instead return an instance of its kind that another factory configured, such as `sequential([...])` from a `@protocol` factory, to register that composition under its own name: it runs as configured, its records and configuration entry carry this factory's name and params, and a configuration rebuilds it by calling this factory. The returned instance is guarded afresh, not cloned: it keeps its attributes other than its registry name and params and its step types, which this factory replaces, and it shares its closure and children with the instance returned, so a factory that returns one shared instance shares that state across its configurations. Since the configuration records only this factory, bump this factory's `version` when the composition it returns changes behaviour. A function must let a cancellation exception propagate; one that swallows it can report after a sibling has already decided `terminate`.

    A configured function runs only through the runners while a sentinel is running: a protocol that calls one directly from its body raises `RuntimeError`, and must call it through `run_monitors` or `run_children` instead. Outside a run, as in a unit test, a direct call works.

    Args:
        factory: A function returning a monitor, or a `MonitorGroup`.
        name: The registered name, in place of the factory's `__name__`.
        version: The monitor's version, recorded in its registry metadata so a calibration can say which version it measured; bump it when a change alters the scores. Defaults to 0.
        portable: Whether the monitor can run outside an eval, in a proxy, recorded in its registry metadata. When True, the default, calling the factory first checks the names its code references, in its body and the functions defined inside it, and raises for inspect_ai other than a fixed list of its message, model output, config, tool and content types, environment variables, processes and threads, direct networking, and packages with compiled code. Helpers defined outside the factory are not followed. A factory with no source, as in the plain REPL before Python 3.13 or `exec()`'d code, is not checked; one whose source cannot be parsed or located is reported as not checked. False opts out, for a monitor that only runs in an eval.

    Raises:
        TypeError: If `version` is not an integer, `portable` is not a bool, or a factory parameter is named `name`, `params`, `version` or `meta`, the keys of a configuration entry.
        ValueError: If `version` is negative, or the name is `human` (in any namespace), which is reserved for `human()`, whose decisions are recorded as a person's.
        PortabilityError: When the factory is called, if the monitor is portable and its code references what a portable monitor cannot use.
    """
    if factory is not None:
        return cast(
            Callable[P, Monitor | MonitorGroup],
            _register("monitor", factory, Observation, None, 0, True),
        )

    def decorate(factory: Callable[P, Any]) -> Callable[P, Any]:
        return _register("monitor", factory, Observation, name, version, portable)

    return cast(_MonitorDecorator, decorate)


@overload
def protocol(factory: Callable[P, Protocol], /) -> Callable[P, Protocol]: ...
@overload
def protocol(factory: Callable[P, ProtocolGroup], /) -> Callable[P, ProtocolGroup]: ...
@overload
def protocol(
    factory: Callable[P, Protocol | ProtocolGroup], /
) -> Callable[P, Protocol | ProtocolGroup]: ...
@overload
def protocol(
    *, name: str | None = None, version: int = 0, portable: bool = True
) -> _ProtocolDecorator: ...
def protocol(
    factory: Callable[P, Protocol | ProtocolGroup] | None = None,
    /,
    *,
    name: str | None = None,
    version: int = 0,
    portable: bool = True,
) -> Callable[P, Protocol | ProtocolGroup] | _ProtocolDecorator:
    """Register a protocol factory.

    Same contract as `@monitor`, with each returned function taking `(context, step, escalations)` and annotated `-> Decision`, or `-> Decision | None` if it can abstain. `escalations`, annotated `Escalations` (`tuple[Reported[Decision], ...]`), holds the escalations of the links before this one in a `sequential()`, in the order they escalated, so a protocol after them sees who escalated and why; it is empty anywhere else, since escalations do not cross layers. A monitor is never handed them, so its observation does not depend on what another monitor or protocol decided. `step` may also be annotated `Step` for a protocol that runs at every stage, such as a composition that only forwards the step to its children. A function never dispatches on the payload type: a union of some stages but not all is rejected, so write a `ProtocolGroup` with one function per stage instead. A union of every stage written out is `Step`. To configure several functions as one instance, return a `ProtocolGroup`; a function among them that returns `terminate` or calls `decide_final()` ends the instance's run, and those after it do not run and are not recorded. The factory must return fresh functions on each call; a shared function would make two configured instances indistinguishable in the log and the store. A function must let a cancellation exception propagate; one that swallows it can report after a sibling has already decided `terminate`.

    As with `@monitor`, a configured function called directly from another protocol's body during a run raises `RuntimeError`; call it through `run_protocols` or `run_children`.

    Args:
        factory: A function returning a protocol, or a `ProtocolGroup`.
        name: The registered name, in place of the factory's `__name__`.
        version: The protocol's version, recorded in its registry metadata; bump it when a change alters its decisions. Defaults to 0.
        portable: Whether the protocol can run outside an eval, checked when the factory is called as for `@monitor`. Children, passed in as arguments or configured inside the factory, are checked by their own factories, not as part of this one. Defaults to True; False opts out.

    Raises:
        TypeError: If `version` is not an integer, `portable` is not a bool, or a factory parameter is named `name`, `params`, `version` or `meta`, the keys of a configuration entry.
        ValueError: If `version` is negative, or the name is `human` (in any namespace), which is reserved for `human()`, whose decisions are recorded as a person's.
        PortabilityError: When the factory is called, if the protocol is portable and its code references what a portable protocol cannot use.
    """
    if factory is not None:
        return cast(
            Callable[P, Protocol | ProtocolGroup],
            _register("protocol", factory, Decision, None, 0, True),
        )

    def decorate(factory: Callable[P, Any]) -> Callable[P, Any]:
        return _register("protocol", factory, Decision, name, version, portable)

    return cast(_ProtocolDecorator, decorate)


def step_types(sentinel: Sentinel) -> frozenset[type[Any]]:
    """The step payload types a configured monitor or protocol accepts.

    Args:
        sentinel: An instance returned by a `@monitor` or `@protocol` factory.
    """
    found = getattr(sentinel, STEP_TYPES_ATTR, None)
    if found is None:
        if is_registry_object(sentinel):
            info = registry_info(sentinel)
            if info.type in ("monitor", "protocol"):
                raise TypeError(
                    f"{info.name!r} is the factory, not a configured instance; call it to configure one."
                )
            raise TypeError(
                f"{info.name!r} is a {info.type}, not a monitor or protocol."
            )
        raise TypeError(
            f"{getattr(sentinel, '__name__', sentinel)!r} has no step types recorded. Was its factory decorated with @monitor or @protocol?"
        )
    return frozenset(found)


def watched_stages(sentinel: Sentinel) -> frozenset[type[Any]]:
    """The step payload types a configured monitor or protocol, or any monitor or protocol given to its factory, watches.

    A composition that only forwards the step to its children, such as `concurrent`, `sequential` or `observe_only`, watches what its children watch, and `handle_escalation`, which only answers escalations from earlier links, watches nothing of its own. Any other function watches the stages it accepts, so a protocol annotated `Step` watches every stage.

    Args:
        sentinel: An instance returned by a `@monitor` or `@protocol` factory.
    """
    found = getattr(sentinel, WATCHED_ATTR, None)
    if found is None:
        return step_types(sentinel)
    return frozenset(found)


def forwards(function: F) -> F:
    setattr(function, _FORWARDS_ATTR, True)
    return function


def answers_escalations(function: F) -> F:
    setattr(function, _ANSWERS_ATTR, True)
    return function


def _given(values: Sequence[object] | Mapping[str, object]) -> Iterator[object]:
    for value in values.values() if isinstance(values, Mapping) else values:
        if hasattr(value, STEP_TYPES_ATTR):
            yield value
        elif isinstance(value, Mapping):
            yield from _given(cast(Mapping[str, object], value))
        elif isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
            yield from _given(cast(Sequence[object], value))


def _watched(
    instance: object, args: Sequence[object], kwargs: Mapping[str, object]
) -> frozenset[type[Any]]:
    functions: tuple[object, ...] = (
        instance.functions if isinstance(instance, Group) else (instance,)
    )
    given = [*_given(args), *_given(kwargs)]
    return frozenset[type[Any]]().union(
        *(_own_stages(function, bool(given)) for function in functions),
        *(watched_stages(cast(Sentinel, child)) for child in given),
    )


# the registered names of the `portable=False` monitors and protocols in the
# trees of `sentinels` (an instance, a group, or a sequence or mapping of them):
# each instance's own record, which its factory's wrapper made, and its members
def eval_only_names(sentinels: object) -> frozenset[str]:
    names: set[str] = set()
    for found in _given([sentinels]):
        # a group's functions may each be an instance some factory configured
        members = found.functions if isinstance(found, Group) else ()
        for held in (found, *members):
            names.update(getattr(held, EVAL_ONLY_ATTR, ()))
    return frozenset(names)


# the eval-only names of the instances built while a factory runs, which holds
# one a factory builds and runs without returning it
_BUILT: ContextVar[set[str] | None] = ContextVar("sentinel_built", default=None)


def _own_stages(function: object, has_children: bool) -> frozenset[type[Any]]:
    # a configured instance returned by another factory keeps what its tree watches
    inherited = getattr(function, WATCHED_ATTR, None)
    if inherited is not None:
        return frozenset(inherited)
    # a composition whose children were not found watches every stage it accepts
    if has_children and getattr(function, _FORWARDS_ATTR, False):
        return frozenset()
    if getattr(function, _ANSWERS_ATTR, False):
        return frozenset()
    return step_types(cast(Any, function))


# The name `human()` registers under. The decisions recorded under it are the
# ones hosts, replay and scout treat as a person's (`kept_human_decision`), so
# no other factory may take it, even under its own namespace, where a log would
# read it as the same protocol. Only `human()`'s own registration, through
# `human_protocol`, may use it: a factory's attributes can't tell `human()` from
# a wrapper, since `functools.wraps` copies its module and name.
_HUMAN = "human"


def _check_not_human(registered_name: str, reserved: bool) -> None:
    if reserved or registered_name.rsplit("/", 1)[-1].lower() != _HUMAN:
        return
    raise ValueError(
        f"{registered_name!r} can't be registered: the name '{_HUMAN}' is reserved for inspect_sentinel's human() protocol, whose decisions are recorded as a person's. Give it another name."
    )


def human_protocol(factory: F) -> F:
    """Register `human()`, the one factory that may take the reserved name `human`."""
    return cast(
        F, _register("protocol", factory, Decision, None, 0, True, reserved=True)
    )


def _register(
    kind: RegistryType,
    factory: Callable[P, object],
    report_type: type[Report],
    name: str | None,
    version: object,
    portable: object,
    reserved: bool = False,
) -> Callable[P, Any]:
    registered_name = registry_name(factory, name or factory.__name__)
    _check_not_human(registered_name, reserved)
    if not isinstance(version, int) or isinstance(version, bool):
        raise TypeError(
            f"{registered_name}: version must be an integer, not {version!r}."
        )
    if version < 0:
        raise ValueError(
            f"{registered_name}: version must be 0 or more, not {version}."
        )
    if not isinstance(portable, bool):
        raise TypeError(
            f"{registered_name}: portable must be True or False, not {portable!r}."
        )
    signature = inspect.signature(factory).parameters
    for param in signature.values():
        if param.name in ENTRY_FIELDS and param.kind not in (
            param.VAR_POSITIONAL,
            param.VAR_KEYWORD,
        ):
            raise TypeError(
                f"{registered_name} cannot have a parameter named {param.name!r}, since a configuration entry uses {', '.join(repr(f) for f in ENTRY_FIELDS)} as its own keys; rename it."
            )
    params = list(signature.keys())
    recorded_as: dict[str, Callable[[object], object]] = getattr(
        factory, _RECORDED_AS, {}
    )
    recorded_always: dict[str, Callable[[object], object]] = getattr(
        factory, _RECORDED_ALWAYS, {}
    )
    for name in [*recorded_as, *recorded_always]:
        if name not in signature:
            raise TypeError(
                f"{registered_name} records {name!r} through recorded_as() or recorded_always(), but has no parameter of that name."
            )
    if recorded_always and any(
        p.kind in (p.VAR_POSITIONAL, p.VAR_KEYWORD) for p in signature.values()
    ):
        raise TypeError(
            f"{registered_name} uses recorded_always(), which needs a factory without *args or **kwargs."
        )
    both = sorted(set(recorded_as) & set(recorded_always))
    if both:
        raise TypeError(
            f"{registered_name} records {', '.join(map(repr, both))} through both recorded_as() and recorded_always(); use one."
        )
    positional = [
        p.name
        for p in signature.values()
        if p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD)
    ]
    info = RegistryInfo(
        type=kind,
        name=registered_name,
        metadata={"params": params, VERSION: version, PORTABLE: portable},
    )
    # configuration finds a factory by name alone, so the name must be one kind
    other: RegistryType = "protocol" if kind == "monitor" else "monitor"
    if registry_has(other, registered_name):
        raise ValueError(
            f"{registered_name!r} is already registered as a {other}; a monitor and a protocol cannot share a name."
        )
    group_type = MonitorGroup if kind == "monitor" else ProtocolGroup

    @wraps(factory)
    def wrapper(*args: P.args, **kwargs: P.kwargs) -> object:
        if portable:
            check_portable(factory, kind, registered_name)
        # the configuration records only plain lists and dicts, so a container
        # of sentinels is handed on, and recorded, as one
        plain_args = tuple(_plain(arg) for arg in args)
        plain_kwargs = {key: _plain(value) for key, value in kwargs.items()}
        built: set[str] = set() if portable else {registered_name}
        building = _BUILT.set(built)
        try:
            returned = cast(Callable[..., object], factory)(*plain_args, **plain_kwargs)
        finally:
            _BUILT.reset(building)
        instance: object
        if isinstance(returned, Group):
            if not isinstance(returned, group_type):
                raise TypeError(
                    f"A {kind} factory must return a {group_type.__name__}, not a {type(returned).__name__}; {registered_name} did."
                )
            functions = tuple(
                _configure(function, kind, report_type)
                for function in returned.functions
            )
            instance = group_type(*functions)
            _carry_over(returned, instance, "_functions")
            accepted = frozenset[type[Any]]().union(
                *(step_types(function) for function in functions)
            )
        elif isinstance(returned, (list, tuple)):
            raise TypeError(
                f"{registered_name} returned a {type(cast(object, returned)).__name__}; to configure several functions as one {kind}, return {group_type.__name__}(...)."
            )
        else:
            instance = _configure(returned, kind, report_type)
            accepted = step_types(cast(Sentinel, instance))
        setattr(instance, STEP_TYPES_ATTR, accepted)
        setattr(instance, WATCHED_ATTR, _watched(instance, plain_args, plain_kwargs))
        given = dict(zip(positional, plain_args, strict=False)) | plain_kwargs
        setattr(
            instance,
            CHILDREN_ATTR,
            {
                name: value
                for name, value in given.items()
                if next(_given([value]), None) is not None
            },
        )
        # an instance another factory configured keeps its own, carried over
        eval_only = eval_only_names([instance, plain_args, plain_kwargs]) | built
        setattr(instance, EVAL_ONLY_ATTR, eval_only)
        outer = _BUILT.get()
        if outer is not None:
            outer.update(eval_only)
        if recorded_as:
            # what the configuration records for the params the factory opted
            # in with `recorded_as()`; every other param as given
            recorded_args = (
                tuple(
                    recorded_as[name](arg) if name in recorded_as else arg
                    for name, arg in zip(positional, plain_args, strict=False)
                )
                + plain_args[len(positional) :]
            )
            recorded_kwargs = {
                key: recorded_as[key](value) if key in recorded_as else value
                for key, value in plain_kwargs.items()
            }
        else:
            recorded_args, recorded_kwargs = plain_args, plain_kwargs
        if recorded_always:
            # the params the factory opted in with `recorded_always()` are
            # recorded through their converter whether given or not, the
            # default included
            bound = inspect.signature(factory).bind_partial(
                *recorded_args, **recorded_kwargs
            )
            recorded_args = ()
            recorded_kwargs = dict(bound.arguments)
            for name, convert in recorded_always.items():
                recorded_kwargs[name] = convert(
                    recorded_kwargs.get(name, signature[name].default)
                )
        registry_tag(
            factory,
            instance,
            info.model_copy(deep=True),
            *recorded_args,
            **recorded_kwargs,
        )
        # set even when empty: an instance another factory configured carries
        # over its own, which name that factory's params
        setattr(
            instance,
            ORIGINS_ATTR,
            _origins(
                recorded_as,
                dict(zip(positional, plain_args, strict=False)) | plain_kwargs,
                dict(zip(positional, recorded_args, strict=False)) | recorded_kwargs,
            ),
        )
        return instance

    registry_add(wrapper, info)
    return wrapper


_RECORDED_AS = "__inspect_sentinel_recorded_as__"

_RECORDED_ALWAYS = "__inspect_sentinel_recorded_always__"


def recorded_always(**converters: Callable[[object], object]) -> Callable[[F], F]:
    # As recorded_as(), but the named params are recorded whether the caller
    # gave them or not, the default converted too: for a param whose default
    # stands for something that can change between versions, so that a
    # configuration rebuilds what ran rather than today's default.
    # policy_monitor(policy=) records the expanded policy this way.
    def decorate(factory: F) -> F:
        setattr(factory, _RECORDED_ALWAYS, converters)
        return factory

    return decorate


def recorded_as(**converters: Callable[[object], object]) -> Callable[[F], F]:
    # A factory's opt-in to record the named params through a converter, for
    # a param whose argument the registry cannot record so that a
    # configuration rebuilds it: human(channel=) records a function by the
    # name it finds it by again. Applied below `@monitor` or `@protocol`.
    def decorate(factory: F) -> F:
        setattr(factory, _RECORDED_AS, converters)
        return factory

    return decorate


# where a configured instance holds, in memory only, the file each of its
# source references names, resolved where it was made: by the path to the
# reference in its configuration's `model_dump()`, its nested instances' too
ORIGINS_ATTR = "__inspect_sentinel_origins__"

Origins: TypeAlias = dict[tuple[str | int, ...], Path]


def _origins(
    recorded_as: Mapping[str, Callable[[object], object]],
    given: Mapping[str, object],
    recorded: Mapping[str, object],
) -> Origins:
    found: Origins = {}
    for name, value in given.items():
        if is_source_reference(recorded_as.get(name)):
            origin = reference_origin(recorded.get(name))
            if origin is not None:
                found[("params", name)] = origin
            continue
        # where the configuration records nested instances: a list or mapping
        # under the param's name, a lone one in `params`, as a registry dict
        children: list[tuple[tuple[str | int, ...], object]] = []
        if _configured(value):
            children = [(("params", name), value)]
        elif isinstance(value, (list, tuple)) and value:
            # a tuple is recorded as a list
            items = list(cast(Sequence[object], value))
            if all(map(_configured, items)):
                children = [((name, i), item) for i, item in enumerate(items)]
        elif isinstance(value, dict) and value:
            entries = cast(dict[str, object], value)
            if all(map(_configured, entries.values())):
                children = [((name, key), item) for key, item in entries.items()]
        for prefix, child in children:
            for path, origin in instance_origins(child).items():
                if prefix == ("params", name):
                    # a lone child is a registry dict, where its own entries
                    # are under `params`
                    path = _in_registry_dict(path)
                found[prefix + path] = origin
    return found


def _in_registry_dict(path: tuple[str | int, ...]) -> tuple[str | int, ...]:
    # an origin's path in entry form (`children`, 0, ...) as the path in a
    # registry dict (`params`, `children`, 0, ...), at each level of nesting
    if not path or path[0] == "params":
        return path
    return ("params", *path[:2], *_in_registry_dict(path[2:]))


def instance_origins(instance: object) -> Origins:
    return cast(Origins, getattr(instance, ORIGINS_ATTR, {}))


def _plain(value: object) -> object:
    # a mapping or sequence of configured monitors and protocols that the
    # registry cannot record, one that is not a dict (OrderedDict included), a
    # list or a tuple, such as a UserList or a UserDict, as the dict or list that
    # keeps its names and order; any other argument as given
    container: object = value
    if isinstance(container, (dict, list, tuple, str, bytes)):
        return value
    if isinstance(container, Mapping):
        mapping = dict(cast(Mapping[object, object], container))
        if mapping and all(map(_configured, mapping.values())):
            return mapping
    elif isinstance(container, Sequence):
        items = list(cast(Sequence[object], container))
        if items and all(map(_configured, items)):
            return items
    return value


def _configured(value: object) -> bool:
    return hasattr(value, STEP_TYPES_ATTR)


def _configure(function: object, kind: RegistryType, report_type: type[Report]) -> Any:
    # a factory may return another factory's configured instance; a guard
    # around a guard would reject the runner's call to the inner one
    configured = function
    function = getattr(configured, _GUARDED_ATTR, configured)
    accepted = _validate_signature(
        cast(Callable[..., Any], function), kind, report_type
    )
    guarded = _guard(cast(SentinelFunction, function))
    if configured is not function:
        _carry_over(configured, guarded, "__wrapped__", _GUARDED_ATTR)
    setattr(guarded, STEP_TYPES_ATTR, accepted)
    return guarded


def _carry_over(configured: object, fresh: object, *own: str) -> None:
    for key, value in vars(configured).items():
        if key not in _REPLACED and key not in own:
            setattr(fresh, key, value)


def _guard(function: SentinelFunction) -> SentinelFunction:
    @wraps(function)
    async def guarded(*args: object) -> Report | None:
        current = _invoking.get()
        if current is _OUTSIDE:
            return await function(*args)
        if current is not guarded:
            raise RuntimeError(
                f"{function.__name__} was called directly during a sentinel run; call children through run_monitors/run_protocols/run_children."
            )
        token = _invoking.set(None)
        try:
            return await function(*args)
        finally:
            _invoking.reset(token)

    setattr(guarded, _GUARDED_ATTR, function)
    return guarded


def check_stages(
    kind: RegistryType,
    name: str,
    declared: frozenset[type[Any]],
    stages: frozenset[type[Any]],
) -> None:
    # a union of every stage is `Step` by value, so it cannot be told apart from
    # `Step` written out; only a proper subset with several members is partial
    if len(declared) == 1:
        return
    annotated = " | ".join(sorted(stage.__name__ for stage in declared))
    if kind == "monitor":
        raise TypeError(
            f"A monitor watches one stage; {name} annotates step as {annotated}. Return a MonitorGroup with one function per stage."
        )
    if declared != stages:
        raise TypeError(
            f"A protocol function handles one stage, or every stage; {name} annotates step as {annotated}, which covers some stages but not all. Return a ProtocolGroup with one function per stage, or annotate step as `Step` if the protocol is stage-agnostic."
        )


def _validate_signature(
    instance: Callable[..., Any],
    kind: RegistryType,
    report_type: type[Report],
) -> frozenset[type[Any]]:
    name = getattr(instance, "__name__", repr(instance))
    if not inspect.isfunction(instance) or not inspect.iscoroutinefunction(instance):
        raise TypeError(
            f"A {kind} must be a plain async function, not a method, partial or class; {name} is not."
        )
    signature = inspect.signature(instance)
    parameters = list(signature.parameters)
    expected = _PARAMETERS[kind]
    if len(parameters) != len(expected):
        raise TypeError(
            f"A {kind} takes exactly ({', '.join(expected)}); {name} takes {parameters}."
        )
    if any(
        p.kind not in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD)
        for p in signature.parameters.values()
    ):
        raise TypeError(
            f"A {kind} takes ({', '.join(expected)}) as positional parameters; {name} does not."
        )
    try:
        hints = get_type_hints(instance)
    except NameError as ex:
        raise TypeError(
            f"{name}: could not resolve the annotation `{ex.name}`. Import it at module level and at runtime, not under TYPE_CHECKING or inside the factory."
        ) from ex
    except TypeError as ex:
        raise TypeError(
            f"A {kind} must be a plain async function; {name} could not be introspected."
        ) from ex
    step_hint = hints.get(parameters[1])
    if step_hint is None:
        raise TypeError(
            f"The step parameter of {kind} {name} must be annotated with a stage payload."
        )
    members = set(get_args(step_hint) or (step_hint,))
    if not members or not members <= _STEP_TYPES:
        raise TypeError(
            f"The step parameter of {kind} {name} is annotated {step_hint!r}, which is not a stage payload."
        )
    check_stages(kind, name, frozenset(members), _STEP_TYPES)
    returned = hints.get("return")
    if returned is None:
        raise TypeError(
            f"A {kind} must annotate its return as {report_type.__name__}, or {report_type.__name__} | None if it can abstain; {name} has no return annotation."
        )
    return_members = set(get_args(returned) or (returned,))
    if report_type not in return_members or not return_members <= {
        report_type,
        type(None),
    }:
        raise TypeError(
            f"A {kind} must be annotated to return {report_type.__name__}, or {report_type.__name__} | None if it can abstain; {name} returns {returned!r}."
        )
    return frozenset(members)
