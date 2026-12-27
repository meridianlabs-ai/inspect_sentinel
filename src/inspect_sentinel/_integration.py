"""The contract inspect_ai depends on; it changes in step with inspect_ai.

Everything here is re-exported from the module that defines it. inspect_ai imports from this module only, so refactors inside the package have one file to keep stable.

The host implements `HostNative`, passes it with its `Recorder` and the sample store in a `HostContext`, which builds the top layer's `Context` with a `Host` around it, and invokes the resolved root through `run_sentinel`, which records the root's decision at the empty path like any layer's; a final decision is recorded there, when it takes effect, and returned as the step's outcome, so the host neither catches `Final` nor checks a decision's shape. A host whose recorder is also a `TimedRecorder` is passed, with each record, when the function it is about ran and the calls it made through `Host.fetch` (`FunctionTimes`, `Fetched`); one that is also an `AbstainedRecorder` is told of a function that returned None after making such calls, so that they are recorded with it; and a host that binds `watching_channels` around a step is told of each question `human()` asks through a channel.
"""

from ._config import config_relative_to, sentinel_config, sentinel_from_config
from ._context import validate_instance_name
from ._decorators import step_types, watched_stages
from ._endpoints import Endpoints, HostEndpoints, read_endpoints
from ._host import (
    AbstainedRecorder,
    HostContext,
    HostNative,
    Recorder,
    TimedRecorder,
    watching_channels,
)
from ._human_decisions import kept_human_decision, supersedes
from ._resolve import resolve_sentinel
from ._runner import run_sentinel
from ._times import Fetched, FunctionTimes
from ._types import Sentinels

# the name inspect_ai records the eval log's configuration through, until it
# takes `inspect_sentinel.config.sentinel_config()`
config_from_sentinel = sentinel_config

__all__ = [
    "AbstainedRecorder",
    "Endpoints",
    "HostEndpoints",
    "read_endpoints",
    "Fetched",
    "FunctionTimes",
    "Recorder",
    "HostContext",
    "HostNative",
    "config_from_sentinel",
    "config_relative_to",
    "kept_human_decision",
    "Sentinels",
    "sentinel_from_config",
    "validate_instance_name",
    "resolve_sentinel",
    "run_sentinel",
    "step_types",
    "TimedRecorder",
    "watching_channels",
    "supersedes",
    "watched_stages",
]
