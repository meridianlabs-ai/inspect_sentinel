"""Measure what sentinels did, over as many eval logs as you read.

`sentinel_steps()` makes a table of the steps sentinels saw from Inspect's data frames, with a row for each step at each stage, and `summarize_sentinel()` sums it up: coverage, what was rejected, changed, ended or asked of a person, and how long monitors and people took. They read the same fields for a sentinel inside Inspect and for a sidecar. The frames come from `events_df()` and `samples_df()` in `inspect_ai.analysis`, or, for a sidecar's record log, from `read_record_log()`, which covers an agent with no eval too.
"""

from ._record_log import RecordLogFrames, read_record_log
from ._steps import sentinel_steps
from ._summary import SentinelSummary, summarize_sentinel

__all__ = [
    "RecordLogFrames",
    "SentinelSummary",
    "read_record_log",
    "sentinel_steps",
    "summarize_sentinel",
]
