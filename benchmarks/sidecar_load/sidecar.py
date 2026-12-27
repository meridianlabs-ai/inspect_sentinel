"""`python -m benchmarks.sidecar_load.sidecar`: the sidecar, with the load test's monitor registered. It takes the sidecar's own options."""

from __future__ import annotations

from inspect_sentinel.sidecar.__main__ import main

from . import monitors as monitors

if __name__ == "__main__":
    main()
