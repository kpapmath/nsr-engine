"""The per-fit thread budget, shared by every runner.

``job_scheduler.worker_init`` sets ``NSR_BENCH_THREADS`` (and the BLAS
variables) in each child before any numeric library is imported.  Runners read
it here so each library's own thread knob agrees with the BLAS budget instead of
fighting it: with several workers each fit gets one thread, and when fits run
one at a time the single fit gets every core.
"""

from __future__ import annotations

import os


def budget() -> int:
    """Threads this fit may use. 1 unless the driver widened it."""
    try:
        return max(1, int(os.environ.get("NSR_BENCH_THREADS", "1")))
    except ValueError:
        return 1
