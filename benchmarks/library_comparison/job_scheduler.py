"""Process-per-job scheduler with a hard wall-clock kill.

Extracted from ``run_nsr_beats_random.py:294-326``.  Each job runs in its own
spawned process so the parent can terminate a hung fit outright -- the failure
mode that froze whole grids under ``ProcessPoolExecutor``, which cannot cancel a
running future (see the ``distractor-grammar-slow-scoring`` note and
``referee_response_plan.md:198``).  A killed job still emits a well-formed row
with ``status="timeout"``, so the CSV stays rectangular and the sweep remains
resumable.

The three existing drivers keep their own copies; this one is for new code.
"""

from __future__ import annotations

import multiprocessing as mp
import os
import time
from typing import Callable


def worker_init(threads: int = 1) -> None:
    """Set this process's thread budget.

    ``threads * workers`` should equal the core count.  With several workers the
    budget is 1 apiece, so N independent fits do not oversubscribe the box; when
    fits run one at a time, the single fit is given every core instead.

    Must run before NumPy/torch are imported -- the BLAS backends read these
    variables at import time -- which is why it is the first thing ``_entry``
    does, ahead of any work.
    """
    n = str(max(1, int(threads)))
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        os.environ[var] = n
    # Read back by the runners so each library's own thread knob agrees with the
    # BLAS budget rather than fighting it.
    os.environ["NSR_BENCH_THREADS"] = n
    try:
        import torch
        torch.set_num_threads(max(1, int(threads)))
    except Exception:
        pass


def _entry(q, job, run_one: Callable, threads: int) -> None:
    worker_init(threads)
    try:
        rec = run_one(job)
    except Exception:
        rec = None      # parent substitutes an error row
    q.put(rec)


def run_jobs(
    jobs: list,
    run_one: Callable,
    *,
    workers: int,
    timeout: float,
    on_result: Callable,
    make_failure_row: Callable,
    poll: float = 0.5,
    threads_per_worker: int = 1,
) -> None:
    """Run ``jobs`` at most ``workers`` at a time, emitting a row for every one.

    ``threads_per_worker`` is the per-fit thread budget; set it so
    ``workers * threads_per_worker`` matches the core count.

    ``run_one(job) -> dict`` executes in a child process.  ``on_result(row)`` is
    called in the parent for each finished job, in completion order.
    ``make_failure_row(job, status, detail) -> dict`` builds the row for a job
    that was killed or died without posting a result.
    """
    ctx = mp.get_context("spawn")
    queue = list(jobs)
    inflight: dict = {}

    while queue or inflight:
        while queue and len(inflight) < workers:
            job = queue.pop(0)
            q = ctx.Queue()
            proc = ctx.Process(target=_entry,
                               args=(q, job, run_one, threads_per_worker),
                               daemon=True)
            proc.start()
            inflight[proc] = [time.time() + timeout, job, q]

        time.sleep(poll)

        for proc in list(inflight):
            deadline, job, q = inflight[proc]
            if proc.is_alive() and time.time() > deadline:
                proc.terminate()
                proc.join(3)
                if proc.is_alive():
                    proc.kill()
                    proc.join()
                del inflight[proc]
                on_result(make_failure_row(
                    job, "timeout", f"exceeded {timeout:.0f}s wall clock"))
            elif not proc.is_alive():
                proc.join()
                try:
                    rec = q.get(timeout=10)
                except Exception:
                    rec = None
                del inflight[proc]
                if rec is None:
                    rec = make_failure_row(
                        job, "error", "worker exited without a result")
                on_result(rec)
