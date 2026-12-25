"""Run the registered 0.13.3 jobs (docs/separable_fix3_preregistration.md).

    python examples/separable_fix3_queue.py survival --workers 3 \
        --output-dir docs/separable_fix3_runs/survival
    python examples/separable_fix3_queue.py rerun --workers 1 \
        --output-dir docs/separable_fix3_runs/rerun0132

* ``survival``: the six long runs of ``separable_fix3_survival.py`` (one
  directory per seed); a directory that holds ``run.json`` is skipped. A run
  that dies leaves its checkpoint and ``batches.jsonl``; it is not resumed
  (resume would be a post hoc rerun) and is recorded as a failure.
* ``rerun``: the 0.13.2 compute-matched benchmark (78 data sets) for the
  arms ``base``, ``child131`` and ``full`` with ``separable_fix2_arms.py``,
  unchanged; ``base`` sets the budget of the others, as registered in 0.13.2.

Each job's exit code and the peak RSS of its process (measured here, from
the parent) are appended to ``queue.jsonl`` in the output directory.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

SURVIVAL = [(3301, "exp"), (3302, "exp"), (3303, "exp,powC"), (3304, "exp,powC"),
            (3305, "exp,powC,log"), (3306, "exp,powC,log")]
HOURS = 9.0
ITERS = 2500
RERUN_ARMS = ("base", "child131", "full")
LOCK = threading.Lock()


def _call(cmd, log_path, env=None):
    started = time.time()
    with open(log_path, "w") as log:
        proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=env)
        _, status, usage = os.wait4(proc.pid, 0)
        proc.returncode = status
    peak = usage.ru_maxrss / 2 ** 20 if sys.platform == "darwin" else usage.ru_maxrss / 2 ** 10
    code = os.waitstatus_to_exitcode(status)
    return code, peak, time.time() - started


def _record(out_dir, item):
    with LOCK, open(out_dir / "queue.jsonl", "a") as handle:
        handle.write(json.dumps(item) + "\n")


def survival(job, out_dir):
    seed, unary = job
    run_dir = out_dir / f"seed_{seed}"
    if (run_dir / "run.json").exists():
        return job, "skipped"
    run_dir.mkdir(parents=True, exist_ok=True)
    cmd = [sys.executable, str(HERE / "separable_fix3_survival.py"), "--seed", str(seed), "--unary", unary,
           "--out", str(run_dir), "--iters", str(ITERS), "--hours", str(HOURS),
           "--checkpoint-minutes", "10", "--max-memory-mb", "3500"]
    code, peak, seconds = _call(cmd, run_dir / "stdout.log")
    _record(out_dir, dict(job="survival", seed=seed, unary=unary, exit_code=code, peak_rss_mb=peak,
                          seconds=seconds))
    return job, code


def rerun(job, out_dir):
    from separable_fix2_queue import COMPUTE  # noqa: F401 - the registered 0.13.2 list

    suite, seed = job
    path = out_dir / f"{suite}_{seed}.jsonl"
    if path.exists() and sum(1 for _ in path.open()) >= 2:
        return job, "skipped"
    cmd = [sys.executable, str(HERE / "separable_fix2_arms.py"), "--suites", suite, "--seeds", str(seed),
           "--budget", "compute", "--output", str(path), "--arms", *RERUN_ARMS]
    code, peak, seconds = _call(cmd, out_dir / f"{suite}_{seed}.log")
    _record(out_dir, dict(job="rerun", suite=suite, seed=seed, exit_code=code, peak_rss_mb=peak,
                          seconds=seconds))
    return job, code


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("which", choices=("survival", "rerun"))
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.which == "survival":
        jobs, fn = SURVIVAL, survival
    else:
        from separable_fix2_queue import COMPUTE

        jobs, fn = COMPUTE, rerun
    with ThreadPoolExecutor(args.workers) as pool:
        for job, status in pool.map(lambda j: fn(j, out_dir), jobs):
            print(job, status, flush=True)


if __name__ == "__main__":
    main()
