"""Queue of the 0.13.4 registered runs (one process per run, one core each).

    python examples/separable_fix4_queue.py --out docs/separable_fix4_runs [--workers 3] [--batches 30]

Runs every (data set, arm) of the registration that has no result file yet,
``--workers`` at a time, the planted suite first and in seed order. Each run's
stdout and stderr go to ``OUT/logs``.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
H_SEEDS = tuple(range(4401, 4411))
D_SEEDS = (1201, 1202, 1203)
ARMS = ("full133", "s1", "s12", "s124", "s124_frozen", "s124_oracle", "s124_edge")
CONTROL_ARMS = ("full133", "s12", "s124")


def jobs():
    for seed in H_SEEDS:
        for arm in ARMS:
            yield "h", seed, arm
    for seed in D_SEEDS:
        for arm in CONTROL_ARMS:
            yield "d", seed, arm


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--batches", type=int, default=30)
    args = parser.parse_args()
    out = Path(args.out)
    (out / "logs").mkdir(parents=True, exist_ok=True)
    pending = [j for j in jobs() if not (out / f"{j[0]}-{j[1]}-{j[2]}.json").exists()]
    running = []
    env = dict(os.environ, PYTHONPATH=str(HERE.parent / "src"))
    while pending or running:
        while pending and len(running) < args.workers:
            suite, seed, arm = pending.pop(0)
            log = open(out / "logs" / f"{suite}-{seed}-{arm}.log", "w")
            proc = subprocess.Popen(
                [sys.executable, str(HERE / "separable_fix4_bench.py"), "--suite", suite, "--seed", str(seed),
                 "--arm", arm, "--out", str(out), "--batches", str(args.batches)],
                stdout=log, stderr=subprocess.STDOUT, env=env)
            running.append((proc, log, (suite, seed, arm), time.time()))
            print("start", suite, seed, arm, flush=True)
        time.sleep(5)
        for item in list(running):
            proc, log, job, started = item
            if proc.poll() is not None:
                log.close()
                running.remove(item)
                print("done", *job, "exit", proc.returncode, f"{time.time() - started:.0f}s", flush=True)


if __name__ == "__main__":
    main()
