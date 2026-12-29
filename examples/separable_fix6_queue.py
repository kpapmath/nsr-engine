"""Queue of the 0.13.6 registered runs (one process per run, one core each).

    python examples/separable_fix6_queue.py --out docs/separable_fix6_runs [--workers 3]

Runs every (suite, seed, arm) of the registration that has no result file
yet, ``--workers`` at a time, in the order below. Each run's output goes to
``OUT/logs``.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
H_SEEDS = tuple(range(6101, 6111))
T_SEEDS = tuple(range(6121, 6131))
D_SEEDS = (6141, 6142, 6143)
P_SEEDS = (6161, 6162, 6163)
R_SEEDS = (6101, 6102, 6103)          # determinism control a1r
H_ARMS = ("a1", "a2", "a3", "a4", "a5")
T_ARMS = ("a5", "a7", "a8", "a9_60", "a9_100")
D_ARMS = ("a1", "a3", "a5")
P_ARMS = ("a1", "a2")
BATCHES = 30


def suite_of(seed):
    return "h60" if seed <= 6105 else "h100"


def jobs():
    for seed in H_SEEDS:
        for arm in H_ARMS:
            yield suite_of(seed), seed, arm
    for seed in R_SEEDS:
        yield suite_of(seed), seed, "a1r"
    for seed in T_SEEDS:
        for arm in T_ARMS:
            yield "t", seed, arm
    for seed in D_SEEDS:
        for arm in D_ARMS:
            yield "d", seed, arm
    for seed in P_SEEDS:
        for arm in P_ARMS:
            yield "p", seed, arm


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True)
    parser.add_argument("--workers", type=int, default=3)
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
                [sys.executable, str(HERE / "separable_fix6_bench.py"), "--suite", suite, "--seed", str(seed),
                 "--arm", arm, "--out", str(out), "--batches", str(BATCHES)],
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
