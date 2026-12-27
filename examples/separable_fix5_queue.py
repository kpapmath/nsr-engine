"""Queue of the 0.13.5 registered runs (one process per run, one core each).

    python examples/separable_fix5_queue.py --out docs/separable_fix5_runs [--workers 3] [--conditional]

Runs every (suite, seed, arm) of the registration that has no result file
yet, ``--workers`` at a time, in the order below. ``--conditional`` adds the
Stage 6 arm ``r123_seq3`` (run only if the registered rounding rule fires).
Each run's output goes to ``OUT/logs``.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
H_SEEDS = tuple(range(5501, 5511))
C_SEEDS = tuple(range(5521, 5531))
P_SEEDS = (5541, 5542, 5543)
D_SEEDS = (1201, 1202, 1203)
H_ARMS = ("s12", "r1", "r123", "r1234", "r1234_frozen", "r123_round3", "r123_edge")
C_ARMS = ("s12", "r1")
P_ARMS = ("s12", "r123")
D_ARMS = ("s12", "r123", "r1234")
BATCHES = dict(h=30, d=30, c=60, p=40)


def jobs(conditional=False):
    for seed in P_SEEDS:
        for arm in P_ARMS:
            yield "p", seed, arm
    for seed in H_SEEDS:
        for arm in H_ARMS:
            yield "h", seed, arm
    for seed in C_SEEDS:
        for arm in C_ARMS:
            yield "c", seed, arm
    for seed in D_SEEDS:
        for arm in D_ARMS:
            yield "d", seed, arm
    if conditional:
        for seed in H_SEEDS:
            yield "h", seed, "r123_seq3"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--conditional", action="store_true")
    args = parser.parse_args()
    out = Path(args.out)
    (out / "logs").mkdir(parents=True, exist_ok=True)
    pending = [j for j in jobs(args.conditional) if not (out / f"{j[0]}-{j[1]}-{j[2]}.json").exists()]
    running = []
    env = dict(os.environ, PYTHONPATH=str(HERE.parent / "src"))
    while pending or running:
        while pending and len(running) < args.workers:
            suite, seed, arm = pending.pop(0)
            log = open(out / "logs" / f"{suite}-{seed}-{arm}.log", "w")
            proc = subprocess.Popen(
                [sys.executable, str(HERE / "separable_fix5_bench.py"), "--suite", suite, "--seed", str(seed),
                 "--arm", arm, "--out", str(out), "--batches", str(BATCHES[suite])],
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
