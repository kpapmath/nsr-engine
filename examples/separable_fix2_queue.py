"""Run the registered 0.13.2 data sets on a few worker processes, heavy first.

    python examples/separable_fix2_queue.py --budget compute --workers 4 \
        --output-dir docs/separable_fix2_runs/compute

Each (suite, seed) runs as its own ``separable_fix2_arms.py`` process and
writes its own JSON lines file ``<suite>_<seed>.jsonl``; a file that already
holds a result is skipped (restarts resume). The seeds are those of
``docs/separable_fix2_preregistration.md``.
"""

import argparse
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
COMPUTE = ([("h", s) for s in range(1401, 1425)] + [("g", s) for s in range(1301, 1307)]
           + [(suite, s) for s in range(1201, 1209) for suite in ("a", "b", "c1", "c2", "d", "e")])
WALL = [("h", s) for s in (1401, 1402, 1404, 1405)] + [("g", s) for s in (1301, 1302)]
WALL_ARMS = ("base", "child131", "full")


def run(job, budget, out_dir, arms):
    suite, seed = job
    path = out_dir / f"{suite}_{seed}.jsonl"
    if path.exists() and sum(1 for _ in path.open()) >= 2:
        return job, "skipped"
    log = out_dir / f"{suite}_{seed}.log"
    cmd = [sys.executable, str(HERE / "separable_fix2_arms.py"), "--suites", suite, "--seeds", str(seed),
           "--budget", budget, "--output", str(path)] + (["--arms", *arms] if arms else [])
    with log.open("w") as handle:
        code = subprocess.call(cmd, stdout=handle, stderr=subprocess.STDOUT)
    return job, code


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--budget", choices=("compute", "wall"), required=True)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    jobs, arms = (COMPUTE, None) if args.budget == "compute" else (WALL, WALL_ARMS)
    with ThreadPoolExecutor(args.workers) as pool:
        for job, status in pool.map(lambda j: run(j, args.budget, out_dir, arms), jobs):
            print(job, status, flush=True)


if __name__ == "__main__":
    main()
