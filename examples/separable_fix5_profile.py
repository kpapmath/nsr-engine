"""0.13.5 Stage 2 profile: the timer table of the brief's configuration.

    python examples/separable_fix5_profile.py --out FILE.json [--batches 20] [--seed 1101]
        [--arm s12|s5] [--ops exp,powC,log]

The 0.13.4 ``s12`` arm (the 0.13.3 ``full`` arm with ``throughput`` and
``exportable``, ``budget_mode="work"``) on suite h (19 x 24 x 23 grid, 64%
observed, planted within 100 nodes), ``max_nodes=100``, 80 tokens, 35 free
constants, batch 24, with the brief's operators (default ``exp, powC, log``).
``--arm s5`` adds the 0.13.5 Stage 2 options. Reports the per-stage timer
table, CPU seconds per batch, the fast node-count fallback rate and the
fallback reasons (``fast_nodes.fast_reason``, diagnostics only), and invalid
starts per unique structure.

Pilot and development data only: never part of a registered analysis.
"""

from __future__ import annotations

import os

for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_name, "1")
import sys as _sys  # noqa: E402

if "--arm" in _sys.argv and _sys.argv[_sys.argv.index("--arm") + 1] not in ("s12", "r1"):
    os.environ.setdefault("SYMPY_CACHE_SIZE", "20000")     # as the Stage 2 benchmark arms

import argparse  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from collections import Counter  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))

from nsr_engine import NSREngine, fast_nodes, node_cost, run_state  # noqa: E402
from separable_arms import settings, split  # noqa: E402
from separable_fix2_generators import make_h  # noqa: E402

import separable_fix5_bench as bench  # noqa: E402


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True)
    parser.add_argument("--batches", type=int, default=20)
    parser.add_argument("--seed", type=int, default=1101)
    parser.add_argument("--arm", default="s12")
    parser.add_argument("--ops", default="exp,powC,log")
    parser.add_argument("--rows", type=int, default=None, help="subsample the training rows")
    args = parser.parse_args()
    torch.set_num_threads(1)
    data = make_h(args.seed, cap=100, levels=[19, 24, 23], coverage=0.64)
    train = split(len(data["y"]), args.seed)[0]
    if args.rows:
        train = train[:args.rows]
    X = pd.DataFrame(data["X"][train], columns=["x0", "x1", "x2"])
    y = data["y"][train]
    reasons = Counter()
    original = node_cost._sympy_nodes

    def counted(tokens, features, pow_domain, time_limit):
        reasons[fast_nodes.fast_reason(tokens, features, pow_domain) or "none"] += 1
        return original(tokens, features, pow_domain, time_limit)

    node_cost._sympy_nodes = counted
    options = settings(False) | dict(n_iters=args.batches, batch_size=24, const_fit_rows=200,
                                     unique_budget=None, max_attempts=None, random_state=args.seed,
                                     unary_ops=args.ops.split(","))
    config = bench.arm_config(args.arm, data["description"])
    model = NSREngine(**options, neural_config=config)
    t0, c0 = time.perf_counter(), time.process_time()
    model.fit(X, y)
    wall, cpu = time.perf_counter() - t0, time.process_time() - c0
    stats = model.discovery_stats_
    fast = dict(node_cost.FAST_STATS)
    counted_total = fast.get("fast", 0) + fast.get("sympy", 0)
    out = dict(
        arm=args.arm, seed=args.seed, ops=args.ops, batches=len(stats["history"]), rows=len(y),
        wall=wall, cpu=cpu, cpu_per_batch=cpu / max(1, len(stats["history"])),
        timers=stats["timers"]["table"], paths=stats["timers"]["paths"],
        fast_stats=fast, fallback_rate=fast.get("sympy", 0) / counted_total if counted_total else None,
        fallback_reasons=dict(reasons.most_common()),
        node_times=dict(node_cost.TIMES),
        invalid_starts_per_unique=stats["refused"]["invalid_starts_per_unique"],
        start_families=stats.get("start_families"), unique=stats["unique"], attempts=stats["attempts"],
        export_cache=stats.get("export_cache"), child_lp=stats.get("child_lp"),
        polish=stats.get("polish"), peak_rss_mb=run_state.peak_rss_mb(),
        best=min((p.score for p in model.pareto_front_.points), default=None)
        if getattr(model, "pareto_front_", None) is not None else None,
        cpu_seconds=[h["cpu_seconds"] for h in stats["history"]],
    )
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(run_state._plain(out), indent=1, default=str))
    table = out["timers"]
    total = table.get("wall") or sum(v for k, v in table.items() if k != "wall")
    rows = [(k, f"{v:9.1f} s {100 * v / total:5.1f}%") for k, v in table.items() if k != "wall"]
    print(json.dumps(dict(cpu_per_batch=out["cpu_per_batch"], fallback_rate=out["fallback_rate"],
                          invalid=out["invalid_starts_per_unique"], unique=out["unique"]), default=str))
    for k, v in rows[:14]:
        print(f"{k:22s} {v}")
    print(dict(reasons.most_common(12)))


if __name__ == "__main__":
    np.seterr(all="ignore")
    main()
