"""0.13.6 development profile on the real-sized fixture (Stage 1).

    python examples/separable_fix6_profile.py --out FILE.json [--batches 20] [--seed 1101]
        [--grid 6k|14k] [--ops exp,powC] [--variant r135] [--set '{"throughput": {...}}']

Runs the brief's configuration (``separable_fix6_fixture.config``) on the
fixture and reports the per-stage timer table (share of wall time), wall and
CPU seconds per batch, child-search LP calls per fit and seconds per call,
the fast node-count fallback reasons, projected against exported nodes,
invalid starts and ``serialization_range`` refusals per unique structure.

Development data only: never part of a registered analysis.
"""

from __future__ import annotations

import os

for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_name, "1")
os.environ.setdefault("SYMPY_CACHE_SIZE", "20000")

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
from separable_arms import split  # noqa: E402

import separable_fix6_fixture as fixture  # noqa: E402


def summary(model, front, wall, cpu, reasons=None) -> dict:
    stats = model.discovery_stats_
    hist = stats["history"]
    fast = dict(node_cost.FAST_STATS)
    counted = fast.get("fast", 0) + fast.get("sympy", 0)
    table = stats["timers"]["table"]
    total = table.get("wall") or 1.0
    polish = (stats.get("polish") or {}).get("seconds", 0.0)
    unique = max(1, stats["unique"])
    refusals = stats.get("export_refusals") or {}
    child = stats.get("child_lp") or {}
    nodes = stats.get("nodes") or {}
    cpu_hist = [h["cpu_seconds"] for h in hist]
    return dict(
        batches=len(hist), unique=stats["unique"], attempts=stats["attempts"], wall=wall, cpu=cpu,
        wall_per_batch_excl_polish=(wall - polish) / max(1, len(hist)),
        cpu_per_batch=(cpu_hist[-1] / len(hist)) if hist else None,
        polish_seconds=polish,
        timers=table, shares={k: round(100 * v / total, 1) for k, v in table.items() if k != "wall"},
        child_lp=child,
        child_lp_per_fit=child.get("child_lp_calls", 0) / max(1, child.get("child_lp_fits", 0)),
        child_seconds_per_lp=child.get("child_lp_seconds", 0) / max(1, child.get("child_lp_calls", 0)),
        fast_stats=fast, fallback_rate=fast.get("sympy", 0) / counted if counted else None,
        fallback_reasons=dict((reasons or Counter()).most_common()),
        nodes={k: (dict(v) if isinstance(v, Counter) else v) for k, v in nodes.items()},
        projected_equal=nodes.get("equal", 0) / max(1, nodes.get("exported", 0)),
        exported_10_below=sum(v for k, v in (nodes.get("diff") or {}).items() if int(k) <= -10)
        / max(1, nodes.get("exported", 0)),
        invalid_starts_per_unique=stats["refused"]["invalid_starts_per_unique"],
        serialization_range_per_unique=refusals.get("serialization_range", 0) / unique,
        export_refusals=refusals, start_families=stats.get("start_families"),
        separation_counters=stats.get("separation_counters"),
        front_by_size=stats.get("front_by_size"),
        best=min((p.score for p in front.points), default=None),
        new_structure_rates=[h.get("new_structure_rate") for h in hist],
        cpu_seconds=cpu_hist, peak_rss_mb=run_state.peak_rss_mb(),
        extra={k: stats[k] for k in ("inline_polish", "size_caps", "gap_targets", "dead_starts",
                                     "constant_range", "node_projection", "invalid_causes")
               if k in stats},
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True)
    parser.add_argument("--batches", type=int, default=20)
    parser.add_argument("--seed", type=int, default=1101)
    parser.add_argument("--grid", default="6k")
    parser.add_argument("--cap", type=int, default=100)
    parser.add_argument("--kind", default="planted")
    parser.add_argument("--ops", default="exp,powC")
    parser.add_argument("--variant", default="r135")
    parser.add_argument("--set", default="{}", help="JSON overrides per config section")
    parser.add_argument("--engine", default="{}", help="JSON overrides of engine options")
    parser.add_argument("--reasons", action="store_true", help="count fast-node fallback reasons")
    args = parser.parse_args()
    torch.set_num_threads(1)
    data = fixture.dataset(args.seed, cap=args.cap, grid=args.grid, kind=args.kind)
    train = split(len(data["y"]), args.seed)[0]
    X = pd.DataFrame(data["X"][train], columns=["x0", "x1", "x2"])
    y = data["y"][train]
    reasons = Counter()
    if args.reasons:
        original = node_cost._sympy_nodes

        def counted(tokens, features, pow_domain, time_limit):
            reasons[fast_nodes.fast_reason(tokens, features, pow_domain) or "none"] += 1
            return original(tokens, features, pow_domain, time_limit)

        node_cost._sympy_nodes = counted
    overrides = json.loads(args.set)
    for section, fields in overrides.items():
        for k, v in list(fields.items()):
            if isinstance(v, list):
                fields[k] = tuple(tuple(x) if isinstance(x, list) else x for x in v)
    config = fixture.config(args.variant, data["description"], **overrides)
    opts = fixture.options(args.seed, args.batches, tuple(args.ops.split(","))) | json.loads(args.engine)
    t0, c0 = time.perf_counter(), time.process_time()

    def progress(engine, iteration, metrics):
        print(f"batch {iteration} wall {time.perf_counter() - t0:.0f} cpu {metrics.get('cpu_seconds')} "
              f"unique {metrics.get('unique')} new {metrics.get('new_structure_rate'):.2f}", flush=True)

    model = NSREngine(**opts, neural_config=config, on_iteration=progress)
    front = model.fit(X, y)
    wall, cpu = time.perf_counter() - t0, time.process_time() - c0
    raw = Path(args.out).with_suffix(".stats.json")
    raw.parent.mkdir(parents=True, exist_ok=True)
    raw.write_text(json.dumps(run_state._plain({k: v for k, v in model.discovery_stats_.items()
                                                if k != "history"}), default=str))
    out = dict(args=vars(args), rows=len(y), **summary(model, front, wall, cpu, reasons))
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(run_state._plain(out), indent=1, default=str))
    print(json.dumps({k: out[k] for k in ("batches", "unique", "wall_per_batch_excl_polish", "cpu_per_batch",
                                          "child_lp_per_fit", "child_seconds_per_lp", "fallback_rate",
                                          "projected_equal", "exported_10_below",
                                          "invalid_starts_per_unique", "serialization_range_per_unique",
                                          "best")}, default=str))
    for k, v in list(out["shares"].items())[:12]:
        print(f"  {k:24s} {v:5.1f}%")


if __name__ == "__main__":
    np.seterr(all="ignore")
    main()
