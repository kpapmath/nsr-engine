"""0.13.5 benchmark: one (data set, arm) run per process.

    python examples/separable_fix5_bench.py --suite h --seed 5501 --arm r123 --out DIR [--batches 30]

Arms (all ``run.budget_mode="work"``, the same number of batches):

* ``s12``        the 0.13.4 ``s12`` arm (``separable_fix4_bench.arm_config("s12")``), unchanged;
* ``r1``         + Stage 1 (``run.restart_on_collapse``, window ``COLLAPSE_WINDOW``);
* ``r123``       + Stage 2 (``throughput.node_oracle`` and ``SYMPY_CACHE_SIZE=20000``)
                 + Stage 3 (``run.bounded_polish``). The export cache, warm child rows
                 and child halving are not included: in development they did not help
                 (one export-cache hit in 665; no gain per child fit; child halving
                 doubled the SymPy node-count and export time);
* ``r1234``      + Stage 4 (``separation.front_credit_weight = FRONT_CREDIT``);
* ``r1234_frozen`` ``r1234`` without policy training;
* ``r123_round3`` ``r123`` with ``front.round_digits=3``;
* ``r123_edge``  ``r123`` with ``front.edge_check`` and ``edge_levels=2``; the
                 point is chosen with ``ParetoFront.best(cap, criterion="error_then_edge",
                 edge_tolerance=0.05)`` and also scored on held-out edge levels;
* ``r123_seq3``  (conditional, see the preregistration) ``r123_round3`` with
                 ``front.round_method="sequential"``.

Suites: ``h`` (planted 19 x 24 x 23, as in 0.13.4), ``d`` (non-separable
controls), ``c`` (the collapse-prone configuration: suite h data with the
learning rate raised and an entropy penalty, ``collapse_settings``), ``p``
(throughput on the brief's configuration: suite h data with the operators
``exp, powC, log``).

For every arm the selected point's test error is also reported with its
printed constants rounded to 3 and 4 digits (no refit), and the held-out edge
error of every cap's selection (refit without the two outermost levels of
each input, scored on them; ``edge_holdout``).

Writes ``DIR/<suite>-<seed>-<arm>.json``. Benchmark-only: the generators never
reach the inference path.
"""

from __future__ import annotations

import os

for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_name, "1")

# Stage 2 arms run with a larger SymPy cache (read by SymPy only at import;
# same results, about a third less time per SymPy node count).
STAGE2_ARMS = ("r123", "r1234", "r1234_frozen", "r123_round3", "r123_edge", "r123_seq3")
SYMPY_CACHE = "20000"
import sys as _sys  # noqa: E402

if any(a in _sys.argv for a in STAGE2_ARMS) or os.environ.get("NSR_STAGE2_CACHE"):
    os.environ.setdefault("SYMPY_CACHE_SIZE", SYMPY_CACHE)

import argparse  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import resource  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from dataclasses import replace  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))

import nsr_engine  # noqa: E402
import separable_fix2_arms as arms  # noqa: E402
import separable_fix4_bench as fix4  # noqa: E402
from nsr_engine import run_state  # noqa: E402
from nsr_engine.front_checks import round_constants  # noqa: E402
from nsr_engine.neural_config import FrontConfig  # noqa: E402
from separable_arms import scores, settings, split  # noqa: E402

ARMS = ("s12", "r1", "r123", "r1234", "r1234_frozen", "r123_round3", "r123_edge", "r123_seq3")
FROZEN = ("r1234_frozen",)
COLLAPSE_WINDOW = 10
COLLAPSE_RATE = 0.02
MAX_COLLAPSE_RESTARTS = 3
FRONT_CREDIT = 0.5
EDGE_TOLERANCE = 0.05


def arm_config(arm, description):
    """The 0.13.5 arms, built on the unchanged 0.13.4 ``s12`` arm."""
    config = fix4.arm_config("s12", description)
    if arm == "s12":
        return config
    run = replace(config.run, restart_on_collapse=True, collapse_window=COLLAPSE_WINDOW,
                  collapse_rate=COLLAPSE_RATE, max_collapse_restarts=MAX_COLLAPSE_RESTARTS)
    config = replace(config, run=run)
    if arm == "r1":
        return config.validate()
    config = replace(config,
                     throughput=replace(config.throughput, node_oracle=True),
                     run=replace(config.run, bounded_polish=True))
    if arm == "r123":
        return config.validate()
    if arm in ("r1234", "r1234_frozen"):
        return replace(config, separation=replace(config.separation,
                                                  front_credit_weight=FRONT_CREDIT)).validate()
    if arm == "r123_round3":
        return replace(config, front=FrontConfig(round_digits=3)).validate()
    if arm == "r123_seq3":
        return replace(config, front=FrontConfig(round_digits=3, round_method="sequential")).validate()
    if arm == "r123_edge":
        return replace(config, front=FrontConfig(edge_check=True, edge_levels=2)).validate()
    raise ValueError(arm)


def collapse_settings(options):
    """The collapse-prone configuration: a high learning rate and an entropy penalty."""
    return options | dict(lr=0.05, entropy_weight=-0.02, entropy_weight_start=None)


def dataset(suite, seed):
    if suite in ("h", "c", "p"):
        return fix4.dataset("h", seed)
    return fix4.dataset(suite, seed)


def edge_holdout(engine, point, X_train, y_train, levels=2):
    """Refit ``point`` without the outermost ``levels`` levels of each input, score on them.

    Uses the 0.13.4 edge machinery on the training rows (the same constants,
    refitted with the search's solver); returns the largest held-out max
    relative error over inputs and ends, and the per-edge errors.
    """
    from nsr_engine.front_checks import edge_masks, edge_score

    ctx = getattr(engine, "_bench_ctx", None)
    if ctx is None or point is None:
        return None
    entry = ctx["cache"].get(tuple(point.provenance["prefix"]))
    if entry is None or entry.program is None:
        return None
    masks = edge_masks(ctx["ctx"].raw_arrays, 0.05, levels=levels)
    score, per = edge_score(ctx["ctx"], entry.program, point.theta or (), masks, 30)
    return dict(score=score, by_edge=per)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--suite", choices=("h", "d", "c", "p"), required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--arm", choices=ARMS, required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--batches", type=int, default=30)
    args = parser.parse_args()
    torch.set_num_threads(1)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    data = dataset(args.suite, args.seed)
    desc = data["description"]
    indices = split(len(data["y"]), args.seed)
    options = settings(False) | dict(n_iters=args.batches, batch_size=24, const_fit_rows=200,
                                     unique_budget=None, max_attempts=None)
    if args.suite == "c":
        options = collapse_settings(options)
    if args.suite == "p":
        options = options | dict(unary_ops=["exp", "powC", "log"])
    captured = {}

    def config_for(arm, description, work_budget=None, wall_budget=None, smoke=False):
        return arm_config(args.arm, description)

    arms.config_for = config_for
    arms.FROZEN = FROZEN
    original = arms.NSREngine

    class Engine(original):
        def fit(self, X, y):
            captured["engine"] = self
            front = super().fit(X, y)
            captured["front"] = front
            return front

    arms.NSREngine = Engine
    # Keep the search's context and cache for the held-out edge score (benchmark only).
    from nsr_engine import guided

    keep = guided._front_by_size

    def remember(engine, config, points, entries):
        frame = sys._getframe(1)
        engine._bench_ctx = dict(ctx=frame.f_locals["ctx"], cache=frame.f_locals["cache"])
        return keep(engine, config, points, entries)

    guided._front_by_size = remember
    cpu0 = time.process_time()
    result = arms.run_arm(args.arm, data, args.seed, indices, options)
    cpu = time.process_time() - cpu0
    engine = captured.get("engine")
    front = captured.get("front")
    stats = getattr(engine, "discovery_stats_", {}) or {}
    columns = [f"x{j}" for j in range(data["X"].shape[1])]
    X_test = pd.DataFrame(data["X"][indices[2]], columns=columns)
    rounded, edge, chosen = {}, {}, {}
    for cap, entry in result["caps"].items():
        point = None if front is None else next((p for p in front.points if p.equation == entry.get("equation")),
                                                None)
        if point is not None:
            rounded[cap] = {str(d): scores(round_constants(point.sympy_expr, d), X_test, data["y"][indices[2]])
                            for d in (3, 4)}
            edge[cap] = edge_holdout(engine, point, None, None)
    if front is not None and args.arm == "r123_edge":
        for cap in (60, 100):
            best = front.best(cap, criterion="error_then_edge", edge_tolerance=EDGE_TOLERANCE)
            plain = front.best(cap, criterion="error")
            chosen[str(cap)] = None if best is None else dict(
                equation=best.equation, nodes=best.complexity, train_error=best.score,
                edge_score=(best.provenance.get("edge") or {}).get("score"),
                test=scores(best.sympy_expr, X_test, data["y"][indices[2]]),
                edge_holdout=edge_holdout(engine, best, None, None),
                changed=plain is not None and plain.equation != best.equation)
    history = stats.get("history", [])
    cpu_per_batch = [h.get("cpu_seconds") for h in history]
    cpu_batches = np.diff([0.0] + [c for c in cpu_per_batch if c is not None]).tolist()
    result.update(
        suite=args.suite, arm=args.arm, batches_requested=args.batches, cpu_seconds=cpu,
        cpu_seconds_per_batch=float(np.mean(cpu_batches)) if cpu_batches else None,
        batch_cpu_seconds=cpu_batches,
        projected_batches_85h=(8.5 * 3600 / float(np.mean(cpu_batches))) if cpu_batches else None,
        new_structure_rates=[h.get("new_structure_rate") for h in history],
        collapse_restarts=stats.get("collapse_restarts"),
        stop_reason=stats.get("stop_reason"), timers=stats.get("timers", {}).get("table"),
        refused=stats.get("refused"), front_by_size=stats.get("front_by_size"),
        rounded=rounded, edge_holdout=edge, chosen_edge=chosen, front_checks=stats.get("front_checks"),
        export_cache=stats.get("export_cache"), child_lp=stats.get("child_lp"),
        export_refusals=stats.get("export_refusals"),
        node_fast_stats=dict(nsr_engine.node_cost.FAST_STATS),
        invalid_starts=engine.const_fit_stats_.extra.get("invalid_starts") if engine is not None else None,
        sympy_cache_size=os.environ.get("SYMPY_CACHE_SIZE"),
        peak_rss_mb=max(run_state.peak_rss_mb(),
                        resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20
                        if sys.platform == "darwin" else
                        resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024),
        description=desc, versions=dict(nsr_engine=nsr_engine.__version__),
    )
    path = out / f"{args.suite}-{args.seed}-{args.arm}.json"
    path.write_text(json.dumps(run_state._plain(result), indent=1, default=str))
    print(json.dumps({k: result.get(k) for k in ("suite", "seed", "arm", "batches", "cpu_seconds_per_batch",
                                                 "failure")}))


if __name__ == "__main__":
    np.seterr(all="ignore")
    _ = math
    main()
