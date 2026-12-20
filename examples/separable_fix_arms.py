"""Six-arm benchmark of 0.13.1 child search.

    python examples/separable_fix_arms.py --smoke
    python examples/separable_fix_arms.py --suites a g --seeds 501 502 --budget compute \
        --output runs.jsonl

Arms share data, split, grammar, node cap (``max_nodes=100``), token and
constant caps and the policy settings of ``separable_arms.settings``:

1. ``base``         0.12 arm 3 (progressive + domain), as in 0.13.0
2. ``sep013``       0.13.0 separation (LOG_ROOT + SEPARATE), unchanged
3. ``sep_fix``      ``sep013`` + the 0.13.1 Stage 2-4 fixes, no child search:
                    safe starts, failed-child fallback, stable export, head
                    entropy floor and collapse guard, the log-ratio training
                    reward and the polish reserve
4. ``child``        ``sep_fix`` + child search (best-of-K children, child
                    cache, minimum child room, child projection, child credit)
5. ``child_frozen`` ``child`` with an untrained policy (control for learning)
6. ``child_oracle`` ``child`` with the planted rank and grouping (reference)

``--budget compute`` gives arms 2-6 the solver work ``base`` used on the same
data set (residual, Jacobian, decomposition and separation evaluations,
child-search fits included) with a 3x looser attempt ceiling. ``--budget
wall`` gives them ``base``'s fit time. One JSON line is appended per (suite,
seed) when all its arms finish.

Selection, scoring and the extrapolation set are those of
``separable_arms``: the validation winner (E, then size, then mean error)
under node caps 60 and 100, frozen before test labels are read.
"""

from __future__ import annotations

import os

# One BLAS thread per process: several arms run side by side.
for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_name, "1")

import argparse  # noqa: E402
import json  # noqa: E402
import platform  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import scipy  # noqa: E402
import sympy  # noqa: E402
import torch  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))

import nsr_engine  # noqa: E402
from nsr_engine import NSREngine  # noqa: E402
from nsr_engine.neural_config import enable  # noqa: E402
from separable_arms import CAPS, scores, select, settings, split  # noqa: E402
from separable_fix_generators import SUITES, make_dataset  # noqa: E402

ARMS = ("base", "sep013", "sep_fix", "child", "child_frozen", "child_oracle")
FROZEN = ("child_frozen",)

# Stage 2-4 settings (sep_fix and the child arms).
FIX_DOMAIN = dict(safe_starts=True, stable_export=True)
FIX_SEPARATION = dict(failed_child_fallback=True, resolve_cache=True, head_entropy_floor=0.15, head_entropy_weight=0.05,
                      collapse_new_rate=0.1, collapse_batches=5, training_reward="log_ratio")
FIX_PROGRESSIVE = dict(polish_reserve=0.1)
# Stage 1 settings (child arms).
CHILD_SEPARATION = dict(child_search=True, child_samples=4, child_budget="equal",
                        min_child_room=0.0625, child_search_iterations=24, child_projection=True,
                        child_cache_size=3, child_cache_offer=1, child_credit_weight=0.5,
                        child_credit_decay=0.9, cp_refine_iterations=100)


def config_for(arm, description, work_budget=None, wall_budget=None, smoke=False):
    progressive = dict(stage_iterations=(10, 30, 100), stage_fractions=(0.25, 0.1, 0.04),
                       stage_min=(2, 4, 4), max_solver_evaluations=work_budget,
                       max_wall_seconds=wall_budget)
    if arm == "base":
        return enable("progressive", "domain", progressive=progressive)
    separation = dict(max_rank=4)
    domain = {}
    if smoke:
        separation.update(als_iterations=40, als_starts=1, max_cells=2000)
    if arm != "sep013":
        separation.update(FIX_SEPARATION)
        domain.update(FIX_DOMAIN)
        progressive.update(FIX_PROGRESSIVE)
    if arm.startswith("child"):
        separation.update(CHILD_SEPARATION)
    if arm == "child_oracle":
        separation["oracle"] = dict(rank=description["rank"], grouping=description["grouping"])
    return enable("progressive", "domain", "separation", progressive=progressive,
                  separation=separation, domain=domain)


def run_arm(arm, data, seed, indices, base_options, work_budget=None, wall_budget=None, smoke=False):
    """Fit one arm, select under each cap on validation, then score on test."""
    desc = data["description"]
    columns = [f"x{j}" for j in range(data["X"].shape[1])]
    X = pd.DataFrame(data["X"], columns=columns)
    y = data["y"]
    train, val, test = indices
    options = dict(base_options)
    if arm != "base" and (work_budget is not None or wall_budget is not None):
        options["max_attempts"] *= 3
        options["unique_budget"] *= 3
    t0 = time.perf_counter()
    failure = None
    engine = None
    try:
        engine = NSREngine(**options, train_policy=arm not in FROZEN, random_state=seed,
                           neural_config=config_for(arm, desc, work_budget, wall_budget, smoke))
        front = engine.fit(X.iloc[train], y[train])
    except Exception as exc:  # reported, counted as a loss
        front, failure = None, f"{type(exc).__name__}: {exc}"
    elapsed = time.perf_counter() - t0
    stats = getattr(engine, "discovery_stats_", {}) or {}
    report = getattr(engine, "discovery_report_", {}) or {}
    history = stats.get("history", [])
    seconds = np.diff([0.0] + [h["seconds"] for h in history]) if history else []
    result = dict(arm=arm, seed=seed, fit_seconds=elapsed, failure=failure,
                  solver_work=report.get("actual", {}).get("solver_work"),
                  work=report.get("actual", {}).get("work"),
                  attempts=stats.get("attempts"), unique=stats.get("unique"),
                  unique_structures=stats.get("unique_structures"),
                  valid_unique=stats.get("valid_unique"), rejections=stats.get("rejections"),
                  start_families=stats.get("start_families"), polish=stats.get("polish"),
                  batches=len(history),
                  seconds_per_batch=float(np.mean(seconds)) if len(seconds) else None,
                  separation_rate=float(np.mean([h.get("separation_rate", 0) for h in history]))
                  if history else 0.0,
                  log_root_rate=float(np.mean([h.get("log_root_rate", 0) for h in history]))
                  if history else 0.0,
                  head_entropy=_mean_dicts([h.get("head_entropy") for h in history]),
                  head_restarts=history[-1].get("head_restarts") if history else None,
                  child_search=history[-1].get("child_search") if history else None,
                  child_losses=_child_losses(engine),
                  separated={k: (dict(v) if isinstance(v, dict) else v)
                             for k, v in stats.get("separated", {}).items()},
                  front_size=None if front is None else len(front.points), caps={})
    sep_report = stats.get("separability")
    if sep_report is not None:
        result["separability"] = dict(source=sep_report.get("source"), best=sep_report.get("best"),
                                      seconds=sep_report.get("seconds"))
    X_ex = pd.DataFrame(data["X_extrapolation"], columns=columns)
    for cap in CAPS:
        entry = dict(test=None, failure=None)
        point = None
        if front is not None:
            point, validation = select(front, X.iloc[val], y[val], cap)
        if point is None:
            entry["failure"] = failure or (front.empty_reason if front is not None and front.empty_reason
                                           else "no finite validation prediction")
        else:
            # Frozen here: expression and constants fixed before test labels are read.
            sampled = point.provenance.get("sampled")
            if sampled and "child_search" in sampled:
                sampled = {k: v for k, v in sampled.items() if k != "child_search"}
            entry.update(equation=point.equation, nodes=point.complexity, validation=validation,
                         train_max_abs_relative=point.score, sampled=sampled)
            entry["test"] = scores(point.sympy_expr, X.iloc[test], y[test])
            entry["test_clean"] = scores(point.sympy_expr, X.iloc[test], data["clean"][test])
            entry["extrapolation"] = scores(point.sympy_expr, X_ex, data["y_extrapolation"])
            if entry["test"] is None:
                entry["failure"] = "invalid test prediction"
        result["caps"][str(cap)] = entry
    result["wall_seconds"] = time.perf_counter() - t0
    return result


def _mean_dicts(items):
    items = [x for x in items if x]
    if not items:
        return None
    keys = sorted({k for x in items for k in x})
    return {k: float(np.mean([x[k] for x in items if k in x])) for k in keys}


def _child_losses(engine):
    """Quantiles of the recorded child losses of all separated structures."""
    if engine is None or not hasattr(engine, "discovery_stats_"):
        return None
    values = [v for v in engine.discovery_stats_.get("child_losses", [])]
    if not values:
        return None
    finite = [v for v in values if np.isfinite(v)]
    q = np.quantile(finite, [0.1, 0.5, 0.9]).tolist() if finite else [None] * 3
    return dict(n=len(values), infinite=len(values) - len(finite), p10=q[0], median=q[1], p90=q[2])


def run_dataset(suite, seed, arms, budget, unique, smoke):
    data = make_dataset(suite, seed)
    indices = split(len(data["y"]), seed)
    base_options = settings(smoke, unique)
    runs = {}
    base = run_arm("base", data, seed, indices, base_options, smoke=smoke)
    runs["base"] = base
    work = base["solver_work"] if budget == "compute" else None
    wall = base["fit_seconds"] if budget == "wall" else None
    for arm in arms:
        if arm == "base":
            continue
        if arm == "child_oracle" and data["description"].get("grouping") is None:
            continue
        runs[arm] = run_arm(arm, data, seed, indices, base_options, work, wall, smoke)
    return dict(suite=suite, seed=seed, budget=budget, unique=unique,
                description=data["description"],
                split=dict(train=len(indices[0]), validation=len(indices[1]), test=len(indices[2])),
                arms=runs)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--suites", nargs="+", default=list(SUITES))
    parser.add_argument("--seeds", nargs="+", type=int, default=[1])
    parser.add_argument("--arms", nargs="+", default=list(ARMS))
    parser.add_argument("--budget", choices=("compute", "wall"), default="compute")
    parser.add_argument("--unique", type=int, default=400)
    parser.add_argument("--output", default=None)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args(argv)
    torch.set_num_threads(1)
    meta = dict(versions=dict(nsr_engine=nsr_engine.__version__, numpy=np.__version__,
                              scipy=scipy.__version__, sympy=sympy.__version__,
                              torch=torch.__version__, python=platform.python_version()),
                settings=settings(args.smoke, args.unique), argv=sys.argv[1:],
                fix=dict(domain=FIX_DOMAIN, separation=FIX_SEPARATION, progressive=FIX_PROGRESSIVE),
                child=CHILD_SEPARATION)
    out = Path(args.output) if args.output else None
    if out is not None and not out.exists():
        out.write_text(json.dumps(dict(meta=meta)) + "\n")
    for suite in args.suites:
        for seed in args.seeds:
            t0 = time.perf_counter()
            record = run_dataset(suite, seed, args.arms, args.budget, args.unique, args.smoke)
            line = json.dumps(record, default=float)
            if out is not None:
                with out.open("a") as handle:
                    handle.write(line + "\n")
            summary = {arm: (r["caps"]["100"]["test"] or {}).get("max_abs_relative")
                       for arm, r in record["arms"].items()}
            print(suite, seed, f"{time.perf_counter() - t0:.0f}s", summary, flush=True)


if __name__ == "__main__":
    main()
