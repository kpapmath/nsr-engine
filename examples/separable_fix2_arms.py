"""Six-arm pre-registered benchmark of 0.13.2 (large separations).

    python examples/separable_fix2_arms.py --smoke
    python examples/separable_fix2_arms.py --suites a h --seeds 1101 --budget compute \
        --output runs.jsonl

Arms share data, split, grammar, node cap (``max_nodes=100``, exported
nodes), token and constant caps and the policy settings of
``separable_arms.settings``. ``base`` (0.12 arm 3) is fitted first on every
data set to set the compute or wall budget of the others:

1. ``child131``    the 0.13.1 ``child`` arm, unchanged (cp_refine dense, 100
                   iterations, as in 0.13.1)
2. ``nodes``       ``child131`` + Stage 1 (node-aware budgets)
3. ``credit``      ``nodes`` + Stage 2 (delayed credit with in-training
                   promotion, screen effort per constant, VP for every
                   separation, rank-aware baseline)
4. ``full``        ``credit`` + Stages 3-5 (collapse guard cool-down and
                   per-head restarts, cache offer rate without repeats, LOG
                   evidence, child selection by loss then nodes, constant
                   guard, deduplication, structured cp_refine)
5. ``full_frozen`` ``full`` with an untrained policy (control for learning)
6. ``full_oracle`` ``full`` with the planted rank and grouping (reference)

Selection, scoring and the extrapolation set are those of
``separable_arms``: the validation winner (E, then size, then mean error)
under node caps 60 and 100, frozen before test labels are read.
"""

from __future__ import annotations

import os

for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_name, "1")

import argparse  # noqa: E402
import json  # noqa: E402
import platform  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from collections import Counter  # noqa: E402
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
from separable_fix2_generators import SUITES, make_dataset  # noqa: E402
from separable_fix_arms import CHILD_SEPARATION, FIX_DOMAIN, FIX_PROGRESSIVE, FIX_SEPARATION  # noqa: E402
from separable_fix_arms import _child_losses, _mean_dicts  # noqa: E402

ARMS = ("base", "child131", "nodes", "credit", "full", "full_frozen", "full_oracle")
FROZEN = ("full_frozen",)

# Stage 1.
NODES_SEPARATION = dict(node_budget=True)
# Stage 2.
CREDIT_SEPARATION = dict(delayed_credit_weight=0.5, delayed_credit_decay=0.9, vp_all=True,
                         rank_baseline=True, rank_baseline_decay=0.9)
CREDIT_PROGRESSIVE = dict(screen_per_constant=0.25, train_promote_every=4)
# Stages 3-5.
FULL_SEPARATION = dict(collapse_cooldown=10, collapse_per_head=True, collapse_give_up=3,
                       child_cache_offer_prob=0.5, child_cache_no_repeat=True, log_evidence=True,
                       child_select=("loss", "nodes"), child_select_tolerance=0.05,
                       child_constant_guard=1e3, child_dedupe=True, cp_refine_method="structured")


def config_for(arm, description, work_budget=None, wall_budget=None, smoke=False):
    progressive = dict(stage_iterations=(10, 30, 100), stage_fractions=(0.25, 0.1, 0.04),
                       stage_min=(2, 4, 4), max_solver_evaluations=work_budget,
                       max_wall_seconds=wall_budget)
    if arm == "base":
        return enable("progressive", "domain", progressive=progressive)
    separation = dict(max_rank=4)
    if smoke:
        separation.update(als_iterations=40, als_starts=1, max_cells=2000)
    separation.update(FIX_SEPARATION)
    separation.update(CHILD_SEPARATION)
    domain = dict(FIX_DOMAIN)
    progressive.update(FIX_PROGRESSIVE)
    if arm != "child131":
        separation.update(NODES_SEPARATION)
    if arm not in ("child131", "nodes"):
        separation.update(CREDIT_SEPARATION)
        progressive.update(CREDIT_PROGRESSIVE)
    if arm.startswith("full"):
        separation.update(FULL_SEPARATION)
    if arm == "full_oracle":
        separation["oracle"] = dict(rank=description["rank"], grouping=description["grouping"])
    return enable("progressive", "domain", "separation", progressive=progressive,
                  separation=separation, domain=domain)


def _plain(value):
    if isinstance(value, Counter):
        return {str(k): v for k, v in value.items()}
    if isinstance(value, dict):
        return {str(k): _plain(v) for k, v in value.items()}
    return value


def _separation_counters(engine):
    sep = getattr(getattr(engine, "_guided_ctx", None), "separation", None)
    stats = getattr(engine, "discovery_stats_", {}) or {}
    return _plain(stats.get("separation_counters"))


def _rank_log(history):
    """Mean LOG and rank shares over batches (from the sampled separations)."""
    keys = ("log_root_rate", "separation_rate", "rank_counts")
    out = {}
    for k in keys:
        vals = [h.get(k) for h in history if h.get(k) is not None]
        if not vals:
            continue
        if isinstance(vals[0], dict):
            total = Counter()
            for v in vals:
                total.update(v)
            out[k] = {str(a): b for a, b in total.items()}
        else:
            out[k] = float(np.mean(vals))
    return out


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
                  nodes=_plain(stats.get("nodes")),
                  node_budget=history[-1].get("node_budget") if history else None,
                  delayed_credit=stats.get("delayed_credit"),
                  head_restart_events=stats.get("head_restart_events"),
                  head_restarts_suppressed=stats.get("head_restarts_suppressed"),
                  child_cache=stats.get("child_cache"), log_evidence=stats.get("log_evidence"),
                  separation_counters=_separation_counters(engine),
                  rank_log=_rank_log(history),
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
        if arm == "full_oracle" and data["description"].get("grouping") is None:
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
                child=CHILD_SEPARATION, nodes=NODES_SEPARATION,
                credit=dict(separation=CREDIT_SEPARATION, progressive=CREDIT_PROGRESSIVE),
                full=FULL_SEPARATION)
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
