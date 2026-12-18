"""Five-arm benchmark of learned separable decomposition (0.13).

    python examples/separable_arms.py --smoke
    python examples/separable_arms.py --suites a b --seeds 301 302 --budget compute \
        --output runs.jsonl

Arms share data, split, grammar, node cap (``max_nodes=100``) and budgets:

1. ``base``    0.12 arm 3 (progressive + domain) with ``max_len=80`` and 35 constants
2. ``log``     arm 1 + LOG_ROOT (``separation`` with ``separate=False``)
3. ``sep``     arm 2 + SEPARATE
4. ``frozen``  arm 3 with the policy frozen (control for learning)
5. ``oracle``  arm 3 with the true rank and grouping given (reference only;
               only on suites with a planted grouping)

``--budget compute`` gives arms 2-5 the solver work arm 1 used on the same
data set (residual, Jacobian, decomposition and separation evaluations) with
a 3x looser attempt ceiling. ``--budget wall`` gives them arm 1's fit time
instead. One JSON line is appended per (suite, seed) as soon as all of its
arms finish, so a crash loses at most one data set.

The validation winner (E, then size, then mean error) is chosen separately
under node caps 60 and 100 from the same front and frozen before test or
extrapolation labels are read. Data come from ``separable_generators``,
which the library never imports.
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
import sympy
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

import nsr_engine  # noqa: E402
from nsr_engine import NSREngine  # noqa: E402
from nsr_engine._expr import eval_sympy_on  # noqa: E402
from nsr_engine.neural_config import enable  # noqa: E402
from separable_generators import SUITES, make_dataset  # noqa: E402

ARMS = ("base", "log", "sep", "frozen", "oracle")
CAPS = (60, 100)


def settings(smoke=False, unique=400):
    return dict(
        score_metric="max_abs_relative", const_mode="free", standardize=False,
        affine_reward=False, boosting=False, device="cpu", save_front=False,
        discovery_mode="hierarchical", constant_fit="relative_slp",
        unique_budget=40 if smoke else unique, max_attempts=(120 if smoke else 5 * unique),
        n_iters=10_000, batch_size=12 if smoke else 32, lambda_grid=[0.005],
        max_len=80, max_nodes=100, max_depth=14,
        elite_frac=0.2, lr=1e-3, entropy_weight=0.005, grad_clip_norm=1.0,
        reinforce_all_valid=True, reward_epsilon=1e-12, refine_constants=True,
        const_screen_starts=(3.0, -3.0), binary_ops=["+", "-", "*", "/"],
        unary_ops=["exp", "log", "sin", "cos", "sqrt", "square"],
        search_max_free_consts=35, refine_max_free_consts=35,
        const_fit_max_nfev=13, refine_max_nfev=81, const_fit_rows=600,
        n_random_starts=0 if smoke else 2, hidden_dim=24 if smoke else 64,
        embed_dim=12 if smoke else 24,
    )


def config_for(arm, description, work_budget=None, wall_budget=None, smoke=False):
    progressive = dict(stage_iterations=(10, 30, 100), stage_fractions=(0.25, 0.1, 0.04),
                       stage_min=(2, 4, 4), max_solver_evaluations=work_budget,
                       max_wall_seconds=wall_budget)
    if arm == "base":
        return enable("progressive", "domain", progressive=progressive)
    # The planted ranks of suite a go up to 4.
    separation = dict(max_rank=4)
    if smoke:
        separation.update(als_iterations=40, als_starts=1, max_cells=2000)
    if arm == "log":
        separation["separate"] = False
    if arm == "oracle":
        separation["oracle"] = dict(rank=description["rank"],
                                    grouping=description["grouping"])
    return enable("progressive", "domain", "separation", progressive=progressive,
                  separation=separation)


def split(n, seed):
    """Random 60/20/20 split of rows (every grid row is a distinct input)."""
    order = np.random.default_rng([7, seed]).permutation(n)
    a, b = int(0.6 * n), int(0.8 * n)
    return order[:a], order[a:b], order[b:]


def scores(expr, X, y):
    p = eval_sympy_on(expr, X)
    if p is None or not np.isfinite(p).all():
        return None
    signed = p / y - 1
    with np.errstate(all="ignore"):
        sse = np.sum((y - p) ** 2)
        total = np.sum((y - y.mean()) ** 2)
        r2 = 1 - sse / total if total else float(sse == 0)
    k = int(np.argmax(np.abs(signed)))
    return dict(max_abs_relative=float(np.abs(signed).max()),
                mean_abs_relative=float(np.abs(signed).mean()),
                r2=float(r2) if np.isfinite(r2) else None, worst_signed=float(signed[k]))


def select(front, X_val, y_val, cap):
    """Validation E, then size, then mean error, among points within ``cap`` nodes."""
    best = None
    for p in front.points:
        if p.complexity > cap:
            continue
        v = scores(p.sympy_expr, X_val, y_val)
        if v is None:
            continue
        key = (v["max_abs_relative"], p.complexity, v["mean_abs_relative"], p.equation)
        if best is None or key < best[0]:
            best = (key, p, v)
    return (None, None) if best is None else best[1:]


def run_arm(arm, data, seed, indices, base_options, work_budget=None, wall_budget=None, smoke=False):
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
        engine = NSREngine(**options, train_policy=arm != "frozen", random_state=seed,
                           neural_config=config_for(arm, desc, work_budget, wall_budget, smoke))
        front = engine.fit(X.iloc[train], y[train])
    except Exception as exc:  # reported, counted as a loss
        front, failure = None, f"{type(exc).__name__}: {exc}"
    elapsed = time.perf_counter() - t0
    stats = getattr(engine, "discovery_stats_", {}) or {}
    report = getattr(engine, "discovery_report_", {}) or {}
    history = stats.get("history", [])
    result = dict(arm=arm, seed=seed, fit_seconds=elapsed, failure=failure,
                  solver_work=report.get("actual", {}).get("solver_work"),
                  work=report.get("actual", {}).get("work"),
                  attempts=stats.get("attempts"), unique=stats.get("unique"),
                  valid_unique=stats.get("valid_unique"), rejections=stats.get("rejections"),
                  separation_rate=float(np.mean([h.get("separation_rate", 0) for h in history]))
                  if history else 0.0,
                  log_root_rate=float(np.mean([h.get("log_root_rate", 0) for h in history]))
                  if history else 0.0,
                  front_size=None if front is None else len(front.points), caps={})
    sep_report = stats.get("separability")
    if sep_report is not None:
        result["separability"] = dict(source=sep_report.get("source"), best=sep_report.get("best"),
                                      seconds=sep_report.get("seconds"),
                                      surrogate=sep_report.get("surrogate", {}).get("oof_max_abs")
                                      if sep_report.get("surrogate") else None)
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
            entry.update(equation=point.equation, nodes=point.complexity, validation=validation,
                         train_max_abs_relative=point.score,
                         sampled=point.provenance.get("sampled"))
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
        if arm == "oracle" and data["description"].get("grouping") is None:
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
                settings=settings(args.smoke, args.unique), argv=sys.argv[1:])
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
