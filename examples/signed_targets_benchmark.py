"""Separable discovery on positive, negative, mixed-sign and zero-containing targets.

    python examples/signed_targets_benchmark.py --seeds 1 3 5 --output signed.jsonl
    python examples/signed_targets_benchmark.py --smoke
    python examples/signed_targets_benchmark.py --summarize signed.jsonl

Exploratory (not pre-registered). Suites reuse the planted low-rank
generator of ``separable_generators`` (3 inputs, 10 levels per input, 1,000
grid rows) without changing it:

* ``positive``  y = exp(L), the registered suite a target
* ``negative``  y = -exp(L): LOG models ln(-y) and exports -exp(child)
* ``mixed``     y = (x0 - m) exp(L / 2) with ``m`` midway between two grid
  levels of x0: both signs, no target near zero (relative error)
* ``mixed_additive``  y = L - c: separable in y itself, both signs. ``c`` is
  the middle of the widest gap in the central values of L; targets come
  within ~1% of the median |y| of zero, a hard case for relative error
* ``zeros``     y = (x0 - m) exp(L / 2) with ``m`` a grid level of x0: exact
  zeros on a tenth of the rows, scored with the stabilized objective
  (floor = 5% of the median |y|) and, as ``zeros_abs``, the absolute one

Arms: ``base`` (0.12 arm 3: progressive + domain), ``log`` (+ LOG_ROOT;
positive and negative only, where LOG is defined) and ``sep`` (+ LOG_ROOT +
SEPARATE). The other arms get ``base``'s solver work on the same data
(the registered compute-matching rule). The endpoint is the test error,
under the suite's objective, of the validation winner within 100 nodes.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

from nsr_engine import NSREngine  # noqa: E402
from nsr_engine._expr import eval_sympy_on  # noqa: E402
from nsr_engine.relative import Objective  # noqa: E402
from separable_arms import config_for, settings, split  # noqa: E402
from separable_generators import _grid, _ranges, planted  # noqa: E402

SUITES = ("positive", "negative", "mixed", "mixed_additive", "zeros", "zeros_abs")


def make_dataset(suite: str, seed: int) -> dict:
    rng = np.random.default_rng([29, seed])        # one planted L per seed, shared by suites
    d = 3
    lo, hi = _ranges(rng, d)
    logy, desc = planted(rng, d, lo, hi)
    X = _grid(lo, hi, d)
    L = logy(X)
    objective = Objective()
    if suite == "positive":
        y = np.exp(L)
    elif suite == "negative":
        y = -np.exp(L)
    elif suite == "mixed":
        levels = np.unique(X[:, 0])
        m = 0.5 * (levels[len(levels) // 2 - 1] + levels[len(levels) // 2])
        y = (X[:, 0] - m) * np.exp(L / 2)
    elif suite == "mixed_additive":
        central = np.sort(L)[len(L) // 5: 4 * len(L) // 5]
        k = int(np.argmax(np.diff(central)))
        y = L - 0.5 * (central[k] + central[k + 1])
    else:
        levels = np.unique(X[:, 0])
        y = (X[:, 0] - levels[len(levels) // 2]) * np.exp(L / 2)
        if suite == "zeros":
            objective = Objective("stabilized", float(0.05 * np.median(np.abs(y))))
        else:
            objective = Objective("absolute")
    desc.update(suite=suite, seed=seed, negative_fraction=float(np.mean(y < 0)),
                zero_fraction=float(np.mean(y == 0)), objective=objective.to_dict())
    return dict(X=X, y=y, objective=objective, description=desc)


def error(expr, X, y, objective):
    p = eval_sympy_on(expr, X)
    if p is None or not np.isfinite(p).all():
        return None
    return float(np.max(np.abs(p - y) / objective.scale(y)))


def run_arm(arm, data, seed, indices, options, work, smoke):
    X = pd.DataFrame(data["X"], columns=[f"x{j}" for j in range(data["X"].shape[1])])
    y, objective = data["y"], data["objective"]
    train, val, test = indices
    options = dict(options)
    if arm != "base":
        options["max_attempts"] *= 3
        options["unique_budget"] *= 3
    t0 = time.perf_counter()
    try:
        engine = NSREngine(**options, random_state=seed, error_mode=objective.mode,
                           error_floor=objective.floor,
                           neural_config=config_for(arm, data["description"], work, None, smoke))
        front = engine.fit(X.iloc[train], y[train])
    except Exception as exc:  # recorded as a failed run (E = inf)
        return dict(failure=f"{type(exc).__name__}: {exc}", test=None, seconds=time.perf_counter() - t0)
    best = None
    for point in front.points:
        if point.complexity > 100:
            continue
        v = error(point.sympy_expr, X.iloc[val], y[val], objective)
        if v is not None and (best is None or (v, point.complexity) < best[0]):
            best = ((v, point.complexity), point)
    report = engine.discovery_report_
    history = engine.discovery_stats_["history"]
    out = dict(failure=None, seconds=time.perf_counter() - t0, solver_work=report["actual"]["solver_work"],
               unique=report["actual"]["unique"],
               log_root_rate=float(np.mean([h.get("log_root_rate", 0) for h in history])),
               separation_rate=float(np.mean([h.get("separation_rate", 0) for h in history])))
    if best is None:
        out.update(failure="no_model", test=None)
        return out
    point = best[1]
    out.update(validation=best[0][0], test=error(point.sympy_expr, X.iloc[test], y[test], objective),
               nodes=point.complexity, equation=point.equation[:400],
               sampled=point.provenance.get("sampled"))
    return out


def summarize(path):
    """Median test error per suite and arm; wins/losses of each arm against base."""
    rows = [json.loads(line) for line in open(path)]
    print(f"{'suite':15s} {'n':>2s}  {'arm':4s} {'median':>9s} {'worst':>9s}  vs base W/L  "
          f"log/sep rates  incomplete")
    for suite in SUITES:
        group = [r for r in rows if r["suite"] == suite]
        if not group:
            continue
        for arm in ("base", "log", "sep"):
            runs = [r["arms"][arm] for r in group if arm in r["arms"]]
            if not runs:
                continue
            errs = np.array([np.inf if x.get("test") is None else x["test"] for x in runs])
            line = f"{suite:15s} {len(runs):2d}  {arm:4s} {np.median(errs):9.4g} {errs.max():9.4g}"
            if arm != "base":
                base = np.array([np.inf if r["arms"]["base"].get("test") is None
                                 else r["arms"]["base"]["test"] for r in group])
                line += f"  {int(np.sum(errs < base)):3d}/{int(np.sum(errs > base)):<3d}    "
            else:
                line += " " * 14
            line += (f"  {np.mean([x.get('log_root_rate', 0) for x in runs]):.2f}/"
                     f"{np.mean([x.get('separation_rate', 0) for x in runs]):.2f}"
                     f"  {sum(x.get('test') is None for x in runs)}")
            print(line)


def main():
    if len(sys.argv) == 3 and sys.argv[1] == "--summarize":
        summarize(sys.argv[2])
        return
    parser = argparse.ArgumentParser()
    parser.add_argument("--suites", nargs="+", default=list(SUITES))
    parser.add_argument("--seeds", nargs="+", type=int, default=[1, 3, 5])
    parser.add_argument("--unique", type=int, default=200)
    parser.add_argument("--output", default="signed_targets.jsonl")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    options = settings(args.smoke, args.unique)
    for seed in args.seeds:
        for suite in args.suites:
            data = make_dataset(suite, seed)
            indices = split(len(data["y"]), seed)
            arms = ["base", "log", "sep"] if suite in ("positive", "negative") else ["base", "sep"]
            runs = {"base": run_arm("base", data, seed, indices, options, None, args.smoke)}
            work = runs["base"].get("solver_work")
            for arm in arms[1:]:
                runs[arm] = run_arm(arm, data, seed, indices, options, work, args.smoke)
            record = dict(suite=suite, seed=seed, description=data["description"], arms=runs)
            with open(args.output, "a") as f:
                f.write(json.dumps(record, default=float) + "\n")
            print(suite, seed, {a: r.get("test") for a, r in runs.items()}, flush=True)


if __name__ == "__main__":
    main()
