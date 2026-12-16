"""Reproducible CPU comparison. Run python examples/neural_study.py --smoke."""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import time
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
import sympy
import torch

import nsr_engine
from nsr_engine import NSREngine
from nsr_engine._expr import eval_sympy_on
from nsr_engine.relative import positive_targets, signed_relative


ARMS = {
    "frozen": ("hierarchical", False, "relative_slp"),
    "flat": ("flat", True, "relative_slp"),
    "least_squares": ("hierarchical", True, "least_squares"),
    "hierarchical": ("hierarchical", True, "relative_slp"),
}
CONTROLS = {"training": "frozen", "hierarchy": "flat", "fitting": "least_squares"}


def synthetic(name, rows):
    # The learner sees only the resulting observations.
    x = np.random.default_rng(814).uniform(-1, 1, (rows, 2))
    a, b = x.T
    if name == "wave":
        y = 2.4 + np.sin(1.7 * a * b) + 0.35 * b**2
    else:
        y = 0.8 + np.exp(0.65 * a * b) / (1.0 + (a - 0.45 * b)**2)
    return pd.DataFrame(x, columns=["x0", "x1"]), y


def split(X, seed):
    _, group = np.unique(X.to_numpy(), axis=0, return_inverse=True)
    group = group.ravel()
    ids = np.random.default_rng(seed).permutation(group.max() + 1)
    if len(ids) < 3:
        raise ValueError("need at least three distinct inputs")
    holdout = max(1, len(ids) // 5)
    groups = np.split(ids, [len(ids) - 2 * holdout, len(ids) - holdout])
    return [np.flatnonzero(np.isin(group, part)) for part in groups]


def scores(point, X, y):
    p = eval_sympy_on(point.sympy_expr, X)
    if p is None:
        return None
    try:
        error = np.abs(signed_relative(p, y))
    except ValueError:
        return None
    with np.errstate(all="ignore"):
        sse = np.sum((y - p)**2)
        total = np.sum((y - y.mean())**2)
        r2 = 1 - sse / total if total else float(sse == 0)
    return dict(max_abs_relative=float(error.max()), mean_abs_relative=float((error / len(y)).sum()),
                r2=float(r2) if np.isfinite(r2) else None)


def select(front, X_val, y_val):
    candidates = []
    for p in front.points:
        validation = scores(p, X_val, y_val)
        if validation is not None:
            candidates.append((p, validation))
    return min(candidates, key=lambda pair: (pair[1]["max_abs_relative"], pair[0].complexity,
                                              pair[0].equation), default=(None, None))


def run_arm(name, settings, seed, X, y, indices):
    mode, trained, solver = ARMS[name]
    train, val, test = indices
    engine = NSREngine(**settings, discovery_mode=mode, train_policy=trained,
                       constant_fit=solver, random_state=seed)
    t0 = time.perf_counter()
    front = engine.fit(X.iloc[train], y[train])
    elapsed = time.perf_counter() - t0
    point, validation = select(front, X.iloc[val], y[val])
    stats = engine.discovery_stats_
    fit = engine.const_fit_stats_
    gradients = {k: max(batch[k] for batch in stats["history"])
                 for k in stats["history"][0] if k.endswith("_grad_norm")}
    result = dict(arm=name, seed=seed, fit_seconds=elapsed, attempts=stats["attempts"],
                  batches=len(stats["history"]), peak_gradients=gradients,
                  unique=stats["unique"], matched=stats["unique"] == settings["unique_budget"],
                  invalid=dict(stats["invalid"]), fits=fit.n_fits, solver_seconds=fit.seconds,
                  solver_counts=fit.extra, archive_size=len(front), validation=validation,
                  test=None, failure=None)
    if point is None:
        result["failure"] = front.empty_reason or "no finite validation prediction"
    else:
        # The test set is touched only after the expression and theta are frozen.
        result.update(equation=point.equation, nodes=point.complexity, theta=point.theta,
                      provenance=point.provenance, train_max_abs_relative=point.score,
                      test=scores(point, X.iloc[test], y[test]))
        if result["test"] is None:
            result["failure"] = "invalid test prediction"
    result["wall_seconds"] = time.perf_counter() - t0
    return result


def paired(runs):
    differences = {}
    for effect, control in CONTROLS.items():
        pairs = []
        for run in runs:
            a, b = run["arms"]["hierarchical"], run["arms"][control]
            if not (a["matched"] and b["matched"] and a["test"] and b["test"]):
                continue
            delta = a["test"]["max_abs_relative"] - b["test"]["max_abs_relative"]
            pairs.append(dict(seed=run["seed"], delta=delta))
        differences[effect] = dict(control=control, pairs=pairs, excluded=len(runs) - len(pairs),
                                   mean_delta=float(np.mean([p["delta"] for p in pairs])) if pairs else None)
    return differences


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--seeds", nargs="+", type=int)
    parser.add_argument("--unique", type=int)
    parser.add_argument("--attempts", type=int)
    parser.add_argument("--max-len", type=int)
    parser.add_argument("--max-nodes", type=int, default=59)
    parser.add_argument("--rows", type=int)
    parser.add_argument("--csv", type=Path)
    parser.add_argument("--target")
    parser.add_argument("--output", type=Path, default=Path("neural_results.json"))
    args = parser.parse_args()
    if bool(args.csv) != bool(args.target):
        parser.error("--csv and --target must be given together")
    torch.set_num_threads(1)
    small = args.smoke
    seeds = args.seeds or ([42] if small else [11, 23, 37, 49, 61])
    unique = args.unique if args.unique is not None else (48 if small else 1000)
    attempts = args.attempts if args.attempts is not None else 5 * unique
    length = args.max_len if args.max_len is not None else (9 if small else 25)
    settings = dict(
        score_metric="max_abs_relative", const_mode="free", standardize=False,
        affine_reward=False, boosting=False, device="cpu", save_front=False,
        # n_iters is a ceiling even if all but one sample in every batch repeat.
        unique_budget=unique, max_attempts=attempts, n_iters=attempts,
        batch_size=12 if small else 32, lambda_grid=[0.01], max_len=length,
        max_nodes=args.max_nodes, max_depth=min(12, length), elite_frac=0.2,
        lr=1e-3, entropy_weight=0.005, grad_clip_norm=1., reinforce_all_valid=True,
        reward_epsilon=1e-12, refine_constants=True, const_screen_starts=(3., -3.),
        binary_ops=["+", "-", "*", "/"], unary_ops=["square", "sin", "exp"],
        search_max_free_consts=16, refine_max_free_consts=16,
        const_fit_max_nfev=9 if small else 21, refine_max_nfev=25 if small else 81,
        const_fit_rows=600, n_random_starts=0 if small else 2,
        hidden_dim=24 if small else 64, embed_dim=12 if small else 24,
    )
    report = dict(settings=settings, policies=ARMS, seeds=seeds, datasets={},
                  synthetic_seed=None if args.csv else 814, target=args.target,
                  versions=dict(python=platform.python_version(), nsr_engine=nsr_engine.__version__,
                                numpy=np.__version__, torch=torch.__version__, scipy=scipy.__version__,
                                sympy=sympy.__version__, pandas=pd.__version__),
                  delta="hierarchical minus control, test max_abs_relative in fractions")
    if args.csv:
        X = pd.read_csv(args.csv)
        y = positive_targets(X.pop(args.target))
        X = X.astype(float)
        datasets = {args.csv.name: (X, y)}
    else:
        datasets = {k: synthetic(k, args.rows or (96 if small else 640))
                    for k in (["wave"] if small else ["wave", "surface"])}
    for dataset, (X, y) in datasets.items():
        columns = list(X.columns)
        X.columns = [f"x{i}" for i in range(X.shape[1])]
        runs = []
        for seed in seeds:
            indices = split(X, seed)
            arms = {}
            for name in ARMS:
                result = run_arm(name, settings, seed, X, y, indices)
                arms[name] = result
                print(dataset, seed, name, result["unique"], result["failure"] or result["test"],
                      f'{result["wall_seconds"]:.2f}s', flush=True)
            runs.append(dict(seed=seed, arms=arms, **{
                k: v.tolist() for k, v in zip(("train", "validation", "test"), indices)
            }))
        digest = hashlib.sha256(np.column_stack([X, y]).astype("<f8").tobytes()).hexdigest()
        report["datasets"][dataset] = dict(columns=columns, sha256=digest, runs=runs,
                                           paired=paired(runs))
        print(dataset, "paired", paired(runs))
    args.output.parent.mkdir(exist_ok=True, parents=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
