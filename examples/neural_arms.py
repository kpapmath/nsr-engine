"""Seven-arm CPU benchmark of the 0.12.0 neural discovery options.

    python examples/neural_arms.py --smoke --output arms_smoke.json
    python examples/neural_arms.py --seeds 11 23 37 49 61 --output arms_full.json
    python examples/neural_arms.py --csv data.csv --features a b c --target y --group run_id

Arms share seeds, splits, operator vocabulary, node cap and budgets:

1. baseline       0.11.0 hierarchical search (neural_config=None)
2. progressive    + progressive coefficient fitting
3. domain         + domain checks and data-scaled initialization
4. exploration    + adaptive entropy, novelty and elite replay
5. context        + dataset conditioning
6. decomposition  + numerical decomposition
7. frozen         arm 6 with the policy frozen (same solver and grammar)

Optional: ``--arms baseline exploration no_novelty`` compares arm 4 with the
same policy and the novelty bonus disabled.

``--budget attempts`` (default) matches unique prefixes and attempts.
``--budget compute`` gives arms 2-7 the solver work (residual + Jacobian +
auxiliary evaluations) that arm 1 used on the same seed, with a looser
attempt ceiling. Test labels are read once, after the validation winner is
frozen. Identical input rows (or ``--group`` values) never straddle splits.
"""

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
from nsr_engine.neural_config import enable
from nsr_engine.relative import positive_targets

STAGES = {
    "baseline": None,
    "progressive": ("progressive",),
    "domain": ("progressive", "domain"),
    "exploration": ("progressive", "domain", "exploration"),
    "context": ("progressive", "domain", "exploration", "context"),
    "decomposition": ("progressive", "domain", "exploration", "context", "decomposition"),
    "frozen": ("progressive", "domain", "exploration", "context", "decomposition"),
    # Optional control, not in the default seven: arm 4 without novelty bonus.
    "no_novelty": ("progressive", "domain", "exploration"),
}
DEFAULT_ARMS = [a for a in STAGES if a != "no_novelty"]


def synthetic(name, rows, seed=814):
    """Positive targets. The learner sees only the observations."""
    x = np.random.default_rng(seed).uniform(-1, 1, (rows, 2))
    a, b = x.T
    if name == "wave":
        y = 2.4 + np.sin(1.7 * a * b) + 0.35 * b ** 2
    elif name == "surface":
        y = 0.8 + np.exp(0.65 * a * b) / (1.0 + (a - 0.45 * b) ** 2)
    else:
        raise ValueError(name)
    return pd.DataFrame(x, columns=["x0", "x1"]), y


def _groups(X, group=None):
    if group is not None:
        _, g = np.unique(np.asarray(group), return_inverse=True)
    else:
        _, g = np.unique(X.to_numpy(), axis=0, return_inverse=True)
    return g.ravel()


def split(X, seed, group=None):
    """Random 60/20/20 split of groups of identical inputs (or of --group)."""
    g = _groups(X, group)
    ids = np.random.default_rng(seed).permutation(g.max() + 1)
    if len(ids) < 3:
        raise ValueError("need at least three distinct groups")
    holdout = max(1, len(ids) // 5)
    parts = np.split(ids, [len(ids) - 2 * holdout, len(ids) - holdout])
    return [np.flatnonzero(np.isin(g, part)) for part in parts]


def stress_split(X, seed, group=None):
    """Input-level extrapolation: the 20% of groups farthest from the training
    centre (robust distance on inputs only) form the test set."""
    g = _groups(X, group)
    values = X.to_numpy(dtype=np.float64)
    med = np.median(values, 0)
    scale = np.quantile(values, 0.75, 0) - np.quantile(values, 0.25, 0)
    scale[scale == 0] = 1
    distance = np.abs((values - med) / scale).max(1)
    group_distance = np.array([distance[g == k].max() for k in range(g.max() + 1)])
    order = np.argsort(group_distance, kind="stable")
    holdout = max(1, len(order) // 5)
    test = order[-holdout:]
    rest = np.random.default_rng(seed).permutation(order[:-holdout])
    val, train = rest[:holdout], rest[holdout:]
    return [np.flatnonzero(np.isin(g, part)) for part in (train, val, test)]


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


def select(front, X_val, y_val):
    """Validation E, then size, then mean absolute relative error. Invalid
    validation predictions are never selected."""
    best = None
    for p in front.points:
        v = scores(p.sympy_expr, X_val, y_val)
        if v is None:
            continue
        key = (v["max_abs_relative"], p.complexity, v["mean_abs_relative"], p.equation)
        if best is None or key < best[0]:
            best = (key, p, v)
    return (None, None) if best is None else best[1:]


def settings(smoke=False, max_nodes=59):
    return dict(
        score_metric="max_abs_relative", const_mode="free", standardize=False,
        affine_reward=False, boosting=False, device="cpu", save_front=False,
        discovery_mode="hierarchical", constant_fit="relative_slp",
        unique_budget=48 if smoke else 600, max_attempts=144 if smoke else 3000,
        n_iters=144 if smoke else 3000, batch_size=12 if smoke else 32, lambda_grid=[0.01],
        max_len=9 if smoke else 21, max_nodes=max_nodes, max_depth=5 if smoke else 8,
        elite_frac=0.2, lr=1e-3, entropy_weight=0.005, grad_clip_norm=1.0,
        reinforce_all_valid=True, reward_epsilon=1e-12, refine_constants=True,
        const_screen_starts=(3.0, -3.0), binary_ops=["+", "-", "*", "/"],
        unary_ops=["square", "sin", "exp"], search_max_free_consts=16, refine_max_free_consts=16,
        const_fit_max_nfev=9 if smoke else 13, refine_max_nfev=25 if smoke else 81,
        const_fit_rows=600, n_random_starts=0 if smoke else 2,
        hidden_dim=24 if smoke else 64, embed_dim=12 if smoke else 24,
    )


def config_for(arm, smoke, work_budget=None, wall_budget=None):
    stages = STAGES[arm]
    if stages is None:
        return None
    overrides = dict(
        progressive=dict(stage_iterations=(10, 30, 100), stage_fractions=(0.25, 0.1, 0.04),
                         stage_min=(2, 4, 4), max_solver_evaluations=work_budget,
                         max_wall_seconds=wall_budget),
        context=dict(width=16 if smoke else 32),
        exploration=dict(novelty_weight=0.0) if arm == "no_novelty" else {},
    )
    return enable(*stages, **{k: v for k, v in overrides.items() if k in stages})


def run_arm(arm, base, seed, X, y, indices, work_budget=None, smoke=True, wall_budget=None):
    train, val, test = indices
    options = dict(base)
    if (work_budget is not None or wall_budget is not None) and arm != "baseline":
        options["max_attempts"] = 3 * options["max_attempts"]
        options["unique_budget"] = 3 * options["unique_budget"]
        options["n_iters"] = 3 * options["n_iters"]
    engine = NSREngine(**options, train_policy=arm != "frozen", random_state=seed,
                       neural_config=config_for(arm, smoke, work_budget, wall_budget))
    t0 = time.perf_counter()
    front = engine.fit(X.iloc[train], y[train])
    elapsed = time.perf_counter() - t0
    point, validation = select(front, X.iloc[val], y[val])
    stats = engine.discovery_stats_
    extra = engine.const_fit_stats_.extra
    work = sum(extra.get(k, 0) for k in ("residual_evaluations", "jacobian_evaluations",
                                         "decomposition_evaluations"))
    history = stats["history"]
    result = dict(
        arm=arm, seed=seed, fit_seconds=elapsed, attempts=stats["attempts"],
        unique=stats["unique"], valid_unique=stats.get("valid_unique",
                                                       stats["unique"] - sum(stats["invalid"].values())),
        invalid=dict(stats["invalid"]), rejections=stats.get("rejections"),
        solver_work=work, solver_counts={k: v for k, v in extra.items()},
        solver_seconds=engine.const_fit_stats_.seconds, archive_size=len(front),
        batches=len(history), config=None if engine.neural_config is None
        else engine.neural_config.to_dict(),
        diversity={k: history[-1].get(k) for k in ("distinct_structure_rate", "new_structure_rate",
                                                   "operator_entropy_bits", "delegation_frequency",
                                                   "decomposition_frequency", "entropy_weight")}
        if history else {},
        validation=validation, test=None, failure=None,
    )
    if point is None:
        result["failure"] = front.empty_reason or "no finite validation prediction"
    else:
        result.update(equation=point.equation, nodes=point.complexity, theta=point.theta,
                      provenance={k: v for k, v in point.provenance.items() if k != "x_scale"},
                      train_max_abs_relative=point.score)
        # Frozen: the expression and constants are fixed before test labels are read.
        result["test"] = scores(point.sympy_expr, X.iloc[test], y[test])
        if result["test"] is None:
            result["failure"] = "invalid test prediction"
    result["wall_seconds"] = time.perf_counter() - t0
    return result


def summarize_runs(runs, arms):
    out = {}
    for arm in arms:
        values = [r["arms"][arm]["test"]["max_abs_relative"] for r in runs
                  if r["arms"][arm]["test"]]
        deltas = [r["arms"][arm]["test"]["max_abs_relative"]
                  - r["arms"]["baseline"]["test"]["max_abs_relative"]
                  for r in runs if r["arms"][arm]["test"] and r["arms"]["baseline"]["test"]]
        out[arm] = dict(
            completed=len(values), incomplete=len(runs) - len(values),
            median_test_max=float(np.median(values)) if values else None,
            worst_seed_test_max=float(np.max(values)) if values else None,
            paired_delta_vs_baseline=deltas,
            median_paired_delta=float(np.median(deltas)) if deltas else None,
            median_work=float(np.median([r["arms"][arm]["solver_work"] for r in runs])),
            median_seconds=float(np.median([r["arms"][arm]["wall_seconds"] for r in runs])),
            median_valid_unique=float(np.median([r["arms"][arm]["valid_unique"] for r in runs])),
        )
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--seeds", nargs="+", type=int)
    parser.add_argument("--arms", nargs="+", default=DEFAULT_ARMS, choices=list(STAGES))
    parser.add_argument("--budget", choices=["attempts", "compute", "wall", "both"], default="attempts")
    parser.add_argument("--split", choices=["random", "stress", "both"], default="random")
    parser.add_argument("--rows", type=int)
    parser.add_argument("--wall-fraction", type=float, default=1.0,
                        help="--budget wall: search deadline as a fraction of the baseline's "
                             "fit time for the same seed")
    parser.add_argument("--max-nodes", type=int, default=59)
    parser.add_argument("--datasets", nargs="+", default=None)
    parser.add_argument("--csv", type=Path)
    parser.add_argument("--features", nargs="+")
    parser.add_argument("--target")
    parser.add_argument("--group")
    parser.add_argument("--output", type=Path, default=Path("neural_arms.json"))
    args = parser.parse_args()
    if bool(args.csv) != bool(args.target):
        parser.error("--csv and --target must be given together")
    if "baseline" not in args.arms:
        parser.error("the baseline arm is required for paired differences")
    torch.set_num_threads(1)
    seeds = args.seeds or ([42] if args.smoke else [11, 23, 37, 49, 61])
    base = settings(args.smoke, args.max_nodes)
    datasets = {}
    if args.csv:
        frame = pd.read_csv(args.csv)
        features = args.features or [c for c in frame.columns if c not in (args.target, args.group)]
        group = frame[args.group].to_numpy() if args.group else None
        X = frame[features].astype(float)
        X.columns = [f"x{i}" for i in range(X.shape[1])]
        datasets[args.csv.name] = (X, positive_targets(frame[args.target]), features, group)
    else:
        names = args.datasets or (["wave"] if args.smoke else ["wave", "surface"])
        for name in names:
            X, y = synthetic(name, args.rows or (96 if args.smoke else 640))
            datasets[name] = (X, y, list(X.columns), None)
    report = dict(settings=base, arms={a: STAGES[a] for a in args.arms}, seeds=seeds,
                  budget=args.budget, split=args.split, smoke=args.smoke, datasets={},
                  wall_fraction=args.wall_fraction,
                  versions=dict(python=platform.python_version(), nsr_engine=nsr_engine.__version__,
                                numpy=np.__version__, torch=torch.__version__,
                                scipy=scipy.__version__, sympy=sympy.__version__,
                                pandas=pd.__version__, machine=platform.machine()),
                  note="test labels are scored once per frozen validation winner; deltas are "
                       "arm minus baseline in fractions of test max_abs_relative")
    budgets = ["attempts", "compute"] if args.budget == "both" else [args.budget]
    splits = ["random", "stress"] if args.split == "both" else [args.split]
    started = time.perf_counter()
    for name, (X, y, features, group) in datasets.items():
        digest = hashlib.sha256(np.column_stack([X, y]).astype("<f8").tobytes()).hexdigest()
        entry = dict(features=features, sha256=digest, rows=len(y), comparisons={})
        for split_name in splits:
            for budget in budgets:
                runs = []
                for seed in seeds:
                    indices = (split if split_name == "random" else stress_split)(X, seed, group)
                    arms = {}
                    for arm in args.arms:
                        work = wall = None
                        if budget == "compute" and arm != "baseline":
                            work = max(1, arms["baseline"]["solver_work"])
                        if budget == "wall" and arm != "baseline":
                            # The deadline covers the search loop; the final front build
                            # and refinement run after it and are reported in fit_seconds.
                            wall = args.wall_fraction * arms["baseline"]["fit_seconds"]
                        arms[arm] = run_arm(arm, base, seed, X, y, indices, work, args.smoke,
                                            wall)
                        r = arms[arm]
                        print(f"{name} {split_name} {budget} seed={seed} {arm:13s} "
                              f"unique={r['unique']} valid={r['valid_unique']} "
                              f"work={r['solver_work']} "
                              f"test={None if not r['test'] else round(r['test']['max_abs_relative'], 4)} "
                              f"nodes={r.get('nodes')} {r['wall_seconds']:.1f}s", flush=True)
                    runs.append(dict(seed=seed, arms=arms, **{
                        k: v.tolist() for k, v in zip(("train", "validation", "test"), indices)}))
                key = f"{split_name}/{budget}"
                entry["comparisons"][key] = dict(runs=runs, summary=summarize_runs(runs, args.arms))
                print(name, key, json.dumps(entry["comparisons"][key]["summary"], indent=1), flush=True)
        report["datasets"][name] = entry
    report["wall_seconds"] = time.perf_counter() - started
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=1, allow_nan=False, default=str) + "\n")


if __name__ == "__main__":
    main()
