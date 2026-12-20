"""Instrumented separation run: the before/after diagnostics of 0.13.1.

    python examples/separable_fix_diagnostics.py --seed 402 --batches 12 --arm sep013
    python examples/separable_fix_diagnostics.py --seed 402 --batches 12 --arm child

Runs one fit on a suite-g data set (``separable_fix_generators``) with a
fixed number of batches and reports, from the training rows only:

* the share of unique structures that were valid (fitted and exported);
* rejections by stage and reason, and invalid starts by start family for
  the candidates whose every start was invalid ("no finite starting point"),
  split into separated and unseparated candidates;
* child losses of the separated candidates (absolute error against the unit
  factor column) and the full-model E of their warm ("decomposition") start;
* export rejections of separated candidates;
* the time per batch and where it goes (``--profile``).

Instrumentation wraps library functions from the outside; it does not change
what the search does.
"""

from __future__ import annotations

import argparse
import cProfile
import io
import json
import pstats
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

import nsr_engine.guided as guided  # noqa: E402
from nsr_engine import NSREngine  # noqa: E402
from separable_fix_arms import config_for, settings  # noqa: E402
from separable_fix_generators import make_dataset  # noqa: E402


def instrument():
    log = dict(entries=[], families=Counter(), families_sep=Counter(), warm=[])
    original_screen = guided.screen
    original_evaluate = guided.evaluate_new

    def screen(problem, starts, **kwargs):
        labels = kwargs.get("labels") or ["start"] * len(starts)
        try:
            state, report = original_screen(problem, starts, **kwargs)
        except ValueError:
            log["last_failed"] = Counter(labels)
            raise
        log["last_failed"] = None
        if "decomposition" in labels:
            k = labels.index("decomposition")
            log["last_warm"] = float(problem.loss(starts[k]))
        return state, report

    def evaluate_new(ctx, entry, hint=None, linear=None):
        log["last_failed"] = None
        log["last_warm"] = None
        original_evaluate(ctx, entry, hint, linear)
        sampled = entry.sampled or {}
        separated = bool(sampled.get("separations"))
        record = dict(separated=separated, log_root=bool(sampled.get("log_root")),
                      reason=entry.reason, tokens=len(entry.key),
                      child_losses=sampled.get("child_losses", []),
                      child_search=sampled.get("child_search"),
                      warm=log["last_warm"],
                      score=None if entry.point is None else entry.point.score,
                      nodes=None if entry.point is None else entry.point.complexity)
        if log["last_failed"] is not None:
            (log["families_sep"] if separated else log["families"]).update(log["last_failed"])
        log["entries"].append(record)

    guided.screen = screen
    guided.evaluate_new = evaluate_new
    return log


def quantiles(values):
    values = [v for v in values if v is not None]
    if not values:
        return None
    finite = [v for v in values if np.isfinite(v)]
    q = np.quantile(finite, [0.1, 0.5, 0.9]).tolist() if finite else [None] * 3
    return dict(n=len(values), infinite=len(values) - len(finite), p10=q[0], median=q[1], p90=q[2])


def summarize(log, engine, elapsed):
    entries = log["entries"]
    stats = engine.discovery_stats_
    history = stats["history"]
    sep = [e for e in entries if e["separated"]]
    reasons = Counter(e["reason"] for e in entries if e["reason"])
    sep_reasons = Counter(e["reason"] for e in sep if e["reason"])
    child = [v for e in sep for v in e["child_losses"]]
    seconds = np.diff([0.0] + [h["seconds"] for h in history])
    out = dict(
        batches=len(history), unique=stats["unique"], valid_unique=stats["valid_unique"],
        valid_fraction=stats["valid_unique"] / max(1, stats["unique"]),
        unique_structures=stats["unique_structures"],
        separated=len(sep), separated_valid=sum(1 for e in sep if e["reason"] is None),
        reasons=dict(reasons), separated_reasons=dict(sep_reasons),
        no_finite_start=dict(unseparated=sum(1 for e in entries if not e["separated"]
                                             and e["reason"] == "no finite starting point"),
                             separated=sum(1 for e in sep if e["reason"] == "no finite starting point")),
        invalid_families_unseparated=dict(log["families"]),
        invalid_families_separated=dict(log["families_sep"]),
        child_loss=quantiles(child),
        separated_tokens=quantiles([e["tokens"] for e in sep]),
        warm_start_E=quantiles([e["warm"] for e in sep if e["reason"] is None]),
        best_E=min((e["score"] for e in entries if e["score"] is not None), default=None),
        best_separated_E=min((e["score"] for e in sep if e["score"] is not None), default=None),
        seconds_per_batch=float(np.mean(seconds)) if len(seconds) else None,
        fit_seconds=elapsed, solver_work=engine.discovery_report_["actual"]["solver_work"],
        rejections=stats["rejections"],
        separation_rate=float(np.mean([h.get("separation_rate", 0) for h in history])),
        log_root_rate=float(np.mean([h.get("log_root_rate", 0) for h in history])),
    )
    extra = {k: history[-1].get(k) for k in ("child_search", "head_entropy", "min_room_binds")
             if history and k in history[-1]}
    if extra:
        out["last_batch"] = extra
    return out


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--suite", default="g")
    parser.add_argument("--seed", type=int, default=402)
    parser.add_argument("--arm", default="sep013")
    parser.add_argument("--batches", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=24)
    parser.add_argument("--profile", action="store_true")
    parser.add_argument("--output", default=None)
    args = parser.parse_args(argv)
    torch.set_num_threads(1)
    data = make_dataset(args.suite, args.seed)
    columns = [f"x{j}" for j in range(data["X"].shape[1])]
    X = pd.DataFrame(data["X"], columns=columns)
    order = np.random.default_rng([7, args.seed]).permutation(len(X))
    train = order[: int(0.6 * len(X))]
    options = settings()
    options.update(batch_size=args.batch_size, n_iters=args.batches, unique_budget=None,
                   max_attempts=None)
    log = instrument()
    engine = NSREngine(**options, train_policy=args.arm not in ("frozen", "child_frozen"),
                       random_state=args.seed,
                       neural_config=config_for(args.arm, data["description"]))
    profiler = cProfile.Profile() if args.profile else None
    t0 = time.perf_counter()
    if profiler:
        profiler.enable()
    engine.fit(X.iloc[train], data["y"][train])
    if profiler:
        profiler.disable()
    elapsed = time.perf_counter() - t0
    out = summarize(log, engine, elapsed)
    out.update(arm=args.arm, seed=args.seed, suite=args.suite, rows=len(train))
    if profiler:
        stream = io.StringIO()
        pstats.Stats(profiler, stream=stream).sort_stats("cumulative").print_stats(45)
        out["profile"] = stream.getvalue()
    text = json.dumps(out, indent=1, default=float)
    if args.output:
        Path(args.output).write_text(text)
    print(text if not profiler else json.dumps({k: v for k, v in out.items() if k != "profile"},
                                                indent=1, default=float))
    if profiler:
        print(out["profile"])


if __name__ == "__main__":
    main()
