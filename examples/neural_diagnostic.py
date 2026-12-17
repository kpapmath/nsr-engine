"""Stage 1 diagnostic: is the bottleneck structure discovery or coefficient fitting?

    python examples/neural_diagnostic.py --smoke --output diag_smoke.json
    python examples/neural_diagnostic.py --target-structures 300 --output diag_full.json
    python examples/neural_diagnostic.py --replay records.jsonl --csv data.csv --target y

New structures are sampled, without replacement by canonical structure, from
a frozen 0.11.0 hierarchical policy (the policy is never changed here). Each
valid structure is first fitted exactly as 0.11.0 screens it, which decides
the 0.11.0 archive (members and discarded). The same structures are then
refitted on the identical fitting rows with increasingly generous budgets,
by the frozen 0.11.0 solver and by the upgraded progressive solver. A
structure's reference loss is its best loss over every fit. Structures that
0.11.0 rejected only because no default start was finite are refitted with
data-scaled starts. Proven invalid domains are counted apart from optimizer
failures. Only training rows are used: there are no test labels here.
"""

from __future__ import annotations

import argparse
import json
import math
import platform
import runpy
import time
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import torch

import nsr_engine
from nsr_engine import NSREngine
from nsr_engine._neural_policy import PrefixPolicy
from nsr_engine._structure import fingerprint
from nsr_engine.discovery import _archive, _candidate, prepare
from nsr_engine.domain import INVALID, analyze
from nsr_engine.freeconst import FitStats, fit_theta
from nsr_engine.progressive import Problem, advance, scaled_starts, screen

ARMS = runpy.run_path(str(Path(__file__).with_name("neural_arms.py")))
WORK = ("residual_evaluations", "jacobian_evaluations")


def spearman(a, b) -> float | None:
    a, b = np.asarray(a, float), np.asarray(b, float)
    if len(a) < 3:
        return None
    ra = pd.Series(a).rank().to_numpy()
    rb = pd.Series(b).rank().to_numpy()
    if ra.std() == 0 or rb.std() == 0:
        return None
    return float(np.corrcoef(ra, rb)[0, 1])


def front(items, losses):
    """Pareto front (indices) on (nodes, loss): lower is better in both."""
    order = sorted(range(len(items)), key=lambda i: (items[i]["nodes"], losses[i]))
    best, out = math.inf, []
    for i in order:
        if losses[i] < best:
            best = losses[i]
            out.append(i)
    return out


def band_minima(items, losses, edges):
    out = {}
    for lo, hi in zip(edges[:-1], edges[1:]):
        values = [l for it, l in zip(items, losses) if lo <= it["nodes"] < hi and np.isfinite(l)]
        out[f"{lo}-{hi - 1}"] = min(values) if values else None
    return out


def engine_for(base, seed):
    return NSREngine(**base, random_state=seed, train_policy=False)


def sample_structures(engine, X, y, target, max_batches, seed):
    """Frozen-policy samples until ``target`` valid unique structures."""
    X, matrix, y, features = prepare(engine, X, y)
    arrays = dict(zip(features, matrix.T))
    lib = engine._library(features, torch.device("cpu"))
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        policy = PrefixPolicy(lib, engine.embed_dim, engine.hidden_dim, True)
    generator = torch.Generator().manual_seed(seed)
    arity = {op: 2 for op in engine.binary_ops} | {op: 1 for op in engine.unary_ops}
    seen, valid, rejected = set(), [], []
    reasons = Counter()
    attempts = 0
    stats = engine.const_fit_stats_
    stats.extra.update(evaluations=0)
    for _ in range(max_batches):
        if len(valid) >= target:
            break
        trace = policy.sample(engine.batch_size, engine.max_len, engine.max_depth,
                              engine.search_max_free_consts, generator)
        for key in trace.tokens:
            attempts += 1
            fp = fingerprint(key, arity)
            if fp in seen:
                continue
            seen.add(fp)
            item = dict(key=key, fingerprint=fp, attempt=attempts)
            before = stats.extra.get("evaluations", 0)
            t0 = time.perf_counter()
            try:
                point = _candidate(engine, key, arrays, X, y, attempts)
                item.update(nodes=point.complexity, screen=point.score, theta=list(point.theta),
                            n_params=point.n_free_consts, point=point)
                valid.append(item)
            except (ValueError, ArithmeticError, TimeoutError, RecursionError, TypeError) as exc:
                reason = str(exc) if isinstance(exc, ValueError) else type(exc).__name__
                status = analyze(key, arrays, len(y), arity, engine.pow_domain).status \
                    if engine._compile(key) is not None else "unparsed"
                category = ("domain_invalid" if status == INVALID else
                            "start_failure" if "starting point" in reason else
                            "size_or_export" if reason in ("node_cap", "unstable_serialization",
                                                           "serialization_parity",
                                                           "serialization_length", "export_domain")
                            else "other")
                reasons[f"{category}:{reason}"] += 1
                item.update(reason=reason, category=category)
                rejected.append(item)
            item["screen_work"] = 2 * (stats.extra.get("evaluations", 0) - before)
            item["screen_seconds"] = time.perf_counter() - t0
    return dict(X=X, y=y, arrays=arrays, features=features, valid=valid, rejected=rejected,
                attempts=attempts, reasons=dict(reasons), arity=arity)


def baseline_fit(engine, item, arrays, y, nfev, stats):
    program = engine._compile(item["key"])
    m = program.n_params
    if not m:
        return item["screen"], np.zeros(0)
    starts = engine._starts(item["key"], m) + [np.full(m, c) for c in engine.const_screen_starts]
    theta, loss, _ = fit_theta(program, arrays, y, starts=starts, affine=False,
                               objective="max_abs_relative", constant_fit="relative_slp",
                               max_nfev=nfev, n_solve=2, active_rows=engine.const_fit_rows,
                               seed=engine.random_state, stats=stats)
    return loss, theta


def upgraded_ladder(engine, item, arrays, y, ladder, stats, scaled=True):
    """Cumulative iterations: the state is resumed, never restarted."""
    program = engine._compile(item["key"])
    m = program.n_params
    if not m:
        return {it: item.get("screen", math.inf) for it in ladder}, None
    problem = Problem(program, arrays, y, stats=stats, active_rows=engine.const_fit_rows,
                      seed=engine.random_state)
    starts = engine._starts(item["key"], m) + [np.full(m, c) for c in engine.const_screen_starts]
    labels = ["default"] * len(starts)
    if scaled:
        extra = scaled_starts(program, arrays, y)
        starts += extra
        labels += ["scaled"] * len(extra)
    state, report = screen(problem, starts, iterations=ladder[0], multistart=2, ls_nfev=20,
                           labels=labels)
    out = {ladder[0]: state.loss}
    done = ladder[0]
    for it in ladder[1:]:
        state = advance(problem, state, it - done)
        done = it
        out[it] = state.loss
    return out, report


def run(dataset, X, y, seed, base, target, ladder_baseline, ladder_upgraded, max_batches):
    indices = ARMS["split"](X, seed)
    train = indices[0]
    engine = engine_for(base, seed)
    t0 = time.perf_counter()
    sampled = sample_structures(engine, X.iloc[train], y[train], target, max_batches, seed)
    arrays, yt = sampled["arrays"], sampled["y"]
    valid = sampled["valid"]
    archive = _archive([it["point"] for it in valid])
    members = {id(p) for p in archive}
    for it in valid:
        it["archive_member"] = id(it["point"]) in members
    result = dict(dataset=dataset, seed=seed, attempts=sampled["attempts"],
                  valid_unique=len(valid), rejected_unique=len(sampled["rejected"]),
                  rejection_reasons=sampled["reasons"], target_structures=target,
                  shortfall=max(0, target - len(valid)), sampling_seconds=time.perf_counter() - t0)
    solvers = {}
    for name, nfev in (("baseline", n) for n in ladder_baseline):
        stats = FitStats()
        t1 = time.perf_counter()
        losses = []
        for it in valid:
            try:
                losses.append(baseline_fit(engine, it, arrays, yt, nfev, stats)[0])
            except ValueError:
                losses.append(math.inf)
        solvers[f"baseline_nfev{nfev}"] = dict(losses=losses, seconds=time.perf_counter() - t1,
                                               work=2 * stats.extra.get("evaluations", 0))
    stats = FitStats()
    t1 = time.perf_counter()
    ladders = []
    for it in valid:
        try:
            ladders.append(upgraded_ladder(engine, it, arrays, yt, ladder_upgraded, stats)[0])
        except ValueError:
            ladders.append({k: math.inf for k in ladder_upgraded})
    elapsed = time.perf_counter() - t1
    for k in ladder_upgraded:
        solvers[f"upgraded_it{k}"] = dict(losses=[l[k] for l in ladders],
                                          seconds=elapsed if k == ladder_upgraded[-1] else None,
                                          work=sum(stats.extra.get(w, 0) for w in WORK)
                                          if k == ladder_upgraded[-1] else None)
    screen_losses = [it["screen"] for it in valid]
    reference = [min([screen_losses[i]] + [s["losses"][i] for s in solvers.values()])
                 for i in range(len(valid))]
    n = len(valid)
    top = max(1, n // 10)
    ref_top = set(np.argsort(reference, kind="stable")[:top])
    sizes = [it["nodes"] for it in valid]
    edges = sorted(set(int(v) for v in np.quantile(sizes, [0, .25, .5, .75, 1]))) if n else [0, 1]
    edges[-1] += 1
    ref_front = set(front(valid, reference))
    screen_front = set(front(valid, screen_losses))
    archive_idx = {i for i, it in enumerate(valid) if it["archive_member"]}
    deciles = np.digitize(screen_losses, np.quantile(screen_losses, np.linspace(.1, .9, 9))) \
        if n else []
    per_solver = {}
    for name, s in solvers.items():
        losses = s["losses"]
        finite = [l for l in losses if np.isfinite(l)]
        solver_top = set(np.argsort(losses, kind="stable")[:top])
        improvement = [screen_losses[i] - losses[i] for i in range(n) if np.isfinite(losses[i])]
        per_solver[name] = dict(
            quantiles=[float(q) for q in np.quantile(finite, [0, .1, .25, .5, .75, .9])] if finite else None,
            spearman_vs_screen=spearman(screen_losses, losses),
            top_decile_recall_of_reference=len(solver_top & ref_top) / top if n else None,
            improved_fraction=float(np.mean([d > 1e-12 for d in improvement])) if improvement else None,
            median_improvement=float(np.median(improvement)) if improvement else None,
            front_size=len(front(valid, losses)),
            best_by_size_band=band_minima(valid, losses, edges),
            work=s["work"], seconds=s["seconds"],
            improvement_by_screen_decile={int(d): float(np.median([screen_losses[i] - losses[i]
                                                                   for i in range(n) if deciles[i] == d]))
                                          for d in sorted(set(deciles))},
        )
    recovered_winners = sorted(ref_front - screen_front)
    # Start failures: rejected only because no default start was finite.
    failures = [it for it in sampled["rejected"] if it.get("category") == "start_failure"]
    recovered = []
    stats = FitStats()
    for it in failures:
        try:
            losses, report = upgraded_ladder(engine, it, arrays, yt, ladder_upgraded, stats)
            recovered.append(dict(key=list(it["key"]), loss=losses[ladder_upgraded[-1]],
                                  winner=report["winner"]))
        except ValueError:
            pass
    best_ref = min(reference) if reference else None
    result.update(
        screen=dict(quantiles=[float(q) for q in np.quantile(screen_losses, [0, .1, .25, .5, .75, .9])]
                    if n else None, best_by_size_band=band_minima(valid, screen_losses, edges),
                    front_size=len(screen_front),
                    work=int(sum(it["screen_work"] for it in valid))),
        size_bands=edges, archive_members=len(archive_idx),
        reference_top_decile_size=top,
        screen_top_decile_recall=len(set(np.argsort(screen_losses, kind="stable")[:top]) & ref_top) / top
        if n else None,
        spearman_screen_vs_reference=spearman(screen_losses, reference),
        reference_front_size=len(ref_front),
        recovered_winners=[dict(key=list(valid[i]["key"]), nodes=valid[i]["nodes"],
                                screen=screen_losses[i], reference=reference[i],
                                archive_member=valid[i]["archive_member"]) for i in recovered_winners],
        recovered_winners_discarded_by_archive=sum(1 for i in recovered_winners if i not in archive_idx),
        best_feasible=dict(screen=min(screen_losses) if n else None, reference=best_ref,
                           archive_best_screen=min(p.score for p in archive) if archive else None),
        solvers=per_solver,
        start_failures=dict(count=len(failures), recovered=len(recovered),
                            recovered_details=recovered[:50],
                            recovered_below_best_screen=sum(1 for r in recovered
                                                            if n and r["loss"] < min(screen_losses)),
                            work=sum(stats.extra.get(w, 0) for w in WORK)),
        seconds=time.perf_counter() - t0,
    )
    return result


def verdict(results):
    rho = [r["spearman_screen_vs_reference"] for r in results if r["spearman_screen_vs_reference"]]
    recall = [r["screen_top_decile_recall"] for r in results if r["screen_top_decile_recall"] is not None]
    gains = [r["best_feasible"]["screen"] - r["best_feasible"]["reference"] for r in results
             if r["best_feasible"]["screen"] is not None]
    relative = [(r["best_feasible"]["screen"] - r["best_feasible"]["reference"])
                / r["best_feasible"]["screen"] for r in results if r["best_feasible"]["screen"]]
    recovered = sum(len(r["recovered_winners"]) for r in results)
    summary = dict(median_spearman=float(np.median(rho)) if rho else None,
                   median_top_decile_recall=float(np.median(recall)) if recall else None,
                   median_best_gain=float(np.median(gains)) if gains else None,
                   median_relative_best_gain=float(np.median(relative)) if relative else None,
                   recovered_winners=recovered)
    fitting = (summary["median_relative_best_gain"] or 0) > 0.1 or \
        (summary["median_top_decile_recall"] or 1) < 0.6
    summary["supports"] = ("more compute in coefficient fitting" if fitting else
                           "more compute in structural discovery")
    summary["rule"] = ("fitting if refits lower the best feasible loss by >10% (median relative) or "
                       "the screen recovers <60% of the reference top decile; else structure")
    return summary


def replay_mode(args):
    from nsr_engine.recorder import load, replay

    header, records = load(args.replay)
    frame = pd.read_csv(args.csv)
    y = frame.pop(args.target).to_numpy(dtype=float)
    out = replay(records, frame[header["columns"]].to_numpy(dtype=float), y, header=header,
                 pow_domain=header.get("pow_domain", "abs"))
    worst = max((abs(r["replayed"] - r["recorded"]) for r in out
                 if isinstance(r["recorded"], float)), default=0.0)
    print(json.dumps(dict(replayed=len(out), max_abs_difference=worst), indent=1))


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--seeds", nargs="+", type=int)
    parser.add_argument("--target-structures", type=int)
    parser.add_argument("--datasets", nargs="+")
    parser.add_argument("--rows", type=int)
    parser.add_argument("--max-len", type=int)
    parser.add_argument("--output", type=Path, default=Path("neural_diagnostic.json"))
    parser.add_argument("--replay", type=Path)
    parser.add_argument("--csv", type=Path)
    parser.add_argument("--target")
    args = parser.parse_args()
    if args.replay:
        return replay_mode(args)
    torch.set_num_threads(1)
    smoke = args.smoke
    seeds = args.seeds or ([42] if smoke else [11, 23, 37])
    target = args.target_structures or (40 if smoke else 300)
    base = ARMS["settings"](smoke)
    if args.max_len:
        base.update(max_len=args.max_len)
    ladder_baseline = (9, 30, 100) if smoke else (13, 30, 100, 300)
    ladder_upgraded = (2, 10, 30) if smoke else (2, 10, 30, 100)
    datasets = args.datasets or (["wave"] if smoke else ["wave", "surface"])
    results = []
    started = time.perf_counter()
    for name in datasets:
        X, y = ARMS["synthetic"](name, args.rows or (96 if smoke else 400))
        for seed in seeds:
            r = run(name, X, y, seed, base, target, ladder_baseline, ladder_upgraded,
                    max_batches=200 if smoke else 2000)
            results.append(r)
            print(name, seed, dict(valid=r["valid_unique"], shortfall=r["shortfall"],
                                   rho=r["spearman_screen_vs_reference"],
                                   recall=r["screen_top_decile_recall"],
                                   best=r["best_feasible"], recovered=len(r["recovered_winners"]),
                                   start_failures=r["start_failures"]["count"],
                                   start_recovered=r["start_failures"]["recovered"],
                                   seconds=round(r["seconds"], 1)), flush=True)
    report = dict(mode="smoke" if smoke else "full", seeds=seeds, datasets=datasets,
                  settings=base, ladder_baseline=ladder_baseline, ladder_upgraded=ladder_upgraded,
                  policy="frozen 0.11.0 hierarchical PrefixPolicy, sampled without replacement "
                         "by canonical structure",
                  versions=dict(nsr_engine=nsr_engine.__version__, torch=torch.__version__,
                                numpy=np.__version__, python=platform.python_version()),
                  results=results, verdict=verdict(results),
                  wall_seconds=time.perf_counter() - started)
    print(json.dumps(report["verdict"], indent=1))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=1, default=str) + "\n")


if __name__ == "__main__":
    main()
