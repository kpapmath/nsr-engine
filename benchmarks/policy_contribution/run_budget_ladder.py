"""Budget ladder: does the policy's contribution grow when it is allowed to train?

This is the go/no-go experiment for the main sweep's null result.

``run_policy_contribution.py`` finds that the learned policy demonstrably steers
away from useless operators yet does not convert that into held-out accuracy.
One explanation dominates the others: **the policy barely trains.**
``NSREngine._train_one_lambda`` builds a *fresh* ``_GRUPolicy`` for every lambda,
so ``n_iters=60, n_lambda=3`` is not one 180-step policy -- it is three
independent 60-step policies, each seeing ``60 x 48 = 2,880`` sampled
expressions. DSR (Petersen et al. 2021), the method the engine implements,
trains on the order of 2,000 steps at batch 1,000. The main sweep therefore
prices the policy at roughly a thousandth of its reference sample budget.

So this sweep varies the one thing that would settle it, holding everything else
at the main sweep's values:

    n_iters in {60, 250, 1000}          (the main sweep's value, and 4x / 16x it)

and asks whether ΔR² and the distractor-share reduction **grow with budget**.

    * If they grow, the null in the main report is a budget artefact, the effect
      is real, and this tells you the budget needed to demonstrate it.
    * If they stay flat, no sample size will produce a win at this problem size
      and the search for one should stop -- which is just as useful an answer.

Scope is deliberately narrow, because ``n_iters=1000`` costs ~16x a main-sweep
fit: the hard library only (where a policy has something to prune), 10K rows
(the cheap scale -- the main sweep found no scale interaction), medium noise.

Usage:
    python benchmarks/policy_contribution/run_budget_ladder.py
    python benchmarks/policy_contribution/run_budget_ladder.py --iters 60 250
    python benchmarks/policy_contribution/run_budget_ladder.py --quick
"""
from __future__ import annotations

import argparse
import csv
import multiprocessing as mp
import shutil
import sys
import tempfile
import time
from dataclasses import asdict
from pathlib import Path

_HERE = Path(__file__).resolve().parent
_BENCH = _HERE.parent
for _p in (str(_HERE), str(_BENCH), str(_BENCH / "library_comparison")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from run_policy_contribution import (  # noqa: E402
    _DISTRACTORS, _NOISE_LEVELS, _REGIMES, _SEEDS, _STEP_SUBSAMPLE,
    _pool_stats, _worker_init, make_budget,
)

_ITERS = (60, 250, 1000)
_ROWS = 10_000
_REGIME = "hard"
_NOISE_LABEL = "medium"
_METHODS = ("nsr", "random")

# All nine targets are kept. Four of them tie in the main sweep because both
# methods solve them outright; dropping those would be selecting on the outcome,
# and if a larger budget changes their behaviour that is itself a finding.
_RESULTS_DIR = _HERE / "results"

_FIELDNAMES = [
    "equation", "tier", "pretty", "regime", "rows", "noise_label", "noise",
    "n_iters", "method", "seed",
    "test_r2_clean", "test_rmse_clean", "test_r2", "val_rmse",
    # The selected point runs through validation selection, which can rescue a
    # bad pool: it is a max-statistic over the front and therefore insensitive
    # to exactly the distribution shift a policy produces.  `front_best_r2` is
    # the best any point on the front would have scored, so the pair separates
    # "did the search find it" from "did selection pick it".
    "front_best_r2", "front_best_complexity",
    "complexity", "complexity_sympy", "n_front", "fit_seconds", "selected",
    "status", "detail",
    "pool_size", "distractor_share", "best_approx_mse", "mean_pool_complexity",
]


def _front_best(front, split) -> dict:
    """Best clean-target test R2 over *every* point on the front.

    ``select_and_score`` reports the point with the lowest validation RMSE.  If
    the right expression was discovered but validation picked a different one,
    that is a selection failure, not a search failure -- and only this number
    can tell the two apart.  It is a ceiling, not a usable model: nothing may
    select on the test set, which is exactly why it is reported separately and
    never used to choose anything.
    """
    import numpy as np
    from runners import predict_sympy, r2_score

    y = np.asarray(split.get("y_test_clean", split["y_test"]), dtype=np.float64)
    X = split["X_test"]
    best_r2, best_cx = float("-inf"), 0
    for pt in front.points:
        pred = predict_sympy(pt.sympy_expr, X)
        if pred is None:
            continue
        m = np.isfinite(pred) & np.isfinite(y)
        if int(m.sum()) < 2:
            continue
        r2 = r2_score(y[m], pred[m])
        if r2 > best_r2:
            best_r2, best_cx = r2, pt.complexity
    if best_r2 == float("-inf"):
        return dict(front_best_r2=float("nan"), front_best_complexity=0)
    return dict(front_best_r2=best_r2, front_best_complexity=int(best_cx))


def _run_job(eq_name: str, n_iters: int, seed: int, method: str,
             quick: bool) -> dict:
    """One fit at one point on the ladder. Mirrors the main sweep exactly."""
    from common_test import TEST_ROWS, make_split_with_common_test
    from equations import ALL_EQUATIONS
    from nsr_engine import NSREngine
    from runners import engine_kwargs
    from selection import select_and_score

    eq = next(e for e in ALL_EQUATIONS if e.name == eq_name)
    noise = _NOISE_LEVELS[_NOISE_LABEL]
    rows = 2_000 if quick else _ROWS
    test_rows = 20_000 if quick else TEST_ROWS
    split = make_split_with_common_test(
        eq, rows=rows, noise=noise, seed=1000 + seed, test_rows=test_rows
    )
    # The main sweep's budget with exactly one field changed.
    budget = make_budget(_REGIME, quick)
    budget.n_iters = n_iters

    cache_dir = Path(tempfile.mkdtemp(prefix=f"ladder-{eq_name}-{method}-"))
    t0 = time.perf_counter()
    try:
        engine = NSREngine(**engine_kwargs(
            eq, budget, seed=seed, learn=(method == "nsr"),
            engine_overrides={"step_subsample_size": _STEP_SUBSAMPLE,
                              "cache_dir": str(cache_dir)},
        ))
        front = engine.fit(split["X_train"], split["y_train"])
        fit_seconds = time.perf_counter() - t0
        res = select_and_score(
            [(pt.sympy_expr, pt.complexity) for pt in front.points], split,
            equation=eq_name, tier=eq.tier, method=method, seed=seed,
            fit_seconds=fit_seconds,
        )
        rec = asdict(res)
        rec.update(_pool_stats(cache_dir, _REGIMES[_REGIME]))
        rec.update(_front_best(front, split))
    except Exception as exc:
        rec = dict(
            equation=eq_name, tier=eq.tier, method=method, seed=seed,
            test_r2=float("nan"), test_r2_clean=float("nan"),
            test_rmse_clean=float("nan"), val_rmse=float("nan"),
            front_best_r2=float("nan"), front_best_complexity=0,
            complexity=0, complexity_sympy=0, n_front=0,
            fit_seconds=time.perf_counter() - t0, selected="",
            status="error", detail=repr(exc)[:160],
        )
    finally:
        shutil.rmtree(cache_dir, ignore_errors=True)

    rec.update(pretty=eq.pretty, regime=_REGIME, rows=rows,
               noise_label=_NOISE_LABEL, noise=noise, n_iters=n_iters)
    return {k: rec.get(k, "") for k in _FIELDNAMES}


def _job_worker(q, args) -> None:
    _worker_init()
    try:
        rec = _run_job(*args)
    except Exception:
        rec = None
    q.put(rec)


def _load_done(out: Path) -> set[tuple]:
    if not out.exists():
        return set()
    done = set()
    with out.open() as fh:
        for r in csv.DictReader(fh):
            try:
                done.add((r["equation"], int(r["n_iters"]), r["method"],
                          int(r["seed"])))
            except (KeyError, ValueError):
                continue
    return done


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workers", type=int, default=3)
    p.add_argument("--iters", type=int, nargs="*", default=list(_ITERS))
    p.add_argument("--seeds", type=int, nargs="*", default=list(_SEEDS))
    p.add_argument("--quick", action="store_true")
    p.add_argument("--timeout", type=float, default=3600.0,
                   help="Per-fit wall-clock cap. Higher than the main sweep's "
                        "because n_iters=1000 legitimately takes ~16x longer.")
    p.add_argument("--out", type=Path, default=None)
    args = p.parse_args()

    from equations import ALL_EQUATIONS

    out = args.out or (_RESULTS_DIR / ("budget_ladder_pilot.csv" if args.quick
                                       else "budget_ladder.csv"))
    eqs = ALL_EQUATIONS[:2] if args.quick else ALL_EQUATIONS
    iters = [10, 20] if args.quick else args.iters
    seeds = (0,) if args.quick else tuple(args.seeds)

    # Cheapest rung first, so a partial run still answers "is there a trend so
    # far" rather than leaving every rung half-populated.
    jobs = [(eq.name, n, s, m, args.quick)
            for n in sorted(iters)
            for s in seeds
            for eq in eqs
            for m in _METHODS]

    out.parent.mkdir(parents=True, exist_ok=True)
    done = _load_done(out)
    pending = [j for j in jobs if (j[0], j[1], j[3], j[2]) not in done]
    print(f"[ladder] {len(jobs)} jobs, {len(done)} done, {len(pending)} pending, "
          f"iters={sorted(iters)}, {args.workers} workers", flush=True)
    if not pending:
        print("[ladder] nothing to do.")
        return

    meta = {e.name: (e.tier, e.pretty) for e in ALL_EQUATIONS}
    ctx = mp.get_context("spawn")
    write_header = not out.exists()
    t_start = time.perf_counter()
    completed, total = 0, len(pending)
    queue, inflight = list(pending), {}

    with out.open("a", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=_FIELDNAMES)
        if write_header:
            writer.writeheader()
            fh.flush()

        def _emit(rec: dict) -> None:
            nonlocal completed
            writer.writerow(rec)
            fh.flush()
            completed += 1
            el = time.perf_counter() - t_start
            eta = (el / completed) * (total - completed)
            r2 = rec["test_r2_clean"]
            r2s = f"{r2:6.3f}" if isinstance(r2, float) and r2 == r2 else "   nan"
            print(f"[{completed:>3}/{total}] {str(rec['equation']):<22}"
                  f"iters={rec['n_iters']:<5}{str(rec['method']):<7}"
                  f"seed={rec['seed']} R2={r2s} t={rec['fit_seconds']:>6.1f}s "
                  f"{rec['status']:<7}| elapsed={el/60:5.1f}m eta={eta/60:5.1f}m",
                  flush=True)

        while queue or inflight:
            while queue and len(inflight) < args.workers:
                job = queue.pop(0)
                q = ctx.Queue()
                proc = ctx.Process(target=_job_worker, args=(q, job), daemon=True)
                proc.start()
                inflight[proc] = [time.time() + args.timeout, job, q]
            time.sleep(0.5)
            for proc in list(inflight):
                deadline, job, q = inflight[proc]
                if proc.is_alive() and time.time() > deadline:
                    proc.terminate(); proc.join(3)
                    if proc.is_alive():
                        proc.kill(); proc.join()
                    del inflight[proc]
                    tier, pretty = meta.get(job[0], ("", ""))
                    _emit({**{k: "" for k in _FIELDNAMES},
                           "equation": job[0], "tier": tier, "pretty": pretty,
                           "regime": _REGIME, "rows": _ROWS,
                           "noise_label": _NOISE_LABEL,
                           "noise": _NOISE_LEVELS[_NOISE_LABEL],
                           "n_iters": job[1], "method": job[3], "seed": job[2],
                           "test_r2_clean": float("nan"),
                           "fit_seconds": float("nan"),
                           "status": "timeout", "detail": "wall clock"})
                elif not proc.is_alive():
                    proc.join()
                    try:
                        rec = q.get(timeout=10)
                    except Exception:
                        rec = None
                    del inflight[proc]
                    if rec is None:
                        tier, pretty = meta.get(job[0], ("", ""))
                        rec = {**{k: "" for k in _FIELDNAMES},
                               "equation": job[0], "tier": tier, "pretty": pretty,
                               "regime": _REGIME, "rows": _ROWS,
                               "noise_label": _NOISE_LABEL,
                               "noise": _NOISE_LEVELS[_NOISE_LABEL],
                               "n_iters": job[1], "method": job[3],
                               "seed": job[2], "test_r2_clean": float("nan"),
                               "fit_seconds": float("nan"),
                               "status": "error", "detail": "no result"}
                    _emit(rec)

    print(f"[ladder] done in {(time.perf_counter()-t_start)/60:.1f} min -> {out}",
          flush=True)


if __name__ == "__main__":
    main()
