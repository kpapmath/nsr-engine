"""Policy-contribution benchmark: what the learned policy buys, at 10K and 10M rows.

This sweep isolates a single question: **how much of NSR's accuracy comes from
the learned GRU policy rather than from the rest of the machinery**, and does
the answer change when the dataset grows by three orders of magnitude?

The control is the one used throughout this repo: ``Random`` is the *same*
``NSREngine`` with ``lr=0.0``, so its policy stays frozen at random
initialisation.  Identical grammar, identical sampler, identical exact-scoring
and Pareto machinery, identical seeds, identical splits -- only the learning
rate differs.  Every reported gap is therefore attributable to learning alone.

Two axes are crossed with that ablation:

* **Scale** -- 10,000 rows vs 10,000,000 rows (a 1000x jump).  Above
  ``step_subsample_size`` the engine stops scoring rewards on the whole training
  split and draws a fresh random subsample each REINFORCE iteration, so the two
  scales exercise genuinely different reward paths (see ``_STEP_SUBSAMPLE``).
* **Search space** -- ``standard`` (each target's minimal operator library) vs
  ``hard`` (the same library plus six *distractor* unary operators that no
  target needs).  Distractors inflate the grammar's branching factor without
  changing what is representable, which is the regime where a learned policy
  has something to prune and blind sampling has something to waste.

Crossing them is the point: prior sweeps in this repo established that NSR beats
Random on a hard space at 20k rows, but left open whether that edge is a
small-data artefact.  Here the same ablation runs at both ends of the scale.

Grid: 9 formulas x 2 regimes x 2 scales x 3 noise levels x 5 seeds x 2 methods =
1,080 fits.  Results stream to ``results/policy_contribution.csv``
and the sweep is fully resumable -- re-run it and finished cells are skipped.

**Every fit is scored on the same held-out test set** (``common_test``): 2,000,000
rows that depend on the formula and the noise level alone, never on the seed or
the training size.  ``equations.make_split`` would instead carve a test split out
of each cell's own draw, which is fine within a cell but fatal across the scale
axis -- the 10K condition would be measured on 2,000 rows and the 10M condition
on 2,000,000 *different* ones, so a cross-scale difference would partly be a
difference in the yardstick.  The headline metric is ``test_r2_clean``, scored
against the noise-free target: its ceiling is 1.0 at any noise level, whereas
R2 against the noisy target cannot exceed 1/(1+noise^2) (= 0.9975 here).

Beyond test R2, each row carries **search diagnostics** recovered from the
engine's own candidate cache (``pool_size``, ``distractor_share``,
``best_approx_mse``): they are what turns "NSR won" into an explanation of *why*.

Usage:
    python benchmarks/policy_contribution/run_policy_contribution.py
    python benchmarks/policy_contribution/run_policy_contribution.py --workers 3
    python benchmarks/policy_contribution/run_policy_contribution.py --quick
"""
from __future__ import annotations

import argparse
import csv
import json
import multiprocessing as mp
import os
import shutil
import sys
import tempfile
import time
from dataclasses import asdict
from pathlib import Path

_HERE = Path(__file__).resolve().parent
_BENCH = _HERE.parent
# ``library_comparison`` holds the shared held-out test set and the scoring
# helper that reports it; both are reused verbatim rather than reimplemented.
for _p in (str(_BENCH), str(_BENCH / "library_comparison")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

# --- the experimental grid -------------------------------------------------

# 10K is the "small data" end most SR papers report; 10M is three orders of
# magnitude up and past every internal threshold the engine has.
_SCALES = (10_000, 10_000_000)

# Distractors for the hard regime.  None is required by any target (they need
# only square/abs/log/sin/exp/sqrt), so they enlarge the search space without
# changing which formulas are reachable.  Same list as run_nsr_beats_random.py,
# kept here so this benchmark is self-contained and cannot drift with it.  The
# exponential-growth ops (exp/sinh/cosh) are deliberately excluded: they mostly
# yield overflow-masked NaNs that make exact scoring pathologically slow without
# contributing usable structure.
_DISTRACTORS = ("cos", "tanh", "arctan", "cube", "reciprocal", "sign")
_REGIMES: dict[str, tuple[str, ...]] = {"standard": (), "hard": _DISTRACTORS}

_SEEDS = (0, 1, 2, 3, 4)
_METHODS = ("nsr", "random")

# Three noise levels, matching `run_nsr_beats_random.py` and
# `library_comparison/run_scale_comparison.py` so results line up with both.
# Noise is not the variable under study, but covering it (a) triples the paired
# cells per cell of the scale x regime cross and (b) lets this report show the
# per-noise breakdown that the 20k sweep's pooled p-value hid (see the report's
# section on that sweep).
_NOISE_LEVELS = {"low": 0.01, "medium": 0.05, "high": 0.15}

# Rows drawn per REINFORCE iteration once the training split exceeds this.  At
# 10K rows the split is 6,000, so this is inactive and the engine scores rewards
# on every row; at 10M it is 6,000,000 and each iteration sees a fresh draw of
# this size.  The value is a property of the *shared* budget -- NSR and Random
# get the same one -- so it never confounds the ablation, only the cross-scale
# reading.  Matched to `library_comparison/budget.py`'s `nsr_step_subsample` at
# 10M so the NSR arms of the two sweeps see the same reward sample size.
_STEP_SUBSAMPLE = 50_000

_RESULTS_DIR = _HERE / "results"

_FIELDNAMES = [
    "equation", "tier", "pretty", "n_features", "regime", "rows", "method",
    "noise_label", "noise", "seed",
    # Scored on the SHARED test set (see common_test): identical rows for every
    # method, seed and row count, so a 10K-vs-10M difference is a difference in
    # the models and not in the yardstick.  ``*_clean`` is against the noise-free
    # target, so its ceiling is 1.0 rather than 1/(1+noise^2).
    "test_r2_clean", "test_rmse_clean", "test_r2", "test_rmse", "val_rmse",
    "test_rows", "test_seed",
    "complexity", "complexity_sympy", "n_front", "fit_seconds", "selected",
    "status", "detail",
    "pool_size", "distractor_share", "best_approx_mse", "mean_pool_complexity",
]

# A cell counts as done when this key is already in the CSV.
_KEY = ("equation", "regime", "rows", "noise_label", "method", "seed")


def make_budget(regime: str, quick: bool):
    """Shared search budget; only ``distractors`` varies across regimes.

    NSR and Random receive this object unchanged -- the runner toggles nothing
    but ``lr``.  Values match the validated 20k policy sweep so results here are
    comparable with ``REPORT_nsr_beats_random.md``.
    """
    from runners import Budget

    distractors = _REGIMES[regime]
    if quick:
        return Budget(
            n_iters=10, n_lambda=2, batch_size=24, max_len=11,
            hidden_dim=32, embed_dim=12, prefilter_per_complexity=3,
            exact_prefilter_multiple=3, distractors=distractors,
        )
    return Budget(
        n_iters=60,
        n_lambda=3,
        batch_size=48,
        max_len=12,
        hidden_dim=64,
        embed_dim=24,
        prefilter_per_complexity=4,
        exact_prefilter_multiple=3,
        distractors=distractors,
    )


# ---------------------------------------------------------------------------
# Search diagnostics recovered from the engine's candidate cache
# ---------------------------------------------------------------------------
def _pool_stats(cache_dir: Path, distractors: tuple[str, ...]) -> dict:
    """Summarise the candidate pool the search actually discovered.

    ``NSREngine`` writes every lambda's discovered candidates to ``cache_dir``
    as JSON (tokens + complexity + approximate score).  Pointing it at a fresh
    per-fit directory turns that cache into a read-out of the search itself,
    with no engine changes and no effect on the fit: the directory starts empty,
    so nothing is ever loaded back.

    Returns:
        pool_size: unique valid expressions discovered across all lambdas.
        distractor_share: fraction of them containing >=1 distractor operator.
            This is the mechanism the hard regime is built to expose -- a policy
            that learns to avoid useless operators should drive it down.  Note
            the pool is *deduplicated*, so it measures the breadth of distinct
            distractor-bearing expressions explored, not the raw sample rate.
        best_approx_mse: best subsampled training score reached during search
            (the signal the policy optimises, before exact re-scoring).
        mean_pool_complexity: mean node count of the discovered expressions.
    """
    empty = dict(pool_size=0, distractor_share=float("nan"),
                 best_approx_mse=float("nan"), mean_pool_complexity=float("nan"))
    if not cache_dir.exists():
        return empty

    pool: dict[tuple, tuple[int, float]] = {}
    for path in sorted(cache_dir.glob("*.json")):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            continue
        for entry in data.get("candidates", []):
            key = tuple(entry.get("tokens", ()))
            if not key:
                continue
            try:
                comp = int(entry["complexity"])
                mse = float(entry["approx_mse"])
            except (KeyError, TypeError, ValueError):
                continue
            # Same de-dup rule the engine uses when pooling across lambdas.
            if key not in pool or mse < pool[key][1]:
                pool[key] = (comp, mse)

    if not pool:
        return empty

    dset = set(distractors)
    n_with = sum(1 for toks in pool if dset.intersection(toks))
    scores = [m for _, m in pool.values()]
    finite = [m for m in scores if m == m and m != float("inf")]
    return dict(
        pool_size=len(pool),
        distractor_share=(n_with / len(pool)) if dset else float("nan"),
        best_approx_mse=min(finite) if finite else float("nan"),
        mean_pool_complexity=sum(c for c, _ in pool.values()) / len(pool),
    )


# ---------------------------------------------------------------------------
# One job
# ---------------------------------------------------------------------------
def _worker_init() -> None:
    """Pin each worker to one thread so N workers don't oversubscribe the box."""
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        os.environ[var] = "1"
    try:
        import torch
        torch.set_num_threads(1)
    except Exception:
        pass


def _run_job(eq_name: str, regime: str, rows: int, noise_label: str, seed: int,
             method: str, quick: bool) -> dict:
    """Fit one method on one (formula, regime, scale, seed) cell.

    Equations carry un-picklable lambdas, so the child rebuilds the Equation
    from its name rather than receiving the object.
    """
    from common_test import TEST_ROWS, make_split_with_common_test
    from equations import ALL_EQUATIONS
    from nsr_engine import NSREngine
    from runners import engine_kwargs
    from selection import select_and_score

    eq = next(e for e in ALL_EQUATIONS if e.name == eq_name)
    noise = _NOISE_LEVELS[noise_label]
    # Train/val come from this cell's own draw, keyed on (formula, scale, seed),
    # so NSR and Random -- and both regimes -- fit exactly the same data.  The
    # test set does NOT: it is a pure function of (formula, noise), identical at
    # 10K and 10M rows and across every seed.  Without that, the 10K condition
    # would be scored on 2,000 rows and the 10M condition on 2,000,000 different
    # ones, and any cross-scale difference would be confounded by the yardstick.
    test_rows = 20_000 if quick else TEST_ROWS
    split = make_split_with_common_test(
        eq, rows=rows, noise=noise, seed=1000 + seed, test_rows=test_rows
    )
    budget = make_budget(regime, quick)

    cache_dir = Path(tempfile.mkdtemp(prefix=f"nsrpool-{eq_name}-{method}-"))
    t0 = time.perf_counter()
    try:
        # The engine is built by ``runners.engine_kwargs`` -- the same single
        # definition the 20k sweeps use -- so "NSR and Random differ only in lr"
        # stays true by construction rather than by duplication here.
        engine = NSREngine(**engine_kwargs(
            eq, budget, seed=seed, learn=(method == "nsr"),
            engine_overrides={
                "step_subsample_size": _STEP_SUBSAMPLE,
                "cache_dir": str(cache_dir),
            },
        ))
        front = engine.fit(split["X_train"], split["y_train"])
        fit_seconds = time.perf_counter() - t0
        res = select_and_score(
            [(pt.sympy_expr, pt.complexity) for pt in front.points], split,
            equation=eq_name, tier=eq.tier, method=method, seed=seed,
            fit_seconds=fit_seconds,
        )
        rec = asdict(res)
        rec.update(_pool_stats(cache_dir, _REGIMES[regime]))
    except Exception as exc:  # never let one fit kill the sweep
        rec = dict(
            equation=eq_name, tier=eq.tier, method=method, seed=seed,
            test_r2=float("nan"), test_rmse=float("nan"), val_rmse=float("nan"),
            test_r2_clean=float("nan"), test_rmse_clean=float("nan"),
            complexity=0, complexity_sympy=0, n_front=0,
            fit_seconds=time.perf_counter() - t0,
            selected="", status="error", detail=repr(exc)[:160],
        )
    finally:
        shutil.rmtree(cache_dir, ignore_errors=True)

    rec.setdefault("test_rows", split.get("test_rows", test_rows))
    rec.setdefault("test_seed", split.get("test_seed", ""))

    rec.update(pretty=eq.pretty, n_features=eq.n_features, regime=regime,
               rows=rows, noise_label=noise_label, noise=noise)
    return {k: rec.get(k, "") for k in _FIELDNAMES}


def _job_worker(q, args) -> None:
    """Child entry point: run one fit and post the flat record.

    Each job gets its own process so the parent can hard-kill a hung fit without
    poisoning a shared worker -- the failure mode that froze earlier sweeps under
    ``ProcessPoolExecutor``, where a stuck fit could not be cancelled.
    """
    _worker_init()
    try:
        rec = _run_job(*args)
    except Exception:  # parent falls back to an error record
        rec = None
    q.put(rec)


def _flat_record(args, tier: str, pretty: str, n_features: int,
                 status: str, detail: str) -> dict:
    """A well-formed CSV row for a job that never returned a result."""
    eq_name, regime, rows, noise_label, seed, method, _quick = args
    rec = dict(
        equation=eq_name, tier=tier, pretty=pretty, n_features=n_features,
        regime=regime, rows=rows, method=method, noise_label=noise_label,
        noise=_NOISE_LEVELS[noise_label], seed=seed,
        test_r2=float("nan"), test_rmse=float("nan"), val_rmse=float("nan"),
        test_r2_clean=float("nan"), test_rmse_clean=float("nan"),
        test_rows="", test_seed="",
        complexity=0, complexity_sympy=0, n_front=0,
        fit_seconds=float("nan"), selected="",
        status=status, detail=detail, pool_size=0,
        distractor_share=float("nan"), best_approx_mse=float("nan"),
        mean_pool_complexity=float("nan"),
    )
    return {k: rec.get(k, "") for k in _FIELDNAMES}


# ---------------------------------------------------------------------------
# Grid + driver
# ---------------------------------------------------------------------------
def _load_done(out: Path) -> set[tuple]:
    if not out.exists():
        return set()
    done = set()
    with out.open() as fh:
        for r in csv.DictReader(fh):
            try:
                done.add((r["equation"], r["regime"], int(r["rows"]),
                          r["noise_label"], r["method"], int(r["seed"])))
            except (KeyError, ValueError):
                continue
    return done


def _build_jobs(quick: bool):
    from equations import ALL_EQUATIONS

    if quick:
        # One formula per tier, one seed, both regimes, a small and a merely
        # large scale -- proves the wiring (incl. pool read-out) end to end.
        eqs, seen = [], set()
        for e in ALL_EQUATIONS:
            if e.tier not in seen:
                eqs.append(e)
                seen.add(e.tier)
        seeds, scales = (0,), (2_000, 200_000)
        noises = ("medium",)
    else:
        eqs, seeds, scales = ALL_EQUATIONS, _SEEDS, _SCALES
        noises = tuple(_NOISE_LEVELS)

    # Ordered so the cheap scale finishes first, and within it the noise level
    # the earlier single-noise run used: a partial sweep is then still a
    # complete experiment for some cell rather than a scattering of half-filled
    # ones.
    return [
        (eq.name, regime, rows, nl, seed, method, quick)
        for rows in scales
        for nl in sorted(noises, key=lambda v: v != "medium")
        for regime in _REGIMES
        for seed in seeds
        for eq in eqs
        for method in _METHODS
    ]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workers", type=int, default=3,
                   help="Concurrent fits. Each is single-threaded; leave a core "
                        "free on a 4-core box.")
    p.add_argument("--quick", action="store_true",
                   help="Tiny pilot grid (3 formulas x 1 seed x 2 regimes x 2 "
                        "small scales x 2 methods = 24 fits).")
    p.add_argument("--timeout", type=float, default=1200.0,
                   help="Hard wall-clock limit per fit (s). Exceeding it kills "
                        "the child and records status='timeout', so one "
                        "pathological cell can never freeze the sweep. Set well "
                        "above the ~30-90s a legitimate fit takes at either "
                        "scale, so only true hangs are cut.")
    p.add_argument("--rows", type=int, nargs="*", default=None,
                   help="Restrict to these row counts (e.g. --rows 10000).")
    p.add_argument("--noise", nargs="*", default=None,
                   choices=tuple(_NOISE_LEVELS),
                   help="Restrict to these noise levels (e.g. --noise low high).")
    p.add_argument("--out", type=Path, default=None)
    args = p.parse_args()

    out = args.out or (
        _RESULTS_DIR / ("policy_contribution_pilot.csv" if args.quick
                        else "policy_contribution.csv")
    )
    jobs = _build_jobs(args.quick)
    if args.rows:
        keep = set(args.rows)
        jobs = [j for j in jobs if j[2] in keep]
    if args.noise:
        keep_n = set(args.noise)
        jobs = [j for j in jobs if j[3] in keep_n]

    out.parent.mkdir(parents=True, exist_ok=True)
    done = _load_done(out)
    pending = [j for j in jobs
               if (j[0], j[1], j[2], j[3], j[5], j[4]) not in done]
    print(f"[policy-contribution] {len(jobs)} total jobs, {len(done)} done, "
          f"{len(pending)} pending, {args.workers} workers, "
          f"timeout={args.timeout:.0f}s", flush=True)
    if not pending:
        print("[policy-contribution] nothing to do.")
        return

    from equations import ALL_EQUATIONS
    meta = {e.name: (e.tier, e.pretty, e.n_features) for e in ALL_EQUATIONS}

    ctx = mp.get_context("spawn")
    write_header = not out.exists()
    t_start = time.perf_counter()
    completed = 0
    total = len(pending)
    queue = list(pending)
    inflight: dict = {}  # process -> [deadline, args, result_queue]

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
            elapsed = time.perf_counter() - t_start
            eta = (elapsed / completed) * (total - completed)
            r2 = rec["test_r2_clean"]
            r2s = f"{r2:6.3f}" if isinstance(r2, float) and r2 == r2 else "   nan"
            try:
                secs = float(rec["fit_seconds"])
            except (TypeError, ValueError):
                secs = float("nan")
            print(
                f"[{completed:>4}/{total}] {str(rec['equation']):<22}"
                f"{str(rec['regime']):<9} rows={int(rec['rows']):>9,} "
                f"n={str(rec['noise_label']):<7}"
                f"{str(rec['method']):<7} seed={rec['seed']} R2={r2s} "
                f"t={secs:6.1f}s {str(rec['status']):<8}"
                f"| elapsed={elapsed/60:5.1f}m eta={eta/60:5.1f}m",
                flush=True,
            )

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
                tier, pretty, nfeat = meta.get(job[0], ("", "", 0))
                if proc.is_alive() and time.time() > deadline:
                    proc.terminate()
                    proc.join(3)
                    if proc.is_alive():
                        proc.kill()
                        proc.join()
                    del inflight[proc]
                    _emit(_flat_record(job, tier, pretty, nfeat, "timeout",
                                       f"exceeded {args.timeout:.0f}s wall clock"))
                elif not proc.is_alive():
                    proc.join()
                    try:
                        rec = q.get(timeout=10)
                    except Exception:
                        rec = None
                    del inflight[proc]
                    if rec is None:
                        rec = _flat_record(job, tier, pretty, nfeat, "error",
                                           "worker exited without a result")
                    _emit(rec)

    print(f"[policy-contribution] done in "
          f"{(time.perf_counter() - t_start) / 60:.1f} min -> {out}", flush=True)


if __name__ == "__main__":
    main()
