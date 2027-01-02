"""Cross-library SR comparison on autocorrelated time series, at 10k and 10M rows.

Grid: 2 targets (``ts_equations.TARGETS``) x {10_000, 10_000_000} rows x 3 noise
levels x 5 seeds x 5-6 arms = **330 fits** (150 at 10k, 180 at 10M -- the extra
arm at 10M is ``nsr_full``, indistinguishable from ``nsr`` at 10k, so it is not
scheduled there).

What is new relative to ``library_comparison/run_scale_comparison.py``:

* the features are **autocorrelated** (lag-1 ACF 0.89-0.99) with the *same*
  uniform marginals the i.i.d. suite draws, so autocorrelation is the only
  changed variable -- see ``ts_equations``;
* the design matrix is **10 columns** (5 drivers + their lag-1 panel), not 1-3;
* NSR runs **boosted with an RMSE residual objective**;
* every fit reports a **wide metric panel** plus two structural columns that R2
  cannot express -- ``recovered_fn`` and ``lag_support_correct``.

The six arms and how each is allowed to handle 10M rows:

===========  ==========================================================
``nsr``      boosted; ``step_subsample_size`` for the REINFORCE reward,
             with exact final scoring per round over the full split.
``nsr_full`` the same, reward on all 6M rows every iteration -- the
             paired control for ``nsr`` (10M only).
``pysindy``  streamed Gram + Cholesky surrogate -- consumes every row
             *exactly*, never materialising the design matrix.
``pysr``     ``batching=True``; still scores hall-of-fame candidates on
             the full split, and stays serial to keep determinism.
``operon``   full data under a wall-clock ``time_limit``; completes
             fewer generations at 10M, which is reported as such.
``gplearn``  an explicit row subsample -- its own ``max_samples`` reduces
             no compute (see ``runner_gplearn``), so the cap is applied
             to the data handed to ``fit``.
===========  ==========================================================

No uniform row cap is imposed: each library gets its own honest mechanism, and
which one was used is recorded per row in ``scaling_mode``.  Selection and
scoring never subsample -- val and test metrics always come from the full
2M/2M splits at 10M rows.

Resumable: re-running skips whatever is already in the CSV.  The resume key
includes ``rows``, since both row counts share one file.

Usage::

    python benchmarks/timeseries_comparison/run_ts_comparison.py --quick
    python benchmarks/timeseries_comparison/run_ts_comparison.py --rows-only 10000
    python benchmarks/timeseries_comparison/run_ts_comparison.py --rows-only 10000000
"""
from __future__ import annotations

import argparse
import csv
import os
import sys
import time
from dataclasses import asdict
from pathlib import Path

# Bootstrap: put this directory on the path so `ts_path` is importable, then let
# `ts_path` own the full ordering. It must run before any other import from here,
# because `selection` deliberately shadows library_comparison's -- see ts_path.
sys.path.insert(0, str(Path(__file__).resolve().parent))
import ts_path  # noqa: E402

_HERE = ts_path.HERE

ROWS_SMALL = 10_000
ROWS_LARGE = 10_000_000
_METHODS = ("nsr", "nsr_full", "pysindy", "pysr", "operon", "gplearn")

# `nsr_full` differs from `nsr` only when the training split exceeds the
# subsample cap. At 10,000 rows the split is 6,000 rows, so both arms would run
# byte-identical code; scheduling it there would burn 30 fits reproducing
# numbers we already have under another name.
LARGE_ONLY_METHODS = ("nsr_full",)

_RESULTS = _HERE / "results"

_FIELDNAMES = [
    "equation", "tier", "pretty", "method", "noise_label", "noise", "seed",
    "rows", "n_train", "embargo_rows", "scaling_mode",
    # accuracy against the noisy target on the shared test set
    "test_r2", "test_rmse", "test_nrmse", "test_mae", "test_p99_abs_err",
    "test_spearman",
    # accuracy against the noise-free function on the shared test set
    "test_r2_clean", "test_rmse_clean", "test_nrmse_clean", "test_mae_clean",
    "test_p99_abs_err_clean", "test_spearman_clean",
    # this cell's own temporal continuation (diagnostic)
    "fwd_r2_clean", "fwd_rmse_clean", "fwd_nrmse_clean",
    # structure
    "recovered_fn", "lag_support_correct", "lag_confusion",
    "val_rmse", "complexity", "complexity_sympy", "n_front",
    "boost_rounds", "fit_seconds", "selected",
    "test_rows", "test_seed", "acf1_y_train",
    "threads", "deterministic", "engine_version", "status", "detail",
]


# ---------------------------------------------------------------------------
# Budgets
# ---------------------------------------------------------------------------
def make_budget(rows: int, quick: bool):
    """Search budget for one row count.

    Calibrated so the arms land in a comparable wall-clock band rather than a
    comparable iteration count -- their units of work are not commensurable.
    Run ``calibrate_ts.py`` after changing anything here.

    The values match ``library_comparison``'s except where the wider design
    matrix forces a change, so the two experiments stay comparable: any
    difference between them is autocorrelation plus the column count, not a
    re-tuned budget.
    """
    from ts_budget import TSBudget

    if quick:
        return TSBudget(
            n_iters=8, n_lambda=2, batch_size=24, max_len=11,
            hidden_dim=32, embed_dim=12,
            prefilter_per_complexity=3, exact_prefilter_multiple=3,
            pysr_niterations=3, pysr_populations=6,
            operon_time_limit=5, operon_population=200,
            gplearn_population=200, gplearn_generations=4,
            nsr_step_subsample=20_000,
            nsr_boost_rounds=2,
            pysr_batching=True, pysr_batch_size=1000,
            pysindy_thresholds=(1e-3, 1e-2, 1e-1),
            pysindy_chunk_rows=25_000,
        )

    large = rows > ROWS_SMALL
    return TSBudget(
        # max_len 13, not library_comparison's 12: the targets here are longer
        # (`sqrt(Abs(x0*x1_lag1))` alone is 5 tokens) and a cap that cannot
        # express a single boosting round's term would decide the result by
        # construction rather than by search.
        n_iters=60, n_lambda=3, batch_size=48, max_len=13,
        hidden_dim=64, embed_dim=24,
        prefilter_per_complexity=4, exact_prefilter_multiple=3,
        # PySR is serial (determinism) and the slowest method by a wide margin.
        pysr_niterations=20, pysr_populations=12,
        pysr_batching=large, pysr_batch_size=1000, pysr_precision=32,
        # Matched to the band the other search methods occupy, scaled up at 10M
        # where a single generation costs far more.
        operon_time_limit=60 if not large else 180,
        operon_population=1000,
        # Reward subsampling only where the full split is too big to score every
        # candidate against.
        nsr_step_subsample=None if not large else 50_000,
        nsr_count_affine_wrapper=True,
        # Three terms in each target, so three rounds; a fourth could only fit
        # noise. min_gain is the MSE default 0.02 converted to RMSE.
        nsr_boost_rounds=3, nsr_boost_min_gain=0.01,
        nsr_residual_metric="rmse", nsr_boost_refine_terms=True,
        gplearn_population=1000, gplearn_generations=20,
        gplearn_search_rows=None if not large else 50_000,
        # Degree 2, not 3: see ts_budget.TSBudget for the arithmetic.
        pysindy_poly_degree=2, pysindy_chunk_rows=25_000,
    )


def scaling_mode(method: str, rows: int, budget) -> str:
    """One-phrase record of what this method was allowed to do with the rows.

    Read off the budget that will actually be used, never re-derived from
    ``rows`` -- the column has to say what happened, including on the pilot grid
    where the row count and the batching flag disagree.
    """
    if method in ("nsr", "nsr_full"):
        step = None if method == "nsr_full" else getattr(budget, "nsr_step_subsample", None)
        base = f"step_subsample={step}" if step else "full"
        return f"boosted(rounds={getattr(budget, 'nsr_boost_rounds', 3)}," \
               f"metric={getattr(budget, 'nsr_residual_metric', 'rmse')}),{base}"
    if method == "pysindy":
        return (f"streamed_gram(chunk={getattr(budget,'pysindy_chunk_rows',25_000)},"
                f"degree={getattr(budget,'pysindy_poly_degree',2)})")
    if method == "pysr":
        return (f"batching(bs={budget.pysr_batch_size})"
                if getattr(budget, "pysr_batching", False) else "full")
    if method == "operon":
        return f"full,time_limit={getattr(budget,'operon_time_limit',60)}s"
    if method == "gplearn":
        cap = getattr(budget, "gplearn_search_rows", None)
        return f"search_rows={cap}" if cap else "full"
    return "full"


def _engine_version() -> str:
    """nsr_engine's own __version__, recorded per row.

    Results from different engine versions are not comparable, and a sweep can
    span a library change. An empty value means the row predates this column.
    """
    try:
        import nsr_engine
        return str(nsr_engine.__version__)
    except Exception:
        return ""


def threads_budget() -> int:
    """Threads this fit was given (set by the scheduler before any import)."""
    from threads import budget as _b
    return _b()


def is_deterministic(method: str, budget) -> bool:
    """Whether this cell is bitwise re-runnable from its seed.

    Only PySR can be configured out of determinism, and only because it has to
    be: ``deterministic=True`` requires ``parallelism="serial"``
    (pysr/sr.py:1865). Every other method is deterministic at any thread count.
    """
    if method == "pysr":
        forced = getattr(budget, "pysr_parallelism", None)
        if forced and forced != "auto":
            return bool(getattr(budget, "pysr_deterministic", True))
        return threads_budget() <= 1
    return True


# ---------------------------------------------------------------------------
# Per-method loading, deliberately lazy
# ---------------------------------------------------------------------------
def load_runner(method: str):
    """Import only the library this job needs.

    Lazy rather than a module-level registry so an NSR job never pays Julia's
    startup cost and a PySR job never loads torch unnecessarily.

    Three of the six runners are ``library_comparison``'s, imported unchanged.
    They resolve ``selection`` to this directory's module because of the
    ``sys.path`` order set at the top of this file.
    """
    if method == "pysr":
        # Same guard as run_job, for direct callers (tests, calibrate_ts.py).
        os.environ.setdefault("PYTHON_JULIACALL_HANDLE_SIGNALS", "yes")
        from runner_pysr_scaled import run_pysr_scaled
        return run_pysr_scaled
    if method == "nsr":
        from runner_nsr_boosted import run_nsr_boosted
        return run_nsr_boosted
    if method == "nsr_full":
        from runner_nsr_boosted import run_nsr_full
        return run_nsr_full
    if method == "pysindy":
        from runner_pysindy_ts import run_pysindy_ts
        return run_pysindy_ts
    if method == "operon":
        from runner_operon import run_operon
        return run_operon
    if method == "gplearn":
        from runner_gplearn import run_gplearn
        return run_gplearn
    raise KeyError(method)


# ---------------------------------------------------------------------------
# One job
# ---------------------------------------------------------------------------
def run_job(job) -> dict:
    """Fit one (target, noise, seed, method, rows) cell; return a flat row."""
    eq_name, noise_label, noise, seed, method, rows, quick = job

    # PySR configures Julia's signal handling itself, but ONLY when juliacall has
    # not already been imported (pysr/julia_import.py:12-39). Julia's GC uses
    # SIGSEGV/SIGBUS internally, so without PYTHON_JULIACALL_HANDLE_SIGNALS=yes
    # the fit dies on signal 10 -- exit code 138, no traceback.
    #
    # Do NOT pre-import juliacall to win the torch import race: that takes PySR
    # down the "already imported" branch, skips the env-var setup, and causes
    # exactly that crash.
    if method == "pysr":
        os.environ.setdefault("PYTHON_JULIACALL_HANDLE_SIGNALS", "yes")

    import ts_equations
    from ts_common_test import TEST_ROWS, make_split_with_common_test

    eq = ts_equations.BY_NAME[eq_name]
    budget = make_budget(rows, quick)
    # Train/val/forward-tail from this cell's own path; test from the set shared
    # by every method, seed and row count, so all statistics are on one yardstick.
    test_rows = 20_000 if quick else TEST_ROWS
    split = make_split_with_common_test(
        eq, rows=rows, noise=noise, seed=1000 + seed, test_rows=test_rows)

    t0 = time.perf_counter()
    try:
        res = load_runner(method)(eq, split, budget, seed=seed)
        rec = asdict(res)
    except Exception as exc:      # never let one fit take down the sweep
        from selection import TSResult
        rec = asdict(TSResult(
            eq_name, eq.tier, method, seed,
            test_r2=float("nan"), test_rmse=float("nan"), val_rmse=float("nan"),
            complexity=0, n_front=0, fit_seconds=time.perf_counter() - t0,
            selected="", status="error", detail=repr(exc)[:150],
        ))
    rec.update(
        pretty=eq.pretty, noise_label=noise_label, noise=noise, rows=rows,
        n_train=len(split["y_train"]), embargo_rows=split["embargo_rows"],
        test_rows=split["test_rows"], test_seed=split["test_seed"],
        # Measured autocorrelation of the training target. Recorded per row so
        # the report never has to assert the DGP's behaviour from theory alone.
        acf1_y_train=round(ts_equations.acf(split["y_train"].to_numpy()), 6),
        scaling_mode=scaling_mode(method, rows, budget),
        threads=threads_budget(),
        engine_version=_engine_version(),
        deterministic=is_deterministic(method, budget),
    )
    return {k: rec.get(k, "") for k in _FIELDNAMES}


def failure_row(job, status: str, detail: str) -> dict:
    """Row for a job that was killed or died without posting a result."""
    eq_name, noise_label, noise, seed, method, rows, quick = job
    import ts_equations

    eq = ts_equations.BY_NAME.get(eq_name)
    rec = {k: "" for k in _FIELDNAMES}
    rec.update(
        equation=eq_name, tier=getattr(eq, "tier", ""), pretty=getattr(eq, "pretty", ""),
        method=method, noise_label=noise_label, noise=noise, seed=seed, rows=rows,
        n_train=int(rows * 0.6), complexity=0, complexity_sympy=0, n_front=0,
        fit_seconds=float("nan"), status=status, detail=detail,
    )
    for k in _FIELDNAMES:
        if k.startswith(("test_", "fwd_", "val_", "recovered_", "lag_support")):
            rec[k] = float("nan")
    rec.update(test_rows="", test_seed="", lag_confusion="", status=status, detail=detail)
    return rec


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------
def migrate_schema(out: Path) -> None:
    """Bring an existing results file up to the current column set.

    ``csv.DictWriter`` writes values positionally in ``_FIELDNAMES`` order and
    the header is written once, at file creation. Adding a column between runs
    would otherwise produce a file whose header has N fields and whose later
    rows have N+1, inserted mid-record -- unreadable, and not obvious until
    something tries to parse it.

    Rows are re-mapped **by name** through the old header, so values never shift
    columns; new fields are filled blank. A file whose header is not a subset of
    the current one is left alone and reported, since that cannot be migrated
    safely.
    """
    if not out.exists():
        return
    with out.open() as fh:
        reader = csv.reader(fh)
        try:
            header = next(reader)
        except StopIteration:
            return
        if header == _FIELDNAMES:
            return
        rows = list(reader)

    unknown = [c for c in header if c not in _FIELDNAMES]
    if unknown:
        print(f"[ts] WARNING: {out} has unknown column(s) {unknown}; leaving it "
              "alone. Move it aside to start clean.", flush=True)
        return

    backup = out.with_suffix(out.suffix + ".pre-migration")
    out.replace(backup)
    with out.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=_FIELDNAMES)
        w.writeheader()
        for r in rows:
            rec = dict(zip(header, r))
            w.writerow({c: rec.get(c, "") for c in _FIELDNAMES})
    added = [c for c in _FIELDNAMES if c not in header]
    print(f"[ts] migrated {out.name}: added column(s) {added} to {len(rows)} "
          f"existing row(s); previous file kept as {backup.name}", flush=True)


def load_done(out: Path, retry_failed: bool = False) -> set[tuple]:
    """Resume key. ``rows`` is part of it: both row counts share one file.

    With ``retry_failed``, cells recorded as ``error`` or ``timeout`` are not
    treated as done, so a re-run redoes them. The original rows stay in the file
    -- nothing is deleted -- and the later row for the same cell supersedes the
    earlier one when the report de-duplicates.
    """
    if not out.exists():
        return set()
    done = set()
    with out.open() as fh:
        for r in csv.DictReader(fh):
            if retry_failed and r.get("status") in {"error", "timeout"}:
                continue
            done.add((r["equation"], r["method"], int(r["seed"]),
                      r["noise_label"], int(r["rows"])))
    return done


def build_jobs(quick: bool, rows_only: int | None, methods: tuple[str, ...],
               targets: tuple[str, ...] | None = None):
    import ts_equations

    eqs = ts_equations.get_targets(targets)
    if quick:
        seeds, noises, row_counts = (0,), {"medium": 0.05}, (5_000,)
    else:
        seeds, noises = ts_equations.SEEDS, ts_equations.NOISE_LEVELS
        row_counts = (rows_only,) if rows_only else (ROWS_SMALL, ROWS_LARGE)

    return [
        (eq.name, nl, nv, seed, method, rows, quick)
        for rows in row_counts
        for seed in seeds
        for nl, nv in noises.items()
        for eq in eqs
        for method in methods
        # Large-only arms are skipped where they would duplicate another arm --
        # except under --quick, whose entire job is to prove that every runner
        # imports and returns a well-formed row. There `nsr_full` does run the
        # same code as `nsr`, and that is fine: the pilot is a wiring check,
        # not a measurement.
        if quick or rows > ROWS_SMALL or method not in LARGE_ONLY_METHODS
    ]


def main() -> None:
    import ts_equations

    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--workers", type=int, default=1,
                   help="Fits running at once. The default of 1 runs the sweep "
                        "sequentially and hands every core to the single fit, "
                        "which keeps per-fit timings clean and gives Operon its "
                        "full wall-clock budget.")
    p.add_argument("--threads-per-fit", type=int, default=None,
                   help="Threads each fit may use (default: cores // workers). "
                        "Above 1, PySR switches to multithreading and its rows "
                        "record deterministic=False -- it cannot do both.")
    p.add_argument("--timeout", type=float, default=1200.0,
                   help="Hard wall-clock kill per fit (s). Exceeding it records "
                        "status='timeout' and the sweep continues. Use 5400 at "
                        "10M so nsr_full's legitimate fits are not killed.")
    p.add_argument("--quick", action="store_true",
                   help="Tiny pilot: 2 targets x 1 seed x 1 noise x 6 arms at "
                        "5k rows. Proves every runner wires up, nsr_full "
                        "included; not a measurement.")
    p.add_argument("--rows-only", type=int, default=None,
                   choices=[ROWS_SMALL, ROWS_LARGE],
                   help="Run only one half of the grid.")
    p.add_argument("--methods", nargs="+", default=list(_METHODS),
                   choices=list(_METHODS))
    p.add_argument("--targets", nargs="+", default=None,
                   choices=[e.name for e in ts_equations.TARGETS],
                   help="Restrict to some targets. Useful to shed the most "
                        "expensive half of the grid without editing code.")
    p.add_argument("--retry-failed", action="store_true",
                   help="Re-run cells previously recorded as error/timeout. "
                        "Nothing is deleted; the new row supersedes the old.")
    p.add_argument("--out", type=Path, default=None)
    args = p.parse_args()

    out = args.out or _RESULTS / ("ts_comparison_pilot.csv" if args.quick
                                  else "ts_comparison.csv")
    out.parent.mkdir(parents=True, exist_ok=True)
    migrate_schema(out)

    jobs = build_jobs(args.quick, args.rows_only, tuple(args.methods),
                      tuple(args.targets) if args.targets else None)
    done = load_done(out, retry_failed=args.retry_failed)
    pending = [j for j in jobs if (j[0], j[4], j[3], j[1], j[5]) not in done]

    print(f"[ts] {len(jobs)} jobs, {len(done)} already done, {len(pending)} pending | "
          f"workers={args.workers} timeout={args.timeout:.0f}s -> {out}", flush=True)
    if not pending:
        print("[ts] nothing to do.")
        return

    from job_scheduler import run_jobs

    cores = os.cpu_count() or 1
    threads = args.threads_per_fit or max(1, cores // max(1, args.workers))
    if args.workers * threads > cores:
        print(f"[ts] WARNING: {args.workers} workers x {threads} threads exceeds "
              f"{cores} cores; fits will contend.", flush=True)
    mode = "sequential" if args.workers == 1 else f"{args.workers}-way concurrent"
    print(f"[ts] {mode}, {threads} thread(s) per fit on {cores} cores"
          + ("  [PySR multithreaded -> deterministic=False]" if threads > 1 else
             "  [PySR serial -> deterministic=True]"), flush=True)

    t_start = time.perf_counter()
    total = len(pending)
    state = {"n": 0}
    write_header = not out.exists()

    with out.open("a", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=_FIELDNAMES)
        if write_header:
            writer.writeheader(); fh.flush()

        def emit(rec: dict) -> None:
            writer.writerow(rec); fh.flush()
            state["n"] += 1
            n = state["n"]
            elapsed = time.perf_counter() - t_start
            eta = (elapsed / n) * (total - n)
            try:
                r2 = float(rec["test_r2_clean"])
                r2s = f"{r2:6.3f}" if r2 == r2 else "   nan"
            except (TypeError, ValueError):
                r2s = "   nan"
            try:
                secs = float(rec["fit_seconds"])
            except (TypeError, ValueError):
                secs = float("nan")
            try:
                lag = "lag+" if float(rec["lag_support_correct"]) == 1.0 else "lag-"
            except (TypeError, ValueError):
                lag = "lag?"
            print(f"[{n:>3}/{total}] {str(rec['equation']):<14} {str(rec['method']):<8} "
                  f"rows={int(rec['rows']):>9,} noise={str(rec['noise_label']):<6} "
                  f"seed={rec['seed']} R2c={r2s} {lag} t={secs:7.1f}s "
                  f"{str(rec['status']):<8}| elapsed={elapsed/60:6.1f}m "
                  f"eta={eta/60:6.1f}m", flush=True)

        run_jobs(pending, run_job, workers=args.workers, timeout=args.timeout,
                 on_result=emit, make_failure_row=failure_row,
                 threads_per_worker=threads)

    print(f"[ts] done in {(time.perf_counter()-t_start)/60:.1f} min -> {out}")


if __name__ == "__main__":
    main()
