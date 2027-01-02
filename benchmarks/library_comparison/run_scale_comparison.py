"""Cross-library SR comparison at 10k and 10M rows.

Grid: 8 equations (``equations.get_policy_suite``) x {10_000, 10_000_000} rows
x 3 noise levels x 5 seeds x 5 methods = **1200 fits** (600 at 10k, 600 at
10M).

The five methods and how each is allowed to handle 10M rows:

===========  ==========================================================
``nsr``      ``ResidualBoostedNSR``: a fresh engine per round against the
             residual left by the previous rounds, capped per equation at
             its number of additive terms (``runner_nsr_boosted.py``).
             Each round's REINFORCE reward uses ``step_subsample_size``;
             every round's final exact scoring still sees the full split.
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
scoring never subsample -- the val and test metrics always come from the full
2M/2M splits at 10M rows, so the numbers being compared are on identical data
regardless of what the search was allowed to see.

Resumable: re-running skips whatever is already in the CSV.  The resume key
includes ``rows``, since both row counts share one file.

Besides the one summary row per fit, every cell's **whole Pareto front** is
written to ``results/nsr_pareto_front/`` (one CSV per cell, ``--front-dir`` to
move it): each point's expression in full, both complexity measures, and RMSE
and R2 on train, validation and test.  The summary row keeps only the selected
point, so anything that asks about the rest of the front -- a different
operating-point rule, an accuracy/complexity curve, how close the runner-up
was -- used to mean re-running the sweep.

Usage:
    python benchmarks/library_comparison/run_scale_comparison.py --quick
    python benchmarks/library_comparison/run_scale_comparison.py --rows-only 10000
    python benchmarks/library_comparison/run_scale_comparison.py --rows-only 10000000
"""
from __future__ import annotations

import argparse
import csv
import os
import sys
import time
from dataclasses import asdict
from pathlib import Path

_HERE = Path(__file__).resolve().parent
for _p in (str(_HERE), str(_HERE.parent)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

ROWS_SMALL = 10_000
ROWS_LARGE = 10_000_000
_NOISE_LEVELS = {"low": 0.01, "medium": 0.05, "high": 0.15}
_SEEDS = (0, 1, 2, 3, 4)
_METHODS = ("nsr", "nsr_full", "pysindy", "pysr", "operon", "gplearn")

# No method here is large-only any more (the `nsr_full` subsample-vs-full-data
# ablation was retired along with plain, non-boosted NSR); kept as an empty
# tuple since `build_jobs` still consults it.
# Restored for the 0.13.6 paper rerun: `nsr_full` is the identical boosted
# engine with the reward on every training row (Table 4.2, Finding 4). At 10k
# rows it would duplicate `nsr`, so it is large-only.
LARGE_ONLY_METHODS = ("nsr_full",)

_RESULTS = _HERE / "results"

# One CSV per cell, written by the worker that ran the fit. Overridden by
# ``--front-dir``, which reaches the workers through the environment: the
# scheduler spawns them, so anything set before ``run_jobs`` is inherited,
# and the job tuple (whose shape the resume key indexes into) stays as it is.
_FRONT_DIRNAME = "nsr_pareto_front"
_FRONT_DIR_ENV = "NSR_FRONT_DIR"

_FIELDNAMES = [
    "equation", "tier", "pretty", "method", "noise_label", "noise", "seed",
    "rows", "n_train", "scaling_mode", "test_r2", "test_rmse", "val_rmse",
    "test_r2_clean", "test_rmse_clean", "test_rows", "test_seed",
    "complexity", "complexity_sympy", "n_front", "fit_seconds", "selected",
    "boost_rounds", "threads", "deterministic", "engine_version", "status",
    "detail",
]


# ---------------------------------------------------------------------------
# Budgets
# ---------------------------------------------------------------------------
def make_budget(rows: int, quick: bool):
    """Search budget for one row count.

    Calibrated so the four methods land in a comparable wall-clock band rather
    than a comparable iteration count -- their units of work are not
    commensurable.  Run ``calibrate.py`` after changing anything here.
    """
    from budget import ScaleBudget

    if quick:
        return ScaleBudget(
            n_iters=8, n_lambda=2, batch_size=24, max_len=11,
            hidden_dim=32, embed_dim=12,
            prefilter_per_complexity=3, exact_prefilter_multiple=3,
            pysr_niterations=3, pysr_populations=6,
            operon_time_limit=5, operon_population=200,
            gplearn_population=200, gplearn_generations=4,
            nsr_step_subsample=20_000,
            pysr_batching=True, pysr_batch_size=1000,
            pysindy_thresholds=(1e-3, 1e-2, 1e-1),
        )

    large = rows > ROWS_SMALL
    return ScaleBudget(
        n_iters=60, n_lambda=3, batch_size=48, max_len=12,
        hidden_dim=64, embed_dim=24,
        prefilter_per_complexity=4, exact_prefilter_multiple=3,
        # PySR is serial (determinism) and is the slowest method by a wide
        # margin; a 10k fit at niterations=20 already costs ~100 s.
        pysr_niterations=20, pysr_populations=12,
        # Minibatch the evolutionary fitness only where it matters.
        pysr_batching=large, pysr_batch_size=1000, pysr_precision=32,
        # Matched to the ~20-40 s the other search methods take at 10k, scaled
        # up at 10M where a single generation costs far more.
        operon_time_limit=60 if not large else 180,
        operon_population=1000,
        # Reward subsampling only where the full split is too big to score
        # every candidate against.
        nsr_step_subsample=None if not large else 50_000,
        nsr_count_affine_wrapper=True,
        # gplearn evaluates every program on every row it is given, so the row
        # cap is the only lever; 50k lands it in the same wall-clock band as the
        # other search methods at 10M (~39 s measured).
        gplearn_population=1000, gplearn_generations=20,
        gplearn_search_rows=None if not large else 50_000,
        pysindy_chunk_rows=100_000,
    )


def scaling_mode(method: str, rows: int, budget) -> str:
    """One-phrase record of what this method was allowed to do with the rows.

    Read off the budget that will actually be used, never re-derived from
    ``rows`` -- the column has to say what happened, including on the pilot
    grid where the row count and the batching flag disagree.
    """
    if method == "nsr_full":
        return "boosted,full"
    if method == "nsr":
        step = getattr(budget, "nsr_step_subsample", None)
        return f"boosted,step_subsample={step}" if step else "boosted,full"
    if method == "pysindy":
        return f"streamed_gram(chunk={getattr(budget,'pysindy_chunk_rows',100_000)})"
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
    span a library change (v0.6.0 added constant refinement). An empty value
    means the row predates this column.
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
    (pysr/sr.py:1865), so a multi-core PySR fit cannot also be reproducible.
    Every other method is deterministic at any thread count. Recorded per row so
    a mixed sweep stays auditable.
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

    Kept lazy rather than a module-level registry so an NSR job never pays
    Julia's startup cost and a PySR job never loads torch unnecessarily.
    """
    if method == "pysr":
        # Same guard as run_job, for direct callers (tests, calibrate.py).
        # Never import juliacall here -- see the note in run_job.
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
        from runner_pysindy import run_pysindy
        return run_pysindy
    if method == "operon":
        from runner_operon import run_operon
        return run_operon
    if method == "gplearn":
        from runner_gplearn import run_gplearn
        return run_gplearn
    raise KeyError(method)


# ---------------------------------------------------------------------------
# Pareto front files
# ---------------------------------------------------------------------------
def front_dir(quick: bool) -> Path:
    """Where this run's front files go.

    Pilot runs land in their own directory for the same reason they write
    their own CSV: a quick fit's front is not comparable to a real one, and
    the file names are otherwise identical.
    """
    override = os.environ.get(_FRONT_DIR_ENV)
    if override:
        return Path(override)
    return _RESULTS / (f"{_FRONT_DIRNAME}_pilot" if quick else _FRONT_DIRNAME)


def front_path(job) -> Path:
    """One file per (equation, method, rows, noise, seed) -- the resume key
    plus ``noise``, so a re-run overwrites its own file and nothing else."""
    eq_name, noise_label, _noise, seed, method, rows, quick = job
    return front_dir(quick) / (
        f"{eq_name}__{method}__rows{rows}__{noise_label}__seed{seed}.csv")


# Cell identity copied onto every front row, so a directory of these files
# concatenates into one long-format table that needs no filename parsing.
_FRONT_CONTEXT_KEYS = (
    "equation", "tier", "method", "noise_label", "noise", "seed", "rows",
    "n_train",
)


# ---------------------------------------------------------------------------
# One job
# ---------------------------------------------------------------------------
def run_job(job) -> dict:
    """Fit one (equation, noise, seed, method, rows) cell; return a flat row."""
    eq_name, noise_label, noise, seed, method, rows, quick = job

    # PySR configures Julia's signal handling itself, but ONLY when juliacall has
    # not already been imported (pysr/julia_import.py:12-39). Julia's GC uses
    # SIGSEGV/SIGBUS internally, so without PYTHON_JULIACALL_HANDLE_SIGNALS=yes
    # the fit dies on signal 10 -- exit code 138, no traceback, recorded by the
    # scheduler as "worker exited without a result".
    #
    # Do NOT pre-import juliacall here to win the torch import race: doing so
    # takes PySR down the "already imported" branch, skips the env-var setup and
    # causes exactly that crash. Setting the variable is enough, and PySR's
    # os.environ.get(k, default) preserves it.
    if method == "pysr":
        os.environ.setdefault("PYTHON_JULIACALL_HANDLE_SIGNALS", "yes")

    from common_test import TEST_ROWS, make_split_with_common_test
    from equations import get_policy_suite

    eq = next(e for e in get_policy_suite() if e.name == eq_name)
    budget = make_budget(rows, quick)
    # Train/val from this cell's own draw; test from the set shared by every
    # method, seed and row count, so all statistics are on one yardstick.
    test_rows = 20_000 if quick else TEST_ROWS
    split = make_split_with_common_test(
        eq, rows=rows, noise=noise, seed=1000 + seed, test_rows=test_rows)

    t0 = time.perf_counter()
    front_points: list[dict] = []
    try:
        res = load_runner(method)(eq, split, budget, seed=seed)
        rec = asdict(res)
        # `asdict` carries the front too; it is written to its own file below
        # and dropped from the row by the `_FIELDNAMES` filter.
        front_points = rec.pop("front_points", []) or []
    except Exception as exc:      # never let one fit take down the sweep
        from runners import MethodResult
        rec = asdict(MethodResult(
            eq_name, eq.tier, method, seed,
            test_r2=float("nan"), test_rmse=float("nan"), val_rmse=float("nan"),
            complexity=0, n_front=0, fit_seconds=time.perf_counter() - t0,
            selected="", status="error", detail=repr(exc)[:150],
        ))
    # `complexity_sympy` rides in on the record itself: every runner returns a
    # selection.ScaleResult, which measures it from the sympy object rather
    # than from the truncated `selected` string.
    rec.update(
        method=method,
        pretty=eq.pretty, noise_label=noise_label, noise=noise, rows=rows,
        n_train=len(split["y_train"]),
        test_rows=split["test_rows"], test_seed=split["test_seed"],
        scaling_mode=scaling_mode(method, rows, budget),
        threads=threads_budget(),
        engine_version=_engine_version(),
        deterministic=is_deterministic(method, budget),
    )

    if front_points:
        from selection import write_front
        try:
            write_front(front_points, front_path(job),
                        context={k: rec.get(k, "") for k in _FRONT_CONTEXT_KEYS})
        except Exception as exc:    # a front file is never worth losing a fit
            print(f"[scale] warning: could not write front for {job[:6]}: {exc!r}",
                  flush=True)

    return {k: rec.get(k, "") for k in _FIELDNAMES}


def failure_row(job, status: str, detail: str) -> dict:
    eq_name, noise_label, noise, seed, method, rows, quick = job
    from equations import get_policy_suite
    eq = next((e for e in get_policy_suite() if e.name == eq_name), None)
    rec = dict(
        equation=eq_name, tier=getattr(eq, "tier", ""), pretty=getattr(eq, "pretty", ""),
        method=method, noise_label=noise_label, noise=noise, seed=seed, rows=rows,
        n_train=int(rows * 0.6), scaling_mode="",
        test_r2=float("nan"), test_rmse=float("nan"), val_rmse=float("nan"),
        test_r2_clean=float("nan"), test_rmse_clean=float("nan"),
        test_rows="", test_seed="",
        complexity=0, complexity_sympy=0, n_front=0, fit_seconds=float("nan"),
        selected="", threads="", deterministic="", engine_version="",
        status=status, detail=detail,
    )
    return {k: rec.get(k, "") for k in _FIELDNAMES}


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------
def migrate_schema(out: Path) -> None:
    """Bring an existing results file up to the current column set.

    ``csv.DictWriter`` writes values positionally in ``_FIELDNAMES`` order and
    the header is written once, at file creation. So adding a column between
    runs silently produces a file whose header has N fields and whose later rows
    have N+1, inserted mid-record -- unreadable, and not obvious until something
    tries to parse it. (This happened for real: ``threads`` was added mid-sweep
    and 177 rows ended up one field short of the 451 that followed.)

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
        print(f"[scale] WARNING: {out} has unknown column(s) {unknown}; "
              "leaving it alone. Move it aside to start clean.", flush=True)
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
    print(f"[scale] migrated {out.name}: added column(s) {added} to "
          f"{len(rows)} existing row(s); previous file kept as {backup.name}",
          flush=True)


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
               equations: tuple[str, ...] | None = None,
               seeds_only: tuple[int, ...] | None = None):
    from equations import get_policy_suite

    if quick:
        eqs, seen = [], set()
        for e in get_policy_suite():          # one per tier
            if e.tier not in seen:
                eqs.append(e); seen.add(e.tier)
        seeds, noises, row_counts = (0,), {"medium": 0.05}, (2_000,)
    else:
        eqs = [e for e in get_policy_suite() if not equations or e.name in equations]
        seeds, noises = _SEEDS, _NOISE_LEVELS
        if seeds_only:
            seeds = tuple(s for s in seeds if s in seeds_only)
        row_counts = (rows_only,) if rows_only else (ROWS_SMALL, ROWS_LARGE)

    return [
        (eq.name, nl, nv, seed, method, rows, quick)
        for rows in row_counts
        for seed in seeds
        for nl, nv in noises.items()
        for eq in eqs
        for method in methods
        # Large-only arms are skipped where they would duplicate another arm.
        if rows > ROWS_SMALL or method not in LARGE_ONLY_METHODS
    ]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--workers", type=int, default=1,
                   help="Fits running at once. The default of 1 runs the sweep "
                        "sequentially and hands every core to the single fit, "
                        "which keeps per-fit timings clean and gives Operon its "
                        "full wall-clock budget. Raise it to trade that for "
                        "throughput.")
    p.add_argument("--threads-per-fit", type=int, default=None,
                   help="Threads each fit may use (default: cores // workers). "
                        "Above 1, PySR switches to multithreading and its rows "
                        "record deterministic=False -- it cannot do both.")
    p.add_argument("--timeout", type=float, default=900.0,
                   help="Hard wall-clock kill per fit (s). Exceeding it records "
                        "status='timeout' and the sweep continues.")
    p.add_argument("--quick", action="store_true",
                   help="Tiny pilot: 3 equations x 1 seed x 1 noise x 4 methods "
                        "at 2k rows. Proves every runner wires up.")
    p.add_argument("--rows-only", type=int, default=None, choices=[ROWS_SMALL, ROWS_LARGE],
                   help="Run only one half of the grid.")
    p.add_argument("--methods", nargs="+", default=list(_METHODS), choices=list(_METHODS))
    p.add_argument("--equations", nargs="+", default=None,
                   help="restrict to these equations (to split one arm over processes)")
    p.add_argument("--seeds", type=int, nargs="+", default=None,
                   help="restrict to these seeds (to split one arm over processes)")
    p.add_argument("--retry-failed", action="store_true",
                   help="Re-run cells previously recorded as error/timeout. "
                        "Nothing is deleted; the new row supersedes the old.")
    p.add_argument("--out", type=Path, default=None)
    p.add_argument("--front-dir", type=Path, default=None,
                   help="Where to write each cell's full Pareto front "
                        "(default: results/nsr_pareto_front, or "
                        "results/nsr_pareto_front_pilot under --quick).")
    args = p.parse_args()

    # Set before the workers are spawned: they inherit it, and each writes its
    # own cell's file directly.
    if args.front_dir is not None:
        os.environ[_FRONT_DIR_ENV] = str(args.front_dir)
    fronts = front_dir(args.quick)
    fronts.mkdir(parents=True, exist_ok=True)

    out = args.out or _RESULTS / ("scale_comparison_pilot.csv" if args.quick
                                  else "scale_comparison.csv")
    out.parent.mkdir(parents=True, exist_ok=True)
    migrate_schema(out)

    jobs = build_jobs(args.quick, args.rows_only, tuple(args.methods),
                      tuple(args.equations) if args.equations else None,
                      tuple(args.seeds) if args.seeds else None)
    done = load_done(out, retry_failed=args.retry_failed)
    pending = [j for j in jobs if (j[0], j[4], j[3], j[1], j[5]) not in done]

    print(f"[scale] {len(jobs)} jobs, {len(done)} already done, {len(pending)} pending | "
          f"workers={args.workers} timeout={args.timeout:.0f}s -> {out}", flush=True)
    print(f"[scale] Pareto fronts -> {fronts}/", flush=True)
    if not pending:
        print("[scale] nothing to do.")
        return

    from job_scheduler import run_jobs

    cores = os.cpu_count() or 1
    threads = args.threads_per_fit or max(1, cores // max(1, args.workers))
    if args.workers * threads > cores:
        print(f"[scale] WARNING: {args.workers} workers x {threads} threads "
              f"exceeds {cores} cores; fits will contend.", flush=True)
    mode = "sequential" if args.workers == 1 else f"{args.workers}-way concurrent"
    print(f"[scale] {mode}, {threads} thread(s) per fit on {cores} cores"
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
                r2 = float(rec["test_r2"]); r2s = f"{r2:6.3f}" if r2 == r2 else "   nan"
            except (TypeError, ValueError):
                r2s = "   nan"
            try:
                secs = float(rec["fit_seconds"])
            except (TypeError, ValueError):
                secs = float("nan")
            print(f"[{n:>3}/{total}] {str(rec['equation']):<21} {str(rec['method']):<8} "
                  f"rows={int(rec['rows']):>9,} noise={str(rec['noise_label']):<6} "
                  f"seed={rec['seed']} R2={r2s} t={secs:7.1f}s {str(rec['status']):<8}"
                  f"| elapsed={elapsed/60:6.1f}m eta={eta/60:6.1f}m", flush=True)

        run_jobs(pending, run_job, workers=args.workers, timeout=args.timeout,
                 on_result=emit, make_failure_row=failure_row,
                 threads_per_worker=threads)

    print(f"[scale] done in {(time.perf_counter()-t_start)/60:.1f} min -> {out}")


if __name__ == "__main__":
    main()
