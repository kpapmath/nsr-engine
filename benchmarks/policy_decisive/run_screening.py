"""Phase 0: which candidate targets can carry signal, and at what difficulty?

Gate A of ``PLAN.md``.  A paired NSR-vs-Random comparison learns nothing from a
target whose control already recovers it every time, and nothing from one the
control never recovers -- in ``policy_contribution`` that described 5 of the 9
targets, leaving an effective sample size of ~4 and a 95% CI on the effect of
[-0.037, +0.067].  Screening is what stops the confirmatory run from spending
its budget the same way.

So this sweep runs **the control alone** over every candidate and keeps the ones
whose recovery rate lands in an informative band.  Running only Random costs
half of a paired sweep and is the right call anyway: which targets are
informative must be decided by the *control's* difficulty, never by how the
policy did on them, or target selection becomes selection on the outcome.

It also records ``pool_size`` -- how many distinct valid expressions blind
sampling surfaces.  The programme's whole hypothesis is that the policy can only
win where coverage is hopeless, so a setting where Random still sweeps up tens
of thousands of expressions is a setting where no sampler can win, however the
recovery rate looks.

Usage:
    python benchmarks/policy_decisive/run_screening.py
    python benchmarks/policy_decisive/run_screening.py --max-len 28 --distractors 15
    python benchmarks/policy_decisive/run_screening.py --quick
"""
from __future__ import annotations

import argparse
import csv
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
for _p in (str(_HERE), str(_BENCH), str(_BENCH / "library_comparison"),
           str(_BENCH / "policy_contribution")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

_ROWS = 10_000
_NOISE = 0.05
_NOISE_LABEL = "medium"
_SEEDS = (0, 1, 2)

# Distractor pool, drawn from the engine's own unary menu and ordered so that
# taking a prefix gives a sensible escalation.  Two families are excluded, both
# for reasons measured rather than assumed:
#
# * exp / tan / sinh / cosh -- exponential growth produces overflow-masked NaNs
#   that make exact scoring pathologically slow without adding structure.  The
#   same exclusion `run_nsr_beats_random.py` documents.
# * arcsin / arccos / arctanh -- `_NUMPY_UNARY` clips these to their domains but
#   `_sympy_unary_map` renders them UNCLIPPED (engine.py: `asin(a)`, `acos(a)`,
#   `atanh(a)`), so outside [-1, 1] the sympy expression is complex.  A first
#   screening probe with these enabled produced
#   `TypeError: Invalid comparison of non-real ...` on one target and a 900 s
#   timeout on `2*x0 + 1`, the most trivial target in the pool.  That is an
#   engine-level inconsistency, not something this benchmark should paper over
#   by tuning around it -- but it also must not be allowed to corrupt a
#   screening run, so these three stay out until it is fixed upstream.
#
# What remains is real-valued for every real input on both the numpy and the
# sympy side, which is the property the pool actually needs.
_DISTRACTOR_POOL = (
    "cos", "tanh", "arctan", "cube", "reciprocal", "sign",
    "cbrt", "log2", "log10", "arcsinh", "neg",
)

_RESULTS_DIR = _HERE / "results"

_FIELDNAMES = [
    "target", "source", "tier", "pretty", "n_features",
    "max_len", "n_distractors", "rows", "noise_label", "noise", "seed",
    "test_r2_clean", "test_r2", "recovered", "complexity_sympy", "n_front",
    "pool_size", "fit_seconds", "selected", "status", "detail",
]

# Same threshold the previous reports use, against the *clean* target so its
# ceiling is 1.0 rather than 1/(1+noise^2).
RECOVERY_R2 = 0.999


def _worker_init() -> None:
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        os.environ[var] = "1"
    try:
        import torch
        torch.set_num_threads(1)
    except Exception:
        pass


def make_budget(max_len: int, n_distractors: int, quick: bool):
    """The confirmatory run's budget, with the two difficulty knobs exposed.

    Everything except ``max_len`` and the distractor count is held at the values
    ``policy_contribution`` used, so a screening number and a confirmatory
    number mean the same thing.
    """
    from runners import Budget

    distractors = _DISTRACTOR_POOL[:n_distractors]
    if quick:
        return Budget(n_iters=10, n_lambda=2, batch_size=24, max_len=max_len,
                      hidden_dim=32, embed_dim=12, prefilter_per_complexity=3,
                      exact_prefilter_multiple=3, distractors=distractors)
    return Budget(n_iters=60, n_lambda=3, batch_size=48, max_len=max_len,
                  hidden_dim=64, embed_dim=24, prefilter_per_complexity=4,
                  exact_prefilter_multiple=3, distractors=distractors)


def _pool_size(cache_dir: Path) -> int:
    """Distinct valid expressions the search surfaced, from the engine's cache."""
    import json

    keys = set()
    for path in sorted(cache_dir.glob("*.json")):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            continue
        for entry in data.get("candidates", []):
            toks = tuple(entry.get("tokens", ()))
            if toks:
                keys.add(toks)
    return len(keys)


def _run_job(name: str, max_len: int, n_distractors: int, seed: int,
             quick: bool) -> dict:
    from common_test import TEST_ROWS, make_split_with_common_test
    from nsr_engine import NSREngine
    from runners import engine_kwargs
    from selection import select_and_score
    from targets import get_target

    eq = get_target(name)
    rows = 2_000 if quick else _ROWS
    test_rows = 20_000 if quick else TEST_ROWS
    split = make_split_with_common_test(
        eq, rows=rows, noise=_NOISE, seed=1000 + seed, test_rows=test_rows
    )
    budget = make_budget(max_len, n_distractors, quick)
    cache_dir = Path(tempfile.mkdtemp(prefix=f"screen-{name}-"))
    t0 = time.perf_counter()
    try:
        # learn=False: the control, and only the control.
        engine = NSREngine(**engine_kwargs(
            eq, budget, seed=seed, learn=False,
            engine_overrides={"cache_dir": str(cache_dir)},
        ))
        front = engine.fit(split["X_train"], split["y_train"])
        secs = time.perf_counter() - t0
        res = select_and_score(
            [(p.sympy_expr, p.complexity) for p in front.points], split,
            equation=name, tier=eq.tier, method="random", seed=seed,
            fit_seconds=secs,
        )
        rec = asdict(res)
        rec["pool_size"] = _pool_size(cache_dir)
    except Exception as exc:
        rec = dict(equation=name, tier=eq.tier, seed=seed,
                   test_r2=float("nan"), test_r2_clean=float("nan"),
                   complexity_sympy=0, n_front=0, pool_size=0,
                   fit_seconds=time.perf_counter() - t0, selected="",
                   status="error", detail=repr(exc)[:160])
    finally:
        shutil.rmtree(cache_dir, ignore_errors=True)

    r2c = rec.get("test_r2_clean", float("nan"))
    rec.update(
        target=name, source=name.split("_")[0], pretty=eq.pretty,
        n_features=eq.n_features, max_len=max_len,
        n_distractors=n_distractors, rows=rows, noise_label=_NOISE_LABEL,
        noise=_NOISE,
        recovered=int(isinstance(r2c, float) and r2c == r2c and r2c >= RECOVERY_R2),
    )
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
                done.add((r["target"], int(r["max_len"]),
                          int(r["n_distractors"]), int(r["seed"])))
            except (KeyError, ValueError):
                continue
    return done


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workers", type=int, default=3)
    # 16, not 20: at max_len=20 with this library the sympy conversion in
    # `_exact_eval_arrays` blows Python's recursion limit outright
    # (RecursionError, ~60 s in, independent of `refine_constants`).  16 still
    # admits ~2.2e20 distinct trees against the previous sweeps' ~5.4e13, and
    # costs ~37 s a fit against 20's ~60-360 s.  See PLAN.md, phase 0 log.
    p.add_argument("--max-len", type=int, default=16,
                   help="Token-length cap of the search space.")
    p.add_argument("--distractors", type=int, default=11,
                   help="How many unneeded unary ops to add to the library.")
    p.add_argument("--seeds", type=int, nargs="*", default=list(_SEEDS))
    p.add_argument("--targets", nargs="*", default=None,
                   help="Restrict to these target names (default: all).")
    p.add_argument("--quick", action="store_true")
    p.add_argument("--timeout", type=float, default=900.0)
    p.add_argument("--out", type=Path, default=None)
    args = p.parse_args()

    from targets import all_candidates

    cands = all_candidates()
    if args.targets:
        keep = set(args.targets)
        cands = [e for e in cands if e.name in keep]
    if args.quick:
        cands = cands[:4]
        seeds = (0,)
    else:
        seeds = tuple(args.seeds)

    out = args.out or (_RESULTS_DIR / ("screening_pilot.csv" if args.quick
                                       else "screening.csv"))
    jobs = [(e.name, args.max_len, args.distractors, s, args.quick)
            for s in seeds for e in cands]

    out.parent.mkdir(parents=True, exist_ok=True)
    done = _load_done(out)
    pending = [j for j in jobs if (j[0], j[1], j[2], j[3]) not in done]
    print(f"[screen] {len(cands)} targets, max_len={args.max_len}, "
          f"distractors={args.distractors}, {len(jobs)} jobs, "
          f"{len(done)} done, {len(pending)} pending", flush=True)
    if not pending:
        print("[screen] nothing to do.")
        return

    meta = {e.name: e for e in cands}
    ctx = mp.get_context("spawn")
    write_header = not out.exists()
    t0 = time.perf_counter()
    completed, total = 0, len(pending)
    queue, inflight = list(pending), {}

    with out.open("a", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=_FIELDNAMES)
        if write_header:
            writer.writeheader(); fh.flush()

        def _emit(rec: dict) -> None:
            nonlocal completed
            writer.writerow(rec); fh.flush()
            completed += 1
            el = time.perf_counter() - t0
            eta = (el / completed) * (total - completed)
            r2 = rec["test_r2_clean"]
            r2s = f"{r2:6.3f}" if isinstance(r2, float) and r2 == r2 else "   nan"
            print(f"[{completed:>4}/{total}] {str(rec['target']):<26}"
                  f"seed={rec['seed']} R2={r2s} rec={rec['recovered']} "
                  f"pool={str(rec['pool_size']):>6} "
                  f"t={rec['fit_seconds']:>6.1f}s {rec['status']:<7}"
                  f"| elapsed={el/60:5.1f}m eta={eta/60:5.1f}m", flush=True)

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
                eq = meta.get(job[0])
                base = {k: "" for k in _FIELDNAMES}
                base.update(target=job[0], source=job[0].split("_")[0],
                            tier=getattr(eq, "tier", ""),
                            pretty=getattr(eq, "pretty", ""),
                            n_features=getattr(eq, "n_features", 0),
                            max_len=job[1], n_distractors=job[2],
                            rows=_ROWS, noise_label=_NOISE_LABEL, noise=_NOISE,
                            seed=job[3], test_r2_clean=float("nan"),
                            recovered=0, pool_size=0,
                            fit_seconds=float("nan"))
                if proc.is_alive() and time.time() > deadline:
                    proc.terminate(); proc.join(3)
                    if proc.is_alive():
                        proc.kill(); proc.join()
                    del inflight[proc]
                    _emit({**base, "status": "timeout",
                           "detail": f"exceeded {args.timeout:.0f}s"})
                elif not proc.is_alive():
                    proc.join()
                    try:
                        rec = q.get(timeout=10)
                    except Exception:
                        rec = None
                    del inflight[proc]
                    _emit(rec if rec is not None
                          else {**base, "status": "error",
                                "detail": "worker exited without a result"})

    print(f"[screen] done in {(time.perf_counter()-t0)/60:.1f} min -> {out}",
          flush=True)


if __name__ == "__main__":
    main()
