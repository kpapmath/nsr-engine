"""Phase 4: the confirmatory run, exactly as pre-registered.

Read `PREREGISTRATION.md` before changing anything in this file. The design it
fixes -- 55 held-out targets, 5 seeds, both arms, `entropy_floor=None`,
`max_len=16`, 11 distractors -- is committed, and deviations have to be recorded
as deviations rather than applied.

This runner deliberately contains no analysis. It produces
``results/confirmatory.csv`` and nothing else, so that no decision about the
result can be taken while the sweep is still producing it.

Usage:
    python benchmarks/policy_decisive/run_confirmatory.py
    python benchmarks/policy_decisive/run_confirmatory.py --quick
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

import pandas as pd

_HERE = Path(__file__).resolve().parent
_BENCH = _HERE.parent
for _p in (str(_HERE), str(_BENCH), str(_BENCH / "library_comparison"),
           str(_BENCH / "policy_contribution")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from run_screening import (  # noqa: E402
    _DISTRACTOR_POOL, _NOISE, _NOISE_LABEL, _ROWS, RECOVERY_R2,
    _worker_init, make_budget,
)

# Pre-registered, section 3. Not tunable from the command line: a flag would
# make it look like a knob rather than a commitment.
MAX_LEN = 16
N_DISTRACTORS = 11
ENTROPY_FLOOR = None
SEEDS = (0, 1, 2, 3, 4)
METHODS = ("nsr", "random")
SPLIT = "heldout"

_RESULTS_DIR = _HERE / "results"

_FIELDNAMES = [
    "target", "source", "band", "split", "method", "seed",
    "max_len", "n_distractors", "entropy_floor", "rows", "noise_label", "noise",
    "test_r2_clean", "test_r2", "recovered", "complexity_sympy", "n_front",
    "pool_size", "distractor_share", "best_approx_mse", "mean_pool_complexity",
    "fit_seconds", "selected", "status", "detail",
]


def split_targets(split: str) -> pd.DataFrame:
    path = _RESULTS_DIR / "target_split.csv"
    if not path.exists():
        raise SystemExit(f"[confirm] no {path} -- run phase1_split.py first")
    df = pd.read_csv(path)
    return df[df["split"] == split].reset_index(drop=True)


def _run_job(name: str, method: str, seed: int, quick: bool) -> dict:
    from common_test import TEST_ROWS, make_split_with_common_test
    from nsr_engine import NSREngine
    from run_policy_contribution import _pool_stats
    from runners import engine_kwargs
    from selection import select_and_score
    from targets import get_target

    eq = get_target(name)
    rows = 2_000 if quick else _ROWS
    test_rows = 20_000 if quick else TEST_ROWS
    split = make_split_with_common_test(
        eq, rows=rows, noise=_NOISE, seed=1000 + seed, test_rows=test_rows
    )
    budget = make_budget(MAX_LEN, N_DISTRACTORS, quick)
    cache_dir = Path(tempfile.mkdtemp(prefix=f"confirm-{name}-{method}-"))
    t0 = time.perf_counter()
    try:
        engine = NSREngine(**engine_kwargs(
            eq, budget, seed=seed, learn=(method == "nsr"),
            engine_overrides={"cache_dir": str(cache_dir)},
        ))
        front = engine.fit(split["X_train"], split["y_train"])
        secs = time.perf_counter() - t0
        res = select_and_score(
            [(p.sympy_expr, p.complexity) for p in front.points], split,
            equation=name, tier=eq.tier, method=method, seed=seed,
            fit_seconds=secs,
        )
        rec = asdict(res)
        rec.update(_pool_stats(cache_dir, _DISTRACTOR_POOL[:N_DISTRACTORS]))
    except Exception as exc:
        rec = dict(equation=name, seed=seed, test_r2=float("nan"),
                   test_r2_clean=float("nan"), complexity_sympy=0, n_front=0,
                   pool_size=0, distractor_share=float("nan"),
                   best_approx_mse=float("nan"),
                   mean_pool_complexity=float("nan"),
                   fit_seconds=time.perf_counter() - t0, selected="",
                   status="error", detail=repr(exc)[:160])
    finally:
        shutil.rmtree(cache_dir, ignore_errors=True)

    r2c = rec.get("test_r2_clean", float("nan"))
    rec.update(target=name, source=name.split("_")[0], split=SPLIT,
               method=method, max_len=MAX_LEN, n_distractors=N_DISTRACTORS,
               entropy_floor="none", rows=rows, noise_label=_NOISE_LABEL,
               noise=_NOISE,
               recovered=int(isinstance(r2c, float) and r2c == r2c
                             and r2c >= RECOVERY_R2))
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
                done.add((r["target"], r["method"], int(r["seed"])))
            except (KeyError, ValueError):
                continue
    return done


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workers", type=int, default=3)
    p.add_argument("--quick", action="store_true")
    p.add_argument("--timeout", type=float, default=1200.0)
    p.add_argument("--split", default=SPLIT, choices=("heldout", "dev"),
                   help="'dev' re-runs the already-seen replication set at the "
                        "confirmatory configuration; it is never pooled with "
                        "the held-out primary analysis.")
    p.add_argument("--out", type=Path, default=None)
    args = p.parse_args()

    tg = split_targets(args.split)
    band_of = dict(zip(tg["target"], tg["band"]))
    names = list(tg["target"])
    seeds = (0,) if args.quick else SEEDS
    if args.quick:
        names = names[:2]

    stem = "confirmatory" if args.split == "heldout" else "confirmatory_dev"
    out = args.out or (_RESULTS_DIR / (f"{stem}_pilot.csv" if args.quick
                                       else f"{stem}.csv"))
    jobs = [(n, m, s, args.quick) for s in seeds for n in names for m in METHODS]

    out.parent.mkdir(parents=True, exist_ok=True)
    done = _load_done(out)
    pending = [j for j in jobs if (j[0], j[1], j[2]) not in done]
    print(f"[confirm] split={args.split} {len(names)} targets x {len(seeds)} "
          f"seeds x {len(METHODS)} methods = {len(jobs)} jobs, {len(done)} done, "
          f"{len(pending)} pending  (max_len={MAX_LEN}, "
          f"distractors={N_DISTRACTORS}, entropy_floor={ENTROPY_FLOOR})",
          flush=True)
    if not pending:
        print("[confirm] nothing to do.")
        return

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
            rec["band"] = band_of.get(rec["target"], "")
            writer.writerow(rec); fh.flush()
            completed += 1
            el = time.perf_counter() - t0
            eta = (el / completed) * (total - completed)
            r2 = rec["test_r2_clean"]
            r2s = f"{r2:7.3f}" if isinstance(r2, float) and r2 == r2 else "    nan"
            print(f"[{completed:>3}/{total}] {str(rec['target']):<22}"
                  f"{str(rec['method']):<7}seed={rec['seed']} R2={r2s} "
                  f"rec={rec['recovered']} pool={str(rec['pool_size']):>6} "
                  f"{rec['status']:<6}| elapsed={el/60:5.1f}m eta={eta/60:5.1f}m",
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
                base = {k: "" for k in _FIELDNAMES}
                base.update(target=job[0], source=job[0].split("_")[0],
                            split=SPLIT, method=job[1], seed=job[2],
                            max_len=MAX_LEN, n_distractors=N_DISTRACTORS,
                            entropy_floor="none", rows=_ROWS,
                            noise_label=_NOISE_LABEL, noise=_NOISE,
                            test_r2_clean=float("nan"), recovered=0,
                            pool_size=0, distractor_share=float("nan"),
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

    print(f"[confirm] done in {(time.perf_counter()-t0)/60:.1f} min -> {out}",
          flush=True)


if __name__ == "__main__":
    main()
