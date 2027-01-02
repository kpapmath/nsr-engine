"""Phase 2 / Gate B: can `entropy_floor` buy back coverage without losing pruning?

The budget ladder in ``policy_contribution`` identified the failure mode: the
learned policy concentrates, and at ``n_iters=1000`` it had surfaced 8,134
distinct expressions against the frozen control's 53,829 from the same number of
draws.  Since selection is a max over the pool, that lost coverage costs more
than the targeting gains.

``entropy_floor`` is the engine control aimed at exactly this -- it clamps the
entropy-bonus coefficient so the sampler cannot collapse to a near-deterministic
distribution late in training.  The question this sweep answers is whether any
setting of it restores coverage **while keeping** the distractor pruning that
makes the policy worth having.  If none does, the diagnosis is wrong and
``PLAN.md`` says stop rather than spend 6-7 h on a confirmatory run.

Run on the **15 dev targets only** (`results/target_split.csv`).  The 55
held-out targets are not touched until phase 4, which is what makes tuning NSR
against a parameter-free control legitimate rather than circular.

Both arms are run here even though ``entropy_floor`` is inert for the control
(with ``lr=0`` the policy never updates, so the entropy term cannot affect
sampling): the control's *distractor share* is needed to measure the pruning
gap, and screening did not record it.

Usage:
    python benchmarks/policy_decisive/run_entropy_tuning.py
    python benchmarks/policy_decisive/run_entropy_tuning.py --quick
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

# The engine anneals the entropy coefficient linearly from
# `entropy_weight_start=0.02` down to `entropy_weight=0.005` across each lambda's
# iterations, then applies `ent_w = max(ent_w, entropy_floor)` (engine.py:1590).
# So a floor only ever *raises* exploration, and its effect is fixed by where it
# sits relative to that 0.02 -> 0.005 ramp:
#
#   None  -- the ramp, untouched: the default and every previous sweep's setting
#   0.005 -- equals the ramp's endpoint, so it binds only on the final iteration:
#            indistinguishable from None.  Excluded; it would have burned a
#            quarter of this sweep's compute reproducing the baseline.
#   0.02  -- equals the ramp's start, so the coefficient is held constant and the
#            "commit late" half of the curriculum is switched off
#   0.05  -- constant, above anything the default schedule ever uses
#   0.10  -- constant, strongly exploratory
ENTROPY_FLOORS: tuple[float | None, ...] = (None, 0.02, 0.05, 0.10)
_SEEDS = (0, 1, 2)
MAX_LEN = 16
N_DISTRACTORS = 11

_RESULTS_DIR = _HERE / "results"

_FIELDNAMES = [
    "target", "source", "band", "method", "entropy_floor", "seed",
    "max_len", "n_distractors", "rows", "noise_label", "noise",
    "test_r2_clean", "test_r2", "recovered", "complexity_sympy", "n_front",
    "pool_size", "distractor_share", "best_approx_mse", "mean_pool_complexity",
    "fit_seconds", "selected", "status", "detail",
]


def dev_targets() -> pd.DataFrame:
    path = _RESULTS_DIR / "target_split.csv"
    if not path.exists():
        raise SystemExit(f"[tune] no {path} -- run phase1_split.py first")
    df = pd.read_csv(path)
    return df[df["split"] == "dev"].reset_index(drop=True)


def _run_job(name: str, method: str, floor, seed: int, quick: bool) -> dict:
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
    cache_dir = Path(tempfile.mkdtemp(prefix=f"tune-{name}-{method}-"))
    overrides = {"cache_dir": str(cache_dir)}
    if floor is not None:
        overrides["entropy_floor"] = float(floor)

    t0 = time.perf_counter()
    try:
        engine = NSREngine(**engine_kwargs(
            eq, budget, seed=seed, learn=(method == "nsr"),
            engine_overrides=overrides,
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
    rec.update(target=name, source=name.split("_")[0], method=method,
               entropy_floor="none" if floor is None else floor,
               max_len=MAX_LEN, n_distractors=N_DISTRACTORS, rows=rows,
               noise_label=_NOISE_LABEL, noise=_NOISE,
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
                done.add((r["target"], r["method"], r["entropy_floor"],
                          int(r["seed"])))
            except (KeyError, ValueError):
                continue
    return done


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workers", type=int, default=3)
    p.add_argument("--seeds", type=int, nargs="*", default=list(_SEEDS))
    p.add_argument("--quick", action="store_true")
    p.add_argument("--timeout", type=float, default=1200.0)
    p.add_argument("--out", type=Path, default=None)
    args = p.parse_args()

    dev = dev_targets()
    band_of = dict(zip(dev["target"], dev["band"]))
    names = list(dev["target"])
    if args.quick:
        names, seeds, floors = names[:2], (0,), (None, 0.05)
    else:
        seeds, floors = tuple(args.seeds), ENTROPY_FLOORS

    out = args.out or (_RESULTS_DIR / ("entropy_tuning_pilot.csv" if args.quick
                                       else "entropy_tuning.csv"))
    # The control is run once per (target, seed): `entropy_floor` cannot affect
    # it, so sweeping it there would burn 3x the compute for identical rows.
    jobs = [(n, "nsr", f, s, args.quick)
            for s in seeds for f in floors for n in names]
    jobs += [(n, "random", None, s, args.quick) for s in seeds for n in names]

    out.parent.mkdir(parents=True, exist_ok=True)
    done = _load_done(out)
    pending = [j for j in jobs
               if (j[0], j[1], "none" if j[2] is None else str(j[2]), j[3])
               not in done]
    print(f"[tune] {len(names)} dev targets x {len(floors)} floors + control, "
          f"{len(jobs)} jobs, {len(done)} done, {len(pending)} pending",
          flush=True)
    if not pending:
        print("[tune] nothing to do.")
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
            r2s = f"{r2:6.3f}" if isinstance(r2, float) and r2 == r2 else "   nan"
            ds = rec["distractor_share"]
            dss = f"{ds:.3f}" if isinstance(ds, float) and ds == ds else "  -  "
            print(f"[{completed:>3}/{total}] {str(rec['target']):<22}"
                  f"{str(rec['method']):<7}floor={str(rec['entropy_floor']):<6}"
                  f"seed={rec['seed']} R2={r2s} pool={str(rec['pool_size']):>6} "
                  f"ds={dss} {rec['status']:<6}"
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
                base = {k: "" for k in _FIELDNAMES}
                base.update(target=job[0], source=job[0].split("_")[0],
                            method=job[1],
                            entropy_floor="none" if job[2] is None else job[2],
                            seed=job[3], max_len=MAX_LEN,
                            n_distractors=N_DISTRACTORS, rows=_ROWS,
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

    print(f"[tune] done in {(time.perf_counter()-t0)/60:.1f} min -> {out}",
          flush=True)


if __name__ == "__main__":
    main()
