"""R5 ablation: is the λ-sweep worth its N× cost, and what does refinement add?

The referee point R5 (docs/nsrlab_build_brief.md) is that the λ-sweep costs one
policy per λ, yet random search that ignores λ reportedly matches the front. The
sweep's value must be measured, not assumed. This script runs the ablation the
brief asks for on a common budget and seeds, over the eight-formula policy suite:

    random    — frozen policy (lr=0), full λ grid (undirected search control)
    single    — one learned policy at a single small λ (pure-accuracy, 1× cost)
    sweep     — one learned policy per λ across the grid (current default, N× cost)

For each front we report **hypervolume** (dominated area under a fixed reference
point in the normalised (complexity, MSE) plane; larger is better), **coverage**
(number of distinct complexity levels on the front), and **wall-clock**. Each
mode is additionally measured **with vs. without** post-hoc constant refinement
(``optimize_front``), quantifying refinement's effect on the fixed-constant-pool
plateau — the paper's dominant limitation. Refinement already ships in
``nsr_engine.refinement``; this measures it, it does not build it.

No default is changed here: this produces the evidence that would justify (or
not) a future ``front_mode``. Each fit runs in its own process with a hard
timeout (mirrors run_nsr_beats_random.py).

Usage:
    python benchmarks/ablations.py --pilot        # 2 formulas x 1 seed, fast
    python benchmarks/ablations.py --workers 3    # 8 formulas x 5 seeds
"""
from __future__ import annotations

import argparse
import csv
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path

import numpy as np

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE))
_SRC = _HERE.parent / "src"
if _SRC.exists() and str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

_RESULTS = _HERE / "results"
_SEEDS = (0, 1, 2, 3, 4)
_NOISE = 0.02
_MODES = ("random", "single", "sweep")

_FIELDS = [
    "equation", "tier", "mode", "refined", "seed", "hypervolume", "coverage",
    "n_front", "best_mse", "elbow_complexity", "fit_seconds", "status", "detail",
]


def _worker_init():
    for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
              "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        os.environ[v] = "1"
    try:
        import torch
        torch.set_num_threads(1)
    except Exception:
        pass


def _hypervolume(points, ref_complexity: float, ref_mse: float) -> float:
    """Dominated area under (ref_complexity, ref_mse) in normalised space.

    Complexity is normalised by the reference; MSE by the reference too. Points
    beyond the reference are clipped. Returns the area the front dominates — a
    scalar front-quality summary (larger is better).
    """
    pts = []
    for c, m in points:
        if not np.isfinite(m):
            continue
        c = min(c, ref_complexity)
        m = min(m, ref_mse)
        pts.append((c / ref_complexity, m / ref_mse))
    if not pts:
        return 0.0
    # Sort by complexity ascending; sweep the staircase of non-dominated points.
    pts = sorted(set(pts))
    best_m = float("inf")
    staircase = []
    for c, m in pts:
        if m < best_m:
            staircase.append((c, m))
            best_m = m
    area = 0.0
    prev_c = 0.0
    for c, m in staircase:
        area += (c - prev_c) * (1.0 - m)   # area between this step and the top (mse=0)
        prev_c = c
    area += (1.0 - prev_c) * (1.0 - staircase[-1][1])  # extend to ref complexity
    return float(area)


def _fit_mode(eq_name: str, mode: str, refined: bool, seed: int, budget: dict) -> dict:
    from equations import get_policy_suite, make_split
    from nsr_engine import NSREngine

    eq = next(e for e in get_policy_suite() if e.name == eq_name)
    split = make_split(eq, rows=budget["rows"], noise=_NOISE, seed=1000 + seed)
    X, y = split["X_train"], split["y_train"]
    unary = tuple(dict.fromkeys(("square", "abs", "log") + tuple(eq.extra_unary)))

    if mode == "sweep":
        kw = dict(n_lambda=budget["n_lambda"], lambda_min=1e-4, lambda_max=1e-1, lr=1e-3)
    elif mode == "single":
        kw = dict(lambda_grid=[1e-4], lr=1e-3)          # one policy, pure accuracy
    elif mode == "random":
        kw = dict(n_lambda=budget["n_lambda"], lambda_min=1e-4, lambda_max=1e-1, lr=0.0)
    else:
        raise ValueError(mode)

    kwargs = dict(
        n_iters=budget["n_iters"], batch_size=budget["batch_size"],
        max_len=budget["max_len"], hidden_dim=budget["hidden_dim"],
        embed_dim=budget["embed_dim"], unary_ops=unary,
        prefilter_per_complexity=budget["prefilter_per_complexity"],
        exact_prefilter_multiple=4, random_state=seed, device=os.environ.get("NSR_BENCH_DEVICE", "cpu"),
        # Sweep hygiene: `save_front` is on by default and would drop a CSV
        # per fit into the working directory; this driver records what it
        # needs in its own results file.
        save_front=False,
        # Pinned: NSREngine boosts by default since 0.7.0, and an ablation of
        # the policy must vary only the policy.
        boosting=False,
        # Pinned: the engine refines its own front by default since 0.6.0, so
        # the "unrefined" arm must turn that off; the refined arm then applies
        # optimize_front post hoc, as before.
        refine_constants=False, **kw,
    )
    t0 = time.perf_counter()
    try:
        front = NSREngine(**kwargs).fit(X, y)
        if refined:
            from nsr_engine import optimize_front
            front = optimize_front(front, X, y)
    except Exception as exc:
        return dict(equation=eq_name, tier=eq.tier, mode=mode, refined=int(refined),
                    seed=seed, hypervolume=float("nan"), coverage=0, n_front=0,
                    best_mse=float("nan"), elbow_complexity=0,
                    fit_seconds=time.perf_counter() - t0, status="error",
                    detail=repr(exc)[:120])
    secs = time.perf_counter() - t0

    pts = [(p.complexity, p.mse) for p in front.points if np.isfinite(p.mse)]
    if not pts:
        return dict(equation=eq_name, tier=eq.tier, mode=mode, refined=int(refined),
                    seed=seed, hypervolume=0.0, coverage=0, n_front=len(front.points),
                    best_mse=float("nan"), elbow_complexity=0, fit_seconds=secs,
                    status="ok", detail="empty front")
    # Reference point: a bit beyond the worst complexity and the mean-predictor MSE.
    ref_c = max(c for c, _ in pts) + 1
    ref_m = float(np.var(y.to_numpy(np.float64))) or 1.0
    hv = _hypervolume(pts, ref_c, ref_m)
    coverage = len({c for c, _ in pts})
    best_mse = min(m for _, m in pts)
    try:
        elbow_cx = front.elbow().complexity
    except Exception:
        elbow_cx = 0
    return dict(equation=eq_name, tier=eq.tier, mode=mode, refined=int(refined),
                seed=seed, hypervolume=hv, coverage=coverage, n_front=len(front.points),
                best_mse=best_mse, elbow_complexity=elbow_cx, fit_seconds=secs,
                status="ok", detail="")


def _job(q, eq_name, mode, refined, seed, budget):
    _worker_init()
    try:
        rec = _fit_mode(eq_name, mode, refined, seed, budget)
    except Exception as exc:
        rec = dict(equation=eq_name, tier="", mode=mode, refined=int(refined),
                   seed=seed, hypervolume=float("nan"), coverage=0, n_front=0,
                   best_mse=float("nan"), elbow_complexity=0, fit_seconds=float("nan"),
                   status="error", detail=repr(exc)[:120])
    q.put(rec)


def _budget(pilot: bool) -> dict:
    if pilot:
        return dict(rows=3000, n_lambda=3, n_iters=30, batch_size=48, max_len=12,
                    hidden_dim=64, embed_dim=24, prefilter_per_complexity=6)
    return dict(rows=20000, n_lambda=6, n_iters=60, batch_size=48, max_len=14,
                hidden_dim=64, embed_dim=24, prefilter_per_complexity=6)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--pilot", action="store_true")
    ap.add_argument("--timeout", type=float, default=420.0)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    from equations import get_policy_suite

    budget = _budget(args.pilot)
    if args.pilot:
        eqs = ["square_plus_linear", "poly_trig_mix"]
        seeds = (0,)
        out = args.out or _RESULTS / "ablations_pilot.csv"
    else:
        eqs = [e.name for e in get_policy_suite()]
        seeds = _SEEDS
        out = args.out or _RESULTS / "ablations.csv"

    jobs = [(e, mode, refined, s, budget)
            for s in seeds for e in eqs for mode in _MODES for refined in (False, True)]

    out.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if out.exists():
        for r in csv.DictReader(out.open()):
            done.add((r["equation"], r["mode"], int(r["refined"]), int(r["seed"])))
    pending = [j for j in jobs if (j[0], j[1], int(j[2]), j[3]) not in done]
    print(f"[ablations] {len(jobs)} jobs, {len(done)} done, {len(pending)} pending, "
          f"workers={args.workers}, timeout={args.timeout:.0f}s", flush=True)
    if not pending:
        print("[ablations] nothing to do."); return

    ctx = mp.get_context("spawn")
    inflight: dict = {}
    queue = list(pending)
    total = len(pending); completed = 0
    write_header = not out.exists()
    t0 = time.perf_counter()
    with out.open("a", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=_FIELDS)
        if write_header:
            w.writeheader(); fh.flush()

        def emit(rec):
            nonlocal completed
            w.writerow({k: rec.get(k, "") for k in _FIELDS}); fh.flush()
            completed += 1
            el = time.perf_counter() - t0
            hv = rec.get("hypervolume")
            hvs = f"{hv:.3f}" if isinstance(hv, float) and hv == hv else " nan"
            print(f"[{completed:>3}/{total}] {rec['equation']:<20} {rec['mode']:<6} "
                  f"ref={rec['refined']} seed={rec['seed']} HV={hvs} "
                  f"{rec['status']:<7} | {el/60:5.1f}m", flush=True)

        while queue or inflight:
            while queue and len(inflight) < args.workers:
                e, mode, refined, s, bud = queue.pop(0)
                q = ctx.Queue()
                p = ctx.Process(target=_job, args=(q, e, mode, refined, s, bud), daemon=True)
                p.start()
                inflight[p] = [time.time() + args.timeout, (e, mode, refined, s), q]
            time.sleep(0.5)
            for p in list(inflight):
                deadline, key, q = inflight[p]
                if p.is_alive() and time.time() > deadline:
                    p.terminate(); p.join(3)
                    if p.is_alive():
                        p.kill(); p.join()
                    del inflight[p]
                    e, mode, refined, s = key
                    emit(dict(equation=e, tier="", mode=mode, refined=int(refined),
                              seed=s, hypervolume=float("nan"), coverage=0, n_front=0,
                              best_mse=float("nan"), elbow_complexity=0,
                              fit_seconds=float("nan"), status="timeout",
                              detail=f"exceeded {args.timeout:.0f}s"))
                elif not p.is_alive():
                    p.join()
                    try:
                        rec = q.get(timeout=10)
                    except Exception:
                        e, mode, refined, s = key
                        rec = dict(equation=e, tier="", mode=mode, refined=int(refined),
                                   seed=s, hypervolume=float("nan"), coverage=0,
                                   n_front=0, best_mse=float("nan"), elbow_complexity=0,
                                   fit_seconds=float("nan"), status="error",
                                   detail="worker died")
                    del inflight[p]
                    emit(rec)
    print(f"[ablations] done in {(time.perf_counter()-t0)/60:.1f} min -> {out}")


if __name__ == "__main__":
    main()
