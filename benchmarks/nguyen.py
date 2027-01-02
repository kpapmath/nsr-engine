"""R2 positive control: Nguyen recovery, learned policy vs. random search.

The referee point R2 (see docs/nsrlab_build_brief.md) is that a null result of
"NSR ≈ random" on the affine-reward benchmarks is uninterpretable without a
*positive control* — a setting where the learned policy is supposed to win. This
is that control: the standard Nguyen-1…12 symbolic-recovery suite, run under
**raw-error reward** (``affine_reward=False``) with **no standardization**, so
the policy must discover both structure and scale, exactly as in the original
deep-symbolic-regression evaluation.

Both methods are the *same* ``NSREngine`` on an identical grammar and budget and
differ only in the learning rate (``lr=1e-3`` for the policy, ``0.0`` for the
uniform-grammar random-search control), so any gap is the learned policy alone.

For each (benchmark, method, seed) cell we report:
    * recovered   — best test R² ≥ 0.9999 on a fresh grid (numeric exact recovery)
    * best_test_r2, best_reward (1/(1+mse)), complexity, and the expression.

Each fit runs in its own process with a hard wall-clock timeout, so a
pathological cell can never freeze the sweep (mirrors run_nsr_beats_random.py).

Usage:
    python benchmarks/nguyen.py --pilot        # 2 benchmarks x 2 seeds, fast
    python benchmarks/nguyen.py --workers 3    # full Nguyen-1..12 x 5 seeds
"""
from __future__ import annotations

import argparse
import csv
import multiprocessing as mp
import os
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np

_REPO = Path(__file__).resolve().parents[1]
_SRC = _REPO / "src"
if _SRC.exists() and str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

_RESULTS = Path(__file__).resolve().parent / "results"
_SEEDS = (0, 1, 2, 3, 4)
_RECOVERY_R2 = 0.9999


@dataclass(frozen=True)
class Nguyen:
    name: str
    n_vars: int
    fn: Callable[[np.ndarray], np.ndarray]
    domain: tuple[float, float]
    unary: tuple[str, ...]
    pretty: str
    max_len: int = 20
    const_tokens: tuple[str, ...] = field(
        default_factory=lambda: ("-1.0", "-0.5", "0.5", "1.0", "2.0")
    )


# Standard Nguyen benchmarks (Petersen et al., 2021). Domains follow the suite.
NGUYEN: list[Nguyen] = [
    Nguyen("nguyen1", 1, lambda x: x[:, 0]**3 + x[:, 0]**2 + x[:, 0], (-1, 1),
           ("square", "cube"), "x^3 + x^2 + x"),
    Nguyen("nguyen2", 1, lambda x: x[:, 0]**4 + x[:, 0]**3 + x[:, 0]**2 + x[:, 0],
           (-1, 1), ("square", "cube"), "x^4 + x^3 + x^2 + x", max_len=24),
    Nguyen("nguyen3", 1,
           lambda x: x[:, 0]**5 + x[:, 0]**4 + x[:, 0]**3 + x[:, 0]**2 + x[:, 0],
           (-1, 1), ("square", "cube"), "x^5 + ... + x", max_len=28),
    Nguyen("nguyen4", 1,
           lambda x: sum(x[:, 0]**k for k in range(1, 7)), (-1, 1),
           ("square", "cube"), "x^6 + ... + x", max_len=30),
    Nguyen("nguyen5", 1, lambda x: np.sin(x[:, 0]**2) * np.cos(x[:, 0]) - 1.0,
           (-1, 1), ("sin", "cos", "square"), "sin(x^2)cos(x) - 1"),
    Nguyen("nguyen6", 1, lambda x: np.sin(x[:, 0]) + np.sin(x[:, 0] + x[:, 0]**2),
           (-1, 1), ("sin", "square"), "sin(x) + sin(x + x^2)"),
    Nguyen("nguyen7", 1,
           lambda x: np.log(x[:, 0] + 1.0) + np.log(x[:, 0]**2 + 1.0), (0, 2),
           ("log", "square"), "log(x+1) + log(x^2+1)"),
    Nguyen("nguyen8", 1, lambda x: np.sqrt(x[:, 0]), (0, 4), ("sqrt",), "sqrt(x)"),
    Nguyen("nguyen9", 2, lambda x: np.sin(x[:, 0]) + np.sin(x[:, 1]**2), (0, 1),
           ("sin", "square"), "sin(x) + sin(y^2)"),
    Nguyen("nguyen10", 2, lambda x: 2.0 * np.sin(x[:, 0]) * np.cos(x[:, 1]), (0, 1),
           ("sin", "cos"), "2 sin(x) cos(y)"),
    Nguyen("nguyen11", 2, lambda x: np.power(x[:, 0], x[:, 1]), (0, 1),
           ("exp", "log"), "x^y = exp(y log x)"),
    Nguyen("nguyen12", 2,
           lambda x: x[:, 0]**4 - x[:, 0]**3 + 0.5 * x[:, 1]**2 - x[:, 1], (0, 1),
           ("square", "cube"), "x^4 - x^3 + 0.5 y^2 - y", max_len=28),
]
BY_NAME = {b.name: b for b in NGUYEN}


def _sample(b: Nguyen, rows: int, seed: int):
    import pandas as pd

    rng = np.random.default_rng(seed)
    lo, hi = b.domain
    data = rng.uniform(lo, hi, size=(rows, b.n_vars)).astype(np.float64)
    cols = [f"x{i}" for i in range(b.n_vars)]
    X = pd.DataFrame(data, columns=cols)
    y = pd.Series(b.fn(data))
    return X, y


@dataclass
class NguyenResult:
    benchmark: str
    method: str
    seed: int
    recovered: int
    best_test_r2: float
    best_reward: float
    complexity: int
    n_front: int
    fit_seconds: float
    selected: str
    status: str = "ok"
    detail: str = ""


_FIELDS = [f.name for f in NguyenResult.__dataclass_fields__.values()]  # type: ignore


def _r2(y, p):
    y = np.asarray(y, np.float64); p = np.asarray(p, np.float64)
    m = np.isfinite(p) & np.isfinite(y)
    if int(m.sum()) < 2:
        return float("nan")
    ss_res = float(np.sum((y[m] - p[m])**2))
    ss_tot = float(np.sum((y[m] - y[m].mean())**2))
    return 1.0 - ss_res / ss_tot if ss_tot > 0 else (1.0 if ss_res == 0 else 0.0)


def _predict(expr, X):
    import sympy as sp

    syms = [sp.Symbol(c) for c in X.columns]
    try:
        fn = sp.lambdify(syms, expr, modules="numpy")
        p = np.asarray(fn(*(X[c].to_numpy(np.float64) for c in X.columns)), np.float64)
    except Exception:
        return None
    if p.ndim == 0:
        p = np.full(len(X), float(p), np.float64)
    return p


def _fit_cell(name: str, method: str, seed: int, budget: dict) -> dict:
    from nsr_engine import NSREngine

    b = BY_NAME[name]
    Xtr, ytr = _sample(b, budget["rows"], seed=1000 + seed)
    Xte, yte = _sample(b, 2000, seed=9000 + seed)  # fresh recovery grid

    kwargs = dict(
        n_lambda=budget["n_lambda"], lambda_min=1e-4, lambda_max=1e-2,
        n_iters=budget["n_iters"], batch_size=budget["batch_size"],
        max_len=b.max_len, hidden_dim=budget["hidden_dim"], embed_dim=budget["embed_dim"],
        unary_ops=b.unary, const_tokens=b.const_tokens,
        affine_reward=False, standardize=False,   # canonical raw-error recovery
        lr=1e-3 if method == "policy" else 0.0,
        random_state=seed, device=os.environ.get("NSR_BENCH_DEVICE", "cpu"),
        # Sweep hygiene: `save_front` is on by default and would drop a CSV
        # per fit into the working directory; this driver records what it
        # needs in its own results file.
        save_front=False,
        # Pinned: NSREngine boosts by default since 0.7.0; recovery rates here
        # are measured against a single fit.
        boosting=False,
        prefilter_per_complexity=budget["prefilter_per_complexity"],
        exact_prefilter_multiple=4,
    )
    t0 = time.perf_counter()
    try:
        front = NSREngine(**kwargs).fit(Xtr, ytr)
    except Exception as exc:
        return dict(benchmark=name, method=method, seed=seed, recovered=0,
                    best_test_r2=float("nan"), best_reward=float("nan"),
                    complexity=0, n_front=0, fit_seconds=time.perf_counter() - t0,
                    selected="", status="error", detail=repr(exc)[:120])
    secs = time.perf_counter() - t0

    best = None  # (test_r2, complexity, expr, train_mse)
    for pt in front.points:
        p = _predict(pt.sympy_expr, Xte)
        if p is None:
            continue
        r2 = _r2(yte.to_numpy(np.float64), p)
        if best is None or r2 > best[0]:
            best = (r2, pt.complexity, pt.sympy_expr, pt.mse)
    if best is None:
        return dict(benchmark=name, method=method, seed=seed, recovered=0,
                    best_test_r2=float("nan"), best_reward=float("nan"),
                    complexity=0, n_front=len(front.points), fit_seconds=secs,
                    selected="", status="error", detail="no finite candidate")

    r2, cx, expr, train_mse = best
    reward = 1.0 / (1.0 + float(train_mse)) if np.isfinite(train_mse) else float("nan")
    return dict(benchmark=name, method=method, seed=seed,
                recovered=int(r2 >= _RECOVERY_R2), best_test_r2=r2,
                best_reward=reward, complexity=int(cx), n_front=len(front.points),
                fit_seconds=secs, selected=str(expr)[:80], status="ok", detail="")


# --------------------------------------------------------------------------
# process-per-job timeout scheduler (same technique as run_nsr_beats_random.py)
# --------------------------------------------------------------------------
def _worker_init():
    for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
              "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        os.environ[v] = "1"
    try:
        import torch
        torch.set_num_threads(1)
    except Exception:
        pass


def _job(q, name, method, seed, budget):
    _worker_init()
    try:
        rec = _fit_cell(name, method, seed, budget)
    except Exception as exc:
        rec = dict(benchmark=name, method=method, seed=seed, recovered=0,
                   best_test_r2=float("nan"), best_reward=float("nan"), complexity=0,
                   n_front=0, fit_seconds=float("nan"), selected="",
                   status="error", detail=repr(exc)[:120])
    q.put(rec)


def _timeout_rec(name, method, seed, timeout):
    return dict(benchmark=name, method=method, seed=seed, recovered=0,
                best_test_r2=float("nan"), best_reward=float("nan"), complexity=0,
                n_front=0, fit_seconds=float("nan"), selected="",
                status="timeout", detail=f"exceeded {timeout:.0f}s")


def _budget(pilot: bool) -> dict:
    if pilot:
        return dict(rows=500, n_lambda=2, n_iters=40, batch_size=48,
                    hidden_dim=64, embed_dim=24, prefilter_per_complexity=6)
    return dict(rows=1000, n_lambda=3, n_iters=150, batch_size=64,
                hidden_dim=128, embed_dim=32, prefilter_per_complexity=8)


def _hparam_grid():
    """R2 second deliverable: (entropy_weight, epsilon, lr) sensitivity grid."""
    import itertools

    betas = (0.0, 0.005, 0.02)
    epsilons = (0.02, 0.05, 0.1)
    lrs = (3e-4, 1e-3, 3e-3)
    return list(itertools.product(betas, epsilons, lrs))


def _fit_hparam(name: str, beta: float, eps: float, lr: float, seed: int,
                budget: dict) -> dict:
    """One hparam point on one benchmark: best test R² of the learned policy."""
    from nsr_engine import NSREngine

    b = BY_NAME[name]
    Xtr, ytr = _sample(b, budget["rows"], seed=1000 + seed)
    Xte, yte = _sample(b, 2000, seed=9000 + seed)
    kwargs = dict(
        n_lambda=budget["n_lambda"], lambda_min=1e-4, lambda_max=1e-2,
        n_iters=budget["n_iters"], batch_size=budget["batch_size"],
        max_len=b.max_len, hidden_dim=budget["hidden_dim"],
        embed_dim=budget["embed_dim"], unary_ops=b.unary, const_tokens=b.const_tokens,
        affine_reward=False, standardize=False,
        entropy_weight=beta, elite_frac=eps, lr=lr,
        random_state=seed, device=os.environ.get("NSR_BENCH_DEVICE", "cpu"),
        # Sweep hygiene: `save_front` is on by default and would drop a CSV
        # per fit into the working directory; this driver records what it
        # needs in its own results file.
        save_front=False,
        # Pinned: NSREngine boosts by default since 0.7.0; recovery rates here
        # are measured against a single fit.
        boosting=False,
        prefilter_per_complexity=budget["prefilter_per_complexity"],
        exact_prefilter_multiple=4,
    )
    t0 = time.perf_counter()
    try:
        front = NSREngine(**kwargs).fit(Xtr, ytr)
    except Exception as exc:
        return dict(benchmark=name, entropy_weight=beta, epsilon=eps, lr=lr,
                    seed=seed, best_test_r2=float("nan"), recovered=0,
                    fit_seconds=time.perf_counter() - t0, status="error",
                    detail=repr(exc)[:120])
    secs = time.perf_counter() - t0
    best = float("-inf")
    for pt in front.points:
        p = _predict(pt.sympy_expr, Xte)
        if p is None:
            continue
        best = max(best, _r2(yte.to_numpy(np.float64), p))
    if not np.isfinite(best):
        best = float("nan")
    return dict(benchmark=name, entropy_weight=beta, epsilon=eps, lr=lr, seed=seed,
                best_test_r2=best, recovered=int(np.isfinite(best) and best >= _RECOVERY_R2),
                fit_seconds=secs, status="ok", detail="")


def _hparam_job(q, name, beta, eps, lr, seed, budget):
    _worker_init()
    try:
        rec = _fit_hparam(name, beta, eps, lr, seed, budget)
    except Exception as exc:
        rec = dict(benchmark=name, entropy_weight=beta, epsilon=eps, lr=lr, seed=seed,
                   best_test_r2=float("nan"), recovered=0, fit_seconds=float("nan"),
                   status="error", detail=repr(exc)[:80])
    q.put(rec)


def _run_hparam(workers: int, timeout: float, out: Path | None = None):
    """Sweep (beta, eps, lr) on one Nguyen + one synthetic-style cell."""
    _HP_FIELDS = ["benchmark", "entropy_weight", "epsilon", "lr", "seed",
                  "best_test_r2", "recovered", "fit_seconds", "status", "detail"]
    out = out or _RESULTS / "nguyen_hparam.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    budget = _budget(pilot=True)
    cells = ["nguyen1", "nguyen5"]  # one polynomial + one trig target
    seeds = (0,)
    jobs = [(c, b, e, l, s) for s in seeds for c in cells for (b, e, l) in _hparam_grid()]

    done = set()
    if out.exists():
        for r in csv.DictReader(out.open()):
            done.add((r["benchmark"], r["entropy_weight"], r["epsilon"], r["lr"], r["seed"]))
    pending = [j for j in jobs
               if (j[0], str(j[1]), str(j[2]), str(j[3]), str(j[4])) not in done]
    print(f"[hparam] {len(jobs)} points, {len(pending)} pending", flush=True)
    if not pending:
        print("[hparam] nothing to do."); return

    ctx = mp.get_context("spawn")
    write_header = not out.exists()

    def run_one(name, beta, eps, lr, seed):
        q = ctx.Queue()
        p = ctx.Process(target=_hparam_job,
                        args=(q, name, beta, eps, lr, seed, budget), daemon=True)
        p.start(); p.join(timeout)
        if p.is_alive():
            p.terminate(); p.join(3)
            if p.is_alive():
                p.kill(); p.join()
            return dict(benchmark=name, entropy_weight=beta, epsilon=eps, lr=lr,
                        seed=seed, best_test_r2=float("nan"), recovered=0,
                        fit_seconds=float("nan"), status="timeout", detail="")
        try:
            return q.get(timeout=10)
        except Exception:
            return dict(benchmark=name, entropy_weight=beta, epsilon=eps, lr=lr,
                        seed=seed, best_test_r2=float("nan"), recovered=0,
                        fit_seconds=float("nan"), status="error", detail="no result")

    with out.open("a", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=_HP_FIELDS)
        if write_header:
            w.writeheader(); fh.flush()
        for i, (name, beta, eps, lr, seed) in enumerate(pending, 1):
            rec = run_one(name, beta, eps, lr, seed)
            w.writerow({k: rec.get(k, "") for k in _HP_FIELDS}); fh.flush()
            r2 = rec.get("best_test_r2")
            r2s = f"{r2:.4f}" if isinstance(r2, float) and r2 == r2 else "nan"
            print(f"[hparam {i}/{len(pending)}] {name} b={beta} e={eps} lr={lr} "
                  f"R2={r2s} {rec['status']}", flush=True)
    print(f"[hparam] done -> {out}")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--pilot", action="store_true",
                    help="2 benchmarks (nguyen1, nguyen5) x 2 seeds, small budget.")
    ap.add_argument("--hparam", action="store_true",
                    help="Run the (entropy_weight, epsilon, lr) sensitivity sweep instead.")
    ap.add_argument("--timeout", type=float, default=360.0)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    if args.hparam:
        _run_hparam(args.workers, args.timeout, args.out)
        return

    budget = _budget(args.pilot)
    if args.pilot:
        names, seeds = ["nguyen1", "nguyen5"], (0, 1)
        out = args.out or _RESULTS / "nguyen_pilot.csv"
    else:
        names, seeds = [b.name for b in NGUYEN], _SEEDS
        out = args.out or _RESULTS / "nguyen.csv"

    jobs = [(n, m, s, budget) for s in seeds for n in names
            for m in ("policy", "random")]

    out.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if out.exists():
        for r in csv.DictReader(out.open()):
            done.add((r["benchmark"], r["method"], int(r["seed"])))
    pending = [j for j in jobs if (j[0], j[1], j[2]) not in done]
    print(f"[nguyen] {len(jobs)} jobs, {len(done)} done, {len(pending)} pending, "
          f"workers={args.workers}, timeout={args.timeout:.0f}s", flush=True)
    if not pending:
        print("[nguyen] nothing to do."); return

    ctx = mp.get_context("spawn")
    inflight: dict = {}
    queue = list(pending)
    total = len(pending)
    completed = 0
    write_header = not out.exists()
    t_start = time.perf_counter()
    with out.open("a", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=_FIELDS)
        if write_header:
            w.writeheader(); fh.flush()

        def emit(rec):
            nonlocal completed
            w.writerow({k: rec.get(k, "") for k in _FIELDS}); fh.flush()
            completed += 1
            el = time.perf_counter() - t_start
            r2 = rec.get("best_test_r2")
            r2s = f"{r2:.4f}" if isinstance(r2, float) and r2 == r2 else "  nan"
            print(f"[{completed:>3}/{total}] {rec['benchmark']:<9} {rec['method']:<6} "
                  f"seed={rec['seed']} rec={rec['recovered']} R2={r2s} "
                  f"{rec['status']:<7} | {el/60:5.1f}m", flush=True)

        while queue or inflight:
            while queue and len(inflight) < args.workers:
                name, method, seed, bud = queue.pop(0)
                q = ctx.Queue()
                p = ctx.Process(target=_job, args=(q, name, method, seed, bud), daemon=True)
                p.start()
                inflight[p] = [time.time() + args.timeout, (name, method, seed), q]
            time.sleep(0.5)
            for p in list(inflight):
                deadline, key, q = inflight[p]
                if p.is_alive() and time.time() > deadline:
                    p.terminate(); p.join(3)
                    if p.is_alive():
                        p.kill(); p.join()
                    del inflight[p]
                    emit(_timeout_rec(*key, args.timeout))
                elif not p.is_alive():
                    p.join()
                    try:
                        rec = q.get(timeout=10)
                    except Exception:
                        rec = dict(benchmark=key[0], method=key[1], seed=key[2],
                                   recovered=0, best_test_r2=float("nan"),
                                   best_reward=float("nan"), complexity=0, n_front=0,
                                   fit_seconds=float("nan"), selected="",
                                   status="error", detail="worker died")
                    del inflight[p]
                    emit(rec)
    print(f"[nguyen] done in {(time.perf_counter()-t_start)/60:.1f} min -> {out}")


if __name__ == "__main__":
    main()
