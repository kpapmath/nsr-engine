"""PySR runner with the large-data knobs its base runner does not expose.

``runners.run_pysr`` is frozen (paper reproduction), so this is a separate
runner that adds ``batching`` / ``batch_size`` / ``precision`` and takes its
operator vocabulary from ``operators``.

**Determinism vs. throughput.**  PySR enforces that ``deterministic=True``
requires ``parallelism="serial"`` (``pysr/sr.py:1865``), i.e. one thread.  At
6M training rows that single thread is the dominant cost of the whole sweep.
The comparison keeps determinism -- results must be re-runnable -- and accepts
that some 10M cells will hit the driver's wall-clock kill and be recorded as
``status="timeout"``.  Those counts are a reported result, not a swept-away
failure.

**What batching does and does not buy.**  Per PySR's own docstring, batching
compares population members on minibatches but *"Still uses full dataset for
comparing against hall of fame"*.  So it removes the
``O(population x generations x N)`` term and leaves an ``O(hof updates x N)``
one.  ``calibrate.py`` measures what survives rather than assuming.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import sympy as sp

_HERE = Path(__file__).resolve().parent
for _p in (str(_HERE), str(_HERE.parent)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import operators  # noqa: E402
import threads  # noqa: E402
from runners import MethodResult  # noqa: E402
from selection import select_and_score  # noqa: E402


def available() -> bool:
    try:
        import pysr  # noqa: F401
        return True
    except Exception:
        return False


def run_pysr_scaled(eq, split, budget, *, seed) -> MethodResult:
    t0 = time.perf_counter()
    try:
        from pysr import PySRRegressor
    except Exception as exc:
        return MethodResult(
            eq.name, eq.tier, "pysr", seed,
            test_r2=float("nan"), test_rmse=float("nan"), val_rmse=float("nan"),
            complexity=0, n_front=0, fit_seconds=0.0, selected="",
            status="skipped", detail=f"pysr unavailable: {type(exc).__name__}",
        )

    binary_ops, unary_ops = operators.pysr_operators(tuple(eq.extra_unary))

    # PySR is the one method that cannot both use many cores and stay
    # reproducible: deterministic=True *requires* parallelism="serial"
    # (pysr/sr.py:1865). With a multi-core budget we take the cores and record
    # deterministic=False on the row; with a single core we keep determinism.
    # The budget object can force either regardless, via pysr_parallelism.
    n_threads = threads.budget()
    forced = getattr(budget, "pysr_parallelism", None)
    if forced and forced != "auto":
        parallelism = forced
        deterministic = bool(getattr(budget, "pysr_deterministic", True))
        procs = int(getattr(budget, "pysr_procs", 0))
    elif n_threads > 1:
        parallelism, deterministic, procs = "multithreading", False, n_threads
    else:
        parallelism, deterministic, procs = "serial", True, 0

    model = PySRRegressor(
        niterations=budget.pysr_niterations,
        populations=budget.pysr_populations,
        binary_operators=binary_ops,
        unary_operators=unary_ops,
        batching=bool(getattr(budget, "pysr_batching", False)),
        batch_size=int(getattr(budget, "pysr_batch_size", 1000)),
        precision=int(getattr(budget, "pysr_precision", 32)),
        random_state=seed,
        deterministic=deterministic,
        procs=procs,
        parallelism=parallelism,
        progress=False,
        verbosity=0,
        temp_equation_file=True,
    )
    try:
        model.fit(split["X_train"].to_numpy(), split["y_train"].to_numpy())
    except Exception as exc:
        return MethodResult(
            eq.name, eq.tier, "pysr", seed,
            test_r2=float("nan"), test_rmse=float("nan"), val_rmse=float("nan"),
            complexity=0, n_front=0, fit_seconds=time.perf_counter() - t0,
            selected="", status="error", detail=repr(exc)[:120],
        )
    fit_seconds = time.perf_counter() - t0

    # PySR labels features x0, x1, ... positionally; rename onto our column
    # names so every method's expressions live in the same symbol namespace.
    cols = list(split["X_train"].columns)
    eqs = model.equations_
    candidates: list[tuple[object, int]] = []
    for i in range(len(eqs)):
        try:
            expr = model.sympy(i)
        except Exception:
            continue
        subs = {}
        for s in expr.free_symbols:
            name = str(s)
            if name.startswith("x") and name[1:].isdigit():
                idx = int(name[1:])
                if idx < len(cols):
                    subs[s] = sp.Symbol(cols[idx])
        candidates.append((expr.subs(subs), int(eqs.iloc[i]["complexity"])))

    if not candidates:
        return MethodResult(
            eq.name, eq.tier, "pysr", seed,
            test_r2=float("nan"), test_rmse=float("nan"), val_rmse=float("nan"),
            complexity=0, n_front=0, fit_seconds=fit_seconds, selected="",
            status="error", detail="no equation parsed into sympy",
        )

    res = select_and_score(
        candidates, split,
        equation=eq.name, tier=eq.tier, method="pysr", seed=seed,
        fit_seconds=fit_seconds,
    )
    res.detail = (f"n_eqs={len(eqs)} batching={model.batching} "
                  f"precision={model.precision} parallelism={model.parallelism} "
                  f"deterministic={model.deterministic}")
    return res
