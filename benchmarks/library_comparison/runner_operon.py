"""Operon runner (pyoperon): C++ genetic programming with a real Pareto front.

Run under ``objectives=['r2', 'length']`` so the search is NSGA2 and
``pareto_front_`` is an actual accuracy/complexity front, which lets Operon go
through the same "select the front point with the lowest validation RMSE" rule
as every other method instead of returning a single model.

Threads come from the driver's per-fit budget (``threads.budget()``).  This
matters more for Operon than for anything else here: its budget is wall clock,
so cores it does not get are generations it does not run.  Under a saturated
concurrent sweep its accuracy measurably drops (R2 0.9975 -> 0.9771 observed),
which is why running fits one at a time with every core is the cleaner setup.

Budget is matched by **wall clock** (``time_limit``), not by generation count:
Operon evaluates every candidate against the full training split, so at 6M rows
it simply completes fewer generations in its allotted time.  That is reported as
the honest result of giving each library the same seconds, not hidden.
"""

from __future__ import annotations

import re
import sys
import time
from pathlib import Path

import numpy as np
import sympy as sp

_HERE = Path(__file__).resolve().parent
for _p in (str(_HERE), str(_HERE.parent)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import operators  # noqa: E402
import threads  # noqa: E402
from runners import MethodResult  # noqa: E402
from selection import select_and_score  # noqa: E402

# Operon's InfixFormatter rounds constants to N significant digits. At its
# default 6 the printed model is a *different function* from the tree it came
# from -- a rounded 0.531132 inside a `^2` shifted predictions by 2e-5 and only
# 1 of 9 front points round-tripped. At 12+ all 9 agree, so ask for full
# float64 and let sympy carry the digits.
_PRECISION = 17

_SYMPY_LOCALS = {
    "abs": sp.Abs, "Abs": sp.Abs,
    "logabs": lambda z: sp.log(sp.Abs(z)),
    "sqrtabs": lambda z: sp.sqrt(sp.Abs(z)),
    "square": lambda z: z ** 2,
    "cbrt": lambda z: sp.sign(z) * sp.Abs(z) ** sp.Rational(1, 3),
}


def available() -> bool:
    try:
        import pyoperon  # noqa: F401
        return True
    except Exception:
        return False


def operon_infix_to_sympy(infix: str, cols: list[str]):
    """Parse one Operon infix model into sympy over the caller's column names.

    Operon names its variables ``X1..Xn`` (1-indexed) when fitted on a bare
    array, and writes powers as ``^``.  The expression is fully parenthesised,
    so the only rewrites needed are the power operator and the variable names.
    """
    s = infix.replace("^", "**")
    s = re.sub(r"\bX(\d+)\b", lambda m: cols[int(m.group(1)) - 1], s)
    return sp.sympify(s, locals=_SYMPY_LOCALS)


def run_operon(eq, split, budget, *, seed) -> MethodResult:
    t0 = time.perf_counter()
    try:
        from pyoperon.sklearn import SymbolicRegressor
    except Exception as exc:
        return MethodResult(
            eq.name, eq.tier, "operon", seed,
            test_r2=float("nan"), test_rmse=float("nan"), val_rmse=float("nan"),
            complexity=0, n_front=0, fit_seconds=0.0, selected="",
            status="skipped", detail=f"pyoperon unavailable: {type(exc).__name__}",
        )

    X = split["X_train"].to_numpy(dtype=np.float64)
    y = split["y_train"].to_numpy(dtype=np.float64)
    cols = list(split["X_train"].columns)

    model = SymbolicRegressor(
        allowed_symbols=operators.operon_allowed_symbols(tuple(eq.extra_unary)),
        # NSGA2 over (accuracy, size) so `pareto_front_` is a genuine front.
        objectives=["r2", "length"],
        time_limit=int(getattr(budget, "operon_time_limit", 60)),
        population_size=int(getattr(budget, "operon_population", 1000)),
        max_length=int(getattr(budget, "operon_max_length", 30)),
        max_depth=int(getattr(budget, "operon_max_depth", 10)),
        generations=1_000_000,   # never the binding constraint; time_limit is
        n_threads=threads.budget(),
        random_state=seed,
    )
    try:
        model.fit(X, y)
    except Exception as exc:
        return MethodResult(
            eq.name, eq.tier, "operon", seed,
            test_r2=float("nan"), test_rmse=float("nan"), val_rmse=float("nan"),
            complexity=0, n_front=0, fit_seconds=time.perf_counter() - t0,
            selected="", status="error", detail=repr(exc)[:120],
        )
    fit_seconds = time.perf_counter() - t0

    candidates: list[tuple[object, int]] = []
    for sol in model.pareto_front_:
        try:
            expr = operon_infix_to_sympy(
                model.get_model_string(sol["tree"], precision=_PRECISION), cols
            )
        except Exception:
            continue  # a model we cannot parse is dropped, not fatal
        candidates.append((expr, int(sol["tree"].Length)))

    if not candidates:
        return MethodResult(
            eq.name, eq.tier, "operon", seed,
            test_r2=float("nan"), test_rmse=float("nan"), val_rmse=float("nan"),
            complexity=0, n_front=0, fit_seconds=fit_seconds, selected="",
            status="error", detail="no front point parsed into sympy",
        )

    res = select_and_score(
        candidates, split,
        equation=eq.name, tier=eq.tier, method="operon", seed=seed,
        fit_seconds=fit_seconds,
    )
    st = getattr(model, "stats_", {}) or {}
    res.detail = (
        f"gens={st.get('generations','?')} evals={st.get('evaluation_count','?')} "
        f"front={len(model.pareto_front_)}"
    )
    return res
