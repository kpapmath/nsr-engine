"""Method wrappers that fit one equation and return a common result record.

Three methods share one protocol: fit on the training split, pick the front
point with the lowest *validation* RMSE, and report *test* metrics for that
point.  Keeping selection identical across methods is what makes the numbers
comparable.

    * NSR    -- ``NSREngine`` with the learned GRU policy (``lr > 0``).
    * Random -- the same engine with ``lr = 0`` so the policy stays frozen at
                random init: a pure random search over the identical operator
                library, sampler, exact-scoring and Pareto machinery.  Any gap
                between NSR and Random is attributable to the learned policy.
    * PySR   -- genetic-programming baseline.  Imported lazily; if PySR (and
                its Julia backend) is not installed the runner returns a
                ``skipped`` result instead of raising.
"""

from __future__ import annotations

import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

# Make the in-repo source importable without installing the package, mirroring
# examples/pipeline_common.py.
_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC = _REPO_ROOT / "src"
if _SRC.exists() and str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from nsr_engine import NSREngine  # noqa: E402

_DEFAULT_UNARY = ("square", "abs", "log")


@dataclass
class Budget:
    """Search budget shared by NSR and the Random baseline (kept identical)."""

    n_iters: int = 60
    n_lambda: int = 4
    batch_size: int = 48
    max_len: int = 13
    hidden_dim: int = 64
    embed_dim: int = 24
    prefilter_per_complexity: int = 8
    # Caps how many candidates per complexity survive to exact scoring; keeping
    # it bounded is what stops a large "hard-search" space from exploding the
    # exact-evaluation cost.
    exact_prefilter_multiple: int = 8
    # Distractor unary ops added to *every* equation's search space (identically
    # for NSR, Random and PySR). They enlarge the branching factor without
    # changing which targets are representable -- the lever that turns coverage
    # from easy into hard.
    distractors: tuple[str, ...] = ()
    # PySR budget, sized to be roughly time-comparable on CPU.
    pysr_niterations: int = 40
    pysr_populations: int = 15


@dataclass
class MethodResult:
    equation: str
    tier: str
    method: str
    seed: int
    test_r2: float
    test_rmse: float
    val_rmse: float
    complexity: int
    n_front: int
    fit_seconds: float
    selected: str
    status: str = "ok"  # "ok" | "skipped" | "error"
    detail: str = ""


# --------------------------------------------------------------------------
# Metrics + sympy prediction
# --------------------------------------------------------------------------
def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


def r2_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    ss_res = float(np.sum((y_true - y_pred) ** 2))
    ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2))
    if ss_tot == 0.0:
        return 0.0 if ss_res > 0 else 1.0
    return 1.0 - ss_res / ss_tot


def predict_sympy(expr: object, X: pd.DataFrame) -> np.ndarray | None:
    """Evaluate a sympy expression over the columns of ``X``."""
    import sympy as sp

    symbols = [sp.Symbol(col) for col in X.columns]
    try:
        fn = sp.lambdify(symbols, expr, modules="numpy")
        pred = np.asarray(
            fn(*(X[col].to_numpy(dtype=np.float64) for col in X.columns)),
            dtype=np.float64,
        )
    except Exception:
        return None
    if pred.ndim == 0:
        pred = np.full(len(X), float(pred), dtype=np.float64)
    return pred


def _select_and_score(
    candidates: list[tuple[object, int]],
    split: dict,
    *,
    equation: str,
    tier: str,
    method: str,
    seed: int,
    fit_seconds: float,
) -> MethodResult:
    """Pick the candidate with lowest validation RMSE, report test metrics."""
    X_val, y_val = split["X_val"], split["y_val"].to_numpy(dtype=np.float64)
    X_test, y_test = split["X_test"], split["y_test"].to_numpy(dtype=np.float64)

    best = None  # (val_rmse, complexity, expr)
    for expr, complexity in candidates:
        pred = predict_sympy(expr, X_val)
        if pred is None:
            continue
        mask = np.isfinite(pred) & np.isfinite(y_val)
        if int(mask.sum()) < 2:
            continue
        v = rmse(y_val[mask], pred[mask])
        if best is None or v < best[0]:
            best = (v, complexity, expr)

    if best is None:
        return MethodResult(
            equation, tier, method, seed,
            test_r2=float("nan"), test_rmse=float("nan"), val_rmse=float("nan"),
            complexity=0, n_front=len(candidates), fit_seconds=fit_seconds,
            selected="", status="error", detail="no finite candidate on validation",
        )

    val_rmse, complexity, expr = best
    pred_test = predict_sympy(expr, X_test)
    mask = np.isfinite(pred_test) & np.isfinite(y_test)
    if int(mask.sum()) < 2:
        test_r2 = float("nan")
        test_rmse = float("nan")
    else:
        test_r2 = r2_score(y_test[mask], pred_test[mask])
        test_rmse = rmse(y_test[mask], pred_test[mask])

    return MethodResult(
        equation, tier, method, seed,
        test_r2=test_r2, test_rmse=test_rmse, val_rmse=val_rmse,
        complexity=complexity, n_front=len(candidates), fit_seconds=fit_seconds,
        selected=str(expr)[:80],
    )


# --------------------------------------------------------------------------
# NSR + Random (same engine, learning toggled by lr)
# --------------------------------------------------------------------------
def engine_kwargs(
    eq,
    budget: Budget,
    *,
    seed: int,
    learn: bool,
    engine_overrides: dict | None = None,
) -> dict:
    """Exact ``NSREngine`` constructor kwargs for NSR (``learn``) or Random.

    Factored out of :func:`_run_engine` so that other sweeps can build the
    *identical* engine while scoring its front differently (see
    ``benchmarks/policy_contribution``).  Keeping one definition is what makes
    "NSR and Random differ only in ``lr``" checkable rather than asserted.
    """
    unary = tuple(
        dict.fromkeys(_DEFAULT_UNARY + tuple(eq.extra_unary) + tuple(budget.distractors))
    )
    kwargs = dict(
        n_iters=budget.n_iters,
        n_lambda=budget.n_lambda,
        batch_size=budget.batch_size,
        max_len=budget.max_len,
        hidden_dim=budget.hidden_dim,
        embed_dim=budget.embed_dim,
        prefilter_per_complexity=budget.prefilter_per_complexity,
        exact_prefilter_multiple=budget.exact_prefilter_multiple,
        unary_ops=unary,
        lr=1e-3 if learn else 0.0,
        random_state=seed,
        device=os.environ.get("NSR_BENCH_DEVICE", "cpu"),
        # Sweeps run thousands of fits; each writes its own front where the
        # driver wants it, so the engine must not also drop a file per fit
        # into the working directory (`save_front` is on by default).
        save_front=False,
        # Pinned: NSREngine boosts by default since 0.7.0, and every published
        # result here was measured against a single fit.  A sweep that wants
        # boosting passes it through engine_overrides.
        boosting=False,
    )
    if engine_overrides:
        kwargs.update(engine_overrides)
    return kwargs


def _run_engine(
    eq,
    split: dict,
    budget: Budget,
    *,
    seed: int,
    learn: bool,
    method_label: str | None = None,
    engine_overrides: dict | None = None,
) -> MethodResult:
    method = method_label or ("nsr" if learn else "random")
    engine = NSREngine(**engine_kwargs(
        eq, budget, seed=seed, learn=learn, engine_overrides=engine_overrides
    ))
    t0 = time.perf_counter()
    try:
        front = engine.fit(split["X_train"], split["y_train"])
    except Exception as exc:  # keep one bad fit from killing the sweep
        return MethodResult(
            eq.name, eq.tier, method, seed,
            test_r2=float("nan"), test_rmse=float("nan"), val_rmse=float("nan"),
            complexity=0, n_front=0, fit_seconds=time.perf_counter() - t0,
            selected="", status="error", detail=repr(exc)[:120],
        )
    fit_seconds = time.perf_counter() - t0
    candidates = [(p.sympy_expr, p.complexity) for p in front.points]
    return _select_and_score(
        candidates, split,
        equation=eq.name, tier=eq.tier, method=method, seed=seed,
        fit_seconds=fit_seconds,
    )


def run_nsr(eq, split, budget, *, seed):
    return _run_engine(eq, split, budget, seed=seed, learn=True)


def run_random(eq, split, budget, *, seed):
    return _run_engine(eq, split, budget, seed=seed, learn=False)


# --------------------------------------------------------------------------
# PySR
# --------------------------------------------------------------------------
def run_pysr(eq, split, budget: Budget, *, seed) -> MethodResult:
    try:
        from pysr import PySRRegressor
    except Exception as exc:
        return MethodResult(
            eq.name, eq.tier, "pysr", seed,
            test_r2=float("nan"), test_rmse=float("nan"), val_rmse=float("nan"),
            complexity=0, n_front=0, fit_seconds=0.0, selected="",
            status="skipped", detail=f"pysr unavailable: {type(exc).__name__}",
        )

    # Map NSR's operator vocabulary onto PySR's operator names.
    unary_map = {
        "square": "square", "abs": "abs", "log": "log",
        "sin": "sin", "cos": "cos", "exp": "exp", "sqrt": "sqrt",
    }
    needed = dict.fromkeys(
        _DEFAULT_UNARY + tuple(eq.extra_unary) + tuple(budget.distractors)
    )
    unary_ops = [unary_map[u] for u in needed if u in unary_map]

    model = PySRRegressor(
        niterations=budget.pysr_niterations,
        populations=budget.pysr_populations,
        binary_operators=["+", "-", "*", "/"],
        unary_operators=unary_ops,
        random_state=seed,
        deterministic=True,
        procs=0,
        parallelism="serial",
        progress=False,
        verbosity=0,
        temp_equation_file=True,
    )
    t0 = time.perf_counter()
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

    # PySR names its features x0, x1, ... only if we relabel; it defaults to
    # x0.. too, but its sympy uses the same symbols we pass as column names.
    import sympy as sp

    cols = list(split["X_train"].columns)
    eqs = model.equations_
    candidates: list[tuple[object, int]] = []
    for i in range(len(eqs)):
        try:
            expr = model.sympy(i)
        except Exception:
            continue
        # PySR symbols are x0, x1, ...; rename to our column names positionally.
        pysr_syms = sorted(expr.free_symbols, key=lambda s: str(s))
        subs = {}
        for s in pysr_syms:
            name = str(s)
            if name.startswith("x") and name[1:].isdigit():
                idx = int(name[1:])
                if idx < len(cols):
                    subs[s] = sp.Symbol(cols[idx])
        expr = expr.subs(subs)
        candidates.append((expr, int(eqs.iloc[i]["complexity"])))

    return _select_and_score(
        candidates, split,
        equation=eq.name, tier=eq.tier, method="pysr", seed=seed,
        fit_seconds=fit_seconds,
    )


RUNNERS = {"nsr": run_nsr, "random": run_random, "pysr": run_pysr}
