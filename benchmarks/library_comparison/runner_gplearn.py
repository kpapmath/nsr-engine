"""gplearn runner: classic tree-based GP in pure Python/NumPy.

Sits next to Operon as the *other* genetic-programming point of comparison --
Operon being a modern C++ implementation with local coefficient optimisation and
NSGA2, gplearn being the textbook Koza-style GP that most people meet first.
Where they disagree, the difference is implementation maturity rather than
paradigm.

**Protected operators are the trap here.**  gplearn does not evolve `a/b`; it
evolves a *closure* of division that returns 1.0 wherever `|b| <= 0.001`, and
similarly for `log` (0.0 near zero) and `sqrt` (of `|x|`).  Converting a program
to plain sympy `a/b` therefore scores a **different function** than the one that
was evolved -- silently, and only on the rows near the singularity.  On 2M test
rows with `b ~ U(-2,2)` roughly 500 rows sit inside that window, which is enough
to move an RMSE.  ``_GPLEARN_SYMPY`` below mirrors each closure exactly, so the
sympy expression predicts what ``est.predict`` predicts;
``test_scale_comparison.py`` pins that equality.

**Front.**  gplearn returns one best program, not a front.  A front is
reconstructed from ``est._programs`` -- every program retained across all
generations -- by taking the non-dominated set on (length, raw fitness).  That
gives the same accuracy/complexity trade-off the other methods expose, so the
shared lowest-validation-RMSE rule applies unchanged.

**Scale.**  gplearn has no working large-data lever.  ``max_samples`` looks like
one but is *statistical, not computational*: ``_parallel_evolve`` zeroes sample
**weights** while ``_Program.raw_fitness`` still calls ``self.execute(X)`` over
the whole array (``genetic.py:146-152``, ``_program.py:462``), and when
``max_samples < 1`` it evaluates a second time for the out-of-bag score.  Setting
it below 1.0 therefore makes a 10M-row fit *twice as slow* while reducing nothing.

So at large N this runner subsamples the training split explicitly, before
``fit``, and records the row count in ``scaling_mode``.  That is the honest
analogue of NSR's ``step_subsample_size`` -- with one asymmetry worth stating:
NSR draws a fresh subsample every REINFORCE iteration and so sees far more
distinct rows across a run, while gplearn sees one fixed draw throughout.
Selection and test scoring still use the full validation and test splits.
"""

from __future__ import annotations

import contextlib
import sys
import time
import warnings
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
from selection import ScaleResult, select_and_score  # noqa: E402

# Cap on how many front points get scored on the validation split. gplearn keeps
# every program of every generation, so the raw pool is population_size *
# generations; the non-dominated set is far smaller, but bound it anyway because
# validation scoring at 2M rows is not free.
_MAX_CANDIDATES = 40

# Exact sympy mirrors of gplearn's closures (gplearn/functions.py:124-143).
# Piecewise lambdifies to numpy.select, so these reproduce the closure
# element-wise rather than approximating it.
_EPS = 0.001
_GPLEARN_SYMPY = {
    "add": lambda a, b: a + b,
    "sub": lambda a, b: a - b,
    "mul": lambda a, b: a * b,
    "div": lambda a, b: sp.Piecewise((a / b, sp.Abs(b) > _EPS), (sp.Float(1.0), True)),
    "sqrt": lambda a: sp.sqrt(sp.Abs(a)),
    "log": lambda a: sp.Piecewise((sp.log(sp.Abs(a)), sp.Abs(a) > _EPS),
                                  (sp.Float(0.0), True)),
    "inv": lambda a: sp.Piecewise((1 / a, sp.Abs(a) > _EPS), (sp.Float(0.0), True)),
    "abs": sp.Abs,
    "neg": lambda a: -a,
    "sin": sp.sin,
    "cos": sp.cos,
    "tan": sp.tan,
    "max": sp.Max,
    "min": sp.Min,
    # Supplied by this module via make_function; see custom_function_set().
    "square": lambda a: a ** 2,
    "exp": sp.exp,
}


def available() -> bool:
    try:
        import gplearn  # noqa: F401
        return True
    except Exception:
        return False


def _square(x):
    return np.multiply(x, x)


def _exp(x):
    # Plain np.exp: overflow yields inf, exactly as sympy's exp does once
    # lambdified, so the round-trip stays faithful. Non-finite predictions are
    # masked downstream by the shared scorer.
    with np.errstate(over="ignore"):
        return np.exp(x)


def custom_function_set(extra_unary: tuple[str, ...]):
    """gplearn's ``function_set`` for one equation's vocabulary.

    ``square`` and ``exp`` have no gplearn built-in, so they are supplied via
    ``make_function``; everything else resolves to gplearn's own operator by
    name, protected semantics included.
    """
    from gplearn.functions import make_function

    fset: list = []
    for name in operators.gplearn_function_names(extra_unary):
        if name == "square":
            fset.append(make_function(function=_square, name="square", arity=1))
        elif name == "exp":
            fset.append(make_function(function=_exp, name="exp", arity=1))
        else:
            fset.append(name)
    return fset


def gplearn_program_to_sympy(program_text: str, cols: list[str]):
    """Parse a gplearn program string into sympy, closures and all.

    Feature names are passed to ``fit`` so programs already print as ``x0``,
    ``x1``, ... -- no positional renaming, hence no off-by-one to get wrong.
    """
    locals_ = dict(_GPLEARN_SYMPY)
    for c in cols:
        locals_[c] = sp.Symbol(c)
    return sp.sympify(program_text, locals=locals_)


def _front_from_programs(est, cols: list[str]) -> list[tuple[object, int]]:
    """Non-dominated (length, fitness) programs across every generation."""
    pool: dict[str, tuple[int, float]] = {}
    for generation in getattr(est, "_programs", []) or []:
        for prog in generation:
            if prog is None:          # gplearn drops programs outside the lineage
                continue
            fit = getattr(prog, "raw_fitness_", None)
            if fit is None or not np.isfinite(fit):
                continue
            text = str(prog)
            prev = pool.get(text)
            if prev is None or fit < prev[1]:
                pool[text] = (int(prog.length_), float(fit))

    best = getattr(est, "_program", None)
    if best is not None and str(best) not in pool:
        pool[str(best)] = (int(best.length_), float(best.raw_fitness_))

    # Pareto filter: keep a program only if nothing shorter fits at least as well.
    ordered = sorted(pool.items(), key=lambda kv: (kv[1][0], kv[1][1]))
    front, best_so_far = [], np.inf
    for text, (length, fit) in ordered:
        if fit < best_so_far:
            best_so_far = fit
            front.append((text, length))

    candidates: list[tuple[object, int]] = []
    for text, length in front[:_MAX_CANDIDATES]:
        try:
            candidates.append((gplearn_program_to_sympy(text, cols), length))
        except Exception:
            continue      # an unparseable program is dropped, not fatal
    return candidates


@contextlib.contextmanager
def _quiet_numeric():
    """Silence overflow/invalid chatter from evaluating junk programs.

    GP spends much of its time on expressions that overflow or divide by ~0.
    gplearn already handles those (the closures clamp, and a non-finite fitness
    just loses), but each one emits a NumPy RuntimeWarning, which would bury the
    sweep's own progress log. Only the reporting is suppressed, never the
    handling.
    """
    with np.errstate(all="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        yield


def run_gplearn(eq, split, budget, *, seed) -> ScaleResult | MethodResult:
    t0 = time.perf_counter()
    try:
        from gplearn.genetic import SymbolicRegressor
    except Exception as exc:
        return MethodResult(
            eq.name, eq.tier, "gplearn", seed,
            test_r2=float("nan"), test_rmse=float("nan"), val_rmse=float("nan"),
            complexity=0, n_front=0, fit_seconds=0.0, selected="",
            status="skipped", detail=f"gplearn unavailable: {type(exc).__name__}",
        )

    cols = list(split["X_train"].columns)
    X = split["X_train"].to_numpy(dtype=np.float64)
    y = split["y_train"].to_numpy(dtype=np.float64)

    # Subsample the search set ourselves -- gplearn's own max_samples does not
    # reduce evaluation cost (see the module docstring). Drawn from the run seed
    # so the same cell reproduces exactly.
    rows_cap = getattr(budget, "gplearn_search_rows", None)
    search_rows = len(y)
    if rows_cap and rows_cap < len(y):
        idx = np.sort(np.random.default_rng(seed).choice(
            len(y), size=int(rows_cap), replace=False))
        X, y = X[idx], y[idx]
        search_rows = len(y)

    est = SymbolicRegressor(
        population_size=int(getattr(budget, "gplearn_population", 1000)),
        generations=int(getattr(budget, "gplearn_generations", 20)),
        tournament_size=int(getattr(budget, "gplearn_tournament", 20)),
        function_set=custom_function_set(tuple(eq.extra_unary)),
        metric="mse",          # align the search objective with the other methods
        parsimony_coefficient=float(getattr(budget, "gplearn_parsimony", 0.001)),
        max_samples=1.0,       # never <1: it doubles cost and saves nothing
        const_range=(-3.0, 3.0),
        feature_names=cols,    # programs print as x0, x1, ... directly
        random_state=seed,
        n_jobs=threads.budget(),
        verbose=0,
        low_memory=False,      # keep every generation so a front can be built
    )
    try:
        with _quiet_numeric():
            est.fit(X, y)
    except Exception as exc:
        return MethodResult(
            eq.name, eq.tier, "gplearn", seed,
            test_r2=float("nan"), test_rmse=float("nan"), val_rmse=float("nan"),
            complexity=0, n_front=0, fit_seconds=time.perf_counter() - t0,
            selected="", status="error", detail=repr(exc)[:120],
        )
    fit_seconds = time.perf_counter() - t0

    with _quiet_numeric():
        candidates = _front_from_programs(est, cols)
    if not candidates:
        return MethodResult(
            eq.name, eq.tier, "gplearn", seed,
            test_r2=float("nan"), test_rmse=float("nan"), val_rmse=float("nan"),
            complexity=0, n_front=0, fit_seconds=fit_seconds, selected="",
            status="error", detail="no program parsed into sympy",
        )

    return select_and_score(
        candidates, split,
        equation=eq.name, tier=eq.tier, method="gplearn", seed=seed,
        fit_seconds=fit_seconds,
        detail=f"gens={len(est._programs)} search_rows={search_rows:,}",
    )
