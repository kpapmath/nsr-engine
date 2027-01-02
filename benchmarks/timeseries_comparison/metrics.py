"""The metric panel, and two structural measures R2 cannot express.

**Why more than R2.**  Under a design matrix where ``corr(x_i, x_i_lag1)`` is
0.89-0.99, a model can sit at the noise ceiling while having attached its
coefficient to the *wrong lag*: the two columns are nearly the same vector, so
swapping them costs almost no variance.  R2 is structurally blind to that, and
it is the single most important thing this experiment set out to measure.  So
alongside the accuracy metrics there are two support-level ones.

**The accuracy metrics and why each earns its place.**

``r2`` / ``rmse``
    Continuity with every other report in the repo.
``nrmse``
    ``rmse / std(y)`` -- unitless, so the two targets (whose ``std(y)`` differ
    by 1.7x) are comparable in one column.
``mae``
    Robust where a mean R2 is not: one pole in a discovered expression can drag
    a mean R2 to -1e13 while the median model is fine.
``p99_abs_err``
    Worst-case behaviour.  A model can reach R2 = 0.999 and still be badly wrong
    on 1% of rows, which for a time series is usually the 1% that matters.
``spearman``
    Rank correlation: scale- and monotone-transform-free, so it separates "right
    shape, wrong scaling" from "wrong shape".

**MAPE is deliberately absent.**  Both targets cross zero, so a percentage error
is unbounded and its mean is dominated by whichever rows happen to land nearest
the origin.  ``nrmse`` is the scale-free metric here instead.

**Function recovery is decided numerically, not by ``sympy.simplify``.**  Two
reasons.  A symbolic simplify over gplearn's ``Piecewise`` closures can run for
minutes and would burn the cell's whole wall-clock budget; and more importantly
gplearn's evolved function *is* the protected closure, so the honest question is
whether the discovered function agrees with the target **as a function on the
domain**, which is what probing measures directly.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

_HERE = Path(__file__).resolve().parent
_LIBCMP = _HERE.parent / "library_comparison"
for _p in (str(_HERE), str(_LIBCMP), str(_HERE.parent)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from runners import predict_sympy, r2_score, rmse  # noqa: E402

# Probe rows used to decide function identity. 4096 i.i.d. draws over the
# equation's domain: this is a question about two *functions*, not about the
# data, so the autocorrelated sampling used for fitting is irrelevant here.
PROBE_ROWS = 4096
PROBE_SEED = 20260905

# A discovered function counts as recovered when it agrees with the target to
# this relative tolerance at every probe point. 1e-3 is loose enough to accept a
# constant fitted as 0.7499 instead of 0.75 -- which is a recovery -- and tight
# enough to reject a structurally different function that merely correlates.
RECOVERY_RTOL = 1e-3


def nrmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """RMSE in units of the target's own standard deviation."""
    s = float(np.std(y_true))
    return rmse(y_true, y_pred) / s if s > 0 else float("nan")


def mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.mean(np.abs(y_true - y_pred)))


def p99_abs_err(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """99th percentile of |error| -- the tail a mean metric averages away."""
    return float(np.percentile(np.abs(y_true - y_pred), 99.0))


def spearman(y_true: np.ndarray, y_pred: np.ndarray, *,
             max_rows: int = 500_000, seed: int = PROBE_SEED) -> float:
    """Spearman rank correlation, on a bounded subsample of the rows.

    Ranking 2M values costs a couple of seconds per fit and buys nothing over
    500k: the standard error of a rank correlation at n = 500k is ~1e-3 of the
    seed-to-seed spread this experiment reports.  The subsample is drawn from a
    fixed seed so the column is reproducible.
    """
    from scipy import stats

    n = len(y_true)
    if n > max_rows:
        idx = np.random.default_rng(seed).choice(n, size=max_rows, replace=False)
        y_true, y_pred = y_true[idx], y_pred[idx]
    if np.ptp(y_pred) == 0.0:
        return float("nan")
    return float(stats.spearmanr(y_true, y_pred).statistic)


def accuracy_panel(y_true: np.ndarray, y_pred: np.ndarray,
                   *, prefix: str, want_rank: bool = True) -> dict[str, float]:
    """Every accuracy metric for one (target, prediction) pair.

    Rows where either side is non-finite are dropped -- the same convention the
    shared scorer uses -- so a model with a pole on part of the domain is scored
    on where it is defined rather than poisoning the column with NaN.
    """
    mask = np.isfinite(y_pred) & np.isfinite(y_true)
    if int(mask.sum()) < 2:
        keys = ["r2", "rmse", "nrmse", "mae", "p99_abs_err", "spearman"]
        return {f"{prefix}_{k}": float("nan") for k in keys}
    t, p = y_true[mask], y_pred[mask]
    out = {
        f"{prefix}_r2": r2_score(t, p),
        f"{prefix}_rmse": rmse(t, p),
        f"{prefix}_nrmse": nrmse(t, p),
        f"{prefix}_mae": mae(t, p),
        f"{prefix}_p99_abs_err": p99_abs_err(t, p),
    }
    out[f"{prefix}_spearman"] = spearman(t, p) if want_rank else float("nan")
    return out


def noise_ceiling(noise: float) -> float:
    """Best attainable R2 against a target carrying ``noise * std(y)`` of noise.

    ``1 / (1 + noise^2)`` -- 0.99990 / 0.99751 / 0.97800 at the three levels
    used here.  The repo's fixed ``R2 >= 0.999`` threshold (``analyze.py:36``)
    is *unreachable* at medium and high noise, so recovery is judged against
    this instead; see ``library_comparison/README.md``.
    """
    return 1.0 / (1.0 + noise * noise)


# --- structural measures ----------------------------------------------------
def _probe_frame(eq, rows: int = PROBE_ROWS, seed: int = PROBE_SEED):
    """I.i.d. uniform probe points over the equation's domain.

    Deliberately *not* autocorrelated: this is a function-identity question, and
    i.i.d. draws cover the domain far more evenly per row than a correlated path
    would, making the test strictly stronger at the same cost.
    """
    import pandas as pd

    lo, hi = eq.domain
    rng = np.random.default_rng(seed)
    cols = eq.columns
    return pd.DataFrame(
        rng.uniform(lo, hi, size=(rows, len(cols))).astype(np.float64), columns=cols
    )


def _truth_expr(eq):
    import sympy as sp

    return sp.sympify(eq.truth, locals={"Abs": sp.Abs})


def recovered_function(expr, eq, *, rtol: float = RECOVERY_RTOL) -> float:
    """1.0 if ``expr`` equals the target as a function on the domain, else 0.0.

    NaN when either side cannot be evaluated, so an unparseable model is
    recorded as unknown rather than silently counted as a failure to recover.
    """
    if expr is None:
        return float("nan")
    X = _probe_frame(eq)
    got = predict_sympy(expr, X)
    want = predict_sympy(_truth_expr(eq), X)
    if got is None or want is None:
        return float("nan")
    mask = np.isfinite(got) & np.isfinite(want)
    if int(mask.sum()) < len(X) // 2:
        return 0.0
    scale = float(np.max(np.abs(want[mask]))) or 1.0
    return float(np.max(np.abs(got[mask] - want[mask])) <= rtol * scale)


def support(expr) -> set[str]:
    """Column names the expression actually depends on, after pruning dust.

    ``formulas.canonical`` expands the expression and drops additive terms whose
    coefficient is negligible against the leading one, so a spurious ``1e-9*x2``
    left behind by a constant fit does not count as a dependency.
    """
    import formulas

    if expr is None:
        return set()
    cleaned = formulas.canonical(str(expr))
    target = cleaned if cleaned is not None else expr
    return {str(s) for s in target.free_symbols}


def lag_support_correct(expr, eq) -> float:
    """1.0 if the model depends on exactly the target's columns, else 0.0.

    **The autocorrelation-specific result.**  ``x_i`` and ``x_i_lag1`` correlate
    at 0.89-0.99, so substituting one for the other costs almost no variance and
    is invisible to R2.  This column is what makes that substitution visible.
    """
    if expr is None:
        return float("nan")
    return float(support(expr) == {str(s) for s in _truth_expr(eq).free_symbols})


def lag_confusions(expr, eq) -> str:
    """Which columns the model used that the target does not, and vice versa.

    Recorded as a short ``+extra/-missing`` string so the report can say *how* a
    model got the support wrong, not merely that it did.
    """
    if expr is None:
        return ""
    got = support(expr)
    want = {str(s) for s in _truth_expr(eq).free_symbols}
    extra = sorted(got - want)
    missing = sorted(want - got)
    parts = []
    if extra:
        parts.append("+" + ",".join(extra))
    if missing:
        parts.append("-" + ",".join(missing))
    return " ".join(parts)
