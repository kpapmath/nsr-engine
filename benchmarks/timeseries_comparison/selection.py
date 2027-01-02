"""Shared operating-point selection for the time-series comparison.

**This module deliberately shadows ``library_comparison/selection.py``.**

The four external runners (``runner_pysr_scaled``, ``runner_operon``,
``runner_gplearn``, ``runner_pysindy``) are reused here byte-for-byte -- they
reproduce the published cross-library numbers and must not be edited.  Each of
them does ``from selection import select_and_score``.  This directory is placed
*ahead* of ``library_comparison`` on ``sys.path`` by ``run_ts_comparison._entry``,
so that import resolves here instead, and every method -- external and NSR
alike -- goes through one scorer that knows about the wider metric panel and the
forward-tail split.

The alternative was re-deriving the extra metrics in the driver from the
``selected`` string, but that string is truncated to a bounded prefix for the
CSV; re-parsing it is silently wrong exactly when the expression is long, which
is the failure ``library_comparison/selection.py`` was itself written to avoid.

``test_ts_comparison.test_runners_use_the_ts_scorer`` pins the shadowing, so a
sys.path reordering that quietly restored the narrower scorer would fail loudly
rather than produce a CSV with half the columns empty.

**The selection rule is unchanged**: fit on train, pick the front point with the
lowest *validation* RMSE, report test metrics for that point.  Only the set of
reported metrics differs.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

import ts_path  # noqa: F401  -- sets sys.path order; must precede the rest

_HERE = ts_path.HERE

import metrics  # noqa: E402
from runners import MethodResult, predict_sympy, rmse  # noqa: E402

# Widened from library_comparison's 200: a recovered `ts_nested_lag` with fitted
# constants runs past 200 characters, and truncating it would make the formula
# table unreadable for exactly the models that got the answer right.
SELECTED_CHARS = 320


def sympy_complexity(expr) -> int:
    """Operation count plus symbol count -- derived identically for every method.

    Same definition as ``library_comparison.selection.sympy_complexity``; copied
    rather than imported because importing it would mean importing the module
    this one shadows.
    """
    import sympy as sp

    if expr is None:
        return 0
    try:
        return int(sp.count_ops(expr)) + len(expr.free_symbols)
    except Exception:
        return 0


@dataclass
class TSResult(MethodResult):
    """``MethodResult`` plus the wider panel this experiment reports."""

    complexity_sympy: int = 0

    # --- shared test set, against the noise-free function ------------------
    # Ceiling 1.0 at every noise level, so unlike `test_r2` these are comparable
    # *across* noise levels and measure function recovery rather than fit-to-noise.
    test_r2_clean: float = float("nan")
    test_rmse_clean: float = float("nan")
    test_nrmse_clean: float = float("nan")
    test_mae_clean: float = float("nan")
    test_p99_abs_err_clean: float = float("nan")
    test_spearman_clean: float = float("nan")

    # --- shared test set, against the noisy target -------------------------
    test_nrmse: float = float("nan")
    test_mae: float = float("nan")
    test_p99_abs_err: float = float("nan")
    test_spearman: float = float("nan")

    # --- this cell's own temporal continuation (diagnostic, not shared) -----
    fwd_r2_clean: float = float("nan")
    fwd_rmse_clean: float = float("nan")
    fwd_nrmse_clean: float = float("nan")

    # --- NSR boosting diagnostics -----------------------------------------
    # Per-round "round:added:gain:cum_score" records from
    # ``ResidualBoostedNSR.rounds_``; empty for every non-NSR arm. This is the
    # direct evidence of whether boosting picked up the target's additive terms
    # one at a time, and is what fig7 plots.
    boost_rounds: str = ""

    # --- structural -------------------------------------------------------
    recovered_fn: float = float("nan")
    lag_support_correct: float = float("nan")
    lag_confusion: str = ""


# ``runner_gplearn`` imports this name for a type annotation. Aliased rather
# than re-exported from library_comparison so nothing here depends on the module
# being shadowed.
ScaleResult = TSResult


def _failed(equation, tier, method, seed, *, fit_seconds, n_front, detail,
            status="error") -> TSResult:
    return TSResult(
        equation, tier, method, seed,
        test_r2=float("nan"), test_rmse=float("nan"), val_rmse=float("nan"),
        complexity=0, n_front=n_front, fit_seconds=fit_seconds,
        selected="", status=status, detail=detail,
    )


def select_and_score(
    candidates: list[tuple[object, int]],
    split: dict,
    *,
    equation: str,
    tier: str,
    method: str,
    seed: int,
    fit_seconds: float,
    detail: str = "",
) -> TSResult:
    """Lowest validation RMSE wins; report the full panel for that point.

    Signature is identical to ``library_comparison.selection.select_and_score``
    so the reused runners call it unchanged.  Everything the extra metrics need
    -- the forward tail, the clean target, the ground-truth formula -- is read
    from ``split`` and from ``equation``, so no runner has to be told about them.
    """
    X_val, y_val = split["X_val"], split["y_val"].to_numpy(dtype=np.float64)
    X_test, y_test = split["X_test"], split["y_test"].to_numpy(dtype=np.float64)
    y_clean = split.get("y_test_clean")
    y_clean = None if y_clean is None else np.asarray(y_clean, dtype=np.float64)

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
        return _failed(
            equation, tier, method, seed, fit_seconds=fit_seconds,
            n_front=len(candidates),
            detail=(detail + " | no finite candidate on validation").strip(" |"),
        )

    val_rmse, complexity, expr = best

    pred_test = predict_sympy(expr, X_test)
    if pred_test is None:
        return _failed(
            equation, tier, method, seed, fit_seconds=fit_seconds,
            n_front=len(candidates),
            detail=(detail + " | selected point failed to evaluate on test").strip(" |"),
        )

    panel: dict[str, float] = {}
    panel.update(metrics.accuracy_panel(y_test, pred_test, prefix="test"))
    if y_clean is not None:
        panel.update(metrics.accuracy_panel(y_clean, pred_test, prefix="test_clean"))

    # This cell's own temporal continuation. Not shared across seeds, so it is a
    # diagnostic rather than a headline -- but it is the literal
    # "forecast the future of the series you trained on" number.
    fwd = {}
    X_fwd, y_fwd_clean = split.get("X_fwd"), split.get("y_fwd_clean")
    if X_fwd is not None and y_fwd_clean is not None and len(X_fwd):
        pred_fwd = predict_sympy(expr, X_fwd)
        if pred_fwd is not None:
            fwd = metrics.accuracy_panel(
                np.asarray(y_fwd_clean, dtype=np.float64), pred_fwd,
                prefix="fwd", want_rank=False,
            )

    import ts_equations

    eq_obj = ts_equations.BY_NAME.get(equation)
    recovered = lag_ok = float("nan")
    confusion = ""
    if eq_obj is not None:
        recovered = metrics.recovered_function(expr, eq_obj)
        lag_ok = metrics.lag_support_correct(expr, eq_obj)
        confusion = metrics.lag_confusions(expr, eq_obj)

    return TSResult(
        equation, tier, method, seed,
        test_r2=panel.get("test_r2", float("nan")),
        test_rmse=panel.get("test_rmse", float("nan")),
        val_rmse=val_rmse,
        complexity=complexity, n_front=len(candidates), fit_seconds=fit_seconds,
        selected=str(expr)[:SELECTED_CHARS], detail=detail,
        complexity_sympy=sympy_complexity(expr),
        test_r2_clean=panel.get("test_clean_r2", float("nan")),
        test_rmse_clean=panel.get("test_clean_rmse", float("nan")),
        test_nrmse_clean=panel.get("test_clean_nrmse", float("nan")),
        test_mae_clean=panel.get("test_clean_mae", float("nan")),
        test_p99_abs_err_clean=panel.get("test_clean_p99_abs_err", float("nan")),
        test_spearman_clean=panel.get("test_clean_spearman", float("nan")),
        test_nrmse=panel.get("test_nrmse", float("nan")),
        test_mae=panel.get("test_mae", float("nan")),
        test_p99_abs_err=panel.get("test_p99_abs_err", float("nan")),
        test_spearman=panel.get("test_spearman", float("nan")),
        fwd_r2_clean=fwd.get("fwd_r2", float("nan")),
        fwd_rmse_clean=fwd.get("fwd_rmse", float("nan")),
        fwd_nrmse_clean=fwd.get("fwd_nrmse", float("nan")),
        recovered_fn=recovered,
        lag_support_correct=lag_ok,
        lag_confusion=confusion,
    )
