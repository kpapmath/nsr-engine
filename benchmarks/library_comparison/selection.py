"""Shared operating-point selection, with a cross-method complexity measure.

Mirrors ``runners._select_and_score`` -- fit on train, pick the front point
with the lowest *validation* RMSE, report *test* metrics for that point -- so
every method in this comparison is judged by exactly the same rule as in the
existing sweeps.

It exists separately for one reason: ``runners._select_and_score`` stores the
chosen expression as ``str(expr)[:80]``, and a complexity measured by
re-parsing that truncated text is silently wrong (it returns 0 whenever the
expression was long enough to be cut).  Here the measure is taken from the
sympy object itself, before any truncation.

``complexity_sympy`` is the only complexity column comparable *across*
methods.  Each library's native count is on its own scale -- NSR counts prefix
tokens, PySR its own node count, Operon tree length, PySINDy retained terms --
so those belong in per-method comparisons only.

Every point of the front is scored on train, validation and test and carried
out on the result as ``front_points`` (``run_scale_comparison`` writes it to
``results/nsr_pareto_front/``).  Only the summary row survived before, so
re-selecting under a different rule, or plotting an accuracy/complexity curve,
meant re-running the sweep.  Scoring the whole front on all three splits costs
roughly 0.3 s per point at 10M rows -- against per-fit budgets of 60-180 s.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

_HERE = Path(__file__).resolve().parent
for _p in (str(_HERE), str(_HERE.parent)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from runners import MethodResult, predict_sympy, r2_score, rmse  # noqa: E402

SELECTED_CHARS = 200   # widened from runners' 80 so the CSV keeps more context


@dataclass
class ScaleResult(MethodResult):
    """``MethodResult`` plus cross-method complexity and clean-target scores."""

    complexity_sympy: int = 0
    # Scored against the noise-free target on the shared test set. Ceiling is
    # 1.0 at every noise level, so unlike `test_r2` it is comparable *across*
    # noise levels and measures function recovery rather than fit-to-noise.
    test_r2_clean: float = float("nan")
    test_rmse_clean: float = float("nan")
    # ``ResidualBoostedNSR.rounds_`` as ``round:added:gain:cum_score``,
    # semicolon separated. Empty for every non-NSR method.
    boost_rounds: str = ""
    # Every front point with its train/val/test metrics, one dict per point,
    # in the order the method produced them. Not a CSV column: the sweep's
    # row writers filter on their own fieldname lists, and this one is written
    # to its own per-cell file instead.
    front_points: list[dict] = field(default_factory=list)


def sympy_complexity(expr) -> int:
    """Operation count plus symbol count -- derived identically for every method."""
    import sympy as sp

    if expr is None:
        return 0
    try:
        return int(sp.count_ops(expr)) + len(expr.free_symbols)
    except Exception:
        return 0


# ---------------------------------------------------------------------------
# Front scoring
# ---------------------------------------------------------------------------
# Columns of a saved front file. The leading block identifies the cell and is
# filled in by the caller (the runners see only part of it), so a directory of
# these files concatenates into one long-format table.
FRONT_FIELDNAMES = [
    "equation", "tier", "method", "noise_label", "noise", "seed", "rows",
    "n_train", "point", "is_selected", "complexity", "complexity_sympy",
    "expression",
    "train_rmse", "train_r2", "train_n",
    "val_rmse", "val_r2", "val_n",
    "test_rmse", "test_r2", "test_n",
    "test_rmse_clean", "test_r2_clean", "test_n_clean",
]

_NAN = float("nan")


def _score_on(expr, X, y) -> tuple[float, float, int, "np.ndarray | None"]:
    """RMSE, R2 and the number of rows they were measured on.

    Non-finite predictions are dropped rather than propagated, exactly as the
    selection rule has always done -- an expression with a pole inside the
    sample would otherwise score nan and be silently unrankable.  ``n`` is
    reported so a point that survives on a sliver of the split is visible as
    such instead of looking like a good fit.
    """
    pred = predict_sympy(expr, X)
    if pred is None:
        return _NAN, _NAN, 0, None
    mask = np.isfinite(pred) & np.isfinite(y)
    n = int(mask.sum())
    if n < 2:
        return _NAN, _NAN, n, pred
    return rmse(y[mask], pred[mask]), r2_score(y[mask], pred[mask]), n, pred


def score_front(candidates: list[tuple[object, int]], split: dict) -> list[dict]:
    """One row per front point: metrics on train, validation and test.

    Returns a row for *every* candidate, including ones that do not evaluate
    (nan metrics, ``*_n`` of 0), so ``len(rows) == n_front`` and a saved file
    accounts for the whole front rather than its usable subset.
    """
    X_train, y_train = split["X_train"], split["y_train"].to_numpy(dtype=np.float64)
    X_val, y_val = split["X_val"], split["y_val"].to_numpy(dtype=np.float64)
    # The test set is shared by every method, seed and row count
    # (see common_test); only train/val come from this cell's own draw.
    X_test, y_test = split["X_test"], split["y_test"].to_numpy(dtype=np.float64)
    y_clean = split.get("y_test_clean")
    y_clean = None if y_clean is None else np.asarray(y_clean, dtype=np.float64)

    rows: list[dict] = []
    for i, (expr, complexity) in enumerate(candidates):
        train_rmse, train_r2, train_n, _ = _score_on(expr, X_train, y_train)
        val_rmse, val_r2, val_n, _ = _score_on(expr, X_val, y_val)
        test_rmse, test_r2, test_n, pred_test = _score_on(expr, X_test, y_test)

        clean_rmse = clean_r2 = _NAN
        clean_n = 0
        if y_clean is not None and pred_test is not None:
            cmask = np.isfinite(pred_test) & np.isfinite(y_clean)
            clean_n = int(cmask.sum())
            if clean_n >= 2:
                clean_rmse = rmse(y_clean[cmask], pred_test[cmask])
                clean_r2 = r2_score(y_clean[cmask], pred_test[cmask])

        rows.append({
            "point": i,
            "is_selected": 0,
            "complexity": complexity,
            "complexity_sympy": sympy_complexity(expr),
            # Untruncated, unlike the summary row's `selected`: this file is
            # the only place the expression survives in full.
            "expression": str(expr),
            "train_rmse": train_rmse, "train_r2": train_r2, "train_n": train_n,
            "val_rmse": val_rmse, "val_r2": val_r2, "val_n": val_n,
            "test_rmse": test_rmse, "test_r2": test_r2, "test_n": test_n,
            "test_rmse_clean": clean_rmse, "test_r2_clean": clean_r2,
            "test_n_clean": clean_n,
        })
    return rows


def write_front(rows: list[dict], path: Path, *, context: dict | None = None) -> Path:
    """Write one cell's scored front to ``path``, creating parent dirs.

    Written from the worker process that produced it, so a sweep that dies
    part-way keeps the fronts of the cells that finished.
    """
    import csv

    path.parent.mkdir(parents=True, exist_ok=True)
    ctx = dict(context or {})
    with path.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=FRONT_FIELDNAMES)
        writer.writeheader()
        for row in rows:
            merged = {**ctx, **row}
            writer.writerow({k: merged.get(k, "") for k in FRONT_FIELDNAMES})
    return path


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
) -> ScaleResult:
    """Lowest validation RMSE wins; report test metrics for that point."""
    front_rows = score_front(candidates, split)

    best = None     # index into front_rows
    for i, row in enumerate(front_rows):
        v = row["val_rmse"]
        if v != v:                                  # nan: never ranked
            continue
        if best is None or v < front_rows[best]["val_rmse"]:
            best = i

    if best is None:
        return ScaleResult(
            equation, tier, method, seed,
            test_r2=_NAN, test_rmse=_NAN, val_rmse=_NAN,
            complexity=0, n_front=len(candidates), fit_seconds=fit_seconds,
            selected="", status="error",
            detail=(detail + " | no finite candidate on validation").strip(" |"),
            front_points=front_rows,
        )

    front_rows[best]["is_selected"] = 1
    chosen = front_rows[best]
    expr = candidates[best][0]

    return ScaleResult(
        equation, tier, method, seed,
        test_r2=chosen["test_r2"], test_rmse=chosen["test_rmse"],
        val_rmse=chosen["val_rmse"],
        complexity=chosen["complexity"], n_front=len(candidates),
        fit_seconds=fit_seconds,
        selected=str(expr)[:SELECTED_CHARS], detail=detail,
        complexity_sympy=chosen["complexity_sympy"],
        test_r2_clean=chosen["test_r2_clean"],
        test_rmse_clean=chosen["test_rmse_clean"],
        front_points=front_rows,
    )
