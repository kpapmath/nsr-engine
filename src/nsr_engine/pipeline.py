"""Reusable full-pipeline helpers for nsr-engine command-line runs."""

from __future__ import annotations

import math
from collections.abc import Iterator
from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class ValidationFold:
    """One train/evaluation split for validation workflows."""

    name: str
    X_train: pd.DataFrame
    X_eval: pd.DataFrame
    y_train: pd.Series
    y_eval: pd.Series


def make_dataset(rows: int, seed: int) -> tuple[pd.DataFrame, pd.Series]:
    rng = np.random.default_rng(seed)

    a = rng.uniform(-2.0, 2.0, rows)
    b = rng.uniform(-1.5, 1.5, rows)
    c = rng.uniform(0.1, 3.0, rows)
    noise = 0.03 * rng.standard_normal(rows)

    X = pd.DataFrame({"a": a, "b": b, "c": c})
    y = pd.Series(0.7 * a + 0.25 * np.square(b) - 0.4 * np.log(c) + noise)
    return X, y


def load_csv_dataset(
    path: str,
    *,
    target_col: str,
    feature_cols: list[str] | None,
) -> tuple[pd.DataFrame, pd.Series]:
    frame = pd.read_csv(path)
    if target_col not in frame.columns:
        raise ValueError(f"target column {target_col!r} is not present in {path}")

    if feature_cols is None:
        feature_cols = [col for col in frame.columns if col != target_col]

    missing = [col for col in feature_cols if col not in frame.columns]
    if missing:
        raise ValueError(f"feature columns not present in {path}: {missing}")

    X = frame.loc[:, feature_cols].copy()
    y = frame.loc[:, target_col].copy()
    return X, y


def validate_split_fractions(
    train_frac: float,
    test_frac: float,
    validation_frac: float | None,
) -> None:
    fractions = {
        "train": train_frac,
        "test": test_frac,
    }
    if validation_frac is not None:
        fractions["validation"] = validation_frac

    out_of_range = [
        f"{name}={value}"
        for name, value in fractions.items()
        if not 0.0 <= value <= 1.0
    ]
    if out_of_range:
        raise ValueError(
            "Split fractions must be in [0, 1]. Invalid values: "
            + ", ".join(out_of_range)
            + ". Please try again."
        )

    total = sum(fractions.values())
    if not math.isclose(total, 1.0, rel_tol=0.0, abs_tol=1e-9):
        raise ValueError(
            f"Split fractions must sum to 1.0, got {total:.6f}. Please try again."
        )


def _split_indices(
    X: pd.DataFrame,
    y: pd.Series,
    train_idx: np.ndarray | slice,
    eval_idx: np.ndarray | slice,
    *,
    name: str,
) -> ValidationFold:
    return ValidationFold(
        name=name,
        X_train=X.iloc[train_idx].reset_index(drop=True),
        X_eval=X.iloc[eval_idx].reset_index(drop=True),
        y_train=y.iloc[train_idx].reset_index(drop=True),
        y_eval=y.iloc[eval_idx].reset_index(drop=True),
    )


def _aligned_size(X: pd.DataFrame, y: pd.Series) -> int:
    if len(y) != len(X):
        raise ValueError("X and y must contain the same number of rows.")
    return len(X)


def k_fold_splits(
    X: pd.DataFrame,
    y: pd.Series,
    *,
    n_splits: int,
    seed: int,
    shuffle: bool = False,
) -> Iterator[ValidationFold]:
    """Yield K-fold validation splits.

    Rows are assigned to folds in order by default. Set ``shuffle=True`` to
    randomize fold assignment with ``seed``.
    """
    n = _aligned_size(X, y)
    if n_splits < 2:
        raise ValueError("n_splits must be at least 2.")
    if n_splits > n:
        raise ValueError(f"n_splits must be <= number of rows ({n}), got {n_splits}.")

    idx = np.random.default_rng(seed).permutation(n) if shuffle else np.arange(n)
    # Training rows stay in source order even when the evaluation fold is shuffled.
    train_mask = np.ones(n, dtype=bool)
    for fold_number, eval_idx in enumerate(np.array_split(idx, n_splits), start=1):
        train_mask[eval_idx] = False
        yield _split_indices(X, y, train_mask, eval_idx, name=f"k_fold_{fold_number}")
        train_mask[eval_idx] = True


def _time_series_splits(
    X: pd.DataFrame,
    y: pd.Series,
    n_splits: int,
    name_prefix: str,
    *,
    expanding: bool,
) -> Iterator[ValidationFold]:
    n = _aligned_size(X, y)
    if n_splits < 1:
        raise ValueError("n_splits must be at least 1.")
    if n_splits >= n:
        raise ValueError(f"n_splits must be < number of rows ({n}), got {n_splits}.")

    # Match array_split's larger leading blocks without allocating row indices.
    width, remainder = divmod(n, n_splits + 1)
    start = 0
    boundary = width + (remainder > 0)
    for number in range(1, n_splits + 1):
        end = boundary + width + (number < remainder)
        yield _split_indices(
            X, y, slice(0 if expanding else start, boundary), slice(boundary, end),
            name=f"{name_prefix}_{number}",
        )
        start, boundary = boundary, end


def expanding_window_splits(
    X: pd.DataFrame,
    y: pd.Series,
    *,
    n_splits: int,
    name_prefix: str = "expanding_window",
) -> Iterator[ValidationFold]:
    """Yield expanding-window validation splits."""
    yield from _time_series_splits(X, y, n_splits, name_prefix, expanding=True)


def walk_forward_splits(
    X: pd.DataFrame,
    y: pd.Series,
    *,
    n_splits: int,
) -> Iterator[ValidationFold]:
    """Yield expanding-window walk-forward validation splits."""
    yield from expanding_window_splits(
        X,
        y,
        n_splits=n_splits,
        name_prefix="walk_forward",
    )


def blocked_time_series_splits(
    X: pd.DataFrame,
    y: pd.Series,
    *,
    n_splits: int,
) -> Iterator[ValidationFold]:
    """Yield blocked time-series splits with adjacent train/eval blocks."""
    yield from _time_series_splits(X, y, n_splits, "blocked_time_series", expanding=False)


def train_test_validation_split(
    X: pd.DataFrame,
    y: pd.Series,
    *,
    train_frac: float,
    test_frac: float,
    validation_frac: float | None,
    seed: int,
    shuffle: bool = False,
) -> tuple[
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame | None,
    pd.Series,
    pd.Series,
    pd.Series | None,
]:
    validate_split_fractions(train_frac, test_frac, validation_frac)

    n = _aligned_size(X, y)
    train_end = int(train_frac * n)
    test_start = train_end + int((validation_frac or 0) * n)
    order = np.random.default_rng(seed).permutation(n) if shuffle else None

    def rows(start: int, stop: int) -> slice | np.ndarray:
        return slice(start, stop) if order is None else order[start:stop]

    train_idx = rows(0, train_end)
    validation_idx = rows(train_end, test_start)
    test_idx = rows(test_start, n)

    return (
        X.iloc[train_idx].reset_index(drop=True),
        X.iloc[test_idx].reset_index(drop=True),
        None if validation_frac is None else X.iloc[validation_idx].reset_index(drop=True),
        y.iloc[train_idx].reset_index(drop=True),
        y.iloc[test_idx].reset_index(drop=True),
        None if validation_frac is None else y.iloc[validation_idx].reset_index(drop=True),
    )


def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    resid = np.asarray(y_true, dtype=np.float64) - np.asarray(y_pred, dtype=np.float64)
    return float(math.sqrt(float(np.mean(resid * resid))))


def evaluate_with_sympy(equation: object, X: pd.DataFrame, y: pd.Series) -> float | None:
    try:
        import sympy as sp
    except ImportError:
        print("Install sympy to evaluate the selected formula on held-out rows.")
        return None

    symbols = [sp.Symbol(col) for col in X.columns]
    fn = sp.lambdify(symbols, equation, modules="numpy")
    pred = np.asarray(fn(*(X[col].to_numpy() for col in X.columns)), dtype=np.float64)

    if pred.ndim == 0:
        pred = np.full(len(X), float(pred), dtype=np.float64)

    target = y.to_numpy(dtype=np.float64)
    mask = np.isfinite(pred) & np.isfinite(target)
    if not mask.any():
        print("Selected formula produced no finite held-out predictions.")
        return None

    return rmse(target[mask], pred[mask])


def select_on_validation(
    front: object,
    X_val: pd.DataFrame,
    y_val: pd.Series,
    *,
    baseline_rmse: float | None = None,
):
    """R4: choose an operating point using validation data only.

    Stability filter + operating-point choice, kept off the test set. Each front
    point is scored on ``(X_val, y_val)``; points whose validation RMSE does not
    beat the mean-predictor baseline (RMSE of always predicting ``mean(y_val)``)
    are dropped, and the elbow of the survivors is returned. ``elbow()`` itself is
    unchanged — this wraps it. Returns the selected ``ParetoPoint``, or ``None``
    if no point beats the baseline.

    Test data must never be passed here; selection and stability filtering see
    validation only, and the test split is scored exactly once, elsewhere.
    """
    from .pareto import ParetoFront

    y_arr = np.asarray(y_val, dtype=np.float64)
    if baseline_rmse is None:
        baseline_rmse = rmse(y_arr, np.full_like(y_arr, float(np.mean(y_arr))))

    targets = pd.Series(y_arr)
    survivors = []
    for point in getattr(front, "points", []):
        val_rmse = evaluate_with_sympy(point.sympy_expr, X_val, targets)
        if val_rmse is None:
            continue
        if val_rmse < baseline_rmse:
            survivors.append(point)

    if not survivors:
        return None
    return ParetoFront(survivors).elbow()
