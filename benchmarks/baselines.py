"""Beyond-symbolic-regression baselines for the benchmark.

These are the "just predict well" competitors that symbolic regression is
usually measured against: two classical regressors (linear, degree-3
polynomial + ridge) and two tree ensembles (random forest, histogram gradient
boosting). Unlike the SR methods they return a single black-box predictor, not
a Pareto front of interpretable equations, so:

    * they are fit on the *train* split and report *test* metrics directly --
      there is no front to select from, so ``val`` is reported (for parity with
      the SR rows) but not used for selection;
    * ``complexity`` is a model-size proxy (n coefficients / n trees), NOT an
      expression length -- it is comparable *within* a model family only, and
      the report captions it as meaningful for SR methods alone.

Every runner returns the same ``MethodResult`` record as ``runners.py`` so all
seven methods land in one CSV. scikit-learn is imported lazily; if it is absent
the runner returns a clean ``status="skipped"`` result, mirroring ``run_pysr``.

``BASELINE_SPECS`` is the single source of truth for each model's constructor
arguments: the runners build the estimators from it and the report prints its
parameter tables from it, so the documented parameters can never drift from
what actually ran.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

# Mirror runners.py so the in-repo source is importable without installing.
_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC = _REPO_ROOT / "src"
if _SRC.exists() and str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))
if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))

from runners import MethodResult, r2_score, rmse  # noqa: E402


# ---------------------------------------------------------------------------
# Single source of truth for every baseline's hyperparameters.
# ``seed_param`` names the constructor kwarg that should receive the run seed
# (so results are reproducible); ``None`` means the estimator is deterministic
# and takes no seed.
# ---------------------------------------------------------------------------
BASELINE_SPECS: dict[str, dict] = {
    "linear": {
        "label": "Linear (OLS)",
        "estimator": "LinearRegression",
        "family": "classical linear",
        "pipeline": ["StandardScaler", "LinearRegression"],
        "params": {"fit_intercept": True},
        "seed_param": None,
        "notes": "Ordinary least squares on standardized features; the linear "
                 "reference every other method must beat to justify itself.",
    },
    "poly3": {
        "label": "Polynomial deg-3 + Ridge",
        "estimator": "Ridge",
        "family": "classical nonlinear (parametric)",
        "pipeline": ["PolynomialFeatures(degree=3, include_bias=False)",
                     "StandardScaler", "Ridge"],
        "params": {"alpha": 1.0, "fit_intercept": True, "solver": "auto"},
        "poly": {"degree": 3, "include_bias": False, "interaction_only": False},
        "seed_param": "random_state",
        "notes": "Degree-3 polynomial expansion (with interactions) then "
                 "L2-regularized linear fit; expresses most polynomial targets "
                 "in the suite exactly, a strong parametric baseline.",
    },
    "rf": {
        "label": "Random Forest",
        "estimator": "RandomForestRegressor",
        "family": "tree ensemble (bagging)",
        "pipeline": ["RandomForestRegressor"],
        "params": {
            "n_estimators": 300,
            "max_depth": None,
            "min_samples_leaf": 1,
            "min_samples_split": 2,
            "max_features": 1.0,
            "bootstrap": True,
            "n_jobs": 1,
        },
        "seed_param": "random_state",
        "notes": "300 bootstrapped regression trees; a nonparametric predictor "
                 "with no functional-form assumptions.",
    },
    "hgb": {
        "label": "Hist Gradient Boosting",
        "estimator": "HistGradientBoostingRegressor",
        "family": "tree ensemble (boosting)",
        "pipeline": ["HistGradientBoostingRegressor"],
        "params": {
            "max_iter": 300,
            "learning_rate": 0.1,
            "max_depth": None,
            "max_leaf_nodes": 31,
            "min_samples_leaf": 20,
            "l2_regularization": 0.0,
            "early_stopping": True,
            "validation_fraction": 0.1,
            "n_iter_no_change": 10,
        },
        "seed_param": "random_state",
        "notes": "Histogram-based gradient-boosted trees (LightGBM-style) with "
                 "early stopping; typically the strongest tabular predictor here.",
    },
}


def _build_estimator(method: str, seed: int):
    """Construct the sklearn estimator/pipeline for ``method`` from its spec."""
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import PolynomialFeatures, StandardScaler

    spec = BASELINE_SPECS[method]
    params = dict(spec["params"])
    if spec["seed_param"]:
        params[spec["seed_param"]] = seed

    if method == "linear":
        from sklearn.linear_model import LinearRegression

        return make_pipeline(StandardScaler(), LinearRegression(**params))
    if method == "poly3":
        from sklearn.linear_model import Ridge

        poly = PolynomialFeatures(**spec["poly"])
        return make_pipeline(poly, StandardScaler(), Ridge(**params))
    if method == "rf":
        from sklearn.ensemble import RandomForestRegressor

        return RandomForestRegressor(**params)
    if method == "hgb":
        from sklearn.ensemble import HistGradientBoostingRegressor

        return HistGradientBoostingRegressor(**params)
    raise KeyError(method)


def _model_size(method: str, model) -> tuple[int, str]:
    """Return a (complexity_proxy, short_descriptor) for a fitted model.

    The proxy is only comparable within a family; it exists so the CSV column is
    populated, and the report captions it as SR-only.
    """
    try:
        if method == "linear":
            lr = model.steps[-1][1]
            n = int(np.size(lr.coef_)) + 1
            return n, f"LinearRegression({n} coefs)"
        if method == "poly3":
            ridge = model.steps[-1][1]
            n = int(np.size(ridge.coef_)) + 1
            return n, f"Ridge(deg3, {n} coefs)"
        if method == "rf":
            n = int(model.n_estimators)
            return n, f"RandomForest({n} trees)"
        if method == "hgb":
            n = int(getattr(model, "n_iter_", model.max_iter))
            return n, f"HistGradientBoosting({n} trees)"
    except Exception:
        pass
    return 0, method


def _run_baseline(method: str, eq, split: dict, budget, *, seed: int) -> MethodResult:
    try:
        model = _build_estimator(method, seed)
    except Exception as exc:  # sklearn missing -> skip cleanly, like run_pysr
        return MethodResult(
            eq.name, eq.tier, method, seed,
            test_r2=float("nan"), test_rmse=float("nan"), val_rmse=float("nan"),
            complexity=0, n_front=0, fit_seconds=0.0, selected="",
            status="skipped", detail=f"sklearn unavailable: {type(exc).__name__}",
        )

    X_train = split["X_train"].to_numpy(dtype=np.float64)
    y_train = split["y_train"].to_numpy(dtype=np.float64)
    X_val = split["X_val"].to_numpy(dtype=np.float64)
    y_val = split["y_val"].to_numpy(dtype=np.float64)
    X_test = split["X_test"].to_numpy(dtype=np.float64)
    y_test = split["y_test"].to_numpy(dtype=np.float64)

    t0 = time.perf_counter()
    try:
        model.fit(X_train, y_train)
        pred_val = np.asarray(model.predict(X_val), dtype=np.float64)
        pred_test = np.asarray(model.predict(X_test), dtype=np.float64)
    except Exception as exc:
        return MethodResult(
            eq.name, eq.tier, method, seed,
            test_r2=float("nan"), test_rmse=float("nan"), val_rmse=float("nan"),
            complexity=0, n_front=0, fit_seconds=time.perf_counter() - t0,
            selected="", status="error", detail=repr(exc)[:120],
        )
    fit_seconds = time.perf_counter() - t0

    complexity, selected = _model_size(method, model)
    v_mask = np.isfinite(pred_val) & np.isfinite(y_val)
    t_mask = np.isfinite(pred_test) & np.isfinite(y_test)
    val_rmse = rmse(y_val[v_mask], pred_val[v_mask]) if v_mask.sum() >= 2 else float("nan")
    if t_mask.sum() >= 2:
        test_r2 = r2_score(y_test[t_mask], pred_test[t_mask])
        test_rmse = rmse(y_test[t_mask], pred_test[t_mask])
    else:
        test_r2 = test_rmse = float("nan")

    return MethodResult(
        eq.name, eq.tier, method, seed,
        test_r2=test_r2, test_rmse=test_rmse, val_rmse=val_rmse,
        complexity=complexity, n_front=1, fit_seconds=fit_seconds,
        selected=selected,
    )


def run_linear(eq, split, budget, *, seed):
    return _run_baseline("linear", eq, split, budget, seed=seed)


def run_poly3(eq, split, budget, *, seed):
    return _run_baseline("poly3", eq, split, budget, seed=seed)


def run_rf(eq, split, budget, *, seed):
    return _run_baseline("rf", eq, split, budget, seed=seed)


def run_hgb(eq, split, budget, *, seed):
    return _run_baseline("hgb", eq, split, budget, seed=seed)


BASELINE_RUNNERS = {
    "linear": run_linear,
    "poly3": run_poly3,
    "rf": run_rf,
    "hgb": run_hgb,
}
