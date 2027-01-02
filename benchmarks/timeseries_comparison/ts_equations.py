"""Autocorrelated time-series targets: the data-generating process.

Every benchmark in this repo so far draws features **i.i.d. uniform**
(``equations.Equation.sample_X``).  This module keeps the marginal distribution
of every feature *exactly* that -- uniform on the equation's domain -- and
changes only one thing: consecutive rows are now strongly dependent.  Any
difference in results is therefore attributable to autocorrelation and to
nothing else, which is the whole point of the experiment.

The construction has three steps.

**1. Latent AR(1) drivers.**  Five independent stationary processes::

    z_i,t = phi_i * z_i,t-1 + sqrt(1 - phi_i^2) * eps_i,t ,   eps_i,t ~ N(0, 1)

The ``sqrt(1 - phi^2)`` innovation scale is what makes ``z_i`` stationary with
marginal *exactly* ``N(0, 1)``; the process is then completely described by
``Corr(z_i,t, z_i,t-k) = phi_i^k``.  With :data:`PHI` the lag-1 autocorrelation
runs 0.90 to 0.99, so requirement "high autocorrelation" holds by construction
rather than by tuning.  :data:`BURN_IN` rows are generated and discarded so the
transient from ``z_0 = 0`` has decayed (``0.99 ** 10000`` is ~1e-44).

**2. A Gaussian copula onto the existing marginals.**  The latent Gaussians are
pushed through the normal CDF and stretched onto the equation's domain::

    x_i,t = lo + (hi - lo) * Phi(z_i,t)      ->  x_i,t ~ Uniform(lo, hi), exactly

``Phi`` is the standard normal CDF, so ``Phi(z) ~ Uniform(0, 1)`` by the
probability integral transform -- an identity, not an approximation.  The price
is that Pearson autocorrelation shrinks slightly under the transform,
``rho = (6/pi) * asin(phi/2)`` (0.99 -> 0.9887, 0.90 -> 0.8933); the reports
print the **measured** ACF of the actual draw and never the nominal ``phi``.

**3. A symmetric lag panel.**  Lag-1 columns are appended for *all five*
drivers, so no method is handed a hint about which lag the target uses::

    x0 x1 x2 x3 x4 x0_lag1 x1_lag1 x2_lag1 x3_lag1 x4_lag1     (10 columns)

The consequence worth stating up front: ``corr(x_i, x_i_lag1)`` is 0.89-0.99, so
the design matrix is severely ill-conditioned and a method can reach the noise
ceiling while having picked the *wrong* lag.  ``metrics.lag_support_correct``
exists to catch exactly that, because R2 cannot.

Nothing here imports ``nsr_engine``, so the suite is reusable by any SR method.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable

import numpy as np
import pandas as pd

# --- process parameters ----------------------------------------------------

# Lag-1 autocorrelation of each latent driver. Spread over 0.90-0.99 rather than
# fixed, so the experiment covers a range of effective sample sizes within one
# design matrix: at phi = 0.99 a 6M-row training split carries roughly the
# information of 6M * (1 - phi) / (1 + phi) ~ 30k independent rows.
PHI: tuple[float, ...] = (0.98, 0.95, 0.95, 0.90, 0.99)

N_DRIVERS = len(PHI)

# Lags appended for every driver. One lag keeps the design matrix at 10 columns;
# the targets use lag-1 terms, and supplying the lag for *all* drivers is what
# keeps the search honest.
LAGS: tuple[int, ...] = (1,)

# Rows generated and thrown away before the panel starts. 0.99**10_000 ~ 1e-44,
# so the stationary distribution is reached to well below float64 resolution.
BURN_IN = 10_000

# Noise levels and seeds, matching the existing sweeps exactly.
NOISE_LEVELS: dict[str, float] = {"low": 0.01, "medium": 0.05, "high": 0.15}
SEEDS: tuple[int, ...] = (0, 1, 2, 3, 4)

# Rows dropped between the train and validation blocks. Adjacent rows are up to
# 0.99 correlated, so without a gap the validation block is contaminated by the
# end of the training block and val-RMSE selection reads optimistically.
# 10 / (1 - max(phi)) = 1000 rows is ten autocorrelation times at the slowest
# driver, leaving residual correlation at 0.99**1000 ~ 4e-5.
EMBARGO_ROWS = int(math.ceil(10.0 / (1.0 - max(PHI))))


def feature_names(n_drivers: int = N_DRIVERS,
                  lags: tuple[int, ...] = LAGS) -> list[str]:
    """Column order of the design matrix: contemporaneous first, then lags."""
    cols = [f"x{i}" for i in range(n_drivers)]
    for lag in lags:
        cols += [f"x{i}_lag{lag}" for i in range(n_drivers)]
    return cols


# --- the process ------------------------------------------------------------
def ar1(n: int, phi: float, rng: np.random.Generator, *,
        burn_in: int = BURN_IN) -> np.ndarray:
    """``n`` samples of a stationary AR(1) with marginal N(0,1) and lag-1 ``phi``.

    Uses ``scipy.signal.lfilter`` for the recursion -- a Python loop over 10M
    steps would dominate the cost of the entire sweep.  The filter starts from
    rest and ``burn_in`` rows are discarded, so the returned slice is stationary
    from its first row to well below float64 resolution.
    """
    from scipy.signal import lfilter

    eps = rng.standard_normal(n + burn_in)
    scale = math.sqrt(1.0 - phi * phi)
    # y[t] = phi*y[t-1] + scale*eps[t]  <=>  a = [1, -phi], b = [scale]
    z = lfilter([scale], [1.0, -phi], eps)
    return z[burn_in:]


def _to_uniform(z: np.ndarray, lo: float, hi: float) -> np.ndarray:
    """Gaussian copula: N(0,1) -> Uniform(lo, hi) via the normal CDF."""
    from scipy.special import ndtr

    return lo + (hi - lo) * ndtr(z)


def copula_acf(phi: float, lag: int = 1) -> float:
    """Pearson autocorrelation surviving the copula transform.

    For a Gaussian copula with uniform marginals the Pearson correlation of the
    transformed variables is ``(6/pi) * asin(rho/2)`` where ``rho`` is the
    latent Gaussian correlation.  Used by the guard test and printed beside the
    measured value in the report.
    """
    return (6.0 / math.pi) * math.asin(phi ** lag / 2.0)


def make_panel(rows: int, domain: tuple[float, float], rng: np.random.Generator,
               *, phi: tuple[float, ...] = PHI,
               lags: tuple[int, ...] = LAGS) -> pd.DataFrame:
    """The ``rows`` x ``(n_drivers * (1 + len(lags)))`` design matrix.

    ``rows + max(lags)`` steps are generated so that after shifting, exactly
    ``rows`` fully-defined rows remain -- no NaN ever reaches a fit.
    """
    lo, hi = domain
    pad = max(lags)
    raw = [_to_uniform(ar1(rows + pad, p, rng), lo, hi) for p in phi]

    data: dict[str, np.ndarray] = {}
    for i, col in enumerate(raw):
        data[f"x{i}"] = col[pad:]
    for lag in lags:
        for i, col in enumerate(raw):
            data[f"x{i}_lag{lag}"] = col[pad - lag: -lag]
    return pd.DataFrame(data, columns=feature_names(len(phi), lags))


def acf(x: np.ndarray, lag: int = 1) -> float:
    """Sample lag-``lag`` autocorrelation. Reported instead of the nominal phi."""
    a = np.asarray(x, dtype=np.float64)
    if a.size <= lag:
        return float("nan")
    a0, a1 = a[:-lag], a[lag:]
    a0 = a0 - a0.mean()
    a1 = a1 - a1.mean()
    denom = math.sqrt(float(a0 @ a0) * float(a1 @ a1))
    return float(a0 @ a1) / denom if denom > 0 else float("nan")


# --- targets ----------------------------------------------------------------
@dataclass(frozen=True)
class TSEquation:
    """A time-series target: the DGP above plus a formula over its columns.

    Deliberately field-compatible with ``equations.Equation`` (``name``,
    ``tier``, ``n_features``, ``domain``, ``extra_unary``, ``pretty``) so the
    four external library runners in ``library_comparison`` consume it unchanged
    -- they touch only those attributes and the split dict.
    """

    name: str
    tier: str
    fn: Callable[[pd.DataFrame], np.ndarray]
    # Ground truth as sympy source over the column names. This is what
    # ``metrics`` compares a discovered expression against, so it must stay
    # exactly equivalent to ``fn``; ``test_ts_comparison`` pins that agreement
    # numerically rather than trusting the two to be edited together.
    truth: str
    domain: tuple[float, float] = (-2.0, 2.0)
    extra_unary: tuple[str, ...] = field(default_factory=tuple)
    pretty: str = ""
    phi: tuple[float, ...] = PHI
    lags: tuple[int, ...] = LAGS

    @property
    def columns(self) -> list[str]:
        return feature_names(len(self.phi), self.lags)

    @property
    def n_features(self) -> int:
        return len(self.columns)

    def sample_X(self, rows: int, rng: np.random.Generator) -> pd.DataFrame:
        return make_panel(rows, self.domain, rng, phi=self.phi, lags=self.lags)

    def evaluate(self, X: pd.DataFrame) -> np.ndarray:
        return np.asarray(self.fn(X), dtype=np.float64)


def _poly_lag(X: pd.DataFrame) -> np.ndarray:
    return (
        X["x0"].to_numpy() * X["x1"].to_numpy()
        + 0.5 * X["x2_lag1"].to_numpy() ** 2
        - 0.75 * X["x3"].to_numpy() * X["x4_lag1"].to_numpy()
    )


def _nested_lag(X: pd.DataFrame) -> np.ndarray:
    return (
        np.sqrt(np.abs(X["x0"].to_numpy() * X["x1_lag1"].to_numpy()))
        + X["x2"].to_numpy() * X["x3"].to_numpy()
        - 0.5 * np.sin(X["x4_lag1"].to_numpy())
    )


TARGETS: list[TSEquation] = [
    TSEquation(
        name="ts_poly_lag",
        tier="medium",
        fn=_poly_lag,
        truth="x0*x1 + 0.5*x2_lag1**2 - 0.75*x3*x4_lag1",
        domain=(-2.0, 2.0),
        extra_unary=(),          # `square` is already in the default vocabulary
        pretty="x0*x1 + 0.5*x2_lag1**2 - 0.75*x3*x4_lag1",
    ),
    TSEquation(
        name="ts_nested_lag",
        tier="hard",
        fn=_nested_lag,
        truth="sqrt(Abs(x0*x1_lag1)) + x2*x3 - 0.5*sin(x4_lag1)",
        domain=(-3.0, 3.0),
        extra_unary=("sin", "sqrt"),
        pretty="sqrt(|x0*x1_lag1|) + x2*x3 - 0.5*sin(x4_lag1)",
    ),
]

BY_NAME: dict[str, TSEquation] = {eq.name: eq for eq in TARGETS}


def get_targets(names: tuple[str, ...] | None = None) -> list[TSEquation]:
    if names is None:
        return list(TARGETS)
    return [BY_NAME[n] for n in names]


# --- splits -----------------------------------------------------------------
def make_ts_split(
    eq: TSEquation,
    *,
    rows: int,
    noise: float,
    seed: int,
    embargo: int = EMBARGO_ROWS,
) -> dict[str, object]:
    """One simulated path, cut into contiguous blocks in time order.

    ::

        [ ---- train 60% ---- ][embargo][ -- val 20% -- ][ tail 20% ]

    The percentages are of ``rows - embargo``, so the gap comes out of the total
    rather than out of the blocks after it.

    Train strictly precedes validation, which strictly precedes the tail -- the
    same no-lookahead contract ``pipeline.train_test_validation_split`` provides
    with ``shuffle=False``.  The embargo gap is the one addition the i.i.d.
    suite does not need: without it the first validation rows are ~0.99
    correlated with the last training rows and selection reads optimistically.

    The tail is kept as ``X_fwd``/``y_fwd*`` -- the literal "forecast the
    continuation of the series you trained on" diagnostic.  It is *not* the test
    set: the test set is shared across every method and seed and comes from
    ``ts_common_test``.

    ``noise`` is the standard deviation of additive Gaussian noise as a fraction
    of the clean target's own standard deviation, matching
    ``equations.make_split``.
    """
    rng = np.random.default_rng(seed)
    X = eq.sample_X(rows, rng)
    y_clean = eq.evaluate(X)
    scale = float(np.std(y_clean)) or 1.0
    y = y_clean + rng.normal(0.0, noise * scale, size=rows)

    # The 60/20/20 fractions are of the rows that remain *after* the embargo is
    # set aside, not of the raw count. Taking them from `rows` instead would let
    # the gap eat into the later blocks -- at 5,000 rows a 1,000-row embargo
    # removes the forward tail entirely, silently emptying the fwd_* columns
    # rather than failing.
    if embargo >= rows // 2:
        raise ValueError(
            f"embargo={embargo} leaves too little of {rows} rows to split; "
            "use more rows or a shorter gap"
        )
    usable = rows - embargo
    n_train = int(usable * 0.6)
    n_val = int(usable * 0.2)
    val_start = n_train + embargo
    val_end = val_start + n_val

    sl_train = slice(0, n_train)
    sl_val = slice(val_start, val_end)
    sl_fwd = slice(val_end, rows)

    def _f(a: np.ndarray, sl: slice) -> pd.Series:
        return pd.Series(a[sl]).reset_index(drop=True)

    return {
        "X_train": X.iloc[sl_train].reset_index(drop=True),
        "y_train": _f(y, sl_train),
        "X_val": X.iloc[sl_val].reset_index(drop=True),
        "y_val": _f(y, sl_val),
        # Temporal continuation of this cell's own path. Diagnostic only.
        "X_fwd": X.iloc[sl_fwd].reset_index(drop=True),
        "y_fwd": _f(y, sl_fwd),
        "y_fwd_clean": _f(y_clean, sl_fwd),
        "embargo_rows": int(embargo),
        "n_train": int(n_train),
    }
