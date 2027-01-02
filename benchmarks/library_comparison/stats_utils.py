"""Confidence intervals for every reported statistic.

A point estimate over 120 cells says nothing about how much of the gap between
two methods is real. Each summary here carries an interval chosen to match the
statistic's shape:

* **means** (R2, complexity) -- bootstrap percentile interval. R2 is bounded
  above and heavily left-skewed when a method sometimes fails badly, so a
  normal/t interval would run past 1.0 and understate the lower tail.
* **proportions** (share of fits reaching the noise ceiling) -- Wilson score
  interval, which stays inside [0, 1] and behaves at 0% and 100% where the
  textbook normal interval collapses to zero width.
* **paired differences** (10k vs 10M, method A vs B) -- bootstrap over the
  *pairs*, preserving the pairing that makes the comparison powerful.
* **medians** (seconds per fit) -- bootstrap, since timings are right-skewed.

Intervals are 95% unless stated. The bootstrap is seeded, so a report
regenerated from the same CSV is identical.
"""

from __future__ import annotations

import math

import numpy as np

N_BOOT = 10_000
ALPHA = 0.05
BOOT_SEED = 20260901


def _clean(values) -> np.ndarray:
    a = np.asarray(values, dtype=float)
    return a[np.isfinite(a)]


def bootstrap_ci(values, statistic=np.mean, *, n_boot: int = N_BOOT,
                 alpha: float = ALPHA, seed: int = BOOT_SEED
                 ) -> tuple[float, float]:
    """Percentile bootstrap interval for ``statistic`` over ``values``."""
    a = _clean(values)
    if a.size == 0:
        return (float("nan"), float("nan"))
    if a.size == 1:
        return (float(a[0]), float(a[0]))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, a.size, size=(n_boot, a.size))
    stats = statistic(a[idx], axis=1)
    lo, hi = np.percentile(stats, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return (float(lo), float(hi))


def mean_ci(values, **kw) -> tuple[float, float, float]:
    """``(mean, lo, hi)``."""
    a = _clean(values)
    m = float(a.mean()) if a.size else float("nan")
    lo, hi = bootstrap_ci(a, np.mean, **kw)
    return m, lo, hi


def median_ci(values, **kw) -> tuple[float, float, float]:
    """``(median, lo, hi)``."""
    a = _clean(values)
    m = float(np.median(a)) if a.size else float("nan")
    lo, hi = bootstrap_ci(a, np.median, **kw)
    return m, lo, hi


def wilson_ci(successes: int, n: int, *, alpha: float = ALPHA
              ) -> tuple[float, float, float]:
    """``(p_hat, lo, hi)`` -- Wilson score interval for a proportion.

    Preferred over the normal approximation because it stays within [0, 1] and
    still gives a sensible interval at 0 and 100%, which is exactly where the
    ceiling-reaching rates sit.
    """
    if n == 0:
        return (float("nan"),) * 3
    from scipy import stats as _st

    z = float(_st.norm.ppf(1 - alpha / 2))
    p = successes / n
    denom = 1.0 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (p, max(0.0, centre - half), min(1.0, centre + half))


def paired_diff_ci(a, b, *, n_boot: int = N_BOOT, alpha: float = ALPHA,
                   seed: int = BOOT_SEED, statistic=np.median
                   ) -> tuple[float, float, float]:
    """``(paired difference a-b, lo, hi)`` bootstrapped over pairs.

    Defaults to the **median** difference. A single pole blowup (R2 ~ -1e13)
    would otherwise dominate a mean and report a difference of 1e11 -- which is
    exactly what happened before this default changed.
    """
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    good = np.isfinite(a) & np.isfinite(b)
    d = a[good] - b[good]
    if d.size == 0:
        return (float("nan"),) * 3
    m = float(statistic(d))
    lo, hi = bootstrap_ci(d, statistic, n_boot=n_boot, alpha=alpha, seed=seed)
    return m, lo, hi


def fmt_ci(point: float, lo: float, hi: float, nd: int = 4,
           *, pct: bool = False) -> str:
    """``0.9919 [0.9901, 0.9937]`` for a table cell."""
    if point != point:
        return "-"
    if pct:
        return f"{100*point:.1f}% [{100*lo:.1f}, {100*hi:.1f}]"
    return f"{point:.{nd}f} [{lo:.{nd}f}, {hi:.{nd}f}]"
