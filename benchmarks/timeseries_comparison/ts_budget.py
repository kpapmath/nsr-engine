"""Search budget for the time-series comparison.

Extends ``library_comparison.budget.ScaleBudget`` rather than editing it: that
dataclass is consumed by the published cross-library sweep and its defaults must
not shift underneath it.  Everything added here is a new field with a default,
so a plain ``ScaleBudget`` still works anywhere a ``TSBudget`` is accepted.
"""

from __future__ import annotations

from dataclasses import dataclass

import ts_path  # noqa: F401  -- sets sys.path order; must precede the rest

_HERE = ts_path.HERE

from budget import ScaleBudget  # noqa: E402


@dataclass
class TSBudget(ScaleBudget):
    """``ScaleBudget`` plus the boosting and wide-basis knobs this run needs."""

    # --- NSR: residual boosting -------------------------------------------
    # Both targets are three-term additive sums, which is exactly what the
    # engine's affine reward cannot express in one shot (see
    # nsr_engine/boosting.py:1-22) -- it fits `b0 + b1*expr` for a single expr.
    # Three rounds is therefore the minimum that can reach the ground truth, and
    # spending a fourth would only let the search append a term fitting noise.
    nsr_boost_rounds: int = 3
    # Relative drop in the residual metric a round must earn to be kept, after
    # round 1. The engine default is 0.02 *in MSE*; the equivalent in RMSE is
    # 1 - sqrt(1 - 0.02) = 0.01, so the stopping behaviour is unchanged by the
    # switch of metric rather than accidentally loosened by it.
    nsr_boost_min_gain: float = 0.01
    # Requirement: RMSE residuals. Drives both the weak learner's reward
    # (`NSREngine(score_metric=...)`) and the booster's own round-acceptance
    # rule (`ResidualBoostedNSR(residual_metric=...)`), so the two agree.
    nsr_residual_metric: str = "rmse"
    # Run `optimize_constants` on each picked term before it is subtracted, so
    # later rounds fit a cleaner residual (accuracy layer 2 inside layer 1).
    nsr_boost_refine_terms: bool = True

    # --- PySINDy on a 10-column design matrix ------------------------------
    # Degree 3 is what `library_comparison` uses on its 1-3 feature targets. On
    # 10 columns it is not affordable: C(13,3) = 286 polynomial terms, tensored
    # with 40 custom terms, is 11,726 basis columns -- a 1.1 GB Gram and a
    # 6e6 * 11726^2 streaming pass. Degree 2 gives 66 + 40 + 400 = 506 columns,
    # still contains `ts_poly_lag` exactly, and still offers the `x_i * f(x_j)`
    # mixed terms that make composed targets reachable in principle.
    # Reported as a stated deviation, not tuned away.
    pysindy_poly_degree: int = 2
    # 25k x 506 x 8B = 100 MB per in-flight chunk, matching the memory profile
    # the 100k default had on the narrower basis.
    pysindy_chunk_rows: int = 25_000
