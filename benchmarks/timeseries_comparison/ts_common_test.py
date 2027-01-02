"""One held-out test set per (target, noise), shared by everything.

Requirement: *the same test set for all methods*.  That is stronger than it
sounds, because it has to hold across three axes at once -- method, seed, and
training size -- and only one construction satisfies all three.

**Why not carve it out of each cell's own path.**  ``ts_equations.make_ts_split``
produces a tail block, and scoring on it would mean:

* seed 0 and seed 3 are compared against *different* test rows, so the
  seed-to-seed spread reported as a confidence interval would mix search
  variance with test-set variance;
* the 10k condition is scored on ~2,000 rows and the 10M condition on ~2,000,000
  **different** rows, so the paired 10k -> 10M difference is measured across two
  different yardsticks.

Here the test set is a pure function of ``(target, noise)``: 2,000,000 rows from
an **independent realisation of the same process** -- its own burn-in, its own
innovation stream, a seed that depends on neither the run seed nor the row
count.  Every method, every seed and both row counts are scored on identical
bytes, so any difference between two numbers is a difference in the models.

**Is an independent path a fair test for a time series?**  It is a strictly
harder one than a temporal holdout.  A holdout tail shares its autocorrelation
with the end of the training block -- the very leakage
``ts_equations.EMBARGO_ROWS`` exists to suppress -- whereas an independent path
shares nothing at all: no rows, no innovations, no serial dependence with any
training path.  It is also the only construction that *can* be shared across
seeds, which the requirement demands.  The per-cell temporal tail is still
scored, as the ``fwd_*`` diagnostic columns, so the forecast-the-continuation
number is reported too; it simply is not the shared yardstick.

**Two targets are kept.**  ``y_test`` carries the same noise as training, which
is what R2 has been reported against all along and what the noise ceiling
``1/(1+noise^2)`` applies to.  ``y_test_clean`` is the noise-free function, so
the ``*_clean`` metrics measure how well the *function* was recovered with a
ceiling of 1.0 at every noise level -- which makes accuracy comparable **across**
noise levels, something the noisy metric can never be.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

import ts_equations  # noqa: E402

# Rows in the shared test set. Large enough that the test-set contribution to
# the standard error is negligible beside the seed-to-seed spread, so a
# confidence interval over seeds reflects the method, not the measurement.
TEST_ROWS = 2_000_000

# Fixed and deliberately far from the training seeds (`1000 + seed`), so a test
# draw can never coincide with a training draw.
TEST_SEED_BASE = 777_000


def test_seed(eq_name: str, noise: float) -> int:
    """Deterministic seed for one (target, noise) test set.

    Derived from a stable character sum rather than ``hash()``: Python salts
    ``hash()`` per process, so a hashed seed would silently differ between the
    driver and each spawned fit worker and defeat the entire purpose.
    """
    key = f"{eq_name}|{noise:.6g}"
    return TEST_SEED_BASE + sum((i + 1) * ord(c) for i, c in enumerate(key)) % 100_000


def make_common_test(eq, *, noise: float, rows: int = TEST_ROWS) -> dict:
    """The shared test set for one (target, noise)."""
    rng = np.random.default_rng(test_seed(eq.name, noise))
    X = eq.sample_X(rows, rng)
    y_clean = eq.evaluate(X)
    scale = float(np.std(y_clean)) or 1.0
    y = y_clean + rng.normal(0.0, noise * scale, size=rows)
    return {
        "X_test": X,
        "y_test": pd.Series(y),
        "y_test_clean": pd.Series(y_clean),
        "test_rows": rows,
        "test_seed": test_seed(eq.name, noise),
    }


def make_split_with_common_test(eq, *, rows: int, noise: float, seed: int,
                                test_rows: int = TEST_ROWS,
                                embargo: int = ts_equations.EMBARGO_ROWS) -> dict:
    """Train/val/forward-tail from this cell's path; test from the shared set."""
    split = dict(ts_equations.make_ts_split(
        eq, rows=rows, noise=noise, seed=seed, embargo=embargo
    ))
    split.update(make_common_test(eq, noise=noise, rows=test_rows))
    return split
