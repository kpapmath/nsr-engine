"""One held-out test set per (equation, noise), shared by everything.

**Why this exists.** ``equations.make_split`` carves train/val/test out of the
same draw, so the test set is re-generated for every seed and every row count.
Within one cell that is fine -- all methods see identical bytes -- but across
cells it is not:

* seeds are compared against *different* test sets, so seed-to-seed spread mixes
  search variance with test-set variance;
* worse, the 10k condition is scored on 2,000 rows and the 10M condition on
  2,000,000 **different** rows, so a paired 10k -> 10M difference is measured
  across two different yardsticks.

Here the test set is a pure function of ``(equation, noise)`` alone -- not of the
seed, not of the training size. Every method, every seed and both row counts are
therefore scored on the identical 2,000,000 rows, and any difference between two
numbers is a difference in the models, not in what they were measured against.

Training and validation still come from ``equations.make_split`` exactly as
before, so training sets (and hence per-fit costs) are unchanged; only the
yardstick moves.

**Two targets are kept.** ``y_test`` carries the same noise as training, which is
what R2 has been reported against all along and what the noise ceiling
``1/(1+noise^2)`` applies to. ``y_test_clean`` is the noise-free function, so
``test_r2_clean`` measures how well the *function* was recovered with a ceiling
of 1.0 at every noise level -- which makes accuracy comparable **across** noise
levels, something the noisy metric can never be.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

_BENCH = Path(__file__).resolve().parent.parent
if str(_BENCH) not in sys.path:
    sys.path.insert(0, str(_BENCH))

# Rows in the shared test set. Large enough that the test-set contribution to
# the standard error is negligible beside the seed-to-seed spread, so a
# confidence interval over seeds reflects the method, not the measurement.
TEST_ROWS = 2_000_000

# Fixed and deliberately far from the training seeds (`1000 + seed`) so a test
# draw can never coincide with a training draw.
TEST_SEED_BASE = 777_000


def test_seed(eq_name: str, noise: float) -> int:
    """Deterministic seed for one (equation, noise) test set.

    Depends on the equation and the noise level only -- never on the run seed or
    the training size, which is the whole point.
    """
    key = f"{eq_name}|{noise:.6g}"
    return TEST_SEED_BASE + (abs(hash(key)) % 100_000) if False else (
        TEST_SEED_BASE + sum((i + 1) * ord(c) for i, c in enumerate(key)) % 100_000
    )


def make_common_test(eq, *, noise: float, rows: int = TEST_ROWS) -> dict:
    """The shared test set for one (equation, noise).

    ``hash()`` is salted per process in Python, so the seed is derived from a
    stable character sum instead -- a hashed seed would silently differ between
    workers and defeat the entire purpose.
    """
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
                                test_rows: int = TEST_ROWS) -> dict:
    """Train/val from the per-cell draw; test from the shared set.

    Train and validation are taken from ``equations.make_split`` unchanged, so
    every method trains on exactly what it trained on before. The per-cell test
    split it produces is discarded in favour of the shared one.
    """
    from equations import make_split

    split = dict(make_split(eq, rows=rows, noise=noise, seed=seed))
    split.pop("X_test", None)
    split.pop("y_test", None)
    split.update(make_common_test(eq, noise=noise, rows=test_rows))
    return split
