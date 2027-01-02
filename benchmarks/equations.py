"""Ground-truth equation suite for the SR benchmark, grouped by complexity.

Every target is expressible in the NSR operator library (``+ - * /`` binary,
``square/abs/log`` default unary, plus the opt-in ``sin/cos/exp/sqrt`` unary
ops enabled by the runners).  Features are named ``x0, x1, ...`` so the same
column names round-trip through NSR's sympy rendering and PySR.

Nothing here imports the ``nsr_engine`` package, so the suite is reusable by
any SR method.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class Equation:
    """A named ground-truth target and how to sample its inputs."""

    name: str
    tier: str  # "easy" | "medium" | "hard"
    n_features: int
    fn: Callable[[np.ndarray], np.ndarray]  # takes X of shape (n, n_features)
    # Sampling range per feature; a single (lo, hi) is broadcast to all features.
    domain: tuple[float, float] = (-2.0, 2.0)
    # Operators the target needs beyond the defaults, so runners can widen the
    # search space only as much as each equation requires.
    extra_unary: tuple[str, ...] = field(default_factory=tuple)
    pretty: str = ""

    def sample_X(self, rows: int, rng: np.random.Generator) -> pd.DataFrame:
        lo, hi = self.domain
        data = rng.uniform(lo, hi, size=(rows, self.n_features)).astype(np.float64)
        cols = [f"x{i}" for i in range(self.n_features)]
        return pd.DataFrame(data, columns=cols)

    def evaluate(self, X: pd.DataFrame) -> np.ndarray:
        return self.fn(X.to_numpy(dtype=np.float64))


# --- easy -----------------------------------------------------------------
EASY = [
    Equation(
        name="linear",
        tier="easy",
        n_features=1,
        fn=lambda x: 2.0 * x[:, 0] + 1.0,
        pretty="2*x0 + 1",
    ),
    Equation(
        name="product",
        tier="easy",
        n_features=2,
        fn=lambda x: x[:, 0] * x[:, 1],
        pretty="x0*x1",
    ),
    Equation(
        name="square",
        tier="easy",
        n_features=1,
        fn=lambda x: x[:, 0] ** 2,
        pretty="x0**2",
    ),
]

# --- medium ---------------------------------------------------------------
MEDIUM = [
    Equation(
        name="square_plus_linear",
        tier="medium",
        n_features=2,
        fn=lambda x: x[:, 0] ** 2 + x[:, 1],
        pretty="x0**2 + x1",
    ),
    Equation(
        name="sin_plus_linear",
        tier="medium",
        n_features=2,
        fn=lambda x: np.sin(x[:, 0]) + x[:, 1],
        domain=(-3.0, 3.0),
        extra_unary=("sin",),
        pretty="sin(x0) + x1",
    ),
    Equation(
        name="bilinear_plus_linear",
        tier="medium",
        n_features=3,
        fn=lambda x: x[:, 0] * x[:, 1] + x[:, 2],
        pretty="x0*x1 + x2",
    ),
]

# --- hard -----------------------------------------------------------------
HARD = [
    Equation(
        name="poly_trig_mix",
        tier="hard",
        n_features=3,
        fn=lambda x: x[:, 0] ** 2 + np.sin(x[:, 1]) - 0.5 * x[:, 2],
        domain=(-3.0, 3.0),
        extra_unary=("sin",),
        pretty="x0**2 + sin(x1) - 0.5*x2",
    ),
    Equation(
        name="damped_product",
        tier="hard",
        n_features=2,
        fn=lambda x: np.exp(-x[:, 0]) * x[:, 1],
        domain=(-1.5, 1.5),
        extra_unary=("exp",),
        pretty="exp(-x0)*x1",
    ),
    Equation(
        name="sqrt_plus_product",
        tier="hard",
        n_features=3,
        fn=lambda x: np.sqrt(np.abs(x[:, 0])) + x[:, 1] * x[:, 2],
        extra_unary=("sqrt",),
        pretty="sqrt(|x0|) + x1*x2",
    ),
]

ALL_EQUATIONS: list[Equation] = EASY + MEDIUM + HARD

# --- constants (0.10.0) -----------------------------------------------------
# Targets whose difficulty is an *arbitrary* constant -- a decay rate, a shift,
# an exponent -- rather than structure.  The synthetic formulas of
# tests/test_free_constants.py.  Kept out of ALL_EQUATIONS so that every
# published sweep over the original suite stays reproducible; ask for the
# "constants" tier explicitly.
CONSTANTS = [
    Equation(
        name="exp_decay",
        tier="constants",
        n_features=1,
        fn=lambda x: 3.7 * np.exp(-0.39 * x[:, 0]),
        domain=(0.0, 5.0),
        extra_unary=("exp",),
        pretty="3.7*exp(-0.39*x0)",
    ),
    Equation(
        name="log_shift",
        tier="constants",
        n_features=1,
        fn=lambda x: np.log(x[:, 0] + 0.4),
        domain=(0.0, 5.0),
        extra_unary=("exp",),
        pretty="log(x0 + 0.4)",
    ),
    Equation(
        name="power_law",
        tier="constants",
        n_features=1,
        fn=lambda x: x[:, 0] ** 1.7,
        domain=(0.0, 5.0),
        extra_unary=("exp",),
        pretty="x0**1.7",
    ),
    Equation(
        name="shifted_power",
        tier="constants",
        n_features=1,
        fn=lambda x: 2.0 * (x[:, 0] + 0.4) ** -1.2,
        domain=(0.0, 5.0),
        extra_unary=("exp",),
        pretty="2*(x0 + 0.4)**-1.2",
    ),
    Equation(
        name="exp_base",
        tier="constants",
        n_features=1,
        fn=lambda x: 0.675 ** x[:, 0],
        domain=(0.0, 5.0),
        extra_unary=("exp",),
        pretty="0.675**x0",
    ),
]

# Suite used by the NSR-vs-Random policy benchmark (run_nsr_beats_random.py):
# the full suite minus the trivial ``linear`` target (2*x0+1), which both the
# learned policy and random search solve instantly and so carries no learning
# signal. Eight targets remain, spanning easy/medium/hard, so the aggregate
# advantage of the learned policy is not diluted by a free win.
POLICY_SUITE_NAMES: tuple[str, ...] = (
    "product",
    "square",
    "square_plus_linear",
    "sin_plus_linear",
    "bilinear_plus_linear",
    "poly_trig_mix",
    "damped_product",
    "sqrt_plus_product",
)


def get_equations(tiers: tuple[str, ...] | None = None) -> list[Equation]:
    """Return the suite, optionally filtered to the given complexity tiers."""
    if tiers is None:
        return list(ALL_EQUATIONS)
    wanted = set(tiers)
    return [eq for eq in ALL_EQUATIONS + CONSTANTS if eq.tier in wanted]


def get_policy_suite() -> list[Equation]:
    """Return the 8-equation suite for the NSR-vs-Random benchmark.

    These are the members of :data:`ALL_EQUATIONS` named in
    :data:`POLICY_SUITE_NAMES`, in that order.
    """
    by_name = {eq.name: eq for eq in ALL_EQUATIONS}
    return [by_name[name] for name in POLICY_SUITE_NAMES]


def make_split(
    eq: Equation,
    *,
    rows: int,
    noise: float,
    seed: int,
) -> dict[str, object]:
    """Generate train/val/test data for one equation.

    ``noise`` is the standard deviation of additive Gaussian noise, expressed
    as a fraction of the clean target's own standard deviation, so it means
    the same thing across equations of very different scales.
    """
    rng = np.random.default_rng(seed)
    total = rows
    X = eq.sample_X(total, rng)
    y_clean = eq.evaluate(X)
    scale = float(np.std(y_clean)) or 1.0
    y = y_clean + rng.normal(0.0, noise * scale, size=total)

    n_train = int(total * 0.6)
    n_val = int(total * 0.2)
    sl_train = slice(0, n_train)
    sl_val = slice(n_train, n_train + n_val)
    sl_test = slice(n_train + n_val, total)

    def _y(sl: slice) -> pd.Series:
        return pd.Series(y[sl]).reset_index(drop=True)

    return {
        "X_train": X.iloc[sl_train].reset_index(drop=True),
        "y_train": _y(sl_train),
        "X_val": X.iloc[sl_val].reset_index(drop=True),
        "y_val": _y(sl_val),
        "X_test": X.iloc[sl_test].reset_index(drop=True),
        "y_test": _y(sl_test),
    }
