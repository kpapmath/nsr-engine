"""0.13.6 real-sized development fixture (Stage 1.1).

The downstream study's four real targets are 3-input tabulated data with
2,645-14,303 fitting rows. They are not available here. This fixture matches
their shape: a full 19 x 24 x 23 product grid (10,488 points; 6,293 fitting
rows after the 60/20/20 split), and a 26 x 28 x 32 variant (23,296 points;
13,977 fitting rows). Targets are the planted suite-h generator
(``separable_fix2_generators.make_h``) at the requested printed-node cap, or a
non-separable control of the same grid.

The search configuration is the brief's: the 0.13.4 ``s12`` arm (0.13.3
``full`` + ``throughput`` + ``exportable``, ``budget_mode="work"``),
``max_nodes=100``, 80 tokens, 35 free constants, batch 24, plus the 0.13.5
recommendations (``restart_on_collapse``, ``bounded_polish``, ``node_oracle``,
``SYMPY_CACHE_SIZE=20000``).

Benchmark and development only: the generators never reach the inference
path.
"""

from __future__ import annotations

import sys
from dataclasses import replace
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

GRIDS = {"6k": [19, 24, 23], "14k": [26, 28, 32]}


def dataset(seed: int, *, cap: int = 100, grid: str = "6k", kind: str = "planted") -> dict:
    """A planted separable target (``kind="planted"``) or a non-separable control."""
    from separable_fix2_generators import make_h

    levels = GRIDS[grid]
    data = make_h(seed, cap=cap, levels=levels, coverage=1.0)
    if kind == "planted":
        return data
    if kind == "control":
        # Non-separable control on the same grid: a smooth positive function
        # with a genuine three-way interaction (not low rank in any grouping).
        X = data["X"]
        lo, span = X.min(0), np.ptp(X, 0)
        a = np.random.default_rng([31, seed]).uniform(0.5, 1.5, 3)

        def f(points):
            z = (points - lo) / span
            return (np.exp(0.6 * np.sin(a[0] * 3 * z[:, 0] + a[1] * 2 * z[:, 1] * z[:, 2])
                           + 0.4 * z[:, 0] * z[:, 1] * z[:, 2] / (0.5 + z[:, 1])) * (1 + 0.5 * z[:, 2]))

        y = f(X)
        return dict(X=X, y=y, clean=y.copy(), X_extrapolation=data["X_extrapolation"],
                    y_extrapolation=f(data["X_extrapolation"]), description=dict(kind="control", seed=seed))
    if kind == "two_cap":
        return two_cap(seed, grid=grid)
    raise ValueError(kind)


def two_cap(seed: int, grid: str = "6k") -> dict:
    """Stage 5 planted target: a 60-node planted formula plus a small extra separable term.

    The 60-node formula is the best representation at <= 60 nodes; adding the
    extra rank-1 term (a product of short univariate factors, scaled to about
    3% of the target's spread in log space) gives a more accurate representation
    near 100 nodes.
    """
    from separable_fix2_generators import make_h

    base = make_h(seed, cap=60, levels=GRIDS[grid], coverage=1.0)
    X = base["X"]
    lo, span = X.min(0), np.ptp(X, 0)
    p = np.random.default_rng([41, seed]).uniform(0.5, 2.0, 3)

    def term(points):
        z = (points - lo) / span
        return np.prod([np.exp(-p[j] * z[:, j]) if j % 2 == 0 else 1.0 / (0.5 + z[:, j]) for j in range(3)], 0)

    raw = term(X)
    scale = 0.03 * np.ptp(np.log(base["clean"])) / np.ptp(raw)
    clean = base["clean"] * np.exp(scale * raw)
    noise = base["y"] / base["clean"]
    X_ex = base["X_extrapolation"]
    clean_ex = base["y_extrapolation"] * np.exp(scale * term(X_ex))
    desc = dict(base["description"], kind="two_cap", extra_scale=0.03)
    return dict(X=X, y=clean * noise, clean=clean, X_extrapolation=X_ex, y_extrapolation=clean_ex,
                description=desc)


def config(variant: str = "r135", description=None, **extra):
    """The brief's configuration: 0.13.4 ``s12`` + the 0.13.5 recommendations."""
    import separable_fix4_bench as fix4

    base = fix4.arm_config("s12", description or {})
    if variant == "s12":
        return base
    run = replace(base.run, restart_on_collapse=True, bounded_polish=True)
    out = replace(base, run=run, throughput=replace(base.throughput, node_oracle=True))
    for section, fields in extra.items():
        out = replace(out, **{section: replace(getattr(out, section), **fields)})
    return out.validate()


def options(seed: int, batches: int, ops=("exp", "powC")) -> dict:
    """Engine options of the brief (the 0.13.4/0.13.5 benchmark settings)."""
    from separable_arms import settings

    return settings(False) | dict(n_iters=batches, batch_size=24, const_fit_rows=200,
                                  unique_budget=None, max_attempts=None, random_state=seed,
                                  unary_ops=list(ops))
