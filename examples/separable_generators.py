"""Synthetic generators for the 0.13 separable-discovery benchmark.

Benchmark-only. Nothing in ``nsr_engine`` imports this module: the planted
formulas, groupings and ranks below never reach the inference path. Each
data set is a pure function of ``(suite, seed)``.

Suites (3-4 inputs, positive y):

* ``a``  planted log-space low-rank targets on a full grid:
  ``ln y = c0 + sum_r lam_r * prod_{v in S_r} f_{r,v}(x_v)`` with rank 1-4,
  each term a product of one-variable factors over a random pair of inputs,
  every factor drawn from a generic random-expression generator (3-9 nodes);
* ``b``  the same family on scattered (uniform random) rows;
* ``c1`` / ``c2`` suite ``a`` with multiplicative noise of 0.1% / 1%;
* ``d``  non-separable controls (``exp(x0*x1) + x2``, ``2 + sin(x0*x1) + x2``,
  ratios of sums), where separation should not pay off;
* ``e``  a rank-1-2 log-space part plus a short non-separable correction.

``extrapolation`` rows lie outside the training box (one input at a time
beyond its range by 15% of the range) and are labelled noise-free.
"""

from __future__ import annotations

import math

import numpy as np

SUITES = ("a", "b", "c1", "c2", "d", "e")
UNARY = ("exp", "log", "sin", "cos", "sqrt", "square", "reciprocal")
BINARY = ("+", "-", "*", "/")
NOISE = {"c1": 1e-3, "c2": 1e-2}


def _eval(tree, x):
    kind = tree[0]
    if kind == "x":
        return x
    if kind == "c":
        return np.full_like(x, tree[1])
    if kind in UNARY:
        a = _eval(tree[1], x)
        with np.errstate(all="ignore"):
            return {"exp": np.exp, "log": lambda v: np.log(np.abs(v)), "sin": np.sin, "cos": np.cos,
                    "sqrt": lambda v: np.sqrt(np.abs(v)), "square": np.square,
                    "reciprocal": lambda v: 1.0 / v}[kind](a)
    a, b = _eval(tree[1], x), _eval(tree[2], x)
    with np.errstate(all="ignore"):
        return {"+": a + b, "-": a - b, "*": a * b, "/": a / b}[kind]


def _size(tree):
    return 1 + sum(_size(t) for t in tree[1:] if isinstance(t, tuple))


def _text(tree, name):
    kind = tree[0]
    if kind == "x":
        return name
    if kind == "c":
        return f"{tree[1]:.4g}"
    if kind in UNARY:
        return f"{kind}({_text(tree[1], name)})"
    return f"({_text(tree[1], name)} {kind} {_text(tree[2], name)})"


def _random_tree(rng, size):
    """Random expression in one variable with exactly ``size`` nodes."""
    if size == 1:
        return ("x",) if rng.random() < 0.7 else ("c", float(np.round(rng.uniform(0.5, 2.5), 2)))
    if size == 2 or (size > 2 and rng.random() < 0.4):
        return (UNARY[rng.integers(len(UNARY))], _random_tree(rng, size - 1))
    left = int(rng.integers(1, size - 1))
    return (BINARY[rng.integers(len(BINARY))], _random_tree(rng, left), _random_tree(rng, size - 1 - left))


def random_factor(rng, x):
    """A generic one-variable factor of 3-9 nodes, smooth and nondegenerate on ``x``."""
    for _ in range(10_000):
        tree = _random_tree(rng, int(rng.integers(3, 10)))
        if "x" not in repr(tree):
            continue
        v = _eval(tree, x)
        if not np.isfinite(v).all():
            continue
        spread = np.ptp(v)
        scale = np.max(np.abs(v))
        if not (1e-2 < scale < 1e3 and spread > 0.05 * scale):
            continue
        # Smoothness: bounded second differences on a fine grid of the range.
        fine = np.linspace(x.min(), x.max(), 400)
        w = _eval(tree, fine)
        if not np.isfinite(w).all() or np.max(np.abs(np.diff(w, 2))) > 0.01 * (np.ptp(w) + 1e-12):
            continue
        # No near-poles: bounded dynamic range on the fine grid.
        if np.max(np.abs(w)) > 20 * (np.median(np.abs(w)) + 1e-3):
            continue
        return tree
    raise RuntimeError("no factor found")


def _ranges(rng, d):
    lo = np.round(rng.uniform(0.3, 1.5, d), 2)
    return lo, lo + np.round(rng.uniform(1.0, 3.0, d), 2)


def _grid(lo, hi, d):
    levels = 10 if d == 3 else 6
    axes = [np.linspace(lo[j], hi[j], levels) for j in range(d)]
    return np.stack(np.meshgrid(*axes, indexing="ij"), -1).reshape(-1, d)


def planted(rng, d, lo, hi, rank=None):
    """Random low-rank log-space target. Returns (function, description)."""
    rank = int(rng.integers(1, 5)) if rank is None else rank
    probe = [np.linspace(lo[j], hi[j], 50) for j in range(d)]
    terms = []
    for _ in range(rank):
        pair = tuple(sorted(rng.choice(d, 2, replace=False).tolist()))
        factors = [(v, random_factor(rng, probe[v])) for v in pair]
        terms.append(factors)
    lams = np.round(rng.uniform(0.2, 1.0, rank) * rng.choice((-1, 1), rank), 3)

    def raw(X):
        return sum(lam * np.prod([_eval(t, X[:, v]) for v, t in fac], axis=0)
                   for lam, fac in zip(lams, terms))

    # Normalize the log-range to about 2 (y spans roughly a factor e^2).
    sample = raw(_grid(lo, hi, d))
    scale = 2.0 / max(np.ptp(sample), 1e-9)
    c0 = float(np.round(rng.uniform(-0.5, 0.5), 3))

    def logy(X):
        return c0 + scale * raw(X)

    desc = dict(rank=rank, c0=c0, scale=scale, lambdas=lams.tolist(),
                terms=[[[f"x{v}", _text(t, f"x{v}")] for v, t in fac] for fac in terms],
                grouping=[[f"x{j}"] for j in range(d)], nodes=sum(_size(t) for fac in terms for _, t in fac))
    return logy, desc


def _control(rng, d, kind):
    a = float(np.round(rng.uniform(0.5, 1.5), 3))
    b = float(np.round(rng.uniform(0.5, 1.5), 3))
    if kind == 0:
        return (lambda X: np.log(np.exp(a * X[:, 0] * X[:, 1] / 4) + b * X[:, 2])), \
            f"exp({a}*x0*x1/4) + {b}*x2"
    if kind == 1:
        return (lambda X: np.log(2 + np.sin(a * X[:, 0] * X[:, 1]) + b * X[:, 2])), \
            f"2 + sin({a}*x0*x1) + {b}*x2"
    return (lambda X: np.log((X[:, 0] + a * X[:, 1] + 1) / (X[:, 2] + b * X[:, 0] + X[:, d - 1]))), \
        f"(x0 + {a}*x1 + 1) / (x2 + {b}*x0 + x{d - 1})"


def make_dataset(suite: str, seed: int) -> dict:
    """Rows, labels and the planted description for one (suite, seed)."""
    if suite not in SUITES:
        raise ValueError(f"unknown suite {suite}")
    rng = np.random.default_rng([13, SUITES.index(suite), seed])
    d = 3 if seed % 2 else 4
    lo, hi = _ranges(rng, d)
    if suite == "d":
        logy, text = _control(rng, d, seed % 3)
        desc = dict(control=text, rank=None, grouping=None)
    elif suite == "e":
        base, desc = planted(rng, d, lo, hi, rank=int(rng.integers(1, 3)))
        i, j = rng.choice(d, 2, replace=False)
        amp = float(np.round(rng.uniform(0.1, 0.3), 3))
        logy = lambda X, base=base: base(X) + amp * np.sin(X[:, i] * X[:, j])  # noqa: E731
        desc["correction"] = f"{amp}*sin(x{i}*x{j})"
    else:
        logy, desc = planted(rng, d, lo, hi)
    if suite == "b":
        X = np.column_stack([rng.uniform(lo[j], hi[j], 1000) for j in range(d)])
    else:
        X = _grid(lo, hi, d)
    clean = np.exp(logy(X))
    y = clean.copy()
    if suite in NOISE:
        y = clean * (1 + NOISE[suite] * np.clip(rng.normal(size=len(y)), -3, 3))
    # Extrapolation rows: one input at a time beyond its range by 15%.
    ex = []
    for j in range(d):
        for side in (lo[j] - 0.15 * (hi[j] - lo[j]), hi[j] + 0.15 * (hi[j] - lo[j])):
            block = np.column_stack([rng.uniform(lo[k], hi[k], 50) for k in range(d)])
            block[:, j] = side
            ex.append(block)
    X_ex = np.vstack(ex)
    with np.errstate(all="ignore"):
        y_ex = np.exp(logy(X_ex))
    keep = np.isfinite(y_ex) & (y_ex > 0)
    if not (np.isfinite(y).all() and (y > 0).all()):
        raise RuntimeError("generator produced invalid labels")
    desc.update(suite=suite, seed=seed, inputs=d, rows=len(y), ranges=[lo.tolist(), hi.tolist()],
                noise=NOISE.get(suite, 0.0), log_range=float(np.ptp(np.log(clean))))
    return dict(X=X, y=y, clean=clean, X_extrapolation=X_ex[keep], y_extrapolation=y_ex[keep],
                description=desc)


if __name__ == "__main__":
    for suite in SUITES:
        for seed in (1, 2):
            data = make_dataset(suite, seed)
            print(suite, seed, data["X"].shape, round(data["description"]["log_range"], 2),
                  data["description"].get("terms") or data["description"].get("control"))
