"""Synthetic generators for the 0.13.1 child-search benchmark.

Benchmark-only. Nothing in ``nsr_engine`` imports this module: the planted
formulas, groupings and ranks below never reach the inference path. Each
data set is a pure function of ``(suite, seed)``.

Suites ``a``-``e`` are the 0.13.0 suites, unchanged (``separable_generators``).
Suite ``g`` is new:

``ln y = c0 + sum_{r<=3} lam_r * prod_{v} f_{r,v}(x_v)``

on a product grid of 3 inputs with 15-25 levels each. Every factor
``f_{r,v}`` is a random short formula of the engine's benchmark grammar
(``+ - * /``, ``exp log sin cos sqrt square``, the variable and free
constants ``C``): 3-7 tokens with at most 2 constants, drawn by
:func:`random_formula`. Per variable, the factors of the three rank terms
and a constant are required to be linearly independent on the levels (exact
collinearity would make the planted rank larger than the CP rank). The observed fraction of cells is drawn from
50-100% (seed-dependent), and the noise from 0, 0.1% and 1% (multiplicative,
``1 + sigma * clip(N(0, 1), +-3)``), rotating by seed.

``planted_tokens`` evaluates a prefix with the engine's numeric semantics
(``log(|a| + 1e-10)``, ``sqrt(|a|)``, ``/`` undefined near 0), written out here
so that the generator does not import the library.
"""

from __future__ import annotations

import numpy as np

from separable_generators import SUITES as SUITES_013
from separable_generators import make_dataset as make_013

SUITES = SUITES_013 + ("g",)
GRAMMAR_UNARY = ("exp", "log", "sin", "cos", "sqrt", "square")
GRAMMAR_BINARY = ("+", "-", "*", "/")
G_NOISE = (0.0, 1e-3, 1e-2)


def evaluate(tokens, x, theta):
    """Value of a prefix formula in one variable ``x`` with constants ``theta``."""
    pos, slot = [0], [0]

    def rec():
        tok = tokens[pos[0]]
        pos[0] += 1
        if tok == "x":
            return x
        if tok == "C":
            value = theta[slot[0]]
            slot[0] += 1
            return np.full_like(x, value)
        with np.errstate(all="ignore"):
            if tok in GRAMMAR_UNARY:
                a = rec()
                return {"exp": np.exp, "log": lambda v: np.log(np.abs(v) + 1e-10), "sin": np.sin,
                        "cos": np.cos, "sqrt": lambda v: np.sqrt(np.abs(v)),
                        "square": np.square}[tok](a)
            a = rec()
            b = rec()
            if tok == "+":
                return a + b
            if tok == "-":
                return a - b
            if tok == "*":
                return a * b
            return a / np.where(np.abs(b) < 1e-9, np.nan, b)

    out = rec()
    if pos[0] != len(tokens):
        raise ValueError("trailing tokens")
    return out


def _random_prefix(rng, length):
    """Random complete prefix of exactly ``length`` tokens (leaves x or C)."""
    for _ in range(1000):
        tokens, need = [], 1
        while need and len(tokens) < length:
            left = length - len(tokens)
            # Choose an arity that can still be closed within the length.
            options = [0]
            if left - 1 >= need:
                options.append(1)
            if left - 1 >= need + 1:
                options.append(2)
            if need == left:
                options = [0]
            arity = int(rng.choice(options))
            if arity == 0:
                tokens.append("x" if rng.random() < 0.65 else "C")
            elif arity == 1:
                tokens.append(GRAMMAR_UNARY[rng.integers(len(GRAMMAR_UNARY))])
            else:
                tokens.append(GRAMMAR_BINARY[rng.integers(len(GRAMMAR_BINARY))])
            need += arity - 1
        if not need and len(tokens) == length:
            return tuple(tokens)
    raise RuntimeError("no prefix")


def random_formula(rng, levels, *, min_tokens=3, max_tokens=7, max_constants=2):
    """A random short formula in one variable: (tokens, theta), nondegenerate on ``levels``."""
    fine = np.linspace(levels.min(), levels.max(), 400)
    for _ in range(100_000):
        tokens = _random_prefix(rng, int(rng.integers(min_tokens, max_tokens + 1)))
        k = tokens.count("C")
        if "x" not in tokens or k > max_constants:
            continue
        # Reject trivially reducible shapes: an operator applied to two
        # constant-only subtrees is still a valid formula, but we want the
        # variable to matter.
        theta = np.round(rng.uniform(0.5, 2.0, k) * rng.choice((-1, 1), k), 2)
        v = evaluate(tokens, levels, theta)
        if not np.isfinite(v).all():
            continue
        scale = float(np.max(np.abs(v)))
        if not (1e-2 < scale < 1e2) or np.ptp(v) < 0.1 * scale:
            continue
        w = evaluate(tokens, fine, theta)
        if not np.isfinite(w).all():
            continue
        # Smooth on the box: bounded second differences, no near-poles.
        if np.max(np.abs(np.diff(w, 2))) > 0.01 * (np.ptp(w) + 1e-12):
            continue
        if np.max(np.abs(w)) > 20 * (np.median(np.abs(w)) + 1e-3):
            continue
        return tokens, tuple(float(t) for t in theta)
    raise RuntimeError("no formula found")


def formula_text(tokens, theta, name):
    pos, slot = [0], [0]

    def rec():
        tok = tokens[pos[0]]
        pos[0] += 1
        if tok == "x":
            return name
        if tok == "C":
            value = theta[slot[0]]
            slot[0] += 1
            return f"{value:g}"
        if tok in GRAMMAR_UNARY:
            return f"{tok}({rec()})"
        a = rec()
        return f"({a} {tok} {rec()})"

    return rec()


def planted_separable(rng, axes, rank=3):
    """``ln y = c0 + sum_r lam_r prod_v f_{r,v}(x_v)`` with random short factors."""
    d = len(axes)
    # Per variable, the rank's factors and a constant must be linearly
    # independent on the levels, so the planted rank is the CP rank (no exact
    # collinearity such as x, x^2 and x - x^2). Only exact dependence is
    # rejected (relative singular value 1e-6); ill-conditioning is kept.
    columns = []
    for v in range(d):
        for _ in range(10_000):
            draw = [random_formula(rng, axes[v]) for _ in range(rank)]
            M = np.column_stack([evaluate(t, axes[v], th) for t, th in draw] + [np.ones(len(axes[v]))])
            M = M / np.linalg.norm(M, axis=0)
            sv = np.linalg.svd(M, compute_uv=False)
            if sv[-1] > 1e-6 * sv[0]:
                break
        columns.append(draw)
    factors = [[columns[v][r] for v in range(d)] for r in range(rank)]
    lams = np.round(rng.uniform(0.3, 1.0, rank) * rng.choice((-1, 1), rank), 3)

    def raw(X):
        return sum(lam * np.prod([evaluate(t, X[:, v], th) for v, (t, th) in enumerate(fac)], axis=0)
                   for lam, fac in zip(lams, factors))

    grid = np.stack(np.meshgrid(*axes, indexing="ij"), -1).reshape(-1, d)
    sample = raw(grid)
    scale = 2.0 / max(float(np.ptp(sample)), 1e-9)
    c0 = float(np.round(rng.uniform(-0.5, 0.5), 3))

    def logy(X):
        return c0 + scale * raw(X)

    desc = dict(rank=rank, c0=c0, scale=scale, lambdas=lams.tolist(),
                grouping=[[f"x{j}"] for j in range(d)],
                factors=[[dict(variable=f"x{v}", tokens=list(t), theta=list(th),
                               text=formula_text(t, th, f"x{v}"))
                          for v, (t, th) in enumerate(fac)] for fac in factors],
                tokens=sum(len(t) for fac in factors for t, _ in fac))
    return logy, desc


def make_g(seed: int, *, levels=None, coverage=None, noise=None, rank=3) -> dict:
    """Suite g: one planted rank-3 log-separable data set on a product grid."""
    rng = np.random.default_rng([17, 6, seed])
    d = 3
    counts = levels if levels is not None else [int(v) for v in rng.integers(15, 26, d)]
    if isinstance(counts, int):
        counts = [counts] * d
    lo = np.round(rng.uniform(0.3, 1.5, d), 2)
    hi = lo + np.round(rng.uniform(1.0, 3.0, d), 2)
    axes = [np.linspace(lo[j], hi[j], counts[j]) for j in range(d)]
    logy, desc = planted_separable(rng, axes, rank)
    grid = np.stack(np.meshgrid(*axes, indexing="ij"), -1).reshape(-1, d)
    if coverage is None:
        coverage = 1.0 if seed % 2 else float(np.round(rng.uniform(0.5, 1.0), 2))
    keep = rng.random(len(grid)) < coverage if coverage < 1 else np.ones(len(grid), dtype=bool)
    X = grid[keep]
    clean = np.exp(logy(X))
    sigma = G_NOISE[seed % 3] if noise is None else noise
    y = clean.copy()
    if sigma:
        y = clean * (1 + sigma * np.clip(rng.normal(size=len(y)), -3, 3))
    ex = []
    for j in range(d):
        for side in (lo[j] - 0.15 * (hi[j] - lo[j]), hi[j] + 0.15 * (hi[j] - lo[j])):
            block = np.column_stack([rng.uniform(lo[k], hi[k], 50) for k in range(d)])
            block[:, j] = side
            ex.append(block)
    X_ex = np.vstack(ex)
    with np.errstate(all="ignore"):
        y_ex = np.exp(logy(X_ex))
    ok = np.isfinite(y_ex) & (y_ex > 0)
    if not (np.isfinite(y).all() and (y > 0).all()):
        raise RuntimeError("generator produced invalid labels")
    desc.update(suite="g", seed=seed, inputs=d, rows=len(y), levels=counts, coverage=coverage,
                ranges=[lo.tolist(), hi.tolist()], noise=sigma,
                log_range=float(np.ptp(np.log(clean))))
    return dict(X=X, y=y, clean=clean, X_extrapolation=X_ex[ok], y_extrapolation=y_ex[ok],
                description=desc)


def make_dataset(suite: str, seed: int) -> dict:
    if suite == "g":
        return make_g(seed)
    return make_013(suite, seed)


if __name__ == "__main__":
    for seed in range(401, 407):
        data = make_g(seed)
        desc = data["description"]
        print(seed, data["X"].shape, desc["levels"], desc["coverage"], desc["noise"],
              round(desc["log_range"], 2), desc["tokens"])
        for fac in desc["factors"]:
            print("   ", " * ".join(f["text"] for f in fac))
