"""Synthetic generators for the 0.13.2 benchmark (suites a-h).

Benchmark-only. Nothing in ``nsr_engine`` imports this module: the planted
formulas, groupings and ranks below never reach the inference path. Each
data set is a pure function of ``(suite, seed)``.

Suites ``a``-``g`` are the 0.13.1 suites, unchanged
(``separable_fix_generators``). Suite ``h`` is new: a planted rank-3
log-separable target

``y = exp(c0 + sum_{r<=3} lam_r * prod_v f_{r,v}(x_v))``

on a product grid of 3 inputs with 15-25 levels each, as in suite ``g``, but
the planted formula must fit a node cap in *exported* nodes: the cap is 60
for even seeds and 100 for odd seeds, and factors are redrawn until the
planted expression, written as the engine exports a separation
(``exp(C0 + C_1*f11*f12*f13 + ...)`` with ``log(|a| + 1e-10)`` and
``sqrt(|a|)``), has at most that many SymPy nodes. Coverage is 100% for
seeds = 1 (mod 4), else drawn from 50-100%; noise rotates 0, 0.1%, 1% by
seed (``seed % 3``), multiplicative and clipped at 3 sigma.

The node count uses SymPy directly (not the library), on the planted
expression with its constants.
"""

from __future__ import annotations

import numpy as np

from separable_fix_generators import G_NOISE, evaluate, formula_text, random_formula
from separable_fix_generators import SUITES as SUITES_0131
from separable_fix_generators import make_dataset as make_0131

SUITES = SUITES_0131 + ("h",)
H_CAPS = (60, 100)


def _sympy_text(tokens, theta, name):
    """The engine's export of a prefix factor (abs-guarded log and sqrt)."""
    pos, slot = [0], [0]

    def rec():
        tok = tokens[pos[0]]
        pos[0] += 1
        if tok == "x":
            return name
        if tok == "C":
            value = theta[slot[0]]
            slot[0] += 1
            return f"({value!r})"
        if tok == "log":
            return f"log(Abs({rec()}) + 1.0e-10)"
        if tok == "sqrt":
            return f"Pow(Abs({rec()}), 1/2)"
        if tok == "square":
            return f"({rec()})**2"
        if tok in ("exp", "sin", "cos"):
            return f"{tok}({rec()})"
        a = rec()
        return f"(({a}) {tok} ({rec()}))"

    return rec()


def planted_nodes(desc) -> int:
    """SymPy nodes of the planted expression as the engine would export it."""
    import sympy as sp

    terms = []
    for lam, fac in zip(desc["lambdas"], desc["factors"]):
        prod = " * ".join(f"({_sympy_text(f['tokens'], f['theta'], f['variable'])})" for f in fac)
        terms.append(f"({lam * desc['scale']!r}) * {prod}")
    text = f"exp(({desc['c0']!r}) + " + " + ".join(terms) + ")"
    expr = sp.sympify(text, locals={f"x{j}": sp.Symbol(f"x{j}") for j in range(3)})
    return sum(1 for _ in sp.preorder_traversal(expr))


def make_h(seed: int, *, cap=None, levels=None, coverage=None, noise=None, rank=3) -> dict:
    """Suite h: planted rank-3 log-separable target within a node cap."""
    rng = np.random.default_rng([17, 8, seed])
    d = 3
    cap = cap if cap is not None else H_CAPS[seed % 2]
    counts = levels if levels is not None else [int(v) for v in rng.integers(15, 26, d)]
    if isinstance(counts, int):
        counts = [counts] * d
    lo = np.round(rng.uniform(0.3, 1.5, d), 2)
    hi = lo + np.round(rng.uniform(1.0, 3.0, d), 2)
    axes = [np.linspace(lo[j], hi[j], counts[j]) for j in range(d)]
    # Short factors so that the planted separation fits the cap.
    max_tokens = 3 if cap <= 60 else 5
    for _ in range(2000):
        columns = []
        for v in range(d):
            for _ in range(10_000):
                draw = [random_formula(rng, axes[v], min_tokens=2, max_tokens=max_tokens, max_constants=1)
                        for _ in range(rank)]
                M = np.column_stack([evaluate(t, axes[v], th) for t, th in draw] + [np.ones(len(axes[v]))])
                M = M / np.linalg.norm(M, axis=0)
                if np.linalg.svd(M, compute_uv=False)[-1] > 1e-6 * np.linalg.svd(M, compute_uv=False)[0]:
                    break
            columns.append(draw)
        factors = [[columns[v][r] for v in range(d)] for r in range(rank)]
        lams = np.round(rng.uniform(0.3, 1.0, rank) * rng.choice((-1, 1), rank), 3)

        def raw(X, factors=factors, lams=lams):
            return sum(lam * np.prod([evaluate(t, X[:, v], th) for v, (t, th) in enumerate(fac)], axis=0)
                       for lam, fac in zip(lams, factors))

        grid = np.stack(np.meshgrid(*axes, indexing="ij"), -1).reshape(-1, d)
        sample = raw(grid)
        scale = float(np.round(2.0 / max(float(np.ptp(sample)), 1e-9), 3)) or 1.0
        c0 = float(np.round(rng.uniform(-0.5, 0.5), 3))
        desc = dict(rank=rank, c0=c0, scale=scale, lambdas=lams.tolist(),
                    grouping=[[f"x{j}"] for j in range(d)],
                    factors=[[dict(variable=f"x{v}", tokens=list(t), theta=list(th),
                                   text=formula_text(t, th, f"x{v}"))
                              for v, (t, th) in enumerate(fac)] for fac in factors],
                    tokens=sum(len(t) for fac in factors for t, _ in fac))
        nodes = planted_nodes(desc)
        if nodes <= cap:
            break
    else:
        raise RuntimeError("no planted formula within the cap")

    def logy(X):
        return c0 + scale * raw(X)

    if coverage is None:
        coverage = 1.0 if seed % 4 == 1 else float(np.round(rng.uniform(0.5, 1.0), 2))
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
    desc.update(suite="h", seed=seed, inputs=d, rows=len(y), levels=counts, coverage=coverage,
                ranges=[lo.tolist(), hi.tolist()], noise=sigma, cap=cap, planted_nodes=nodes,
                log_range=float(np.ptp(np.log(clean))))
    return dict(X=X, y=y, clean=clean, X_extrapolation=X_ex[ok], y_extrapolation=y_ex[ok],
                description=desc)


def make_dataset(suite: str, seed: int) -> dict:
    if suite == "h":
        return make_h(seed)
    return make_0131(suite, seed)


if __name__ == "__main__":
    for seed in range(1101, 1109):
        data = make_h(seed)
        desc = data["description"]
        print(seed, data["X"].shape, desc["levels"], desc["coverage"], desc["noise"], "cap", desc["cap"],
              "nodes", desc["planted_nodes"], round(desc["log_range"], 2))
        for fac in desc["factors"]:
            print("   ", " * ".join(f["text"] for f in fac))
