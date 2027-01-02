"""Candidate targets for the decisive policy test: existing + Nguyen + generated.

Three sources, for two different jobs.

**External validity** comes from targets other people chose: the 9 in
``benchmarks/equations.py`` (so this program's numbers can be read against the
previous sweeps) and the 12 Nguyen benchmarks from Petersen et al. 2021 already
encoded in ``benchmarks/nguyen.py``.

**Statistical power** comes from generated targets.  ``policy_contribution``
established that the binding constraint is the *number of informative formulas*
-- 80% power at a +0.03 R2 effect needs ~92 of them, and the 9-target suite has
about 4 -- and no fixed benchmark suite in common use is both large enough and
tunable to the difficulty band this program needs.  So targets are drawn from a
controlled grammar instead, which gives an unlimited supply at exactly the
complexity being calibrated.

Everything is rebuilt deterministically from its **name**, because the sweep
drivers ship job names to worker processes rather than the objects (an
``Equation`` carries a lambda and cannot be pickled).  ``get_target(name)`` in a
child process must return byte-identical data to the parent's.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import sympy as sp

_HERE = Path(__file__).resolve().parent
_BENCH = _HERE.parent
for _p in (str(_BENCH), str(_BENCH.parent / "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from equations import ALL_EQUATIONS, Equation  # noqa: E402

# Operators the generator draws from.  Deliberately the engine's own vocabulary
# minus the ones that mostly produce overflow-masked NaNs (`exp` of a wide
# domain, `cube` of one) -- a target the engine cannot score is not a target.
_BINARY = ("+", "-", "*")
_UNARY = ("square", "abs", "log", "sin", "cos", "sqrt")

# Applied to the *argument* of a unary op so the target stays finite on its
# domain: log and sqrt need a positive argument.
_NEEDS_POSITIVE = {"log", "sqrt"}

_SYMPY_UNARY = {
    "square": lambda a: a ** 2,
    "abs": sp.Abs,
    "log": lambda a: sp.log(sp.Abs(a) + 1),   # +1 keeps it finite at 0
    "sin": sp.sin,
    "cos": sp.cos,
    "sqrt": lambda a: sp.sqrt(sp.Abs(a)),
}


def _random_expr(rng: np.random.Generator, syms: list, depth: int):
    """A random expression tree of the given depth over ``syms``.

    Leaves are a variable or a small constant; internal nodes are drawn from the
    binary/unary menus above.  Depth rather than node count is the control knob
    because depth is what drives the *branching* the engine's sampler has to
    search through, which is the quantity this program is calibrating.
    """
    if depth <= 0:
        if rng.random() < 0.75 or not syms:
            return syms[rng.integers(len(syms))] if syms else sp.Integer(1)
        return sp.Rational(int(rng.integers(1, 4)))
    if rng.random() < 0.35:
        op = _UNARY[rng.integers(len(_UNARY))]
        return _SYMPY_UNARY[op](_random_expr(rng, syms, depth - 1))
    op = _BINARY[rng.integers(len(_BINARY))]
    a = _random_expr(rng, syms, depth - 1)
    b = _random_expr(rng, syms, depth - 1)
    return {"+": a + b, "-": a - b, "*": a * b}[op]


def _unary_ops_used(expr) -> tuple[str, ...]:
    """Which engine unary ops a generated target needs, so runners can enable them."""
    used = set()
    for node in sp.preorder_traversal(expr):
        if isinstance(node, sp.log):
            used.add("log")
        elif isinstance(node, sp.sin):
            used.add("sin")
        elif isinstance(node, sp.cos):
            used.add("cos")
        elif isinstance(node, sp.Abs):
            used.add("abs")
        elif isinstance(node, sp.Pow):
            e = node.exp
            if e == 2:
                used.add("square")
            elif e == sp.Rational(1, 2):
                used.add("sqrt")
    return tuple(sorted(used))


def _viable(fn, n_features: int, domain: tuple[float, float]) -> bool:
    """Reject degenerate targets before they waste a fit.

    A target is only useful if it is finite over its domain, actually varies,
    and is not so wildly scaled that noise-relative comparisons stop meaning
    anything.  These are the failure modes a random grammar produces most.
    """
    rng = np.random.default_rng(0)
    X = rng.uniform(domain[0], domain[1], size=(2048, n_features))
    try:
        y = np.asarray(fn(X), dtype=np.float64)
    except Exception:
        return False
    if y.shape != (2048,) or not np.all(np.isfinite(y)):
        return False
    sd = float(np.std(y))
    if sd < 1e-6 or sd > 1e6:          # constant, or numerically absurd
        return False
    if float(np.max(np.abs(y))) > 1e8:
        return False
    return True


def generated_target(idx: int, *, depth: int, n_features: int,
                     domain: tuple[float, float] = (-2.0, 2.0)) -> Equation | None:
    """The ``idx``-th generated target at this complexity, or None if degenerate.

    Deterministic in ``(idx, depth, n_features)`` so any process rebuilds the
    identical target from the name alone.
    """
    rng = np.random.default_rng(1_000_000 + idx * 97 + depth * 7919 + n_features * 104729)
    syms = [sp.Symbol(f"x{i}") for i in range(n_features)]
    for _ in range(40):                # retry until a viable draw appears
        expr = _random_expr(rng, syms, depth)
        expr = sp.simplify(expr) if len(str(expr)) < 200 else expr
        if not expr.free_symbols:      # constant target: useless
            continue
        try:
            f = sp.lambdify(syms, expr, modules="numpy")
        except Exception:
            continue

        def fn(X, _f=f, _n=n_features):
            out = _f(*(X[:, i] for i in range(_n)))
            return np.broadcast_to(np.asarray(out, dtype=np.float64), (X.shape[0],))

        if not _viable(fn, n_features, domain):
            continue
        return Equation(
            name=f"gen_d{depth}v{n_features}_{idx:03d}",
            tier={1: "easy", 2: "medium"}.get(depth, "hard"),
            n_features=n_features,
            fn=fn,
            domain=domain,
            extra_unary=_unary_ops_used(expr),
            pretty=str(expr),
        )
    return None


def _nguyen_targets() -> list[Equation]:
    """The 12 Nguyen benchmarks, adapted to the shared ``Equation`` interface."""
    from nguyen import NGUYEN

    out = []
    for b in NGUYEN:
        # `nguyen.Nguyen.unary` already names the ops each target needs, in the
        # engine's vocabulary; `cube` is in that vocabulary too.
        out.append(Equation(
            name=f"nguyen_{b.name}", tier="hard", n_features=b.n_vars,
            fn=b.fn, domain=b.domain, extra_unary=tuple(b.unary),
            pretty=b.pretty,
        ))
    return out


def _existing_targets() -> list[Equation]:
    """The 9 targets the previous sweeps used, renamed so provenance is visible."""
    return [
        Equation(name=f"base_{e.name}", tier=e.tier, n_features=e.n_features,
                 fn=e.fn, domain=e.domain, extra_unary=e.extra_unary,
                 pretty=e.pretty)
        for e in ALL_EQUATIONS
    ]


# Complexity settings the generator is sampled at.  Phase 0 screens across
# these; whichever lands the control in the informative band is what phase 4
# uses.  (depth, n_features) pairs -- depth drives grammar branching, features
# drive the terminal alphabet, and both matter for whether blind coverage is
# hopeless.
GEN_GRID: tuple[tuple[int, int], ...] = (
    (2, 2), (3, 3), (3, 5), (4, 4), (4, 6),
)
GEN_PER_SETTING = 14


def all_candidates() -> list[Equation]:
    """Every candidate target, deterministic in content and order."""
    out = _existing_targets() + _nguyen_targets()
    for depth, nfeat in GEN_GRID:
        made = 0
        idx = 0
        while made < GEN_PER_SETTING and idx < GEN_PER_SETTING * 20:
            eq = generated_target(idx, depth=depth, n_features=nfeat)
            idx += 1
            if eq is None:
                continue
            out.append(eq)
            made += 1
    return out


_CACHE: dict[str, Equation] = {}


def get_target(name: str) -> Equation:
    """Rebuild one target by name -- the entry point worker processes use."""
    if not _CACHE:
        for eq in all_candidates():
            _CACHE[eq.name] = eq
    return _CACHE[name]


if __name__ == "__main__":
    cands = all_candidates()
    print(f"{len(cands)} candidate targets")
    by_src: dict[str, int] = {}
    for e in cands:
        src = e.name.split("_")[0]
        by_src[src] = by_src.get(src, 0) + 1
    for k, v in sorted(by_src.items()):
        print(f"  {k:<8} {v}")
    print("\nsample of generated targets:")
    for e in cands:
        if e.name.startswith("gen"):
            print(f"  {e.name:<22} vars={e.n_features} unary={e.extra_unary} "
                  f"{e.pretty[:70]}")
