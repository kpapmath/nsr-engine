"""Sign, interval and domain reasoning on partial and completed prefix trees.

Each subtree gets an :class:`Abstract` value. A subtree without free
parameters is evaluated exactly on the training rows using the same numpy
semantics as :class:`nsr_engine.freeconst.Program`. A subtree with free
parameters gets a conservative interval valid for *every* parameter value.

Statuses:

* ``INVALID``: some training row is non-finite for every parameter value.
  Such a tree can never be scored, since every row must be finite.
* ``UNCERTAIN``: some parameter values may fail. Constrained starts and the
  runtime check of every row decide.
* ``SAFE``: finite for every finite parameter value, up to floating overflow
  of the intervals, which is itself tracked.

Only ``INVALID`` removes a candidate. Nothing here clips values, drops rows
or changes operator semantics: an uncertain denominator interval containing
zero is not treated as a proof of failure.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Sequence

import numpy as np

from nsr_engine.freeconst import FREE_CONST_TOKEN, PARAM_UNARY_OPS, POW_TOKEN, pow_numpy

SAFE, UNCERTAIN, INVALID = "safe", "uncertain", "invalid"
_RANK = {SAFE: 0, UNCERTAIN: 1, INVALID: 2}
_BINARY = ("+", "-", "*", "/", POW_TOKEN)
_EXP_LIMIT = 709.0
_TINY = 1e-9
INF = float("inf")


@dataclass
class Abstract:
    status: str
    lo: float
    hi: float
    exact: np.ndarray | None = None
    reason: str | None = None

    @property
    def nonzero(self) -> bool:
        return self.lo > _TINY or self.hi < -_TINY


def _worst(*values: str) -> str:
    return max(values, key=_RANK.__getitem__)


def _from_exact(values: np.ndarray, op: str) -> Abstract:
    if not np.isfinite(values).all():
        return Abstract(INVALID, -INF, INF, None, f"nonfinite:{op}")
    return Abstract(SAFE, float(values.min()), float(values.max()), values)


def _unary_exact(op: str, a: np.ndarray) -> np.ndarray:
    from nsr_engine.engine import _NUMPY_UNARY

    with np.errstate(all="ignore"):
        return _NUMPY_UNARY[op](a)


def _binary_exact(op: str, l: np.ndarray, r: np.ndarray, pow_domain: str) -> np.ndarray:
    # Mirrors Program._eval exactly.
    with np.errstate(all="ignore"):
        if op == "+":
            return l + r
        if op == "-":
            return l - r
        if op == "*":
            prod = l * r
            return np.where(np.isfinite(prod), prod, np.nan)
        if op == "/":
            return l / np.where(np.abs(r) < _TINY, np.nan, r)
        return pow_numpy(l, r, pow_domain)


def _mul(a: Abstract, b: Abstract) -> tuple[float, float]:
    with np.errstate(all="ignore"):
        products = [a.lo * b.lo, a.lo * b.hi, a.hi * b.lo, a.hi * b.hi]
    products = [0.0 if np.isnan(p) else p for p in products]
    return min(products), max(products)


_MONOTONE = {
    "neg": lambda lo, hi: (-hi, -lo),
    "arctan": lambda lo, hi: (float(np.arctan(lo)), float(np.arctan(hi))),
    "arcsinh": lambda lo, hi: (float(np.arcsinh(lo)), float(np.arcsinh(hi))),
    "tanh": lambda lo, hi: (float(np.tanh(lo)), float(np.tanh(hi))),
    "sinh": lambda lo, hi: (float(np.sinh(lo)) if lo > -_EXP_LIMIT else -INF,
                            float(np.sinh(hi)) if hi < _EXP_LIMIT else INF),
    "exp": lambda lo, hi: (float(np.exp(lo)) if lo < _EXP_LIMIT else INF,
                           float(np.exp(hi)) if hi < _EXP_LIMIT else INF),
    "cube": lambda lo, hi: (lo ** 3 if abs(lo) < 1e100 else np.sign(lo) * INF,
                            hi ** 3 if abs(hi) < 1e100 else np.sign(hi) * INF),
}


def _even(lo: float, hi: float, f) -> tuple[float, float]:
    m = 0.0 if lo <= 0 <= hi else min(abs(lo), abs(hi))
    big = max(abs(lo), abs(hi))
    return f(m), f(big)


def unary(op: str, a: Abstract) -> Abstract:
    if a.exact is not None:
        return _from_exact(_unary_exact(op, a.exact), op)
    status = a.status
    lo, hi = -INF, INF
    if op in _MONOTONE:
        lo, hi = _MONOTONE[op](a.lo, a.hi)
        if op in ("exp", "sinh") and a.hi >= _EXP_LIMIT:
            status = _worst(status, UNCERTAIN)
        if op == "sinh" and a.lo <= -_EXP_LIMIT:
            status = _worst(status, UNCERTAIN)
        if op == "cube" and max(abs(a.lo), abs(a.hi)) >= 1e100:
            status = _worst(status, UNCERTAIN)
    elif op == "square":
        lo, hi = _even(a.lo, a.hi, lambda v: v * v if v < 1e150 else INF)
        if hi == INF:
            status = _worst(status, UNCERTAIN)
    elif op == "abs":
        lo, hi = _even(a.lo, a.hi, lambda v: v)
    elif op == "sqrt":
        lo, hi = _even(a.lo, a.hi, np.sqrt)
    elif op in ("log", "log10", "log2"):
        f = {"log": np.log, "log10": np.log10, "log2": np.log2}[op]
        lo, hi = _even(a.lo, a.hi, lambda v: float(f(v + 1e-10)))
    elif op == "cosh":
        lo, hi = _even(a.lo, a.hi, lambda v: float(np.cosh(v)) if v < _EXP_LIMIT else INF)
        if hi == INF:
            status = _worst(status, UNCERTAIN)
    elif op in ("sin", "cos"):
        lo, hi = -1.0, 1.0
    elif op == "sign":
        lo, hi = float(np.sign(a.lo)), float(np.sign(a.hi))
    elif op == "reciprocal":
        if not a.nonzero:
            status = _worst(status, UNCERTAIN)
        else:
            lo, hi = sorted((1 / a.hi if a.hi else -INF, 1 / a.lo if a.lo else INF))
    elif op == "tan":
        status = _worst(status, UNCERTAIN)
    else:  # an operator without interval rules stays conservative
        status = _worst(status, UNCERTAIN)
    return Abstract(status, float(lo), float(hi), None, a.reason)


def binary(op: str, l: Abstract, r: Abstract, pow_domain: str = "abs") -> Abstract:
    if l.exact is not None and r.exact is not None:
        return _from_exact(_binary_exact(op, l.exact, r.exact, pow_domain), op)
    if op == POW_TOKEN:
        return power(l, r, pow_domain)
    if op == "/" and r.exact is not None and (np.abs(r.exact) < _TINY).any():
        # The numerator cannot repair a pole: the row is NaN for every theta.
        return Abstract(INVALID, -INF, INF, None, "zero_denominator")
    status = _worst(l.status, r.status)
    if op in ("+", "-"):
        lo = l.lo + r.lo if op == "+" else l.lo - r.hi
        hi = l.hi + r.hi if op == "+" else l.hi - r.lo
    elif op == "*":
        lo, hi = _mul(l, r)
    else:
        if not r.nonzero:
            return Abstract(_worst(status, UNCERTAIN), -INF, INF, None, l.reason or r.reason)
        inv = Abstract(SAFE, *sorted((1 / r.hi, 1 / r.lo)))
        lo, hi = _mul(l, inv)
    if not (np.isfinite(lo) and np.isfinite(hi)) and status == SAFE and (
            np.isfinite([l.lo, l.hi, r.lo, r.hi]).all()):
        status = UNCERTAIN  # finite inputs whose bound overflows
    lo, hi = (float(v) if not np.isnan(v) else (-INF if i == 0 else INF)
              for i, v in enumerate((lo, hi)))
    return Abstract(status, lo, hi, None, l.reason or r.reason)


def power(base: Abstract, exponent: Abstract, pow_domain: str = "abs") -> Abstract:
    status = _worst(base.status, exponent.status)
    if base.status == INVALID:
        # A NaN base yields 1 when the exponent can be zero.
        status = UNCERTAIN if exponent.exact is None else INVALID
    if base.exact is not None:
        if pow_domain == "positive" and (base.exact <= 0).any():
            return Abstract(INVALID, -INF, INF, None, "nonpositive_base")
        if (base.exact == 0).any():
            status = _worst(status, UNCERTAIN)
    elif not (base.lo > 0 or base.hi < 0):
        status = _worst(status, UNCERTAIN)
    return Abstract(_worst(status, UNCERTAIN), 0.0, INF, None, base.reason)


def param_unary(op: str, a: Abstract, pow_domain: str = "abs") -> Abstract:
    free = Abstract(SAFE, -INF, INF)
    if op == "powC":
        return power(a, free, pow_domain)
    if a.status == INVALID:
        return a
    # exp(C*a) is finite at C = 0 but can overflow for large |C|.
    return Abstract(_worst(a.status, UNCERTAIN) if a.exact is None or a.exact.any() else a.status,
                    0.0, INF, None, a.reason)


def leaf(token: str, arrays: Mapping[str, np.ndarray], n: int) -> Abstract:
    from nsr_engine.engine import _CONST_VALUES

    if token == FREE_CONST_TOKEN:
        return Abstract(SAFE, -INF, INF)
    if token in _CONST_VALUES:
        return _from_exact(np.full(n, _CONST_VALUES[token]), token)
    return _from_exact(np.asarray(arrays[token], dtype=np.float64), token)


def combine(token: str, children: Sequence[Abstract], pow_domain: str = "abs") -> Abstract:
    if token in PARAM_UNARY_OPS:
        return param_unary(token, children[0], pow_domain)
    if token in _BINARY:
        return binary(token, children[0], children[1], pow_domain)
    if children[0].status == INVALID:
        return children[0]
    return unary(token, children[0])


def analyze(tokens: Sequence[str], arrays: Mapping[str, np.ndarray], n: int,
            arity: Mapping[str, int], pow_domain: str = "abs") -> Abstract:
    """Status of a complete prefix; raises ValueError if it is incomplete."""
    builder = Builder(arrays, n, arity, pow_domain)
    for token in tokens:
        builder.push(token)
    if builder.result is None:
        raise ValueError("incomplete prefix")
    return builder.result


class Builder:
    """Incremental abstract evaluation of a prefix being sampled."""

    def __init__(self, arrays, n, arity, pow_domain="abs"):
        self.arrays, self.n, self.arity, self.pow_domain = arrays, n, arity, pow_domain
        self.frames: list[tuple[str, list[Abstract]]] = []
        self.result: Abstract | None = None
        self.worst = SAFE

    def _close(self, value: Abstract, frames) -> tuple[Abstract | None, Abstract]:
        """Fold ``value`` into ``frames`` (mutated); return (root or None, worst seen)."""
        worst = value
        while frames:
            op, kids = frames[-1]
            kids.append(value)
            needed = 1 if op in PARAM_UNARY_OPS else self.arity[op]
            if len(kids) < needed:
                return None, worst
            frames.pop()
            value = combine(op, kids, self.pow_domain)
            if _RANK[value.status] > _RANK[worst.status]:
                worst = value
        return value, worst

    def push(self, token: str) -> None:
        if self.result is not None:
            raise ValueError("prefix already complete")
        if token in PARAM_UNARY_OPS or self.arity.get(token, 0):
            self.frames.append((token, []))
            return
        root, worst = self._close(leaf(token, self.arrays, self.n), self.frames)
        self.worst = max(self.worst, worst.status, key=_RANK.__getitem__)
        self.result = root

    def would_invalidate(self, token: str) -> bool:
        """Whether emitting leaf ``token`` now completes a provably invalid subtree."""
        frames = [(op, list(kids)) for op, kids in self.frames]
        _, worst = self._close(leaf(token, self.arrays, self.n), frames)
        return worst.status == INVALID
