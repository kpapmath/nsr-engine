"""Structural fingerprints, data fingerprints and training-only data profiles."""

from __future__ import annotations

import hashlib
import math
from typing import Mapping, Sequence

import numpy as np

from nsr_engine.freeconst import FREE_CONST_TOKEN, PARAM_UNARY_OPS

_COMMUTATIVE = {"+", "*"}


def _arity(token: str, arity: Mapping[str, int]) -> int:
    return 1 if token in PARAM_UNARY_OPS else arity.get(token, 0)


def canonical(tokens: Sequence[str], arity: Mapping[str, int]) -> str:
    """Canonical text of a prefix, ignoring constant values.

    Children of ``+`` and ``*`` are sorted, so ``x0+C`` and ``C+x0`` match.
    Variable identities and the order of noncommutative operands are kept.
    Every free constant prints as ``C``; fixed constant tokens keep their value.
    """
    pos = 0

    def rec() -> str:
        nonlocal pos
        token = tokens[pos]
        pos += 1
        kids = [rec() for _ in range(_arity(token, arity))]
        if token in _COMMUTATIVE:
            kids.sort()
        if token == FREE_CONST_TOKEN:
            return "C"
        return token if not kids else f"{token}({','.join(kids)})"

    text = rec()
    if pos != len(tokens):
        raise ValueError("incomplete prefix")
    return text


def fingerprint(tokens: Sequence[str], arity: Mapping[str, int]) -> str:
    """Bounded 16-hex-digit digest of :func:`canonical`."""
    return hashlib.blake2b(canonical(tokens, arity).encode(), digest_size=8).hexdigest()


def data_fingerprint(matrix: np.ndarray, y: np.ndarray) -> str:
    data = np.column_stack([np.asarray(matrix, dtype="<f8"), np.asarray(y, dtype="<f8")])
    return hashlib.sha256(np.ascontiguousarray(data).tobytes()).hexdigest()[:24]


def robust_scale(values: np.ndarray) -> float:
    """Interquartile half-range, falling back to the median and then to one."""
    values = np.asarray(values, dtype=np.float64)
    q1, med, q3 = np.quantile(values, [0.25, 0.5, 0.75])
    for candidate in ((q3 - q1) / 2, abs(med), float(np.max(np.abs(values)))):
        if candidate > 0 and math.isfinite(candidate):
            return float(candidate)
    return 1.0


def profile(arrays: Mapping[str, np.ndarray], y: np.ndarray) -> dict:
    """Training-only summaries: ranges, robust scales, zeros and constant columns."""
    features = {}
    for name, column in arrays.items():
        column = np.asarray(column, dtype=np.float64)
        features[name] = dict(
            min=float(column.min()), max=float(column.max()),
            median=float(np.median(column)), scale=robust_scale(column),
            zero_fraction=float(np.mean(column == 0)),
            constant=bool(np.ptp(column) == 0),
            positive=bool((column > 0).all()), negative=bool((column < 0).all()),
            log10_span=float(np.log10(max(np.abs(column).max(), 1e-300))
                             - np.log10(max(np.abs(column[column != 0]).min(), 1e-300)))
            if (column != 0).any() else 0.0,
        )
    return dict(features=features, target=dict(
        min=float(y.min()), max=float(y.max()), median=float(np.median(y)),
        scale=robust_scale(y), log_ratio=_log_ratio(y),
        **({} if (y > 0).all() else dict(negative_fraction=float(np.mean(y < 0)),
                                         zero_fraction=float(np.mean(y == 0)))),
    ))


def _log_ratio(y: np.ndarray) -> float | None:
    """ln(max/min) of positive targets; of the nonzero magnitudes otherwise."""
    if (y > 0).all():
        return float(np.log(y.max() / y.min()))
    magnitude = np.abs(y[y != 0])
    return float(np.log(magnitude.max() / magnitude.min())) if magnitude.size else None


def power_of_two(value: float) -> float:
    """Nearest power of two, so rescaling and its inverse are exact in float."""
    if not value > 0 or not math.isfinite(value):
        return 1.0
    return float(2.0 ** round(math.log2(value)))
