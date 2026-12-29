"""Bounded symbolic export (0.13.3).

SymPy evaluates a function of a number when it builds it: ``sp.exp(Float)``
returns a Float. If the argument's magnitude is itself astronomically large
(a nested ``exp`` of a constant can reach ``10**(10**9)`` while still being a
finite SymPy Float), mpmath runs with a working precision proportional to that
magnitude: one C-level big-integer operation that can allocate tens of GB and
that the ``SIGALRM`` time budget cannot interrupt. 0.13.2 runs died this way.

Three guards keep every export bounded in memory and time:

* :func:`fold_constants` (used by ``Program.to_sympy``) evaluates every
  subtree without a feature in float64 *before* SymPy sees it. A non-finite
  value refuses the export: ``serialization_range`` if it overflows,
  ``constant_subtree_nonfinite`` if it is undefined (a pole, ``0/0``, a domain
  error). In range, SymPy builds the subtree from numbers whose magnitudes are
  all below ``2**1024``, which mpmath evaluates at the export precision.
* :func:`check_number` is applied to every node ``to_sympy`` builds: a SymPy
  number whose binary magnitude exceeds :data:`MAX_BINARY_MAGNITUDE` bits, or
  whose precision exceeds :data:`MAX_PRECISION` bits, is refused. This also
  catches numbers that appear only through SymPy's cancellation of a mixed
  subtree (``exp(exp(20 + x - x))``).
* :func:`check_literals` (in ``discovery``) refuses printed literals outside
  float64 range before the parser reads them, as since 0.13.2.

These are numerical safety bounds, not modeling thresholds: no finite float64
value has a binary magnitude above 1024, and exact export writes constants
with 17 significant digits (60 bits), so no export of float64 values reaches
either bound.

Refusals are counted here by reason (:data:`REFUSALS`); the search reports
them per run and per batch in ``discovery_stats_["export_refusals"]``.
"""

from __future__ import annotations

import math
import os
from collections import Counter, deque
from typing import Any, Sequence

import numpy as np

# Bits. The largest finite float64 is just below 2**1024; 76 bits of margin.
MAX_BINARY_MAGNITUDE = 1100
# Bits. Exact export uses Float(value, 17) (60 bits); SymPy arithmetic keeps the
# largest operand precision.
MAX_PRECISION = 256

REASONS = ("serialization_range", "constant_subtree_nonfinite", "serialization_length", "timeout")

REFUSALS: Counter = Counter()
# 0.13.6: the same counts by source, ``"<source>:<reason>"``: ``nodes`` while
# a node count (generic constants) runs, ``export`` otherwise.
SOURCE = {"name": "export"}
BY_SOURCE: Counter = Counter()


class ExportRefused(ValueError):
    """An export refused before SymPy could do unbounded work; ``str`` is the reason."""


def refuse(reason: str) -> ExportRefused:
    if not _QUIET["on"]:
        REFUSALS[reason] += 1
        BY_SOURCE[f"{SOURCE['name']}:{reason}"] += 1
    return ExportRefused(reason)


def count_timeout() -> None:
    REFUSALS["timeout"] += 1
    BY_SOURCE[f"{SOURCE['name']}:timeout"] += 1


def snapshot() -> dict:
    return dict(REFUSALS)


def since(before: dict) -> dict:
    """Refusals counted after ``before`` (a :func:`snapshot`), by reason."""
    return {k: v - before.get(k, 0) for k, v in REFUSALS.items() if v - before.get(k, 0)}


# -- debug hook: tokens of each export attempt, written before it starts ---------------------

_DEBUG = {"path": None, "handle": None}


def set_debug_log(path: str | None) -> None:
    """Write the tokens of every SymPy export attempt to ``path`` before it starts."""
    handle = _DEBUG["handle"]
    if handle is not None:
        handle.close()
    _DEBUG["path"] = path
    _DEBUG["handle"] = None if path is None else open(path, "a", buffering=1)


# The last attempt, and the last timed-out attempts (diagnostics).
_LAST = {"where": None, "tokens": ()}
TIMED_OUT: deque = deque(maxlen=64)


def log_attempt(where: str, tokens: Sequence[str]) -> None:
    _LAST["where"], _LAST["tokens"] = where, tokens
    handle = _DEBUG["handle"]
    if handle is None:
        return
    handle.write(where + "\t" + " ".join(map(str, tokens)) + "\n")
    handle.flush()
    os.fsync(handle.fileno())


# -- the numeric pre-check -----------------------------------------------------------------

def _sq(a):
    return a * a


_UNARY = {
    "square": _sq,
    "cube": lambda a: a * a * a,
    "abs": abs,
    "neg": lambda a: -a,
    "sign": lambda a: float(np.sign(a)),
    "sqrt": lambda a: math.sqrt(abs(a)),
    "cbrt": lambda a: float(np.cbrt(a)),
    "log": lambda a: math.log(abs(a) + 1e-10),
    "log10": lambda a: math.log(abs(a) + 1e-10) / math.log(10.0),
    "log2": lambda a: math.log(abs(a) + 1e-10) / math.log(2.0),
    "exp": lambda a: float(np.exp(a)),
    "sin": lambda a: float(np.sin(a)),
    "cos": lambda a: float(np.cos(a)),
    "tan": lambda a: float(np.tan(a)),
    "sinh": lambda a: float(np.sinh(a)),
    "cosh": lambda a: float(np.cosh(a)),
    "tanh": lambda a: float(np.tanh(a)),
    "arcsin": lambda a: float(np.arcsin(a)),
    "arccos": lambda a: float(np.arccos(a)),
    "arctan": lambda a: float(np.arctan(a)),
    "arcsinh": lambda a: float(np.arcsinh(a)),
    "arctanh": lambda a: float(np.arctanh(a)),
    "sigmoid": lambda a: float(1.0 / (1.0 + np.exp(-a))),
}


def _pow(a: float, b: float, domain: str) -> float:
    base = abs(a) if domain == "abs" else a
    if base == 0 and b < 0:
        return math.nan  # a pole
    if base < 0:
        return math.nan if b != int(b) else float(np.power(base, b))
    return float(np.power(base, b))


def _value(kind: str, op: str, args: list[float], exact: bool, domain: str) -> float:
    if kind == "un":
        a = args[0]
        if op == "reciprocal":
            d = a if exact else a + 1e-9
            return math.nan if d == 0 else 1.0 / d
        return _UNARY[op](a)
    if kind == "punary":
        c, a = args
        return _pow(a, c, domain) if op == "powC" else float(np.exp(c * a))
    l, r = args
    if op == "+":
        return l + r
    if op == "-":
        return l - r
    if op == "*":
        return l * r
    if op == "/":
        d = r if exact else r + 1e-9
        return math.nan if d == 0 else l / d
    return _pow(l, r, domain)


_QUIET = {"on": False}


def exportable_constants(root: Any, theta: Sequence[float], domain: str) -> str | None:
    """None if the export of these constants passes the float64 pre-check, else the reason.

    The check of :func:`fold_constants` (exact export), without counting a
    refusal (0.13.4: used before and during fitting).
    """
    _QUIET["on"] = True
    try:
        fold_constants(root, theta, True, domain)
    except ExportRefused as exc:
        return str(exc)
    finally:
        _QUIET["on"] = False
    return None


def fold_constants(root: Any, theta: Sequence[float], exact: bool, domain: str) -> dict:
    """float64 value of every subtree without a feature, by ``id(node)``.

    Raises :class:`ExportRefused` at the first non-finite value: no subtree
    whose value is out of float64 range is ever handed to SymPy.
    """
    values: dict = {}

    def rec(node) -> bool:
        """Whether the subtree is constant (no feature); fills ``values``."""
        k = node.kind
        if k == "feat":
            return False
        if k == "const":
            values[id(node)] = float(node.value)
            return True
        if k == "param":
            values[id(node)] = float(theta[node.slot])
            return True
        constant = True
        for child in node.children:
            constant = rec(child) and constant
        if not constant:
            return False
        args = [values[id(c)] for c in node.children]
        if k == "punary":
            args = [float(theta[node.slot])] + args
        with np.errstate(all="ignore"):
            try:
                v = _value(k, node.op, args, exact, domain)
            except (OverflowError, ValueError, ZeroDivisionError):
                v = math.inf
        if math.isnan(v):
            raise refuse("constant_subtree_nonfinite")
        if math.isinf(v):
            raise refuse("serialization_range")
        values[id(node)] = v
        return True

    rec(root)
    return values


def check_number(expr: Any) -> Any:
    """Refuse a SymPy number beyond the technical bounds; return ``expr`` otherwise."""
    if not getattr(expr, "is_Number", False):
        return expr
    if expr.is_Float:
        sign, man, exp, bc = expr._mpf_
        if (man and exp + bc > MAX_BINARY_MAGNITUDE) or expr._prec > MAX_PRECISION:
            raise refuse("serialization_range")
    elif expr.is_Rational:
        if max(abs(int(expr.p)).bit_length(), int(expr.q).bit_length()) > MAX_BINARY_MAGNITUDE:
            raise refuse("serialization_range")
    return expr


# Budget mode of the bounded SymPy steps (export, node counts). "wall" (the
# default, as in 0.13.2) bounds each by SIGALRM, so a run's decisions depend on
# the machine's speed. "operations" drops the wall-clock bound: every step is
# then bounded by the structural limits (max_len tokens, the printed-text and
# node caps) and by the numeric guards above, so a run can be replayed exactly.
# EMERGENCY_SECONDS still bounds a step in that mode; if it fires, the event
# is counted as ``emergency_timeout`` (the run is then not replayable).
MODE = {"budget": "wall"}
EMERGENCY_SECONDS = 60.0


def budget(limit: float):
    from nsr_engine.engine import _time_budget

    if MODE["budget"] in ("operations", "work"):
        return _Emergency()
    return _time_budget(limit)


class _Emergency:
    def __enter__(self):
        from nsr_engine.engine import _time_budget

        self._cm = _time_budget(EMERGENCY_SECONDS)
        return self._cm.__enter__()

    def __exit__(self, kind, exc, tb):
        if kind is not None and issubclass(kind, TimeoutError):
            REFUSALS["emergency_timeout"] += 1
        return self._cm.__exit__(kind, exc, tb)


class counted_timeout:
    """Context manager: count a ``TimeoutError`` raised inside it, then re-raise."""

    def __enter__(self):
        return self

    def __exit__(self, kind, exc, tb):
        if kind is not None and issubclass(kind, TimeoutError):
            count_timeout()
            TIMED_OUT.append((_LAST["where"], " ".join(map(str, _LAST["tokens"]))))
        return False
