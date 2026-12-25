"""Free constants inside the search: a compile-once evaluator and its fitter.

New in 0.10.0.  The fixed constant menu (``-1, -0.5, 0.5, 1, 2``) means a
correct structure such as ``exp(-0.39*x)`` is only ever sampled as
``exp(-0.5*x)``, scores poorly, and is dropped before post-hoc refinement could
repair it.  With ``const_mode="free"`` the grammar has a placeholder terminal
``C`` instead; every ``C`` in a sampled expression is a free parameter, fitted
*before* the expression is scored, so the reward judges a structure at its best
constants (the approach of DSR/uDSR, which use BFGS per candidate, and of
Operon, which uses Levenberg-Marquardt).

This module is self-contained numerics:

* :func:`compile_prefix` parses a prefix token sequence **once** into a tree
  whose leaves address parameter slots ``theta[k]`` (in the order the
  parameter-bearing tokens appear), so it can be evaluated many times for
  different ``theta`` without re-parsing.  Evaluation follows exactly the
  NaN/inf conventions of ``engine._eval_prefix_numpy``.
* :meth:`Program.evaluate_jac` evaluates value *and* the forward-mode Jacobian
  ``d value / d theta`` together -- the operator set is small, so every
  derivative is analytic and no finite differencing is needed.
* :func:`fit_theta` fits ``theta`` by **variable projection**: the outer affine
  ``b0 + b1*f(x; theta)`` is solved in closed form inside the residual, so the
  optimiser only ever sees ``theta``.  The residual's Jacobian is the exact
  derivative of the projected residual (Golub-Pereyra), not the Kaufman
  approximation.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Mapping, Sequence

import numpy as np

__all__ = [
    "FREE_CONST_TOKEN",
    "PARAM_UNARY_OPS",
    "Program",
    "compile_prefix",
    "fit_theta",
    "FitStats",
]

FREE_CONST_TOKEN = "C"
# Unary tokens that carry their own free constant: ``powC(a) = |a|**C`` and
# ``expC(a) = exp(C*a)``.  Two tokens for a power law or a decay instead of 4-6.
PARAM_UNARY_OPS: tuple[str, ...] = ("powC", "expC")
POW_TOKEN = "pow"
POW_DOMAINS: tuple[str, ...] = ("abs", "positive")

_LN10 = float(np.log(10.0))
_LN2 = float(np.log(2.0))


def _finite(x: np.ndarray) -> np.ndarray:
    return np.where(np.isfinite(x), x, np.nan)


def _np_unary() -> dict[str, Callable[[np.ndarray], np.ndarray]]:
    from nsr_engine.engine import _NUMPY_UNARY

    return _NUMPY_UNARY


# Derivative f'(a) of every registered unary op, matching the domain guards of
# ``_NUMPY_UNARY`` (an op that clips its input has zero slope outside the clip).
_UNARY_DERIV: dict[str, Callable[[np.ndarray, np.ndarray], np.ndarray]] = {
    # signature: (a, f(a)) -> f'(a)
    "square": lambda a, v: 2.0 * a,
    "cube": lambda a, v: 3.0 * a * a,
    "abs": lambda a, v: np.sign(a),
    "neg": lambda a, v: -np.ones_like(a),
    "sign": lambda a, v: np.zeros_like(a),
    "sqrt": lambda a, v: np.sign(a) / (2.0 * np.where(v == 0, np.nan, v)),
    "cbrt": lambda a, v: 1.0 / (3.0 * np.where(v == 0, np.nan, v * v)),
    "reciprocal": lambda a, v: -(v * v),
    "log": lambda a, v: np.sign(a) / (np.abs(a) + 1e-10),
    "log10": lambda a, v: np.sign(a) / ((np.abs(a) + 1e-10) * _LN10),
    "log2": lambda a, v: np.sign(a) / ((np.abs(a) + 1e-10) * _LN2),
    "exp": lambda a, v: v,
    "sin": lambda a, v: np.cos(a),
    "cos": lambda a, v: -np.sin(a),
    "tan": lambda a, v: 1.0 + v * v,
    "sinh": lambda a, v: np.cosh(a),
    "cosh": lambda a, v: np.sinh(a),
    "tanh": lambda a, v: 1.0 - v * v,
    "arcsin": lambda a, v: np.where(np.abs(a) < 1.0, 1.0 / np.sqrt(np.abs(1.0 - a * a)), 0.0),
    "arccos": lambda a, v: np.where(np.abs(a) < 1.0, -1.0 / np.sqrt(np.abs(1.0 - a * a)), 0.0),
    "arctan": lambda a, v: 1.0 / (1.0 + a * a),
    "arcsinh": lambda a, v: 1.0 / np.sqrt(a * a + 1.0),
    "arctanh": lambda a, v: np.where(np.abs(a) < 1.0 - 1e-7, 1.0 / (1.0 - a * a), 0.0),
    "sigmoid": lambda a, v: np.where(np.abs(a) < 50.0, v * (1.0 - v), 0.0),
}


def pow_numpy(a: np.ndarray, b: np.ndarray, domain: str = "abs") -> np.ndarray:
    """``|a|**b`` (or ``a**b`` for ``a > 0`` under ``domain="positive"``).

    NaN where ``a == 0`` and ``b < 0`` (a pole), NaN for ``a <= 0`` in the
    positive domain, and every non-finite result collapses to NaN so affine
    scoring masks it out -- the same convention as ``_finite_np``.
    """
    with np.errstate(all="ignore"):
        if domain == "positive":
            base = np.where(a > 0, a, np.nan)
        else:
            base = np.abs(a)
        out = np.power(base, b)
        out = np.where((base == 0) & (b < 0), np.nan, out)
        return _finite(out)


# ---------------------------------------------------------------------------
# Compiled program
# ---------------------------------------------------------------------------

@dataclass
class _Node:
    kind: str                 # "bin" | "un" | "punary" | "feat" | "const" | "param"
    op: str
    children: tuple["_Node", ...] = ()
    slot: int = -1            # parameter slot, for "param" and "punary"
    value: float = 0.0        # for "const"
    has_param: bool = False   # whether any parameter sits in this subtree


@dataclass
class Program:
    """A token sequence parsed once; evaluate it for any ``theta``.

    ``n_params`` is the number of free-constant slots.  Every evaluation runs
    in the dtype of the arrays handed in, except that a parameter-bearing
    evaluation promotes to float64 through ``theta`` -- constant fitting must
    run in float64, since a float32 Jacobian is useless.
    """

    root: _Node
    n_params: int
    tokens: tuple[str, ...]
    pow_domain: str = "abs"

    # -- plain evaluation --------------------------------------------------
    def evaluate(
        self,
        arrays: Mapping[str, np.ndarray],
        theta: Sequence[float] | np.ndarray | None = None,
        n_rows: int | None = None,
        fixed: dict | None = None,
    ) -> np.ndarray | None:
        """Value of the expression, or ``None`` if it is nowhere finite.

        ``fixed`` (0.13.4): a dict, owned by the caller and tied to these
        ``arrays``, that keeps the values of parameter-free subtrees between
        calls; the result is bit-identical.
        """
        if n_rows is None:
            n_rows = len(next(iter(arrays.values()))) if arrays else 0
        dtype = next(iter(arrays.values())).dtype if arrays else np.float64
        th = np.ones(self.n_params) if theta is None else np.asarray(theta, dtype=np.float64)
        with np.errstate(all="ignore"):
            if fixed is None:
                out = self._eval(self.root, arrays, th, n_rows, dtype)
            else:
                out = self._eval_cached(self.root, arrays, th, n_rows, dtype, fixed)
        if out is None:
            return None
        out = np.asarray(out)
        if out.ndim == 0:
            out = np.full(n_rows, float(out))
        if self.root.kind == "feat":
            out = out.copy()
        if not np.isfinite(out).any():
            return None
        return out

    def _eval_cached(self, node: _Node, arrays, th, n, dtype, fixed) -> np.ndarray | None:
        """``_eval`` with parameter-free subtrees looked up in ``fixed``."""
        if not node.has_param:
            if node.kind == "feat":
                return arrays.get(node.op)
            key = id(node)
            if key not in fixed:
                fixed[key] = self._eval(node, arrays, th, n, dtype)
            return fixed[key]
        k = node.kind
        if k == "param":
            return np.full(n, th[node.slot], dtype=np.float64)
        if k in ("un", "punary"):
            a = self._eval_cached(node.children[0], arrays, th, n, dtype, fixed)
            return None if a is None else self._apply(node, (a,), th)
        l = self._eval_cached(node.children[0], arrays, th, n, dtype, fixed)
        r = self._eval_cached(node.children[1], arrays, th, n, dtype, fixed)
        if l is None or r is None:
            return None
        return self._apply(node, (l, r), th)

    def _apply(self, node: _Node, args, th):
        """One operator of ``_eval`` on evaluated children (same arithmetic)."""
        k = node.kind
        if k == "un":
            return _np_unary()[node.op](args[0])
        if k == "punary":
            a = args[0]
            c = th[node.slot]
            if node.op == "powC":
                return pow_numpy(a, np.full_like(a, c, dtype=np.float64), self.pow_domain)
            return _finite(np.exp(c * a))
        l, r = args
        op = node.op
        if op == "+":
            return l + r
        if op == "-":
            return l - r
        if op == "*":
            return _finite(l * r)
        if op == "/":
            return l / np.where(np.abs(r) < 1e-9, np.nan, r)
        if op == POW_TOKEN:
            return pow_numpy(l, r, self.pow_domain)
        return None

    def _eval(self, node: _Node, arrays, th, n, dtype) -> np.ndarray | None:
        k = node.kind
        if k == "feat":
            return arrays.get(node.op)
        if k == "const":
            return np.full(n, node.value, dtype=dtype)
        if k == "param":
            return np.full(n, th[node.slot], dtype=np.float64)
        if k == "un":
            a = self._eval(node.children[0], arrays, th, n, dtype)
            return None if a is None else _np_unary()[node.op](a)
        if k == "punary":
            a = self._eval(node.children[0], arrays, th, n, dtype)
            if a is None:
                return None
            c = th[node.slot]
            if node.op == "powC":
                return pow_numpy(a, np.full_like(a, c, dtype=np.float64), self.pow_domain)
            return _finite(np.exp(c * a))
        l = self._eval(node.children[0], arrays, th, n, dtype)
        r = self._eval(node.children[1], arrays, th, n, dtype)
        if l is None or r is None:
            return None
        op = node.op
        if op == "+":
            return l + r
        if op == "-":
            return l - r
        if op == "*":
            return _finite(l * r)
        if op == "/":
            return l / np.where(np.abs(r) < 1e-9, np.nan, r)
        if op == POW_TOKEN:
            return pow_numpy(l, r, self.pow_domain)
        return None

    # -- value + forward-mode Jacobian ------------------------------------
    def evaluate_jac(
        self,
        arrays: Mapping[str, np.ndarray],
        theta: Sequence[float] | np.ndarray,
        n_rows: int,
        fixed: dict | None = None,
    ) -> tuple[np.ndarray, np.ndarray] | None:
        """``(value (n,), jacobian (n, n_params))`` in float64, or ``None``.

        Forward mode, kept sparse: a subtree's derivative is a dict holding
        only the parameters it depends on, and a constant's value and
        derivative stay scalars until the root.  On the few-hundred-row fits
        the search runs, numpy's per-call overhead -- not arithmetic -- is the
        cost, so not allocating ``(n, m)`` zeros at every node is the saving.
        """
        th = np.asarray(theta, dtype=np.float64)
        # `fit_theta` holds one errstate around the whole fit; entering one per
        # evaluation costs more than the evaluation on a few hundred rows.
        res = self._ej(self.root, arrays, th, fixed)
        if res is None:
            return None
        v, D = res
        v = np.asarray(v, dtype=np.float64)
        if v.ndim == 0:
            v = np.full(n_rows, float(v))
        J = np.zeros((n_rows, self.n_params))
        for k, col in D.items():
            J[:, k] = col
        return v, J

    def _ej(self, node: _Node, arrays, th, fixed=None):
        k = node.kind
        if fixed is not None and not node.has_param and k not in ("feat", "const"):
            # 0.13.4: a parameter-free subtree's value, kept per caller.
            key = ("ej", id(node))
            if key not in fixed:
                fixed[key] = self._ej(node, arrays, th)
            res = fixed[key]
            return None if res is None else (res[0], {})
        if k == "feat":
            a = arrays.get(node.op)
            return None if a is None else (np.asarray(a, dtype=np.float64), {})
        if k == "const":
            return node.value, {}
        if k == "param":
            return float(th[node.slot]), {node.slot: 1.0}
        if k == "un":
            res = self._ej(node.children[0], arrays, th, fixed)
            if res is None:
                return None
            a, Da = res
            a = np.asarray(a, dtype=np.float64)
            v = _np_unary()[node.op](a)
            if not Da:
                return v, {}
            d = _UNARY_DERIV[node.op](a, v)
            return v, {s: d * c for s, c in Da.items()}
        if k == "punary":
            res = self._ej(node.children[0], arrays, th, fixed)
            if res is None:
                return None
            a, Da = res
            a = np.asarray(a, dtype=np.float64)
            c = float(th[node.slot])
            if node.op == "powC":
                v = pow_numpy(a, np.full_like(a, c), self.pow_domain)
                base = np.abs(a) if self.pow_domain == "abs" else np.where(a > 0, a, np.nan)
                out = {node.slot: v * np.log(np.where(base > 0, base, np.nan))}
                if Da:
                    da = c * pow_numpy(a, np.full_like(a, c - 1.0), self.pow_domain) * np.sign(a)
                    for s, col in Da.items():
                        out[s] = out.get(s, 0.0) + da * col
            else:  # expC
                v = _finite(np.exp(c * a))
                out = {node.slot: a * v}
                if Da:
                    cv = c * v
                    for s, col in Da.items():
                        out[s] = out.get(s, 0.0) + cv * col
            return v, out
        rl = self._ej(node.children[0], arrays, th, fixed)
        if rl is None:
            return None
        rr = self._ej(node.children[1], arrays, th, fixed)
        if rr is None:
            return None
        l, Dl = rl
        r, Dr = rr
        op = node.op
        if op in ("+", "-"):
            v = l + r if op == "+" else l - r
            if not Dr:
                return v, Dl
            out = dict(Dl)
            sign = 1.0 if op == "+" else -1.0
            for s, col in Dr.items():
                out[s] = out[s] + sign * col if s in out else sign * col
            return v, out
        if op == "*":
            v = l * r
            if np.ndim(v):
                v = _finite(v)
            out = {s: col * r for s, col in Dl.items()}
            for s, col in Dr.items():
                t = col * l
                out[s] = out[s] + t if s in out else t
            return v, out
        if op == "/":
            rs = np.where(np.abs(r) < 1e-9, np.nan, r)
            v = l / rs
            out = {s: col / rs for s, col in Dl.items()}
            if Dr:
                q = v / rs
                for s, col in Dr.items():
                    t = -col * q
                    out[s] = out[s] + t if s in out else t
            return v, out
        if op == POW_TOKEN:
            la = np.asarray(l, dtype=np.float64)
            ra = np.asarray(r, dtype=np.float64)
            v = pow_numpy(la, ra, self.pow_domain)
            out = {}
            if Dl:
                da = ra * pow_numpy(la, ra - 1.0, self.pow_domain) * np.sign(la)
                out = {s: col * da for s, col in Dl.items()}
            if Dr:
                base = np.abs(la) if self.pow_domain == "abs" else np.where(la > 0, la, np.nan)
                db = v * np.log(np.where(base > 0, base, np.nan))
                for s, col in Dr.items():
                    t = col * db
                    out[s] = out[s] + t if s in out else t
            return v, out
        return None

    # -- sympy --------------------------------------------------------------
    def to_sympy(
        self,
        theta: Sequence[float] | None,
        leaf: Callable[[str], Any],
        sp: Any,
        *,
        exact: bool = False,
    ) -> Any:
        """Sympy expression with the fitted values written in place of each ``C``.

        ``leaf(token)`` maps a feature token to its sympy expression (so the
        caller decides whether features appear scaled or in raw terms).

        Bounded (0.13.3): every subtree without a feature is evaluated in
        float64 first, and the export is refused (``ExportRefused``, a
        ``ValueError`` whose text is the reason) if any such value is not
        finite; every number SymPy builds is checked against
        ``export_guard``'s technical bounds. SymPy still builds in-range
        constants itself, so the exported text is unchanged wherever the
        export succeeded before.
        """
        from nsr_engine.engine import _sympy_unary_map
        from nsr_engine.export_guard import check_number, fold_constants

        umap = _sympy_unary_map(sp)
        if exact:
            # Numeric division rejects poles, without shifting valid denominators.
            umap["reciprocal"] = lambda a: 1 / a
        th = [1.0] * self.n_params if theta is None else [float(t) for t in theta]
        from nsr_engine.timers import section

        with section("guard"):
            fold_constants(self.root, th, exact, self.pow_domain)

        def pw(a: Any, b: Any) -> Any:
            return sp.Abs(a) ** b if self.pow_domain == "abs" else a ** b

        def rec(node: _Node) -> Any:
            return check_number(build(node))

        def build(node: _Node) -> Any:
            k = node.kind
            if k == "feat":
                return leaf(node.op)
            if k == "const":
                return sp.Float(node.value)
            if k == "param":
                return sp.Float(th[node.slot], 17) if exact else sp.Float(th[node.slot])
            if k == "un":
                return umap[node.op](rec(node.children[0]))
            if k == "punary":
                a = rec(node.children[0])
                c = sp.Float(th[node.slot], 17) if exact else sp.Float(th[node.slot])
                return pw(a, c) if node.op == "powC" else sp.exp(check_number(c * a))
            l, r = rec(node.children[0]), rec(node.children[1])
            if node.op == "+":
                return l + r
            if node.op == "-":
                return l - r
            if node.op == "*":
                return l * r
            if node.op == "/":
                return l / r if exact else l / (r + sp.Float(1e-9))
            return pw(l, r)

        return rec(self.root)


def compile_prefix(
    tokens: Sequence[str],
    *,
    features: Sequence[str] | None = None,
    pow_domain: str = "abs",
) -> Program | None:
    """Parse ``tokens`` once.  ``None`` for an incomplete or unknown sequence.

    Parameter slots are numbered in prefix order of the parameter-bearing
    tokens (``C``, ``powC``, ``expC``), which is also the order
    :meth:`Program.to_sympy` consumes them in.
    """
    from nsr_engine.engine import _CONST_VALUES, _NUMPY_UNARY

    toks = tuple(tokens)
    pos = [0]
    slots = [0]
    feat_set = set(features) if features is not None else None

    def rec() -> _Node | None:
        if pos[0] >= len(toks):
            return None
        tok = toks[pos[0]]
        pos[0] += 1
        if tok in ("+", "-", "*", "/", POW_TOKEN):
            l = rec()
            if l is None:
                return None
            r = rec()
            if r is None:
                return None
            return _Node("bin", tok, (l, r), has_param=l.has_param or r.has_param)
        if tok in PARAM_UNARY_OPS:
            slot = slots[0]
            slots[0] += 1
            a = rec()
            if a is None:
                return None
            return _Node("punary", tok, (a,), slot=slot, has_param=True)
        if tok in _NUMPY_UNARY:
            a = rec()
            if a is None:
                return None
            return _Node("un", tok, (a,), has_param=a.has_param)
        if tok == FREE_CONST_TOKEN:
            slot = slots[0]
            slots[0] += 1
            return _Node("param", tok, slot=slot, has_param=True)
        if tok in _CONST_VALUES:
            return _Node("const", tok, value=_CONST_VALUES[tok])
        if feat_set is None or tok in feat_set:
            return _Node("feat", tok)
        return None

    try:
        root = rec()
    except RecursionError:
        return None
    if root is None or pos[0] != len(toks):
        return None
    return Program(root=root, n_params=slots[0], tokens=toks, pow_domain=pow_domain)


def count_params(tokens: Sequence[str]) -> int:
    """Number of free-constant slots in a token sequence."""
    return sum(1 for t in tokens if t == FREE_CONST_TOKEN or t in PARAM_UNARY_OPS)


# ---------------------------------------------------------------------------
# Variable-projection fit
# ---------------------------------------------------------------------------

@dataclass
class FitStats:
    """Counters the engine reports in its heartbeat and on the front."""

    n_fits: int = 0
    n_early_exit: int = 0
    n_flagged: int = 0          # more free constants than search_max_free_consts
    seconds: float = 0.0
    nonfinite_dropped: int = 0  # dropped at exact scoring for non-finite rows
    extra: dict = field(default_factory=dict)


# A user-supplied optimiser: ``opt(fun, jac, x0, max_nfev) -> theta``.
Optimizer = Callable[
    [Callable[[np.ndarray], np.ndarray], Callable[[np.ndarray], np.ndarray], np.ndarray, int],
    np.ndarray,
]


def _projected(
    v: np.ndarray,
    J: np.ndarray,
    y: np.ndarray,
    affine: bool,
    penalty: float,
    yc_full: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Residual of the best affine fit and its exact Jacobian (variable projection).

    With ``fc = f - mean(f)`` and ``yc = y - mean(y)``, the optimal slope is
    ``b1 = <fc, yc> / <fc, fc>`` and the residual ``r = yc - b1*fc``; its
    derivative is ``dr = -fc * db1 - b1 * dfc`` with
    ``db1 = (<dfc, yc> - 2*b1*<dfc, fc>) / <fc, fc>`` (Golub-Pereyra, exact).

    Rows where the prediction or its Jacobian is non-finite get a constant
    ``penalty`` residual and a zero Jacobian row, so the optimiser is pushed
    away from them rather than thrown an exception.  ``yc_full`` is ``y``
    centred over every row, precomputed once per fit for the common case in
    which every row is finite.  Returns ``(residual, jacobian, mse)`` with the
    MSE over the finite rows.  Callers hold ``np.errstate(all="ignore")``.
    """
    n, m = J.shape
    ok = np.isfinite(v)
    if m:
        # Row sums as a matrix-vector product: a strided `sum(axis=1)` over a
        # few columns costs several times more.
        ok &= np.isfinite(J @ np.ones(m))
    n_ok = int(np.count_nonzero(ok))
    if n_ok < 2:
        return np.full(n, penalty), np.zeros((n, m)), float("inf")
    full = n_ok == n
    if full:
        f, Jf, yo = v, J, y
    else:
        f, Jf, yo = v[ok], J[ok], y[ok]
    if not affine:
        res = yo - f
        jac_ok = -Jf
    else:
        yc = yc_full if full and yc_full is not None else yo - yo.sum() / n_ok
        # `sum()/n` rather than `mean()`: same value, a fraction of the
        # per-call overhead, and this runs once per optimiser step.
        fc = f - f.sum() / n_ok
        sff = float(fc @ fc)
        if sff < 1e-18:
            res = yc
            jac_ok = np.zeros_like(Jf)
        else:
            b1 = float(fc @ yc) / sff
            res = yc - b1 * fc
            # Column means of J are dropped from dFc's products: fc and yc
            # are centred, so <fc, J - mean(J)> == <fc, J>, likewise for yc.
            col_mean = (np.ones(n_ok) @ Jf) / n_ok
            db1 = (yc @ Jf - (2.0 * b1) * (fc @ Jf)) / sff
            jac_ok = fc[:, None] * (-db1) - b1 * (Jf - col_mean)
    mse = float(res @ res) / n_ok
    if full:
        return res, jac_ok, mse
    r = np.full(n, penalty)
    jac = np.zeros((n, m))
    r[ok] = res
    jac[ok] = jac_ok
    return r, jac, mse


def _projected_weighted(
    v: np.ndarray,
    J: np.ndarray,
    y: np.ndarray,
    affine: bool,
    penalty: float,
    sw: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, float]:
    """:func:`_projected` for weighted rows: residual ``sw * (y - b0 - b1*f)``.

    The affine fit is the weighted one (``sw**2`` are the weights), solved in
    closed form as before, with the Jacobian of the weighted projection.
    """
    n, m = J.shape
    ok = np.isfinite(v)
    if m:
        ok &= np.isfinite(J.sum(axis=1))
    n_ok = int(np.count_nonzero(ok))
    r = np.full(n, penalty)
    jac = np.zeros((n, m))
    if n_ok < 2:
        return r, jac, float("inf")
    f, Jf, yo, s = v[ok], J[ok], y[ok], sw[ok]
    w = s * s
    sw_sum = float(w.sum())
    if sw_sum <= 0:
        return r, jac, float("inf")
    if not affine:
        res = s * (yo - f)
        r[ok] = res
        jac[ok] = -Jf * s[:, None]
        return r, jac, float(res @ res) / n_ok
    fc = f - float(w @ f) / sw_sum
    yc = yo - float(w @ yo) / sw_sum
    sff = float(w @ (fc * fc))
    if sff < 1e-18:
        res = s * yc
        r[ok] = res
        return r, jac, float(res @ res) / n_ok
    b1 = float(w @ (fc * yc)) / sff
    res = s * (yc - b1 * fc)
    dFc = Jf - (w @ Jf) / sw_sum
    db1 = ((w * yc) @ dFc - (2.0 * b1) * ((w * fc) @ dFc)) / sff
    jac_ok = np.multiply.outer(fc, -db1) - b1 * dFc
    r[ok] = res
    jac[ok] = jac_ok * s[:, None]
    return r, jac, float(res @ res) / n_ok


def fit_theta(
    program: Program,
    arrays: Mapping[str, np.ndarray],
    y: np.ndarray,
    *,
    starts: Sequence[np.ndarray],
    max_nfev: int,
    affine: bool = True,
    early_exit_mse: float | None = None,
    early_exit_nfev: int = 6,
    optimizer: Optimizer | None = None,
    weights: np.ndarray | None = None,
    n_solve: int | None = None,
    tol: float = 1e-8,
    objective: str = "mse",
    constant_fit: str | None = None,
    active_rows: int | None = None,
    seed: int = 0,
    stats: FitStats | None = None,
    relative_objective=None,
) -> tuple[np.ndarray, float, bool]:
    """Fit ``theta`` by Levenberg-Marquardt on the variable-projected residual.

    ``arrays``/``y`` must be float64 and finite in ``y``.  Each start in
    ``starts`` is solved; the best result is kept.  When ``early_exit_mse`` is
    given, the first start is first solved with ``early_exit_nfev``
    evaluations and the fit stops there if its MSE is already worse -- the
    candidate cannot reach the elite, so the rest of the budget is not spent.

    With ``n_solve`` set, the starts are first *screened*: the loss is
    evaluated once at each, and the optimiser runs only from the ``n_solve``
    best.  That lets a few wide starts ride along almost for free -- they
    matter for constants whose optimum lies beyond the data's range, such as
    the shift in ``log(x + C)``: a start inside the range puts the
    singularity among the rows, and the optimiser cannot cross it.

    ``tol`` is the optimiser's ``ftol``/``xtol``.  A search reward needs far
    less precision than a reported constant, so the engine fits looser during
    the search and tight at exact scoring.  Every start after the first also
    gets a cheap ``early_exit_nfev`` phase and continues only if it is already
    beating the best result so far.

    Returns ``(theta, loss_on_these_rows, early_exited)``. The default loss
    is MSE. With objective="max_abs_relative" and affine=False, screening,
    start selection and early exit all use the raw all-row relative loss.
    Custom optimizers then receive signed relative residuals and Jacobians.
    ``relative_objective`` (a :class:`nsr_engine.relative.Objective`) selects
    the per-row denominators; ``None`` is the relative error.
    """
    if objective == "max_abs_relative":
        from nsr_engine.relative import fit_relative

        if affine or weights is not None or early_exit_mse is not None:
            raise ValueError("relative fits require affine=False, no weights or MSE threshold")
        return fit_relative(
            program, arrays, y, starts=starts, max_nfev=max_nfev,
            method=constant_fit or ("custom" if optimizer is not None else "relative_slp"),
            optimizer=optimizer, n_solve=n_solve, active_rows=active_rows, seed=seed, stats=stats,
            objective=relative_objective,
        )
    if objective != "mse" or constant_fit is not None:
        raise ValueError("unsupported constant fitting objective or solver")
    from scipy.optimize import least_squares

    n = int(y.size)
    m = program.n_params
    y_scale = float(np.std(y)) if n else 1.0
    penalty = 10.0 * max(y_scale, 1e-6) + 1.0

    cache: dict[str, Any] = {"x": None}
    yc_full = y - y.mean() if n and affine and weights is None else None
    sqrt_w = None
    if weights is not None:
        w = np.asarray(weights, dtype=np.float64)
        sqrt_w = np.sqrt(w / max(float(w.mean()), 1e-300))

    def both(theta: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
        if cache["x"] is not None and np.array_equal(cache["x"], theta):
            return cache["val"]
        res = program.evaluate_jac(arrays, theta, n)
        if res is None:
            out = (np.full(n, penalty), np.zeros((n, m)), float("inf"))
        else:
            if sqrt_w is None:
                out = _projected(res[0], res[1], y, affine, penalty, yc_full)
            else:
                out = _projected_weighted(res[0], res[1], y, affine, penalty, sqrt_w)
        cache["x"] = np.array(theta, copy=True)
        cache["val"] = out
        return out

    def fun(theta: np.ndarray) -> np.ndarray:
        return both(theta)[0]

    def jac(theta: np.ndarray) -> np.ndarray:
        return both(theta)[1]

    def solve(x0: np.ndarray, nfev: int) -> np.ndarray:
        if optimizer is not None:
            return np.asarray(optimizer(fun, jac, x0, nfev), dtype=np.float64)
        use_lm = n >= m
        try:
            sol = least_squares(
                fun, x0, jac=jac, method="lm" if use_lm else "trf",
                max_nfev=max(nfev, 1), ftol=tol, xtol=tol,
            )
            return np.asarray(sol.x, dtype=np.float64)
        except Exception:
            return x0

    with np.errstate(all="ignore"):
        starts = [np.asarray(st, dtype=np.float64) for st in starts]
        if n_solve is not None and len(starts) > n_solve:
            # Screen on values alone: no Jacobian is needed to rank starts.
            # Stable sort: ties keep the caller's order, so theta = 1 leads.
            losses = [_value_mse(program, arrays, y, st, affine, sqrt_w) for st in starts]
            order = sorted(range(len(starts)), key=lambda i: losses[i])
            starts = [starts[i] for i in order[:n_solve]]
        return _run_starts(both, solve, starts, max_nfev, early_exit_mse, early_exit_nfev)


def _value_mse(program, arrays, y, theta, affine, sqrt_w) -> float:
    """MSE of the best affine fit at ``theta``, from values only (no Jacobian)."""
    v = program.evaluate(arrays, theta, len(y))
    if v is None:
        return float("inf")
    ok = np.isfinite(v)
    count = np.count_nonzero(ok)
    if count < 2:
        return float("inf")
    if count == len(y):
        f, yo = v, y
    else:
        f, yo = v[ok], y[ok]
        if sqrt_w is not None:
            sqrt_w = sqrt_w[ok]
    w = None if sqrt_w is None else sqrt_w ** 2
    if w is None:
        if not affine:
            r = yo - f
            return float(r @ r) / f.size
        fc = f - f.sum() / f.size
        yc = yo - yo.sum() / yo.size
        sff = float(fc @ fc)
        b1 = float(fc @ yc) / sff if sff > 1e-18 else 0.0
        r = yc - b1 * fc
        return float(r @ r) / f.size
    sw = float(w.sum())
    if sw <= 0:
        return float("inf")
    if not affine:
        r = yo - f
        return float(w @ (r * r)) / sw
    fc = f - float(w @ f) / sw
    yc = yo - float(w @ yo) / sw
    sff = float(w @ (fc * fc))
    b1 = float(w @ (fc * yc)) / sff if sff > 1e-18 else 0.0
    r = yc - b1 * fc
    return float(w @ (r * r)) / sw


def _run_starts(both, solve, starts, max_nfev, early_exit_mse, early_exit_nfev):
    best_theta = np.asarray(starts[0], dtype=np.float64)
    best_mse = both(best_theta)[2]
    early = False
    staged = max_nfev > early_exit_nfev > 0
    for i, start in enumerate(starts):
        x0 = np.asarray(start, dtype=np.float64)
        if staged and (i > 0 or early_exit_mse is not None):
            x = solve(x0, early_exit_nfev)
            mse = both(x)[2]
            if i == 0:
                if mse < best_mse:
                    best_theta, best_mse = x, mse
                if not mse <= early_exit_mse:
                    early = True
                    break
            elif not mse < best_mse:
                # A later start that is not yet ahead after the cheap phase
                # rarely overtakes a converged one: stop it here.
                continue
            x = solve(x, max_nfev - early_exit_nfev)
        else:
            x = solve(x0, max_nfev)
        mse = both(x)[2]
        if np.all(np.isfinite(x)) and mse < best_mse:
            best_theta, best_mse = x, mse
    return best_theta, best_mse, early


def default_starts(m: int, n_random: int, rng: np.random.Generator) -> list[np.ndarray]:
    """``theta = 1``, ``theta = -1`` and ``n_random`` draws from N(0, 1)."""
    starts = [np.ones(m), -np.ones(m)]
    for _ in range(n_random):
        starts.append(rng.standard_normal(m))
    return starts
