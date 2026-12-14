"""Structural templates: search inside a user-stated skeleton (new in 0.10.0).

A template is a sympy expression with *holes* ``G1, G2, ...`` and free
constants ``C``, e.g.::

    log(1 - x1) + G1(x1, x2) + log(1 - x3*G2(x1, x2, x3))

It states the structure a user already knows (a limit, a symmetry, a linear
dependence on one input) and leaves the unknown parts to the search.

How the engine searches it
--------------------------
The policy samples **one sequence that is K complete prefix trees back to
back**, one per hole, in hole order.  No separator token is needed: sampling
starts with ``K`` open slots instead of one, and the arity rule that makes a
single sequence a single complete tree makes this one exactly ``K`` trees.
Tree ``k`` may only use the variables listed in ``Gk(...)``; a hole written
without arguments (``G1`` or ``G1()``) may use every feature.

Every ``C`` occurrence in the template is its own free constant; they are
fitted jointly with the holes' own ``C`` tokens (see :mod:`nsr_engine.freeconst`),
and the reward is computed on the full template.  The engine's affine wrapper
``b0 + b1*template`` still applies when ``affine_reward=True``; pass
``affine_reward=False`` when the template must be taken literally.

Holes see the engine's scaled features (as every searched expression does);
the template itself is written, and evaluated, in raw feature terms.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from nsr_engine.freeconst import (
    FREE_CONST_TOKEN,
    PARAM_UNARY_OPS,
    POW_TOKEN,
    Program,
    compile_prefix,
)

__all__ = ["Template", "parse_template", "RAW_PREFIX"]

# Raw (unscaled) copies of the feature columns ride along in the arrays dict
# under this prefix, so a template written in raw terms can be evaluated next
# to holes that see scaled features.  No token can collide with it.
RAW_PREFIX = "__raw__:"

_HOLE_RE = re.compile(r"\bG(\d+)\b")
_CONST_RE = re.compile(r"\bC\b")


@dataclass
class Template:
    source: str
    expr: Any                          # sympy, holes as symbols __G{k}, consts as __T{i}
    hole_syms: list[Any]
    hole_vars: list[tuple[str, ...] | None]   # None = unrestricted
    const_syms: list[Any]
    feature_syms: list[Any]
    fn: Callable[..., Any]
    d_holes: list[Callable[..., Any]]
    d_consts: list[Callable[..., Any]]
    n_nodes: int

    @property
    def n_holes(self) -> int:
        return len(self.hole_syms)

    @property
    def n_consts(self) -> int:
        return len(self.const_syms)

    def _feature_values(self, arrays: Mapping[str, np.ndarray]) -> list[np.ndarray]:
        out = []
        for s in self.feature_syms:
            name = str(s)
            arr = arrays.get(RAW_PREFIX + name)
            if arr is None:
                arr = arrays[name]
            out.append(np.asarray(arr, dtype=np.float64))
        return out

    def call(self, fn, holes, arrays, theta_t, n) -> np.ndarray:
        with np.errstate(all="ignore"):
            v = fn(*holes, *self._feature_values(arrays), *theta_t)
        v = np.asarray(v, dtype=np.float64)
        if v.ndim == 0:
            v = np.full(n, float(v))
        return v


def parse_template(source: str, features: Sequence[str]) -> Template:
    """Parse a template string against the dataset's ``features``."""
    import sympy as sp

    numbered = _CONST_RE.sub(lambda m, c=iter(range(10_000)): f"__T{next(c)}", source)
    hole_ids = sorted({int(m.group(1)) for m in _HOLE_RE.finditer(numbered)})
    if not hole_ids:
        raise ValueError(f"template has no hole G1, G2, ...: {source!r}")
    if hole_ids != list(range(1, len(hole_ids) + 1)):
        raise ValueError(f"template holes must be numbered G1..Gk without gaps (got {hole_ids})")
    feat_set = set(features)
    local: dict[str, Any] = {f: sp.Symbol(f) for f in features}
    funcs = {f"G{k}": sp.Function(f"G{k}") for k in hole_ids}
    local.update(funcs)
    try:
        expr = sp.sympify(numbered, locals=local)
    except Exception as exc:
        raise ValueError(f"could not parse template {source!r}: {exc}") from exc

    hole_syms = [sp.Symbol(f"__G{k}") for k in hole_ids]
    hole_vars: list[tuple[str, ...] | None] = [None] * len(hole_ids)
    seen_args: dict[int, tuple[str, ...]] = {}
    repl: dict[Any, Any] = {}
    for app in expr.atoms(sp.core.function.AppliedUndef):
        name = app.func.__name__
        m = re.fullmatch(r"G(\d+)", name)
        if m is None:
            raise ValueError(f"unknown function {name!r} in template")
        k = int(m.group(1))
        args = []
        for a in app.args:
            if not isinstance(a, sp.Symbol) or str(a) not in feat_set:
                raise ValueError(
                    f"hole {name} arguments must be feature names, got {a!r}"
                )
            args.append(str(a))
        if k in seen_args and seen_args[k] != tuple(args):
            raise ValueError(f"hole {name} is used with different arguments")
        seen_args[k] = tuple(args)
        hole_vars[k - 1] = tuple(args) if args else None
        repl[app] = hole_syms[k - 1]
    # A bare symbol `G1` (no parentheses) is an unrestricted hole too.
    for k in hole_ids:
        bare = sp.Symbol(f"G{k}")
        if bare in expr.free_symbols:
            repl[bare] = hole_syms[k - 1]
    expr = expr.xreplace(repl)

    const_syms = sorted(
        (s for s in expr.free_symbols if str(s).startswith("__T")),
        key=lambda s: int(str(s)[3:]),
    )
    present_holes = {s for s in expr.free_symbols if str(s).startswith("__G")}
    if len(present_holes) != len(hole_syms):
        raise ValueError("every hole G1..Gk must appear in the template")
    feature_syms = sorted(
        (s for s in expr.free_symbols if str(s) in feat_set), key=lambda s: str(s)
    )
    unknown = [
        str(s) for s in expr.free_symbols
        if s not in present_holes and s not in const_syms and str(s) not in feat_set
    ]
    if unknown:
        raise ValueError(f"template uses unknown symbols: {unknown}")

    args = hole_syms + feature_syms + const_syms
    fn = sp.lambdify(args, expr, modules="numpy")
    d_holes = [sp.lambdify(args, sp.diff(expr, h), modules="numpy") for h in hole_syms]
    d_consts = [sp.lambdify(args, sp.diff(expr, c), modules="numpy") for c in const_syms]
    n_nodes = sum(1 for _ in sp.preorder_traversal(expr)) - len(hole_syms)
    return Template(
        source=source, expr=expr, hole_syms=hole_syms, hole_vars=hole_vars,
        const_syms=const_syms, feature_syms=feature_syms, fn=fn,
        d_holes=d_holes, d_consts=d_consts, n_nodes=max(n_nodes, 0),
    )


def split_trees(tokens: Sequence[str], k: int, unary: set[str]) -> list[tuple[str, ...]] | None:
    """Split ``k`` back-to-back prefix trees.  ``None`` if malformed."""
    binary = {"+", "-", "*", "/", POW_TOKEN}
    out: list[tuple[str, ...]] = []
    start = 0
    need = 1
    for i, tok in enumerate(tokens):
        if tok in binary:
            need += 1
        elif tok in unary or tok in PARAM_UNARY_OPS:
            pass
        else:
            need -= 1
        if need == 0:
            out.append(tuple(tokens[start:i + 1]))
            start = i + 1
            need = 1
    if start != len(tokens) or len(out) != k:
        return None
    return out


@dataclass
class TemplateProgram:
    """The :class:`~nsr_engine.freeconst.Program` interface for a filled template.

    ``theta`` is the holes' parameters in hole order, then the template's own
    ``C`` constants.
    """

    template: Template
    holes: list[Program]
    tokens: tuple[str, ...]

    @property
    def n_params(self) -> int:
        return sum(h.n_params for h in self.holes) + self.template.n_consts

    def _split_theta(self, theta: np.ndarray) -> tuple[list[np.ndarray], np.ndarray]:
        parts = []
        off = 0
        for h in self.holes:
            parts.append(theta[off:off + h.n_params])
            off += h.n_params
        return parts, theta[off:]

    def evaluate(self, arrays, theta=None, n_rows=None) -> np.ndarray | None:
        if n_rows is None:
            n_rows = len(next(iter(arrays.values())))
        th = np.ones(self.n_params) if theta is None else np.asarray(theta, dtype=np.float64)
        parts, tt = self._split_theta(th)
        vals = []
        for h, p in zip(self.holes, parts):
            v = h.evaluate(arrays, p, n_rows)
            if v is None:
                return None
            vals.append(np.asarray(v, dtype=np.float64))
        out = self.template.call(self.template.fn, vals, arrays, tt, n_rows)
        out = np.where(np.isfinite(out), out, np.nan)
        if not np.isfinite(out).any():
            return None
        return out

    def evaluate_jac(self, arrays, theta, n_rows):
        th = np.asarray(theta, dtype=np.float64)
        parts, tt = self._split_theta(th)
        vals, jacs = [], []
        for h, p in zip(self.holes, parts):
            res = h.evaluate_jac(arrays, p, n_rows)
            if res is None:
                return None
            vals.append(res[0])
            jacs.append(res[1])
        t = self.template
        v = t.call(t.fn, vals, arrays, tt, n_rows)
        J = np.zeros((n_rows, self.n_params))
        off = 0
        for k, (h, Jh) in enumerate(zip(self.holes, jacs)):
            if h.n_params:
                dk = t.call(t.d_holes[k], vals, arrays, tt, n_rows)
                J[:, off:off + h.n_params] = dk[:, None] * Jh
            off += h.n_params
        for i in range(t.n_consts):
            J[:, off + i] = t.call(t.d_consts[i], vals, arrays, tt, n_rows)
        return v, J

    def to_sympy(self, theta, leaf, sp) -> Any:
        th = np.ones(self.n_params) if theta is None else np.asarray(theta, dtype=np.float64)
        parts, tt = self._split_theta(th)
        sub: dict[Any, Any] = {}
        for sym, h, p in zip(self.template.hole_syms, self.holes, parts):
            sub[sym] = h.to_sympy(p, leaf, sp)
        for sym, val in zip(self.template.const_syms, tt):
            sub[sym] = sp.Float(float(val))
        return self.template.expr.xreplace(sub)


def compile_template(
    template: Template,
    tokens: Sequence[str],
    *,
    unary: set[str],
    features: Sequence[str],
    pow_domain: str,
    compile_fn: Callable[..., Any] | None = None,
) -> TemplateProgram | None:
    trees = split_trees(tokens, template.n_holes, unary)
    if trees is None:
        return None
    holes = []
    for tree in trees:
        prog = (
            compile_fn(tree)
            if compile_fn is not None
            else compile_prefix(tree, features=features, pow_domain=pow_domain)
        )
        if prog is None:
            return None
        holes.append(prog)
    return TemplateProgram(template=template, holes=holes, tokens=tuple(tokens))


def hole_count(tokens: Sequence[str]) -> int:
    return sum(1 for t in tokens if t == FREE_CONST_TOKEN)
