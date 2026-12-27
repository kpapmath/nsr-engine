"""Checks of the returned formulas, after the search (0.13.4 Stage 4b).

``NeuralDiscoveryConfig.front``: a leave-edge-out score per front point
(``edge_check``), used at most to break ties, and rounding-robust final
constants (``round_digits``). Both run on the training rows only, after the
final polish; nothing here feeds back into sampling, fitting or rewards.
"""

from __future__ import annotations

import copy
import math

import numpy as np

from nsr_engine.timers import section


# -- edges -------------------------------------------------------------------------------------

def edge_masks(raw_arrays: dict, fraction: float, n_params: int = 0, levels: int = 0) -> list:
    """Held-out row masks: per input and end, the outermost whole levels with >= ``fraction`` of rows.

    0.13.5: with ``levels > 0``, the ``levels`` outermost distinct levels
    instead (inputs with fewer than ``2 * levels + 1`` levels are skipped).
    A mask is skipped when it would hold out half the rows or more, or leave
    too few rows to refit ``n_params`` constants.
    """
    out = []
    for name, values in raw_arrays.items():
        n = len(values)
        distinct, counts = np.unique(values, return_counts=True)
        if len(distinct) < max(3, 2 * levels + 1):
            continue
        for side in ("low", "high"):
            order = list(range(len(distinct)) if side == "low" else range(len(distinct) - 1, -1, -1))
            if levels:
                k = order[levels - 1]
            else:
                held = 0
                for k in order:
                    held += counts[k]
                    if held >= fraction * n:
                        break
            cut = distinct[k]
            mask = values <= cut if side == "low" else values >= cut
            if mask.sum() >= n / 2 or n - mask.sum() < n_params + 2:
                continue
            out.append((name, side, mask))
    return out


def edge_score(ctx, program, theta, masks, iterations: int) -> tuple[float, dict]:
    """Largest held-out error over ``masks``, refitting the constants on the other rows each time."""
    from nsr_engine.freeconst import FitStats
    from nsr_engine.progressive import FitState, Problem, advance

    engine = ctx.engine
    theta = np.asarray(theta, dtype=np.float64)
    per = {}
    for name, side, mask in masks:
        keep = ~mask
        th = theta
        if program.n_params and iterations:
            fit = Problem(program, {k: v[keep] for k, v in ctx.arrays.items()}, ctx.y[keep], stats=FitStats(),
                          active_rows=engine.const_fit_rows, seed=engine.random_state, objective=ctx.objective)
            start = fit.loss(theta)
            if math.isfinite(start):
                th = advance(fit, FitState(theta.copy(), start, origin="edge"), iterations).theta
        held = Problem(program, {k: v[mask] for k, v in ctx.arrays.items()}, ctx.y[mask], stats=FitStats(),
                       objective=ctx.objective)
        per[f"{name}:{side}"] = float(held.loss(th))
    return (max(per.values()) if per else math.nan), per


def check_edges(ctx, points, cache, cfg) -> dict:
    """Attach ``provenance["edge"]`` to every point; return the run summary."""
    with section("edge_check"):
        masks = None
        scored = 0
        for point in points:
            entry = cache.get(tuple(point.provenance["prefix"]))
            if entry is None or entry.program is None:
                continue
            if masks is None:
                masks = edge_masks(ctx.raw_arrays, cfg.edge_fraction, levels=getattr(cfg, "edge_levels", 0))
            usable = [m for m in masks if len(m[2]) - m[2].sum() >= entry.program.n_params + 2]
            score, per = edge_score(ctx, entry.program, point.theta or (), usable, cfg.edge_iterations)
            point.provenance = dict(point.provenance, edge=dict(
                score=score, by_edge=per, fraction=cfg.edge_fraction, iterations=cfg.edge_iterations,
                **({"levels": cfg.edge_levels} if getattr(cfg, "edge_levels", 0) else {}),
                **({"tiebreak_tolerance": cfg.edge_tolerance} if cfg.edge_tiebreak else {})))
            scored += 1
        return dict(points=scored, edges=0 if masks is None else len(masks),
                    held_rows={f"{a}:{b}": int(m.sum()) for a, b, m in (masks or [])},
                    table=edge_table(points))


def edge_table(points) -> list:
    """0.13.5: per front point (by size), its error, the best error at <= its size, and its edge score.

    A caller can pick a point by a documented rule from this table alone, for
    example ``ParetoFront.best(cap, criterion="error_then_edge", edge_tolerance=0.05)``.
    """
    rows = sorted(points, key=lambda p: (p.complexity, p.score))
    out, best = [], math.inf
    for p in rows:
        best = min(best, float(p.score))
        edge = ((p.provenance or {}).get("edge") or {}).get("score")
        out.append(dict(nodes=int(p.complexity), error=float(p.score), best_error_at_size=best,
                        edge_score=None if edge is None else float(edge), equation=p.equation))
    return out


# -- rounding ----------------------------------------------------------------------------------

def round_significant(value: float, digits: int) -> float:
    if value == 0 or not math.isfinite(value):
        return value
    return float(f"{value:.{digits}g}")


def round_constants(expr, digits: int):
    """``expr`` with every floating-point number rounded to ``digits`` significant digits."""
    import sympy as sp

    # Full (15-digit) precision: a Float made with `digits` of precision
    # would hold a nearby binary value (0.397 at 3 digits is 0.39697...).
    floats = {f: sp.Float(round_significant(float(f), digits), 15) for f in expr.atoms(sp.Float)}
    return expr.xreplace(floats)


def expression_error(ctx, expr) -> float:
    """The search objective's error of a SymPy expression in raw columns on all training rows."""
    from nsr_engine._expr import eval_sympy_on
    from nsr_engine.relative import signed_relative

    values = eval_sympy_on(expr, ctx.X_raw)
    if values is None:
        return math.inf
    errors = signed_relative(np.asarray(values, dtype=np.float64), ctx.y_raw, ctx.objective_raw)
    return float(np.max(np.abs(errors))) if np.isfinite(errors).all() else math.inf


def _refit_path(ctx, entry, theta, digits, iterations):
    """Round, re-solve the affine constants exactly, refit briefly, round again; the exported expr."""
    from nsr_engine.guided import _ERRORS, _solve_outer
    from nsr_engine.progressive import FitState, advance

    program = entry.program
    start = np.array([round_significant(float(t), digits) for t in theta])
    solved = _solve_outer(ctx, entry.key, program, start)
    if solved is not None:
        start = solved
    problem = ctx.problem(program, full=True)
    loss = problem.loss(start)
    if math.isfinite(loss) and iterations:
        start = advance(problem, FitState(start, loss, origin="round"), iterations).theta
    final = tuple(round_significant(float(t), digits) for t in start)
    try:
        expr = ctx.export(program, final)[0]
    except _ERRORS:
        return None
    return round_constants(expr, digits)


class _Pinned:
    """A fitting problem with some constants held at given values (0.13.5 rounding).

    Duck-types the parts of :class:`progressive.Problem` that ``advance``
    uses; the free constants are the ones not in ``pinned``.
    """

    def __init__(self, problem, pinned: dict, theta):
        self.base, self.pinned = problem, dict(pinned)
        self.full = np.asarray(theta, dtype=np.float64).copy()
        for k, v in self.pinned.items():
            self.full[k] = v
        self.free = [j for j in range(len(self.full)) if j not in self.pinned]
        self.m = len(self.free)
        self.direct = False
        self.initial, self.stats = problem.initial, problem.stats
        self.range_checks = problem.range_checks

    def expand(self, z):
        out = self.full.copy()
        out[self.free] = z
        return out

    def loss(self, z):
        return self.base.loss(self.expand(z))

    def refused(self, z):
        return self.base.refused(self.expand(z))

    def linearize(self, z):
        residual, jac = self.base.linearize(self.expand(z))
        return residual, jac[:, self.free]


def _sequential_path(ctx, entry, theta, digits, iterations):
    """0.13.5: round one constant at a time (largest magnitude first); after each,
    refit every constant not yet rounded from the current values. The exported expr."""
    from nsr_engine.guided import _ERRORS
    from nsr_engine.progressive import FitState, advance

    program = entry.program
    current = np.asarray(theta, dtype=np.float64).copy()
    order = sorted(range(len(current)), key=lambda k: (-abs(current[k]), k))
    problem = ctx.problem(program, full=True)
    pinned: dict = {}
    for k in order:
        pinned[k] = round_significant(float(current[k]), digits)
        sub = _Pinned(problem, pinned, current)
        current = sub.full.copy()
        if not sub.m or not iterations:
            continue
        z = current[sub.free]
        loss = sub.loss(z)
        if not math.isfinite(loss):
            continue
        z = advance(sub, FitState(z.copy(), loss, origin="round"), iterations).theta
        current = sub.expand(np.asarray(z, dtype=np.float64))
    final = tuple(round_significant(float(t), digits) for t in current)
    try:
        expr = ctx.export(program, final)[0]
    except _ERRORS:
        return None
    return round_constants(expr, digits)


def round_points(ctx, points, cache, cfg) -> tuple[list, dict]:
    """Rounded copies of ``points`` (or the originals, flagged); the run summary."""
    from nsr_engine.discovery import node_count

    digits = cfg.round_digits
    out, replaced, flagged = [], 0, 0
    with section("round_digits"):
        for point in points:
            entry = cache.get(tuple(point.provenance["prefix"]))
            before = float(point.score)
            candidates = []
            plain = round_constants(point.sympy_expr, digits)
            candidates.append(("plain", plain, expression_error(ctx, plain)))
            if entry is not None and entry.program is not None and entry.program.n_params and point.theta:
                refit = _refit_path(ctx, entry, point.theta, digits, cfg.round_iterations)
                if refit is not None:
                    candidates.append(("refit", refit, expression_error(ctx, refit)))
                if getattr(cfg, "round_method", "affine") == "sequential":
                    seq = _sequential_path(ctx, entry, point.theta, digits, cfg.round_iterations)
                    if seq is not None:
                        candidates.append(("sequential", seq, expression_error(ctx, seq)))
            method, expr, after = min(candidates, key=lambda c: (c[2], c[0]))
            ok = after <= before * (1 + cfg.round_tolerance) + 1e-15
            info = dict(digits=digits, error_before=before, error_after=after, method=method,
                        tolerance=cfg.round_tolerance, flagged=not ok)
            new = copy.copy(point)
            if ok:
                try:
                    size = node_count(expr, ctx.engine.max_nodes)
                except ValueError:
                    ok = False
                    info.update(flagged=True, reason="node_cap")
                else:
                    new.equation, new.sympy_expr, new.complexity, new.mse = str(expr), expr, size, after
                    info["equation_unrounded"] = point.equation
                    replaced += 1
            flagged += not ok
            new.provenance = dict(point.provenance, rounding=info)
            out.append(new)
    return out, dict(digits=digits, points=len(points), rounded=replaced, flagged=flagged)
