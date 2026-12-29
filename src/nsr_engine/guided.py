"""Guided neural discovery: stages 2-6 of ``NeuralDiscoveryConfig``.

The neural policy is the only source of structures. Solvers fit constants.
Every stage is switched independently; with all of them off this module is
not used and :func:`nsr_engine.discovery.discover` runs the 0.11.0 path.

Rewards are computed once per sample, from the loss known when the sample's
batch is scored (after that batch's own within-batch promotion). Later
promotions never rewrite rewards that were already used.
"""

from __future__ import annotations

import math
import time
from collections import Counter, deque
from dataclasses import dataclass, field

import numpy as np
import torch

from nsr_engine._expr import eval_sympy_on, require_sympy
from nsr_engine._guided_policy import (Environment, GuidedPolicy, SeparationEnv, log_root_length, merge,
                                       subset)
from nsr_engine._structure import data_fingerprint, fingerprint, power_of_two, profile, robust_scale
from nsr_engine.discovery import _archive, check_literals, node_count
from nsr_engine.domain import INVALID, analyze
from nsr_engine.engine import _time_budget
from nsr_engine import node_cost
from nsr_engine.export_guard import budget, counted_timeout, log_attempt
from nsr_engine.freeconst import fit_theta
from nsr_engine.pareto import ParetoFront, ParetoPoint
from nsr_engine.progressive import FitState, Problem, advance, safe_starts, scaled_starts, screen
from nsr_engine.relative import objective_of, signed_relative
from nsr_engine import timers
from nsr_engine.timers import section

_ERRORS = (ValueError, ArithmeticError, TimeoutError, RecursionError, TypeError)
# Export guard refusals (0.13.3), and the 0.13.4 accounting of time spent on them.
_REFUSAL_REASONS = frozenset(("serialization_range", "constant_subtree_nonfinite", "serialization_length",
                              "timeout", "emergency_timeout", "TimeoutError"))


def _refused_time(ctx, stage: str, reason, seconds: float) -> None:
    """Seconds spent on a candidate (or promotion) that the export guard refused."""
    if reason in _REFUSAL_REASONS:
        ctx.refused[stage] = ctx.refused.get(stage, 0.0) + seconds
        ctx.refused[f"{stage}_count"] = ctx.refused.get(f"{stage}_count", 0) + 1
_WORK_KEYS = ("iterations", "residual_evaluations", "jacobian_evaluations", "lp_calls",
              "evaluations", "ls_calls", "solver_failures", "invalid_starts",
              "decomposition_evaluations", "deadline_exits", "separation_evaluations")


@dataclass
class Entry:
    key: tuple
    fingerprint: str
    attempt: int
    program: object = None
    state: FitState | None = None
    point: ParetoPoint | None = None
    reason: str | None = None
    stage: int = -1
    report: dict = field(default_factory=dict)
    sampled: dict | None = None      # separation decisions behind this structure
    level: int | None = None         # 0.13.4 size targets: budget level of its first sample


class Context:
    """Everything one guided fit shares: data, scales, counters, recorder."""

    def __init__(self, engine, config, X_raw, matrix, y, features):
        self.engine, self.config = engine, config
        self.arity = _arity_map(engine)
        if config.separation.enabled:
            # Fixed nodes of LOG and SEPARATE, which need not be in the grammar.
            for op, k in (("+", 2), ("*", 2), ("exp", 1), ("neg", 1)):
                self.arity.setdefault(op, k)
        self.separation: SeparationEnv | None = None
        self.X_raw, self.y_raw = X_raw, y
        self.features = features
        self.raw_arrays = dict(zip(features, matrix.T))
        self.x_scale = {k: 1.0 for k in features}
        self.y_scale = 1.0
        if config.domain.enabled and config.domain.normalize:
            self.x_scale = {k: power_of_two(robust_scale(v)) for k, v in self.raw_arrays.items()}
            # |y| for signed targets; identical to median(y) when y > 0.
            self.y_scale = power_of_two(float(np.median(np.abs(y))))
        self.arrays = {k: v / self.x_scale[k] for k, v in self.raw_arrays.items()}
        self.y = y / self.y_scale
        # The objective in raw units (export) and in the scaled units of the
        # fits; power-of-two scaling keeps the two exactly consistent.
        self.objective_raw = objective_of(engine)
        self.objective = self.objective_raw.rescaled(self.y_scale)
        # +1: all targets positive, -1: all negative, 0: mixed signs or zeros.
        self.sign = 1 if (y > 0).all() else (-1 if (y < 0).all() else 0)
        self.n = len(y)
        self.stats = engine.const_fit_stats_
        self.data_fp = data_fingerprint(matrix, y)
        self.rejections = {stage: Counter() for stage in ("generation", "prefit", "fit",
                                                          "export", "promotion")}
        self.recovered_starts = 0
        self.start_families = {k: Counter() for k in ("total", "invalid", "winner", "no_finite_start")}
        self.started = time.perf_counter()
        p = config.progressive
        self.deadline = (self.started + p.max_wall_seconds
                         if p.enabled and p.max_wall_seconds is not None else None)
        # 0.13.1: the search stops early enough to leave ``polish_reserve`` of
        # the wall and work limits to the final promotions.
        self.searching = False
        self.reserve = p.polish_reserve if p.enabled else 0.0
        self.recorder = None
        self.refused = {}   # 0.13.4: seconds and counts of refused candidates, by stage
        # 0.13.4 (throughput.fit_rows): the rows of search-time fits.
        self.fit_subset = None
        t = config.throughput
        if t.enabled and t.fit_rows is not None and t.fit_rows < self.n:
            rng = np.random.default_rng([engine.random_state, 1304])
            self.fit_subset = np.unique(np.r_[np.argmin(self.y), np.argmax(self.y),
                                              rng.choice(self.n, t.fit_rows, replace=False)])
            self.fit_arrays = {k: v[self.fit_subset] for k, v in self.arrays.items()}
            self.fit_y = self.y[self.fit_subset]

    def problem(self, program, full: bool = False) -> Problem:
        """The fitting problem of ``program``: on the search rows, or on all rows."""
        arrays, y = self.arrays, self.y
        if self.fit_subset is not None and not full:
            arrays, y = self.fit_arrays, self.fit_y
        return self.guard(Problem(program, arrays, y, stats=self.stats,
                                  active_rows=self.engine.const_fit_rows,
                                  seed=self.engine.random_state, objective=self.objective))

    def guard(self, problem: Problem) -> Problem:
        """Switch on the 0.13.4 ``exportable`` checks of a fitting problem."""
        x = self.config.exportable
        if x.enabled:
            problem.range_checks = x.range_checks
            problem.max_invalid_starts = x.max_invalid_starts
            problem.dead_starts = x.dead_starts           # 0.13.6
            problem.constant_range = x.constant_range     # 0.13.6
        if self.config.throughput.enabled and problem.fixed is None:
            problem.fixed = {}
        return problem

    def __getstate__(self):
        # 0.13.4: worker pools are processes, not state (rebuilt on resume).
        state = dict(self.__dict__)
        state.pop("pool", None)
        state.pop("export_cache", None)   # 0.13.5: rebuilt after a resume
        return state

    def separation_work(self) -> float:
        """Separation numerics in row-evaluation units: ALS cells and child points / rows."""
        if self.separation is None:
            return 0
        c = self.separation.counter
        return (c.get("als_cells", 0) + c.get("child_points", 0)) / self.n

    def work(self) -> int:
        extra = self.stats.extra
        work = (extra.get("residual_evaluations", 0) + extra.get("jacobian_evaluations", 0)
                + extra.get("decomposition_evaluations", 0))
        if self.separation is not None:
            extra["separation_evaluations"] = int(round(self.separation_work()))
            work += extra["separation_evaluations"]
        return work

    @property
    def work_mode(self) -> bool:
        """0.13.4 ``budget_mode="work"``: no wall clock decides anything inside a batch."""
        return self.config.run.budget_mode == "work"

    @property
    def bounded_polish(self) -> bool:
        """0.13.5 Stage 3: a wall-bounded polish under ``budget_mode="work"``."""
        p = self.config.progressive
        return (self.work_mode and self.config.run.bounded_polish and self.deadline is not None
                and p.max_solver_evaluations is None)

    @property
    def fit_deadline(self):
        """The wall deadline of constant fits (none under ``budget_mode="work"``).

        0.13.5: with ``bounded_polish``, the polish's fits stop at the wall limit.
        """
        if self.work_mode:
            return self.deadline if self.bounded_polish and not self.searching else None
        return self.deadline

    def wall_exceeded(self) -> bool:
        """The outer wall-clock safety stop of ``budget_mode="work"`` (checked per batch).

        0.13.5: with ``bounded_polish``, sampling stops at ``1 - polish_reserve``
        of the wall limit, leaving the rest to the polish.
        """
        if self.deadline is None:
            return False
        limit = self.deadline
        if self.bounded_polish and self.searching:
            limit = self.started + (1.0 - self.reserve) * self.config.progressive.max_wall_seconds
        return time.perf_counter() > limit

    def out_of_budget(self) -> bool:
        p = self.config.progressive
        if self.bounded_polish and not self.searching and time.perf_counter() > self.deadline:
            return True
        share = 1.0 - self.reserve if self.searching else 1.0
        if self.deadline is not None and not self.work_mode:
            limit = self.deadline if share == 1.0 else self.started + share * p.max_wall_seconds
            if time.perf_counter() > limit:
                return True
        return (p.enabled and p.max_solver_evaluations is not None
                and self.work() >= share * p.max_solver_evaluations)

    def record(self, entry: Entry, stage: str, elapsed: float, before: dict, starts=None):
        if self.recorder is None:
            return
        after = self.stats.extra
        self.recorder.record(
            prefix=entry.key, fingerprint=entry.fingerprint, attempt=entry.attempt, stage=stage,
            n_params=getattr(entry.program, "n_params", None),
            starts=None if starts is None else [list(map(float, s)) for s in starts],
            theta=None if entry.state is None else list(map(float, entry.state.theta)),
            loss=None if entry.state is None else entry.state.loss,
            iterations=None if entry.state is None else entry.state.iterations,
            nodes=None if entry.point is None else entry.point.complexity,
            exported_loss=None if entry.point is None else entry.point.score,
            failure=entry.reason, solver_work={k: after.get(k, 0) - before.get(k, 0)
                                               for k in _WORK_KEYS},
            seconds=elapsed, policy_seed=self.engine.random_state,
            origin=None if entry.state is None else entry.state.origin,
        )

    # -- export ----------------------------------------------------------------
    def export(self, program, theta) -> tuple:
        sp = require_sympy()
        pred = program.evaluate(self.arrays, theta, self.n)
        if pred is None:
            raise ValueError("invalid_domain")
        pred = np.broadcast_to(pred, (self.n,)) * self.y_scale
        residual = signed_relative(pred, self.y_raw, self.objective_raw)

        def leaf(name):
            symbol = sp.Symbol(name)
            scale = self.x_scale.get(name, 1.0)
            return symbol if scale == 1.0 else symbol * sp.nsimplify(1 / scale)

        log_attempt("guided", getattr(program, "tokens", ()))
        started = time.perf_counter()
        try:
            with section("export"):
                return self._export(sp, program, theta, pred, residual, leaf)
        finally:
            node_cost.TIMES["export"] += time.perf_counter() - started

    def _export(self, sp, program, theta, pred, residual, leaf):
        with counted_timeout(), budget(2.0):
            expr = program.to_sympy(theta, leaf, sp, exact=True)
            if self.y_scale != 1.0:
                expr = sp.nsimplify(self.y_scale) * expr
            text = str(expr)
            check_literals(text)
            restored = sp.sympify(text)
            self.last_recipe = _ExprRecipe(text, tuple(zip(self.features, self.X_raw.columns)))
            if str(restored) != text:
                if not (self.config.domain.enabled and self.config.domain.stable_export):
                    raise ValueError("unstable_serialization")
                # 0.13.1: SymPy rewrites some printed forms when it parses them
                # (numbers distributed over sums, re()/im() of real symbols,
                # 1/sqrt(...)). Iterate to the printed fixed point; the value
                # parity below is checked on the expression that is returned.
                restored = _settle(sp, restored, text)
                self.stats.extra["export_resettled"] = self.stats.extra.get("export_resettled", 0) + 1
            mapping = {sp.Symbol(k): sp.Symbol(v) for k, v in zip(self.features, self.X_raw.columns)}
            restored = restored.xreplace(mapping)
            try:
                size = node_count(restored, self.engine.max_nodes)
            except ValueError:
                # Report the full exported size of a structure over the cap.
                self.exported_nodes = sum(1 for _ in sp.preorder_traversal(restored))
                raise
            self.exported_nodes = size
            exported = eval_sympy_on(restored, self.X_raw)
            if exported is None:
                raise ValueError("export_domain")
            errors = signed_relative(exported, self.y_raw, self.objective_raw)
            if (not np.allclose(pred, exported, rtol=1e-10, atol=0)
                    or not np.allclose(residual, errors, rtol=1e-10, atol=1e-12)):
                raise ValueError("serialization_parity")
            return restored, size, float(np.max(np.abs(errors))), int(np.argmax(np.abs(errors)))

    def _cached_export(self, entry: Entry, theta: tuple):
        """0.13.5 (``throughput.export_cache``): export results by structure and constants.

        Export is a pure function of the tokens and the constants (under
        ``budget_mode="work"`` it has no wall-clock budget), so a structure
        whose constants did not change is never exported again: the printed
        text, recipe, node count and error, or the refusal, are reused.
        Bounded (``throughput.export_cache_size`` entries, oldest out first).
        """
        cache = getattr(self, "export_cache", None)
        if cache is None:
            from collections import OrderedDict

            cache = self.export_cache = OrderedDict()
            self.export_cache_stats = Counter()
        key = (entry.key, np.asarray(theta, dtype=np.float64).tobytes())
        hit = cache.get(key)
        if hit is not None:
            self.export_cache_stats["hits"] += 1
            cache.move_to_end(key)
            self.exported_nodes = hit[-1]
            if hit[0] == "refused":
                raise hit[1](hit[2])
            self.last_recipe = hit[2]
            return hit[1], hit[3], hit[4], hit[5]
        self.export_cache_stats["misses"] += 1
        self.exported_nodes = None
        try:
            expr, size, error, worst = self.export(entry.program, theta)
        except _ERRORS as exc:
            cache[key] = ("refused", type(exc), str(exc), self.exported_nodes)
            self._trim_export_cache()
            raise
        cache[key] = ("ok", str(expr), self.last_recipe, size, error, worst, self.exported_nodes)
        self._trim_export_cache()
        return str(expr), size, error, worst

    def _trim_export_cache(self):
        limit = self.config.throughput.export_cache_size
        while len(self.export_cache) > limit:
            self.export_cache.popitem(last=False)

    def point(self, entry: Entry, stage: str) -> ParetoPoint:
        engine = self.engine
        theta = () if entry.state is None else tuple(map(float, entry.state.theta))
        if self.config.throughput.enabled and self.config.throughput.export_cache:
            expr, size, error, worst = self._cached_export(entry, theta)
        else:
            expr, size, error, worst = self.export(entry.program, theta)
        # 0.13.3: the search keeps a recipe, not the SymPy expression (with
        # its assumption caches, several GB over thousands of batches); the
        # final front rebuilds it identically (_ExprRecipe.build).
        return _SearchPoint(
            equation=str(expr), sympy_expr=self.last_recipe, complexity=size, mse=error,
            score_metric=engine.score_metric, n_free_consts=entry.program.n_params, theta=theta,
            const_mode=engine.const_mode, worst_row=worst,
            provenance=dict(policy=engine.discovery_mode, seed=engine.random_state,
                            trained=engine.train_policy, solver=engine.constant_fit,
                            prefix=entry.key, attempt=entry.attempt, stage=stage,
                            fingerprint=entry.fingerprint,
                            **({} if entry.sampled is None else dict(sampled=entry.sampled)),
                            iterations=None if entry.state is None else entry.state.iterations,
                            origin=None if entry.state is None else entry.state.origin,
                            x_scale=None if self.y_scale == 1.0 and set(self.x_scale.values()) == {1.0}
                            else dict(self.x_scale, target=self.y_scale)),
        )


class _ExprRecipe:
    """How an export's expression is rebuilt from its printed text.

    Export parses ``text``, settles it when it reprints differently
    (stable_export) and renames the positional symbols; the same steps are
    deterministic, so ``build`` returns the expression export returned.
    """

    __slots__ = ("text", "names")

    def __init__(self, text, names):
        self.text, self.names = text, names

    def build(self):
        sp = require_sympy()
        restored = sp.sympify(self.text)
        if str(restored) != self.text:
            restored = _settle(sp, restored, self.text)
        return restored.xreplace({sp.Symbol(k): sp.Symbol(v) for k, v in self.names})

    def __getstate__(self):
        return (self.text, self.names)

    def __setstate__(self, state):
        self.text, self.names = state


class _SearchPoint(ParetoPoint):
    """A point of the search that keeps its expression as an :class:`_ExprRecipe`.

    ``sympy_expr`` is rebuilt on access (the same expression export returned).
    """

    @property
    def sympy_expr(self):
        value = self.__dict__["_expr"]
        return value.build() if isinstance(value, _ExprRecipe) else value

    @sympy_expr.setter
    def sympy_expr(self, value):
        self.__dict__["_expr"] = value


def _rebuild_expressions(points) -> list:
    """Plain :class:`ParetoPoint` copies of the final points, expressions rebuilt."""
    from dataclasses import fields as dc_fields

    return [ParetoPoint(**{f.name: getattr(p, f.name) for f in dc_fields(ParetoPoint)})
            if isinstance(p, _SearchPoint) else p for p in points]


def _settle(sp, restored, text, rounds=4):
    """Re-parse until the printed form stops changing (at most ``rounds`` times)."""
    for _ in range(rounds):
        again = str(restored)
        check_literals(again)
        if again == text:
            return restored
        text = again
        restored = sp.sympify(text)
    if str(restored) != text:
        raise ValueError("unstable_serialization")
    return restored


def _starts(ctx: Context, key, program, hint, linear=None, vp=None):
    engine = ctx.engine
    m = program.n_params
    starts = engine._starts(key, m) + [np.full(m, c) for c in engine.const_screen_starts]
    labels = ["default"] * len(starts)
    if ctx.config.domain.enabled and ctx.config.domain.scaled_starts:
        scaled = scaled_starts(program, ctx.arrays, ctx.y)
        starts += scaled
        labels += ["scaled"] * len(scaled)
    if hint:
        start = np.ones(m)
        for slot, value in hint.items():
            if slot < m:
                start[slot] = value
        starts.append(start)
        labels.append("decomposition")
        if linear:
            projected = _project_linear(ctx, key, start, linear)
            if projected is not None:
                starts.append(projected)
                labels.append("separation_vp")
        if vp:
            # 0.13.2: the outer offset and scales of every separation, by one
            # minimax LP each wherever the model is affine in them.
            current, solved = start.copy(), 0
            for slots in vp:
                projected = _project_affine(ctx, key, program, current, slots)
                if projected is not None:
                    current, solved = projected, solved + 1
            if solved:
                starts.append(current)
                labels.append("separation_vp_all")
    if ctx.config.domain.enabled and ctx.config.domain.safe_starts and m:
        # 0.13.1: finite by construction, then the outer linear constants solved.
        for start in safe_starts(program, ctx.arrays, ctx.y):
            starts.append(start)
            labels.append("safe")
            solved = _solve_outer(ctx, key, program, start)
            if solved is not None:
                starts.append(solved)
                labels.append("safe_lp")
        for factor in (1e-1, 1e-2):
            for start in engine._starts(key, m):
                starts.append(start * factor)
                labels.append("shrink")
    return starts, labels


def _solve_outer(ctx: Context, key, program, theta):
    """Minimax LP for the constants the expression is affine in (0.13.1 safe starts).

    Without a log root the selected objective's residual ``(f - y) / d`` is
    affine in those constants; under a log root ``ln |f|`` is, and the LP of
    :func:`_project_linear` on ``ln |y|`` is used.
    """
    from nsr_engine.freeconst import compile_prefix
    from nsr_engine.progressive import linear_slots
    from nsr_engine.separable import minimax_linear

    root = log_root_length(key, ctx.sign) if ctx.sign else 0
    if root:
        child = compile_prefix(key[root:], features=list(ctx.arrays), pow_domain=ctx.engine.pow_domain)
        slots = linear_slots(child) if child is not None else []
        return _project_linear(ctx, key, theta, slots) if slots else None
    slots = linear_slots(program)
    if not slots:
        return None
    rows = _lp_rows(ctx)
    arrays = {k: v[rows] for k, v in ctx.arrays.items()}
    n = len(rows)
    theta = np.asarray(theta, dtype=np.float64).copy()
    extra = ctx.stats.extra

    def value(t):
        extra["residual_evaluations"] = extra.get("residual_evaluations", 0) + 1
        with np.errstate(all="ignore"):
            out = program.evaluate(arrays, t, n)
        if out is None:
            return None
        out = np.broadcast_to(np.asarray(out, dtype=np.float64), (n,))
        return out if np.isfinite(out).all() else None

    zero = theta.copy()
    zero[slots] = 0.0
    base = value(zero)
    if base is None:
        return None
    columns = []
    for slot in slots:
        unit = zero.copy()
        unit[slot] = 1.0
        out = value(unit)
        if out is None:
            return None
        columns.append(out - base)
    y = ctx.y[rows]
    d = ctx.objective.scale(y)
    coef = minimax_linear(np.column_stack(columns) / d[:, None], (y - base) / d)
    if coef is None:
        return None
    theta[slots] = coef
    return theta


def _project_affine(ctx: Context, key, program, theta, slots):
    """Minimax LP for ``slots`` where the model is affine in them (0.13.2).

    Under a log root the child ``L`` is fitted to ``ln |y|`` (absolute);
    otherwise the model is fitted to ``y`` with the objective's denominators.
    Affinity is checked numerically on the LP rows (a random combination must
    match the affine prediction), so nested separations are projected exactly
    where the composition allows and skipped elsewhere.
    """
    from nsr_engine.freeconst import compile_prefix
    from nsr_engine.separable import minimax_linear

    if not slots:
        return None
    root = log_root_length(key, ctx.sign) if ctx.sign else 0
    if root:
        program = compile_prefix(key[root:], features=list(ctx.arrays), pow_domain=ctx.engine.pow_domain)
        if program is None:
            return None
    if max(slots) >= program.n_params:
        return None
    rows = _lp_rows(ctx)
    arrays = {k: v[rows] for k, v in ctx.arrays.items()}
    n = len(rows)
    extra = ctx.stats.extra
    theta = np.asarray(theta, dtype=np.float64).copy()

    def value(t):
        extra["residual_evaluations"] = extra.get("residual_evaluations", 0) + 1
        with np.errstate(all="ignore"):
            out = program.evaluate(arrays, t, n)
        if out is None:
            return None
        out = np.broadcast_to(np.asarray(out, dtype=np.float64), (n,))
        return out if np.isfinite(out).all() else None

    zero = theta.copy()
    zero[slots] = 0.0
    base = value(zero)
    if base is None:
        return None
    columns = []
    for slot in slots:
        unit = zero.copy()
        unit[slot] = 1.0
        out = value(unit)
        if out is None:
            return None
        columns.append(out - base)
    A = np.column_stack(columns)
    probe = np.random.default_rng(len(slots)).normal(size=len(slots))
    test = zero.copy()
    test[slots] = probe
    out = value(test)
    expected = base + A @ probe
    if out is None or not np.allclose(out, expected, rtol=1e-7, atol=1e-9 * (1 + np.abs(expected).max())):
        return None
    y = ctx.y[rows]
    if root:
        coef = minimax_linear(A, np.log(ctx.sign * y) - base)
    else:
        d = ctx.objective.scale(y)
        coef = minimax_linear(A / d[:, None], (y - base) / d)
    if coef is None or not np.isfinite(coef).all():
        return None
    theta[slots] = coef
    return theta


def _lp_rows(ctx: Context):
    rows = getattr(ctx, "_lp_rows_cache", None)
    if rows is None:
        limit = 1500
        if ctx.n <= limit:
            rows = np.arange(ctx.n)
        else:
            rng = np.random.default_rng(ctx.engine.random_state)
            rows = np.unique(np.r_[np.argmin(ctx.y), np.argmax(ctx.y),
                                   rng.choice(ctx.n, limit, replace=False)])
        ctx._lp_rows_cache = rows
    return rows


def _project_linear(ctx: Context, key, theta, linear):
    """Variable projection: solve the parameters linear in ``ln y`` by one LP.

    Under a log root the exported value is ``exp(L)`` (``-exp(L)`` for
    negative targets) and ``L`` is affine in
    the outer offset and scales of a separation (``linear``). Their minimax
    values for fixed inner constants follow from one LP on ``ln y``.
    """
    from nsr_engine.freeconst import compile_prefix
    from nsr_engine.separable import minimax_linear

    root = log_root_length(key, ctx.sign)
    if not root or ctx.sign == 0:
        return None
    program = compile_prefix(key[root:], features=list(ctx.arrays), pow_domain=ctx.engine.pow_domain)
    if program is None or max(linear) >= program.n_params:
        return None
    theta = np.asarray(theta, dtype=np.float64).copy()

    def value(t):
        with np.errstate(all="ignore"):
            out = program.evaluate(ctx.arrays, t, ctx.n)
        return None if out is None else np.broadcast_to(out, (ctx.n,)).astype(np.float64)

    zero = theta.copy()
    zero[linear] = 0.0
    base = value(zero)
    if base is None or not np.isfinite(base).all():
        return None
    columns = []
    for slot in linear:
        unit = zero.copy()
        unit[slot] = 1.0
        out = value(unit)
        if out is None or not np.isfinite(out).all():
            return None
        columns.append(out - base)
    # ln y for positive targets, ln(-y) under the negated root -exp(L).
    coef = minimax_linear(np.column_stack(columns), np.log(ctx.sign * ctx.y) - base)
    if coef is None:
        return None
    theta[linear] = coef
    return theta


def _record_nodes(engine, entry, projected, exported) -> None:
    """Projected against exported nodes per structure (node-aware budgets)."""
    stats = engine.discovery_stats_.setdefault("nodes", dict(
        structures=0, exported=0, equal=0, over=0, under=0, abs_diff=0, diff=Counter(),
        separated=0, separated_node_cap=0, node_cap=0))
    stats["structures"] += 1
    separated = bool(entry.sampled and entry.sampled.get("separations"))
    stats["separated"] += separated
    if entry.reason == "node_cap":
        stats["node_cap"] += 1
        stats["separated_node_cap"] += separated
    if exported is None:
        return
    d = int(exported) - int(projected)
    stats["exported"] += 1
    stats["equal"] += d == 0
    stats["over"] += d > 0
    stats["under"] += d < 0
    stats["abs_diff"] += abs(d)
    stats["diff"][max(-10, min(10, d))] += 1


def evaluate_new(ctx: Context, entry: Entry, hint=None, linear=None, vp=None) -> None:
    """Compile, check, screen-fit and export one new structure."""
    if ctx.recorder is not None:
        t0 = time.perf_counter()
        before = ctx.stats.extra.copy()
    keep = dict(starts=None)
    started = time.perf_counter()
    try:
        _fit_new(ctx, entry, hint, linear, vp, keep)
        _export_new(ctx, entry)
    except _Rejected as exc:
        entry.reason = str(exc)
    except _ERRORS as exc:
        entry.reason = str(exc) if isinstance(exc, ValueError) else type(exc).__name__
        ctx.rejections["prefit"][entry.reason] += 1
    if entry.reason is not None:
        entry.point = None
        _refused_time(ctx, "screen", entry.reason, time.perf_counter() - started)
    if ctx.recorder is not None:
        ctx.record(entry, "screen", time.perf_counter() - t0, before, keep["starts"])


def _fit_new(ctx: Context, entry: Entry, hint, linear, vp, keep) -> None:
    """The numeric part of :func:`evaluate_new`: compile, check, starts, screen fit."""
    engine, config = ctx.engine, ctx.config
    program = engine._compile(entry.key)
    if program is None:
        raise ValueError("invalid_prefix")
    entry.program = program
    m = program.n_params
    if m > engine.search_max_free_consts:
        raise ValueError("constant_cap")
    if config.domain.enabled and config.domain.prefit_check:
        if analyze(entry.key, ctx.arrays, ctx.n, ctx.arity, engine.pow_domain).status == INVALID:
            ctx.rejections["prefit"]["domain_invalid"] += 1
            raise _Rejected("domain_invalid")
    if m:
        with section("starts"):
            starts, labels = _starts(ctx, entry.key, program, hint, linear, vp)
        keep["starts"] = starts
        ctx.stats.n_fits += 1
        fit_start = time.perf_counter()
        timers.TIMERS.push("fit")
        try:
            if config.progressive.enabled:
                p = config.progressive
                if config.throughput.enabled:
                    problem = ctx.problem(program)
                else:
                    problem = ctx.guard(Problem(program, ctx.arrays, ctx.y, stats=ctx.stats,
                                                active_rows=engine.const_fit_rows,
                                                seed=engine.random_state, objective=ctx.objective))
                iterations = p.screen_iterations
                ls_nfev = p.least_squares_nfev if p.least_squares_init else 0
                if p.screen_per_constant > 0:
                    # 0.13.2: screen effort grows with the free constants, so a
                    # large coupled structure is judged nearer convergence.
                    iterations = p.screen_iterations + math.ceil(p.screen_per_constant * m)
                    ls_nfev = math.ceil(ls_nfev * iterations / max(1, p.screen_iterations))
                entry.state, entry.report = screen(
                    problem, starts, iterations=iterations, multistart=p.multistart,
                    ls_nfev=ls_nfev, deadline=ctx.fit_deadline, labels=labels)
                defaults = labels.count("default")
                ctx.start_families["invalid"].update(entry.report.get("invalid_by_family", {}))
                ctx.start_families["total"].update(labels)
                ctx.start_families["winner"][entry.report.get("winner")] += 1
                if (entry.report["invalid_by_family"].get("default", 0) == defaults
                        and entry.report["winner"] != "default"):
                    ctx.recovered_starts += 1
            else:
                theta, loss, _ = fit_theta(
                    program, ctx.arrays, ctx.y, starts=starts, affine=False,
                    objective=engine.score_metric, optimizer=engine.const_optimizer,
                    constant_fit=engine.constant_fit, max_nfev=engine.const_fit_max_nfev,
                    n_solve=2, active_rows=engine.const_fit_rows, seed=engine.random_state,
                    stats=ctx.stats, relative_objective=ctx.objective)
                entry.state = FitState(np.asarray(theta, dtype=np.float64), loss, origin="screen")
        except ValueError as exc:
            if config.exportable.enabled and str(exc) in _REFUSAL_REASONS:
                # 0.13.4: no start within the export guard's range: refused
                # before any fit, for the reason export would give.
                ctx.rejections["prefit"][str(exc)] += 1
                raise _Rejected(str(exc)) from exc
            ctx.rejections["fit"]["no_finite_start" if "starting point" in str(exc)
                                   else "solver_failure"] += 1
            if "starting point" in str(exc):
                ctx.start_families["invalid"].update(labels)
                ctx.start_families["total"].update(labels)
                separated = bool(entry.sampled and entry.sampled.get("separations"))
                ctx.start_families["no_finite_start"]["separated" if separated
                                                     else "unseparated"] += 1
            raise _Rejected(str(exc)) from exc
        finally:
            timers.TIMERS.pop()
            ctx.stats.seconds += time.perf_counter() - fit_start
    else:
        entry.state = None


def _export_new(ctx: Context, entry: Entry) -> None:
    """The export part of :func:`evaluate_new`."""
    entry.stage = 0
    try:
        entry.point = ctx.point(entry, "screen")
    except _ERRORS as exc:
        reason = str(exc) if isinstance(exc, ValueError) else type(exc).__name__
        point = _range_fallback(ctx, entry, "screen", reason)
        if point is None:
            ctx.rejections["export"][reason] += 1
            raise _Rejected(reason) from exc
        entry.point = point


_RANGE_REASONS = frozenset(("serialization_range", "constant_subtree_nonfinite", "serialization_length"))


def _range_fallback(ctx: Context, entry: Entry, stage: str, reason: str):
    """0.13.6 ``exportable.constant_range``: the best exportable iterate of the fit.

    When the export refuses the fitted constants for their range, the fit's
    earlier accepted iterates (best loss first) are exported instead; the
    entry's state becomes the first one the export accepts. ``None`` if the
    option is off, the reason is not a range refusal, or none exports.
    """
    x = ctx.config.exportable
    state = entry.state
    if not (x.enabled and x.constant_range) or reason not in _RANGE_REASONS or state is None or not state.trail:
        return None
    extra = ctx.stats.extra
    extra["range_refusals"] = extra.get("range_refusals", 0) + 1
    current = np.asarray(state.theta, dtype=np.float64)
    for loss, theta in sorted(state.trail, key=lambda item: item[0]):
        if np.array_equal(theta, current):
            continue
        trial = state.copy()
        trial.theta, trial.loss = np.asarray(theta, dtype=np.float64).copy(), float(loss)
        entry.state = trial
        try:
            point = ctx.point(entry, stage)
        except _ERRORS:
            continue
        extra["range_recovered"] = extra.get("range_recovered", 0) + 1
        return point
    entry.state = state
    return None


def _fit_only(ctx: Context, entry: Entry, hint, linear, vp) -> None:
    """:func:`_fit_new` with the rejection handling of :func:`evaluate_new`."""
    started = time.perf_counter()
    try:
        _fit_new(ctx, entry, hint, linear, vp, dict(starts=None))
        entry.report = dict(entry.report or {}, fit_seconds=time.perf_counter() - started)
    except _Rejected as exc:
        entry.reason = str(exc)
    except _ERRORS as exc:
        entry.reason = str(exc) if isinstance(exc, ValueError) else type(exc).__name__
        ctx.rejections["prefit"][entry.reason] += 1


class _Rejected(Exception):
    pass


def _arity_map(engine) -> dict:
    arity = {op: 2 for op in engine.binary_ops}
    arity.update({op: 1 for op in engine.unary_ops})
    return arity


def promote(ctx: Context, entries: list[Entry], iterations: int, stage: int, full=None) -> int:
    """Warm-started extra iterations for each entry. Never loses the incumbent.

    ``full`` (0.13.6, inline polish): fit on all rows during the search too
    (throughput path; without throughput every promotion uses all rows).
    """
    if ctx.config.throughput.enabled:
        return _promote_throughput(ctx, entries, iterations, stage, full)
    done = 0
    for entry in entries:
        if ctx.out_of_budget():
            ctx.rejections["promotion"]["budget"] += 1
            break
        t0 = time.perf_counter()
        if ctx.recorder is not None:
            before = ctx.stats.extra.copy()
        problem = ctx.guard(Problem(entry.program, ctx.arrays, ctx.y, stats=ctx.stats,
                                    active_rows=ctx.engine.const_fit_rows,
                                    seed=ctx.engine.random_state, objective=ctx.objective))
        with section("fit"):
            new = advance(problem, entry.state, iterations, ctx.fit_deadline)
        ctx.stats.seconds += time.perf_counter() - t0
        if new.loss < entry.state.loss:
            old_state, old_point = entry.state, entry.point
            entry.state = new
            try:
                entry.point = ctx.point(entry, f"promotion{stage}")
            except _ERRORS as exc:
                reason = str(exc) if isinstance(exc, ValueError) else type(exc).__name__
                point = _range_fallback(ctx, entry, f"promotion{stage}", reason)
                if point is not None and point.score < old_point.score:
                    entry.point = point
                else:
                    ctx.rejections["promotion"][reason] += 1
                    entry.state, entry.point = old_state, old_point
                    _refused_time(ctx, "promotion", reason, time.perf_counter() - t0)
        else:
            entry.state = new  # records iterations spent and convergence
        entry.stage = max(entry.stage, stage)
        done += 1
        if ctx.recorder is not None:
            ctx.record(entry, f"promotion{stage}", time.perf_counter() - t0, before)
    return done


def _promote_throughput(ctx: Context, entries: list[Entry], iterations: int, stage: int, full=None) -> int:
    """``promote`` under ``throughput`` (0.13.4).

    During the search the fits use the search rows; the polish (after the
    search) uses all rows, starting from each incumbent's all-row loss. With
    ``halving`` during the search, every entry first runs ``ceil(halving *
    iterations)`` iterations; the ``halving_keep`` share with the lowest loss
    (ties by order) runs the rest. Then each improved entry is exported, in
    order, as without the option.
    """
    t = ctx.config.throughput
    full = (not ctx.searching) if full is None else full
    halving = (ctx.searching and not full and t.halving > 0 and len(entries) > 1 and iterations > 1)
    first = min(iterations, max(1, math.ceil(t.halving * iterations))) if halving else iterations
    # The budget is checked once per group (and between halving phases), so the
    # group's fits are independent tasks (RunConfig.workers).
    if not entries:
        return 0
    if ctx.out_of_budget():
        ctx.rejections["promotion"]["budget"] += 1
        return 0
    rebase = full and ctx.fit_subset is not None
    results = _run_tasks(ctx, [("advance", e.key, e.state, first, full, rebase) for e in entries])
    work = [[entry, base, new] for entry, (base, new, _) in zip(entries, results)]
    fit_seconds = [s for _, _, s in results]
    if halving and first < iterations and len(work) > 1:
        order = sorted(range(len(work)), key=lambda i: (work[i][2].loss, i))
        keep = sorted(order[:max(1, math.ceil(t.halving_keep * len(work)))])
        stats = ctx.stats.extra
        stats["halving_groups"] = stats.get("halving_groups", 0) + 1
        stats["halving_stopped"] = stats.get("halving_stopped", 0) + len(work) - len(keep)
        if not ctx.out_of_budget():
            more = _run_tasks(ctx, [("advance", work[i][0].key, work[i][2], iterations - first, full,
                                     False) for i in keep])
            for i, (_, new, s) in zip(keep, more):
                work[i][2] = new
                fit_seconds[i] += s
    done = 0
    for (entry, base, new), seconds in zip(work, fit_seconds):
        if new.loss < base.loss:
            old_state, old_point = entry.state, entry.point
            entry.state = new
            t0 = time.perf_counter()
            try:
                entry.point = ctx.point(entry, f"promotion{stage}")
            except _ERRORS as exc:
                reason = str(exc) if isinstance(exc, ValueError) else type(exc).__name__
                point = _range_fallback(ctx, entry, f"promotion{stage}", reason)
                if point is not None and point.score < old_point.score:
                    entry.point = point
                else:
                    ctx.rejections["promotion"][reason] += 1
                    entry.state, entry.point = old_state, old_point
                    _refused_time(ctx, "promotion", reason, time.perf_counter() - t0 + seconds)
        elif full and ctx.fit_subset is not None:
            # Keep the incumbent's constants; record the iterations spent.
            kept = entry.state.copy()
            kept.iterations, kept.converged = new.iterations, new.converged
            entry.state = kept
        else:
            entry.state = new  # records iterations spent and convergence
        entry.stage = max(entry.stage, stage)
        done += 1
    return done


_POOLS: list = []   # open worker pools of the running fit, closed by discover_guided


def _advance_task(ctx: Context, key, state, iterations: int, full: bool, rebase: bool):
    """Promotion iterations of one structure: ``(incumbent, new state)``.

    With ``rebase`` the incumbent's loss is first recomputed on the rows of
    this problem (the polish after search-row fits).
    """
    program = ctx.engine._compile(key)
    t0 = time.perf_counter()
    problem = ctx.problem(program, full)
    base = state
    if rebase:
        base = base.copy()
        base.loss = problem.loss(base.theta)
    with section("fit"):
        new = advance(problem, base, iterations, ctx.fit_deadline)
    seconds = time.perf_counter() - t0
    ctx.stats.seconds += seconds
    return base, new, seconds


def _run_tasks(ctx: Context, tasks: list) -> list:
    """Results of fit tasks in order: in this process, or in ``ctx.pool``'s workers."""
    from nsr_engine import _fit_pool

    pool = getattr(ctx, "pool", None)
    workers = ctx.config.run.workers
    if (pool is None and workers > 1 and len(tasks) > 1 and getattr(ctx.engine, "evaluator", None) is None
            and getattr(ctx.engine, "_template_obj", None) is None):
        pool = ctx.pool = _fit_pool.FitPool(ctx, workers)
        _POOLS.append(pool)
    if pool is None or len(tasks) < 2:
        return [_fit_pool.run_task(ctx, task)[0] for task in tasks]
    with section("pool"):
        results = pool.map(tasks)
    for _, delta in results:
        _fit_pool.merge(ctx, delta)
    return [value for value, _ in results]


def _evaluate_pending(ctx: Context, pending: list) -> None:
    """Fit a batch's new structures as tasks (throughput path); exports follow in order."""
    tasks = [("fit", e.key, e.fingerprint, e.attempt, e.sampled,
              info.theta_hints if info is not None else None,
              info.linear_slots if info is not None else None,
              info.vp_slots if info is not None else None) for e, info in pending]
    for (entry, _), (state, report, reason) in zip(pending, _run_tasks(ctx, tasks)):
        entry.state, entry.report, entry.reason = state, report, reason
        entry.program = ctx.engine._compile(entry.key)


def choose(entries: list[Entry], count: int, config, rng: np.random.Generator) -> list[Entry]:
    """Mixture of low-error, size-band-diverse and random candidates."""
    pool = [e for e in entries if e.point is not None and e.state is not None
            and not e.state.converged and e.program.n_params]
    if count <= 0 or not pool:
        return []
    count = min(count, len(pool))
    p = config.progressive
    n_random = int(round(count * p.exploration_fraction))
    n_diverse = int(round(count * p.diverse_fraction))
    n_low = max(0, count - n_random - n_diverse)
    ranked = sorted(pool, key=lambda e: (e.point.score, e.point.complexity, e.key))
    chosen = ranked[:n_low]
    rest = ranked[n_low:]
    if rest and n_diverse:
        sizes = np.array([e.point.complexity for e in rest])
        edges = np.unique(np.quantile(sizes, np.linspace(0, 1, p.size_bands + 1)))
        bands = np.clip(np.searchsorted(edges, sizes, side="right") - 1, 0, max(len(edges) - 2, 0))
        by_band = {b: [e for e, k in zip(rest, bands) if k == b] for b in sorted(set(bands))}
        seen_fp = {e.fingerprint for e in chosen}
        while n_diverse and any(by_band.values()):
            for band in list(by_band):
                items = [e for e in by_band[band] if e.fingerprint not in seen_fp]
                by_band[band] = items
                if items and n_diverse:
                    pick = items.pop(0)
                    chosen.append(pick)
                    seen_fp.add(pick.fingerprint)
                    n_diverse -= 1
        chosen_keys = {e.key for e in chosen}
        rest = [e for e in rest if e.key not in chosen_keys]
    n_random += n_diverse  # unused diversity slots become exploration
    if rest and n_random:
        picks = rng.choice(len(rest), min(n_random, len(rest)), replace=False)
        chosen += [rest[i] for i in sorted(picks)]
    return chosen


def _stage_count(n_valid: int, fraction: float, minimum: int) -> int:
    return max(minimum, int(math.ceil(fraction * n_valid)))


class ReplayBuffer:
    """Diverse elites: one per structure, at most ``per_band`` per size band."""

    def __init__(self, size: int, per_band: int):
        self.size, self.per_band = size, per_band
        self.items: dict[str, tuple] = {}

    def offer(self, fp: str, reward: float, band: int, trace) -> None:
        if not self.size or not math.isfinite(reward):
            return
        if fp in self.items and self.items[fp][0] >= reward:
            return
        self.items[fp] = (reward, band, trace)
        in_band = sorted((k for k, v in self.items.items() if v[1] == band),
                         key=lambda k: -self.items[k][0])
        for k in in_band[self.per_band:]:
            del self.items[k]
        if len(self.items) > self.size:
            worst = min(self.items, key=lambda k: self.items[k][0])
            del self.items[worst]

    def sample(self, count: int, rng: np.random.Generator):
        keys = sorted(self.items)
        if not keys or not count:
            return None
        picks = rng.choice(len(keys), min(count, len(keys)), replace=False)
        return merge([self.items[keys[i]][2] for i in sorted(picks)])


def _level_advantages(values, valid, levels):
    """Rewards standardized within each budget level (0.13.4 size targets, 0.13.6 caps).

    A row's advantage depends only on the rewards of its own level, so an
    episode of a small cap is compared with episodes of that cap only.
    """
    lv = torch.tensor(levels)
    advantage = torch.zeros_like(values)
    for k in sorted(set(levels)):
        rows = valid & (lv == k)
        if rows.any():
            dense = values[rows]
            advantage[rows] = (dense - dense.mean()) / dense.std(unbiased=False).clamp_min(1e-6)
    return advantage


def _update(engine, policy, optimizer, trace, rewards, entropy_weight, replay_trace, replay_weight,
            extra=None, kinds=None, levels=None):
    metrics = {}
    for name, entropy in trace.entropy.items():
        metrics[name + "_entropy"] = float(entropy.mean())
        metrics[name + "_grad_norm"] = 0.0
    values = torch.tensor(rewards, dtype=torch.float64)
    valid = torch.isfinite(values)
    if optimizer is None or not valid.any():
        return metrics
    replay = policy.replay(trace)
    if levels is None:
        threshold = torch.quantile(values[valid], 1 - engine.elite_frac)
        elite = valid & (values >= threshold)
        advantage = (values[elite] - threshold).detach()
    else:
        # 0.13.4 size targets: the elite of each budget level against its own
        # threshold, so small formulas are not judged against large ones.
        lv = torch.tensor(levels)
        elite = torch.zeros_like(valid)
        thresholds = torch.zeros_like(values)
        for k in sorted(set(levels)):
            rows = valid & (lv == k)
            if rows.any():
                cut = torch.quantile(values[rows], 1 - engine.elite_frac)
                pick = rows & (values >= cut)
                elite |= pick
                thresholds[pick] = cut
        advantage = (values[elite] - thresholds[elite]).detach()
    loss = -(advantage * replay.log_prob[elite]).mean()
    if engine.reinforce_all_valid and kinds is not None:
        # 0.13.2 rank-aware baseline: the tokens of a sample are compared with
        # samples of the same (LOG, rank, groups) kind, its rank, grouping and
        # split decisions with samples of the same LOG choice.
        tokens_adv, heads_adv = kinds(values, valid)
        head_lp = (replay.extra or {}).get("head_log_prob")
        if head_lp is None:
            head_lp = torch.zeros_like(replay.log_prob)
        idx = valid.nonzero().flatten()
        part = (tokens_adv[idx].to(replay.log_prob.dtype) * (replay.log_prob[idx] - head_lp[idx])
                + heads_adv[idx].to(replay.log_prob.dtype) * head_lp[idx])
        loss -= part.mean()
    elif engine.reinforce_all_valid and levels is not None:
        # 0.13.4: standardized within each budget level.
        advantage = _level_advantages(values, valid, levels)
        loss -= (advantage[valid].detach() * replay.log_prob[valid]).mean()
    elif engine.reinforce_all_valid:
        dense = values[valid]
        advantage = (dense - dense.mean()) / dense.std(unbiased=False).clamp_min(1e-6)
        loss -= (advantage.detach() * replay.log_prob[valid]).mean()
    loss -= entropy_weight * sum(v[valid].mean() for v in replay.entropy.values())
    if replay_trace is not None and replay_weight > 0:
        imitation = -policy.replay(replay_trace).log_prob.mean()
        metrics["imitation_loss"] = float(imitation)
        loss = loss + replay_weight * imitation
    if extra is not None:
        term, info = extra(replay)
        metrics.update(info)
        if term is not None:
            loss = loss + term
    optimizer.zero_grad()
    loss.backward()
    groups = {name: list(getattr(policy, name).parameters()) for name in trace.entropy}
    if policy.hierarchical:
        groups["decoder"] += list(policy.context.parameters())
    if policy.encoder is not None:
        groups["encoder"] = list(policy.encoder.parameters())
    for name, parameters in groups.items():
        parameters = [p for p in parameters if p.grad is not None]
        if not parameters:
            metrics[name + "_grad_norm"] = 0.0
            continue
        norm = torch.nn.utils.clip_grad_norm_(parameters, engine.grad_clip_norm,
                                              error_if_nonfinite=True)
        metrics[name + "_grad_norm"] = float(norm)
    rest = [p for p in policy.parameters() if p.grad is not None
            and not any(p is q for ps in groups.values() for q in ps)]
    if rest:
        torch.nn.utils.clip_grad_norm_(rest, engine.grad_clip_norm, error_if_nonfinite=True)
    optimizer.step()
    return metrics


class _Health:
    """0.13.1 training-only terms: child credit, head-entropy floor, collapse guard."""

    def __init__(self, sep, policy):
        self.sep, self.policy = sep, policy
        self.baselines: dict = {}
        self.rank_baselines: dict = {}
        self.batch = 0
        self.rates: list = []
        self.events: list = []
        self.last = None
        self.gave_up = False
        self.suppressed: dict = {}
        self.streak = 0
        self.restarts = 0

    def kinds(self, infos, levels=None):
        """Advantages with baselines per (LOG, rank, groups) and per LOG (0.13.2).

        0.13.4: with size targets, every baseline is also per budget level.
        """
        keys = []
        for i, info in enumerate(infos):
            first = info.separations[0] if info.separations else None
            key = (bool(info.log_root), first.rank if first else 0, len(first.grouping) if first else 0)
            keys.append(key if levels is None else (key[0], levels[i]) + key[1:])

        def advantages(values, valid):
            v = values.numpy()
            ok = valid.numpy()
            scale = float(np.std(v[ok])) if ok.sum() > 1 else 1.0
            scale = max(scale, 1e-6)
            tokens, heads = np.zeros(len(v)), np.zeros(len(v))
            d = self.sep.rank_baseline_decay
            log_key = (lambda k: k[0]) if levels is None else (lambda k: k[:2])
            for level, key_of in (("kind", lambda k: k), ("log", log_key)):
                groups: dict = {}
                for i, k in enumerate(keys):
                    if ok[i]:
                        groups.setdefault(key_of(k), []).append(i)
                for key, rows in groups.items():
                    mean = float(np.mean(v[rows]))
                    base = self.rank_baselines.get((level, key), mean)
                    out = tokens if level == "kind" else heads
                    out[rows] = (v[rows] - base) / scale
                    self.rank_baselines[(level, key)] = d * base + (1 - d) * mean
            return torch.tensor(tokens), torch.tensor(heads)

        return advantages

    def collapsed(self, new_rate: float) -> bool:
        sep = self.sep
        self.batch += 1
        self.rates.append(new_rate)
        self._effects()
        self.streak = self.streak + 1 if new_rate < sep.collapse_new_rate else 0
        if self.streak < sep.collapse_batches:
            return False
        if sep.collapse_cooldown and self.last is not None and self.batch - self.last <= sep.collapse_cooldown:
            self.suppressed["cooldown"] = self.suppressed.get("cooldown", 0) + 1
            return False
        if self.gave_up:
            self.suppressed["gave_up"] = self.suppressed.get("gave_up", 0) + 1
            return False
        self.streak = 0
        return True

    def restart_heads_for(self, entropy: dict | None) -> list | None:
        """The heads to restart: those below the entropy floor (per-head mode)."""
        sep = self.sep
        if not sep.collapse_per_head or not entropy:
            return None
        floor = sep.head_entropy_floor if sep.head_entropy_floor > 0 else None
        if floor is None:
            return None
        low = [k for k, v in entropy.items() if float(v) < floor]
        return low

    def record_restart(self, heads, new_rate):
        window = self.sep.collapse_batches
        before = float(np.mean(self.rates[-window:])) if self.rates else new_rate
        self.events.append(dict(batch=self.batch, heads=sorted(heads) if heads is not None else "all",
                                cause=dict(new_rate_mean=before, streak=window), rate_before=before,
                                rate_after=None))
        self.last = self.batch

    def _effects(self):
        """Fill in each restart's effect: the mean new-structure rate after it."""
        window = self.sep.collapse_batches
        for ev in self.events:
            if ev["rate_after"] is None and self.batch - ev["batch"] >= window:
                ev["rate_after"] = float(np.mean(self.rates[ev["batch"]:ev["batch"] + window]))
        give_up = self.sep.collapse_give_up
        done = [ev for ev in self.events if ev["rate_after"] is not None]
        if give_up and len(done) >= give_up and not self.gave_up:
            if all(ev["rate_after"] <= ev["rate_before"] for ev in done[-give_up:]):
                self.gave_up = True

    def loss_terms(self, env):
        sep = self.sep
        records = getattr(env, "child_records", None) or []
        size = len(env.infos)

        def terms(replay):
            term, info = None, {}
            extra = replay.extra or {}
            if sep.child_credit_weight > 0 and records and "clone_log_prob" in extra:
                logp = extra["clone_log_prob"]
                groups: dict = {}
                for row, _, loss, depth, width, _ in records:
                    if math.isfinite(loss):
                        groups.setdefault((depth, width), []).append(
                            (row - size, -math.log(1e-12 + loss)))
                parts, rewards = [], []
                for key, items in groups.items():
                    values = np.array([v for _, v in items])
                    base = self.baselines.get(key, float(values.mean()))
                    index = torch.tensor([k for k, _ in items], dtype=torch.long)
                    advantage = torch.tensor(values - base, dtype=logp.dtype)
                    parts.append(-(advantage * logp[index]).sum())
                    rewards.extend(values.tolist())
                    d = sep.child_credit_decay
                    self.baselines[key] = d * base + (1 - d) * float(values.mean())
                if parts:
                    term = sep.child_credit_weight * torch.stack(parts).sum() / len(rewards)
                    info["child_credit_mean"] = float(np.mean(rewards))
            if sep.head_entropy_floor > 0 and extra.get("head_entropy"):
                deficit = [torch.relu(sep.head_entropy_floor - h) for h in extra["head_entropy"].values()
                           if torch.is_tensor(h)]
                if deficit:
                    floor = sep.head_entropy_weight * torch.stack(deficit).sum()
                    info["head_entropy_deficit"] = float(torch.stack(deficit).sum())
                    term = floor if term is None else term + floor
            return term, info

        return terms


def _pack_trace(trace):
    """A trace as one pickled ``bytes`` object (decision tensors as numpy
    arrays: bit-exact, same dtypes)."""
    import pickle
    from dataclasses import fields as dc_fields

    decisions = []
    for d in trace.decisions:
        packed = {}
        for f in dc_fields(d):
            v = getattr(d, f.name)
            packed[f.name] = ("t", v.detach().numpy().copy()) if isinstance(v, torch.Tensor) else ("v", v)
        decisions.append((type(d), packed))
    return pickle.dumps((trace.tokens, decisions, trace.log_prob.detach().numpy().copy(), trace.extra),
                        protocol=pickle.HIGHEST_PROTOCOL)


def _unpack_trace(packed):
    import pickle

    from nsr_engine._neural_policy import Trace

    tokens, decisions, log_prob, extra = pickle.loads(packed)
    out = []
    for cls, fields_ in decisions:
        out.append(cls(**{k: torch.from_numpy(v) if kind == "t" else v
                          for k, (kind, v) in fields_.items()}))
    return Trace(tokens, out, torch.from_numpy(log_prob), {}, extra)


class _DelayedCredit:
    """0.13.2: feed score gains from later promotions back to their traces.

    The trace of every valid sample is kept (the most recent ``size``
    structures). When an in-training promotion improves a structure's reward,
    the gain is credited once to that trace through a REINFORCE term weighted
    by ``decay ** age`` (age in batches since it was sampled).
    """

    def __init__(self, sep, size: int = 1024):
        from collections import OrderedDict

        self.sep, self.size = sep, size
        self.store = OrderedDict()
        self.pending: list = []
        self.stats = dict(promotions=0, promoted=0, improved=0, credited=0, delta_sum=0.0,
                          delta_max=0.0)

    def clear(self):
        self.store.clear()
        self.pending.clear()

    def remember(self, trace, keys, rewards, batch):
        for i, (key, r) in enumerate(zip(keys, rewards)):
            if math.isfinite(r) and key not in self.store:
                # 0.13.3: kept packed (numpy copies of the decision tensors).
                # A trace holds hundreds of tiny tensors; at 1,024 traces their
                # per-object overhead was over a gigabyte of resident memory.
                self.store[key] = (_pack_trace(subset(trace, [i])), batch)
        while len(self.store) > self.size:
            self.store.popitem(last=False)

    def trace(self, key):
        """The stored trace of ``key``, as sampled."""
        return _unpack_trace(self.store[key][0])

    def credit(self, key, delta, batch):
        item = self.store.get(key)
        if item is None or not delta > 0:
            return
        self.pending.append((_unpack_trace(item[0]), float(delta), batch - item[1]))
        self.stats["credited"] += 1
        self.stats["delta_sum"] += float(delta)
        self.stats["delta_max"] = max(self.stats["delta_max"], float(delta))

    def terms(self, policy):
        if not self.pending:
            return None, {}
        items, self.pending = self.pending, []
        lp = policy.replay(merge([t for t, _, _ in items])).log_prob
        weights = torch.tensor([min(5.0, d) * self.sep.delayed_credit_decay ** age for _, d, age in items],
                               dtype=lp.dtype)
        term = -self.sep.delayed_credit_weight * (weights * lp).mean()
        return term, dict(delayed_credit_items=len(items), delayed_credit_mean=float(weights.mean()))


def _combine_terms(first, second):
    if first is None:
        return second
    if second is None:
        return first

    def terms(replay):
        a, ia = first(replay)
        b, ib = second(replay)
        term = a if b is None else (b if a is None else a + b)
        return term, {**ia, **ib}

    return terms


def _training_error(ctx: Context, entry: Entry, kind: str) -> float:
    """Training-only error without the saturation of max|f/y - 1| (0.13.1).

    ``log_ratio``: ``max |ln(f / y)|`` for one-signed targets, a prediction of
    the wrong sign or zero counting as 50. ``smooth`` (and ``log_ratio`` for
    mixed signs): the 4-norm mean of the objective's residual.
    """
    theta = () if entry.state is None else tuple(map(float, entry.state.theta))
    cached = getattr(entry, "_training_error", None)
    if cached is not None and cached[0] == (kind, theta):
        return cached[1]
    with np.errstate(all="ignore"):
        pred = entry.program.evaluate(ctx.arrays, np.asarray(theta, dtype=np.float64), ctx.n)
        if pred is None:
            value = math.inf
        else:
            pred = np.broadcast_to(np.asarray(pred, dtype=np.float64), (ctx.n,))
            if kind == "log_ratio" and ctx.sign != 0:
                ratio = pred / ctx.y
                err = np.abs(np.log(np.where(ratio > 0, ratio, 1.0)))
                err = np.where((ratio > 0) & np.isfinite(ratio), err, 50.0)
                value = float(np.max(np.minimum(err, 50.0)))
            else:
                r = (pred - ctx.y) / ctx.objective.scale(ctx.y)
                value = float(np.mean(np.abs(r) ** 4) ** 0.25) if np.isfinite(r).all() else math.inf
    entry._training_error = ((kind, theta), value)
    return value


def _child_search_metrics(env, sep_env) -> dict:
    items = [x for info in (env.infos or []) for x in info.child_search]
    counter = sep_env.counter if sep_env is not None else {}
    looked = counter.get("cp_cache_hits", 0) + counter.get("cp_cache_misses", 0)
    out = dict(searches=len(items), cache_wins=counter.get("child_cache_wins", 0),
               cp_cache_hits=counter.get("cp_cache_hits", 0),
               cp_cache_hit_rate=counter.get("cp_cache_hits", 0) / looked if looked else None,
               min_room_binds=counter.get("min_room_binds", 0),
               min_room_decisions=counter.get("min_room_decisions", 0))
    chosen = [x["losses"][x["selected"]] for x in items]
    every = [v for x in items for v in x["losses"]]
    for name, values in (("selected_loss", chosen), ("candidate_loss", every),
                         ("r2", [x["r2"] for x in items if x.get("r2") is not None])):
        finite = [v for v in values if math.isfinite(v)]
        out[name] = dict(n=len(values), infinite=len(values) - len(finite),
                         **({} if not finite else dict(zip(("p10", "median", "p90"),
                                                           np.quantile(finite, [.1, .5, .9]).tolist()))))
    return out


def _entropy_bits(tokens, operators) -> float:
    counts = Counter(t for seq in tokens for t in seq if t in operators)
    total = sum(counts.values())
    if not total:
        return 0.0
    return float(-sum(c / total * math.log2(c / total) for c in counts.values()))


def build_policy(engine, config, lib, features, matrix, y, seed):
    from nsr_engine.dataset_encoder import summarize

    c, k = config.context, config.decomposition
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        policy = GuidedPolicy(
            lib, engine.embed_dim, engine.hidden_dim, engine.discovery_mode == "hierarchical",
            context_width=c.width if c.enabled else None, n_features=len(features),
            feature_tokens=c.feature_tokens, decomposition=k if k.enabled else None,
            binary_ops=engine.binary_ops,
            separation=config.separation if config.separation.enabled else None)
        if policy.size_embed is None and (
                _size_caps(engine, config.run)[0] is not None
                or (config.separation.enabled and config.separation.gap_targets > 0)):
            # 0.13.6 Stage 5: the episode's node budget is an input of the
            # policy, as for size targets (created last, as there).
            policy.size_embed = torch.nn.Linear(1, engine.hidden_dim)
    if c.enabled:
        policy.summary = summarize(matrix, y, max_rows=c.max_rows, seed=engine.random_state)
        if c.pretrained:
            from nsr_engine.pretrain import load_into

            load_into(policy, c.pretrained)
    return policy


def discover_guided(engine, X, y, config):
    """Guided search; 0.13.3 run options (checkpoints, resume, memory stop) wrap it."""
    from nsr_engine import export_guard

    from nsr_engine import relative

    run = config.run
    previous = export_guard.MODE["budget"]
    previous_lp = dict(relative.LP_OPTIONS)
    export_guard.MODE["budget"] = run.budget_mode
    export_guard.set_debug_log(run.debug_export_log)
    t = config.throughput
    if t.enabled and not t.lp_presolve:
        relative.LP_OPTIONS["presolve"] = False
    from nsr_engine import fast_nodes

    previous_oracle = fast_nodes.ORACLE
    fast_nodes.ORACLE = bool(t.enabled and t.node_oracle)
    previous_direct = relative.LP_DIRECT["on"]
    relative.LP_DIRECT["on"] = bool(t.enabled and t.lp_direct)      # 0.13.6
    from nsr_engine import timers as _timers

    depth = len(_timers.TIMERS.stack)
    try:
        return _discover_guided(engine, X, y, config)
    finally:
        _timers.unwind(depth)        # sections left open by an exception
        while _POOLS:
            _POOLS.pop().close()
        export_guard.MODE["budget"] = previous
        export_guard.set_debug_log(None)
        relative.LP_OPTIONS.clear()
        relative.LP_OPTIONS.update(previous_lp)
        relative.LP_DIRECT["on"] = previous_direct
        fast_nodes.ORACLE = previous_oracle


# Engine attributes a checkpoint keeps with the loop state and the context.
_ENGINE_STATE = ("policy_", "const_fit_stats_", "_theta_cache", "_programs", "_fit_weights",
                 "discovery_stats_", "last_trace_")


def _new_restart(engine, config, lib, features, fit_matrix, ctx, restart, health, credit, seed=None):
    """Policy, generator, optimizer and exploration state of one restart."""
    e, sep = config.exploration, config.separation
    if seed is None:
        seed = engine.random_state + 7919 * restart
    policy = build_policy(engine, config, lib, features, fit_matrix, ctx.y, seed)
    engine.policy_ = policy
    if sep.enabled and sep.log_evidence and ctx.separation is not None:
        from nsr_engine._guided_policy import set_log_evidence

        evidence = set_log_evidence(policy, ctx.separation.analysis, sep, engine.random_state,
                                    ctx.separation.counter)
        if evidence is not None:
            engine.discovery_stats_["log_evidence"] = evidence
    generator = torch.Generator().manual_seed(seed)
    optimizer = torch.optim.Adam(policy.parameters(), lr=engine.lr) if engine.train_policy else None
    health.policy = policy
    if credit is not None:
        credit.clear()
    buffer = ReplayBuffer(e.replay_size if e.enabled else 0, e.replay_per_band)
    entropy_weight = (min(max(engine.entropy_weight, e.entropy_min), e.entropy_max)
                      if e.enabled and e.adaptive_entropy else engine.entropy_weight)
    rolling = deque(maxlen=e.window)
    return policy, generator, optimizer, buffer, entropy_weight, rolling


def _collapse_seed(random_state: int, count: int) -> int:
    """0.13.5: the seed of the ``count``-th restart on collapse (deterministic)."""
    return int(np.random.SeedSequence([int(random_state), 9311, int(count)]).generate_state(1)[0])


class _CollapseWatch:
    """0.13.5 Stage 1: restart on collapse (``RunConfig.restart_on_collapse``).

    Keeps the new-structure rate of every batch since the start or the last
    restart. ``due`` is true when the last ``collapse_window`` of them average
    below ``collapse_rate``, fewer than ``max_collapse_restarts`` restarts
    were made, and the separation collapse guard (if on) has no head reset
    whose effect is still being measured. Only rates of the run decide it:
    under ``budget_mode="work"`` the trigger is the same on any machine.
    """

    def __init__(self, run):
        self.run = run
        self.rates: list = []        # since the start or the last restart
        self.events: list = []
        self.all_rates: list = []    # every batch, for the rate after a restart

    def offer(self, rate: float) -> None:
        self.rates.append(float(rate))
        self.all_rates.append(float(rate))
        w = self.run.collapse_window
        for ev in self.events:
            if ev["rate_after"] is None and len(self.all_rates) - ev["batch"] >= w:
                ev["rate_after"] = float(np.mean(self.all_rates[ev["batch"]:ev["batch"] + w]))

    def due(self, health, guard_on: bool) -> bool:
        r = self.run
        if len(self.events) >= r.max_collapse_restarts or len(self.rates) < r.collapse_window:
            return False
        if float(np.mean(self.rates[-r.collapse_window:])) >= r.collapse_rate:
            return False
        if guard_on and not health.gave_up and health.events and health.events[-1]["rate_after"] is None:
            return False         # the guard's last reset is still being measured
        return True

    def record(self, batch, seconds, cpu, work, seed, attempts, unique):
        w = self.run.collapse_window
        self.events.append(dict(batch=batch, seconds=round(seconds, 3), cpu_seconds=round(cpu, 3),
                                work=int(work), attempts=attempts, unique=unique, seed=seed,
                                rate_before=float(np.mean(self.rates[-w:])), rate_after=None))
        self.rates = []

    def summary(self) -> list:
        out = []
        for ev in self.events:
            ev = dict(ev)
            if ev["rate_after"] is None:
                after = self.all_rates[ev["batch"]:]
                ev["rate_after"] = float(np.mean(after)) if after else None
                ev["rate_after_batches"] = len(after)
            out.append(ev)
        return out


# 0.13.4 timers: the section that follows each 0.13.3 stage of a batch.
_NEXT_STAGE = {"sample": "evaluate", "evaluate": "promote", "promote": "rewards", "rewards": "update",
               "update": "train_promote", "train_promote": "diagnostics", "diagnostics": "diagnostics"}


def _budget_reason(ctx) -> str:
    p = ctx.config.progressive
    if (p.enabled and p.max_solver_evaluations is not None
            and ctx.work() >= (1.0 - ctx.reserve) * p.max_solver_evaluations):
        return "work"
    return "wall_time"


def _discover_guided(engine, X, y, config):
    import random

    from nsr_engine import export_guard, run_state

    require_sympy()
    from nsr_engine.discovery import prepare
    from nsr_engine.recorder import CandidateRecorder

    run_timers, run_clock = timers.TIMERS.snapshot(), time.perf_counter()
    run_cpu = time.process_time()
    timers.TIMERS.push("setup")      # until the first restart starts sampling

    X, matrix, y, features = prepare(engine, X, y)
    ctx = Context(engine, config, X, matrix, y, features)
    lib = engine._library(features, torch.device("cpu"))
    prof = profile(ctx.raw_arrays, y)
    if config.recorder.enabled:
        ctx.recorder = CandidateRecorder(
            path=config.recorder.path, max_records=config.recorder.max_records,
            header=dict(features=features, columns=list(X.columns), data_fingerprint=ctx.data_fp,
                        config=config.to_dict(), config_fingerprint=config.fingerprint(),
                        seed=engine.random_state, pow_domain=engine.pow_domain,
                        scales=dict(ctx.x_scale, target=ctx.y_scale)),
            rows=dict(X=matrix, y=y) if config.recorder.store_rows else None)
    d, e = config.domain, config.exploration
    v_out = len(lib.vocab) - 1
    forbidden = None
    if d.enabled and d.drop_constant_features:
        const = {k for k, v in prof["features"].items() if v["constant"]}
        if const and len(const) < len(features):
            forbidden = [lib.vocab[i] in const for i in range(v_out)]
    fit_matrix = None
    sep = config.separation
    targeted = config.decomposition.enabled or sep.enabled
    if config.context.enabled or targeted:
        fit_matrix = np.column_stack([ctx.arrays[k] for k in features])
    z = med = scale = None
    if targeted:
        med = np.median(fit_matrix, 0)
        scale = np.array([robust_scale(c) for c in fit_matrix.T])
        z = np.arcsinh((fit_matrix - med) / scale)
    if sep.enabled and not sep.separate:
        # LOG_ROOT alone needs no tensors: no analysis, no separation work.
        ctx.separation = SeparationEnv(sep, None, features, seed=engine.random_state,
                                       log_sign=ctx.sign)
    elif sep.enabled:
        from nsr_engine.separable import analyze as separability

        t_sep = time.perf_counter()
        active = [k for k in features if np.ptp(ctx.arrays[k]) > 0]
        with section("analysis"):
            analysis = separability(ctx.arrays, ctx.y, active, sep, seed=engine.random_state,
                                    objective=ctx.objective)
        analysis.report["seconds"] = time.perf_counter() - t_sep
        ctx.separation = SeparationEnv(sep, analysis if analysis.y_tensor is not None else None,
                                       features, seed=engine.random_state, log_sign=ctx.sign)
        ctx.separation.counter["als_cells"] = analysis.report.get("work", {}).get("als_cells", 0)
    if ctx.separation is not None:
        ctx.separation.throughput = config.throughput if config.throughput.enabled else None
    cache: dict[tuple, Entry] = {}
    seen_fp: Counter = Counter()
    history, attempts = [], 0
    stats = ctx.stats
    stats.extra.update({k: 0 for k in _WORK_KEYS})
    rng = np.random.default_rng(engine.random_state)
    operators = set(engine.binary_ops) | set(engine.unary_ops)
    engine.discovery_stats_ = dict(history=history, invalid=Counter())
    if ctx.separation is not None and sep.separate:
        engine.discovery_stats_["separability"] = analysis.report
    restarts = e.restarts if e.enabled else 1
    iteration = 0
    stop = False
    ctx.searching = True
    health = _Health(sep, policy=None)
    p_cfg = config.progressive
    credit = (_DelayedCredit(sep) if sep.enabled and sep.delayed_credit_weight > 0
              and p_cfg.enabled and p_cfg.train_promote_every > 0 else None)
    # 0.13.3 run options. None of them draws from a random stream or changes
    # a decision of the search; resume restores every stream exactly.
    run = config.run
    refusals = export_guard.snapshot()
    refusals_by_source = dict(export_guard.BY_SOURCE)
    memory = run_state.MemoryGuard(run.max_memory_mb)
    stop_reason = None
    resumed = None
    start_restart = start_local = 0
    if run.resume_from:
        resumed = run_state.read_state(run.resume_from, engine)
        if (resumed["config_fingerprint"] != config.fingerprint()
                or resumed["data_fingerprint"] != ctx.data_fp):
            raise ValueError("resume_from: the checkpoint is of another configuration or data set")
        ctx = resumed["ctx"]
        ctx.engine, ctx.config = engine, config
        for name in _ENGINE_STATE:
            setattr(engine, name, resumed["engine"][name])
        loc = resumed["locals"]
        cache, seen_fp, history, attempts = loc["cache"], loc["seen_fp"], loc["history"], loc["attempts"]
        rng, iteration, health, credit = loc["rng"], loc["iteration"], loc["health"], loc["credit"]
        stats = ctx.stats
        refusals = export_guard.Counter(export_guard.snapshot())
        refusals.subtract(loc["refusals_total"])
        start_restart, start_local = loc["restart"], resumed["next_local"]
        if "analysis" in resumed:
            analysis = resumed["analysis"]
        # Elapsed time carries over: wall budgets and ``seconds`` continue.
        ctx.started = time.perf_counter() - resumed["elapsed"]
        if ctx.deadline is not None:
            ctx.deadline = ctx.started + config.progressive.max_wall_seconds
        torch.set_rng_state(resumed["torch_rng"])
        np.random.set_state(resumed["numpy_rng"])
        random.setstate(resumed["python_rng"])
        engine.discovery_stats_["resumed"] = dict(batches=len(history), elapsed=resumed["elapsed"])
    # 0.13.5: restart on collapse, and the novelty counts of the current policy.
    watch = _CollapseWatch(run) if run.restart_on_collapse else None
    novelty_base = None
    if resumed is not None:
        watch = resumed["locals"].get("watch", watch)
        novelty_base = resumed["locals"].get("novelty_base")
    checkpoints = dict(count=0, seconds=0.0, last=time.perf_counter())
    # 0.13.6 Stage 5: caller caps (None unless more than the single cap
    # max_nodes) and the gap-target record.
    caps, cap_shares = _size_caps(engine, run)
    gaps = [] if sep.enabled and sep.gap_targets > 0 else None
    cap_counts = Counter()
    inline = dict(work=0, events=0, polished=0, improved=0, budget_stops=0, gains=[], done={})
    if resumed is not None:
        inline = resumed["locals"].get("inline", inline)
        gaps = resumed["locals"].get("gaps", gaps)
        cap_counts = resumed["locals"].get("cap_counts", cap_counts)
    restart = policy = generator = optimizer = buffer = entropy_weight = rolling = None

    def checkpoint(next_local=None, final=False):
        state = None
        if not final:
            state = dict(
                config_fingerprint=config.fingerprint(), data_fingerprint=ctx.data_fp, ctx=ctx,
                engine={name: getattr(engine, name, None) for name in _ENGINE_STATE},
                next_local=next_local, elapsed=time.perf_counter() - ctx.started,
                torch_rng=torch.get_rng_state(), numpy_rng=np.random.get_state(),
                python_rng=random.getstate(),
                locals=dict(cache=cache, seen_fp=seen_fp, history=history, attempts=attempts, rng=rng,
                            iteration=iteration, restart=restart, health=health, credit=credit,
                            policy=policy, generator=generator, optimizer=optimizer, buffer=buffer,
                            entropy_weight=entropy_weight, rolling=rolling,
                            watch=watch, novelty_base=novelty_base, gaps=gaps, cap_counts=cap_counts, inline=inline,
                            refusals_total=dict(export_guard.since(refusals))))
            if ctx.separation is not None and sep.separate:
                state["analysis"] = analysis
        points = _archive(x.point for x in cache.values() if x.point is not None)
        readable = dict(
            version=1, final=final, batches=len(history), attempts=attempts, unique=len(cache),
            elapsed=time.perf_counter() - ctx.started, stop_reason=stop_reason,
            peak_rss_mb=run_state.peak_rss_mb(), front=run_state.front_records(points),
            history=history, separability=engine.discovery_stats_.get("separability"),
            diagnostics={k: v for k, v in engine.discovery_stats_.items() if k != "history"},
            config=config.to_dict(), config_fingerprint=config.fingerprint())
        with section("checkpoint"):
            checkpoints["seconds"] += run_state.write_checkpoint(run.checkpoint_path, readable, state,
                                                                 engine)
        checkpoints["count"] += 1
        checkpoints["last"] = time.perf_counter()

    def reward_of(entry, lam):
        error = entry.point.score
        if sep.enabled and sep.training_reward != "objective":
            error = _training_error(ctx, entry, sep.training_reward)
        return -math.log(engine.reward_epsilon + error) - lam * entry.point.complexity
    timers.TIMERS.pop()              # setup
    for restart in range(start_restart, restarts):
        if stop:
            break
        share = (restart + 1) / restarts
        iterations_here = engine.n_iters // restarts + (restart < engine.n_iters % restarts)
        first_local = 0
        if resumed is not None and restart == start_restart:
            loc = resumed["locals"]
            policy, generator, optimizer = loc["policy"], loc["generator"], loc["optimizer"]
            buffer, entropy_weight, rolling = loc["buffer"], loc["entropy_weight"], loc["rolling"]
            engine.policy_ = health.policy = policy
            first_local = start_local
        else:
            with section("setup"):
                (policy, generator, optimizer, buffer, entropy_weight,
                 rolling) = _new_restart(engine, config, lib, features, fit_matrix, ctx, restart, health,
                                         credit)
        for local in range(first_local, iterations_here):
            if memory.check_stop():
                stop, stop_reason = True, "memory"
                break
            if ctx.work_mode and ctx.searching and ctx.wall_exceeded():
                # 0.13.4: the wall clock only as an outer safety stop, at a batch
                # boundary, so the run is a prefix of the same run without it.
                stop, stop_reason = True, "wall_safety"
                break
            count = engine.batch_size
            if engine.unique_budget is not None:
                count = min(count, math.ceil(engine.unique_budget * share) - len(cache))
            if engine.max_attempts is not None:
                count = min(count, math.ceil(engine.max_attempts * share) - attempts)
            if count <= 0 or ctx.out_of_budget():
                stop = ctx.out_of_budget()
                if stop:
                    stop_reason = _budget_reason(ctx)
                elif restart == restarts - 1:
                    stop_reason = ("unique_budget" if engine.unique_budget is not None
                                   and len(cache) >= engine.unique_budget else "attempts")
                break
            batch_refusals = export_guard.snapshot()
            # 0.13.3: wall seconds of the batch by stage (diagnostics only).
            clock = [time.perf_counter()]
            stage_seconds = {}
            # 0.13.4: exclusive timers by stage and sub-stage (diagnostics only).
            depth = len(timers.TIMERS.stack)
            timer_before = timers.TIMERS.snapshot()
            timers.TIMERS.push("sample")

            def lap(name):
                now = time.perf_counter()
                stage_seconds[name] = stage_seconds.get(name, 0.0) + now - clock[0]
                clock[0] = now
                timers.TIMERS.pop()
                timers.TIMERS.push(_NEXT_STAGE[name])
            nodes_before = node_cost.TIMES.copy()
            env = Environment(ctx.arrays, ctx.n, ctx.arity, engine.pow_domain,
                              domain_masks=d.enabled and d.generation_masks,
                              feature_forbidden=forbidden,
                              y=ctx.y if targeted else None, z=z,
                              decomposition=config.decomposition, stats=stats,
                              separation=ctx.separation, z_center=med, z_scale=scale,
                              max_nodes=engine.max_nodes)
            if e.enabled and e.curriculum:
                progress = local / max(1, iterations_here - 1)
                depth = round(e.curriculum_start_depth
                              + (engine.max_depth - e.curriculum_start_depth) * progress)
                full = rng.random(count) < e.curriculum_full_probability
                env.depth_limits = [engine.max_depth if f else min(engine.max_depth, max(1, depth))
                                    for f in full]
            if ctx.separation is not None:
                ctx.separation.batch = iteration
            levels = None
            if sep.enabled and sep.size_targets:
                # 0.13.4: one node budget per sampled row, from its own stream.
                draw = np.random.default_rng([engine.random_state, 7177, iteration])
                levels = draw.integers(len(sep.size_targets), size=count).tolist()
                env.row_budgets = [max(1, int(round(sep.size_targets[k] * engine.max_nodes)))
                                   for k in levels]
            elif caps is not None or gaps is not None:
                # 0.13.6 Stage 5: caller caps (fixed shares) and gap-directed budgets.
                levels, env.row_budgets, gap_info = _episode_budgets(
                    engine, caps, cap_shares, gaps, sep.gap_targets, count, iteration, cache)
                env.cap_min_room = caps is not None
                cap_counts.update(str(caps[k]) if k < len(caps or ()) else "gap" for k in levels)
                if gap_info is not None:
                    gaps.append(dict(batch=iteration, **gap_info))
            trace = policy.sample(count, engine.max_len, engine.max_depth,
                                  engine.search_max_free_consts, generator, env)
            engine.last_trace_ = trace
            lap("sample")
            lam = float(engine.lambda_grid[iteration % len(engine.lambda_grid)])
            for info in env.infos:
                ctx.rejections["generation"]["domain_masked_leaves"] += info.domain_masked
                ctx.rejections["generation"]["domain_unavoidable"] += info.domain_unavoidable
            fresh = []
            fps = []
            memory_hit = False
            # 0.13.5 front credit: the archive's (nodes, error) before this batch.
            snapshot = ([(x.point.complexity, x.point.score) for x in cache.values() if x.point is not None]
                        if sep.enabled and sep.front_credit_weight > 0 else None)
            pending = []      # throughput: (entry, info) fitted as one group

            def book(entry, info):
                if info is not None and info.projected_nodes is not None:
                    _record_nodes(engine, entry, info.projected_nodes, ctx.exported_nodes)
                if entry.reason is not None:
                    engine.discovery_stats_["invalid"][entry.reason] += 1
                if entry.sampled is not None and entry.sampled["separations"]:
                    separated = engine.discovery_stats_.setdefault(
                        "separated", dict(unique=0, valid=0, reasons=Counter()))
                    separated["unique"] += 1
                    separated["valid"] += entry.reason is None
                    if entry.reason is not None:
                        separated["reasons"][entry.reason] += 1
                    engine.discovery_stats_.setdefault("child_losses", []).extend(
                        entry.sampled["child_losses"])

            for i, key in enumerate(trace.tokens):
                if key not in cache and memory.check_stop():
                    memory_hit = True
                    break
                attempts += 1
                if key not in cache:
                    entry = Entry(key, fingerprint(key, ctx.arity), attempts)
                    cache[key] = entry
                    if levels is not None:
                        entry.level = levels[i]
                    info = env.infos[i] if env.infos else None
                    if info is not None and (info.log_root or info.separations):
                        entry.sampled = dict(
                            log_root=info.log_root,
                            **({} if info.log_sign == 1 else dict(log_sign=info.log_sign)),
                            separations=[dict(rank=x.rank, grouping=[list(g) for g in x.grouping])
                                         for x in info.separations],
                            child_losses=[float(v) for v in info.child_losses],
                            log_child_loss=info.log_child_loss,
                            **({} if not info.child_search else dict(child_search=info.child_search)))
                    if config.throughput.enabled:
                        pending.append((entry, info))
                    else:
                        ctx.exported_nodes = None
                        evaluate_new(ctx, entry, info.theta_hints if info is not None else None,
                                     info.linear_slots if info is not None else None,
                                     info.vp_slots if info is not None else None)
                        book(entry, info)
                    fresh.append(entry)
                fps.append(cache[key].fingerprint)
            if pending:
                # 0.13.4: fits as independent tasks (workers), exports in order.
                _evaluate_pending(ctx, pending)
                for entry, info in pending:
                    ctx.exported_nodes = None
                    started = time.perf_counter()
                    if entry.reason is None:
                        try:
                            _export_new(ctx, entry)
                        except _Rejected as exc:
                            entry.reason = str(exc)
                    if entry.reason is not None:
                        entry.point = None
                        _refused_time(ctx, "screen", entry.reason, time.perf_counter() - started
                                      + (entry.report or {}).get("fit_seconds", 0.0))
                    book(entry, info)
            if memory_hit:
                # 0.13.3: stop sampling; the evaluated structures stay in the
                # cache and go to the reserved polish.
                stop, stop_reason = True, "memory"
                timers.unwind(depth)
                break
            lap("evaluate")
            p = config.progressive
            if p.enabled and p.within_batch:
                valid = [x for x in fresh if x.point is not None]
                chosen = choose(valid, _stage_count(len(valid), p.stage_fractions[0], p.stage_min[0])
                                if valid else 0, config, rng)
                promote(ctx, chosen, p.stage_iterations[0], 1)
            lap("promote")
            rewards, base_rewards, novelty, aux_rewards = [], [], [], []
            previous_structures = len(seen_fp)
            for i, (key, fp) in enumerate(zip(trace.tokens, fps)):
                entry = cache[key]
                seen_fp[fp] += 1
                if entry.point is None:
                    rewards.append(-math.inf)
                    base_rewards.append(-math.inf)
                    novelty.append(0.0)
                    continue
                error = entry.point.score
                if sep.enabled and sep.training_reward != "objective":
                    error = _training_error(ctx, entry, sep.training_reward)
                base = -math.log(engine.reward_epsilon + error) - lam * entry.point.complexity
                seen = seen_fp[fp] if novelty_base is None else seen_fp[fp] - novelty_base.get(fp, 0)
                bonus = min(e.novelty_cap, 1 / math.sqrt(max(1, seen))) if e.enabled else 0.0
                base_rewards.append(base)
                novelty.append(bonus)
                aux = 0.0
                if sep.enabled and sep.aux_reward_weight > 0 and env.infos:
                    losses = [v for v in env.infos[i].child_losses if math.isfinite(v)]
                    if losses:
                        # Training signal only; never part of final scoring.
                        aux = sep.aux_reward_weight * -math.log(engine.reward_epsilon + float(np.mean(losses)))
                        aux_rewards.append(aux)
                rewards.append(base + (e.novelty_weight * bonus if e.enabled else 0.0) + aux)
            if snapshot is not None:
                # Training reward only: new structures that improve the front at
                # their size or below earn their log gain (Stage 4).
                new_ids, firsts_entries = {id(x) for x in fresh}, []
                for key in trace.tokens:
                    entry = cache[key]
                    firsts_entries.append(entry if id(entry) in new_ids else None)
                    new_ids.discard(id(entry))      # a repeat within the batch earns nothing
                gains = _front_gains(snapshot, firsts_entries, engine.max_nodes, engine.reward_epsilon)
                for i, g in enumerate(gains):
                    if math.isfinite(rewards[i]):
                        rewards[i] += sep.front_credit_weight * g
                metrics_front = dict(front_gain_mean=float(np.mean(gains)), front_gain_hits=int(sum(g > 0 for g in gains)))
            else:
                metrics_front = None
            replay_trace = None
            if e.enabled and buffer.size and e.replay_batch:
                replay_trace = buffer.sample(e.replay_batch, rng)
            extra_terms = health.loss_terms(env) if sep.enabled else None
            if credit is not None:
                extra_terms = _combine_terms(extra_terms, lambda _replay: credit.terms(policy))
            lap("rewards")
            metrics = _update(engine, policy, optimizer, trace, rewards, entropy_weight,
                              replay_trace, e.replay_weight if e.enabled else 0.0,
                              extra=extra_terms,
                              kinds=health.kinds(env.infos, levels) if sep.enabled and sep.rank_baseline
                              and env.infos else None, levels=levels)
            lap("update")
            if e.enabled and buffer.size:
                band_width = max(1, engine.max_nodes // 4)
                for i, (key, fp, r) in enumerate(zip(trace.tokens, fps, base_rewards)):
                    if math.isfinite(r):
                        buffer.offer(fp, r, cache[key].point.complexity // band_width,
                                     subset(trace, [i]))
            if credit is not None:
                credit.remember(trace, trace.tokens, base_rewards, iteration)
                if (iteration + 1) % p_cfg.train_promote_every == 0 and not ctx.out_of_budget():
                    # 0.13.2: a stage-2 promotion during training; its gains are
                    # credited to the traces that sampled the structures.
                    valid = [x for x in cache.values() if x.point is not None and x.stage < 2]
                    chosen = choose(valid, _stage_count(len(valid), p_cfg.stage_fractions[1],
                                                        p_cfg.stage_min[1]) if valid else 0, config, rng)
                    before = {id(x): reward_of(x, lam) for x in chosen}
                    promote(ctx, chosen, p_cfg.stage_iterations[min(1, len(p_cfg.stage_iterations) - 1)], 2)
                    credit.stats["promotions"] += 1
                    credit.stats["promoted"] += len(chosen)
                    for x in chosen:
                        if x.point is None:
                            continue
                        delta = reward_of(x, lam) - before[id(x)]
                        if delta > 0:
                            credit.stats["improved"] += 1
                            credit.credit(x.key, delta, iteration)
                            if e.enabled and buffer.size and x.key in credit.store:
                                # The replay buffer keeps the improved reward too.
                                buffer.offer(x.fingerprint, reward_of(x, lam),
                                             x.point.complexity // max(1, engine.max_nodes // 4),
                                             credit.trace(x.key))
                    metrics["delayed_credit"] = dict(credit.stats)
            if run.inline_polish > 0 and (iteration + 1) % run.inline_polish_every == 0:
                # 0.13.6 Stage 4: after this batch's rewards were used, so they
                # are unchanged; later comparisons see the polished errors.
                with section("inline_polish"):
                    metrics["inline_polish"] = _inline_polish(ctx, cache, config, caps, inline)
            lap("train_promote")
            # Diversity and collapse diagnostics.
            n = len(trace.tokens)
            new_structures = len(seen_fp) - previous_structures
            controller = [dd for dd in trace.decisions if dd.controller and not getattr(dd, "head", 0)]
            ctrl_actions = torch.cat([dd.action for dd in controller]) if controller else torch.zeros(0)
            sizes = [len(t) for t in trace.tokens]
            metrics.update(
                attempts=attempts, unique=len(cache), restart=restart, **{"lambda": lam},
                distinct_prefix_rate=len(set(trace.tokens)) / n,
                new_prefix_rate=len(fresh) / n,
                distinct_structure_rate=len(set(fps)) / n,
                new_structure_rate=new_structures / n,
                valid_fraction=sum(1 for r in rewards if math.isfinite(r)) / n,
                operator_entropy_bits=_entropy_bits(trace.tokens, operators),
                delegation_frequency=float((ctrl_actions == policy.defer).float().mean())
                if len(ctrl_actions) else 0.0,
                decomposition_frequency=float(((ctrl_actions > policy.defer)
                                               & (ctrl_actions <= policy.defer + len(policy.decomp_actions)))
                                              .float().mean()) if len(ctrl_actions) else 0.0,
                size_mean=float(np.mean(sizes)), size_max=int(max(sizes)),
                size_quartiles=[float(q) for q in np.quantile(sizes, [.25, .5, .75])],
                entropy_weight=entropy_weight, novelty_mean=float(np.mean(novelty)),
                replay_size=len(buffer.items), solver_work=ctx.work(),
                seconds=time.perf_counter() - ctx.started,
                # 0.13.4: CPU seconds of this process since the fit began (not
                # carried over a resume); less sensitive to other load than wall.
                cpu_seconds=round(time.process_time() - run_cpu, 3),
                invalid=dict(engine.discovery_stats_["invalid"]),
            )
            if metrics_front is not None:
                metrics.update(metrics_front)
            batch_refused = export_guard.since(batch_refusals)
            if batch_refused:
                metrics["export_refusals"] = batch_refused
            lap("diagnostics")
            stage_seconds.update({f"nodes_{k}": v - nodes_before.get(k, 0.0)
                                  for k, v in node_cost.TIMES.items() if v - nodes_before.get(k, 0.0)})
            metrics["stage_seconds"] = {k: round(v, 4) for k, v in stage_seconds.items()}
            if sep.enabled:
                infos = env.infos or []
                metrics.update(
                    log_root_rate=float(np.mean([x.log_root for x in infos])) if infos else 0.0,
                    separation_rate=float(np.mean([bool(x.separations) for x in infos])) if infos else 0.0,
                    rank_counts=dict(Counter(f"{'log' if x.log_root else 'y'}:r{x.separations[0].rank}"
                                             f"g{len(x.separations[0].grouping)}"
                                             for x in infos if x.separations)),
                    separation_ranks=dict(Counter(str(s.rank) for x in infos for s in x.separations)),
                    separation_groups=dict(Counter(str(len(s.grouping)) for x in infos
                                                   for s in x.separations)),
                    aux_reward_mean=float(np.mean(aux_rewards)) if aux_rewards else 0.0,
                    separation_work=ctx.separation_work(),
                )
                if trace.extra and trace.extra.get("head_entropy"):
                    metrics["head_entropy"] = {k: float(v) for k, v in trace.extra["head_entropy"].items()}
                if sep.training_reward != "objective":
                    metrics["training_reward"] = sep.training_reward
                if sep.child_search:
                    metrics["child_search"] = _child_search_metrics(env, ctx.separation)
                if sep.node_budget:
                    # Cumulative node-budget counters of the sampler (0.13.2).
                    counter = ctx.separation.counter
                    metrics["node_budget"] = {k: counter.get(k, 0) for k in (
                        "node_decisions", "node_binds", "node_masked_steps", "node_corrections",
                        "node_correction_sum", "node_overruns")}
                if sep.collapse_new_rate > 0 and optimizer is not None:
                    if health.collapsed(metrics["new_structure_rate"]):
                        heads = health.restart_heads_for(metrics.get("head_entropy"))
                        if heads is None or heads:
                            if heads is None:
                                policy.restart_heads(engine.random_state + 104729 * (health.restarts + 1))
                            else:
                                policy.restart_heads(engine.random_state + 104729 * (health.restarts + 1),
                                                     heads)
                            optimizer = torch.optim.Adam(policy.parameters(), lr=engine.lr)
                            health.restarts += 1
                            health.record_restart(heads, metrics["new_structure_rate"])
                            metrics["head_restart"] = heads if heads is not None else True
                    metrics["head_restarts"] = health.restarts
            if e.enabled and e.adaptive_entropy:
                rolling.append(metrics["new_structure_rate"])
                mean = float(np.mean(rolling))
                if mean < e.low_novelty:
                    entropy_weight = min(e.entropy_max, entropy_weight * e.entropy_factor)
                elif mean > e.high_novelty:
                    entropy_weight = max(e.entropy_min, entropy_weight / e.entropy_factor)
                metrics["rolling_new_structure_rate"] = mean
            if watch is not None:
                watch.offer(metrics["new_structure_rate"])
                guard_on = sep.enabled and sep.collapse_new_rate > 0 and optimizer is not None
                if watch.due(health, guard_on) and not ctx.out_of_budget():
                    # 0.13.5 Stage 1: a fresh policy and generator on the remaining
                    # budget; the archive, front and every fit and CP cache stay.
                    seed = _collapse_seed(engine.random_state, len(watch.events) + 1)
                    watch.record(iteration + 1, time.perf_counter() - ctx.started,
                                 time.process_time() - run_cpu, ctx.work(), seed, attempts, len(cache))
                    with section("setup"):
                        (policy, generator, optimizer, buffer, entropy_weight,
                         rolling) = _new_restart(engine, config, lib, features, fit_matrix, ctx, restart,
                                                 health, credit, seed=seed)
                    # Credit baselines and the guard's streak start again.
                    health.baselines.clear()
                    health.rank_baselines.clear()
                    health.streak, health.gave_up, health.last = 0, False, None
                    novelty_base = Counter(seen_fp)
                    metrics["collapse_restart"] = len(watch.events)
                metrics["collapse_restarts"] = len(watch.events)
            metrics["memory_mb"] = round(memory.sample(), 1)
            timers.unwind(depth)
            metrics["timers"] = timers.table(timers.since(timer_before))
            history.append(metrics)
            if engine.on_iteration is not None:
                engine.on_iteration(engine, iteration, metrics.copy())
            iteration += 1
            if run.checkpoint_path and (
                    (run.checkpoint_every and iteration % run.checkpoint_every == 0)
                    or (run.checkpoint_minutes and time.perf_counter() - checkpoints["last"]
                        >= 60 * run.checkpoint_minutes)):
                checkpoint(local + 1)
    if stop_reason is None:
        stop_reason = "batches"

    entries = list(cache.values())
    p = config.progressive
    ctx.searching = False
    polish_started = time.perf_counter()
    polish_work = ctx.work()
    gain_levels = _gain_levels(engine.max_nodes, caps)
    best_before = _best_by_level(entries, gain_levels)
    timers.TIMERS.push("polish")
    if p.enabled:
        first = 1 if p.within_batch else 0
        for k in range(first, len(p.stage_iterations)):
            valid = [x for x in entries if x.point is not None]
            chosen = choose(valid, _stage_count(len(valid), p.stage_fractions[k], p.stage_min[k]),
                            config, rng)
            promote(ctx, chosen, p.stage_iterations[k], k + 1)
    polish = dict(seconds=time.perf_counter() - polish_started, work=ctx.work() - polish_work)
    # 0.13.6: the final polish's gain per size level (best fitting-row error
    # at <= the level before and after it; reporting only).
    best_after = _best_by_level(entries, gain_levels)
    polish["gains"] = {str(k): dict(before=best_before[k], after=best_after[k],
                                    log_gain=(math.log(best_before[k] / best_after[k])
                                              if best_before[k] and best_after[k] else None))
                       for k in gain_levels if best_before[k] is not None and best_after[k] is not None}
    if ctx.bounded_polish:
        polish.update(bounded=True, wall_limit=p.max_wall_seconds,
                      ended_at=round(time.perf_counter() - ctx.started, 3),
                      budget_stops=int(ctx.rejections["promotion"].get("budget", 0)))
    if ctx.reserve:
        polish.update(reserve=ctx.reserve,
                      reserved_seconds=None if p.max_wall_seconds is None else ctx.reserve * p.max_wall_seconds,
                      reserved_work=None if p.max_solver_evaluations is None
                      else ctx.reserve * p.max_solver_evaluations)
    points = _archive(x.point for x in entries if x.point is not None)
    if not p.enabled and engine.refine_constants:
        points = _baseline_refine(ctx, cache, points)
    points = _rebuild_expressions(points)
    timers.TIMERS.pop()
    timers.TIMERS.push("report")     # until the timer table is taken
    # 0.13.4 Stage 4b: checks of the returned formulas, after the search.
    front_checks = {}
    fr = config.front
    if fr.edge_check or fr.round_digits is not None or fr.print_digits is not None:
        from nsr_engine import front_checks as checks
        from nsr_engine.freeconst import FitStats

        # Counted apart from the search's work (ctx.stats is restored).
        search_stats, ctx.stats = ctx.stats, FitStats()
        try:
            if fr.edge_check:
                front_checks["edge"] = checks.check_edges(ctx, points, cache, fr)
            if fr.round_digits is not None:
                points, front_checks["rounding"] = checks.round_points(ctx, points, cache, fr)
            if fr.print_digits is not None:
                # 0.13.6 Stage 6: a printed version of every point, the point unchanged.
                # Not bounded by the wall limit (it follows the polish); its
                # seconds are reported in front_checks["printed"].
                front_checks["printed"] = checks.printed_versions(ctx, points, cache, fr)
            front_checks["work"] = {k: ctx.stats.extra.get(k, 0) for k in _WORK_KEYS}
        finally:
            ctx.stats = search_stats
    # 0.13.4: every returned point carries the record of its search (one shared
    # dict), so it can be refitted and re-exported the same way (refit_point).
    from nsr_engine.refit import search_record

    record = search_record(engine, config, ctx.data_fp, X.columns)
    for point in points:
        point.provenance = dict(point.provenance or {}, search=record)
    for point in points:
        point.n_const_fits, point.const_fit_seconds = stats.n_fits, stats.seconds
    if ctx.recorder is not None:
        ctx.recorder.close()
    valid = sum(1 for x in entries if x.point is not None)
    timers.TIMERS.pop()              # report
    if front_checks:
        engine.discovery_stats_["front_checks"] = front_checks
    engine.discovery_stats_.update(
        attempts=attempts, unique=len(cache), cache_hits=attempts - len(cache),
        unique_structures=len({x.fingerprint for x in entries}), valid_unique=valid,
        rejections={k: dict(v) for k, v in ctx.rejections.items()},
        recovered_starts=ctx.recovered_starts, profile=prof,
        start_families={k: dict(v) for k, v in ctx.start_families.items()}, polish=polish,
        **({} if not health.events and not health.suppressed else dict(
            head_restart_events=health.events, head_restarts_suppressed=dict(health.suppressed),
            head_restarts_gave_up=health.gave_up)),
        **({} if credit is None else dict(delayed_credit=dict(credit.stats))),
        **({} if watch is None else dict(collapse_restarts=watch.summary())),
        **({} if not hasattr(ctx, "export_cache_stats") else dict(export_cache=dict(
            ctx.export_cache_stats, size=len(ctx.export_cache)))),
        **({} if ctx.separation is None or not ctx.separation.counter.get("child_lp_fits") else dict(
            child_lp={k: ctx.separation.counter.get(k, 0) for k in (
                "child_lp_fits", "child_lp_calls", "child_lp_seconds", "child_slp_seconds",
                "child_halving_groups", "child_halving_stopped", "child_warm_lps", "child_fit_fits",
                "child_fit_lp_calls", "child_fit_lp_seconds", "child_fit_rows")})),
        **({} if ctx.separation is None else dict(separation_counters={
            k: (dict(v) if isinstance(v, dict) else v) for k, v in ctx.separation.counter.items()})),
        **({} if ctx.separation is None or not sep.child_search else dict(
            child_cache={k: ctx.separation.counter.get(k, 0) for k in (
                "child_cache_offers", "child_cache_wins", "child_cache_duplicates",
                "child_cache_skipped")})),
        **({} if caps is None else dict(size_caps=dict(
            caps=list(caps), shares=list(cap_shares), episodes=dict(cap_counts),
            best={str(c): min((x.point.score for x in entries if x.point is not None
                               and x.point.complexity <= c), default=None) for c in caps}))),
        **({} if not run.inline_polish else dict(inline_polish={k: v for k, v in inline.items() if k != "done"})),
        **({} if gaps is None else dict(gap_targets=dict(
            episodes=sum(len(g["budgets"]) for g in gaps), batches=gaps))),
        invalid_causes=dict(nonfinite=stats.extra.get("invalid_nonfinite", 0),
                            refused=stats.extra.get("invalid_refused", 0),
                            dead_structures=stats.extra.get("dead_structures", 0),
                            dead_skipped_starts=stats.extra.get("dead_skipped_starts", 0),
                            no_finite_start=dict(ctx.start_families["no_finite_start"]),
                            range_refusals=stats.extra.get("range_refusals", 0),
                            range_recovered=stats.extra.get("range_recovered", 0)),
        export_resettled=stats.extra.get("export_resettled", 0),
        recorder=None if ctx.recorder is None else ctx.recorder.summary(),
        # 0.13.3: why sampling stopped, the process's peak resident memory and
        # the exports refused (by reason) in this run.
        stop_reason=stop_reason, peak_rss_mb=round(run_state.peak_rss_mb(), 1),
        peak_memory_mb=round(memory.highest, 1),
        export_refusals=export_guard.since(refusals),
        export_refusals_by_source={k: v - refusals_by_source.get(k, 0) for k, v in export_guard.BY_SOURCE.items()
                                   if v - refusals_by_source.get(k, 0)},
        # 0.13.4: exclusive seconds by stage of this fit (``other``: outside
        # every section), and by full section path.
        # 0.13.4: export-guard refusals by stage (prefit: before any fit, export:
        # the screen export, promotion: a promotion's export), the seconds spent
        # on refused candidates, invalid starts per unique structure and the
        # Stage-2 range-check counters.
        refused=dict(
            by_stage={stage: {k: v for k, v in ctx.rejections[stage].items() if k in _REFUSAL_REASONS}
                      for stage in ("prefit", "export", "promotion")},
            seconds={k: round(v, 3) for k, v in ctx.refused.items() if not k.endswith("_count")},
            counts={k: v for k, v in ctx.refused.items() if k.endswith("_count")},
            invalid_starts_per_unique=round(stats.extra.get("invalid_starts", 0) / max(1, len(cache)), 3),
            checks={k: stats.extra.get(k, 0) for k in ("range_starts", "range_trials", "range_proposals",
                                                         "skipped_starts", "halving_groups",
                                                         "halving_stopped")}),
        timers=dict(table=timers.table(timers.since(run_timers), time.perf_counter() - run_clock),
                    paths={k: round(v, 3) for k, v in sorted(timers.since(run_timers).items())}),
        **({} if not memory.checks else dict(memory=dict(limit_mb=run.max_memory_mb,
                                                         checks=memory.checks,
                                                         highest_mb=round(memory.highest, 1)))),
        **({} if not run.checkpoint_path else dict(checkpoints=dict(
            count=checkpoints["count"] + 1, seconds=checkpoints["seconds"]))),
    )
    engine.discovery_stats_["front_by_size"] = _front_by_size(engine, config, points, entries)
    engine.discovery_report_ = dict(
        config=config.to_dict(), config_fingerprint=config.fingerprint(),
        data_fingerprint=ctx.data_fp, wall_seconds=time.perf_counter() - ctx.started,
        budgets=dict(max_attempts=engine.max_attempts, unique_budget=engine.unique_budget,
                     n_iters=engine.n_iters, max_solver_evaluations=p.max_solver_evaluations,
                     max_wall_seconds=p.max_wall_seconds),
        actual=dict(attempts=attempts, unique=len(cache), valid_unique=valid, batches=len(history),
                    fits=stats.n_fits, solver_seconds=stats.seconds,
                    work={k: stats.extra.get(k, 0) for k in _WORK_KEYS}, solver_work=ctx.work()),
        stages=Counter(x.stage for x in entries if x.point is not None),
    )
    reason = None
    if not points:
        reason = (f"no eligible expression in {attempts} attempts within max_nodes="
                  f"{engine.max_nodes}: {dict(engine.discovery_stats_['invalid'])}")
    front = ParetoFront(points, empty_reason=reason)
    engine._save_front(front, X, y)
    if run.checkpoint_path:
        checkpoint(final=True)
    return front


def _inline_polish(ctx: Context, cache, config, caps, state) -> dict:
    """0.13.6 Stage 4: polish the archive's best point within each size level.

    Levels: the deciles of ``max_nodes`` and the caller's caps. Each chosen
    entry (once per set of constants) gets the final polish's last stage
    (``progressive.stage_iterations[-1]`` steps) on all fitting rows, while
    the work spent on inline polish stays within ``run.inline_polish`` of the
    run's work so far (work units: deterministic under ``budget_mode="work"``).
    """
    engine, p = ctx.engine, config.progressive
    share = config.run.inline_polish
    max_nodes = engine.max_nodes
    levels = sorted({max(1, int(round(k / 10 * max_nodes))) for k in range(1, 11)} | set(caps or ()))
    pool = [x for x in cache.values() if x.point is not None and x.state is not None
            and x.program is not None and x.program.n_params]
    chosen, seen = [], set()
    for level in levels:
        inside = [x for x in pool if x.point.complexity <= level]
        if not inside:
            continue
        best = min(inside, key=lambda x: (x.point.score, x.point.complexity, x.key))
        if id(best) in seen:
            continue
        seen.add(id(best))
        mark = np.asarray(best.state.theta, dtype=np.float64).tobytes()
        if state["done"].get(best.key) == mark:
            continue                    # already polished at these constants
        chosen.append(best)
    state["events"] += 1
    record = dict(levels=len(levels), chosen=len(chosen), polished=0, improved=0)
    stage = len(p.stage_iterations)
    for entry in chosen:
        if state["work"] >= share * ctx.work():
            state["budget_stops"] += 1
            record["budget_stop"] = True
            break
        before_work, before = ctx.work(), entry.point.score
        promote(ctx, [entry], p.stage_iterations[-1], stage, full=True)
        state["work"] += ctx.work() - before_work
        state["polished"] += 1
        record["polished"] += 1
        state["done"][entry.key] = np.asarray(entry.state.theta, dtype=np.float64).tobytes()
        if entry.point is not None and entry.point.score < before:
            state["improved"] += 1
            record["improved"] += 1
            gain = float(math.log(before / entry.point.score)) if entry.point.score > 0 else None
            state["gains"].append(dict(nodes=int(entry.point.complexity), before=float(before),
                                       after=float(entry.point.score), log_gain=gain))
    record["work"] = state["work"]
    return record


def _gain_levels(max_nodes, caps):
    """Size levels of the final-polish gain report: 0.4/0.5/0.6/1.0 x max_nodes and the caps."""
    return sorted({max(1, int(round(f * max_nodes))) for f in (0.4, 0.5, 0.6, 1.0)} | set(caps or ()))


def _best_by_level(entries, levels):
    out = {}
    for level in levels:
        scores = [x.point.score for x in entries if x.point is not None and x.point.complexity <= level
                  and np.isfinite(x.point.score)]
        out[level] = float(min(scores)) if scores else None
    return out


def _size_caps(engine, run):
    """0.13.6: the caller's caps and shares, or ``(None, None)`` when only ``max_nodes``."""
    if run.size_caps is None:
        return None, None
    caps = tuple(int(c) for c in run.size_caps)
    if max(caps) != engine.max_nodes:
        raise ValueError("run.size_caps: the largest cap must equal max_nodes")
    if caps == (engine.max_nodes,):
        return None, None          # one cap, max_nodes: the run without the option
    shares = tuple(float(v) for v in run.size_cap_shares) if run.size_cap_shares else (1.0,) * len(caps)
    total = sum(shares)
    return caps, tuple(v / total for v in shares)


def _apportion(shares, count) -> list:
    """Episodes per share for ``count`` episodes (largest remainder, ties in order)."""
    raw = [s * count for s in shares]
    out = [int(math.floor(v)) for v in raw]
    rest = sorted(range(len(raw)), key=lambda k: (-(raw[k] - out[k]), k))
    for k in rest[:count - sum(out)]:
        out[k] += 1
    return out


def front_gaps(points, max_size: int) -> list:
    """0.13.6: the front's gaps, largest first.

    ``points`` are (nodes, error) pairs. The front is the points that no
    smaller-or-equal point beats. For each pair of neighbouring front points
    ``(a, b)`` with ``b`` at most ``max_size`` nodes and at least two nodes
    apart, the gap's score is the drop in log error per node of distance,
    ``(log e_a - log e_b) / (n_b - n_a)``. Returns ``(score, n_a, n_b)``.
    """
    front, best = [], math.inf
    for nodes, error in sorted(points):
        if error < best and math.isfinite(error) and error > 0:
            front.append((int(nodes), float(error)))
            best = error
    out = []
    for (na, ea), (nb, eb) in zip(front, front[1:]):
        if nb <= max_size and nb - na >= 2:
            out.append(((math.log(ea) - math.log(eb)) / (nb - na), na, nb))
    return sorted(out, key=lambda g: (-g[0], g[1]))


_GAP_TOP = 3     # gap episodes draw among this many largest gaps


def _episode_budgets(engine, caps, shares, gaps, gap_share, count, iteration, cache):
    """0.13.6 Stage 5: (levels, node budgets, gap record) of one batch's episodes.

    Cap episodes: the caller's shares, apportioned per batch (within one
    episode of the share) and placed in rows by a stream of their own. Gap
    episodes (``gap_share``): a budget drawn uniformly inside one of the
    current front's ``_GAP_TOP`` largest gaps; their level is the last one,
    so they are compared with each other only.
    """
    draw = np.random.default_rng([engine.random_state, 7181, iteration])
    caps = caps or (engine.max_nodes,)
    shares = shares or (1.0,)
    n_gap, info = 0, None
    found = []
    if gaps is not None:
        points = [(x.point.complexity, x.point.score) for x in cache.values() if x.point is not None]
        found = front_gaps(points, max(caps))[:_GAP_TOP]
        if found:
            n_gap = int(round(gap_share * count))
    counts = _apportion(shares, count - n_gap)
    levels = [k for k, c in enumerate(counts) for _ in range(c)]
    budgets = [caps[k] for k in levels]
    picks = []
    for _ in range(n_gap):
        score, na, nb = found[int(draw.integers(len(found)))]
        b = int(draw.integers(na + 1, nb))       # strictly inside the gap
        picks.append(b)
        levels.append(len(caps))
        budgets.append(b)
    order = draw.permutation(len(levels))
    levels = [int(levels[k]) for k in order]
    budgets = [int(budgets[k]) for k in order]
    if gaps is not None:
        info = dict(gaps=[dict(score=round(g[0], 6), low=g[1], high=g[2]) for g in found],
                    budgets=picks)
    return levels, budgets, info


_SIZE_FRACTIONS = (0.4, 0.6, 0.8, 1.0)


def _front_by_size(engine, config, points, entries) -> dict:
    """0.13.4: the front by node budget, and the episodes of each size-target level.

    For each fraction of ``max_nodes`` (the size targets, or 0.4/0.6/0.8/1.0):
    the number of front points within that budget and the best fitting-row
    error among them. With size targets, also the structures first sampled
    at each level and how many were valid.
    """
    sep = config.separation
    fractions = tuple(sep.size_targets) if sep.enabled and sep.size_targets else _SIZE_FRACTIONS
    out = []
    for k, f in enumerate(fractions):
        budget = max(1, int(round(f * engine.max_nodes)))
        inside = [p for p in points if p.complexity <= budget]
        row = dict(fraction=f, budget=budget, front_points=len(inside),
                   best_error=min((p.score for p in inside), default=None))
        if sep.enabled and sep.size_targets:
            mine = [x for x in entries if x.level == k]
            valid = [x for x in mine if x.point is not None]
            row.update(sampled=len(mine), valid=len(valid),
                       mean_nodes=float(np.mean([x.point.complexity for x in valid])) if valid else None)
        out.append(row)
    # 0.13.5: the front by size decile of max_nodes, and the best error within
    # 0.5 and 0.6 x max_nodes (reported for every guided fit).
    deciles = []
    for k in range(1, 11):
        budget = max(1, int(round(k / 10 * engine.max_nodes)))
        inside = [p for p in points if p.complexity <= budget]
        deciles.append(dict(fraction=k / 10, budget=budget, front_points=len(inside),
                            best_error=min((p.score for p in inside), default=None)))
    best_at = {}
    for f in (0.5, 0.6):
        budget = max(1, int(round(f * engine.max_nodes)))
        best_at[str(f)] = min((p.score for p in points if p.complexity <= budget), default=None)
    return dict(levels=out, deciles=deciles, best_at=best_at)


def _front_gains(snapshot, entries, max_nodes: int, eps: float = 1e-12) -> list:
    """0.13.5 front credit: each entry's improvement of the front at its size or below.

    ``snapshot`` is the archive's (nodes, error) pairs before the batch. The
    gain of a valid entry of size ``s`` and error ``e`` is
    ``max(0, log((b(s) + eps) / (e + eps)))`` (``eps``: ``reward_epsilon``), where ``b(s)`` is the best error of the
    snapshot within ``s`` nodes, or, when no point is that small, the error
    of its smallest point (the next point of the front). It is 0 on an empty
    snapshot, for invalid entries and for anything already in the archive.
    """
    best = [math.inf] * (max_nodes + 2)
    smallest = None
    for nodes, error in snapshot:
        k = min(max(int(nodes), 0), max_nodes + 1)
        best[k] = min(best[k], error)
        if smallest is None or (nodes, error) < smallest:
            smallest = (nodes, error)
    for k in range(1, len(best)):
        best[k] = min(best[k], best[k - 1])
    out = []
    for entry in entries:
        if entry is None or entry.point is None or smallest is None:
            out.append(0.0)
            continue
        s = min(max(int(entry.point.complexity), 0), max_nodes + 1)
        ref = best[s] if math.isfinite(best[s]) else smallest[1]
        e = float(entry.point.score)
        out.append(max(0.0, math.log((ref + eps) / (e + eps))) if math.isfinite(ref) and math.isfinite(e)
                   else 0.0)
    return out


def _baseline_refine(ctx: Context, cache, points):
    """0.11.0 archive refit: more evaluations for archive members only."""
    engine = ctx.engine
    out = list(points)
    for p in points:
        if not 0 < p.n_free_consts <= engine.refine_max_free_consts or p.score == 0:
            continue
        entry = cache[p.provenance["prefix"]]
        starts, _ = _starts(ctx, entry.key, entry.program, None)
        starts.insert(0, np.array(p.theta))
        t0 = time.perf_counter()
        try:
            theta, _, _ = fit_theta(
                entry.program, ctx.arrays, ctx.y, starts=starts, affine=False,
                objective=engine.score_metric, optimizer=engine.const_optimizer,
                constant_fit=engine.constant_fit, max_nfev=engine.refine_max_nfev,
                n_solve=None, active_rows=engine.const_fit_rows, seed=engine.random_state,
                stats=ctx.stats, relative_objective=ctx.objective)
            refit = Entry(entry.key, entry.fingerprint, entry.attempt, entry.program,
                          FitState(np.asarray(theta), 0.0, origin="refine"))
            improved = ctx.point(refit, "full")
        except _ERRORS:
            ctx.stats.extra["failed_refits"] = ctx.stats.extra.get("failed_refits", 0) + 1
            continue
        finally:
            ctx.stats.seconds += time.perf_counter() - t0
            ctx.stats.n_fits += 1
        if improved.score <= p.score:
            out.append(improved)
    return _archive(out)
