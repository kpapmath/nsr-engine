"""Progressive minimax coefficient fitting with explicit, resumable budgets.

Budgets count *iterations*: one iteration is one Jacobian evaluation, the
LP solves of one step (constraint generation may need several) and a
backtracking line search on residual-only evaluations. Every count is
reported separately in ``FitStats.extra``:

``iterations``, ``residual_evaluations``, ``jacobian_evaluations`` and
``lp_calls`` (individual LP solves).

The best feasible iterate (actual all-row maximum relative error) is kept
at every point, including on solver failure, timeout and budget exhaustion.
A :class:`FitState` can be resumed with a larger budget later: a cheap fit
never blocks a later promotion.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Mapping, Sequence

import numpy as np

from nsr_engine.freeconst import FitStats, Program, _Node
from nsr_engine.relative import RELATIVE, _affine, _count, _step
from nsr_engine.timers import section, timed

_MULTIPLIERS = (1.0, 0.5, 0.25, 0.125)


@dataclass
class FitState:
    """Resumable fit of one structure on one data set with one solver setting."""

    theta: np.ndarray
    loss: float
    radius: float = 1.0
    iterations: int = 0
    converged: bool = False
    origin: str = "start"
    history: list = field(default_factory=list)
    # 0.13.6 (exportable.constant_range): the last accepted iterates, as
    # (loss, theta), so an export refusal can fall back to the best of them.
    trail: list | None = None

    def copy(self) -> "FitState":
        return FitState(self.theta.copy(), self.loss, self.radius, self.iterations,
                        self.converged, self.origin, list(self.history),
                        None if self.trail is None else list(self.trail))


class Problem:
    """A compiled structure bound to its fitting rows, with counted evaluations."""

    def __init__(self, program: Program, arrays: Mapping[str, np.ndarray], y, *,
                 stats: FitStats | None = None, active_rows: int | None = None, seed: int = 0,
                 objective=None):
        self.program = program
        self.arrays = {k: np.asarray(v, dtype=np.float64) for k, v in arrays.items()}
        self.objective = objective or RELATIVE
        self.y = self.objective.checked(y)
        # Residual (pred - y) / d computed as pred / d - y / d: bitwise
        # pred / y - 1.0 for positive targets under the relative objective.
        self.d = self.objective.scale(self.y)
        self.t = self.y / self.d
        self.n = len(self.y)
        self.m = program.n_params
        self.stats = FitStats() if stats is None else stats
        # 0.13.4 (exportable): the export guard's constant check on starts,
        # trials and proposals, and a cap on invalid starts per start family.
        self.range_checks = False
        self.max_invalid_starts = 0
        self.dead_starts = False          # 0.13.6 exportable.dead_starts
        self.constant_range = False       # 0.13.6 exportable.constant_range
        # 0.13.4 (throughput): values of parameter-free subtrees kept between
        # evaluations (bit-identical); None keeps the 0.13.3 evaluation.
        self.fixed: dict | None = None
        self.direct = _affine(program.root)
        if active_rows is None or active_rows >= self.n:
            self.initial = np.arange(self.n)
        else:
            rng = np.random.default_rng(seed)
            self.initial = np.unique(np.r_[self.y.argmin(), self.y.argmax(),
                                           rng.choice(self.n, active_rows, replace=False)])

    def __getstate__(self):
        # The subtree cache is keyed by node identity: rebuilt after a copy.
        state = dict(self.__dict__)
        if state.get("fixed") is not None:
            state["fixed"] = {}
        return state

    def refused(self, theta) -> str | None:
        """The export refusal these constants would get (``range_checks``), else None."""
        if not self.range_checks or not self.m:
            return None
        from nsr_engine.export_guard import exportable_constants

        with section("guard"):
            return exportable_constants(self.program.root, theta, self.program.pow_domain)

    @timed("residual")
    def loss(self, theta) -> float:
        """Actual all-row maximum relative error, or inf if any row is invalid."""
        _count(self.stats, "residual_evaluations")
        theta = np.asarray(theta, dtype=np.float64)
        if not np.isfinite(theta).all():
            return np.inf
        with np.errstate(all="ignore"):
            pred = self.program.evaluate(self.arrays, theta, self.n, fixed=self.fixed)
            if pred is None:
                return np.inf
            residual = pred / self.d - self.t
        if not np.isfinite(residual).all():
            return np.inf
        return float(np.abs(residual).max())

    @timed("jacobian")
    def linearize(self, theta):
        _count(self.stats, "jacobian_evaluations")
        with np.errstate(all="ignore"):
            pair = self.program.evaluate_jac(self.arrays, theta, self.n, fixed=self.fixed)
            if pair is None:
                raise ValueError("invalid parameters")
            pred, jac = pair
            residual = pred / self.d - self.t
            jac = jac / self.d[:, None]
        if not (np.isfinite(residual).all() and np.isfinite(jac).all()):
            raise ValueError("invalid Jacobian or residual")
        return residual, jac


_TRAIL = 8   # 0.13.6: accepted iterates kept for an export fallback


def advance(problem: Problem, state: FitState, iterations: int,
            deadline: float | None = None) -> FitState:
    """Run up to ``iterations`` more SLP iterations from ``state`` (not mutated)."""
    state = state.copy()
    if problem.m == 0 or state.converged or state.loss == 0 or not np.isfinite(state.loss):
        state.converged = state.converged or problem.m == 0 or state.loss == 0
        return state
    stats = problem.stats
    if getattr(problem, "constant_range", False) and state.trail is None:
        state.trail = [(float(state.loss), state.theta.copy())]
    for _ in range(iterations):
        if deadline is not None and time.perf_counter() > deadline:
            _count(stats, "deadline_exits")
            break
        _count(stats, "iterations")
        state.iterations += 1
        try:
            residual, jac = problem.linearize(state.theta)
            x = state.theta
            limit = state.radius * np.maximum(1.0, np.abs(x))
            bounds = [(None, None)] * problem.m if problem.direct else [(-v, v) for v in limit]
            step = _step(residual, jac, bounds, problem.initial, stats)
        except (ValueError, RuntimeError, ArithmeticError):
            _count(stats, "solver_failures")
            state.converged = True
            break
        before = state.loss
        for factor in ((1.0,) if problem.direct else _MULTIPLIERS):
            trial = x + factor * step
            if problem.range_checks and problem.refused(trial) is not None:
                # 0.13.4: a step out of the export guard's range is not taken.
                _count(stats, "range_trials")
                continue
            value = problem.loss(trial)
            if not np.isfinite(value):
                _count(stats, "invalid_trials")
                continue
            if value < state.loss:
                state.theta, state.loss = trial, value
                if state.trail is not None:
                    state.trail = (state.trail + [(float(value), trial.copy())])[-_TRAIL:]
                break
        state.history.append(state.loss)
        if problem.direct or np.max(np.abs(step)) <= 1e-10 or state.loss == 0:
            state.converged = True
            break
        state.radius = min(64.0, state.radius * 2) if state.loss < before else state.radius / 4
        if state.radius < 1e-7:
            state.converged = True
            break
    return state


@timed("least_squares")
def least_squares_proposal(problem: Problem, theta, nfev: int) -> np.ndarray | None:
    """Relative least-squares endpoint used only as a proposal.

    It is ranked by the actual maximum relative error like any other start.
    """
    from scipy.optimize import least_squares

    _count(problem.stats, "ls_calls")
    cache = {}

    def both(z):
        key = z.tobytes()
        if key not in cache:
            cache.clear()
            try:
                cache[key] = problem.linearize(z)
            except (ValueError, ArithmeticError):
                cache[key] = (np.full(problem.n, 1e6), np.zeros((problem.n, problem.m)))
        return cache[key]

    try:
        with np.errstate(all="ignore"):
            result = least_squares(lambda z: both(z)[0], np.asarray(theta, dtype=np.float64),
                                   jac=lambda z: both(z)[1], max_nfev=nfev)
    except (ValueError, RuntimeError, ArithmeticError):
        _count(problem.stats, "solver_failures")
        return None
    return result.x if np.isfinite(result.x).all() else None


def screen(problem: Problem, starts: Sequence[np.ndarray], *, iterations: int,
           multistart: int = 1, ls_nfev: int = 0, deadline: float | None = None,
           labels: Sequence[str] | None = None) -> tuple[FitState, dict]:
    """Rank starts by actual loss, optionally add an LS proposal, refine the best.

    Returns the best state and a report with the number of valid and invalid
    starts and which start family won.
    """
    labels = list(labels) if labels is not None else ["start"] * len(starts)
    scored = []
    invalid = 0
    invalid_labels: dict = {}
    refusal = None
    skipped = 0
    for start in starts:
        if np.asarray(start).shape != (problem.m,):
            raise ValueError("wrong number of starting constants")

    def evaluate(start):
        """(loss, refusal reason) of one start."""
        reason = problem.refused(start) if problem.range_checks else None
        if reason is not None:
            _count(problem.stats, "range_starts")
            return np.inf, reason
        with section("start_eval"):
            return problem.loss(start), None

    probed: dict = {}
    if getattr(problem, "dead_starts", False) and len(set(labels)) > 1:
        # 0.13.6: the first start of every family first. If none is finite,
        # the structure is dead: its other starts are not spent (it is
        # refused below, as when no start is finite). Otherwise the starts are
        # ranked in their usual order, reusing these values.
        firsts = {}
        for k, label in enumerate(labels):
            firsts.setdefault(label, k)
        for k in firsts.values():
            probed[k] = evaluate(np.asarray(starts[k], dtype=np.float64))
        if not any(np.isfinite(v) for v, _ in probed.values()):
            for k in sorted(probed):
                value, reason = probed[k]
                refusal = refusal or reason
                invalid += 1
                invalid_labels[labels[k]] = invalid_labels.get(labels[k], 0) + 1
                _count(problem.stats, "invalid_starts")
                _count(problem.stats, "invalid_refused" if reason is not None else "invalid_nonfinite")
            skipped = len(starts) - len(probed)
            problem.stats.extra["dead_skipped_starts"] = problem.stats.extra.get("dead_skipped_starts", 0) + skipped
            _count(problem.stats, "dead_structures")
            raise ValueError(refusal if refusal is not None else "no finite starting point")
    for k, (start, label) in enumerate(zip(starts, labels)):
        start = np.asarray(start, dtype=np.float64)
        if problem.max_invalid_starts and invalid_labels.get(label, 0) >= problem.max_invalid_starts:
            # 0.13.4: a run of invalid starts of one family counts as one failure.
            skipped += 1
            _count(problem.stats, "skipped_starts")
            continue
        value, reason = probed[k] if k in probed else evaluate(start)
        if reason is not None:
            refusal = refusal or reason
        if np.isfinite(value):
            scored.append((value, len(scored), start, label))
        else:
            invalid += 1
            invalid_labels[label] = invalid_labels.get(label, 0) + 1
            _count(problem.stats, "invalid_starts")
            # 0.13.6: invalid starts by cause (diagnostics only).
            _count(problem.stats, "invalid_refused" if reason is not None else "invalid_nonfinite")
    report = dict(starts=len(starts), invalid_starts=invalid, invalid_by_family=invalid_labels)
    if skipped:
        report["skipped_starts"] = skipped
    if not scored:
        # 0.13.4: refused before any fit, for the reason export would give.
        raise ValueError(refusal if refusal is not None else "no finite starting point")
    scored.sort(key=lambda item: (item[0], item[1]))
    if ls_nfev and problem.m and not problem.direct:
        proposal = least_squares_proposal(problem, scored[0][2], ls_nfev)
        if proposal is not None and problem.range_checks and problem.refused(proposal) is not None:
            _count(problem.stats, "range_proposals")
            proposal = None
        if proposal is not None:
            value = problem.loss(proposal)
            if np.isfinite(value):
                scored.append((value, len(scored), proposal, "least_squares"))
                scored.sort(key=lambda item: (item[0], item[1]))
    states = []
    seen = []
    for value, _, start, label in scored:
        if len(states) >= (1 if problem.direct else multistart):
            break
        if any(np.array_equal(start, s) for s in seen):
            continue
        seen.append(start)
        states.append(advance(problem, FitState(start, value, origin=label), iterations, deadline))
    best = min(states, key=lambda s: s.loss)
    report.update(winner=best.origin, valid_starts=len(scored))
    return best, report


def _values(program: Program, node: _Node, arrays, n) -> np.ndarray | None:
    if node.has_param:
        return None
    with np.errstate(all="ignore"):
        out = program._eval(node, arrays, np.ones(max(program.n_params, 1)), n, np.float64)
    if out is None:
        return None
    out = np.broadcast_to(np.asarray(out, dtype=np.float64), (n,))
    return out if np.isfinite(out).all() else None


def _magnitude(values: np.ndarray | None) -> float:
    if values is None:
        return 1.0
    med = float(np.median(np.abs(values)))
    if med > 0 and np.isfinite(med):
        return med
    peak = float(np.max(np.abs(values)))
    return peak if peak > 0 else 1.0


def scaled_starts(program: Program, arrays: Mapping[str, np.ndarray], y) -> list[np.ndarray]:
    """Deterministic, data-scaled starting vectors from the training rows.

    Each parameter gets a magnitude from its role: an additive constant
    matches its sibling (or the target at the root), a coefficient
    normalizes its sibling (and scales to the target at the root), an
    exponential rate makes its argument order one, a power starts at one.
    Several sign patterns are returned; all are ranked by actual loss.
    """
    y = np.asarray(y, dtype=np.float64)
    n = len(y)
    m = program.n_params
    if not m:
        return []
    # Fallbacks only for targets that are mostly zero; positive targets keep
    # their median.
    target = float(np.median(np.abs(y))) or float(np.max(np.abs(y))) or 1.0
    primary = np.ones(m)
    additive = np.zeros(m, dtype=bool)

    def visit(node: _Node, at_root: bool) -> None:
        if node.kind == "punary":
            a = _values(program, node.children[0], arrays, n)
            if node.op == "expC":
                primary[node.slot] = 1.0 / _magnitude(a)
            else:
                primary[node.slot] = 1.0
        if node.kind == "bin":
            left, right = node.children
            for child, sibling in ((left, right), (right, left)):
                if child.kind != "param":
                    continue
                scale = _magnitude(_values(program, sibling, arrays, n))
                if node.op in ("+", "-"):
                    primary[child.slot] = target if at_root else scale
                    additive[child.slot] = True
                elif node.op == "*":
                    primary[child.slot] = (target if at_root else 1.0) / scale
                elif node.op == "/":
                    if child is left:
                        primary[child.slot] = (target if at_root else 1.0) * scale
                    else:
                        primary[child.slot] = scale / (target if at_root else 1.0)
            if node.op == "pow" and right.kind == "param":
                primary[right.slot] = 1.0
        if node.kind == "param" and at_root:
            primary[node.slot] = target
        for child in node.children:
            visit(child, False)

    visit(program.root, True)
    primary = np.where(np.isfinite(primary) & (primary != 0), primary, 1.0)
    flipped = np.where(additive, -primary, primary)
    starts = [primary, flipped, -primary, primary * 0.5]
    unique = []
    for s in starts:
        if not any(np.array_equal(s, u) for u in unique):
            unique.append(s)
    return unique


# Operators whose argument can overflow: constants inside start at zero.
_GROWTH_UNARY = ("exp", "sinh", "cosh", "tan")


def safe_starts(program: Program, arrays: Mapping[str, np.ndarray], y=None) -> list[np.ndarray]:
    """Starts that are finite by construction for nested ``exp`` and ``pow`` (0.13.1).

    Inside the argument of ``exp`` (``sinh``, ``cosh``, ``tan``), of ``pow``
    and of ``expC``/``powC``, and for the constant of ``expC``/``powC``
    itself, constants start at 0 (first vector) or at a small value scaled by
    the argument's range on the rows (second vector). Elsewhere a constant
    that is added starts at 0 and one that multiplies or divides at 1; a lone
    constant at the root starts at the median ``|y|``. The outer linear
    constants are left to the caller's linear solve.
    """
    m = program.n_params
    if not m:
        return []
    n = len(next(iter(arrays.values()))) if arrays else 1
    target = 1.0
    if y is not None:
        y = np.asarray(y, dtype=np.float64)
        target = float(np.median(np.abs(y))) or float(np.max(np.abs(y))) or 1.0
    zero = np.ones(m)
    small = np.ones(m)

    def spread(node: _Node) -> float:
        values = _values(program, node, arrays, n)
        if values is None:
            return 1.0
        width = float(np.ptp(values)) or float(np.max(np.abs(values)))
        return width if width > 0 and np.isfinite(width) else 1.0

    def visit(node: _Node, inside: bool, at_root: bool, scale: float) -> None:
        kind = node.kind
        if kind == "param":
            if at_root:
                zero[node.slot] = small[node.slot] = target
            return
        if kind == "punary":
            zero[node.slot] = 0.0
            small[node.slot] = 0.1 / spread(node.children[0])
            visit(node.children[0], True, False, spread(node.children[0]))
            return
        if kind == "un":
            grows = node.op in _GROWTH_UNARY
            visit(node.children[0], inside or grows, False, spread(node.children[0]) if grows else scale)
            return
        if kind == "bin":
            grows = node.op == "pow"
            for child, sibling in zip(node.children, node.children[::-1]):
                if child.kind == "param":
                    denominator = node.op == "/" and child is node.children[1]
                    if node.op in ("+", "-"):
                        zero[child.slot] = small[child.slot] = 0.0
                    elif denominator:
                        zero[child.slot] = small[child.slot] = 1.0
                    elif inside or grows:
                        zero[child.slot] = 0.0
                        small[child.slot] = 0.1 / spread(sibling)
                    else:
                        zero[child.slot] = small[child.slot] = 1.0
                    continue
                visit(child, inside or grows, False, scale)

    visit(program.root, False, True, 1.0)
    out = []
    for s in (zero, small):
        s = np.where(np.isfinite(s), s, 0.0)
        if not any(np.array_equal(s, u) for u in out):
            out.append(s)
    return out


def linear_slots(program: Program) -> list[int]:
    """Constants the expression is jointly affine in, along its top sum (0.13.1).

    Walks the root's chain of ``+``/``-``. A term that is a constant, or a
    product (or quotient numerator) with one constant factor, contributes that
    constant. Each term contributes at most one, so the set is jointly linear.
    """
    out: list[int] = []

    def term(node: _Node) -> None:
        if node.kind == "param":
            out.append(node.slot)
            return
        if node.kind == "bin" and node.op in ("+", "-"):
            term(node.children[0])
            term(node.children[1])
            return
        if node.kind == "bin" and node.op == "*":
            left, right = node.children
            if left.kind == "param" and not right.has_param:
                out.append(left.slot)
            elif right.kind == "param" and not left.has_param:
                out.append(right.slot)
            elif left.kind == "param":
                out.append(left.slot)
            elif right.kind == "param":
                out.append(right.slot)
            return
        if node.kind == "bin" and node.op == "/" and node.children[0].kind == "param":
            out.append(node.children[0].slot)

    term(program.root)
    return sorted(set(out))
