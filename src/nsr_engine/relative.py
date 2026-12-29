"""All-row relative objective and constant-only sequential linear programming."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from nsr_engine.freeconst import FitStats, Program
from nsr_engine.timers import timed

ERROR_MODES = ("relative", "stabilized", "absolute")


@dataclass(frozen=True)
class Objective:
    """Per-row error ``(prediction - y) / d`` whose maximum magnitude is minimized.

    ``mode="relative"`` (the default and the 0.11/0.12 objective):
    ``d = |y|``, so the error is ``|ŷ/y - 1|`` for targets of either sign.
    It needs nonzero targets.
    ``mode="stabilized"``: ``d = max(|y|, floor)``, a relative error that
    stays finite at and near zero. ``mode="absolute"``: ``d = unit``, the
    plain maximum absolute error (``unit`` is 1 in raw units).

    The denominators are a function of each target alone, so any subset of
    rows has the subset's denominators, and rescaling the targets by ``s``
    rescales ``floor`` and ``unit`` by ``s`` (:meth:`rescaled`). For positive
    targets under ``"relative"`` the residual is computed as
    ``ŷ/|y| - y/|y|``, which is bitwise ``ŷ/y - 1.0``.
    """

    mode: str = "relative"
    floor: float | None = None
    unit: float = 1.0

    def __post_init__(self):
        if self.mode not in ERROR_MODES:
            raise ValueError(f"error_mode must be one of {ERROR_MODES}")
        if self.mode == "stabilized":
            if self.floor is None or not (self.floor > 0 and math.isfinite(self.floor)):
                raise ValueError("error_mode='stabilized' needs a finite error_floor > 0")
        elif self.floor is not None:
            raise ValueError("error_floor applies only to error_mode='stabilized'")
        if not (self.unit > 0 and math.isfinite(self.unit)):
            raise ValueError("objective unit must be finite and positive")

    @property
    def legacy(self) -> bool:
        return self.mode == "relative"

    def checked(self, y) -> np.ndarray:
        y = np.asarray(y, dtype=np.float64)
        if y.ndim != 1 or not y.size or not np.isfinite(y).all():
            raise ValueError("max_abs_relative requires a nonempty vector of finite targets")
        if self.mode == "relative" and not np.all(y != 0):
            raise ValueError("max_abs_relative with error_mode='relative' requires nonzero targets; "
                             "use error_mode='stabilized' or 'absolute' for targets with zeros")
        return y

    def scale(self, y: np.ndarray) -> np.ndarray:
        """Denominators ``d`` of the targets ``y`` (already checked)."""
        if self.mode == "relative":
            return np.abs(y)
        if self.mode == "stabilized":
            return np.maximum(np.abs(y), self.floor)
        return np.full(y.shape, self.unit)

    def rescaled(self, s: float) -> "Objective":
        """The same objective for targets divided by ``s``."""
        if self.mode == "relative" or s == 1.0:
            return self
        return Objective(self.mode, None if self.floor is None else self.floor / s, self.unit / s)

    def to_dict(self) -> dict:
        out = dict(mode=self.mode)
        if self.floor is not None:
            out["floor"] = self.floor
        if self.mode == "absolute":
            out["unit"] = self.unit
        return out


RELATIVE = Objective()


def objective_of(engine) -> Objective:
    """The engine's objective (``error_mode`` and ``error_floor``; relative if absent)."""
    return Objective(getattr(engine, "error_mode", "relative"), getattr(engine, "error_floor", None))


def positive_targets(y):
    y = np.asarray(y, dtype=np.float64)
    if y.ndim != 1 or not y.size or not np.all(np.isfinite(y) & (y > 0)):
        raise ValueError("max_abs_relative requires a nonempty vector of strictly positive finite targets")
    return y


def checked_targets(y, objective: Objective | None = None) -> np.ndarray:
    return (objective or RELATIVE).checked(y)


def signed_relative(prediction, y, objective: Objective | None = None):
    """Signed errors ``(ŷ - y) / d`` (fractions under ``"relative"``).

    Rejects the entire vector on a bad row.
    """
    objective = objective or RELATIVE
    y = objective.checked(y)
    p = np.asarray(prediction, dtype=np.float64)
    if p.shape != y.shape:
        raise ValueError("prediction must have one value per target")
    d = objective.scale(y)
    with np.errstate(all="ignore"):
        residual = p / d - y / d
    if not np.isfinite(residual).all():
        raise ValueError("nonfinite relative residual")
    return residual


def _affine(node):
    """Conservative structural test, independent of any particular Jacobian."""
    if not node.has_param or node.kind == "param":
        return True
    if node.op == "*" and all(c.has_param for c in node.children):
        return False
    if node.op == "/" and node.children[1].has_param:
        return False
    return node.op in {"+", "-", "*", "/", "neg"} and all(map(_affine, node.children))


def _count(stats, key):
    stats.extra[key] = stats.extra.get(key, 0) + 1


_LP_ITERATIONS = 10_000
_LP_SECONDS = 60.0
# 0.13.4 (throughput.lp_presolve): extra HiGHS options of the step LPs, set for
# the duration of a guided fit. Empty: the 0.13.3 options.
LP_OPTIONS: dict = {}


# 0.13.6 (throughput.lp_direct): call HiGHS through scipy's own wrapper with the
# model linprog would build, skipping linprog's input handling. Same model,
# same options, same status checks: the same solution (tested).
LP_DIRECT = {"on": False}
_DIRECT_OK: dict = {}


def direct_available() -> bool:
    """Whether SciPy's private HiGHS wrapper has the layout :func:`_direct_linprog` uses.

    It does in the SciPy versions tested (1.13); SciPy 1.17 no longer ships
    ``scipy.optimize._highs``. Where it is missing, ``lp_direct`` falls back to
    ``linprog`` (the same solutions, no saving).
    """
    if "ok" not in _DIRECT_OK:
        try:
            from scipy.optimize._highs._highs_wrapper import _highs_wrapper  # noqa: F401
            from scipy.optimize._linprog_highs import _highs_to_scipy_status_message  # noqa: F401
            from scipy.optimize._linprog_util import _check_result  # noqa: F401
            _DIRECT_OK["ok"] = True
        except ImportError:
            _DIRECT_OK["ok"] = False
    return _DIRECT_OK["ok"]


def _direct_linprog(c, A_ub, b_ub, bounds, options):
    """``linprog(c, A_ub=A_ub, b_ub=b_ub, bounds=bounds, method="highs", options=options)``.

    Reproduces scipy's HiGHS path (``_clean_inputs``, ``_linprog_highs``,
    ``_check_result``) for this module's step LPs only: dense ``A_ub``, no
    equality rows, bounds as (low, high) pairs with None for unbounded.
    Returns ``(x, success)``.
    """
    from scipy.optimize._highs._highs_wrapper import _highs_wrapper
    from scipy.optimize._linprog_highs import (_highs_to_scipy_status_message, _replace_inf,
                                               HIGHS_OBJECTIVE_SENSE_MINIMIZE, HIGHS_SIMPLEX_CRASH_STRATEGY_OFF,
                                               HIGHS_SIMPLEX_STRATEGY_DUAL, MESSAGE_LEVEL_NONE)
    from scipy.optimize._linprog_util import _check_result
    from scipy.sparse import csc_matrix

    c = np.array(c, dtype=np.float64, copy=True).squeeze()
    A = np.array(A_ub, dtype=np.float64, copy=True)
    b = np.array(b_ub, dtype=np.float64, copy=True).squeeze()
    bounds_clean = np.atleast_2d(np.array(bounds, dtype=float))
    bounds_clean[np.isnan(bounds_clean[:, 0]), 0] = -np.inf
    bounds_clean[np.isnan(bounds_clean[:, 1]), 1] = np.inf
    lb, ub = bounds_clean.T.copy()
    with np.errstate(invalid="ignore"):
        lhs = -np.ones_like(b) * np.inf
    lhs = np.concatenate((lhs, np.zeros(0)))
    rhs = np.concatenate((b, np.zeros(0)))
    M = csc_matrix(A)
    opts = dict(presolve=True, time_limit=None, maxiter=None)
    opts.update(options)
    highs = {
        'presolve': opts.pop("presolve"), 'sense': HIGHS_OBJECTIVE_SENSE_MINIMIZE, 'solver': None,
        'time_limit': opts.pop("time_limit"), 'highs_debug_level': MESSAGE_LEVEL_NONE,
        'dual_feasibility_tolerance': None, 'ipm_optimality_tolerance': None, 'log_to_console': False,
        'mip_max_nodes': None, 'output_flag': False, 'primal_feasibility_tolerance': None,
        'simplex_dual_edge_weight_strategy': None, 'simplex_strategy': HIGHS_SIMPLEX_STRATEGY_DUAL,
        'simplex_crash_strategy': HIGHS_SIMPLEX_CRASH_STRATEGY_OFF,
        'ipm_iteration_limit': opts.get("maxiter"), 'simplex_iteration_limit': opts.get("maxiter"),
        'mip_rel_gap': None,
    }
    opts.pop("maxiter", None)
    highs.update(opts)
    rhs, lhs, lb, ub = _replace_inf(rhs), _replace_inf(lhs), _replace_inf(lb), _replace_inf(ub)
    res = _highs_wrapper(c, M.indptr, M.indices, M.data, lhs, rhs, lb, ub, np.empty(0).astype(np.uint8),
                         highs)
    slack = np.array(res['slack'][:len(b)]) if 'slack' in res else None
    con = np.array(res['slack'][len(b):]) if 'slack' in res else None
    status, message = _highs_to_scipy_status_message(res.get('status', None), res.get('message', None))
    x = np.array(res['x']) if 'x' in res else None
    status, _ = _check_result(x, res.get('fun'), status, slack, con, bounds_clean, 1e-9, message, None)
    return x, status == 0


@timed("lp")
def _step(r, jac, bounds, initial, stats):
    """Constraint generation with full-row separation and bounded fallback."""
    from scipy.optimize import linprog

    m = jac.shape[1]
    active = initial
    for iteration in range(9):
        if iteration == 8:
            active = np.arange(len(r))
        a = jac[active]
        b = r[active]
        matrix = np.column_stack((np.vstack((a, -a)), -np.ones(2 * len(b))))
        _count(stats, "lp_calls")
        # A badly scaled LP can make HiGHS iterate indefinitely. Normal LPs
        # here take under 40 simplex iterations, so a deterministic cap marks
        # the pathological ones as failures independent of machine speed. The
        # wall-clock limit is only a far backstop.
        options = {"maxiter": _LP_ITERATIONS, "time_limit": _LP_SECONDS, **LP_OPTIONS}
        if LP_DIRECT["on"] and not direct_available():
            _count(stats, "lp_direct_unavailable")
        if LP_DIRECT["on"] and direct_available():
            x, success = _direct_linprog(np.r_[np.zeros(m), 1.0], matrix, np.r_[-b, b],
                                         bounds + [(0, None)], options)
        else:
            result = linprog(np.r_[np.zeros(m), 1.0], A_ub=matrix, b_ub=np.r_[-b, b],
                             bounds=bounds + [(0, None)], method="highs", options=options)
            success = result.success
            x = result.x if success else None     # 0.13.5: .x read only on success
        if not success or x is None or not np.isfinite(x).all():
            raise ValueError("LP failed")
        step, t = x[:-1], x[-1]
        errors = np.abs(r + jac @ step)
        if not np.isfinite(errors).all():
            raise ValueError("invalid linearization")
        violated = np.flatnonzero(errors > t + 2e-7 * (1 + t))
        if not len(violated):
            return step
        active = np.union1d(active, violated)
    raise ValueError("LP did not meet all-row tolerance")


def fit_relative(
    program: Program, arrays, y, *, starts, max_nfev, method="relative_slp",
    optimizer=None, n_solve=None, active_rows=None, seed=0, stats=None, objective=None,
):
    """Return theta, worst absolute relative error and exact early-exit flag.

    Each start gets a screening Jacobian and at most max_nfev evaluations
    including that screen. The LS control fits raw residuals. Only its solved
    endpoints compete, using the same relative score as the SLP endpoints.
    """
    objective = objective or RELATIVE
    y = objective.checked(y)
    d = objective.scale(y)
    arrays = {k: np.asarray(v, dtype=np.float64) for k, v in arrays.items()}
    if method not in ("relative_slp", "least_squares", "custom"):
        raise ValueError("unknown relative constant solver")
    if (method == "custom") != (optimizer is not None):
        raise ValueError("custom fitting requires exactly one callable const_optimizer")
    if max_nfev < 2 or not len(starts) or (n_solve is not None and n_solve < 1):
        raise ValueError("need starts, n_solve >= 1 and max_nfev >= 2")
    stats = FitStats() if stats is None else stats
    n, m = len(y), program.n_params
    direct = _affine(program.root) and method == "relative_slp"
    if active_rows is None or active_rows >= n:
        initial = np.arange(n)
    else:
        rng = np.random.default_rng(seed)
        initial = np.unique(np.r_[y.argmin(), y.argmax(), rng.choice(n, active_rows, replace=False)])

    def evaluate(x):
        _count(stats, "evaluations")
        _count(stats, "residual_evaluations")
        _count(stats, "jacobian_evaluations")
        pair = program.evaluate_jac(arrays, x, n)
        if pair is None or not np.isfinite(x).all():
            raise ValueError("invalid parameters")
        pred, jac = pair
        residual = signed_relative(pred, y, objective)
        if method == "least_squares":
            values = pred - y
        else:
            values, jac = residual, jac / d[:, None]
        if not np.isfinite(jac).all() or not np.isfinite(values).all():
            raise ValueError("invalid Jacobian or residual")
        return float(np.abs(residual).max()), values, jac

    def slp(x, current):
        # The incumbent is the zero multiplier. Only move on actual improvement.
        radius = 1.0
        remaining = max_nfev - 1
        multipliers = (1.0,) if direct else (1.0, 0.5, 0.25, 0.125)
        while remaining >= len(multipliers) and radius >= 1e-7 and current[0] > 0:
            limit = radius * np.maximum(1.0, np.abs(x))
            bounds = [(None, None)] * m if direct else [(-v, v) for v in limit]
            try:
                step = _step(current[1], current[2], bounds, initial, stats)
            except (ValueError, RuntimeError, ArithmeticError):
                _count(stats, "solver_failures")
                break
            before, origin = current[0], x
            for factor in multipliers:
                trial = origin + factor * step
                remaining -= 1
                try:
                    candidate = evaluate(trial)
                except (ValueError, ArithmeticError):
                    _count(stats, "invalid_trials")
                    continue
                if candidate[0] < current[0]:
                    x, current = trial, candidate
            if direct or np.max(np.abs(step)) <= 1e-10:
                break
            radius = min(64.0, radius * 2) if current[0] < before else radius / 4
        return x, current[0]

    def external(x, current):
        # Cache fun/jac at identical arguments, including the screened start.
        cached, left = x.copy(), max_nfev - 1
        # A trust-region solver may finish at the last accepted iterate
        # after exhausting its budget on a rejected trial.
        losses = {cached.tobytes(): current[0]}

        def both(z):
            nonlocal current, cached, left
            if not np.array_equal(cached, z):
                if not left:
                    raise ValueError("evaluation budget exceeded")
                left -= 1
                current = evaluate(z)
                cached = np.array(z, copy=True)
                losses[cached.tobytes()] = current[0]
            return current

        def fun(z):
            return both(z)[1]

        def jac(z):
            return both(z)[2]

        if optimizer is None:
            from scipy.optimize import least_squares

            _count(stats, "ls_calls")
            result = least_squares(fun, x, jac=jac, max_nfev=max_nfev)
            if result.status == 0:
                _count(stats, "ls_budget_exits")
            elif not result.success:
                raise ValueError("least squares failed")
            z = result.x
        else:
            _count(stats, "custom_calls")
            z = np.asarray(optimizer(fun, jac, x.copy(), max_nfev), dtype=np.float64)
            if z.shape != (m,):
                raise ValueError("wrong number of fitted constants")
        key = z.tobytes()
        return z, losses[key] if key in losses else both(z)[0]

    screened = []
    with np.errstate(all="ignore"):
        for start in starts:
            x = np.asarray(start, dtype=np.float64)
            if x.shape != (m,):
                raise ValueError("wrong number of starting constants")
            try:
                screened.append((x, evaluate(x)))
            except (ValueError, ArithmeticError):
                _count(stats, "invalid_starts")
        if not screened:
            raise ValueError("no finite starting point")
        screened.sort(key=lambda pair: pair[1][0])
        best, value = screened[0]
        loss = np.inf if method == "least_squares" else value[0]
        for x, current in screened[:1 if direct else n_solve]:
            if loss == 0:
                break
            try:
                z, error = slp(x, current) if method == "relative_slp" else external(x, current)
            except (ValueError, RuntimeError, ArithmeticError):
                _count(stats, "solver_failures")
                continue
            if error < loss:
                best, loss = z, error
    if not np.isfinite(loss):
        raise ValueError("no feasible solver endpoint")
    return best, float(loss), loss == 0
