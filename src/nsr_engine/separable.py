"""Separability analysis on training rows (0.13 stage 1).

Numerical machinery for the opt-in ``separation`` section of
:class:`~nsr_engine.neural_config.NeuralDiscoveryConfig`. Nothing here makes a
structural decision: the neural policy decides whether to separate, the rank,
the grouping of variables and the token budget. This module only computes the
numeric targets those decisions condition on, and training-only diagnostics.

* :func:`detect_grid` finds a full or partial Cartesian product of per-feature
  levels in the fitting rows, with per-feature coverage, the observed fraction
  of cells and a noise estimate from duplicate cells.
* :class:`Surrogate` is a generic smooth interpolant (thin-plate RBF with a
  K-fold-chosen smoothing) for rows that are not on a usable grid. It is
  evaluated on per-feature quantile levels and only supplies child targets;
  it never scores a candidate.
* :func:`cp_als` fits masked CP (canonical polyadic) factors of rank ``R`` by
  alternating least squares with EM imputation of holes, several seeded
  starts, optional Lawson reweighting towards the minimax fit, and optional
  span constraints ("column r of mode m lies in span(B)"). Every mode update
  is solved through its normal equations; :func:`mode_update_kronecker` is
  the Kronecker-expanded reference used by the tests.
* :func:`gauge` puts factors in a canonical scale and sign and records it.
* :func:`analyze` builds the report stored in
  ``discovery_stats_["separability"]``: grid/surrogate diagnostics and the
  discrete model's maximum error on the fitting rows per rank and grouping.

Everything is computed from fitting rows only and is deterministic for a seed.
"""

from __future__ import annotations

import hashlib
import itertools
import math
import time
from dataclasses import dataclass, field
from typing import Mapping, Sequence

import numpy as np

# ---------------------------------------------------------------------------
# Grid detection
# ---------------------------------------------------------------------------


def _levels(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Sorted distinct levels (to 12 significant digits) and each row's index."""
    values = np.asarray(values, dtype=np.float64)
    with np.errstate(divide="ignore"):
        exponent = np.floor(np.log10(np.where(values != 0, np.abs(values), 1.0))) - 11
    scale = 10.0 ** exponent
    rounded = np.round(values / scale) * scale
    levels, index = np.unique(rounded, return_inverse=True)
    return levels, index.ravel()


@dataclass
class GridSupport:
    """A Cartesian product of per-variable levels and how rows map onto it.

    ``source`` is ``"grid"`` when rows lie on the levels (``index`` gives each
    row's cell) or ``"surrogate"`` when the levels are quantile levels of
    scattered rows (rows are mapped by multilinear interpolation).
    """

    variables: tuple[str, ...]
    levels: list[np.ndarray]
    source: str
    index: np.ndarray | None = None     # (rows, d) level index per row, grid only
    coords: np.ndarray | None = None    # (rows, d) raw row coordinates, surrogate only

    @property
    def shape(self) -> tuple[int, ...]:
        return tuple(len(v) for v in self.levels)

    def flat_index(self) -> np.ndarray:
        return np.ravel_multi_index(self.index.T, self.shape)

    def cell_tensor(self, values: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Mean of ``values`` per cell, the observed mask and the per-cell counts."""
        flat = self.flat_index()
        size = int(np.prod(self.shape))
        counts = np.bincount(flat, minlength=size)
        sums = np.bincount(flat, weights=values, minlength=size)
        mask = counts > 0
        mean = np.full(size, np.nan)
        mean[mask] = sums[mask] / counts[mask]
        return mean.reshape(self.shape), mask.reshape(self.shape), counts.reshape(self.shape)

    def at_rows(self, tensor: np.ndarray) -> np.ndarray:
        """Values of a full tensor on this support at every row."""
        if self.source == "grid":
            return tensor.reshape(-1)[self.flat_index()]
        return interpolate(tensor, self.levels, self.coords)


def detect_grid(arrays: Mapping[str, np.ndarray], variables: Sequence[str], *,
                max_levels: int = 64, max_cells: int = 200_000,
                min_coverage: float = 0.5) -> tuple[GridSupport | None, dict]:
    """Detect a full or partial Cartesian product of levels in the rows.

    Returns the support (or ``None`` if the rows are not on a usable grid) and
    a report: levels and coverage per feature, the observed fraction of cells
    and whether the grid is usable.
    """
    variables = tuple(variables)
    levels, index = [], []
    for name in variables:
        lv, ix = _levels(arrays[name])
        levels.append(lv)
        index.append(ix)
    shape = tuple(len(v) for v in levels)
    report: dict = dict(variables=list(variables), levels=[int(s) for s in shape])
    total = float(np.prod([float(s) for s in shape])) if shape else 0.0
    report["cells"] = total
    if not shape or total > max_cells or max(shape) > max_levels or min(shape) < 2:
        report.update(usable=False, observed_fraction=None,
                      reason="too_many_levels" if shape and (total > max_cells or max(shape) > max_levels)
                      else "too_few_levels")
        return None, report
    index = np.column_stack(index)
    flat = np.ravel_multi_index(index.T, shape)
    observed = np.unique(flat)
    fraction = len(observed) / total
    coverage = {}
    occupied = np.zeros(int(total), dtype=bool)
    occupied[observed] = True
    occupied = occupied.reshape(shape)
    for j, name in enumerate(variables):
        per_level = np.moveaxis(occupied, j, 0).reshape(shape[j], -1).mean(1)
        coverage[name] = dict(min=float(per_level.min()), mean=float(per_level.mean()))
    report.update(observed_fraction=float(fraction), observed_cells=int(len(observed)),
                  coverage=coverage, duplicate_rows=int(len(flat) - len(observed)))
    usable = fraction >= min_coverage
    report["usable"] = bool(usable)
    if not usable:
        report["reason"] = "low_coverage"
        return None, report
    return GridSupport(variables, levels, "grid", index=index), report


def duplicate_noise(support: GridSupport, values: np.ndarray) -> dict:
    """Pooled spread of duplicate rows around their cell means."""
    mean, _, counts = support.cell_tensor(values)
    flat = support.flat_index()
    resid = values - mean.reshape(-1)[flat]
    dof = float(np.sum(np.maximum(counts - 1, 0)))
    if dof <= 0:
        return dict(duplicate_cells=0, pooled_sd=None, max_abs=None)
    return dict(duplicate_cells=int(np.sum(counts > 1)),
                pooled_sd=float(math.sqrt(np.sum(resid ** 2) / dof)),
                max_abs=float(np.max(np.abs(resid))))


# ---------------------------------------------------------------------------
# Multilinear interpolation and the scattered-data surrogate
# ---------------------------------------------------------------------------


def interpolate(tensor: np.ndarray, levels: Sequence[np.ndarray], coords: np.ndarray) -> np.ndarray:
    """Multilinear interpolation of a full tensor at ``coords`` (clamped to the box)."""
    coords = np.atleast_2d(coords)
    lower, frac = [], []
    for j, lv in enumerate(levels):
        c = np.clip(coords[:, j], lv[0], lv[-1])
        k = np.clip(np.searchsorted(lv, c, side="right") - 1, 0, len(lv) - 2)
        width = lv[k + 1] - lv[k]
        lower.append(k)
        frac.append(np.where(width > 0, (c - lv[k]) / np.where(width > 0, width, 1.0), 0.0))
    out = np.zeros(len(coords))
    for corner in itertools.product((0, 1), repeat=len(levels)):
        weight = np.ones(len(coords))
        idx = []
        for j, bit in enumerate(corner):
            weight = weight * (frac[j] if bit else 1 - frac[j])
            idx.append(lower[j] + bit)
        out += weight * tensor[tuple(idx)]
    return out


class Surrogate:
    """Thin-plate RBF interpolant with K-fold-chosen smoothing.

    A fixed generic recipe: features are robustly standardized, at most
    ``max_rows`` seeded rows are used, and the smoothing is the candidate
    with the smallest out-of-fold squared error over ``folds`` folds. The
    out-of-fold error at that smoothing is reported. The surrogate supplies
    child targets only; candidates are always scored on the original rows.
    """

    SMOOTHING = (0.0, 1e-4, 1e-3, 1e-2, 1e-1, 1.0)

    def __init__(self, *, folds: int = 5, max_rows: int = 1500, cv_rows: int = 600, seed: int = 0):
        self.folds, self.max_rows, self.cv_rows, self.seed = folds, max_rows, cv_rows, seed
        self.report: dict = {}

    def _standardize(self, X):
        return (X - self.center) / self.scale

    def fit(self, X: np.ndarray, t: np.ndarray) -> "Surrogate":
        from scipy.interpolate import RBFInterpolator

        X = np.asarray(X, dtype=np.float64)
        t = np.asarray(t, dtype=np.float64)
        rng = np.random.default_rng(self.seed)
        self.center = np.median(X, 0)
        q1, q3 = np.quantile(X, [0.25, 0.75], axis=0)
        self.scale = np.where(q3 - q1 > 0, (q3 - q1) / 2, np.where(np.ptp(X, 0) > 0, np.ptp(X, 0), 1.0))
        Z = self._standardize(X)
        n = len(t)
        cv = np.sort(rng.choice(n, min(n, self.cv_rows), replace=False))
        folds = np.arange(len(cv)) % self.folds
        rng.shuffle(folds)
        scores = []
        for s in self.SMOOTHING:
            oof = np.empty(len(cv))
            ok = True
            for k in range(self.folds):
                train, test = cv[folds != k], cv[folds == k]
                try:
                    model = RBFInterpolator(Z[train], t[train], kernel="thin_plate_spline",
                                            smoothing=s * len(train), degree=1)
                    oof[folds == k] = model(Z[test])
                except (np.linalg.LinAlgError, ValueError):
                    ok = False
                    break
            err = oof - t[cv]
            scores.append((float(np.mean(err ** 2)) if ok and np.isfinite(err).all() else np.inf,
                           float(np.max(np.abs(err))) if ok else np.inf, s))
        best = min(scores, key=lambda v: v[0])
        if not np.isfinite(best[0]):
            raise ValueError("surrogate could not be fitted")
        self.smoothing = best[2]
        rows = np.sort(rng.choice(n, min(n, self.max_rows), replace=False))
        self.model = RBFInterpolator(Z[rows], t[rows], kernel="thin_plate_spline",
                                     smoothing=self.smoothing * len(rows), degree=1)
        in_sample = self.model(Z) - t
        self.report = dict(kind="thin_plate_rbf", smoothing=self.smoothing, folds=self.folds,
                           fit_rows=int(len(rows)), cv_rows=int(len(cv)),
                           oof_rmse=math.sqrt(best[0]), oof_max_abs=best[1],
                           train_max_abs=float(np.max(np.abs(in_sample))),
                           candidates=[dict(smoothing=s, oof_mse=m) for m, _, s in scores])
        return self

    def __call__(self, X: np.ndarray) -> np.ndarray:
        return self.model(self._standardize(np.asarray(X, dtype=np.float64)))


def quantile_levels(values: np.ndarray, count: int) -> np.ndarray:
    lv = np.unique(np.quantile(values, np.linspace(0.02, 0.98, count)))
    return lv if len(lv) >= 2 else np.unique(np.r_[values.min(), values.max()])


# ---------------------------------------------------------------------------
# CP decomposition by alternating least squares
# ---------------------------------------------------------------------------


def khatri_rao(mats: Sequence[np.ndarray]) -> np.ndarray:
    """Column-wise Kronecker product; the first matrix varies slowest (C order)."""
    out = mats[0]
    for m in mats[1:]:
        out = (out[:, None, :] * m[None, :, :]).reshape(-1, m.shape[1])
    return out


def unfold(tensor: np.ndarray, mode: int) -> np.ndarray:
    return np.moveaxis(tensor, mode, 0).reshape(tensor.shape[mode], -1)


def cp_full(factors: Sequence[np.ndarray], offset: float = 0.0,
            weights: np.ndarray | None = None) -> np.ndarray:
    rank = factors[0].shape[1]
    w = np.ones(rank) if weights is None else np.asarray(weights)
    shape = tuple(f.shape[0] for f in factors)
    flat = khatri_rao(list(factors)) @ w
    return offset + flat.reshape(shape)


def _gram(K: np.ndarray, W: np.ndarray | None, X: np.ndarray):
    if W is None:
        H = K.T @ K
        return np.broadcast_to(H, (X.shape[0],) + H.shape), X @ K
    return np.einsum("jr,ij,js->irs", K, W, K), np.einsum("ij,jr->ir", W * X, K)


def mode_update(X: np.ndarray, W: np.ndarray | None, K: np.ndarray,
                constraints: Mapping[int, np.ndarray] | None = None,
                ridge: float = 1e-12) -> tuple[np.ndarray, dict]:
    """Solve one mode of a (weighted) CP fit through its normal equations.

    ``X`` is the mode unfolding (n, J), ``W`` matching nonnegative weights or
    ``None`` for uniform weights, ``K`` the Khatri-Rao product of the other
    modes (J, R). ``constraints`` maps a column ``r`` to a basis ``B`` (n, p):
    that column is ``B @ c`` with ``c`` solved jointly with the free columns.
    Returns the new factor (n, R) and the coefficients ``c`` per constrained
    column. Only (R x R) Gram blocks per row are formed, never the
    Kronecker-expanded design matrix.
    """
    n, R = X.shape[0], K.shape[1]
    H, rhs = _gram(K, W, X)
    constraints = dict(constraints or {})
    if not constraints:
        scale = np.trace(H, axis1=1, axis2=2) / R
        reg = ridge * np.maximum(scale, 1e-300)
        A = np.linalg.solve(H + reg[:, None, None] * np.eye(R), rhs[:, :, None])[:, :, 0]
        return A, {}
    cons = sorted(constraints)
    free = [r for r in range(R) if r not in constraints]
    nf = len(free)
    sizes = [constraints[r].shape[1] for r in cons]
    offs = np.r_[0, np.cumsum(sizes)].astype(int) + n * nf
    size = int(offs[-1])
    M = np.zeros((size, size))
    b = np.zeros(size)
    if nf:
        for i in range(n):
            sl = slice(i * nf, (i + 1) * nf)
            M[sl, sl] = H[i][np.ix_(free, free)]
            b[sl] = rhs[i, free]
    for a, s in enumerate(cons):
        Bs = constraints[s]
        cs = slice(offs[a], offs[a + 1])
        b[cs] = Bs.T @ rhs[:, s]
        for a2, s2 in enumerate(cons):
            Bt = constraints[s2]
            M[cs, offs[a2]:offs[a2 + 1]] = np.einsum("i,ip,iq->pq", H[:, s, s2], Bs, Bt)
        if nf:
            for i in range(n):
                block = H[i][free, s][:, None] * Bs[i][None, :]   # (nf, p)
                M[i * nf:(i + 1) * nf, cs] = block
                M[cs, i * nf:(i + 1) * nf] = block.T
    reg = ridge * max(float(np.trace(M)) / size, 1e-300)
    sol = np.linalg.solve(M + reg * np.eye(size), b)
    A = np.zeros((n, R))
    if nf:
        A[:, free] = sol[:n * nf].reshape(n, nf)
    coefs = {}
    for a, s in enumerate(cons):
        c = sol[offs[a]:offs[a + 1]]
        coefs[s] = c
        A[:, s] = constraints[s] @ c
    return A, coefs


def mode_update_kronecker(X, W, K, constraints=None):
    """Reference solve of :func:`mode_update` with the expanded design matrix."""
    n, J = X.shape
    R = K.shape[1]
    constraints = dict(constraints or {})
    free = [r for r in range(R) if r not in constraints]
    cons = sorted(constraints)
    cols = []
    eye = np.eye(n)
    for f in free:                                  # unknowns (i, f), i major
        cols.append(np.kron(eye, K[:, [f]]))       # (n*J, n)
    blocks = [np.stack(cols, 2).reshape(n * J, n * len(free))] if free else []
    for s in cons:
        B = constraints[s]
        blocks.append(np.kron(B, K[:, [s]]))        # rows (i, j)
    D = np.hstack(blocks)
    w = np.ones(n * J) if W is None else W.reshape(-1)
    sw = np.sqrt(w)
    sol = np.linalg.lstsq(D * sw[:, None], X.reshape(-1) * sw, rcond=None)[0]
    A = np.zeros((n, R))
    if free:
        A[:, free] = sol[:n * len(free)].reshape(n, len(free))
    pos = n * len(free)
    coefs = {}
    for s in cons:
        p = constraints[s].shape[1]
        coefs[s] = sol[pos:pos + p]
        A[:, s] = constraints[s] @ coefs[s]
        pos += p
    return A, coefs


@dataclass
class CPResult:
    """Gauge-normalized CP model ``offset + sum_r weights[r] * prod_m factors[m][:, r]``."""

    factors: list
    weights: np.ndarray
    offset: float
    max_error: float
    rms_error: float
    normalization: dict = field(default_factory=dict)
    coefficients: dict = field(default_factory=dict)   # (mode, column) -> span coefficients
    sweeps: int = 0
    raw: list | None = None                          # unnormalized factors (warm starts)

    def full(self) -> np.ndarray:
        return cp_full(self.factors, self.offset, self.weights)


def gauge(factors: Sequence[np.ndarray], offset: float = 0.0) -> tuple[list, np.ndarray, dict]:
    """Unit-RMS columns with a canonical sign; ranks ordered by |weight|.

    The sign makes each column's sum nonnegative (ties: its largest-magnitude
    entry positive). The removed scales and signs go into the weights and are
    recorded, so child targets are reproducible and similar decompositions
    hash alike.
    """
    R = factors[0].shape[1]
    weights = np.ones(R)
    units, scales, signs = [], [], []
    for A in factors:
        A = np.array(A, dtype=np.float64)
        rms = np.sqrt(np.mean(A ** 2, 0))
        rms = np.where(rms > 0, rms, 1.0)
        total = A.sum(0)
        peak = A[np.argmax(np.abs(A), 0), np.arange(R)]
        sign = np.where(np.abs(total) > 1e-12 * rms * len(A), np.sign(total), np.sign(peak))
        sign = np.where(sign == 0, 1.0, sign)
        units.append(A / (rms * sign))
        weights = weights * rms * sign
        scales.append(rms.tolist())
        signs.append(sign.tolist())
    order = np.argsort(-np.abs(weights), kind="stable")
    units = [U[:, order] for U in units]
    norm = dict(order=order.tolist(), scales=[[s[k] for k in order] for s in scales],
                signs=[[s[k] for k in order] for s in signs], offset=float(offset))
    return units, weights[order], norm


def _init_factors(X: np.ndarray, rank: int, rng: np.random.Generator, svd: bool) -> list:
    factors = []
    for m in range(X.ndim):
        n = X.shape[m]
        A = rng.normal(size=(n, rank))
        if svd:
            U, S, _ = np.linalg.svd(unfold(X, m), full_matrices=False)
            k = min(rank, U.shape[1])
            A[:, :k] = U[:, :k] * (S[:k] ** (1.0 / X.ndim))
        factors.append(A)
    return factors


def _project(B: np.ndarray, col: np.ndarray) -> np.ndarray:
    c = np.linalg.lstsq(B, col, rcond=None)[0]
    return B @ c


def _sweep(X, W, factors, offset, constraints, use_offset):
    coefs = {}
    for m in range(X.ndim):
        others = [factors[k] for k in range(X.ndim) if k != m]
        K = khatri_rao(others)
        cons = {r: B for (mm, r), B in constraints.items() if mm == m}
        A, c = mode_update(unfold(X - offset, m), None if W is None else unfold(W, m), K, cons)
        factors[m] = A
        coefs.update({(m, r): v for r, v in c.items()})
    model = cp_full(factors)
    if use_offset:
        diff = X - model
        offset = float(np.average(diff, weights=W)) if W is not None else float(diff.mean())
    return factors, offset, coefs, model + offset


def cp_als(T: np.ndarray, mask: np.ndarray | None, rank: int, *, starts: int = 3,
           iterations: int = 50, lawson: int = 0, lawson_sweeps: int = 2,
           constraints: Mapping[tuple[int, int], np.ndarray] | None = None,
           init: Sequence[np.ndarray] | None = None, init_offset: float | None = None,
           offset: bool = True, seed: int = 0, tol: float = 1e-10,
           error_fn=None, counter: dict | None = None,
           scale: np.ndarray | None = None) -> CPResult:
    """Masked CP-ALS with EM imputation, seeded restarts and Lawson reweighting.

    ``mask`` marks observed cells (``None``: all). Holes are imputed by the
    current model before every sweep (EM). ``lawson`` outer steps multiply
    the observed cells' weights by their absolute residuals (Lawson's
    algorithm), so the fit approaches the minimax fit; holes keep the mean
    weight. ``constraints`` maps ``(mode, column)`` to a basis ``B``: that
    column stays in ``span(B)``. ``error_fn(model)`` returns the maximum error
    to minimize across starts and Lawson steps (default: observed cells).
    ``init`` warm-starts the first start from given factors. ``scale``
    (positive, the tensor's shape) gives per-cell error denominators: the
    fit then minimizes ``(model - T) / scale`` (weights ``1/scale**2``, and
    Lawson and the default error use the scaled residual). ``None`` keeps
    the unweighted fit bit for bit.
    """
    T = np.asarray(T, dtype=np.float64)
    mask = np.ones(T.shape, dtype=bool) if mask is None else np.asarray(mask, dtype=bool)
    if not mask.any():
        raise ValueError("no observed cells")
    constraints = dict(constraints or {})
    rng = np.random.default_rng(seed)
    fill = float(T[mask].mean())
    counter = counter if counter is not None else {}
    cells = T.size
    W0 = inv = None
    if scale is not None:
        scale = np.asarray(scale, dtype=np.float64)
        if scale.shape != T.shape or not (np.isfinite(scale[mask]).all() and (scale[mask] > 0).all()):
            raise ValueError("scale must be positive and finite on observed cells")
        inv = np.where(mask, 1.0 / np.where(mask, scale, 1.0), 1.0)
        W0 = inv ** 2
        W0 = np.where(mask, W0 / W0[mask].mean(), 1.0)

    def masked_loss(model):
        if W0 is None:
            return float(np.mean((model[mask] - T[mask]) ** 2))
        return float(np.mean(W0[mask] * (model[mask] - T[mask]) ** 2))

    def err(model):
        if error_fn is not None:
            return float(error_fn(model))
        if inv is None:
            return float(np.max(np.abs(model[mask] - T[mask])))
        return float(np.max(np.abs(model[mask] - T[mask]) * inv[mask]))

    best = None
    for start in range(max(1, starts)):
        if start == 0 and init is not None:
            factors = [np.array(A, dtype=np.float64) for A in init]
            b = fill if init_offset is None else float(init_offset)
        elif W0 is None:
            X0 = np.where(mask, T, fill)
            factors = _init_factors(X0 - X0.mean(), rank, rng, svd=start == 0)
            b = float(X0.mean()) if offset else 0.0
        else:
            # Weighted (objective-scaled) fits start without an offset: with
            # weights ~1/|T|^2 an offset at the plain mean is a poor basin that
            # ALS leaves only very slowly.
            X0 = np.where(mask, T, fill)
            factors = _init_factors(X0, rank, rng, svd=start == 0)
            b = 0.0
        for (m, r), B in constraints.items():
            factors[m][:, r] = _project(B, factors[m][:, r])
        model = cp_full(factors) + b
        X = np.where(mask, T, model)
        previous = np.inf
        sweeps = 0
        coefs: dict = {}
        for it in range(iterations):
            old, old_b = [f.copy() for f in factors], b
            factors, b, coefs, model = _sweep(X, W0, factors, b, constraints, offset)
            sweeps += 1
            loss = masked_loss(model)
            # Line-search extrapolation (Bro 1998): step past the ALS update by
            # a growing factor and keep it only if the masked loss decreases.
            # Span constraints are linear, so extrapolated columns stay in span.
            step = max(1.0, (it + 1) ** (1.0 / 3.0))
            if step > 1.0:
                trial = [o + step * (f - o) for o, f in zip(old, factors)]
                trial_b = old_b + step * (b - old_b)
                trial_model = cp_full(trial) + trial_b
                trial_loss = masked_loss(trial_model)
                if trial_loss < loss:
                    factors, b, model, loss = trial, trial_b, trial_model, trial_loss
                    for (m, r), c in list(coefs.items()):
                        coefs[(m, r)] = np.linalg.lstsq(constraints[(m, r)], factors[m][:, r],
                                                        rcond=None)[0]
            X = np.where(mask, T, model)
            if np.isfinite(previous) and abs(previous - loss) <= tol * max(1e-12, previous):
                break
            previous = loss
        cand = (err(model), [f.copy() for f in factors], b, dict(coefs), model)
        local_best = cand
        if lawson:
            W = np.ones(T.shape) if W0 is None else W0.copy()
            for _ in range(lawson):
                r = np.abs(model - T) if inv is None else np.abs(model - T) * inv
                r = np.where(mask, r, 0.0)
                peak = r[mask].max()
                if not peak > 0:
                    break
                W = np.where(mask, W * np.maximum(r, 1e-6 * peak), 0.0)
                W = W / W[mask].mean()
                W = np.where(mask, W, 1.0)
                for _ in range(lawson_sweeps):
                    factors, b, coefs, model = _sweep(X, W, factors, b, constraints, offset)
                    sweeps += 1
                    X = np.where(mask, T, model)
                e = err(model)
                if e < local_best[0]:
                    local_best = (e, [f.copy() for f in factors], b, dict(coefs), model)
        counter["als_sweeps"] = counter.get("als_sweeps", 0) + sweeps
        counter["als_cells"] = counter.get("als_cells", 0) + sweeps * cells
        if best is None or local_best[0] < best[0]:
            best = local_best + (sweeps,)
    e, factors, b, coefs, model, sweeps = best
    units, weights, norm = gauge(factors, b)
    rms = float(np.sqrt(np.mean((model[mask] - T[mask]) ** 2)))
    return CPResult(units, weights, b, e, rms, norm, coefs, sweeps, raw=factors)


def cp_refine(T: np.ndarray, mask: np.ndarray | None, result: CPResult, *, iterations: int,
              offset: bool = True, scale: np.ndarray | None = None,
              counter: dict | None = None, method: str = "dense") -> CPResult:
    """Joint Gauss-Newton (trust-region) refinement of every CP factor (0.13.1).

    ALS converges slowly on nearly collinear factors ("swamps"); a joint
    least-squares step on all factors and the offset does not. Starts from
    ``result.raw`` and returns the better of the two by maximum error on the
    observed cells (scaled by ``scale`` when given). Unconstrained only.
    """
    from scipy.optimize import least_squares

    T = np.asarray(T, dtype=np.float64)
    mask = np.ones(T.shape, dtype=bool) if mask is None else np.asarray(mask, dtype=bool)
    counter = counter if counter is not None else {}
    if result.raw is None or iterations < 1:
        return result
    shapes = [A.shape for A in result.raw]
    rank = shapes[0][1]
    sizes = [n * rank for n, _ in shapes]
    idx = np.nonzero(mask)
    target = T[idx]
    inv = None if scale is None else 1.0 / np.asarray(scale, dtype=np.float64)[idx]
    ndim = len(shapes)

    def unpack(x):
        factors, k = [], 0
        for (n, _), size in zip(shapes, sizes):
            factors.append(x[k:k + size].reshape(n, rank))
            k += size
        return factors, (x[k] if offset else 0.0)

    def rows(factors):
        return [A[i] for A, i in zip(factors, idx)]      # (cells, rank) per mode

    def fun(x):
        factors, b = unpack(x)
        parts = rows(factors)
        model = np.prod(parts, axis=0).sum(1) + b
        r = model - target
        counter["als_cells"] = counter.get("als_cells", 0) + T.size
        return r if inv is None else r * inv

    def jac(x):
        factors, _ = unpack(x)
        parts = rows(factors)
        cells = len(target)
        J = np.zeros((cells, sum(sizes) + int(offset)))
        k = 0
        for m in range(ndim):
            other = np.prod([parts[q] for q in range(ndim) if q != m], axis=0)   # (cells, rank)
            n = shapes[m][0]
            cols = k + idx[m][:, None] * rank + np.arange(rank)[None, :]
            np.put_along_axis(J, cols, other, axis=1)
            k += n * rank
        if offset:
            J[:, -1] = 1.0
        counter["als_cells"] = counter.get("als_cells", 0) + T.size * rank
        return J if inv is None else J * inv[:, None]

    x0 = np.concatenate([A.ravel() for A in result.raw] + ([np.array([result.offset])] if offset else []))
    if method == "structured":
        x, nfev = _structured_gn(x0, shapes, sizes, idx, target, inv, offset, iterations, counter, T.size)
        if x is None:
            return result
        fit = type("Fit", (), dict(x=x, nfev=nfev))
    else:
        try:
            with np.errstate(all="ignore"):
                fit = least_squares(fun, x0, jac=jac, method="trf", max_nfev=iterations, x_scale="jac",
                                    xtol=1e-15, ftol=1e-15, gtol=1e-15)
        except (ValueError, np.linalg.LinAlgError):
            return result
    if not np.isfinite(fit.x).all():
        return result
    factors, b = unpack(fit.x)
    factors = [np.array(A) for A in factors]
    model = cp_full(factors) + b
    resid = np.abs(model[mask] - T[mask])
    if scale is not None:
        resid = resid / np.asarray(scale, dtype=np.float64)[mask]
    e = float(resid.max())
    counter["refine_evaluations"] = counter.get("refine_evaluations", 0) + int(fit.nfev)
    if not e < result.max_error:
        return result
    units, weights, norm = gauge(factors, b)
    rms = float(np.sqrt(np.mean((model[mask] - T[mask]) ** 2)))
    return CPResult(units, weights, float(b), e, rms, norm, {}, result.sweeps, raw=factors)


def _structured_gn(x0, shapes, sizes, idx, target, inv, offset, iterations, counter, n_cells):
    """Levenberg-Marquardt on the CP normal equations without a dense Jacobian (0.13.2).

    ``J^T J`` is assembled block by block from per-cell products of the other
    modes' rows (``O(cells * rank^2)`` per block) and ``J^T r`` by bincount, so
    memory is ``O(params^2)``, not ``O(cells * params)``. Each accepted or
    rejected step costs one residual evaluation; stops after ``iterations``
    evaluations or when the relative decrease stalls.
    """
    rank = shapes[0][1]
    ndim = len(shapes)
    P = sum(sizes) + int(offset)
    starts = np.cumsum([0] + sizes)
    w = np.ones(len(target)) if inv is None else inv
    w2 = w * w

    def unpack(x):
        return [x[starts[m]:starts[m + 1]].reshape(shapes[m][0], rank) for m in range(ndim)], \
            (x[-1] if offset else 0.0)

    def residual(x):
        factors, b = unpack(x)
        parts = [A[i] for A, i in zip(factors, idx)]
        counter["als_cells"] = counter.get("als_cells", 0) + n_cells
        return parts, (np.prod(parts, axis=0).sum(1) + b - target)

    def normal(parts, r):
        others = [np.prod([parts[q] for q in range(ndim) if q != m], axis=0) for m in range(ndim)]
        H = np.zeros((P, P))
        g = np.zeros(P)
        wr = w2 * r
        for m in range(ndim):
            n_m = shapes[m][0]
            cols_m = idx[m][:, None] * rank + np.arange(rank)[None, :]       # (cells, rank)
            g[starts[m]:starts[m + 1]] = np.bincount(cols_m.ravel(), (others[m] * wr[:, None]).ravel(),
                                                     minlength=n_m * rank)
            for q in range(m, ndim):
                n_q = shapes[q][0]
                cols_q = idx[q][:, None] * rank + np.arange(rank)[None, :]
                flat = (cols_m[:, :, None] * (n_q * rank) + cols_q[:, None, :]).ravel()
                vals = (others[m][:, :, None] * others[q][:, None, :] * w2[:, None, None]).ravel()
                block = np.bincount(flat, vals, minlength=n_m * rank * n_q * rank).reshape(n_m * rank, n_q * rank)
                H[starts[m]:starts[m + 1], starts[q]:starts[q + 1]] = block
                if q != m:
                    H[starts[q]:starts[q + 1], starts[m]:starts[m + 1]] = block.T
            if offset:
                col = np.bincount(cols_m.ravel(), (others[m] * w2[:, None]).ravel(), minlength=n_m * rank)
                H[starts[m]:starts[m + 1], -1] = col
                H[-1, starts[m]:starts[m + 1]] = col
        if offset:
            H[-1, -1] = w2.sum()
            g[-1] = wr.sum()
        counter["als_cells"] = counter.get("als_cells", 0) + n_cells * rank * rank
        return H, g

    x = np.array(x0, dtype=np.float64)
    with np.errstate(all="ignore"):
        parts, r = residual(x)
        cost = float(np.sum((w * r) ** 2))
        if not np.isfinite(cost):
            return None, 1
        lam, nfev = 1e-3, 1
        H, g = normal(parts, r)
        while nfev < iterations:
            diag = np.diag(H).copy()
            diag[diag <= 0] = 1.0
            try:
                step = np.linalg.solve(H + lam * np.diag(diag), -g)
            except np.linalg.LinAlgError:
                lam *= 10
                nfev += 1
                continue
            trial = x + step
            parts_t, r_t = residual(trial)
            nfev += 1
            new = float(np.sum((w * r_t) ** 2))
            if np.isfinite(new) and new < cost:
                stalled = cost - new <= 1e-15 * cost
                x, cost, parts, r = trial, new, parts_t, r_t
                lam = max(lam / 3, 1e-12)
                if stalled or cost == 0.0:
                    break
                H, g = normal(parts, r)
            else:
                lam *= 4
                if lam > 1e12:
                    break
    counter["refine_evaluations_structured"] = counter.get("refine_evaluations_structured", 0) + nfev
    return x, nfev


# ---------------------------------------------------------------------------
# Groupings and grouped tensors
# ---------------------------------------------------------------------------


def set_partitions(items: Sequence) -> list[tuple[tuple, ...]]:
    """All partitions of ``items`` into nonempty blocks (canonical order)."""
    items = list(items)
    if not items:
        return [()]
    first, rest = items[0], items[1:]
    out = []
    for part in set_partitions(rest):
        out.append(((first,),) + part)
        for k in range(len(part)):
            out.append(part[:k] + ((first,) + part[k],) + part[k + 1:])
    return [tuple(sorted((tuple(sorted(b)) for b in p), key=lambda b: (b[0], len(b)))) for p in out]


def groupings(variables: Sequence[str], max_groupings: int, seed: int = 0) -> list[tuple[tuple[str, ...], ...]]:
    """Partitions of ``variables`` into at least two groups.

    All of them when there are at most ``max_groupings``; otherwise a seeded
    random sample that always contains the all-singletons partition and at
    least one two-group partition. Deterministic for a seed.
    """
    variables = tuple(sorted(variables))
    if len(variables) < 2:
        return []
    order = {v: k for k, v in enumerate(variables)}
    parts = [p for p in set_partitions(variables) if len(p) >= 2]
    parts = sorted(set(parts), key=lambda p: (len(p), [[order[v] for v in b] for b in p]))
    if len(parts) <= max_groupings:
        return parts
    rng = np.random.default_rng(seed)
    singles = tuple((v,) for v in variables)
    twos = [p for p in parts if len(p) == 2]
    keep = {singles, twos[int(rng.integers(len(twos)))]}
    rest = [p for p in parts if p not in keep]
    picks = rng.choice(len(rest), max(0, max_groupings - len(keep)), replace=False)
    keep |= {rest[i] for i in picks}
    return [p for p in parts if p in keep]


def group_tensor(T: np.ndarray, variables: Sequence[str], grouping) -> np.ndarray:
    """Reshape a tensor over ``variables`` into one mode per group (C order)."""
    axes = [variables.index(v) for g in grouping for v in g]
    moved = np.transpose(T, axes)
    sizes = []
    pos = 0
    for g in grouping:
        sizes.append(int(np.prod(moved.shape[pos:pos + len(g)])))
        pos += len(g)
    return moved.reshape(sizes)


def ungroup_tensor(G: np.ndarray, shape: Sequence[int], variables: Sequence[str], grouping) -> np.ndarray:
    axes = [variables.index(v) for g in grouping for v in g]
    moved_shape = [shape[a] for a in axes]
    moved = G.reshape(moved_shape)
    return np.transpose(moved, np.argsort(axes))


def group_support(levels: Mapping[str, np.ndarray], group: Sequence[str]) -> dict[str, np.ndarray]:
    """Coordinates of the product grid of ``group``'s levels (C order)."""
    mesh = np.meshgrid(*[levels[v] for v in group], indexing="ij")
    return {v: m.reshape(-1) for v, m in zip(group, mesh)}


def tensor_key(T: np.ndarray, mask: np.ndarray | None) -> str:
    h = hashlib.blake2b(digest_size=12)
    h.update(np.ascontiguousarray(np.nan_to_num(np.round(T, 12))).tobytes())
    if mask is not None:
        h.update(np.packbits(mask).tobytes())
    h.update(str(T.shape).encode())
    return h.hexdigest()


# ---------------------------------------------------------------------------
# Analysis of a training target
# ---------------------------------------------------------------------------


@dataclass
class TargetTensor:
    """A slot target on a product grid of some variables (holes allowed)."""

    variables: tuple[str, ...]
    levels: dict                         # variable -> levels
    values: np.ndarray                   # tensor, NaN in holes
    mask: np.ndarray
    support: GridSupport | None = None   # row mapping, for root targets
    rows: np.ndarray | None = None       # per-row target, for root targets
    scale: np.ndarray | None = None      # per-cell objective denominators (root y)

    @property
    def shape(self):
        return self.values.shape

    def key(self) -> str:
        return tensor_key(self.values, self.mask)


@dataclass
class Analysis:
    """Stage-1 state shared by one fit: supports, root tensors, the error table."""

    variables: tuple[str, ...]
    support: GridSupport | None
    log_tensor: TargetTensor | None
    y_tensor: TargetTensor | None
    groupings: list
    table: dict                           # (grouping, rank) -> max error on the rows
    report: dict
    cache: dict = field(default_factory=dict)

    @property
    def table_tensor(self):
        """The tensor the table decomposes: ln(s·y) if defined, else y."""
        return self.log_tensor if self.log_tensor is not None else self.y_tensor

    def errors_for(self, grouping, rank) -> float | None:
        return self.table.get((grouping, rank))

    def y_table(self, config, seed: int = 0, cells=None, counter=None) -> dict:
        """0.13.2: the Stage-1 table of the root ``y`` tensor (objective errors).

        Computed lazily, one (grouping, rank) cell at a time; ``cells`` limits
        it to some cells. Only needed when the main table is in log space.
        """
        table = self.cache.setdefault("y_table", {})
        base = self.y_tensor
        if base is None or self.support is None:
            return table
        cells = cells if cells is not None else [(g, r) for g in self.groupings
                                                 for r in range(1, config.max_rank + 1)]
        counter = counter if counter is not None else self.cache.setdefault("y_table_counter", {})
        y = base.rows if base.rows is not None else None
        for grouping, rank in cells:
            if (grouping, rank) in table:
                continue
            G = group_tensor(base.values, self.variables, grouping)
            M = group_tensor(base.mask, self.variables, grouping)
            S = group_tensor(np.where(base.mask, base.scale, 1.0), self.variables, grouping) \
                if base.scale is not None else None
            try:
                result = cp_als(np.where(M, G, 0.0), M, rank, starts=config.table_starts,
                                iterations=config.table_iterations, lawson=0, seed=seed + rank,
                                counter=counter, scale=S)
            except (np.linalg.LinAlgError, ValueError, FloatingPointError):
                table[(grouping, rank)] = float("inf")
                continue
            full = ungroup_tensor(result.full(), self.support.shape, self.variables, grouping)
            if y is not None:
                d = self.cache.get("y_rows_scale")
                with np.errstate(all="ignore"):
                    diff = np.abs(self.support.at_rows(full) - y)
                    err = float(np.max(diff / d)) if d is not None else float(np.max(diff))
            else:
                err = float(result.max_error)
            table[(grouping, rank)] = err if np.isfinite(err) else float("inf")
        return table

    def log_evidence(self, config, seed: int = 0, counter=None):
        """Best Stage-1 errors as relative errors: (ln-y table, y table at that cell)."""
        if self.log_tensor is None or not self.table:
            return None
        cell, err = min(self.table.items(), key=lambda kv: kv[1])
        if not math.isfinite(err):
            return None
        y_err = self.y_table(config, seed, cells=[cell], counter=counter).get(cell)
        if y_err is None:
            return None
        return float(math.expm1(err)), float(y_err)


def target_sign(y: np.ndarray) -> int:
    """+1 if every target is positive, -1 if every target is negative, else 0."""
    y = np.asarray(y)
    return 1 if (y > 0).all() else (-1 if (y < 0).all() else 0)


def analyze(arrays: Mapping[str, np.ndarray], y: np.ndarray, variables: Sequence[str], config,
            *, seed: int = 0, objective=None) -> Analysis:
    """Training-only separability analysis on ``variables``.

    ``config`` is a :class:`~nsr_engine.neural_config.SeparationConfig` and
    ``objective`` a :class:`~nsr_engine.relative.Objective` (default:
    relative). Sign-definite targets are analysed in log space, ``ln(s·y)``
    with ``s`` their common sign, and the error table is in log units.
    Targets with mixed signs or zeros have no log tensor: the table
    decomposes ``y`` itself and measures the objective's error
    ``|model - y| / d`` on the rows. The root ``y`` tensor always carries
    the objective's per-cell denominators, so a direct separation of ``y``
    minimizes the selected objective.
    """
    from nsr_engine.relative import RELATIVE

    objective = objective or RELATIVE
    variables = tuple(variables)
    y = objective.checked(y)
    sign = target_sign(y)
    logy = np.log(sign * y) if sign else None
    d_rows = objective.scale(y)
    counter: dict = {}
    report: dict = dict(variables=list(variables), rows=int(len(y)), target_sign=sign,
                        objective=objective.to_dict())
    if len(variables) < 2:
        report["usable"] = False
        report["reason"] = "fewer_than_two_variables"
        return Analysis(variables, None, None, None, [], {}, report)

    def cell_scale(values):
        # Denominators of the cell means. A cell whose mean is ~0 under the
        # pure relative objective (mixed-sign duplicates) gets the smallest
        # nonzero magnitude, so every observed cell has a finite weight.
        with np.errstate(invalid="ignore"):
            d = objective.scale(np.nan_to_num(values))
        positive = d[d > 0]
        return np.where(d > 0, d, positive.min() if positive.size else 1.0)

    support, grid_report = detect_grid(arrays, variables, max_levels=config.max_grid_levels,
                                       max_cells=config.max_cells, min_coverage=config.grid_coverage)
    report["grid"] = grid_report
    log_tensor = None
    if support is not None:
        Ty, mask_y, _ = support.cell_tensor(y)
        levels = dict(zip(variables, support.levels))
        if sign:
            T, mask, _ = support.cell_tensor(logy)
            report["noise_log"] = duplicate_noise(support, logy)
            log_tensor = TargetTensor(variables, levels, T, mask, support, logy)
        else:
            report["noise_y"] = duplicate_noise(support, y)
        y_tensor = TargetTensor(variables, levels, Ty, mask_y, support, y, scale=cell_scale(Ty))
        report["source"] = "grid"
    else:
        X = np.column_stack([arrays[v] for v in variables])
        try:
            surrogate = Surrogate(folds=config.surrogate_folds, max_rows=config.surrogate_rows,
                                  seed=seed).fit(X, logy if sign else y)
        except ValueError:
            report.update(usable=False, reason="surrogate_failed", source="surrogate")
            return Analysis(variables, None, None, None, [], {}, report)
        count = max(2, min(config.surrogate_levels,
                           int(math.floor(config.max_cells ** (1.0 / len(variables))))))
        lv = [quantile_levels(X[:, j], count) for j in range(len(variables))]
        support = GridSupport(variables, lv, "surrogate", coords=X)
        mesh = np.stack(np.meshgrid(*lv, indexing="ij"), -1).reshape(-1, len(variables))
        T = surrogate(mesh).reshape(support.shape)
        mask = np.ones(T.shape, dtype=bool)
        levels = dict(zip(variables, lv))
        if sign:
            log_tensor = TargetTensor(variables, levels, T, mask, support, logy)
            Ty = sign * np.exp(T)
        else:
            Ty = T
        y_tensor = TargetTensor(variables, levels, Ty, mask, support, y, scale=cell_scale(Ty))
        report["source"] = "surrogate"
        report["surrogate"] = surrogate.report
        report["surrogate_space"] = "log" if sign else "y"
        report["surrogate_levels"] = [int(len(v)) for v in lv]
    # The table decomposes ln(s·y) when the targets have one sign, y otherwise.
    base = log_tensor if log_tensor is not None else y_tensor
    row_target = logy if log_tensor is not None else y
    row_scale = None if log_tensor is not None else d_rows
    parts = groupings(variables, config.max_groupings, seed)
    table: dict = {}
    cache: dict = {}
    rows_table = []
    for grouping in parts:
        G = group_tensor(base.values, variables, grouping)
        M = group_tensor(base.mask, variables, grouping)
        S = None if base.scale is None or log_tensor is not None else group_tensor(
            np.where(base.mask, base.scale, 1.0), variables, grouping)
        entry = dict(grouping=[list(g) for g in grouping])
        previous = None
        for rank in range(1, config.max_rank + 1):

            def row_error(model, grouping=grouping):
                full = ungroup_tensor(model, support.shape, variables, grouping)
                diff = np.abs(support.at_rows(full) - row_target)
                return np.max(diff if row_scale is None else diff / row_scale)

            init = None
            if previous is not None:
                # Warm start rank R from rank R - 1 plus a small seeded column.
                grow = np.random.default_rng(seed + rank)
                init = [np.column_stack([A, 1e-2 * grow.normal(size=len(A))]) for A in previous.raw]
            # A screening fit: the table is a diagnostic and optional policy
            # input. The (grouping, rank) the policy picks is refitted with the
            # full ALS settings when first used.
            try:
                result = cp_als(np.where(M, G, 0.0), M, rank, starts=config.table_starts,
                                iterations=config.table_iterations, lawson=0,
                                seed=seed + rank, error_fn=row_error, counter=counter,
                                init=init, init_offset=None if previous is None else previous.offset,
                                scale=S)
            except (np.linalg.LinAlgError, FloatingPointError, ValueError) as err:
                # 0.13.2: a numerical failure removes one table cell, not the fit.
                failures = report.setdefault("numeric_failures", [])
                failures.append(dict(grouping=[list(g) for g in grouping], rank=rank,
                                     error=type(err).__name__))
                previous = None
                table[(grouping, rank)] = math.inf
                entry[f"rank{rank}"] = dict(failed=type(err).__name__)
                continue
            previous = result
            table[(grouping, rank)] = result.max_error
            if log_tensor is not None:
                entry[f"rank{rank}"] = dict(max_abs_log=result.max_error,
                                            max_relative=float(math.expm1(result.max_error)),
                                            rms_cells=result.rms_error)
            else:
                entry[f"rank{rank}"] = dict(max_error=result.max_error, rms_cells=result.rms_error)
        rows_table.append(entry)
    report.update(usable=True, groupings=rows_table, max_rank=config.max_rank,
                  table_space="log" if log_tensor is not None else "y",
                  table_fit=dict(starts=config.table_starts, iterations=config.table_iterations,
                                 lawson=0),
                  work=dict(als_sweeps=counter.get("als_sweeps", 0),
                            als_cells=counter.get("als_cells", 0)),
                  scale=dict(log_y_range=float(np.ptp(logy))) if sign
                  else dict(y_range=float(np.ptp(y))))
    if rows_table:
        best = min(((e, g, r) for (g, r), e in table.items()), key=lambda v: v[0])
        key = "max_abs_log" if log_tensor is not None else "max_error"
        report["best"] = {"grouping": [list(g) for g in best[1]], "rank": best[2], key: best[0]}
    cache["y_rows_scale"] = d_rows
    return Analysis(variables, support, log_tensor, y_tensor, parts, table, report, cache)


# ---------------------------------------------------------------------------
# Child fits and the linear outer coefficients
# ---------------------------------------------------------------------------


def unit_column(col: np.ndarray) -> tuple[np.ndarray, float]:
    """Unit-RMS column with the canonical sign of :func:`gauge`, and its scale."""
    col = np.asarray(col, dtype=np.float64)
    rms = float(np.sqrt(np.mean(col ** 2))) or 1.0
    total = float(col.sum())
    sign = np.sign(total) if abs(total) > 1e-12 * rms * len(col) else np.sign(col[np.argmax(np.abs(col))])
    sign = sign or 1.0
    return col / (rms * sign), rms * sign


def absolute_minimax(program, arrays, n: int, target: np.ndarray, starts, *, iterations: int,
                     loss: str = "absolute", counter: dict | None = None, warm_rows: bool = False):
    """Fit a signed target by minimax SLP. Returns (prediction, theta, max error).

    ``loss="absolute"`` minimizes ``max |f - t|``. ``loss="exp_relative"``
    minimizes ``max |exp((f - t) / s) - 1|`` with ``s`` the RMS of ``t``, a
    positive-target relative error that equals ``|f - t| / s`` to first order.
    A signed target never goes through the positive-target solver. Returns
    ``(None, (), inf)`` if no start is finite.

    0.13.5 ``warm_rows``: after the first LP, each LP's constraint set starts
    from the rows with the largest linearized errors at the previous step
    (``2 * (m + 1)`` of them) and grows by constraint generation until every
    row holds, as in the main fits; the optimum is the all-row one.
    """
    from nsr_engine.freeconst import FitStats
    from nsr_engine.relative import _affine, _step

    counter = counter if counter is not None else {}
    target = np.asarray(target, dtype=np.float64)
    scale = float(np.sqrt(np.mean(target ** 2))) or 1.0
    stats = FitStats()

    def residual(theta, jac=False):
        counter["evaluations"] = counter.get("evaluations", 0) + 1
        with np.errstate(all="ignore"):
            if jac:
                pair = program.evaluate_jac(arrays, theta, n)
                if pair is None:
                    return None
                pred, J = pair
                J = np.broadcast_to(J, (n, program.n_params))
            else:
                pred = program.evaluate(arrays, theta, n)
                if pred is None:
                    return None
            pred = np.broadcast_to(np.asarray(pred, dtype=np.float64), (n,))
            diff = pred - target
            if loss == "exp_relative":
                e = np.exp(diff / scale)
                r = e - 1.0
                if jac:
                    J = J * (e / scale)[:, None]
            else:
                r = diff
        if not np.isfinite(r).all() or (jac and not np.isfinite(J).all()):
            return None
        return (pred, r, J) if jac else (pred, r)

    m = program.n_params
    if not m:
        out = residual(np.zeros(0))
        if out is None:
            return None, (), np.inf
        return out[0].copy(), (), float(np.max(np.abs(out[1])))
    best = None
    for start in starts:
        start = np.asarray(start, dtype=np.float64)
        if start.shape != (m,) or not np.isfinite(start).all():
            continue
        out = residual(start)
        if out is not None:
            e = float(np.max(np.abs(out[1])))
            if best is None or e < best[0]:
                best = (e, start, out[0])
    if best is None:
        return None, (), np.inf
    loss_value, theta, pred = best
    direct = _affine(program.root) and loss == "absolute"
    radius = 1.0
    rows = np.arange(n)
    every = rows
    keep = 2 * (m + 1)
    for _ in range(iterations):
        lin = residual(theta, jac=True)
        if lin is None:
            break
        _, r, J = lin
        limit = radius * np.maximum(1.0, np.abs(theta))
        bounds = [(None, None)] * m if direct else [(-v, v) for v in limit]
        lp_started = time.perf_counter()
        try:
            step = _step(r, J, bounds, rows, stats)
        except (ValueError, RuntimeError, ArithmeticError):
            if rows is every:
                counter["lp_seconds"] = counter.get("lp_seconds", 0.0) + time.perf_counter() - lp_started
                break
            try:          # a warm constraint set that failed: all rows, as without it
                step = _step(r, J, bounds, every, stats)
            except (ValueError, RuntimeError, ArithmeticError):
                counter["lp_seconds"] = counter.get("lp_seconds", 0.0) + time.perf_counter() - lp_started
                break
        # 0.13.6: seconds inside the step LPs (the ``lp`` timer sections), so the
        # child-search counters and the timer table measure the same thing.
        counter["lp_seconds"] = counter.get("lp_seconds", 0.0) + time.perf_counter() - lp_started
        if warm_rows and n > keep:
            with np.errstate(all="ignore"):
                lin_err = np.abs(r + J @ step)
            if np.isfinite(lin_err).all():
                rows = np.sort(np.argpartition(-lin_err, keep - 1)[:keep])
                counter["warm_lps"] = counter.get("warm_lps", 0) + 1
        before = loss_value
        for factor in ((1.0,) if direct else (1.0, 0.5, 0.25, 0.125)):
            trial = theta + factor * step
            out = residual(trial)
            if out is None:
                continue
            e = float(np.max(np.abs(out[1])))
            if e < loss_value:
                theta, loss_value, pred = trial, e, out[0]
                break
        if direct or np.max(np.abs(step)) <= 1e-10 or loss_value == 0:
            break
        radius = min(64.0, radius * 2) if loss_value < before else radius / 4
        if radius < 1e-7:
            break
    counter["lp_calls"] = counter.get("lp_calls", 0) + stats.extra.get("lp_calls", 0)
    if loss == "exp_relative":
        loss_value = float(np.max(np.abs(pred - target)))
    return pred.copy(), tuple(map(float, theta)), loss_value


def minimax_linear(basis: np.ndarray, target: np.ndarray) -> np.ndarray | None:
    """Coefficients ``c`` minimizing ``max |basis @ c - target|`` by one LP."""
    from scipy.optimize import linprog

    n, p = basis.shape
    A = np.vstack((np.column_stack((basis, -np.ones(n))), np.column_stack((-basis, -np.ones(n)))))
    b = np.r_[target, -target]
    result = linprog(np.r_[np.zeros(p), 1.0], A_ub=A, b_ub=b, bounds=[(None, None)] * p + [(0, None)],
                     method="highs", options={"maxiter": 10_000, "time_limit": 60.0})
    if not result.success or not np.isfinite(result.x).all():
        return None
    return result.x[:p]
