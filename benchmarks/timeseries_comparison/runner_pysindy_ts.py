"""PySINDy runner for the time-series comparison.

Thin wrapper over ``library_comparison/runner_pysindy.py``: the sympy conversion
of returned terms, the isolated-interpreter mechanism and the failure handling
are all imported from there rather than copied.  Only two things differ, both
because the design matrix is 10 columns wide:

* the child is ``_ts_pysindy_child``, which takes the polynomial degree as a
  request field (see its docstring for why degree 3 is not affordable here);
* the request carries ``poly_degree`` and a smaller ``chunk_rows``.

**What this measures.**  PySINDy does not search over expression structures -- it
regresses onto an explicit feature library and sparsifies.  On ``ts_poly_lag``,
every term of which is a degree-2 monomial, it solves in closed form what the
other methods must find by search, and should win outright.  On
``ts_nested_lag`` it structurally cannot: ``sqrt(|x0*x1_lag1|)`` is a unary of a
*product*, and the basis offers unaries of single variables and products of
those, with no way to compose the two.  That gap is the price of not searching,
and is the honest result rather than something to tune away by adding the term
to the basis.

**Scaling.**  ``scaling.stream_gram`` + ``scaling.gram_surrogate`` consume the
full 6M-row training split **exactly** -- not subsampled -- while never
materialising more than one chunk of the design matrix.
"""

from __future__ import annotations

import json
import subprocess
import tempfile
import time
from pathlib import Path

import numpy as np

import ts_path  # noqa: F401  -- sets sys.path order; must precede the rest

_HERE = ts_path.HERE

import operators  # noqa: E402
import runner_pysindy as _base  # noqa: E402
from selection import TSResult, select_and_score  # noqa: E402

_CHILD = _HERE / "_ts_pysindy_child.py"

# Interpreter holding pysindy + numpy>=2. Same resolution as the base runner,
# including the NSR_PYSINDY_PYTHON override.
PYSINDY_PYTHON = _base.PYSINDY_PYTHON


def available() -> bool:
    return PYSINDY_PYTHON.exists()


def _failed(eq, seed, *, fit_seconds, detail, status="error") -> TSResult:
    return TSResult(
        eq.name, eq.tier, "pysindy", seed,
        test_r2=float("nan"), test_rmse=float("nan"), val_rmse=float("nan"),
        complexity=0, n_front=0, fit_seconds=fit_seconds, selected="",
        status=status, detail=detail,
    )


def run_pysindy_ts(eq, split, budget, *, seed, chunk_rows=None) -> TSResult:
    """Fit PySINDy on the training split; select and score like every method."""
    t0 = time.perf_counter()
    if not available():
        return _failed(eq, seed, fit_seconds=0.0, status="skipped",
                       detail=f"no pysindy interpreter at {PYSINDY_PYTHON}")

    X = split["X_train"].to_numpy(dtype=np.float64)
    y = split["y_train"].to_numpy(dtype=np.float64)
    cols = list(split["X_train"].columns)

    # Hand the child real files rather than regenerating from the seed: it runs
    # a different NumPy major version, and this way both sides provably see the
    # same bytes. mmap on the child keeps its RSS flat at one chunk.
    tmp = Path(tempfile.mkdtemp(prefix="nsr_ts_pysindy_"))
    try:
        xp, yp = tmp / "X.npy", tmp / "y.npy"
        np.save(xp, X)
        np.save(yp, y)
        req = {
            "x_path": str(xp), "y_path": str(yp), "cols": cols,
            "custom_functions": operators.pysindy_function_specs(tuple(eq.extra_unary)),
            "thresholds": list(getattr(budget, "pysindy_thresholds",
                                       _base.DEFAULT_THRESHOLDS)),
            "alpha": float(getattr(budget, "pysindy_alpha", 1e-5)),
            "chunk_rows": int(chunk_rows or getattr(budget, "pysindy_chunk_rows", 25_000)),
            "poly_degree": int(getattr(budget, "pysindy_poly_degree", 2)),
        }
        proc = subprocess.run(
            [str(PYSINDY_PYTHON), str(_CHILD)],
            input=json.dumps(req), capture_output=True, text=True,
        )
        if proc.returncode != 0:
            return _failed(
                eq, seed, fit_seconds=time.perf_counter() - t0,
                detail="child rc=%d: %s" % (proc.returncode, proc.stderr.strip()[-160:]),
            )
        payload = json.loads(proc.stdout)
    finally:
        for f in tmp.glob("*.npy"):
            f.unlink(missing_ok=True)
        tmp.rmdir()

    fit_seconds = time.perf_counter() - t0
    candidates = _base._candidates_from_terms(payload)
    if not candidates:
        return _failed(eq, seed, fit_seconds=fit_seconds,
                       detail="every threshold eliminated all coefficients")

    res = select_and_score(
        candidates, split,
        equation=eq.name, tier=eq.tier, method="pysindy", seed=seed,
        fit_seconds=fit_seconds,
    )
    res.detail = (
        f"k={payload['k']} degree={payload['poly_degree']} "
        f"n_used={payload['n_used']} factor={payload['mode']} "
        f"pysindy={payload['pysindy_version']}"
    )
    return res
