"""PySINDy runner: sparse regression onto a fixed basis, via an isolated venv.

**What this measures.**  PySINDy does not search over expression structures --
it regresses onto an explicit feature library and sparsifies the coefficients.
So it is not doing the same job as NSR / PySR / Operon, and its numbers should
be read accordingly: on targets that lie inside its basis (``x0**2 + x1``,
``x0*x1 + x2``) it should win outright, because it solves in closed form what
the others must find by search.  It is included as the "you already know the
basis" reference point that a search method has to justify itself against.

**Scaling.**  The fit goes through ``scaling.stream_gram`` +
``scaling.gram_surrogate``, so a 6M-row training split is consumed exactly --
not subsampled -- while never materialising more than one chunk of the design
matrix.  See ``scaling`` for why the reduction is lossless.

**Isolation.**  PySINDy runs in ``.venv-pysindy`` as a subprocess; see
``_pysindy_child`` for why it cannot share this interpreter.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import sympy as sp

_HERE = Path(__file__).resolve().parent
_REPO_ROOT = _HERE.parents[1]
for _p in (str(_HERE), str(_HERE.parent)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import operators  # noqa: E402
from runners import MethodResult  # noqa: E402
from selection import select_and_score  # noqa: E402

# Interpreter holding pysindy + numpy>=2.  Overridable so the guard test and a
# differently-laid-out checkout can both find it.
PYSINDY_PYTHON = Path(
    os.environ.get("NSR_PYSINDY_PYTHON", _REPO_ROOT / ".venv-pysindy" / "bin" / "python")
)
_CHILD = _HERE / "_pysindy_child.py"

# Sparsity operating points.  Spans "keep almost everything" to "keep only a
# dominant term", so the resulting front covers a comparable complexity range
# to the other methods' Pareto fronts.
DEFAULT_THRESHOLDS: tuple[float, ...] = (
    1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1, 3e-1, 1.0,
)


def available() -> bool:
    return PYSINDY_PYTHON.exists()


def _term_to_sympy(name: str) -> sp.Expr:
    """Turn one PySINDy feature name into a sympy expression.

    Names look like ``1``, ``x0``, ``x0^2``, ``x0 x1``, ``sin(x0)``,
    ``x1 exp(x0)`` -- products are space-joined and powers use ``^``.  The
    printed function names are chosen in ``_pysindy_child`` to contain no
    spaces, so splitting factors on whitespace is unambiguous.
    """
    factors = [f for f in name.strip().split(" ") if f]
    expr: sp.Expr = sp.Integer(1)
    for f in factors:
        expr = expr * sp.sympify(f.replace("^", "**"), locals={"Abs": sp.Abs})
    return expr


def _candidates_from_terms(payload: dict) -> list[tuple[object, int]]:
    out: list[tuple[object, int]] = []
    for cand in payload.get("candidates", []):
        expr: sp.Expr = sp.Integer(0)
        for coef, name in cand["terms"]:
            expr = expr + sp.Float(coef) * _term_to_sympy(name)
        # Native complexity for a sparse-regression model is its number of
        # retained terms.  The uniform cross-method measure is `complexity_sympy`,
        # computed by the driver from this same expression.
        out.append((expr, len(cand["terms"])))
    return out


def run_pysindy(eq, split, budget, *, seed, chunk_rows=None) -> MethodResult:
    """Fit PySINDy on the training split; select and score like every method."""
    t0 = time.perf_counter()
    if not available():
        return MethodResult(
            eq.name, eq.tier, "pysindy", seed,
            test_r2=float("nan"), test_rmse=float("nan"), val_rmse=float("nan"),
            complexity=0, n_front=0, fit_seconds=0.0, selected="",
            status="skipped", detail=f"no pysindy interpreter at {PYSINDY_PYTHON}",
        )

    X = split["X_train"].to_numpy(dtype=np.float64)
    y = split["y_train"].to_numpy(dtype=np.float64)
    cols = list(split["X_train"].columns)

    # Hand the child real files rather than regenerating from the seed: it runs
    # a different NumPy major version, and this way both sides provably see the
    # same bytes. mmap on the child keeps its RSS flat at one chunk.
    tmp = Path(tempfile.mkdtemp(prefix="nsr_pysindy_"))
    try:
        xp, yp = tmp / "X.npy", tmp / "y.npy"
        np.save(xp, X)
        np.save(yp, y)
        req = {
            "x_path": str(xp), "y_path": str(yp), "cols": cols,
            "custom_functions": operators.pysindy_function_specs(tuple(eq.extra_unary)),
            "thresholds": list(getattr(budget, "pysindy_thresholds", DEFAULT_THRESHOLDS)),
            "alpha": float(getattr(budget, "pysindy_alpha", 1e-5)),
            "chunk_rows": int(chunk_rows or getattr(budget, "pysindy_chunk_rows", 100_000)),
        }
        proc = subprocess.run(
            [str(PYSINDY_PYTHON), str(_CHILD)],
            input=json.dumps(req), capture_output=True, text=True,
        )
        if proc.returncode != 0:
            return MethodResult(
                eq.name, eq.tier, "pysindy", seed,
                test_r2=float("nan"), test_rmse=float("nan"), val_rmse=float("nan"),
                complexity=0, n_front=0, fit_seconds=time.perf_counter() - t0,
                selected="", status="error",
                detail=("child rc=%d: %s" % (proc.returncode, proc.stderr.strip()[-160:])),
            )
        payload = json.loads(proc.stdout)
    finally:
        for f in tmp.glob("*.npy"):
            f.unlink(missing_ok=True)
        tmp.rmdir()

    fit_seconds = time.perf_counter() - t0
    candidates = _candidates_from_terms(payload)
    if not candidates:
        return MethodResult(
            eq.name, eq.tier, "pysindy", seed,
            test_r2=float("nan"), test_rmse=float("nan"), val_rmse=float("nan"),
            complexity=0, n_front=0, fit_seconds=fit_seconds, selected="",
            status="error", detail="every threshold eliminated all coefficients",
        )

    res = select_and_score(
        candidates, split,
        equation=eq.name, tier=eq.tier, method="pysindy", seed=seed,
        fit_seconds=fit_seconds,
    )
    res.detail = (
        f"k={payload['k']} n_used={payload['n_used']} factor={payload['mode']} "
        f"pysindy={payload['pysindy_version']}"
    )
    return res
