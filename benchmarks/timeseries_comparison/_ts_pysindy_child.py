"""PySINDy worker for the time-series comparison, run by ``.venv-pysindy``.

Adapted from ``library_comparison/_pysindy_child.py``, which is left untouched
because it reproduces the published cross-library numbers.  Two differences, both
forced by the design matrix being 10 columns wide instead of 1-3:

**1. The polynomial degree is a request field, not a module constant.**  At
degree 3 on 10 columns the basis is ``C(13,3) = 286`` polynomial terms tensored
with 40 custom terms = **11,726 columns**: a 1.1 GB Gram matrix and a
``6e6 * 11726^2`` streaming pass.  Degree 2 gives ``66 + 40 + 400 = 506``
columns, which still contains ``ts_poly_lag`` exactly (every one of its terms is
a degree-2 monomial) and still offers the ``x_i * f(x_j)`` mixed terms that make
a composed target reachable in principle.  This is a stated deviation, recorded
in ``scaling_mode``, not something tuned away.

**2. ``lib.fit`` sees more rows.**  Feature-name generation only needs the
column count, but ``CustomLibrary`` evaluates its callables during ``fit``; with
2048 autocorrelated rows a column can be near-constant by chance and get dropped
downstream.  8192 rows costs nothing and removes that.

The scaling argument is otherwise unchanged: ridge -- and therefore every STLSQ
iteration -- depends on the data only through ``G = Theta.T @ Theta`` and
``b = Theta.T @ y``, so streaming those and handing unmodified ``pysindy.STLSQ``
a Cholesky surrogate consumes every row **exactly** while never materialising
more than one chunk of ``Theta``.  See ``library_comparison/scaling.py``.

Protocol: a JSON request on stdin, a JSON response on stdout.  Feature data
crosses as ``.npy`` paths opened with ``mmap_mode="r"`` so both interpreters
provably see identical bytes and the child's resident memory stays flat at one
chunk regardless of row count.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

_HERE = Path(__file__).resolve().parent
_LIBCMP = _HERE.parent / "library_comparison"
for _p in (str(_HERE), str(_LIBCMP)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import operators  # noqa: E402
import scaling  # noqa: E402

# Rows used to fit the library (i.e. to evaluate the custom callables once and
# generate feature names). See the module docstring.
_LIB_FIT_ROWS = 8192


def _custom_library(names: list[str]):
    """CustomLibrary callables for the requested unary vocabulary.

    ``log`` and ``sqrt`` are composed with ``Abs`` so the basis stays finite on
    the symmetric sampling domains, and the printed names say so explicitly so
    the parent's sympy conversion is faithful to what was actually fitted.
    Printed names must contain no spaces -- the parent splits product terms on
    whitespace.
    """
    import pysindy as ps

    fns, printers = [], []
    spec = {
        "abs":  (lambda z: np.abs(z),          "Abs({})"),
        "log":  (lambda z: np.log(np.abs(z)),  "log(Abs({}))"),
        "sin":  (lambda z: np.sin(z),          "sin({})"),
        "cos":  (lambda z: np.cos(z),          "cos({})"),
        "exp":  (lambda z: np.exp(z),          "exp({})"),
        "sqrt": (lambda z: np.sqrt(np.abs(z)), "sqrt(Abs({}))"),
    }
    for nm in names:
        fn, tmpl = spec[nm]
        fns.append(fn)
        printers.append((lambda t: (lambda s: t.format(s)))(tmpl))
    return ps.CustomLibrary(library_functions=fns, function_names=printers)


def main() -> None:
    req = json.loads(sys.stdin.read())
    import pysindy as ps

    X = np.load(req["x_path"], mmap_mode="r")
    y = np.load(req["y_path"], mmap_mode="r")
    cols = req["cols"]
    degree = int(req.get("poly_degree", operators.PYSINDY_POLY_DEGREE))

    # Three libraries, one tensor pair:
    #   0. the polynomial library -- squares and variable products;
    #   1. the unary vocabulary as explicit basis functions;
    #   2. bias-free linear terms, tensored with (1) to give mixed terms such as
    #      ``x1*sin(x0)``.  The tensor partner is degree-1 and bias-free on
    #      purpose: tensoring the full polynomial library instead re-creates
    #      every custom column as ``1 * f(x)``, leaving the Gram rank-deficient
    #      and letting STLSQ split one coefficient across redundant terms.
    lib = ps.GeneralizedLibrary(
        [
            ps.PolynomialLibrary(degree=degree),
            _custom_library(req["custom_functions"]),
            ps.PolynomialLibrary(degree=1, include_bias=False),
        ],
        tensor_array=[[0, 1, 1]],
    )
    lib.fit(np.asarray(X[: min(_LIB_FIT_ROWS, X.shape[0])]))
    names = lib.get_feature_names(cols)

    # The polynomial bias repeats every custom column as ``1 * f(x)``; exactly
    # duplicated columns make the Gram singular.
    keep, names = scaling.drop_duplicate_columns(names)
    keep_arr = np.asarray(keep)

    G, b, n_used = scaling.stream_gram(
        X, y,
        transform=lambda block: np.asarray(lib.transform(np.asarray(block)))[:, keep_arr],
        chunk_rows=req.get("chunk_rows", scaling.DEFAULT_CHUNK_ROWS),
    )
    Xs, ys, mode = scaling.gram_surrogate(G, b)

    # One streamed pass feeds the whole threshold sweep: each threshold is a
    # different sparsity operating point over the same sufficient statistics,
    # giving an accuracy/complexity front analogous to the other methods'.
    candidates, seen = [], set()
    for thr in req["thresholds"]:
        try:
            opt = ps.STLSQ(threshold=float(thr), alpha=float(req.get("alpha", 1e-5)))
            opt.fit(Xs, ys)
        except Exception:
            continue
        coef = np.asarray(opt.coef_).ravel()
        if coef.size != len(names):
            continue
        nz = np.flatnonzero(coef)
        if nz.size == 0:
            continue
        key = tuple(nz.tolist())
        if key in seen:
            continue
        seen.add(key)
        candidates.append({
            "threshold": float(thr),
            "terms": [[float(coef[i]), names[i]] for i in nz],
        })

    json.dump({
        "candidates": candidates,
        "mode": mode,
        "n_used": int(n_used),
        "k": len(names),
        "poly_degree": degree,
        "pysindy_version": ps.__version__,
        "numpy_version": np.__version__,
    }, sys.stdout)


if __name__ == "__main__":
    main()
