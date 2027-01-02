"""PySINDy worker, executed by the isolated ``.venv-pysindy`` interpreter.

PySINDy >= 2.0 requires ``numpy >= 2``, while this repo's main environment is
pinned to ``numpy 1.26.4`` because ``torch`` ships no x86-mac wheel past 2.2.2
and fails under NumPy 2 -- installing PySINDy next to NSR would break NSR.  The
last NumPy-1.x-compatible PySINDy (1.7.5) calls
``sklearn.linear_model._base._preprocess_data``, whose signature changed, and
raises ``ValueError: too many values to unpack (expected 5)`` against the
installed scikit-learn 1.9.  So PySINDy lives in its own interpreter and is
driven across a pipe.

Protocol: a JSON request on stdin, a JSON response on stdout.  Feature data
crosses as ``.npy`` paths opened with ``mmap_mode="r"`` rather than as
regenerated-from-seed arrays, so both sides provably see identical bytes and
the child's resident memory stays flat at one chunk regardless of row count.

Returns the *terms* of each model rather than a rendered expression: the parent
owns sympy conversion so that every method in the comparison goes through one
code path.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import operators  # noqa: E402
import scaling  # noqa: E402


def _custom_library(names: list[str]):
    """CustomLibrary callables for the requested unary vocabulary.

    ``log`` and ``sqrt`` are composed with ``Abs`` so the basis is finite on the
    symmetric sampling domains; the printed names say so explicitly, so the
    parent's sympy conversion stays faithful to what was actually fitted.
    Printed names must contain no spaces -- the parent splits product terms on
    whitespace.
    """
    import pysindy as ps

    fns, printers = [], []
    spec = {
        "abs":  (lambda z: np.abs(z),            "Abs({})"),
        "log":  (lambda z: np.log(np.abs(z)),    "log(Abs({}))"),
        "sin":  (lambda z: np.sin(z),            "sin({})"),
        "cos":  (lambda z: np.cos(z),            "cos({})"),
        "exp":  (lambda z: np.exp(z),            "exp({})"),
        "sqrt": (lambda z: np.sqrt(np.abs(z)),   "sqrt(Abs({}))"),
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

    # Three libraries, one tensor pair:
    #   0. degree-3 polynomial -- squares and variable products;
    #   1. the unary vocabulary as explicit basis functions;
    #   2. bias-free linear terms, tensored with (1) to give mixed terms such
    #      as ``x1*exp(x0)``.  Without that product `damped_product` would lie
    #      outside the basis by construction.
    # The tensor partner is degree-1 and bias-free on purpose: tensoring the
    # full degree-3 library instead re-creates every custom column as
    # ``1 * f(x)`` and multiplies the basis to ~209 exactly-collinear columns,
    # which leaves the Gram rank-deficient and lets STLSQ split one
    # coefficient arbitrarily across redundant terms.
    lib = ps.GeneralizedLibrary(
        [
            ps.PolynomialLibrary(degree=operators.PYSINDY_POLY_DEGREE),
            _custom_library(req["custom_functions"]),
            ps.PolynomialLibrary(degree=1, include_bias=False),
        ],
        tensor_array=[[0, 1, 1]],
    )
    lib.fit(np.asarray(X[: min(2048, X.shape[0])]))
    names = lib.get_feature_names(cols)

    # The polynomial bias repeats every custom column as ``1 * f(x)``; exactly
    # duplicated columns make the Gram singular and let STLSQ split one
    # coefficient arbitrarily across two identical terms.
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
        "pysindy_version": ps.__version__,
        "numpy_version": np.__version__,
    }, sys.stdout)


if __name__ == "__main__":
    main()
