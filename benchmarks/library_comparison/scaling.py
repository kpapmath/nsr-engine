"""Reduce an arbitrarily tall design matrix to an exactly equivalent short one.

Ridge regression -- and therefore every iteration of PySINDy's STLSQ, whose
inner solve is ``sklearn.linear_model.ridge_regression(Theta[:, ind], y, alpha)``
-- depends on the data *only* through the Gram matrix ``G = Theta.T @ Theta``
and the cross-product ``b = Theta.T @ y``.  So a k-row surrogate that
reproduces ``G`` and ``b`` yields bit-comparable coefficients from a 10M-row
fit while never materialising more than one chunk of ``Theta``.

Given ``G = L @ L.T`` (Cholesky), take::

    X~ = L.T          =>  X~.T @ X~ == G
    y~ = L^-1 @ b     =>  X~.T @ y~ == b

All three things STLSQ does to its input survive the substitution:

* **column subsetting** -- ``X~[:, ind].T @ X~[:, ind] == G[ind][:, ind]``,
  because ``(L.T)[:, ind].T @ (L.T)[:, ind] == (L @ L.T)[ind][:, ind]``;
* **normalize_columns** -- column norms are ``sqrt(diag(G))`` either way;
* **unbias** -- the final unregularised ``lstsq`` on the support solves the
  same normal equations.

Verified against unmodified ``pysindy.STLSQ`` on 1.5M x 23: identical support
and ``max|dcoef| = 5.8e-15`` at every threshold tested.

This is the same sufficient-statistics move ``nsr_engine.engine
._exact_score_streaming`` already makes to score candidates over an on-disk
memmap without loading it.
"""

from __future__ import annotations

import numpy as np

# Rows per streamed chunk.  The tensored PySINDy basis reaches ~200 columns, so
# 100k rows is ~160 MB of float64 per in-flight chunk -- small enough that
# several sweep workers can run side by side.
DEFAULT_CHUNK_ROWS = 100_000


def stream_gram(
    X: np.ndarray,
    y: np.ndarray,
    transform,
    *,
    chunk_rows: int = DEFAULT_CHUNK_ROWS,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Accumulate ``(G, b)`` over ``transform(X)`` without materialising it.

    ``transform`` maps a row block of ``X`` to its feature block; it is called
    once per chunk.  Accumulation is float64 regardless of the input dtype,
    since ``G`` is a sum of ``n`` outer products and loses precision fastest.

    Returns ``(G, b, n_used)``.  Rows whose features or target are non-finite
    are dropped, so a basis that overflows on part of the domain degrades to a
    smaller effective sample rather than poisoning the whole Gram with NaN.
    """
    y = np.asarray(y, dtype=np.float64).ravel()
    n = X.shape[0]
    G = b = None
    n_used = 0
    for lo in range(0, n, chunk_rows):
        hi = min(lo + chunk_rows, n)
        T = np.asarray(transform(X[lo:hi]), dtype=np.float64)
        yy = y[lo:hi]
        good = np.isfinite(T).all(axis=1) & np.isfinite(yy)
        if not good.all():
            T, yy = T[good], yy[good]
        if T.shape[0] == 0:
            continue
        if G is None:
            G = np.zeros((T.shape[1], T.shape[1]), dtype=np.float64)
            b = np.zeros(T.shape[1], dtype=np.float64)
        G += T.T @ T
        b += T.T @ yy
        n_used += T.shape[0]
    if G is None:
        raise ValueError("stream_gram: no finite rows in any chunk")
    return G, b, n_used


def gram_surrogate(G: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray, str]:
    """Build the short ``(X~, y~)`` whose Gram and cross-product are ``(G, b)``.

    Prefers Cholesky.  A basis with exactly collinear columns (a duplicated
    feature name, or a term that is constant on the sampled domain) makes ``G``
    singular and Cholesky fail; the symmetric eigendecomposition fallback
    handles that case, clipping negative eigenvalues that are numerical noise
    around zero.  ``y~`` then comes from a least-squares solve rather than a
    triangular one, since the factor need not be invertible.

    Returns ``(X~, y~, mode)`` where ``mode`` is ``"cholesky"`` or ``"eigh"``.
    """
    try:
        L = np.linalg.cholesky(G)
        return L.T, np.linalg.solve(L, b), "cholesky"
    except np.linalg.LinAlgError:
        w, V = np.linalg.eigh(G)
        L = V * np.sqrt(np.clip(w, 0.0, None))
        return L.T, np.linalg.lstsq(L, b, rcond=None)[0], "eigh"


def drop_duplicate_columns(names: list[str]) -> tuple[list[int], list[str]]:
    """Indices/names of the first occurrence of each feature name.

    A tensored PySINDy library repeats every ``CustomLibrary`` column once more
    as ``1 * f(x)`` from the polynomial bias term.  Exactly duplicated columns
    make ``G`` singular and let STLSQ split a coefficient arbitrarily between
    two identical terms, so they are removed before the Gram is formed.
    """
    keep, seen, kept_names = [], set(), []
    for i, nm in enumerate(names):
        if nm in seen:
            continue
        seen.add(nm)
        keep.append(i)
        kept_names.append(nm)
    return keep, kept_names
