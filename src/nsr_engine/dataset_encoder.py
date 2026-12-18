"""Permutation-invariant dataset context for the neural policy (stage 5).

A lightweight Deep Sets encoder. Every (row, feature) cell becomes
``phi([z, t, z * t])`` with a robustly standardized feature value ``z`` and
standardized log target ``t``. Mean pooling over rows gives a per-feature
vector, which is joined with generic per-feature statistics and their
validity masks. Mean pooling over features, joined with target statistics,
gives the dataset context. Memory is linear in the sampled rows; the only
quadratic term is in the number of features (pairwise interaction
summaries).

The encoder is trained by the policy gradient of the fit that uses it, so
on a single data set it adapts to that data set. Transferable priors need
pretraining across many data sets (see :mod:`nsr_engine.pretrain`); a single
fit cannot learn them.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch
from torch import nn

QUANTILES = (0.05, 0.25, 0.5, 0.75, 0.95)
N_FEATURE_STATS = len(QUANTILES) + 9
N_TARGET_STATS = len(QUANTILES) + 3


@dataclass
class Summary:
    """Training-only inputs of the encoder (no gradients)."""

    z: torch.Tensor          # (rows, features)
    t: torch.Tensor          # (rows,)
    stats: torch.Tensor      # (features, N_FEATURE_STATS)
    valid: torch.Tensor      # (features, N_FEATURE_STATS)
    target: torch.Tensor     # (N_TARGET_STATS,)


def _corr(a: np.ndarray, b: np.ndarray) -> float | None:
    sa, sb = a.std(), b.std()
    if not (sa > 0 and sb > 0):
        return None
    value = float(np.mean((a - a.mean()) * (b - b.mean())) / (sa * sb))
    return value if math.isfinite(value) else None


def _rank(a: np.ndarray) -> np.ndarray:
    order = np.argsort(a, kind="stable")
    ranks = np.empty(len(a))
    ranks[order] = np.arange(len(a))
    # Average ties so that the statistic does not depend on row order.
    _, inverse, counts = np.unique(a, return_inverse=True, return_counts=True)
    sums = np.bincount(inverse, ranks)
    return (sums / counts)[inverse]


def summarize(matrix: np.ndarray, y: np.ndarray, *, max_rows: int = 256,
              seed: int = 0) -> Summary:
    """Summaries of training rows. Uses all rows when there are at most
    ``max_rows``, so the result is invariant to row order on a fixed row set;
    otherwise a seeded subsample.
    """
    matrix = np.asarray(matrix, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    if len(y) > max_rows:
        rows = np.sort(np.random.default_rng(seed).choice(len(y), max_rows, replace=False))
        matrix, y = matrix[rows], y[rows]
    n, d = matrix.shape
    positive = bool((y > 0).all())
    if positive:
        logy = np.log(y)
    else:
        # Signed log scale for targets with negatives or zeros: asinh(y / s)
        # is ~ sign(y) ln|y| for |y| >> s and linear near zero.
        nonzero = np.abs(y[y != 0])
        s = float(np.median(nonzero)) if nonzero.size else 1.0
        logy = np.arcsinh(y / s)
    t_scale = np.std(logy)
    t = (logy - np.median(logy)) / t_scale if t_scale > 0 else np.zeros(n)
    z = np.empty_like(matrix)
    stats = np.zeros((d, N_FEATURE_STATS))
    valid = np.ones((d, N_FEATURE_STATS))
    for j in range(d):
        col = matrix[:, j]
        q1, med, q3 = np.quantile(col, [0.25, 0.5, 0.75])
        scale = (q3 - q1) / 2 or np.abs(col - med).max() or 1.0
        z[:, j] = np.arcsinh((col - med) / scale)
    for j in range(d):
        col = matrix[:, j]
        stats[j, :len(QUANTILES)] = np.quantile(z[:, j], QUANTILES)
        k = len(QUANTILES)
        magnitude = np.abs(col).max()
        stats[j, k] = math.log10(magnitude) / 10 if magnitude > 0 else 0.0
        valid[j, k] = float(magnitude > 0)
        stats[j, k + 1] = np.mean(col == 0)
        stats[j, k + 2] = float(np.ptp(col) == 0)
        stats[j, k + 3] = np.mean(col > 0) - np.mean(col < 0)
        for offset, value in ((4, _corr(_rank(col), _rank(t))),
                              (5, _corr(np.log(np.abs(col)), logy) if (col != 0).all() else None),
                              (6, _corr(z[:, j], t))):
            stats[j, k + offset] = 0.0 if value is None else value
            valid[j, k + offset] = float(value is not None)
        pairs = [_corr(z[:, j] * z[:, i], t) for i in range(d) if i != j]
        pairs = [abs(v) for v in pairs if v is not None]
        stats[j, k + 7] = max(pairs) if pairs else 0.0
        stats[j, k + 8] = float(np.mean(pairs)) if pairs else 0.0
        valid[j, k + 7] = valid[j, k + 8] = float(bool(pairs))
    if positive:
        ratio, middle = math.log(y.max() / y.min()), math.log10(np.median(y))
    else:
        nonzero = np.abs(y[y != 0])
        ratio = math.log(nonzero.max() / nonzero.min()) if nonzero.size else 0.0
        middle = math.log10(np.median(nonzero)) if nonzero.size else 0.0
    target = np.r_[np.quantile(t, QUANTILES), ratio / 10, middle / 10, math.log10(n) / 5]
    as_tensor = lambda a: torch.tensor(np.nan_to_num(a), dtype=torch.float32)  # noqa: E731
    return Summary(as_tensor(z), as_tensor(t), as_tensor(stats), as_tensor(valid), as_tensor(target))


class DatasetEncoder(nn.Module):
    def __init__(self, width: int):
        super().__init__()
        self.width = width
        self.phi = nn.Sequential(nn.Linear(3, width), nn.Tanh(), nn.Linear(width, width))
        self.feature = nn.Sequential(nn.Linear(width + 2 * N_FEATURE_STATS, width), nn.Tanh(),
                                     nn.Linear(width, width))
        self.dataset = nn.Sequential(nn.Linear(width + N_TARGET_STATS, width), nn.Tanh(),
                                     nn.Linear(width, width))

    def forward(self, s: Summary) -> tuple[torch.Tensor, torch.Tensor]:
        """Return (context (width,), per-feature embeddings (features, width))."""
        t = s.t[:, None].expand_as(s.z)
        cells = torch.stack((s.z, t, s.z * t), -1)              # (rows, d, 3)
        pooled = self.phi(cells).mean(0)                         # (d, width)
        features = self.feature(torch.cat((pooled, s.stats * s.valid, s.valid), 1))
        context = self.dataset(torch.cat((features.mean(0), s.target)))
        return context, features
