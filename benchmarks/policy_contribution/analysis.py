"""Shared loading and statistics for the policy-contribution benchmark.

Both the figure script and the report script import from here, so a number in
the report and the same number in a figure can never come from two different
code paths.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
DEFAULT_CSV = HERE / "results" / "policy_contribution.csv"

TIER_ORDER = {"easy": 0, "medium": 1, "hard": 2}
REGIME_ORDER = {"standard": 0, "hard": 1}
REGIME_LABEL = {"standard": "Standard library", "hard": "Hard library (+6 distractors)"}
NOISE_ORDER = {"low": 0, "medium": 1, "high": 2}
METHOD_LABEL = {"nsr": "NSR (learned policy)", "random": "Random (frozen policy)"}

# Column the whole analysis is built on: R2 against the *noise-free* target on
# the shared test set.  Its ceiling is 1.0 at every noise level, so it measures
# function recovery rather than fit-to-noise -- unlike `test_r2`, which cannot
# exceed 1/(1+noise^2) and would make the recovery threshold below unreachable.
SCORE = "test_r2_clean"

# A fit counts as having recovered the target at or above this score.  Matches
# the threshold used by the sibling 20k reports so the numbers are comparable.
RECOVERY_R2 = 0.999


def scale_label(rows: int) -> str:
    """'10K' / '10M' for a row count."""
    rows = int(rows)
    if rows >= 1_000_000:
        return f"{rows // 1_000_000}M"
    if rows >= 1_000:
        return f"{rows // 1_000}K"
    return str(rows)


def load(csv_path: Path = DEFAULT_CSV) -> pd.DataFrame:
    """Read the sweep CSV and mark which fits are usable."""
    df = pd.read_csv(csv_path)
    df["ok"] = (df["status"] == "ok") & df[SCORE].notna()
    df["scale"] = df["rows"].map(scale_label)
    return df


def scales(df: pd.DataFrame) -> list[int]:
    return sorted(df["rows"].unique())


def regimes(df: pd.DataFrame) -> list[str]:
    return sorted(df["regime"].unique(), key=lambda r: REGIME_ORDER.get(r, 9))


def noises(df: pd.DataFrame) -> list[str]:
    return sorted(df["noise_label"].unique(), key=lambda n: NOISE_ORDER.get(n, 9))


def by_formula(pr: pd.DataFrame, subset: pd.DataFrame | None = None) -> pd.DataFrame:
    """One mean delta per formula -- the unit the statistics should use.

    A signed-rank test over raw cells treats 15 cells of the same formula as 15
    independent observations, which they are not: they share a target, so they
    share whatever makes that target easy or hard for a learned policy.  This
    collapses each formula to a single number first, so the test that follows
    has one observation per genuinely independent unit.  It costs power, and
    that lost power was never real.
    """
    src = pr if subset is None else subset
    g = src.groupby("equation")["delta"]
    return pd.DataFrame({"delta": g.mean(), "cells": g.size()}).reset_index()


def formula_level_test(pr: pd.DataFrame, subset: pd.DataFrame | None = None) -> dict:
    """Signed-rank test across formulas rather than across cells."""
    fl = by_formula(pr, subset)
    d = fl["delta"].to_numpy()
    p, n_nz = wilcoxon(d)
    return dict(n_formulas=len(fl), mean=float(d.mean()),
                median=float(np.median(d)) if len(d) else float("nan"),
                ci=ci95(d), wins=int((d > 0).sum()), losses=int((d < 0).sum()),
                p=p, n_nontied=n_nz)


def paired(df: pd.DataFrame) -> pd.DataFrame:
    """One row per (formula, regime, scale, seed) cell where both methods ran.

    ``delta`` is NSR minus Random on held-out test R2 -- the policy contribution
    for that cell.  Pairing is what makes it meaningful: both sides saw the same
    split, the same grammar and the same seed, and differ only in ``lr``.
    """
    ok = df[df["ok"]]
    keys = ["equation", "regime", "rows", "noise_label", "seed"]
    n = ok[ok["method"] == "nsr"].set_index(keys)
    r = ok[ok["method"] == "random"].set_index(keys)
    common = n.index.intersection(r.index)
    if len(common) == 0:
        return pd.DataFrame()

    meta = ok.drop_duplicates("equation").set_index("equation")
    out = pd.DataFrame({
        "equation": [k[0] for k in common],
        "regime": [k[1] for k in common],
        "rows": [k[2] for k in common],
        "noise_label": [k[3] for k in common],
        "seed": [k[4] for k in common],
    })
    out["tier"] = out["equation"].map(meta["tier"])
    out["pretty"] = out["equation"].map(meta["pretty"])
    out["scale"] = out["rows"].map(scale_label)
    for side, frame in (("nsr", n), ("random", r)):
        for col in (SCORE, "test_r2", "complexity", "complexity_sympy",
                    "fit_seconds", "pool_size", "distractor_share",
                    "best_approx_mse"):
            if col in frame.columns:
                out[f"{side}_{col}"] = frame.loc[common, col].to_numpy()
    out["delta"] = out[f"nsr_{SCORE}"] - out[f"random_{SCORE}"]
    # The noisy-target metric, kept for cross-reference with the 20k reports.
    out["delta_noisy"] = out["nsr_test_r2"] - out["random_test_r2"]
    return out


def wilcoxon(delta: np.ndarray) -> tuple[float, int]:
    """Two-sided Wilcoxon signed-rank p over the non-tied pairs, and their count.

    Ties (delta exactly 0) carry no signed-rank information and are dropped;
    with none left the test is undefined and NaN comes back.  Exact ties are
    common here and are themselves a finding: they mean the learned and frozen
    policies converged on the same expression.
    """
    from scipy import stats

    nz = np.asarray(delta)[np.asarray(delta) != 0]
    if len(nz) < 1:
        return float("nan"), 0
    return float(stats.wilcoxon(nz).pvalue), len(nz)


def ci95(values: np.ndarray) -> float:
    """Half-width of the 95% t confidence interval of the mean."""
    from scipy import stats

    v = np.asarray(values, dtype=float)
    v = v[np.isfinite(v)]
    if len(v) < 2:
        return float("nan")
    return float(stats.t.ppf(0.975, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v)))


def noise_breakdown(pr: pd.DataFrame) -> pd.DataFrame:
    """One row per (regime, scale, noise): the ablation without pooling.

    Exists because the 20k sweep's headline p-value came entirely from pooling
    three noise levels that were each non-significant.  Showing the split is the
    minimum this report owes a reader who knows that.
    """
    rows = []
    for (regime, n_rows, nl), sub in pr.groupby(["regime", "rows", "noise_label"]):
        d = sub["delta"].to_numpy()
        p, _ = wilcoxon(d)
        rows.append(dict(
            regime=regime, rows=int(n_rows), scale=scale_label(n_rows),
            noise_label=nl, cells=len(sub),
            delta=d.mean(), ci=ci95(d),
            wins=int((d > 0).sum()), losses=int((d < 0).sum()),
            ties=int((d == 0).sum()), p=p,
        ))
    out = pd.DataFrame(rows)
    return out.sort_values(
        ["regime", "rows", "noise_label"],
        key=lambda s: (s.map(REGIME_ORDER) if s.name == "regime"
                       else s.map(NOISE_ORDER) if s.name == "noise_label" else s),
    ).reset_index(drop=True)


def cell_summary(pr: pd.DataFrame) -> pd.DataFrame:
    """One row per (regime, scale): the headline ablation result for that cell."""
    rows = []
    for (regime, n_rows), sub in pr.groupby(["regime", "rows"]):
        d = sub["delta"].to_numpy()
        p, n_nz = wilcoxon(d)
        rows.append(dict(
            regime=regime, rows=int(n_rows), scale=scale_label(n_rows),
            cells=len(sub),
            nsr_r2=sub[f"nsr_{SCORE}"].mean(),
            random_r2=sub[f"random_{SCORE}"].mean(),
            delta=d.mean(), delta_ci=ci95(d), delta_median=float(np.median(d)),
            wins=int((d > 0).sum()), losses=int((d < 0).sum()),
            ties=int((d == 0).sum()),
            p=p, n_nontied=n_nz,
            nsr_recovery=(sub[f"nsr_{SCORE}"] >= RECOVERY_R2).mean(),
            random_recovery=(sub[f"random_{SCORE}"] >= RECOVERY_R2).mean(),
            nsr_sec=sub["nsr_fit_seconds"].mean(),
            random_sec=sub["random_fit_seconds"].mean(),
            nsr_pool=sub["nsr_pool_size"].mean(),
            random_pool=sub["random_pool_size"].mean(),
            nsr_distractor=sub["nsr_distractor_share"].mean(),
            random_distractor=sub["random_distractor_share"].mean(),
            nsr_cx=sub["nsr_complexity_sympy"].mean(),
            random_cx=sub["random_complexity_sympy"].mean(),
        ))
    out = pd.DataFrame(rows)
    return out.sort_values(
        ["regime", "rows"], key=lambda s: s.map(REGIME_ORDER) if s.name == "regime" else s
    ).reset_index(drop=True)
