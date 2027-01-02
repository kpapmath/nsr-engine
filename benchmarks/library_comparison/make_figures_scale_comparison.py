"""Figures for the cross-library comparison.

Reuses the palette and axis conventions of the existing figure scripts
(``make_figures_nsr_beats_random.py`` etc.) so these sit alongside them:
150 dpi, no top/right spines, tier colours aqua/yellow/red.

  fig1_method_by_scale.png   accuracy and cost per method at each sample size
  fig2_scale_effect.png      paired 10k -> 10M change, per method
  fig3_accuracy_complexity.png  where each method lands on the
                             accuracy/parsimony plane (cross-method complexity)
"""
from __future__ import annotations

import argparse
from pathlib import Path

import sys
from pathlib import Path as _Path

_HERE_ = _Path(__file__).resolve().parent
if str(_HERE_) not in sys.path:
    sys.path.insert(0, str(_HERE_))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import stats_utils as S  # noqa: E402

_HERE = Path(__file__).resolve().parent

plt.rcParams.update({
    "figure.dpi": 150, "savefig.dpi": 150,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.alpha": 0.25, "font.size": 9,
})

METHOD_ORDER = ["nsr", "pysindy", "pysr", "operon", "gplearn"]
LABEL = {"nsr": "NSR", "pysindy": "PySINDy",
         "pysr": "PySR", "operon": "Operon", "gplearn": "gplearn"}
COLOR = {"nsr": "#2a78d6", "pysindy": "#1baf7a",
         "pysr": "#eb6834", "operon": "#8d5fd3", "gplearn": "#eda100"}
RECOVERY_R2 = 0.999
CEILING_TOL = 1e-3


def _noise_ceiling(noise):
    """Best attainable R2 at this noise level: 1/(1+noise^2). See the report."""
    return 1.0 / (1.0 + np.asarray(noise, dtype=float) ** 2)


def load(csv: Path) -> pd.DataFrame:
    d = pd.read_csv(csv)
    for c in ("test_r2", "test_r2_clean", "fit_seconds", "complexity_sympy",
              "noise"):
        d[c] = pd.to_numeric(d[c], errors="coerce")
    d = d.drop_duplicates(
        subset=["equation", "method", "seed", "noise_label", "rows"], keep="last")
    # Ceiling-relative recovery: a fixed 0.999 bar is unreachable above low noise.
    d["at_ceiling"] = d["test_r2"] >= (_noise_ceiling(d["noise"]) - CEILING_TOL)
    return d


def fig_method_by_scale(d: pd.DataFrame, out: Path) -> None:
    ok = d[d.status == "ok"]
    rows_vals = sorted(d.rows.unique())
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8))
    x = np.arange(len(METHOD_ORDER))
    w = 0.8 / max(len(rows_vals), 1)

    for j, (ax, metric, title, ylab) in enumerate([
        (axes[0], "test_r2", "Accuracy (vs clean target)", "median $R^2$, 95% CI"),
        (axes[1], None, "Reached the noise ceiling", "share of fits"),
        (axes[2], "fit_seconds", "Cost", "median seconds per fit"),
    ]):
        for i, rows in enumerate(rows_vals):
            vals, errs = [], []
            for m in METHOD_ORDER:
                g = ok[(ok.method == m) & (ok.rows == rows)]
                if metric is None:
                    vals.append(g.at_ceiling.mean() if len(g) else np.nan)
                    errs.append(0.0)
                elif metric == "fit_seconds":
                    vals.append(g.fit_seconds.median() if len(g) else np.nan)
                    errs.append(0.0)
                else:
                    r2 = g.test_r2_clean.dropna()
                    if len(r2):
                        mean, lo, hi = S.median_ci(r2)
                        vals.append(mean)
                        # asymmetric 95% CI, clipped so it cannot render negative
                        errs.append((max(0.0, mean - lo), max(0.0, hi - mean)))
                    else:
                        vals.append(np.nan); errs.append((0.0, 0.0))
            yerr = (np.array([e[0] for e in errs]), np.array([e[1] for e in errs])) \
                if any(isinstance(e, tuple) for e in errs) else None
            ax.bar(x + (i - (len(rows_vals)-1)/2) * w, vals, w,
                   yerr=yerr, capsize=2,
                   label=f"{int(rows):,} rows",
                   color=[COLOR[m] for m in METHOD_ORDER],
                   alpha=1.0 if i == len(rows_vals)-1 else 0.55,
                   edgecolor="white", linewidth=0.5)
        ax.set_xticks(x)
        ax.set_xticklabels([LABEL[m] for m in METHOD_ORDER],
                           rotation=45, ha="right")
        ax.set_title(title); ax.set_ylabel(ylab)
        if metric == "fit_seconds":
            ax.set_yscale("log")

    # One legend for the whole row: shade encodes sample size, hue encodes method.
    handles = [plt.Rectangle((0, 0), 1, 1, fc="0.35",
                             alpha=1.0 if i == len(rows_vals)-1 else 0.55)
               for i in range(len(rows_vals))]
    axes[0].legend(handles, [f"{int(r):,} rows" for r in rows_vals],
                   frameon=False, fontsize=8, loc="lower left")
    fig.suptitle("SR libraries at two sample sizes (bar colour = method, shade = rows)",
                 fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(out); plt.close(fig)
    print("wrote", out)


def fig_scale_effect(d: pd.DataFrame, out: Path) -> None:
    ok = d[d.status == "ok"]
    rows_vals = sorted(d.rows.unique())
    if len(rows_vals) < 2:
        print("skipping scale-effect figure: only one row count"); return
    small, large = rows_vals[0], rows_vals[-1]
    key = ["equation", "noise_label", "seed"]

    fig, ax = plt.subplots(figsize=(7.5, 4))
    data, labels, colors = [], [], []
    for m in METHOD_ORDER:
        a = ok[(ok.method == m) & (ok.rows == small)].set_index(key).test_r2_clean
        b = ok[(ok.method == m) & (ok.rows == large)].set_index(key).test_r2_clean
        j = pd.concat([a.rename("s"), b.rename("l")], axis=1).dropna()
        if j.empty:
            continue
        data.append((j.l - j.s).to_numpy()); labels.append(LABEL[m]); colors.append(COLOR[m])
    if not data:
        print("skipping scale-effect figure: no paired cells"); return
    # matplotlib >= 3.9 renamed `labels` to `tick_labels`; support both.
    try:
        bp = ax.boxplot(data, tick_labels=labels, patch_artist=True,
                        showfliers=False, widths=0.55)
    except TypeError:
        bp = ax.boxplot(data, labels=labels, patch_artist=True,
                        showfliers=False, widths=0.55)
    for patch, c in zip(bp["boxes"], colors):
        patch.set_facecolor(c); patch.set_alpha(0.65)
    for med in bp["medians"]:
        med.set_color("black")
    # A single pole blowup reaches dR2 ~ 3e13. Plotted raw it stretches the axis
    # by thirteen orders of magnitude and flattens every real difference onto
    # zero, so the view is clipped to a robust range and the excluded points are
    # counted in the caption rather than silently dropped.
    allv = np.concatenate(data)
    lo_q, hi_q = np.percentile(allv, [1, 99])
    pad = max(1e-4, 0.35 * (hi_q - lo_q))
    ylo, yhi = lo_q - pad, hi_q + pad
    n_out = int(((allv < ylo) | (allv > yhi)).sum())

    for i, arr in enumerate(data, start=1):
        vis = arr[(arr >= ylo) & (arr <= yhi)]
        ax.scatter(np.random.default_rng(0).normal(i, 0.055, len(vis)), vis,
                   s=7, color="0.25", alpha=0.45, zorder=3)
    ax.set_ylim(ylo, yhi)
    ax.axhline(0, color="0.4", lw=1, ls="--")
    ax.set_ylabel(f"$\\Delta R^2$  ({large:,} rows $-$ {small:,} rows)")
    title = "Does 1000x more data help? Paired by (equation, noise, seed)"
    if n_out:
        title += f"\n{n_out} point(s) outside the view (pole blowups; see report)"
    ax.set_title(title, fontsize=10)
    fig.tight_layout(); fig.savefig(out); plt.close(fig)
    print("wrote", out)


def fig_accuracy_complexity(d: pd.DataFrame, out: Path) -> None:
    ok = d[(d.status == "ok") & d.complexity_sympy.notna()]
    rows_vals = sorted(d.rows.unique())
    fig, axes = plt.subplots(1, len(rows_vals), figsize=(5.2*len(rows_vals), 4),
                             squeeze=False)
    for ax, rows in zip(axes[0], rows_vals):
        g0 = ok[ok.rows == rows]
        for m in METHOD_ORDER:
            g = g0[g0.method == m]
            if g.empty:
                continue
            ax.scatter(g.complexity_sympy, g.test_r2_clean, s=14, alpha=0.35,
                       color=COLOR[m], edgecolors="none")
            ax.scatter([g.complexity_sympy.median()], [g.test_r2_clean.median()],
                       s=170, marker="D", color=COLOR[m], edgecolors="black",
                       linewidths=0.9, zorder=5, label=LABEL[m])
        ax.set_xlabel("complexity of selected expression (ops + symbols)")
        ax.set_ylabel("test $R^2$")
        ax.set_title(f"{int(rows):,} rows")
        ax.set_ylim(-0.05, 1.03)
        ax.legend(frameon=False, fontsize=8, loc="lower right")
    fig.suptitle("Accuracy vs parsimony (diamond = method median complexity / mean $R^2$)",
                 fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(out); plt.close(fig)
    print("wrote", out)


def _grid(ax, mat, rows_lab, cols_lab, *, vmin, vmax, cmap, fmt, title, cbar_label):
    """Shared annotated-heatmap drawing for the matrix figures.

    Cells with no data are drawn grey rather than left blank, so a missing fit
    is visibly different from a bad one.
    """
    cm = plt.get_cmap(cmap).copy()
    cm.set_bad("0.85")
    im = ax.imshow(np.ma.masked_invalid(mat), aspect="auto", cmap=cm,
                   vmin=vmin, vmax=vmax)
    ax.set_xticks(range(len(cols_lab)))
    ax.set_xticklabels(cols_lab, rotation=30, ha="right")
    ax.set_yticks(range(len(rows_lab)))
    ax.set_yticklabels(rows_lab)
    ax.set_title(title)
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            v = mat[i, j]
            if np.isnan(v):
                ax.text(j, i, "-", ha="center", va="center", fontsize=7, color="0.5")
                continue
            # Label in whichever of black/white stays legible on this cell.
            rel = (v - vmin) / (vmax - vmin) if vmax > vmin else 0.5
            ax.text(j, i, fmt(v), ha="center", va="center", fontsize=8,
                    color="white" if rel > 0.55 else "black")
    cb = ax.figure.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    cb.set_label(cbar_label, fontsize=8)
    cb.ax.tick_params(labelsize=7)
    return im


def fig_equation_method_heatmap(d: pd.DataFrame, out: Path) -> None:
    """Mean test R2 for every (equation, method) pair -- where each method fails."""
    ok = d[d.status == "ok"]
    rows_vals = sorted(d.rows.unique())
    eqs = list(dict.fromkeys(ok.equation))
    n_m = max(len(set(ok[ok.rows == r].method)) for r in rows_vals)
    fig, axes = plt.subplots(1, len(rows_vals),
                             figsize=(max(5.0, 1.15 * n_m + 2.6) * len(rows_vals),
                                      0.45 * len(eqs) + 2.4),
                             squeeze=False)
    mats = {}
    for rows in rows_vals:
        g0 = ok[ok.rows == rows]
        present = [m for m in METHOD_ORDER if m in set(g0.method)]
        mat = np.full((len(eqs), len(present)), np.nan)
        for i, eq in enumerate(eqs):
            for j, m in enumerate(present):
                v = g0[(g0.equation == eq) & (g0.method == m)].test_r2_clean
                if len(v):
                    # median: a single pole blowup (R2 ~ -1e13) would otherwise
                    # collapse the whole colour scale
                    mat[i, j] = v.median()
        mats[rows] = (mat, present)
    # One shared scale across panels so colours are comparable, floored just
    # below the worst real value: a fixed 0-1 range would wash every cell out,
    # since almost all the mass sits above 0.9.
    finite = np.concatenate([m[np.isfinite(m)].ravel() for m, _ in mats.values()])
    lo = float(np.floor(max(np.nanmin(finite), -0.2) * 20) / 20) if finite.size else 0.0
    for ax, rows in zip(axes[0], rows_vals):
        mat, present = mats[rows]
        _grid(ax, mat, eqs, [LABEL[m] for m in present],
              vmin=lo, vmax=1.0, cmap="viridis", fmt=lambda v: f"{v:.3f}",
              title=f"{int(rows):,} rows", cbar_label="mean test $R^2$")
    fig.suptitle(f"Mean $R^2$ vs clean target, by equation and method "
                 f"(scale {lo:.2f}-1.00; grey = no data)", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(out); plt.close(fig)
    print("wrote", out)


def fig_recovery_matrix(d: pd.DataFrame, out: Path) -> None:
    """Share of seeds x noise levels reaching near-exact recovery."""
    ok = d[d.status == "ok"]
    rows_vals = sorted(d.rows.unique())
    eqs = list(dict.fromkeys(ok.equation))
    n_m = max(len(set(ok[ok.rows == r].method)) for r in rows_vals)
    fig, axes = plt.subplots(1, len(rows_vals),
                             figsize=(max(5.0, 1.15 * n_m + 2.6) * len(rows_vals),
                                      0.45 * len(eqs) + 2.4),
                             squeeze=False)
    for ax, rows in zip(axes[0], rows_vals):
        g0 = ok[ok.rows == rows]
        present = [m for m in METHOD_ORDER if m in set(g0.method)]
        mat = np.full((len(eqs), len(present)), np.nan)
        for i, eq in enumerate(eqs):
            for j, m in enumerate(present):
                v = g0[(g0.equation == eq) & (g0.method == m)].at_ceiling
                if len(v):
                    mat[i, j] = v.mean()
        _grid(ax, mat, eqs, [LABEL[m] for m in present], vmin=0.0, vmax=1.0,
              cmap="RdYlGn", fmt=lambda v: f"{v:.0%}",
              title=f"{int(rows):,} rows", cbar_label="recovery rate")
    fig.suptitle("Share of fits reaching the noise ceiling "
                 "$1/(1+\\sigma^2)$, across noise levels and seeds", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(out); plt.close(fig)
    print("wrote", out)


def fig_noise_robustness(d: pd.DataFrame, out: Path) -> None:
    """How each method degrades as noise rises."""
    ok = d[d.status == "ok"]
    order = ["low", "medium", "high"]
    levels = [n for n in order if n in set(ok.noise_label)]
    if len(levels) < 2:
        print("skipping noise figure: fewer than two noise levels"); return
    rows_vals = sorted(d.rows.unique())
    fig, axes = plt.subplots(1, len(rows_vals), figsize=(5.4 * len(rows_vals), 4.2),
                             squeeze=False, sharey=True)
    x = np.arange(len(levels))
    # PySINDy, PySR and Operon land on identical means at every noise level, so
    # without a dodge the last one drawn hides the other two completely and the
    # legend names lines that are not visible.
    markers = {"nsr": "o", "pysindy": "^",
               "pysr": "D", "operon": "v", "gplearn": "P"}
    for ax, rows in zip(axes[0], rows_vals):
        g0 = ok[ok.rows == rows]
        present = [m for m in METHOD_ORDER if m in set(g0.method)]
        span = 0.10
        offsets = (np.linspace(-span, span, len(present)) if len(present) > 1
                   else np.zeros(1))
        for m, dx in zip(present, offsets):
            g = g0[g0.method == m]
            if g.empty:
                continue
            stats_ = [S.median_ci(g[g.noise_label == n].test_r2_clean)
                      for n in levels]
            mean = [s[0] for s in stats_]
            yerr = (np.array([max(0.0, s[0]-s[1]) for s in stats_]),
                    np.array([max(0.0, s[2]-s[0]) for s in stats_]))
            ax.errorbar(x + dx, mean, yerr=yerr, marker=markers.get(m, "o"),
                        ms=5.5, capsize=3, lw=1.6, alpha=0.9,
                        color=COLOR[m], label=LABEL[m])
        ax.set_xticks(x); ax.set_xticklabels(
            [f"{n}\n({v})" for n, v in zip(levels, ("0.01", "0.05", "0.15")[:len(levels)])])
        ax.set_xlabel("noise level ($\\sigma$ / std of clean target)")
        ax.set_title(f"{int(rows):,} rows")
    axes[0][0].set_ylabel("median $R^2$ vs clean target")
    axes[0][-1].legend(frameon=False, fontsize=8, loc="lower left")
    # Coincident series are dodged horizontally; say so on the axis, not in a
    # suptitle long enough to overflow the canvas.
    axes[0][0].set_xlabel(axes[0][0].get_xlabel() + "  —  series dodged where they coincide")
    fig.suptitle("Robustness to noise (error bars = 95% CI)", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(out); plt.close(fig)
    print("wrote", out)


def fig_cost_vs_accuracy(d: pd.DataFrame, out: Path) -> None:
    """What each method's accuracy costs in wall clock."""
    ok = d[d.status == "ok"]
    rows_vals = sorted(d.rows.unique())
    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    for m in METHOD_ORDER:
        xs, ys = [], []
        for rows in rows_vals:
            g = ok[(ok.method == m) & (ok.rows == rows)]
            if g.empty:
                continue
            xs.append(g.fit_seconds.median()); ys.append(g.test_r2_clean.median())
        if not xs:
            continue
        ax.plot(xs, ys, "-", color=COLOR[m], alpha=0.5, lw=1.2, zorder=1)
        for i, (xv, yv) in enumerate(zip(xs, ys)):
            ax.scatter([xv], [yv], s=[60, 150][min(i, 1)], color=COLOR[m],
                       edgecolors="black", linewidths=0.8, zorder=3,
                       label=LABEL[m] if i == 0 else None)
    ax.set_xscale("log")
    ax.set_xlabel("median seconds per fit (log scale)")
    ax.set_ylabel("mean test $R^2$")
    ax.set_title("Accuracy against cost (small marker = 10k rows, large = 10M)")
    ax.legend(frameon=False, fontsize=8, loc="lower left")
    fig.tight_layout(); fig.savefig(out); plt.close(fig)
    print("wrote", out)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--csv", type=Path, default=_HERE / "results" / "scale_comparison.csv")
    p.add_argument("--outdir", type=Path, default=_HERE / "figures")
    args = p.parse_args()
    if not args.csv.exists():
        raise SystemExit(f"no results at {args.csv}")
    args.outdir.mkdir(parents=True, exist_ok=True)
    d = load(args.csv)
    fig_method_by_scale(d, args.outdir / "fig1_method_by_scale.png")
    fig_scale_effect(d, args.outdir / "fig2_scale_effect.png")
    fig_accuracy_complexity(d, args.outdir / "fig3_accuracy_complexity.png")
    fig_equation_method_heatmap(d, args.outdir / "fig4_equation_method_heatmap.png")
    fig_recovery_matrix(d, args.outdir / "fig5_recovery_matrix.png")
    fig_noise_robustness(d, args.outdir / "fig6_noise_robustness.png")
    fig_cost_vs_accuracy(d, args.outdir / "fig7_cost_vs_accuracy.png")


if __name__ == "__main__":
    main()
