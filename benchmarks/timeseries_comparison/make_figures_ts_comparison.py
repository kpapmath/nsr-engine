"""Figures for the time-series comparison.

Palette, dpi and spine conventions are copied from
``library_comparison/make_figures_scale_comparison.py`` so these sit alongside
the existing figures rather than looking like a different project.

``fig0_dgp`` is the explanatory one and does not depend on any results: it shows
what the data actually looks like, so a reader can check the DGP's claims
(autocorrelation, uniform marginals, an autocorrelated target) by eye before
reading any comparison.  The rest need ``results/ts_comparison.csv``.

  fig0_dgp                  what the generated series looks like, and its ACF
  fig1_method_by_scale      accuracy, ceiling rate and cost per arm at each size
  fig2_scale_effect         paired 10k -> 10M change, per arm
  fig3_metric_panel         every metric, not just R2, each with a 95% interval
  fig4_noise_robustness     R2 against noise level
  fig5_recovery_and_lag     accuracy vs identification -- the headline figure
  fig6_cost_vs_accuracy     accuracy against median seconds per fit
  fig7_boosting_rounds      NSR's residual curve, round by round
  fig8_target_method_heatmap mean R2 for every (target, arm) pair

Usage::

    python benchmarks/timeseries_comparison/make_figures_ts_comparison.py
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ts_path  # noqa: E402

_HERE = ts_path.HERE

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import stats_utils as S  # noqa: E402
import ts_equations as T  # noqa: E402

plt.rcParams.update({
    "figure.dpi": 150, "savefig.dpi": 150,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.alpha": 0.25, "font.size": 9,
})

METHOD_ORDER = ["nsr", "nsr_full", "pysindy", "pysr", "operon", "gplearn"]
LABEL = {"nsr": "NSR (boost)", "nsr_full": "NSR (boost, full)",
         "pysindy": "PySINDy", "pysr": "PySR", "operon": "Operon",
         "gplearn": "gplearn"}
COLOR = {"nsr": "#2a78d6", "nsr_full": "#7fb2ec", "pysindy": "#1baf7a",
         "pysr": "#eb6834", "operon": "#8d5fd3", "gplearn": "#eda100"}
CEILING_TOL = 1e-3

# Arms dropped from every figure by ``--exclude``.  The paper's Figure 4.2 is
# generated with ``--exclude nsr_full`` so that it shows a single NSR arm, as
# every other figure in the paper does; the full-data-reward control stays in
# the tables, where its cost is the point.
EXCLUDE: set[str] = set()


def _noise_ceiling(noise):
    return 1.0 / (1.0 + np.asarray(noise, dtype=float) ** 2)


def load(csv: Path) -> pd.DataFrame:
    d = pd.read_csv(csv)
    for c in ("test_r2", "test_r2_clean", "test_nrmse_clean", "test_mae_clean",
              "test_p99_abs_err_clean", "test_spearman_clean", "fwd_r2_clean",
              "recovered_fn", "lag_support_correct", "fit_seconds",
              "complexity_sympy", "noise"):
        if c in d.columns:
            d[c] = pd.to_numeric(d[c], errors="coerce")
    d = d.drop_duplicates(
        subset=["equation", "method", "seed", "noise_label", "rows"], keep="last")
    d["at_ceiling"] = d["test_r2"] >= (_noise_ceiling(d["noise"]) - CEILING_TOL)
    return d


def _present(d: pd.DataFrame) -> list[str]:
    seen = set(d.method) - EXCLUDE
    return [m for m in METHOD_ORDER if m in seen]


def _label(m: str) -> str:
    """Display name, minus distinctions the figure no longer has to draw.

    With the full-data-reward arm excluded there is only one NSR bar, so
    "NSR (boost)" carries no information the caption does not: call it "NSR",
    matching the cross-library figure.
    """
    if m == "nsr" and "nsr_full" in EXCLUDE:
        return "NSR"
    return LABEL[m]


def _save(fig, out: Path) -> None:
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)
    print(f"  {out.name}")


# ---------------------------------------------------------------------------
def fig_dgp(out: Path, rows: int = 200_000, show: int = 500) -> None:
    """What the data looks like. Needs no results -- it documents the process.

    Four panels, each answering a question a sceptical reader would ask:
    is it actually autocorrelated, does the ACF decay as claimed, are the
    marginals really uniform, and is the *target* autocorrelated too.
    """
    eq = T.BY_NAME["ts_poly_lag"]
    rng = np.random.default_rng(0)
    X = T.make_panel(rows, eq.domain, rng)
    y = eq.evaluate(X)

    fig, axes = plt.subplots(2, 2, figsize=(11, 6.4))

    # Only the two extreme drivers, over few enough steps to actually resolve.
    # Overlaying all five at 1,500 steps aliases into noise and hides exactly
    # the property the panel exists to show.
    ax = axes[0, 0]
    slowest = int(np.argmax(T.PHI))
    fastest = int(np.argmin(T.PHI))
    span = (eq.domain[1] - eq.domain[0])
    for k, i in enumerate((slowest, fastest)):
        ax.plot(X[f"x{i}"].to_numpy()[:show] - k * span * 1.15, lw=1.0,
                label=f"$x_{{{i}}}$  $\\phi$={T.PHI[i]}  "
                      f"ACF(1)={T.acf(X[f'x{i}'].to_numpy()):.3f}")
    ax.set_yticks([])
    ax.set_title(f"(a) Slowest and fastest driver, first {show:,} steps "
                 "(offset vertically)", fontsize=9)
    ax.set_xlabel("t")
    ax.legend(fontsize=7, loc="lower left")

    ax = axes[0, 1]
    lags = np.unique(np.round(np.logspace(0, np.log10(2000), 28)).astype(int))
    for i, phi in enumerate(T.PHI):
        col = X[f"x{i}"].to_numpy()
        ax.plot(lags, [T.acf(col, int(k)) for k in lags], lw=1.2,
                label=f"$x_{i}$  $\\phi$={phi}")
        ax.plot(lags, [T.copula_acf(phi, int(k)) for k in lags], ls=":",
                lw=0.8, color="0.4")
    ax.axvline(T.EMBARGO_ROWS, color="crimson", lw=1.0, ls="--")
    ax.text(T.EMBARGO_ROWS * 0.92, 0.55, f"embargo\n{T.EMBARGO_ROWS:,} rows",
            color="crimson", fontsize=7, ha="right")
    ax.set_xscale("log"); ax.set_ylim(-0.05, 1.02)
    ax.set_title("(b) Autocorrelation decays as $\\phi^k$ (dotted = theory)")
    ax.set_xlabel("lag"); ax.set_ylabel("ACF")
    ax.legend(fontsize=6.5, loc="upper right")

    ax = axes[1, 0]
    lo, hi = eq.domain
    for i in range(len(T.PHI)):
        ax.hist(X[f"x{i}"].to_numpy(), bins=60, range=(lo, hi), histtype="step",
                density=True, lw=1.0)
    ax.axhline(1.0 / (hi - lo), color="crimson", ls="--", lw=1.2,
               label=f"Uniform({lo:g}, {hi:g}) density")
    ax.set_ylim(0, 1.6 / (hi - lo))
    ax.set_title("(c) Marginals are exactly uniform (the copula's job)")
    ax.set_xlabel("value"); ax.set_ylabel("density")
    ax.legend(fontsize=7)

    ax = axes[1, 1]
    ax.plot(y[: show * 3], lw=0.8, color="#2a78d6")
    ax.set_title(f"(d) The target `{eq.name}` is autocorrelated too: "
                 f"ACF(1) = {T.acf(y):.3f}", fontsize=9)
    ax.set_xlabel("t"); ax.set_ylabel("y")

    fig.suptitle(
        "The data-generating process: autocorrelated drivers, unchanged marginals",
        fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(out); plt.close(fig)
    print(f"  {out.name}")


def fig_method_by_scale(d: pd.DataFrame, out: Path) -> None:
    ok = d[d.status == "ok"]
    rows_vals = sorted(d.rows.unique())
    present = _present(ok)
    fig, axes = plt.subplots(1, 3, figsize=(12.5, 3.9))
    x = np.arange(len(present))
    w = 0.8 / max(len(rows_vals), 1)

    for k, rows_n in enumerate(rows_vals):
        g_all = ok[ok.rows == rows_n]
        off = (k - (len(rows_vals) - 1) / 2) * w
        acc, lo, hi, cei, cl, ch, sec = [], [], [], [], [], [], []
        for m in present:
            g = g_all[g_all.method == m]
            if g.empty:
                acc.append(np.nan); lo.append(np.nan); hi.append(np.nan)
                cei.append(np.nan); cl.append(np.nan); ch.append(np.nan)
                sec.append(np.nan); continue
            a, l, h = S.median_ci(g["test_r2_clean"])
            acc.append(a); lo.append(a - l); hi.append(h - a)
            p, pl, ph = S.wilson_ci(int(g["at_ceiling"].sum()), len(g))
            cei.append(p); cl.append(p - pl); ch.append(ph - p)
            sec.append(np.nanmedian(g["fit_seconds"]))
        lbl = f"{int(rows_n):,} rows"
        axes[0].bar(x + off, acc, w, yerr=[lo, hi], capsize=2, label=lbl)
        axes[1].bar(x + off, cei, w, yerr=[cl, ch], capsize=2, label=lbl)
        axes[2].bar(x + off, sec, w, label=lbl)

    for ax, title, ylab in (
        (axes[0], "Function recovery", "median $R^2$ (clean), 95% CI"),
        (axes[1], "Reached the noise ceiling", "share of fits, 95% CI"),
        (axes[2], "Cost", "median seconds per fit"),
    ):
        ax.set_xticks(x)
        ax.set_xticklabels([_label(m) for m in present], rotation=25, ha="right")
        ax.set_title(title); ax.set_ylabel(ylab); ax.legend(fontsize=7)
    axes[2].set_yscale("log")
    _save(fig, out)


def fig_scale_effect(d: pd.DataFrame, out: Path) -> None:
    """Paired 10k -> 10M change. The autocorrelation question, in one panel."""
    ok = d[d.status == "ok"]
    small, large = ok[ok.rows <= 10_000], ok[ok.rows > 10_000]
    fig, ax = plt.subplots(figsize=(7.2, 4.0))
    if small.empty or large.empty:
        ax.text(0.5, 0.5, "needs both row counts", ha="center", va="center")
        _save(fig, out); return

    j = small.merge(large, on=["equation", "noise_label", "seed", "method"],
                    suffixes=("_s", "_l"))
    present = [m for m in _present(ok) if not j[j.method == m].empty]
    xs, mid, lo, hi = [], [], [], []
    for i, m in enumerate(present):
        g = j[j.method == m]
        v, l, h = S.paired_diff_ci(g["test_r2_clean_l"], g["test_r2_clean_s"])
        xs.append(i); mid.append(v); lo.append(v - l); hi.append(h - v)
    ax.axhline(0, color="0.3", lw=1.0)
    ax.errorbar(xs, mid, yerr=[lo, hi], fmt="o", capsize=4,
                color="#2a78d6", ms=6)
    ax.set_xticks(xs)
    ax.set_xticklabels([_label(m) for m in present], rotation=20, ha="right")
    ax.set_ylabel("median $\\Delta R^2$ (10M - 10k), 95% CI")
    ax.set_title("What 1000x more data buys, when the rows are autocorrelated\n"
                 "(an interval spanning 0 means no measurable gain)", fontsize=10)
    _save(fig, out)


def fig_metric_panel(d: pd.DataFrame, out: Path) -> None:
    ok = d[d.status == "ok"]
    if ok.empty:
        return
    g_all = ok[ok.rows == ok.rows.max()]
    present = _present(g_all)
    specs = [("test_r2_clean", "$R^2$ (clean)", False),
             ("test_nrmse_clean", "nRMSE", True),
             ("test_mae_clean", "MAE", True),
             ("test_p99_abs_err_clean", "p99 |error|", True),
             ("test_spearman_clean", "Spearman", False),
             ("fwd_r2_clean", "$R^2$ on the temporal tail", False)]
    fig, axes = plt.subplots(2, 3, figsize=(12.5, 6.2))
    for ax, (col, title, lower_better) in zip(axes.ravel(), specs):
        vals, lo, hi = [], [], []
        for m in present:
            g = g_all[g_all.method == m]
            v, l, h = S.median_ci(g[col]) if col in g else (np.nan,) * 3
            vals.append(v); lo.append(v - l); hi.append(h - v)
        ax.bar(range(len(present)), vals, yerr=[lo, hi], capsize=2,
               color=[COLOR[m] for m in present])
        ax.set_xticks(range(len(present)))
        ax.set_xticklabels([_label(m) for m in present], rotation=30, ha="right",
                           fontsize=7)
        ax.set_title(title + ("  (lower is better)" if lower_better else ""),
                     fontsize=9)
    fig.suptitle(f"Every metric, {int(g_all.rows.max()):,} rows — medians with "
                 "95% bootstrap intervals over cells", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(out); plt.close(fig)
    print(f"  {out.name}")


def fig_noise_robustness(d: pd.DataFrame, out: Path) -> None:
    ok = d[d.status == "ok"]
    if ok.empty:
        return
    g_all = ok[ok.rows == ok.rows.max()]
    labels = [nl for nl in T.NOISE_LEVELS if nl in set(g_all.noise_label)]
    xs = [T.NOISE_LEVELS[nl] for nl in labels]
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    for m in _present(g_all):
        ys, err = [], []
        for nl in labels:
            g = g_all[(g_all.method == m) & (g_all.noise_label == nl)]
            v, l, h = S.median_ci(g["test_r2_clean"]) if len(g) else (np.nan,) * 3
            ys.append(v); err.append((h - l) / 2)
        ax.errorbar(xs, ys, yerr=err, marker="o", capsize=3, lw=1.4,
                    color=COLOR[m], label=_label(m))
    ax.set_xscale("log")
    ax.set_xticks(xs); ax.set_xticklabels([f"{nl}\n{v:g}" for nl, v in zip(labels, xs)])
    ax.set_xlabel("noise level ($\\sigma$ as a fraction of std(y))")
    ax.set_ylabel("median $R^2$ (clean), 95% CI")
    ax.set_title("Degradation with noise\n(clean target, so the ceiling is 1.0 "
                 "at every level)", fontsize=10)
    ax.legend(fontsize=7)
    _save(fig, out)


def fig_recovery_and_lag(d: pd.DataFrame, out: Path) -> None:
    """The headline: accuracy is not identification.

    Under `corr(x_i, x_i_lag1)` of 0.89-0.99, an arm can sit at the noise ceiling
    while depending on the wrong columns. The gap between the two bars is the
    result the experiment was built to measure.
    """
    ok = d[d.status == "ok"]
    if ok.empty:
        return
    g_all = ok[ok.rows == ok.rows.max()]
    present = _present(g_all)
    x = np.arange(len(present))
    series = [
        ("at noise ceiling", "at_ceiling", "#c9c9c9"),
        ("support correct", "lag_support_correct", "#2a78d6"),
        ("function recovered", "recovered_fn", "#1baf7a"),
    ]
    fig, ax = plt.subplots(figsize=(8.6, 4.3))
    w = 0.8 / len(series)
    for k, (lbl, col, color) in enumerate(series):
        vals, lo, hi = [], [], []
        for m in present:
            g = g_all[g_all.method == m]
            v = g[col].dropna()
            if len(v) == 0:
                vals.append(np.nan); lo.append(0); hi.append(0); continue
            p, l, h = S.wilson_ci(int(v.sum()), len(v))
            vals.append(p); lo.append(p - l); hi.append(h - p)
        ax.bar(x + (k - 1) * w, vals, w, yerr=[lo, hi], capsize=2,
               color=color, label=lbl)
    ax.set_xticks(x)
    ax.set_xticklabels([_label(m) for m in present], rotation=20, ha="right")
    ax.set_ylabel("share of fits, 95% Wilson CI")
    ax.set_ylim(0, 1.05)
    ax.set_title("Accuracy is not identification\n"
                 "a fit can reach the noise ceiling while depending on the wrong "
                 "lag — the columns correlate at 0.89–0.99", fontsize=10)
    ax.legend(fontsize=8)
    _save(fig, out)


def fig_cost_vs_accuracy(d: pd.DataFrame, out: Path) -> None:
    ok = d[d.status == "ok"]
    if ok.empty:
        return
    fig, ax = plt.subplots(figsize=(7.0, 4.4))
    for rows_n, marker in zip(sorted(ok.rows.unique()), ("o", "s", "^")):
        g_all = ok[ok.rows == rows_n]
        for m in _present(g_all):
            g = g_all[g_all.method == m]
            ax.scatter(np.nanmedian(g["fit_seconds"]),
                       np.nanmedian(g["test_r2_clean"]),
                       s=70, marker=marker, color=COLOR[m],
                       edgecolor="0.2", lw=0.5,
                       label=f"{_label(m)} @ {int(rows_n):,}")
    ax.set_xscale("log")
    ax.set_xlabel("median seconds per fit")
    ax.set_ylabel("median $R^2$ (clean)")
    ax.set_title("Accuracy against cost", fontsize=10)
    ax.legend(fontsize=6.5, ncol=2)
    _save(fig, out)


def fig_boosting_rounds(d: pd.DataFrame, out: Path) -> None:
    """NSR's residual curve, round by round, from the `boost_rounds` column.

    Direct evidence of whether boosting picked up the target's three additive
    terms one at a time, which is the mechanism the NSR arms depend on.
    """
    arms = [m for m in ("nsr", "nsr_full") if m not in EXCLUDE]
    g = d[(d.status == "ok") & d.method.isin(arms)
          & d["boost_rounds"].notna()]
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    if g.empty:
        ax.text(0.5, 0.5, "no boosting diagnostics recorded",
                ha="center", va="center")
        _save(fig, out); return

    curves = {"nsr": [], "nsr_full": []}
    for _, r in g.iterrows():
        pts = []
        for chunk in str(r["boost_rounds"]).split(";"):
            parts = chunk.split(":")
            if len(parts) != 4:
                continue
            k, added, _gain, score = parts
            try:
                pts.append((int(k), float(score), int(added)))
            except ValueError:
                continue
        if pts:
            curves[r["method"]].append(pts)

    for method, cs in curves.items():
        if not cs:
            continue
        # Normalise each curve by its round-1 score so targets of different
        # scale are comparable on one axis.
        for pts in cs:
            base = pts[0][1] or 1.0
            ax.plot([p[0] for p in pts], [p[1] / base for p in pts],
                    color=COLOR[method], alpha=0.28, lw=1.0)
        maxk = max(p[0] for pts in cs for p in pts)
        med = []
        for k in range(1, maxk + 1):
            vals = [p[1] / (pts[0][1] or 1.0) for pts in cs for p in pts if p[0] == k]
            med.append(np.median(vals) if vals else np.nan)
        ax.plot(range(1, maxk + 1), med, color=COLOR[method], lw=2.6,
                marker="o", label=f"{_label(method)} (median of {len(cs)} fits)")

    ax.set_xlabel("boosting round")
    ax.set_ylabel("cumulative residual RMSE, relative to round 1")
    ax.set_title("Residual boosting: each round explains one more additive term\n"
                 "(the targets have three)", fontsize=10)
    ax.set_xticks(range(1, 6))
    ax.legend(fontsize=8)
    _save(fig, out)


def fig_target_method_heatmap(d: pd.DataFrame, out: Path) -> None:
    ok = d[d.status == "ok"]
    if ok.empty:
        return
    g_all = ok[ok.rows == ok.rows.max()]
    present = _present(g_all)
    targets = [e.name for e in T.TARGETS if e.name in set(g_all.equation)]
    M = np.full((len(targets), len(present)), np.nan)
    for i, t in enumerate(targets):
        for j, m in enumerate(present):
            g = g_all[(g_all.equation == t) & (g_all.method == m)]
            if len(g):
                M[i, j] = np.nanmedian(g["test_r2_clean"])
    fig, ax = plt.subplots(figsize=(1.5 + 1.15 * len(present), 2.4 + 0.8 * len(targets)))
    im = ax.imshow(M, cmap="viridis", vmin=0.0, vmax=1.0, aspect="auto")
    ax.set_xticks(range(len(present)))
    ax.set_xticklabels([_label(m) for m in present], rotation=25, ha="right")
    ax.set_yticks(range(len(targets))); ax.set_yticklabels(targets)
    ax.grid(False)
    for i in range(len(targets)):
        for j in range(len(present)):
            if np.isfinite(M[i, j]):
                ax.text(j, i, f"{M[i, j]:.3f}", ha="center", va="center",
                        fontsize=8,
                        color="white" if M[i, j] < 0.6 else "black")
    fig.colorbar(im, ax=ax, label="median $R^2$ (clean)")
    ax.set_title("Per-target accuracy", fontsize=10)
    _save(fig, out)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--csv", type=Path, default=_HERE / "results" / "ts_comparison.csv")
    p.add_argument("--outdir", type=Path, default=_HERE / "figures")
    p.add_argument("--exclude", default="",
                   help="comma-separated methods to drop from every figure, "
                        "e.g. nsr_full")
    args = p.parse_args()
    EXCLUDE.update(m.strip() for m in args.exclude.split(",") if m.strip())
    unknown = EXCLUDE - set(METHOD_ORDER)
    if unknown:
        p.error(f"--exclude: unknown method(s) {sorted(unknown)}")
    args.outdir.mkdir(parents=True, exist_ok=True)

    print(f"[figures] -> {args.outdir}")
    # Needs no results: it documents the process, so it is always produced.
    fig_dgp(args.outdir / "fig0_dgp.png")

    if not args.csv.exists():
        print(f"[figures] {args.csv} not found -- only fig0 written.")
        return
    d = load(args.csv)
    fig_method_by_scale(d, args.outdir / "fig1_method_by_scale.png")
    fig_scale_effect(d, args.outdir / "fig2_scale_effect.png")
    fig_metric_panel(d, args.outdir / "fig3_metric_panel.png")
    fig_noise_robustness(d, args.outdir / "fig4_noise_robustness.png")
    fig_recovery_and_lag(d, args.outdir / "fig5_recovery_and_lag.png")
    fig_cost_vs_accuracy(d, args.outdir / "fig6_cost_vs_accuracy.png")
    fig_boosting_rounds(d, args.outdir / "fig7_boosting_rounds.png")
    fig_target_method_heatmap(d, args.outdir / "fig8_target_method_heatmap.png")


if __name__ == "__main__":
    main()
