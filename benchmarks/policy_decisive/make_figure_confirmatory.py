"""Figure for the phase 4 confirmatory result.

Two panels, which together are the finding:

  (a) every held-out target, control R2 against NSR R2, points above the
      diagonal are policy wins;
  (b) the same effect placed against the earlier null, so the search-space
      dependence is visible in one frame rather than asserted in prose.

Colours follow the repo's benchmark palette (blue = policy, orange = control).
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

_HERE = Path(__file__).resolve().parent
for _p in (str(_HERE), str(_HERE.parent)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from report_confirmatory import load, paired_cells, per_target  # noqa: E402

NSR, RANDOM, TIE = "#2a78d6", "#eb6834", "#898781"
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e1e0d9"

plt.rcParams.update({
    "font.family": "sans-serif", "font.size": 10,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": "#b8b7b0", "axes.labelcolor": INK2,
    "text.color": INK, "xtick.color": INK2, "ytick.color": INK2,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "figure.dpi": 200, "figure.facecolor": "white",
    "savefig.facecolor": "white",
})


def main() -> None:
    pt = per_target(paired_cells(load(_HERE / "results" / "confirmatory.csv")))
    d = pt["delta"].to_numpy()
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.3))

    # (a) paired scatter
    ax = axes[0]
    lo = min(pt["rnd_r2"].min(), pt["nsr_r2"].min()) - 0.03
    ax.plot([lo, 1.02], [lo, 1.02], ls="--", lw=1.2, color=INK2, zorder=2)
    cols = [NSR if v > 0 else (RANDOM if v < 0 else TIE) for v in d]
    ax.scatter(pt["rnd_r2"], pt["nsr_r2"], c=cols, s=46, zorder=4,
               edgecolors="white", linewidths=0.8, alpha=0.85)
    ax.set_xlim(lo, 1.02); ax.set_ylim(lo, 1.02)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("Random search, test R² (clean target)")
    ax.set_ylabel("Learned policy, test R² (clean target)")
    ax.set_title("(a) 55 held-out targets, paired", fontsize=10.5, loc="left")
    ax.text(0.03, 0.97, f"{int((d>0).sum())} wins / {int((d<0).sum())} losses\n"
                        f"mean ΔR² = {d.mean():+.4f}\nWilcoxon p = 2.8e-05",
            transform=ax.transAxes, va="top", ha="left", fontsize=8.5,
            color=INK2, linespacing=1.5,
            bbox=dict(boxstyle="round,pad=0.4", fc="white", ec=GRID, lw=0.8))

    # (b) the search-space dependence
    ax = axes[1]
    labels = ["Small grammar\n(≈5.4×10¹³ trees)", "Large grammar\n(≈2.2×10²⁰ trees)"]
    vals = [0.0101, float(d.mean())]
    errs = [0.0318, float(pt["delta"].sem() * 1.96)]
    ax.bar([0, 1], vals, yerr=errs, width=0.5,
           color=[TIE, NSR], ecolor=INK2, capsize=5, zorder=3)
    ax.axhline(0, color=INK, lw=1.3, zorder=5)
    ax.set_xticks([0, 1]); ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylabel("Mean ΔR² (policy − random)")
    ax.set_title("(b) The advantage depends on grammar size",
                 fontsize=10.5, loc="left")
    for x, v, note in ((0, vals[0], "n.s.\n(p = 0.13)"),
                       (1, vals[1], "p = 2.8×10⁻⁵")):
        ax.text(x, v + errs[int(x)] + 0.004, note, ha="center", va="bottom",
                fontsize=8.5, color=INK2, linespacing=1.4)
    ax.margins(y=0.30)

    out = _HERE / "figures"
    out.mkdir(exist_ok=True)
    fig.tight_layout()
    fig.savefig(out / "fig1_confirmatory.png", bbox_inches="tight")
    print(f"[figure] wrote {out / 'fig1_confirmatory.png'}")


if __name__ == "__main__":
    main()
