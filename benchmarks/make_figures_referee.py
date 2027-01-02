"""Figures for the referee-response experiments (R2 Nguyen, R5 ablation).

Writes independent PNGs to benchmarks/figures_referee/:
    fig_nguyen_recovery.png   -- R2: policy vs random on the Nguyen suite
    fig_ablation.png          -- R5: front hypervolume by mode + refinement effect

Palette matches make_figures_20k.py (symbolic blue, non-symbolic orange).

Usage: python benchmarks/make_figures_referee.py
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
OUT = HERE / "figures_referee"
OUT.mkdir(parents=True, exist_ok=True)

POLICY = "#2a78d6"
RANDOM = "#eb6834"
GREY = "#898781"
GREEN = "#1baf7a"

plt.rcParams.update({
    "font.family": "sans-serif", "font.size": 10,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": "#e1e0d9", "grid.linewidth": 0.8,
    "figure.dpi": 150,
})


def fig_nguyen(csv: Path):
    df = pd.read_csv(csv)
    ok = df[df.status == "ok"].copy()
    keys = ["benchmark", "seed"]
    pol = ok[ok.method == "policy"].set_index(keys)
    rnd = ok[ok.method == "random"].set_index(keys)
    common = pol.index.intersection(rnd.index)
    pol, rnd = pol.loc[common], rnd.loc[common]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.4))
    # (a) recovery rate
    pol_rec = pol["recovered"].mean()
    rnd_rec = rnd["recovered"].mean()
    ax1.bar([0, 1], [pol_rec, rnd_rec], color=[POLICY, RANDOM], width=0.6)
    for x, v in zip([0, 1], [pol_rec, rnd_rec]):
        ax1.text(x, v + 0.02, f"{v*100:.0f}%", ha="center", fontsize=10)
    ax1.set_xticks([0, 1]); ax1.set_xticklabels(["Learned policy", "Random search"])
    ax1.set_ylim(0, 1.08); ax1.set_ylabel("exact-recovery rate (test $R^2 \\geq 0.9999$)")
    ax1.set_title("(a) Nguyen recovery, raw-error reward", loc="left", fontweight="bold")
    ax1.grid(axis="x", visible=False)

    # (b) per-benchmark best test R^2, policy vs random
    order = sorted(set(b for b, _ in common), key=lambda s: int(s.replace("nguyen", "")))
    pol_r2 = [pol.xs(b, level=0)["best_test_r2"].mean() for b in order]
    rnd_r2 = [rnd.xs(b, level=0)["best_test_r2"].mean() for b in order]
    y = np.arange(len(order))[::-1]
    h = 0.38
    ax2.barh(y + h / 2, pol_r2, height=h, color=POLICY, label="policy")
    ax2.barh(y - h / 2, rnd_r2, height=h, color=RANDOM, label="random")
    ax2.set_yticks(y); ax2.set_yticklabels([b.replace("nguyen", "N") for b in order], fontsize=8.5)
    ax2.set_xlim(0, 1.05); ax2.set_xlabel("mean best test $R^2$")
    ax2.set_title("(b) Best fit per benchmark", loc="left", fontweight="bold")
    ax2.legend(loc="lower left", frameon=False, fontsize=8.5)
    ax2.grid(axis="y", visible=False)
    fig.tight_layout()
    fig.savefig(OUT / "fig_nguyen_recovery.png", bbox_inches="tight")
    plt.close(fig)
    return dict(policy_recovery=float(pol_rec), random_recovery=float(rnd_rec))


def fig_ablation(csv: Path):
    df = pd.read_csv(csv)
    ok = df[df.status == "ok"].copy()
    modes = ["random", "single", "sweep"]
    label = {"random": "random", "single": "single-λ", "sweep": "λ-sweep"}
    colors = {"random": RANDOM, "single": "#eda100", "sweep": POLICY}

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.4))
    # (a) mean hypervolume by mode (refined only, for a clean comparison)
    ref = ok[ok.refined == 1]
    means = [ref[ref["mode"] == m]["hypervolume"].mean() for m in modes]
    sems = [ref[ref["mode"] == m]["hypervolume"].sem() for m in modes]
    x = np.arange(len(modes))
    ax1.bar(x, means, yerr=sems, color=[colors[m] for m in modes], width=0.6,
            capsize=4, error_kw=dict(ecolor=GREY, lw=1))
    for xi, v in zip(x, means):
        ax1.text(xi, v + 0.01, f"{v:.3f}", ha="center", fontsize=9)
    ax1.set_xticks(x); ax1.set_xticklabels([label[m] for m in modes])
    ax1.set_ylabel("mean front hypervolume")
    ax1.set_title("(a) Front quality by search mode", loc="left", fontweight="bold")
    ax1.grid(axis="x", visible=False)

    # (b) refinement effect: best MSE with vs without, per mode
    keys = ["equation", "mode", "seed"]
    r0 = ok[ok.refined == 0].set_index(keys)["best_mse"]
    r1 = ok[ok.refined == 1].set_index(keys)["best_mse"]
    common = r0.index.intersection(r1.index)
    # relative MSE reduction from refinement, per cell
    red = []
    for k in common:
        a, b = float(r0.loc[k]), float(r1.loc[k])
        if np.isfinite(a) and np.isfinite(b) and a > 0:
            red.append(1.0 - b / a)
    red = np.array(red)
    ax2.hist(red * 100, bins=15, color=GREEN, edgecolor="white")
    ax2.axvline(float(np.median(red) * 100), color=GREY, lw=1.5,
                label=f"median {np.median(red)*100:.0f}%")
    ax2.set_xlabel("MSE reduction from constant refinement (%)")
    ax2.set_ylabel("front cells")
    ax2.set_title("(b) Effect of interior-constant refinement", loc="left", fontweight="bold")
    ax2.legend(frameon=False, fontsize=8.5)
    ax2.grid(axis="x", visible=False)
    fig.tight_layout()
    fig.savefig(OUT / "fig_ablation.png", bbox_inches="tight")
    plt.close(fig)
    return dict(hv_by_mode=dict(zip(modes, [float(m) for m in means])),
                median_refine_reduction=float(np.median(red)) if len(red) else float("nan"))


def main():
    res = HERE / "results"
    out = {}
    if (res / "nguyen.csv").exists():
        out["nguyen"] = fig_nguyen(res / "nguyen.csv")
    if (res / "ablations.csv").exists():
        out["ablation"] = fig_ablation(res / "ablations.csv")
    for f in sorted(OUT.glob("*.png")):
        print(" ", f.name, f.stat().st_size, "bytes")
    print(out)


if __name__ == "__main__":
    main()
