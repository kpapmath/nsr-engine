"""Build the two 0.13.6 rerun reports (Markdown + Word) from the CSVs.

    .venv/bin/python benchmarks/rerun_v0136/make_reports.py

* ``REPORT_comparison``  - every Section 4 table and figure with the paper's
  NSR value and the 0.13.6 value side by side (new results *added*).
* ``REPORT_replacement`` - the same tables and figures in the paper's own
  format, with the NSR results *replaced* by the 0.13.6 ones.

Works on partial data: every table states how many of the planned 0.13.6
fits it rests on, so interim reports can be built while the sweeps run.
"""
from __future__ import annotations

import os
import runpy
import shutil
import subprocess
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
B = HERE.parent
REPO = B.parent
sys.path.insert(0, str(HERE))
H = Path(os.environ.get("NSR_RUN_DIR", HERE)).resolve()   # results folder of the run
import metrics as M  # noqa: E402

OUT = Path(os.environ.get("NSR_REPORT_DIR", REPO / "docs" / "paper_rerun_v0136")).resolve()
FIG_C = OUT / "figures_comparison"
FIG_R = OUT / "figures_replacement"
MERGED = H / "merged"

EXPECTED = dict(lib_nsr=240, lib_nsr_full=120, ts_nsr=60, ts_nsr_full=30, pc=1080,
                ladder=270, screening=273, entropy=225, conf=550, nguyen=120,
                hparam=54, abl=240)

OLD_C, NEW_C = "#9aa0a6", "#2a78d6"          # paper (grey), 0.13.6 (blue)
plt.rcParams.update({
    "font.family": "sans-serif", "font.size": 9.5,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.7,
    "figure.dpi": 160, "savefig.dpi": 160, "savefig.bbox": "tight",
})


# ---------------------------------------------------------------- helpers
def f(x, nd=4, pct=False, sign=False):
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return "n/a"
    if isinstance(x, (int, np.integer)):
        return f"{x:,}"
    if pct:
        return f"{100 * x:.1f}%"
    if abs(x) != 0 and (abs(x) < 1e-3 or abs(x) >= 1e5):
        return f"{x:.2g}"
    return f"{x:+.{nd}f}" if sign else f"{x:.{nd}f}"


def coverage():
    cov = {}
    for k, n in EXPECTED.items():
        p = M.NEW[k]
        if k == "lib_nsr_full":
            # the arm was split over several part files; count unique cells
            fs = sorted(p.parent.glob("scale_nsr_full*.csv"))
            d = pd.concat([pd.read_csv(f) for f in fs]) if fs else pd.DataFrame()
            cov[k] = (len(d.drop_duplicates(["equation", "noise_label", "seed"])) if len(d) else 0, n)
            continue
        cov[k] = (len(pd.read_csv(p)) if p.exists() else 0, n)
    return cov


def cov_note(cov, *keys):
    parts = [f"{cov[k][0]}/{cov[k][1]}" for k in keys]
    done = all(cov[k][0] >= cov[k][1] for k in keys)
    return ("complete" if done else "**PARTIAL**") + f" ({', '.join(parts)} 0.13.6 fits)"


def g(m, sec, key):
    return m.get(sec, {}).get(key, float("nan"))


def table(header, rows):
    out = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


def delta(a, b, nd=4):
    try:
        if np.isfinite(a) and np.isfinite(b):
            return f(b - a, nd, sign=True)
    except TypeError:
        pass
    return "n/a"


# ------------------------------------------------------- merged CSVs
def write_merged(new):
    MERGED.mkdir(exist_ok=True)
    new["lib"].to_csv(MERGED / "scale_comparison.csv", index=False)
    new["ts"].to_csv(MERGED / "ts_comparison.csv", index=False)


# ----------------------------------------------- replacement figures
def figures_replacement(new, mn):
    FIG_R.mkdir(parents=True, exist_ok=True)
    py = sys.executable
    tmp = H / "_figtmp"
    shutil.rmtree(tmp, ignore_errors=True)
    made = {}
    if (new["lib"].method == "nsr").any():
        subprocess.run([py, str(B / "library_comparison/make_figures_scale_comparison.py"),
                        "--csv", str(MERGED / "scale_comparison.csv"), "--outdir", str(tmp / "lib")],
                       capture_output=True, cwd=str(REPO))
        if (tmp / "lib/fig1_method_by_scale.png").exists():
            shutil.copy(tmp / "lib/fig1_method_by_scale.png", FIG_R / "fig4_1.png"); made["4.1"] = 1
    if (new["ts"].method == "nsr").any():
        subprocess.run([py, str(B / "timeseries_comparison/make_figures_ts_comparison.py"),
                        "--csv", str(MERGED / "ts_comparison.csv"), "--outdir", str(tmp / "ts"),
                        "--exclude", "nsr_full"], capture_output=True, cwd=str(REPO))
        if (tmp / "ts/fig1_method_by_scale.png").exists():
            shutil.copy(tmp / "ts/fig1_method_by_scale.png", FIG_R / "fig4_2.png"); made["4.2"] = 1
    if len(new["conf"]) and "conf" in mn:
        # The paper's figure script hard-codes its CSV, output folder and the
        # small-grammar bar (0.0101); run its source with those three swapped.
        src = (B / "policy_decisive/make_figure_confirmatory.py").read_text()
        small = g(mn, "pc", "best_cond.delta")
        # Also hard-coded there: both p labels and the small bar's error (0.0318,
        # which no condition of the paper's CSV reproduces). Use 1.96 SE over the
        # best condition's paired cells, and the rerun's own p values.
        pc_ = new["pc"]; k5 = ["equation", "regime", "rows", "noise_label", "seed"]
        ci_small, p_small = 0.0318, 0.13            # the paper's literals, if 4.4's pc is not run yet
        if len(pc_) and "pc" in mn and isinstance(g(mn, "pc", "best_cond.label"), str):
            pv = pc_.pivot_table(index=k5, columns="method", values="test_r2_clean").reset_index()
            reg, scl = g(mn, "pc", "best_cond.label").split("/")
            cell = pv[(pv.regime == reg) & (pv.rows == (10_000_000 if scl == "10M" else 10_000))]
            if {"nsr", "random"} <= set(cell.columns) and len(cell) > 1:
                ci_small = float(1.96 * (cell.nsr - cell.random).sem())
            p_small = g(mn, "pc", "best_cond.p")
        p_conf = g(mn, "conf", "p")
        if not np.isfinite(p_conf):
            p_conf = 2.8e-05                         # placeholder until the run has p
        m_, e_ = f"{p_conf:.1e}".split("e")
        sup = str(int(e_)).translate(str.maketrans("-0123456789", "⁻⁰¹²³⁴⁵⁶⁷⁸⁹"))
        src = (src.replace('_HERE / "results" / "confirmatory.csv"', repr(str(M.NEW["conf"])))
                  .replace('_HERE / "figures"', f"Path({str(tmp / 'conf')!r})")
                  .replace("0.0101", repr(round(small, 4)) if np.isfinite(small) else "0.0101")
                  .replace("0.0318", repr(round(ci_small, 4)))
                  .replace("(p = 0.13)", f"(p = {p_small:.2f})" if np.isfinite(p_small) else "(p = 0.13)")
                  .replace("Wilcoxon p = 2.8e-05", f"Wilcoxon p = {p_conf:.1e}")
                  .replace("p = 2.8×10⁻⁵", f"p = {m_}×10{sup}"))
        (tmp / "conf").mkdir(parents=True, exist_ok=True)
        code = compile(src, str(B / "policy_decisive/make_figure_confirmatory.py"), "exec")
        cwd = os.getcwd()
        try:
            glb = {"__name__": "__main__", "__file__": str(B / "policy_decisive/make_figure_confirmatory.py")}
            exec(code, glb)
        except Exception as e:  # partial data can break a panel
            print("confirmatory figure:", e)
        finally:
            os.chdir(cwd)
        if (tmp / "conf/fig1_confirmatory.png").exists():
            shutil.copy(tmp / "conf/fig1_confirmatory.png", FIG_R / "fig4_3.png"); made["4.3"] = 1
    ref = runpy.run_path(str(B / "make_figures_referee.py"), run_name="figs")
    plt.rcParams.update({"savefig.bbox": "tight"})
    ref_out = tmp / "ref"; ref_out.mkdir(parents=True, exist_ok=True)
    for fn in ("fig_nguyen", "fig_ablation"):
        ref[fn].__globals__["OUT"] = ref_out
    if len(new["nguyen"]):
        ref["fig_nguyen"](M.NEW["nguyen"])
        shutil.copy(ref_out / "fig_nguyen_recovery.png", FIG_R / "fig4_4.png"); made["4.4"] = 1
    if len(new["abl"]):
        ref["fig_ablation"](M.NEW["abl"])
        shutil.copy(ref_out / "fig_ablation.png", FIG_R / "fig4_5.png"); made["4.5"] = 1
    shutil.rmtree(tmp, ignore_errors=True)
    return made


# ------------------------------------------------ comparison figures
def _pair_bars(ax, labels, old, new, ylabel, title, log=False, fmt="{:.3f}"):
    x = np.arange(len(labels)); w = 0.38
    ax.bar(x - w / 2, old, w, color=OLD_C, label="paper (0.5.0-0.6.1)")
    ax.bar(x + w / 2, new, w, color=NEW_C, label="0.13.6")
    for xi, o, n in zip(x, old, new):
        for dx, v in ((-w / 2, o), (w / 2, n)):
            if np.isfinite(v):
                ax.text(xi + dx, v * (1.08 if log else 1) + (0 if log else 0.01), fmt.format(v),
                        ha="center", va="bottom", fontsize=6.5, rotation=90 if log else 0)
    ax.set_xticks(x); ax.set_xticklabels(labels, rotation=30, ha="right")
    ax.set_ylabel(ylabel); ax.set_title(title, loc="left", fontweight="bold")
    if log:
        ax.set_yscale("log")
    ax.grid(axis="x", visible=False)


def figures_comparison(mp, mn):
    FIG_C.mkdir(parents=True, exist_ok=True)
    made = {}
    # 4.1 library: NSR arms paper vs 0.13.6, baselines for reference
    if "lib" in mn:
        fig, axs = plt.subplots(1, 3, figsize=(13, 3.9))
        arms = [("nsr", "10k"), ("nsr", "10M"), ("nsr_full", "10M")]
        lab = ["NSR 10k", "NSR 10M", "NSR full-data 10M"]
        _pair_bars(axs[0], lab, [g(mp, "lib", f"{a}.med_r2.{t}") for a, t in arms],
                   [g(mn, "lib", f"{a}.med_r2.{t}") for a, t in arms],
                   "median test $R^2$ (clean target)", "(a) Accuracy")
        lo = min([v for v in [g(mp, "lib", f"{a}.med_r2.{t}") for a, t in arms] if np.isfinite(v)] + [0.9])
        axs[0].set_ylim(max(0, lo - 0.05), 1.03)
        axs[0].axhline(1.0, color="#555", lw=0.8, ls=":")
        _pair_bars(axs[1], lab, [g(mp, "lib", f"{a}.rank.{t}") for a, t in arms],
                   [g(mn, "lib", f"{a}.rank.{t}") for a, t in arms],
                   "Friedman mean rank (1 = best)", "(b) Rank among 5-6 arms", fmt="{:.2f}")
        _pair_bars(axs[2], lab, [g(mp, "lib", f"{a}.s_fit.{t}") for a, t in arms],
                   [g(mn, "lib", f"{a}.s_fit.{t}") for a, t in arms],
                   "median seconds per fit", "(c) Cost", log=True, fmt="{:.0f}")
        axs[0].legend(frameon=False, fontsize=8, loc="lower left")
        fig.suptitle("Figure C4.1 - independent draws (Section 4.2): paper vs 0.13.6 NSR; "
                     "baselines unchanged (all four at median R$^2$ = 1.000)", fontsize=10)
        fig.tight_layout(); fig.savefig(FIG_C / "figC4_1.png"); plt.close(fig); made["4.1"] = 1
        # per-equation at 10M
        eqs = sorted({k.split(".")[1] for k in mp["lib"] if k.startswith("eq.") and k.endswith("nsr.med_r2.10M")})
        if eqs:
            fig, ax = plt.subplots(figsize=(11, 3.6))
            _pair_bars(ax, eqs, [g(mp, "lib", f"eq.{e}.nsr.med_r2.10M") for e in eqs],
                       [g(mn, "lib", f"eq.{e}.nsr.med_r2.10M") for e in eqs],
                       "mean test $R^2$ (noisy target)", "Figure C4.1b - NSR per equation at 10M rows (Finding 2)")
            best = [max(g(mp, "lib", f"eq.{e}.{b}.med_r2.10M") for b in ("pysindy", "pysr", "operon", "gplearn"))
                    for e in eqs]
            ax.scatter(np.arange(len(eqs)), best, marker="_", s=400, color="#d62728", zorder=5,
                       label="best baseline")
            ax.legend(frameon=False, fontsize=8, loc="lower left"); ax.set_ylim(0.5, 1.05)
            fig.tight_layout(); fig.savefig(FIG_C / "figC4_1b.png"); plt.close(fig)
    if "ts" in mn:
        fig, axs = plt.subplots(1, 4, figsize=(15, 3.9))
        arms = [("nsr", "10k"), ("nsr", "10M"), ("nsr_full", "10M")]
        lab = ["NSR 10k", "NSR 10M", "NSR full 10M"]
        for ax, key, yl, ti, fm in ((axs[0], "med_r2", "median test $R^2$ (clean)", "(a) Accuracy", "{:.3f}"),
                                    (axs[1], "support", "share of fits", "(b) Support correct", "{:.2f}"),
                                    (axs[2], "ceiling", "share of fits", "(c) At noise ceiling", "{:.2f}"),
                                    (axs[3], "rank", "Friedman mean rank", "(d) Rank among 6 arms", "{:.2f}")):
            _pair_bars(ax, lab, [g(mp, "ts", f"{a}.{key}.{t}") for a, t in arms],
                       [g(mn, "ts", f"{a}.{key}.{t}") for a, t in arms], yl, ti, fmt=fm)
        axs[0].set_ylim(0.9, 1.01)
        axs[0].legend(frameon=False, fontsize=8, loc="lower left")
        fig.suptitle("Figure C4.2 - autocorrelated drivers (Section 4.3): paper vs 0.13.6 NSR "
                     "(PySINDy 10M: R$^2$ 0.9986, rank 1.30)", fontsize=10)
        fig.tight_layout(); fig.savefig(FIG_C / "figC4_2.png"); plt.close(fig); made["4.2"] = 1
    if "conf" in mn:
        pt_o, pt_n = mp["conf"]["_per_target"], mn["conf"]["_per_target"]
        fig, axs = plt.subplots(1, 2, figsize=(11, 4.4))
        ax = axs[0]
        ax.plot([0, 1.02], [0, 1.02], ls="--", lw=1, color="#555")
        ax.scatter(pt_o.rnd_r2, pt_o.nsr_r2, s=26, color=OLD_C, label="paper", alpha=.8)
        ax.scatter(pt_n.rnd_r2, pt_n.nsr_r2, s=26, color=NEW_C, label="0.13.6", alpha=.8)
        ax.set_xlabel("control (lr = 0) test $R^2$"); ax.set_ylabel("learned policy test $R^2$")
        ax.set_title("(a) held-out targets, per-target mean", loc="left", fontweight="bold")
        ax.legend(frameon=False, fontsize=8); ax.set_aspect("equal", adjustable="box")
        keys = [("pc", "best_cond.delta", "small grammar\n(best condition)"),
                ("conf", "mean", "large grammar\n(mean, prereg.)"),
                ("conf", "median", "large grammar\n(median)")]
        _pair_bars(axs[1], [k[2] for k in keys], [g(mp, s, k) for s, k, _ in keys],
                   [g(mn, s, k) for s, k, _ in keys], "advantage in $R^2$ (policy - control)",
                   "(b) Policy advantage", fmt="{:+.4f}")
        axs[1].axhline(0, color="#555", lw=.8)
        axs[1].legend(frameon=False, fontsize=8)
        fig.suptitle("Figure C4.3 - learned policy vs frozen control (Section 4.4)", fontsize=10)
        fig.tight_layout(); fig.savefig(FIG_C / "figC4_3.png"); plt.close(fig); made["4.3"] = 1
    if "nguyen" in mn:
        fig, axs = plt.subplots(1, 2, figsize=(11, 4.4))
        _pair_bars(axs[0], ["policy recovery", "control recovery", "policy mean R$^2$", "control mean R$^2$"],
                   [g(mp, "nguyen", k) for k in ("policy.recovery", "random.recovery", "policy.mean_r2", "random.mean_r2")],
                   [g(mn, "nguyen", k) for k in ("policy.recovery", "random.recovery", "policy.mean_r2", "random.mean_r2")],
                   "rate / mean best test $R^2$", "(a) Nguyen-1..12, raw-error reward")
        axs[0].legend(frameon=False, fontsize=8)
        bs = [f"nguyen{i}" for i in range(1, 13)]
        y = np.arange(len(bs))
        for dy, mm, c, lbl in ((-0.3, mp, OLD_C, "paper"), (0.0, mn, NEW_C, "0.13.6")):
            axs[1].barh(y + dy, [g(mm, "nguyen", f"bench.{b}.policy.r2") for b in bs], 0.28, color=c,
                        label=f"policy, {lbl}")
        axs[1].barh(y + 0.3, [g(mn, "nguyen", f"bench.{b}.random.r2") for b in bs], 0.28,
                    color="#eb6834", label="control, 0.13.6")
        axs[1].set_yticks(y); axs[1].set_yticklabels([b.replace("nguyen", "N") for b in bs])
        axs[1].invert_yaxis(); axs[1].set_xlim(0.5, 1.02)
        axs[1].set_xlabel("mean best test $R^2$"); axs[1].legend(frameon=False, fontsize=7, loc="lower left")
        axs[1].set_title("(b) per benchmark", loc="left", fontweight="bold")
        fig.suptitle("Figure C4.4 - Nguyen positive control (Section 4.5)", fontsize=10)
        fig.tight_layout(); fig.savefig(FIG_C / "figC4_4.png"); plt.close(fig); made["4.4"] = 1
    if "abl" in mn:
        fig, axs = plt.subplots(1, 2, figsize=(11, 4.2))
        modes = ["random", "single", "sweep"]
        _pair_bars(axs[0], ["random (frozen)", "single-λ", "λ-sweep"],
                   [g(mp, "abl", f"hv.{m}.ref1") for m in modes],
                   [g(mn, "abl", f"hv.{m}.ref1") for m in modes],
                   "mean front hypervolume (refined)", "(a) Front quality by mode")
        axs[0].set_ylim(0.6, 0.9); axs[0].legend(frameon=False, fontsize=8)
        bins = np.linspace(-20, 100, 25)
        axs[1].hist(100 * mp["abl"]["_refine_red"], bins=bins, color=OLD_C, alpha=.7, label="paper")
        axs[1].hist(100 * mn["abl"]["_refine_red"], bins=bins, color=NEW_C, alpha=.6, label="0.13.6")
        axs[1].set_xlabel("best-MSE reduction from constant refinement (%)"); axs[1].set_ylabel("fronts")
        axs[1].legend(frameon=False, fontsize=8)
        axs[1].set_title("(b) Refinement effect", loc="left", fontweight="bold")
        fig.suptitle("Figure C4.5 - λ-sweep ablation and refinement (Section 4.6)", fontsize=10)
        fig.tight_layout(); fig.savefig(FIG_C / "figC4_5.png"); plt.close(fig); made["4.5"] = 1
    return made


# ------------------------------------------------------------- tables
LIB_ROWS = [("nsr", "This method (NSR)"), ("nsr_full", "NSR, full-data reward"), ("pysindy", "PySINDy"),
            ("pysr", "PySR"), ("operon", "Operon"), ("gplearn", "gplearn")]


def t42(m, mp=None):
    """Table 4.2 in the paper's layout; with mp, NSR rows show paper -> new."""
    rows = []
    for a, lbl in LIB_ROWS:
        def v(key, tag, nd=4):
            x = g(m, "lib", f"{a}.{key}.{tag}")
            if a == "nsr_full" and tag == "10k":
                return "n/a"
            if mp is not None and a.startswith("nsr"):
                return f"{f(g(mp, 'lib', f'{a}.{key}.{tag}'), nd)} → **{f(x, nd)}**"
            return f(x, nd)
        neg = g(m, "lib", f"{a}.neg.10k")
        neg = (0 if not np.isfinite(neg) else neg) + (g(m, "lib", f"{a}.neg.10M") if np.isfinite(g(m, "lib", f"{a}.neg.10M")) else 0)
        if mp is not None and a.startswith("nsr"):
            negp = sum(g(mp, "lib", f"{a}.neg.{t}") for t in ("10k", "10M") if np.isfinite(g(mp, "lib", f"{a}.neg.{t}")))
            neg = f"{int(negp)} → **{int(neg)}**"
        else:
            neg = int(neg)
        rows.append([lbl, v("med_r2", "10k"), v("med_r2", "10M"), v("rank", "10k", 2), v("rank", "10M", 2),
                     v("s_fit", "10k", 1), v("s_fit", "10M", 1), neg])
    return table(["Method", "Median R2 10k", "Median R2 10M", "Rank 10k", "Rank 10M", "s/fit 10k",
                  "s/fit 10M", "R2<0"], rows)


def t43(m, mp=None):
    rows = []
    for a, lbl in [("nsr", "This method (boosted)"), ("nsr_full", "Boosted, full-data reward"),
                   ("pysindy", "PySINDy"), ("pysr", "PySR"), ("operon", "Operon"), ("gplearn", "gplearn")]:
        def v(key, nd=4, pct=False):
            x = g(m, "ts", f"{a}.{key}.10M")
            if mp is not None and a.startswith("nsr"):
                return f"{f(g(mp, 'ts', f'{a}.{key}.10M'), nd, pct)} → **{f(x, nd, pct)}**"
            return f(x, nd, pct)
        rows.append([lbl, v("med_r2"), v("support", pct=True), v("fn", pct=True), v("ceiling", pct=True),
                     v("rank", 2), v("s_fit", 1)])
    return table(["Arm", "Median R2", "Support correct", "Function recovered", "At noise ceiling",
                  "Friedman rank", "s/fit"], rows)


def t44(m, mp=None):
    def v(sec, key, nd=4, sign=False):
        x = g(m, sec, key)
        if mp is not None:
            return f"{f(g(mp, sec, key), nd, sign=sign)} → **{f(x, nd, sign=sign)}**"
        return f(x, nd, sign=sign)
    wl = lambda mm: f"{int(g(mm,'conf','wins'))} / {int(g(mm,'conf','losses'))}" if np.isfinite(g(mm, 'conf', 'wins')) else "n/a"
    rows = [
        ["Token-length cap", "12", "16"],
        ["Distinct well-formed trees", "about 5.4e13", "about 2.2e20"],
        ["Formulas (unit of analysis)", "9", f"{int(g(m,'conf','targets')) if np.isfinite(g(m,'conf','targets')) else 'n/a'} held out"],
        ["Paired fits", f"{int(g(m,'pc','n_fits')) if np.isfinite(g(m,'pc','n_fits')) else 'n/a'}", f"{int(g(m,'conf','n_fits')) if np.isfinite(g(m,'conf','n_fits')) else 'n/a'}"],
        ["Pre-registered", "no", "yes"],
        ["Mean advantage in R2", v("pc", "best_cond.delta", sign=True) + " (best of 4 lib x size)", v("conf", "mean", sign=True)],
        ["Median advantage in R2", "about 0", v("conf", "median", sign=True)],
        ["Formulas won / lost", "not separable", (f"{wl(mp)} → **{wl(m)}**" if mp is not None else wl(m))],
        ["Wilcoxon p", v("pc", "best_cond.p", 2) + " best; " + v("pc", "by_formula.p", 2) + " by formula", v("conf", "p", 2)],
        ["Redundant-operator gap", v("pc", "distractor_gap", sign=True), v("conf", "ds_gap", sign=True)],
    ]
    return table(["Property", "Small grammar", "Large grammar"], rows)


def kv_table(keys, mp, mn, title_cols=("Quantity", "Paper", "0.13.6", "Δ")):
    rows = []
    for lbl, sec, key, nd, kind in keys:
        a, b = g(mp, sec, key), g(mn, sec, key)
        pct = kind == "pct"
        sign = kind == "sign"
        d = delta(a, b, nd) if kind not in ("p",) else ""
        if pct and d != "n/a":
            d = f"{100 * (b - a):+.1f} pp"
        rows.append([lbl, f(a, nd, pct, sign), f(b, nd, pct, sign), d])
    return table(list(title_cols), rows)


FINDINGS = {
    "lib": [
        ("NSR median R2 10k", "lib", "nsr.med_r2.10k", 4, ""), ("NSR median R2 10M", "lib", "nsr.med_r2.10M", 4, ""),
        ("Full-data NSR median R2 10M", "lib", "nsr_full.med_r2.10M", 4, ""),
        ("NSR Friedman rank 10k", "lib", "nsr.rank.10k", 2, ""), ("NSR Friedman rank 10M", "lib", "nsr.rank.10M", 2, ""),
        ("Full-data NSR rank 10M", "lib", "nsr_full.rank.10M", 2, ""),
        ("Friedman chi2 10k", "lib", "friedman.chi2.10k", 2, ""), ("Friedman p 10k", "lib", "friedman.p.10k", 2, "p"),
        ("Friedman chi2 10M", "lib", "friedman.chi2.10M", 2, ""), ("Friedman p 10M", "lib", "friedman.p.10M", 2, "p"),
        ("gplearn rank 10M", "lib", "gplearn.rank.10M", 2, ""), ("PySR rank 10M", "lib", "pysr.rank.10M", 2, ""),
        ("PySINDy rank 10M", "lib", "pysindy.rank.10M", 2, ""), ("Operon rank 10M", "lib", "operon.rank.10M", 2, ""),
        ("NSR R2<0 (10k+10M)", "lib", "nsr.neg.10M", 0, ""),
        ("NSR s/fit 10k", "lib", "nsr.s_fit.10k", 1, ""), ("NSR s/fit 10M", "lib", "nsr.s_fit.10M", 1, ""),
        ("NSR cost factor 10k→10M", "lib", "nsr.cost_factor", 1, ""),
        ("Full-data NSR s/fit 10M", "lib", "nsr_full.s_fit.10M", 1, ""),
        ("Full vs subsampled: median ΔR2", "lib", "full_vs_sub.median_delta", 4, "sign"),
        ("Full vs subsampled: Wilcoxon p", "lib", "full_vs_sub.p", 2, "p"),
        ("Full vs subsampled: better / worse cells", "lib", "full_vs_sub.better", 0, ""),
        ("", "lib", "full_vs_sub.worse", 0, ""),
        ("Full vs subsampled: cost factor", "lib", "full_vs_sub.cost_factor", 1, ""),
        ("NSR median complexity 10M", "lib", "nsr.complexity.10M", 1, ""),
    ],
    "ts": [
        ("NSR median R2 10M", "ts", "nsr.med_r2.10M", 4, ""), ("NSR median R2 10k", "ts", "nsr.med_r2.10k", 4, ""),
        ("NSR support correct 10M", "ts", "nsr.support.10M", 1, "pct"),
        ("NSR function recovered 10M", "ts", "nsr.fn.10M", 1, "pct"),
        ("NSR at noise ceiling 10M", "ts", "nsr.ceiling.10M", 1, "pct"),
        ("NSR Friedman rank 10M", "ts", "nsr.rank.10M", 2, ""),
        ("Full-data NSR rank 10M", "ts", "nsr_full.rank.10M", 2, ""),
        ("Friedman chi2 10M", "ts", "friedman.chi2.10M", 2, ""), ("Friedman p 10M", "ts", "friedman.p.10M", 2, "p"),
        ("NSR vs PySR wins (of 30)", "ts", "h2h.pysr.wins", 0, ""),
        ("NSR vs Operon wins (of 30)", "ts", "h2h.operon.wins", 0, ""),
        ("NSR vs PySINDy wins (of 30)", "ts", "h2h.pysindy.wins", 0, ""),
        ("NSR 10k→10M median ΔR2", "ts", "scale.nsr.median_delta", 4, "sign"),
        ("NSR 10k→10M Wilcoxon p", "ts", "scale.nsr.p", 2, "p"),
        ("NSR s/fit 10M", "ts", "nsr.s_fit.10M", 1, ""), ("Full-data NSR s/fit 10M", "ts", "nsr_full.s_fit.10M", 1, ""),
        ("Full-data NSR median R2 10M", "ts", "nsr_full.med_r2.10M", 4, ""),
        ("Full-data NSR at ceiling 10M", "ts", "nsr_full.ceiling.10M", 1, "pct"),
    ],
    "pc": [
        ("Mean ΔR2, all 540 pairs", "pc", "mean_delta_all", 4, "sign"),
        ("Lowest-p (library x size) condition ΔR2", "pc", "best_cond.delta", 4, "sign"),
        ("  its Wilcoxon p", "pc", "best_cond.p", 2, "p"),
        ("Lowest-p of 12 (library x size x noise) ΔR2", "pc", "best_noise_cond.delta", 4, "sign"),
        ("  its Wilcoxon p", "pc", "best_noise_cond.p", 2, "p"),
        ("Conditions with p < 0.05 (of 12)", "pc", "n_cond_significant", 0, ""),
        ("By-formula Wilcoxon p (9 formulas)", "pc", "by_formula.p", 2, "p"),
        ("Redundant-operator gap (policy - control)", "pc", "distractor_gap", 4, "sign"),
        ("Fits with R2<0, policy", "pc", "neg.nsr", 0, ""), ("Fits with R2<0, control", "pc", "neg.random", 0, ""),
        ("Ladder: distractor gap, 60 iters", "pc", "ladder.ds_gap.lo", 3, "sign"),
        ("Ladder: distractor gap, 1000 iters", "pc", "ladder.ds_gap.hi", 3, "sign"),
        ("Ladder: ΔR2, 60 iters", "pc", "ladder.delta.lo", 4, "sign"),
        ("Ladder: ΔR2, 1000 iters", "pc", "ladder.delta.hi", 4, "sign"),
        ("Ladder: control unique valid exprs @1000", "pc", "ladder.pool_random.hi", 0, ""),
        ("Ladder: policy unique valid exprs @1000", "pc", "ladder.pool_nsr.hi", 0, ""),
    ],
    "conf": [
        ("Mean advantage (55 targets)", "conf", "mean", 4, "sign"), ("Median advantage", "conf", "median", 4, "sign"),
        ("Targets won", "conf", "wins", 0, ""), ("Targets lost", "conf", "losses", 0, ""), ("Ties", "conf", "ties", 0, ""),
        ("Wilcoxon p", "conf", "p", 2, "p"), ("Sign-test p", "conf", "sign_p", 2, "p"),
        ("Winsorised 10% mean", "conf", "winsor10", 4, "sign"), ("Mean excl. 3 largest", "conf", "excl_top3", 4, "sign"),
        ("Bootstrap 95% CI low", "conf", "boot_lo", 4, "sign"), ("Bootstrap 95% CI high", "conf", "boot_hi", 4, "sign"),
        ("Failure rate", "conf", "fail_rate", 1, "pct"), ("Failures policy", "conf", "fail.nsr", 0, ""),
        ("Failures control", "conf", "fail.random", 0, ""),
        ("Fits with R2<0, policy", "conf", "neg.nsr", 0, ""), ("Fits with R2<0, control", "conf", "neg.random", 0, ""),
        ("Stratum control R2 0.2-0.5", "conf", "stratum.0.2-0.5.mean", 4, "sign"),
        ("Stratum 0.5-0.8", "conf", "stratum.0.5-0.8.mean", 4, "sign"),
        ("Stratum 0.8-0.95", "conf", "stratum.0.8-0.95.mean", 4, "sign"),
        ("Stratum > 0.95", "conf", "stratum.>0.95.mean", 4, "sign"),
        ("Redundant-operator gap", "conf", "ds_gap", 4, "sign"),
        ("Policy mean R2 (clipped)", "conf", "nsr_mean_r2", 4, ""), ("Control mean R2 (clipped)", "conf", "rnd_mean_r2", 4, ""),
    ],
    "nguyen": [
        ("Policy exact recovery", "nguyen", "policy.recovery", 1, "pct"),
        ("Control exact recovery", "nguyen", "random.recovery", 1, "pct"),
        ("Policy mean best R2", "nguyen", "policy.mean_r2", 3, ""), ("Control mean best R2", "nguyen", "random.mean_r2", 3, ""),
        ("Paired cells", "nguyen", "pairs", 0, ""), ("Wins", "nguyen", "wins", 0, ""), ("Losses", "nguyen", "losses", 0, ""),
        ("Ties", "nguyen", "ties", 0, ""), ("Wilcoxon p", "nguyen", "p", 2, "p"),
        ("Nguyen-11 policy mean R2", "nguyen", "bench.nguyen11.policy.r2", 3, ""),
        ("Nguyen-11 control mean R2", "nguyen", "bench.nguyen11.random.r2", 3, ""),
        ("Hparam: mean R2 at lr 3e-4", "nguyen", "hp.lr=0.0003.mean_r2", 2, ""),
        ("Hparam: mean R2 at lr 1e-3", "nguyen", "hp.lr=0.001.mean_r2", 2, ""),
        ("Hparam: mean R2 at lr 3e-3", "nguyen", "hp.lr=0.003.mean_r2", 2, ""),
        ("Hparam: entropy 0 / 0.005 / 0.02", "nguyen", "hp.entropy_weight=0.mean_r2", 2, ""),
        ("", "nguyen", "hp.entropy_weight=0.005.mean_r2", 2, ""), ("", "nguyen", "hp.entropy_weight=0.02.mean_r2", 2, ""),
    ],
    "abl": [
        ("HV random (refined)", "abl", "hv.random.ref1", 3, ""), ("HV single-λ (refined)", "abl", "hv.single.ref1", 3, ""),
        ("HV λ-sweep (refined)", "abl", "hv.sweep.ref1", 3, ""),
        ("Sweep vs single: HV gain", "abl", "sweep_vs_single.gain", 3, "sign"),
        ("Sweep vs single: cells won", "abl", "sweep_vs_single.win_share", 0, "pct"),
        ("Sweep vs random: HV gain", "abl", "sweep_vs_random.gain", 3, "sign"),
        ("Sweep vs random: cells won", "abl", "sweep_vs_random.win_share", 0, "pct"),
        ("Refinement: median MSE reduction", "abl", "refine.median_reduction", 0, "pct"),
        ("Refinement: mean MSE reduction", "abl", "refine.mean_reduction", 0, "pct"),
        ("Refinement: share of fronts improved", "abl", "refine.improved_share", 0, "pct"),
        ("Sweep s/fit (refined)", "abl", "sec.sweep.ref1", 1, ""),
    ],
}


def neg_total(m):
    for k in ("nsr", "nsr_full"):
        tot = sum(g(m, "lib", f"{k}.neg.{t}") for t in ("10k", "10M") if np.isfinite(g(m, "lib", f"{k}.neg.{t}")))
        m.setdefault("lib", {})[f"{k}.neg_total"] = tot


# -------------------------------------------------------------- reports
def header(kind, cov):
    env = (H / "ENVIRONMENT.txt").read_text().splitlines()[:2] if (H / "ENVIRONMENT.txt").exists() else []
    done = sum(min(a, b) for a, b in cov.values()); tot = sum(b for _, b in cov.values())
    status = "COMPLETE" if done >= tot else f"INTERIM - {done}/{tot} fits ({100*done/tot:.0f}%)"
    return [f"# NSR paper, Section 4 rerun with nsr-engine 0.13.6 — {kind}", "",
            f"*Generated {time.strftime('%Y-%m-%d %H:%M')} · status: **{status}** · "
            f"{' · '.join(env)}*", ""]


SCOPE = """## What was rerun

Every experiment of Section 4 of `nsr_microprice_paper_new-comments-TK_2.docx`
(Appendix B.2, experiments 1-6) was rerun with the released **nsr-engine 0.13.6**, using
the paper's own drivers, grids, budgets, seeds and shared test sets. Results are in
`benchmarks/rerun_v0136/`.

* **Sections 4.2 and 4.3 (cross-library):** only the NSR arms (`nsr`, `nsr_full`) were
  rerun. PySINDy, PySR, Operon and gplearn do not depend on the NSR version; their
  rows are the paper's, on identical cells and the identical 2M-row test sets.
* **Sections 4.4-4.6:** both arms (the learned policy and its `lr = 0` control) are NSR
  and were all rerun, including the screening and entropy-tuning stages. The
  confirmatory run uses the paper's frozen target split (`target_split.csv`, 15 dev /
  55 held-out), as the pre-registration requires.
* Engine settings: every 0.11-0.13.6 option is off by default and was left off, so
  this measures the *default* engine of 0.13.6 against the engine that produced the
  paper's numbers: 0.5.0 for Sections 4.5-4.6 (July 2026), 0.6.0 for 4.2-4.3 (the
  `engine_version` column) and 0.6.0/0.6.1 for 4.4 (September 2026); Table A.1 lists
  0.6.1 for all. The drivers pin `boosting=False` where the paper used a single fit
  (the engine boosts by default since 0.7.0), so the method is the paper's. What
  differs is the engine path itself: the 0.7-0.9 changes, the 0.10 reference-front
  fixes and the 0.11 bug fixes (non-finite scores dropped before the pool, export
  and LP hang guards), which can change the front.
* Timing: fits ran in four parallel lanes, one thread per fit (the paper ran the
  cross-library sweeps one fit at a time with four threads). Per-fit seconds are
  therefore comparable between NSR arms of this rerun but are a conservative
  (slower) estimate when compared with the baselines' seconds from the paper.
"""


def build_comparison(mp, mn, cov, made):
    L = header("comparison report (paper results + 0.13.6 results)", cov) + [SCOPE]
    L += ["## Headline changes", "", headline(mp, mn), ""]
    sec = [
        ("4.2 Cross-library comparison on independent draws", "lib", ("lib_nsr", "lib_nsr_full"),
         "Table 4.2 (NSR rows: paper → **0.13.6**; baselines unchanged)", t42(mn, mp), "figC4_1.png",
         "Figure C4.1 (adds 0.13.6 to Figure 4.1)"),
        ("4.3 Cross-library comparison under autocorrelation", "ts", ("ts_nsr", "ts_nsr_full"),
         "Table 4.3 at 10,000,000 rows (NSR rows: paper → **0.13.6**)", t43(mn, mp), "figC4_2.png",
         "Figure C4.2 (adds 0.13.6 to Figure 4.2)"),
        ("4.4 Learned policy against random search", "conf", ("pc", "ladder", "conf"),
         "Table 4.4 (paper → **0.13.6**)", t44(mn, mp), "figC4_3.png", "Figure C4.3 (adds 0.13.6 to Figure 4.3)"),
        ("4.5 Positive control: Nguyen suite", "nguyen", ("nguyen", "hparam"), None, None, "figC4_4.png",
         "Figure C4.4 (adds 0.13.6 to Figure 4.4)"),
        ("4.6 λ-sweep ablation and refinement", "abl", ("abl",), None, None, "figC4_5.png",
         "Figure C4.5 (adds 0.13.6 to Figure 4.5)"),
    ]
    for title, key, ck, tcap, tab, fig, fcap in sec:
        L += [f"## {title}", "", f"Coverage: {cov_note(cov, *ck)}", ""]
        if tab:
            L += [f"**{tcap}**", "", tab, ""]
        if (FIG_C / fig).exists():
            L += [f"![{fcap}](figures_comparison/{fig})", "", f"*{fcap}*", ""]
        if key == "lib" and (FIG_C / "figC4_1b.png").exists():
            L += ["![Figure C4.1b](figures_comparison/figC4_1b.png)", "",
                  "*Figure C4.1b - NSR per-equation mean test R2 (noisy target, Finding 2's measure) at 10M rows; red tick = best baseline.*", ""]
        L += ["**Every quantity quoted in the text (Findings)**", ""]
        groups = {"lib": ["lib"], "ts": ["ts"], "conf": ["pc", "conf"], "nguyen": ["nguyen"], "abl": ["abl"]}[key]
        for gk in groups:
            L += [kv_table([k for k in FINDINGS[gk] if k[0]], mp, mn), ""]
        if key == "lib":
            L += [per_eq_table(mp, mn), "", attribution_42(mp, MV, mn), ""]
        if key == "conf":
            L += [stage_table(mp, mn, cov), ""]
    return "\n".join(L)


def attribution_42(mp, mv, mn):
    keys = [("Median R2 (clean) 10k", "nsr.med_r2.10k", "4"), ("Median R2 (clean) 10M", "nsr.med_r2.10M", "4"),
            ("Friedman rank 10k (of 5)", "nsr.rank.10k", "2"), ("Friedman rank 10M (of 5/6)", "nsr.rank.10M", "2"),
            ("Median s/fit 10k", "nsr.s_fit.10k", "1"), ("Median s/fit 10M", "nsr.s_fit.10M", "1"),
            ("R2<0 (10k+10M)", "nsr.neg_total", "0"), ("Median complexity 10M", "nsr.complexity.10M", "1")]
    eqs = ("bilinear_plus_linear", "poly_trig_mix", "damped_product", "sqrt_plus_product", "sin_plus_linear")
    keys += [(f"Finding 2 mean R2, {e} 10M", f"eq.{e}.nsr.med_r2.10M", "4") for e in eqs]
    from number_map import fmt
    rows = [[lbl, fmt(g(mp, "lib", k), kd), fmt(g(mv, "lib", k), kd), fmt(g(mn, "lib", k), kd)] for lbl, k, kd in keys]
    return ("### Where the 4.2 change comes from: boosting, not the version\n\n"
            "The NSR rows of the paper's Table 4.2 (`library_comparison/results/scale_comparison.csv`) are "
            "**single, unboosted fits**: their `scaling_mode` is `full` / `step_subsample=50000`, with no "
            "`boosted` and no `rounds_kept`. Section 4.2 says the opposite (\"run in the residual-boosted form "
            "of Section 3.12\"). A boosted 0.6.0 rerun of the `nsr` arm exists, unpublished, in "
            "`library_comparison/nsr_v060/scale_comparison.csv`. The middle column uses it, so the first step "
            "(paper → boosted 0.6.0) is the boosting effect and the second (boosted 0.6.0 → 0.13.6) is the "
            "version effect. The 10M rank in the middle column has 5 arms (that rerun has no full-data arm). "
            "Section 4.3's paper rows *were* boosted (`boosted(rounds=3,…)`), and there 0.13.6 reproduces "
            "them to within 3.4e-5 R2 per cell.\n\n"
            + table(["NSR quantity", "Paper as printed (unboosted 0.6.0)", "Boosted 0.6.0 (nsr_v060)", "0.13.6 (boosted)"], rows))


def per_eq_table(mp, mn):
    eqs = sorted({k.split(".")[1] for k in mp.get("lib", {}) if k.startswith("eq.") and ".nsr.med_r2" in k})
    rows = []
    for e in eqs:
        best = max(g(mp, "lib", f"eq.{e}.{b}.med_r2.10M") for b in ("pysindy", "pysr", "operon", "gplearn"))
        rows.append([f"`{e}`", f(g(mp, "lib", f"eq.{e}.nsr.med_r2.10M")), f(g(mn, "lib", f"eq.{e}.nsr.med_r2.10M")),
                     f(g(mp, "lib", f"eq.{e}.nsr_full.med_r2.10M")), f(g(mn, "lib", f"eq.{e}.nsr_full.med_r2.10M")),
                     f(best)])
    return "**Per-equation mean test R2 (noisy target, as in Finding 2) at 10M rows**\n\n" + table(
        ["Equation", "NSR paper", "NSR 0.13.6", "Full paper", "Full 0.13.6", "Best baseline"], rows)


def stage_table(mp, mn, cov):
    rows = []
    s_o, s_n = mp.get("screening", {}), mn.get("screening", {})
    if s_n:
        ov = len(s_o.get("_informative_set", set()) & s_n.get("_informative_set", set()))
        rows.append(["Screening: targets with headroom (control not always recovering)",
                     s_o.get("informative", "n/a"), s_n.get("informative", "n/a"),
                     f"overlap {ov} of {s_o.get('informative', 'n/a')}"])
        rows.append(["Screening: fits ok / run", f"{s_o.get('n_ok')}/{s_o.get('n_fits')}",
                     f"{s_n.get('n_ok')}/{s_n.get('n_fits')}", ""])
    e_o, e_n = mp.get("entropy", {}), mn.get("entropy", {})
    for k in sorted(e_o):
        if k.endswith("mean_r2"):
            rows.append([f"Entropy tuning: {k.replace('.mean_r2', '')}", f(e_o[k]), f(e_n.get(k, float('nan'))),
                         delta(e_o[k], e_n.get(k, float('nan')))])
    if not rows:
        return ""
    return ("**Pre-registration stages 1-3 (screening, split, entropy tuning)** — the "
            "confirmatory run keeps the paper's frozen split; the rerun screening is "
            "reported to show whether the same targets would be selected today.\n\n"
            + table(["Stage", "Paper", "0.13.6", "Note"], rows))


def headline(mp, mn):
    def line(lbl, sec, key, nd=4, pct=False):
        return f"| {lbl} | {f(g(mp, sec, key), nd, pct)} | {f(g(mn, sec, key), nd, pct)} |"
    rows = ["| Claim | Paper | 0.13.6 |", "|---|---|---|",
            line("4.2 NSR median R2, 10k / 10M", "lib", "nsr.med_r2.10k") [:-1] + f" / {f(g(mp,'lib','nsr.med_r2.10M'))} | {f(g(mn,'lib','nsr.med_r2.10k'))} / {f(g(mn,'lib','nsr.med_r2.10M'))} |",
            line("4.2 NSR Friedman rank at 10M (of 6)", "lib", "nsr.rank.10M", 2),
            line("4.3 boosted NSR Friedman rank at 10M (of 6)", "ts", "nsr.rank.10M", 2),
            line("4.3 boosted NSR median R2 at 10M", "ts", "nsr.med_r2.10M"),
            line("4.4 large-grammar mean advantage", "conf", "mean"),
            line("4.4 large-grammar Wilcoxon p", "conf", "p", 2),
            line("4.5 Nguyen recovery, policy", "nguyen", "policy.recovery", 1, True),
            line("4.5 Nguyen recovery, control", "nguyen", "random.recovery", 1, True),
            line("4.6 HV λ-sweep (refined)", "abl", "hv.sweep.ref1", 3),
            line("4.6 refinement median MSE reduction", "abl", "refine.median_reduction", 0, True)]
    # fix the first composite row
    rows[2] = (f"| 4.2 NSR median R2, 10k / 10M | {f(g(mp,'lib','nsr.med_r2.10k'))} / {f(g(mp,'lib','nsr.med_r2.10M'))} | "
               f"{f(g(mn,'lib','nsr.med_r2.10k'))} / {f(g(mn,'lib','nsr.med_r2.10M'))} |")
    return "\n".join(rows)


def build_replacement(mp, mn, cov, made):
    L = header("replacement report (NSR results replaced by 0.13.6)", cov) + [SCOPE]
    L += ["Tables and figures below are in the paper's own format, with every NSR value "
          "(and both arms of Sections 4.4-4.6) replaced by the 0.13.6 result. Baseline "
          "values in 4.2/4.3 are the paper's.", ""]
    L += ["## 4.2 Cross-library comparison on independent draws", "", f"Coverage: {cov_note(cov, 'lib_nsr', 'lib_nsr_full')}", "",
          f"**Table 4.2. Cross-library comparison on independently drawn data, {int(g(mn,'lib','n_fits')) if np.isfinite(g(mn,'lib','n_fits')) else 'n/a'} fits.**", "", t42(mn), ""]
    if (FIG_R / "fig4_1.png").exists():
        L += ["![Figure 4.1](figures_replacement/fig4_1.png)", "",
              "*Figure 4.1. Accuracy, noise-ceiling share and cost by method and sample size (0.13.6 NSR).*", ""]
    L += [kv_table([k for k in FINDINGS["lib"] if k[0]], mp, mn), "", per_eq_table(mp, mn), "",
          attribution_42(mp, MV, mn), ""]
    L += ["## 4.3 Cross-library comparison under autocorrelation", "", f"Coverage: {cov_note(cov, 'ts_nsr', 'ts_nsr_full')}", "",
          "**Table 4.3. Cross-library comparison under lag-1 autocorrelation of 0.89 to 0.99, at 10,000,000 rows.**", "", t43(mn), ""]
    if (FIG_R / "fig4_2.png").exists():
        L += ["![Figure 4.2](figures_replacement/fig4_2.png)", "", "*Figure 4.2. Accuracy by arm and sample size under autocorrelation (0.13.6 NSR).*", ""]
    L += [kv_table([k for k in FINDINGS["ts"] if k[0]], mp, mn), ""]
    L += ["## 4.4 The learned policy against random search", "", f"Coverage: {cov_note(cov, 'pc', 'ladder', 'conf')}", "",
          "**Table 4.4. The learned policy against its frozen-policy control, in two search spaces (0.13.6).**", "", t44(mn), ""]
    if (FIG_R / "fig4_3.png").exists():
        L += ["![Figure 4.3](figures_replacement/fig4_3.png)", "", "*Figure 4.3. (a) Held-out targets, control vs policy test R2; (b) mean advantage in the two search spaces (0.13.6).*", ""]
    L += [kv_table([k for k in FINDINGS["pc"] if k[0]], mp, mn), "", kv_table([k for k in FINDINGS["conf"] if k[0]], mp, mn), "",
          stage_table(mp, mn, cov), ""]
    L += ["## 4.5 Positive control: Nguyen suite", "", f"Coverage: {cov_note(cov, 'nguyen', 'hparam')}", ""]
    if (FIG_R / "fig4_4.png").exists():
        L += ["![Figure 4.4](figures_replacement/fig4_4.png)", "", "*Figure 4.4. Nguyen positive control under raw-error reward (0.13.6).*", ""]
    L += [kv_table([k for k in FINDINGS["nguyen"] if k[0]], mp, mn), ""]
    L += ["## 4.6 λ-sweep ablation and refinement", "", f"Coverage: {cov_note(cov, 'abl')}", ""]
    if (FIG_R / "fig4_5.png").exists():
        L += ["![Figure 4.5](figures_replacement/fig4_5.png)", "", "*Figure 4.5. Ablating the λ-sweep (0.13.6).*", ""]
    L += [kv_table([k for k in FINDINGS["abl"] if k[0]], mp, mn), ""]
    return "\n".join(L)


def to_docx(md: Path):
    try:
        subprocess.run(["pandoc", md.name, "-o", md.with_suffix(".docx").name, "--resource-path=."],
                       cwd=str(md.parent), check=True, capture_output=True)
    except Exception as e:
        print("pandoc failed:", e)


def write_number_updates(mp, mn, cov):
    from number_map import NUMBERS, fmt
    done = sum(min(a, b) for a, b in cov.values()); tot = sum(b for _, b in cov.values())
    L = ["# Section 4 numbers: paper value -> 0.13.6 value", "",
         f"*Generated {time.strftime('%Y-%m-%d %H:%M')} from the CSVs; {done}/{tot} 0.13.6 fits done.*", "",
         "`paper (CSV)` is the value recomputed from the paper's own CSVs; it equals the printed "
         "value except where flagged in DOCX_UPDATES.md section 1. `changed` compares the rounded "
         "strings as they would be printed.", "",
         "| # | Location in the .docx | Printed in paper | paper (CSV) | 0.13.6 | changed |", "|---|---|---|---|---|---|"]
    for i, (loc, printed, sec, key, kind) in enumerate(NUMBERS, 1):
        a, b = fmt(g(mp, sec, key), kind), fmt(g(mn, sec, key), kind)
        ch = "n/a" if b == "n/a" else ("**yes**" if a != b else "no")
        L.append(f"| {i} | {loc} | {printed} | {a} | {b} | {ch} |")
    (OUT / "NUMBER_UPDATES.md").write_text("\n".join(L) + "\n")


MV: dict = {}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    paper = M.load_paper()
    new = M.load_new(paper)
    mp = M.all_metrics(paper)
    mn = M.all_metrics(new)
    cov = coverage()
    global MV
    MV = {"lib": M.lib(M.load_v060_boosted(paper))}
    write_merged(new)
    made_r = figures_replacement(new, mn)
    made_c = figures_comparison(mp, mn)
    for name, text in (("REPORT_comparison.md", build_comparison(mp, mn, cov, made_c)),
                       ("REPORT_replacement.md", build_replacement(mp, mn, cov, made_r))):
        p = OUT / name
        p.write_text(text + "\n")
        to_docx(p)
        print("wrote", p)
    write_number_updates(mp, mn, cov)
    # machine-readable dump for the docx-update notes
    flat = []
    for sec in sorted(set(mp) | set(mn)):
        for k in sorted(set(mp.get(sec, {})) | set(mn.get(sec, {}))):
            a, b = mp.get(sec, {}).get(k), mn.get(sec, {}).get(k)
            if k.startswith("_"):
                continue
            flat.append(dict(section=sec, key=k, paper=a, v0136=b))
    pd.DataFrame(flat).to_csv(OUT / "all_metrics_paper_vs_0136.csv", index=False)


if __name__ == "__main__":
    main()
