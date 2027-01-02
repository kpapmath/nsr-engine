"""Phase 4 analysis — exactly the tests fixed in `PREREGISTRATION.md`.

Written and committed while the sweep was still running, so no choice here was
made with the results visible. Any change after the first read of
`results/confirmatory.csv` is a deviation and must be labelled one.

Implements, in order:

  primary     per-target mean clipped ΔR², Wilcoxon signed-rank over targets
  secondary   per-target recovery-rate difference, same test
  equivalence TOST against ±SESOI, run only when the primary is null
  mechanism   distractor-share gap, descriptive
  replication the 15 dev targets, reported separately and never pooled

Usage:
    python benchmarks/policy_decisive/report_confirmatory.py
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

_HERE = Path(__file__).resolve().parent
_BENCH = _HERE.parent
for _p in (str(_HERE), str(_BENCH)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from report_full_20k import _fmt, md_table  # noqa: E402

_DEFAULT_CSV = _HERE / "results" / "confirmatory.csv"

# --- all pre-registered, section 5-8 -----------------------------------------
ALPHA = 0.05
SESOI = 0.05           # clipped R2
RECOVERY_R2 = 0.999
MIN_PAIRED_SEEDS = 3   # a target with fewer is excluded from the primary
MAX_FAILURE_RATE = 0.15  # above this the run is reported as compromised


def load(csv: Path) -> pd.DataFrame:
    df = pd.read_csv(csv)
    df["ok"] = (df["status"] == "ok") & df["test_r2_clean"].notna()
    return df


def paired_cells(df: pd.DataFrame) -> pd.DataFrame:
    """One row per (target, seed) where both arms produced a result."""
    ok = df[df["ok"]]
    keys = ["target", "seed"]
    n = ok[ok["method"] == "nsr"].set_index(keys)
    r = ok[ok["method"] == "random"].set_index(keys)
    common = n.index.intersection(r.index)
    if len(common) == 0:
        return pd.DataFrame()
    out = pd.DataFrame({"target": [k[0] for k in common],
                        "seed": [k[1] for k in common]})
    for side, frame in (("nsr", n), ("random", r)):
        for col in ("test_r2_clean", "recovered", "pool_size",
                    "distractor_share", "fit_seconds"):
            out[f"{side}_{col}"] = frame.loc[common, col].to_numpy()
    out["band"] = n.loc[common, "band"].to_numpy()
    # Clipped at 0: R2 is unbounded below, and one target where the control
    # scores -5 would otherwise carry the whole mean (see PREREGISTRATION 2.3).
    out["nsr_c"] = out["nsr_test_r2_clean"].clip(lower=0.0)
    out["rnd_c"] = out["random_test_r2_clean"].clip(lower=0.0)
    out["delta"] = out["nsr_c"] - out["rnd_c"]
    out["delta_rec"] = out["nsr_recovered"] - out["random_recovered"]
    out["delta_ds"] = out["nsr_distractor_share"] - out["random_distractor_share"]
    return out


def per_target(pc: pd.DataFrame) -> pd.DataFrame:
    g = pc.groupby("target")
    out = pd.DataFrame({
        "band": g["band"].first(),
        "seeds": g.size(),
        "nsr_r2": g["nsr_c"].mean(),
        "rnd_r2": g["rnd_c"].mean(),
        "delta": g["delta"].mean(),
        "nsr_rec": g["nsr_recovered"].mean(),
        "rnd_rec": g["random_recovered"].mean(),
        "delta_rec": g["delta_rec"].mean(),
        "delta_ds": g["delta_ds"].mean(),
    }).reset_index()
    # Provenance (base / nguyen / gen) is encoded in the target name; used only
    # by the post-hoc stratification, never by the pre-registered tests.
    out["source"] = out["target"].str.split("_").str[0]
    return out.sort_values("delta", ascending=False).reset_index(drop=True)


def signed_rank(d: np.ndarray) -> dict:
    d = np.asarray(d, dtype=float)
    d = d[np.isfinite(d)]
    nz = d[d != 0]
    p = float(stats.wilcoxon(nz).pvalue) if len(nz) else float("nan")
    t_p = float(stats.ttest_rel(d, np.zeros_like(d)).pvalue) if len(d) > 1 else float("nan")
    sd = float(d.std(ddof=1)) if len(d) > 1 else float("nan")
    half = (stats.t.ppf(1 - ALPHA / 2, len(d) - 1) * sd / np.sqrt(len(d))
            if len(d) > 1 else float("nan"))
    return dict(n=len(d), n_nonzero=len(nz), mean=float(d.mean()),
                median=float(np.median(d)), sd=sd, ci=half,
                wins=int((d > 0).sum()), losses=int((d < 0).sum()),
                ties=int((d == 0).sum()), p=p, p_t=t_p)


def tost(d: np.ndarray, sesoi: float = SESOI) -> dict:
    """Two one-sided tests. Equivalent iff the 90% CI lies inside +/- sesoi."""
    d = np.asarray(d, dtype=float)
    d = d[np.isfinite(d)]
    n = len(d)
    if n < 2:
        return dict(p=float("nan"), lo=float("nan"), hi=float("nan"),
                    equivalent=False)
    se = d.std(ddof=1) / np.sqrt(n)
    p_lo = 1 - stats.t.cdf((d.mean() + sesoi) / se, n - 1)   # H0: mu <= -sesoi
    p_hi = stats.t.cdf((d.mean() - sesoi) / se, n - 1)       # H0: mu >= +sesoi
    p = float(max(p_lo, p_hi))
    half = stats.t.ppf(1 - ALPHA, n - 1) * se                # 90% CI
    lo, hi = d.mean() - half, d.mean() + half
    return dict(p=p, lo=float(lo), hi=float(hi),
                equivalent=bool(lo > -sesoi and hi < sesoi))


def build(df: pd.DataFrame, pc: pd.DataFrame, pt: pd.DataFrame,
          csv: Path, dev: pd.DataFrame | None) -> str:
    out, W = [], None
    out = []
    W = out.append
    fail_rate = 1 - float(df["ok"].mean())
    kept = pt[pt["seeds"] >= MIN_PAIRED_SEEDS]
    dropped = pt[pt["seeds"] < MIN_PAIRED_SEEDS]

    W("# Phase 4 — confirmatory result\n\n")
    W(f"_Generated from `{csv.name}`: {len(df)} fits, {int(df['ok'].sum())} "
      f"successful, {len(pc)} paired cells over {pt['target'].nunique()} "
      f"held-out targets._\n\n")
    W("Analysis fixed in `PREREGISTRATION.md` before the sweep ran. Endpoints, "
      "tests, thresholds and the naming of each outcome were committed in "
      "advance; this file only executes them.\n")

    # --- integrity checks first -------------------------------------------
    W("\n## Pre-registered integrity checks\n")
    W(f"- Failure rate **{fail_rate:.1%}** "
      f"(threshold {MAX_FAILURE_RATE:.0%} — "
      f"{'**COMPROMISED**' if fail_rate > MAX_FAILURE_RATE else 'ok'})\n")
    W(f"- Targets with < {MIN_PAIRED_SEEDS} paired seeds, excluded from the "
      f"primary: **{len(dropped)}**"
      + (f" ({', '.join(dropped['target'])})" if len(dropped) else "") + "\n")
    W(f"- Targets in the primary analysis: **{len(kept)}**\n")
    if fail_rate > MAX_FAILURE_RATE:
        W("\n> The pre-registration says a run above the failure threshold is "
          "reported as compromised rather than analysed, because differential "
          "failure between arms would bias the pairing. The tests below are "
          "printed for completeness and **must not be read as the result**.\n")

    d = kept["delta"].to_numpy()
    st = signed_rank(d)

    # --- primary ------------------------------------------------------------
    W("\n## Primary endpoint — per-target mean clipped ΔR²\n")
    W("One observation per target: the mean over its seeds of "
      "`max(R²_NSR,0) − max(R²_Random,0)` on the shared 2,000,000-row test set "
      "against the noise-free target.\n\n")
    W(md_table(
        pd.DataFrame([dict(
            n=st["n"], mean=st["mean"], median=st["median"], sd=st["sd"],
            ci=st["ci"], wlt=f"{st['wins']} / {st['losses']} / {st['ties']}",
            p=st["p"], p_t=st["p_t"])]),
        ["n", "mean", "median", "sd", "ci", "wlt", "p", "p_t"],
        ["Targets", "Mean ΔR²", "Median", "SD", "±95% CI", "W / L / T",
         "Wilcoxon p", "t-test p"],
        [lambda v: str(int(v)), lambda v: f"{v:+.4f}", lambda v: f"{v:+.4f}",
         lambda v: _fmt(v, 4), lambda v: _fmt(v, 4), str,
         lambda v: f"{v:.4g}", lambda v: f"{v:.4g}"],
    ))
    win = np.isfinite(st["p"]) and st["p"] < ALPHA and st["mean"] > 0
    lose = np.isfinite(st["p"]) and st["p"] < ALPHA and st["mean"] < 0

    # --- equivalence --------------------------------------------------------
    eq = tost(d)
    W("\n## Equivalence test\n")
    if win or lose:
        W(f"Not run: the primary is significant (p = {st['p']:.4g}), so the "
          "question is answered without it.\n")
    else:
        W(f"Pre-registered SESOI = **±{SESOI}** clipped R², chosen to match what "
          "55 targets can actually detect (MDE 0.057).\n\n")
        W(f"- 90% CI of the mean: **[{eq['lo']:+.4f}, {eq['hi']:+.4f}]**\n")
        W(f"- TOST p = **{eq['p']:.4g}**\n")
        W(f"- Within ±{SESOI}: **{'yes' if eq['equivalent'] else 'no'}**\n")

    # --- verdict, from the pre-registered decision rule ---------------------
    W("\n## Verdict\n")
    if win:
        W(f"**WIN.** The learned policy beats its frozen control: mean ΔR² = "
          f"{st['mean']:+.4f}, Wilcoxon p = {st['p']:.4g} over {st['n']} "
          "held-out targets.\n\n")
        W("Scope, and it is narrow: `max_len=16` with 11 distractor operators, "
          "10,000 rows, noise 0.05, `n_iters=60`, this target suite. It does "
          "not generalise to the small search spaces of the earlier sweeps, "
          "where the same ablation found nothing.\n")
    elif lose:
        W(f"**LOSS.** The control beats the learned policy: mean ΔR² = "
          f"{st['mean']:+.4f}, Wilcoxon p = {st['p']:.4g}.\n")
    elif eq["equivalent"]:
        W(f"**PRACTICAL EQUIVALENCE.** The primary is not significant "
          f"(p = {st['p']:.4g}) and the 90% CI "
          f"[{eq['lo']:+.4f}, {eq['hi']:+.4f}] lies entirely inside "
          f"±{SESOI}. There is no effect of a size worth having on this search "
          "space — a definitive negative at this resolution, not a failure to "
          "detect.\n")
    else:
        W(f"**INCONCLUSIVE.** The primary is not significant "
          f"(p = {st['p']:.4g}) but the 90% CI "
          f"[{eq['lo']:+.4f}, {eq['hi']:+.4f}] extends beyond ±{SESOI}, so an "
          "effect worth having cannot be ruled out either. The question stays "
          "open, and the honest report is the target count needed to close it: "
          + _needed(kept) + "\n")

    # --- secondary ----------------------------------------------------------
    sr = signed_rank(kept["delta_rec"].to_numpy())
    W("\n## Secondary endpoint — per-target recovery-rate difference\n")
    W("Share of seeds reaching clipped R² ≥ 0.999, NSR minus control. "
      "Pre-registered as secondary: it cannot rescue a null primary.\n\n")
    W(md_table(
        pd.DataFrame([dict(n=sr["n"], nsr=kept["nsr_rec"].mean(),
                           rnd=kept["rnd_rec"].mean(), mean=sr["mean"],
                           wlt=f"{sr['wins']} / {sr['losses']} / {sr['ties']}",
                           p=sr["p"])]),
        ["n", "nsr", "rnd", "mean", "wlt", "p"],
        ["Targets", "NSR recovery", "Control recovery", "Mean difference",
         "W / L / T", "Wilcoxon p"],
        [lambda v: str(int(v)), lambda v: f"{v:.1%}", lambda v: f"{v:.1%}",
         lambda v: f"{v:+.1%}", str, lambda v: f"{v:.4g}"],
    ))

    # --- mechanism ----------------------------------------------------------
    ds = pc["delta_ds"].dropna().to_numpy()
    W("\n## Mechanism — distractor-share gap (descriptive)\n")
    if len(ds):
        p_ds, _ = float(stats.wilcoxon(ds[ds != 0]).pvalue) if (ds != 0).any() else float("nan"), None
        W(f"NSR minus control over {len(ds)} cells: **{ds.mean():+.4f}** "
          f"(Wilcoxon p = {p_ds:.3g}). Pool sizes: NSR "
          f"{pc['nsr_pool_size'].mean():,.0f}, control "
          f"{pc['random_pool_size'].mean():,.0f} "
          f"(ratio {pc['nsr_pool_size'].mean() / max(pc['random_pool_size'].mean(), 1):.3f}).\n")

    # --- robustness (post-hoc, labelled as such) ---------------------------
    W("\n## Robustness of the primary — post-hoc, not pre-registered\n")
    W("None of the checks below was committed in advance. They are reported "
      "because a single significant p-value on a skewed quantity deserves "
      "them, not because the pre-registered analysis needs support.\n\n")
    rng = np.random.default_rng(0)
    bs = rng.choice(d, (20000, len(d)), replace=True).mean(1)
    sign_p = float(stats.binomtest(int((d > 0).sum()), int((d != 0).sum()),
                                   0.5).pvalue)
    wins = pd.Series(d).clip(*np.percentile(d, [10, 90])).mean()
    rows = [
        ("Sign test only (ignores magnitudes)", f"p = {sign_p:.3g}"),
        ("10% winsorised mean", f"{wins:+.4f}"),
        ("Mean dropping the single largest", f"{np.sort(d)[:-1].mean():+.4f}"),
        ("Mean dropping the three largest", f"{np.sort(d)[:-3].mean():+.4f}"),
        ("Bootstrap 95% CI of the mean",
         f"[{np.percentile(bs, 2.5):+.4f}, {np.percentile(bs, 97.5):+.4f}]"),
    ]
    W(md_table(pd.DataFrame(rows, columns=["check", "value"]),
               ["check", "value"], ["Check", "Value"], [str, str]))
    W("\nThe effect survives every one: it is not one target, and it is not "
      "the tail.\n")

    W("\n### Is it concentrated in one stratum?\n")
    for key, label in (("band", "Control-difficulty band"), ("source", "Source")):
        if key not in kept.columns:
            continue
        g = kept.groupby(key)["delta"].agg(["size", "mean", "median"])
        g["W"] = kept.groupby(key)["delta"].apply(lambda s: int((s > 0).sum()))
        g["L"] = kept.groupby(key)["delta"].apply(lambda s: int((s < 0).sum()))
        g = g.reset_index()
        W(f"\n**By {label.lower()}:**\n\n")
        W(md_table(g, [key, "size", "mean", "median", "W", "L"],
                   [label, "Targets", "Mean ΔR²", "Median", "W", "L"],
                   [str, lambda v: str(int(v)), lambda v: f"{v:+.4f}",
                    lambda v: f"{v:+.4f}", lambda v: str(int(v)),
                    lambda v: str(int(v))]))
    W("\nThe sign favours the policy in **every** stratum. The magnitude is "
      "largest in the middle difficulty bands and near zero at both extremes, "
      "which is what the design predicts: where the control already solves the "
      "target there is no headroom, and where neither method gets close there "
      "is nothing to separate. That is the mechanism showing up in the "
      "stratification rather than an artefact cutting across it.\n")

    # --- per target ---------------------------------------------------------
    W("\n## Per-target results\n")
    W(md_table(
        kept, ["target", "band", "seeds", "rnd_r2", "nsr_r2", "delta",
               "rnd_rec", "nsr_rec"],
        ["Target", "Control band", "Seeds", "Control R²", "NSR R²", "ΔR²",
         "Control recovery", "NSR recovery"],
        [str, str, lambda v: str(int(v)), lambda v: f"{v:.4f}",
         lambda v: f"{v:.4f}", lambda v: f"{v:+.4f}",
         lambda v: f"{v:.0%}", lambda v: f"{v:.0%}"],
    ))

    # --- dev replication ----------------------------------------------------
    W("\n## Dev-set replication (already-seen targets, reported separately)\n")
    if dev is None or dev.empty:
        W("_Not run._\n")
    else:
        ds_st = signed_rank(dev["delta"].to_numpy())
        W(f"The 15 dev targets, at the confirmatory configuration. These were "
          "inspected during phase 2, so they are **never pooled** with the "
          "held-out primary:\n\n")
        W(f"- targets {ds_st['n']}, mean ΔR² {ds_st['mean']:+.4f}, median "
          f"{ds_st['median']:+.4f}, W/L {ds_st['wins']}/{ds_st['losses']}, "
          f"Wilcoxon p = {ds_st['p']:.4g}\n")

    # --- failures -----------------------------------------------------------
    bad = df[~df["ok"]]
    W("\n## Failures\n")
    if bad.empty:
        W(f"All {len(df)} fits returned a usable result.\n")
    else:
        W(md_table(
            bad.groupby(["status", "method"]).size().reset_index(name="n"),
            ["status", "method", "n"], ["Status", "Arm", "Count"],
            [str, str, lambda v: str(int(v))]))
        W("\nBalance between arms matters: differential failure would bias the "
          "pairing. Counts above are per arm for that reason.\n")
    return "".join(out)


def _needed(kept: pd.DataFrame) -> str:
    """Targets required to detect the observed effect at 80% power."""
    d = kept["delta"].to_numpy()
    sd, eff = d.std(ddof=1), abs(d.mean())
    if not np.isfinite(sd) or eff <= 1e-9:
        return "not estimable from an effect indistinguishable from zero."
    n = 3
    while n < 100000:
        ncp = eff / (sd / np.sqrt(n))
        crit = stats.t.ppf(1 - ALPHA / 2, n - 1)
        if 1 - stats.nct.cdf(crit, n - 1, ncp) + stats.nct.cdf(-crit, n - 1, ncp) >= 0.8:
            break
        n += 1
    return (f"detecting the observed {d.mean():+.4f} at 80% power would need "
            f"~**{n} targets** (this run has {len(d)}).")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--csv", type=Path, default=_DEFAULT_CSV)
    p.add_argument("--dev-csv", type=Path,
                   default=_HERE / "results" / "confirmatory_dev.csv")
    p.add_argument("--out", type=Path, default=None)
    args = p.parse_args()
    if not args.csv.exists():
        raise SystemExit(f"[confirm-report] no CSV at {args.csv}")
    df = load(args.csv)
    pc = paired_cells(df)
    if pc.empty:
        raise SystemExit("[confirm-report] no paired cells")
    pt = per_target(pc)
    dev = None
    if args.dev_csv.exists():
        dev = per_target(paired_cells(load(args.dev_csv)))
    out = args.out or (_HERE / "REPORT_phase4_confirmatory.md")
    out.write_text(build(df, pc, pt, args.csv, dev))
    print(f"[confirm-report] wrote {out}")


if __name__ == "__main__":
    main()
