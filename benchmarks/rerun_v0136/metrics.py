"""Every number quoted in Section 4 of the paper, recomputed from CSVs.

One function per experiment. Each takes data frames and returns a flat dict
of named quantities, so the same code yields the paper's values (old CSVs) and
the 0.13.6 values (new CSVs), and the two can be compared key by key.

Definitions follow the repository's own report scripts, and the paper's
values are reproduced exactly from the old CSVs (checked by ``selfcheck``).
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

HERE = Path(__file__).resolve().parent
B = HERE.parent
# Results folder of the run being analysed: this folder by default; set NSR_RUN_DIR to
# analyse another run (e.g. the GPU run) with the same code.
H = Path(os.environ.get("NSR_RUN_DIR", HERE)).resolve()
for p in (B, B / "policy_contribution", B / "policy_decisive"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

CEIL_TOL = 1e-3
LIB_ARMS = ["nsr", "nsr_full", "pysindy", "pysr", "operon", "gplearn"]
LABEL = {"nsr": "This method (NSR)", "nsr_full": "NSR, full-data reward",
         "pysindy": "PySINDy", "pysr": "PySR", "operon": "Operon", "gplearn": "gplearn"}

# ---------------------------------------------------------------- data sets
PAPER = dict(
    lib=B / "library_comparison/results/scale_comparison.csv",
    ts=B / "timeseries_comparison/results/ts_comparison.csv",
    pc=B / "policy_contribution/results/policy_contribution.csv",
    ladder=B / "policy_contribution/results/budget_ladder.csv",
    screening=B / "policy_decisive/results/screening.csv",
    entropy=B / "policy_decisive/results/entropy_tuning.csv",
    conf=B / "policy_decisive/results/confirmatory.csv",
    # Sections 4.5/4.6 quote the run archived before the Dec-2026 reruns.
    nguyen=B / "archive_pre_v0132/results/nguyen.csv",
    hparam=B / "archive_pre_v0132/results/nguyen_hparam.csv",
    abl=B / "archive_pre_v0132/results/ablations.csv",
)
NEW = dict(
    lib_nsr=H / "library/scale_nsr.csv",
    lib_nsr_full=H / "library/scale_nsr_full.csv",
    ts_nsr=H / "timeseries/ts_nsr.csv",
    ts_nsr_full=H / "timeseries/ts_nsr_full.csv",
    pc=H / "policy_contribution/policy_contribution.csv",
    ladder=H / "policy_contribution/budget_ladder.csv",
    screening=H / "policy_decisive/screening.csv",
    entropy=H / "policy_decisive/entropy_tuning.csv",
    conf=H / "policy_decisive/confirmatory.csv",
    nguyen=H / "referee/nguyen.csv",
    hparam=H / "referee/nguyen_hparam.csv",
    abl=H / "referee/ablations.csv",
)


def _read(p: Path) -> pd.DataFrame:
    return pd.read_csv(p) if Path(p).exists() else pd.DataFrame()


V060_BOOSTED = B / "library_comparison/nsr_v060/scale_comparison.csv"


def load_v060_boosted(paper: dict) -> pd.DataFrame:
    """4.2 data with the paper's NSR rows swapped for the boosted 0.6.0 rerun.

    The paper's Table 4.2 NSR rows (results/scale_comparison.csv) are single,
    unboosted fits (scaling_mode has no "boosted"), although Section 4.2 says
    the method ran residual-boosted. A boosted 0.6.0 rerun of the `nsr` arm
    (no `nsr_full`) exists in nsr_v060/; it isolates the version effect."""
    base = paper["lib"][~paper["lib"].method.isin(["nsr", "nsr_full"])]
    v = _read(V060_BOOSTED)
    return pd.concat([base, v[v.method == "nsr"]], ignore_index=True)


def load_paper() -> dict[str, pd.DataFrame]:
    return {k: _read(v) for k, v in PAPER.items()}


def load_new(paper: dict | None = None) -> dict[str, pd.DataFrame]:
    """0.13.6 data. For the cross-library studies only the NSR arms were
    re-run; the baselines are not NSR and do not change with its version, so
    they are taken from the paper's CSV (same cells, same shared test set)."""
    paper = paper or load_paper()
    out = {}
    for k in ("lib", "ts"):
        base = paper[k][~paper[k].method.isin(["nsr", "nsr_full"])]
        parts = sorted(Path(NEW[f"{k}_nsr_full"]).parent.glob(Path(NEW[f"{k}_nsr_full"]).stem + "*.csv"))
        new = [_read(NEW[f"{k}_nsr"]), *[_read(p) for p in parts]]
        out[k] = pd.concat([base, *[n for n in new if len(n)]], ignore_index=True)
    for k in ("pc", "ladder", "screening", "entropy", "conf", "nguyen", "hparam", "abl"):
        out[k] = _read(NEW[k])
    return out


def _num(d, cols):
    d = d.copy()
    for c in cols:
        if c in d:
            d[c] = pd.to_numeric(d[c], errors="coerce")
    return d


def _friedman(g, metric, arms, keys):
    w = g.pivot_table(index=keys, columns="method", values=metric)
    w = w.reindex(columns=[a for a in arms if a in w.columns]).dropna()
    if len(w) < 5 or w.shape[1] < 3:
        return {}, float("nan"), float("nan"), len(w)
    st = stats.friedmanchisquare(*[w[c].to_numpy() for c in w])
    return (w.rank(axis=1, ascending=False).mean().to_dict(),
            float(st.statistic), float(st.pvalue), len(w))


def _wilcox(x):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    nz = x[x != 0]
    return float(stats.wilcoxon(nz).pvalue) if len(nz) else float("nan")


def _coverage(d, arms, rows, cells):
    g = d[d.rows == rows]
    return {a: int((g[(g.method == a)].status == "ok").sum()) for a in arms}


# ------------------------------------------------------------ 4.2 library
def lib(d: pd.DataFrame) -> dict:
    d = _num(d, ["test_r2", "test_r2_clean", "fit_seconds", "complexity_sympy"])
    d = d.drop_duplicates(["equation", "method", "seed", "noise_label", "rows"], keep="last")
    ok = d[d.status == "ok"]
    r = {"n_fits": len(d), "n_ok": len(ok)}
    keys = ["equation", "noise_label", "seed"]
    for rows, tag in ((10_000, "10k"), (10_000_000, "10M")):
        g = ok[ok.rows == rows]
        for a in LIB_ARMS:
            s = g[g.method == a]
            if s.empty:
                continue
            r[f"{a}.n.{tag}"] = len(s)
            r[f"{a}.med_r2.{tag}"] = float(s.test_r2_clean.median())
            r[f"{a}.s_fit.{tag}"] = float(s.fit_seconds.median())
            r[f"{a}.neg.{tag}"] = int((s.test_r2_clean < 0).sum())
            r[f"{a}.complexity.{tag}"] = float(s.complexity_sympy.median())
        ranks, chi, p, n = _friedman(g, "test_r2", LIB_ARMS, keys)
        for a, v in ranks.items():
            r[f"{a}.rank.{tag}"] = v
        r[f"friedman.chi2.{tag}"], r[f"friedman.p.{tag}"], r[f"friedman.blocks.{tag}"] = chi, p, n
    for a in ("nsr", "nsr_full"):
        r[f"{a}.neg_total"] = sum(r.get(f"{a}.neg.{t}", 0) for t in ("10k", "10M"))
    # Finding 2: per-equation medians at 10M
    g = ok[ok.rows == 10_000_000]
    # The paper's Finding 2 quotes the MEAN of the noisy-target test R2 per
    # equation (e.g. 0.9918 = the mean noise ceiling), unlike Table 4.2.
    for (eq, m), s in g.groupby(["equation", "method"]):
        r[f"eq.{eq}.{m}.med_r2.10M"] = float(s.test_r2.mean())
        r[f"eq.{eq}.{m}.clean_median.10M"] = float(s.test_r2_clean.median())
    # Finding 3: cost scaling
    for a in ("nsr", "pysr", "operon", "gplearn", "pysindy"):
        if f"{a}.s_fit.10k" in r and f"{a}.s_fit.10M" in r:
            r[f"{a}.cost_factor"] = r[f"{a}.s_fit.10M"] / r[f"{a}.s_fit.10k"]
    # Finding 4: nsr_full vs nsr at 10M, paired
    a = g[g.method == "nsr"].set_index(keys).test_r2_clean
    b = g[g.method == "nsr_full"].set_index(keys).test_r2_clean
    j = pd.concat([a.rename("a"), b.rename("b")], axis=1).dropna()
    if len(j):
        dd = (j.b - j.a).to_numpy()
        r["full_vs_sub.pairs"] = len(j)
        r["full_vs_sub.median_delta"] = float(np.median(dd))
        r["full_vs_sub.p"] = _wilcox(dd)
        r["full_vs_sub.better"] = int((dd > 0).sum())
        r["full_vs_sub.worse"] = int((dd < 0).sum())
        r["full_vs_sub.cost_factor"] = r.get("nsr_full.s_fit.10M", np.nan) / r.get("nsr.s_fit.10M", np.nan)
    return r


# ---------------------------------------------------------- 4.3 timeseries
TS_ARMS = ["nsr", "nsr_full", "pysindy", "pysr", "operon", "gplearn"]


def ts(d: pd.DataFrame) -> dict:
    d = _num(d, ["test_r2", "test_r2_clean", "fit_seconds", "noise", "lag_support_correct", "recovered_fn"])
    d = d.drop_duplicates(["equation", "method", "seed", "noise_label", "rows"], keep="last")
    ok = d[d.status == "ok"].copy()
    ok["atc"] = ok.test_r2 >= 1 / (1 + ok.noise ** 2) - CEIL_TOL
    r = {"n_fits": len(d), "n_ok": len(ok)}
    keys = ["equation", "noise_label", "seed"]
    for rows, tag in ((10_000, "10k"), (10_000_000, "10M")):
        g = ok[ok.rows == rows]
        for a in TS_ARMS:
            s = g[g.method == a]
            if s.empty:
                continue
            r[f"{a}.n.{tag}"] = len(s)
            r[f"{a}.med_r2.{tag}"] = float(s.test_r2_clean.median())
            r[f"{a}.support.{tag}"] = float(s.lag_support_correct.mean())
            r[f"{a}.fn.{tag}"] = float(s.recovered_fn.mean())
            r[f"{a}.ceiling.{tag}"] = float(s.atc.mean())
            r[f"{a}.s_fit.{tag}"] = float(s.fit_seconds.median())
        ranks, chi, p, n = _friedman(g, "test_r2", TS_ARMS, keys)
        for a, v in ranks.items():
            r[f"{a}.rank.{tag}"] = v
        r[f"friedman.chi2.{tag}"], r[f"friedman.p.{tag}"], r[f"friedman.blocks.{tag}"] = chi, p, n
    g = ok[ok.rows == 10_000_000]
    n = g[g.method == "nsr"].set_index(keys).test_r2_clean
    for a in ("pysr", "operon", "pysindy", "gplearn"):
        o = g[g.method == a].set_index(keys).test_r2_clean
        j = pd.concat([n.rename("n"), o.rename("o")], axis=1).dropna()
        r[f"h2h.{a}.wins"] = int((j.n > j.o).sum())
        r[f"h2h.{a}.losses"] = int((j.n < j.o).sum())
    # Finding 6: 10k -> 10M paired change per arm
    for a in ("nsr", "pysr", "operon", "pysindy", "gplearn"):
        s = ok[ok.method == a]
        x = s[s.rows == 10_000].set_index(keys).test_r2_clean
        y = s[s.rows == 10_000_000].set_index(keys).test_r2_clean
        j = pd.concat([x.rename("x"), y.rename("y")], axis=1).dropna()
        if len(j):
            dd = (j.y - j.x).to_numpy()
            r[f"scale.{a}.median_delta"] = float(np.median(dd))
            r[f"scale.{a}.p"] = _wilcox(dd)
    return r


# ------------------------------------------------- 4.4 small grammar (null)
def pc(d: pd.DataFrame, ladder: pd.DataFrame) -> dict:
    import analysis as A
    d = d.copy()
    d["ok"] = (d.status == "ok") & pd.to_numeric(d.test_r2_clean, errors="coerce").notna()
    pr = A.paired(d)
    r = {"n_fits": len(d), "pairs": len(pr)}
    nb = A.noise_breakdown(pr)
    # "Most favourable" condition = lowest Wilcoxon p (the paper's "+0.0101,
    # p = 0.13" is the hard-library 10M row of the cell table, p = 0.129).
    cs = A.cell_summary(pr)
    best = cs.sort_values("p").iloc[0]
    r["best_cond.delta"], r["best_cond.p"] = float(best.delta), float(best.p)
    r["best_cond.label"] = f"{best.regime}/{best.scale}"
    bn = nb.sort_values("p").iloc[0]
    r["best_noise_cond.delta"], r["best_noise_cond.p"] = float(bn.delta), float(bn.p)
    r["best_noise_cond.label"] = f"{bn.regime}/{bn.scale}/{bn.noise_label}"
    r["n_cond_significant"] = int((nb.p < 0.05).sum())
    r["n_conditions"] = len(nb)
    fl = A.formula_level_test(pr)
    r["by_formula.p"], r["by_formula.mean"] = fl["p"], fl["mean"]
    r["mean_delta_all"] = float(pr.delta.mean())
    t = pd.to_numeric(d.test_r2_clean, errors="coerce")
    for m in ("nsr", "random"):
        r[f"neg.{m}"] = int(((d.method == m) & (t < 0)).sum())
    r["distractor_gap"] = float((pr.nsr_distractor_share - pr.random_distractor_share).mean())
    if len(ladder):
        from report_budget_ladder import paired_ladder, rung_table
        # The paper's ladder used seeds 0-2; the current driver default is 0-4.
        # Headline keys use the paper's seeds; "ladder5." keys use every seed run.
        for pre, L in (("ladder.", ladder[ladder.seed.isin([0, 1, 2])].copy()),
                       ("ladder5.", ladder.copy())):
            if pre == "ladder5." and set(ladder.seed.unique()) <= {0, 1, 2}:
                continue
            L["ok"] = (L.status == "ok") & pd.to_numeric(L.test_r2_clean, errors="coerce").notna()
            rt = rung_table(paired_ladder(L))
            lo, hi = rt.iloc[0], rt.iloc[-1]
            r[pre + "iters"] = f"{int(lo.n_iters)}->{int(hi.n_iters)}"
            r[pre + "ds_gap.lo"], r[pre + "ds_gap.hi"] = float(lo.delta_ds), float(hi.delta_ds)
            r[pre + "delta.lo"], r[pre + "delta.hi"] = float(lo.delta), float(hi.delta)
            top = L[(L.ok) & (L.n_iters == hi.n_iters)]
            r[pre + "pool_random.hi"] = float(top[top.method == "random"].pool_size.mean())
            r[pre + "pool_nsr.hi"] = float(top[top.method == "nsr"].pool_size.mean())
            r[pre + "seeds"] = int(L.seed.nunique())
    return r


# ---------------------------------------------- 4.4 large grammar (prereg)
def conf(d: pd.DataFrame) -> dict:
    from report_confirmatory import paired_cells, per_target, signed_rank
    d = d.copy()
    d["ok"] = (d.status == "ok") & pd.to_numeric(d.test_r2_clean, errors="coerce").notna()
    pc_ = paired_cells(d)
    pt = per_target(pc_)
    x = pt.delta.to_numpy()
    sr = signed_rank(x)
    r = {"n_fits": len(d), "fail_rate": float(1 - d.ok.mean()),
         "fail.nsr": int((~d[d.method == "nsr"].ok).sum()),
         "fail.random": int((~d[d.method == "random"].ok).sum()),
         "targets": len(pt), "mean": sr["mean"], "median": sr["median"],
         "wins": sr["wins"], "losses": sr["losses"], "ties": sr["ties"], "p": sr["p"]}
    k = sr["wins"] + sr["losses"]
    t = pd.to_numeric(d.test_r2_clean, errors="coerce")
    for m in ("nsr", "random"):
        r[f"neg.{m}"] = int(((d.method == m) & (t < 0)).sum())
    r["sign_p"] = float(stats.binomtest(sr["wins"], k).pvalue) if k else float("nan")
    lo, hi = np.quantile(x, [0.1, 0.9])
    r["winsor10"] = float(np.clip(x, lo, hi).mean())
    r["excl_top3"] = float(np.sort(x)[:-3].mean())
    rng = np.random.default_rng(0)
    bs = rng.choice(x, size=(10_000, len(x)), replace=True).mean(axis=1)
    r["boot_lo"], r["boot_hi"] = (float(v) for v in np.quantile(bs, [0.025, 0.975]))
    # Finding 9: strata by the frozen control-difficulty band (assigned at
    # screening, carried in the CSV's `band` column), as report_confirmatory does.
    for band in ("<0.2", "0.2-0.5", "0.5-0.8", "0.8-0.95", ">0.95"):
        s = pt[pt.band == band]
        r[f"stratum.{band}.mean"] = float(s.delta.mean()) if len(s) else float("nan")
        r[f"stratum.{band}.n"] = len(s)
    dsd = pc_.delta_ds.dropna().to_numpy()
    r["ds_gap"] = float(dsd.mean())
    # The paper's p=5.2e-44 is over the pooled candidate pools, which the CSV
    # does not hold; the cell-level test is reported alongside.
    r["ds_gap.p_cells"] = _wilcox(dsd)
    r["nsr_mean_r2"], r["rnd_mean_r2"] = float(pt.nsr_r2.mean()), float(pt.rnd_r2.mean())
    r["_per_target"] = pt
    return r


def screening(d: pd.DataFrame) -> dict:
    if d.empty:
        return {}
    d = _num(d, ["recovered", "test_r2_clean"])
    ok = d[d.status == "ok"]
    rec = ok.groupby("target").recovered.min()
    return {"n_fits": len(d), "n_ok": len(ok), "targets": int(ok.target.nunique()),
            "always_recovered": int((rec == 1).sum()),
            "informative": int((rec < 1).sum()),
            "_informative_set": set(rec[rec < 1].index)}


def entropy(d: pd.DataFrame) -> dict:
    if d.empty:
        return {}
    d = _num(d, ["test_r2_clean"])
    ok = d[d.status == "ok"].copy()
    ok["r2c"] = ok.test_r2_clean.clip(lower=0)
    out = {"n_fits": len(d), "n_ok": len(ok)}
    for (m, f), s in ok.groupby(["method", ok.entropy_floor.astype(str)]):
        out[f"{m}.floor={f}.mean_r2"] = float(s.r2c.mean())
    return out


# --------------------------------------------------------------- 4.5 Nguyen
def nguyen(d: pd.DataFrame, hp: pd.DataFrame) -> dict:
    d = _num(d, ["recovered", "best_test_r2"])
    ok = d[d.status == "ok"]
    r = {"n_fits": len(d)}
    # As Figure 4.4: over the cells where both arms finished.
    k = ["benchmark", "seed"]
    common = (ok[ok.method == "policy"].set_index(k).index
              .intersection(ok[ok.method == "random"].set_index(k).index))
    for m in ("policy", "random"):
        s = ok[ok.method == m].set_index(k).loc[common]
        r[f"{m}.recovery"] = float(s.recovered.mean())
        r[f"{m}.mean_r2"] = float(s.best_test_r2.mean())
    j = pd.concat([ok[ok.method == "policy"].set_index(k).best_test_r2.rename("p"),
                   ok[ok.method == "random"].set_index(k).best_test_r2.rename("r")], axis=1).dropna()
    dd = (j.p - j.r).to_numpy()
    tol = 1e-6
    r["wins"], r["losses"] = int((dd > tol).sum()), int((dd < -tol).sum())
    r["ties"], r["pairs"] = int((np.abs(dd) <= tol).sum()), len(dd)
    r["p"] = _wilcox(np.where(np.abs(dd) <= tol, 0, dd))
    for b, s in ok.groupby("benchmark"):
        for m in ("policy", "random"):
            t = s[s.method == m]
            r[f"bench.{b}.{m}.rec"] = float(t.recovered.mean())
            r[f"bench.{b}.{m}.r2"] = float(t.best_test_r2.mean())
    if len(hp):
        hp = _num(hp, ["best_test_r2", "lr", "entropy_weight", "epsilon"])
        h = hp[hp.status == "ok"]
        for col in ("lr", "entropy_weight", "epsilon"):
            for v, s in h.groupby(col):
                r[f"hp.{col}={v:g}.mean_r2"] = float(s.best_test_r2.mean())
    return r


# --------------------------------------------------------- 4.6 ablations
def abl(d: pd.DataFrame) -> dict:
    d = _num(d, ["hypervolume", "best_mse", "refined"])
    ok = d[d.status == "ok"]
    r = {"n_fits": len(d)}
    for (m, ref), s in ok.groupby(["mode", "refined"]):
        r[f"hv.{m}.ref{int(ref)}"] = float(s.hypervolume.mean())
        r[f"sec.{m}.ref{int(ref)}"] = float(pd.to_numeric(s.fit_seconds).mean())
    # Paired comparisons pool the refined and unrefined fronts (as the paper).
    k = ["equation", "seed", "refined"]
    hv = {m: ok[ok["mode"] == m].set_index(k).hypervolume for m in ("random", "single", "sweep")}
    for other in ("single", "random"):
        j = pd.concat([hv["sweep"].rename("a"), hv[other].rename("b")], axis=1).dropna()
        r[f"sweep_vs_{other}.gain"] = float((j.a - j.b).mean())
        r[f"sweep_vs_{other}.win_share"] = float((j.a > j.b).mean())
    kk = ["equation", "mode", "seed"]
    r0 = ok[ok.refined == 0].set_index(kk).best_mse
    r1 = ok[ok.refined == 1].set_index(kk).best_mse
    j = pd.concat([r0.rename("a"), r1.rename("b")], axis=1).dropna()
    j = j[(j.a > 0) & np.isfinite(j.a) & np.isfinite(j.b)]
    red = 1 - j.b / j.a
    r["refine.median_reduction"] = float(red.median())
    r["refine.mean_reduction"] = float(red.mean())
    r["refine.improved_share"] = float((red > 0).mean())
    r["_refine_red"] = red.to_numpy()
    return r


def all_metrics(data: dict) -> dict:
    out = {}
    if len(data.get("lib", [])): out["lib"] = lib(data["lib"])
    if len(data.get("ts", [])): out["ts"] = ts(data["ts"])
    if len(data.get("pc", [])): out["pc"] = pc(data["pc"], data.get("ladder", pd.DataFrame()))
    if len(data.get("conf", [])): out["conf"] = conf(data["conf"])
    if len(data.get("screening", [])): out["screening"] = screening(data["screening"])
    if len(data.get("entropy", [])): out["entropy"] = entropy(data["entropy"])
    if len(data.get("nguyen", [])): out["nguyen"] = nguyen(data["nguyen"], data.get("hparam", pd.DataFrame()))
    if len(data.get("abl", [])): out["abl"] = abl(data["abl"])
    return out


# Paper values (as printed in the .docx) used to check this module.
PAPER_PRINTED = {
    ("lib", "nsr.med_r2.10k"): 0.9937, ("lib", "nsr.med_r2.10M"): 0.9509,
    ("lib", "nsr_full.med_r2.10M"): 0.9723, ("lib", "nsr.rank.10k"): 4.77,
    ("lib", "nsr.rank.10M"): 5.28, ("lib", "nsr_full.rank.10M"): 5.22,
    ("lib", "nsr.s_fit.10k"): 6.6, ("lib", "nsr.s_fit.10M"): 30.3,
    ("lib", "nsr_full.s_fit.10M"): 663.3, ("lib", "friedman.chi2.10M"): 367.17,
    ("lib", "full_vs_sub.p"): 0.18, ("lib", "full_vs_sub.better"): 28, ("lib", "full_vs_sub.worse"): 30,
    ("ts", "nsr.med_r2.10M"): 0.9930, ("ts", "nsr.support.10M"): 0.467,
    ("ts", "nsr.ceiling.10M"): 0.433, ("ts", "nsr.rank.10M"): 2.72,
    ("ts", "nsr_full.rank.10M"): 3.38, ("ts", "nsr.s_fit.10M"): 135.5,
    ("ts", "h2h.pysr.wins"): 25, ("ts", "h2h.operon.wins"): 20,
    ("ts", "scale.nsr.median_delta"): 0.0015, ("ts", "scale.nsr.p"): 0.97,
    ("pc", "best_cond.delta"): 0.0120, ("pc", "best_cond.p"): 0.13, ("pc", "by_formula.p"): 0.73,
    ("conf", "stratum.0.2-0.5.mean"): 0.1191, ("conf", "stratum.0.5-0.8.mean"): 0.0930,
    ("conf", "stratum.0.8-0.95.mean"): 0.0026, ("conf", "stratum.>0.95.mean"): 0.0011,
    ("pc", "ladder.ds_gap.lo"): -0.039, ("pc", "ladder.ds_gap.hi"): -0.149,
    ("pc", "ladder.delta.lo"): 0.0145, ("pc", "ladder.delta.hi"): -0.0249,
    ("pc", "ladder.pool_random.hi"): 53829, ("pc", "ladder.pool_nsr.hi"): 8134,
    ("conf", "mean"): 0.0561, ("conf", "median"): 0.0352, ("conf", "wins"): 41,
    ("conf", "losses"): 13, ("conf", "p"): 2.8e-05, ("conf", "sign_p"): 1.8e-04,
    ("conf", "winsor10"): 0.0510, ("conf", "excl_top3"): 0.0382,
    ("conf", "boot_lo"): 0.0268, ("conf", "boot_hi"): 0.0867, ("conf", "fail_rate"): 0.020,
    ("conf", "ds_gap"): -0.0154,
    ("lib", "eq.product.nsr.med_r2.10M"): 0.9918, ("lib", "eq.bilinear_plus_linear.nsr.med_r2.10M"): 0.6862,
    ("lib", "eq.poly_trig_mix.nsr.med_r2.10M"): 0.8436, ("lib", "eq.square_plus_linear.nsr.med_r2.10M"): 0.9867,
    ("lib", "eq.damped_product.nsr_full.med_r2.10M"): 0.8766,
    ("nguyen", "policy.recovery"): 0.49, ("nguyen", "random.recovery"): 0.09,
    ("nguyen", "policy.mean_r2"): 0.970, ("nguyen", "random.mean_r2"): 0.940,
    ("nguyen", "wins"): 45, ("nguyen", "losses"): 5, ("nguyen", "ties"): 7, ("nguyen", "p"): 2e-07,
    ("abl", "hv.sweep.ref1"): 0.817, ("abl", "hv.single.ref1"): 0.780, ("abl", "hv.random.ref1"): 0.810,
    ("abl", "sweep_vs_single.gain"): 0.04, ("abl", "sweep_vs_single.win_share"): 0.57,
    ("abl", "sweep_vs_random.gain"): 0.008, ("abl", "sweep_vs_random.win_share"): 0.50,
    ("abl", "refine.median_reduction"): 0.37, ("abl", "refine.mean_reduction"): 0.45,
    ("abl", "refine.improved_share"): 0.91,
}


def selfcheck():
    m = all_metrics(load_paper())
    bad = 0
    for (sec, key), want in PAPER_PRINTED.items():
        got = m.get(sec, {}).get(key, float("nan"))
        ok = np.isfinite(got) and (abs(got - want) <= max(0.006 * abs(want), 0.006) if abs(want) < 1e3
                                   else abs(got - want) / want < 0.01)
        if key.endswith(".p") or key in ("p", "sign_p"):
            ok = np.isfinite(got) and (abs(np.log10(max(got, 1e-300)) - np.log10(want)) < 0.15)
        if not ok:
            bad += 1
        print(f"{'ok ' if ok else 'XX '} {sec:7s} {key:32s} paper={want:<10g} csv={got:.6g}")
    print(f"{bad} mismatches")


if __name__ == "__main__":
    selfcheck()
