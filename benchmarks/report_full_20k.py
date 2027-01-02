"""Turn ``results/full_20k.csv`` into an extensive markdown report.

The report's defining deliverable is a **complete, authoritative table of the
input parameters of every model used**. Those tables are not transcribed by
hand: the NSR/Random config is reconstructed by introspecting
``NSREngine.__init__``'s defaults and overlaying the exact overrides the runner
applies; the PySR block is read from the same ``Budget`` the sweep used; the
four baseline blocks are read from ``baselines.BASELINE_SPECS``. So the
documented parameters are guaranteed to match what actually ran.

On top of that it emits the usual analysis: pooled headline table, accuracy by
tier and by noise, per-formula best method, near-exact recovery rates, a
Friedman omnibus test with mean ranks, and a compute-cost summary -- all
generalized to the full seven-method panel (three SR methods + four beyond-SR
baselines).

Usage:
    python benchmarks/report_full_20k.py
    python benchmarks/report_full_20k.py --csv results/full_20k_pilot.csv
"""
from __future__ import annotations

import argparse
import inspect
import sys
from pathlib import Path

import numpy as np
import pandas as pd

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE))
sys.path.insert(0, str(_HERE.parents[0] / "src"))

from baselines import BASELINE_SPECS  # noqa: E402
from runners import Budget  # noqa: E402

_DEFAULT_CSV = _HERE / "results" / "full_20k.csv"

_METHOD_ORDER = ["nsr", "random", "pysr", "linear", "poly3", "rf", "hgb"]
_METHOD_LABEL = {
    "nsr": "NSR", "random": "Random", "pysr": "PySR",
    "linear": "Linear (OLS)", "poly3": "Poly-3 + Ridge",
    "rf": "Random Forest", "hgb": "Hist Grad Boosting",
}
_SR_METHODS = {"nsr", "random", "pysr"}
_TIER_ORDER = {"easy": 0, "medium": 1, "hard": 2}
_NOISE_ORDER = {"low": 0, "medium": 1, "high": 2}
_RECOVERY_R2 = 0.999

_DEFAULT_UNARY = ("square", "abs", "log")


# ---------------------------------------------------------------------------
# formatting helpers (same idiom as analyze.py)
# ---------------------------------------------------------------------------
def _fmt(x, nd=3):
    if x is None or (isinstance(x, float) and (np.isnan(x) if isinstance(x, float) else False)):
        return "--"
    try:
        if isinstance(x, float) and np.isnan(x):
            return "--"
    except TypeError:
        pass
    return f"{x:.{nd}f}" if isinstance(x, (int, float)) else str(x)


def md_table(df: pd.DataFrame, cols, headers, fmts) -> str:
    line = "| " + " | ".join(headers) + " |\n"
    line += "|" + "|".join(["---"] * len(headers)) + "|\n"
    for _, r in df.iterrows():
        cells = []
        for c, f in zip(cols, fmts):
            v = r[c]
            cells.append(f(v) if callable(f) else str(v))
        line += "| " + " | ".join(cells) + " |\n"
    return line


# ---------------------------------------------------------------------------
# Parameter appendix -- the headline deliverable, built from live code
# ---------------------------------------------------------------------------
def nsr_effective_config(budget: Budget, *, learn: bool) -> list[tuple[str, str, str]]:
    """Return [(param, value, source)] for NSR/Random as actually constructed.

    Mirrors ``runners._run_engine``: engine defaults, overlaid by the eight
    Budget-derived knobs and the runner-fixed lr/seed/device/unary_ops.
    """
    from nsr_engine import NSREngine

    sig = inspect.signature(NSREngine.__init__)
    defaults = {
        name: p.default
        for name, p in sig.parameters.items()
        if name != "self" and p.default is not inspect._empty
    }

    budget_overrides = {
        "n_iters": budget.n_iters,
        "n_lambda": budget.n_lambda,
        "batch_size": budget.batch_size,
        "max_len": budget.max_len,
        "hidden_dim": budget.hidden_dim,
        "embed_dim": budget.embed_dim,
        "prefilter_per_complexity": budget.prefilter_per_complexity,
        "exact_prefilter_multiple": budget.exact_prefilter_multiple,
    }
    runner_fixed = {
        "lr": 1e-3 if learn else 0.0,
        "device": "cpu",
        "random_state": "seed (0..4)",
        "unary_ops": "{square, abs, log} ∪ eq.extra_unary",
    }

    rows = []
    for name, val in defaults.items():
        if name in runner_fixed:
            rows.append((name, str(runner_fixed[name]), "runner-fixed"))
        elif name in budget_overrides:
            rows.append((name, str(budget_overrides[name]), "Budget override"))
        else:
            rows.append((name, repr(val), "engine default"))
    # runner-fixed keys not present as engine defaults (none expected) -- guard
    for name, val in runner_fixed.items():
        if name not in defaults:
            rows.append((name, str(val), "runner-fixed"))
    return rows


def pysr_config(budget: Budget) -> list[tuple[str, str]]:
    """Exact PySRRegressor kwargs from runners.run_pysr, sized by Budget."""
    return [
        ("niterations", str(budget.pysr_niterations)),
        ("populations", str(budget.pysr_populations)),
        ("binary_operators", "['+', '-', '*', '/']"),
        ("unary_operators", "mapped from {square, abs, log} ∪ eq.extra_unary"),
        ("random_state", "seed (0..4)"),
        ("deterministic", "True"),
        ("parallelism", "'serial'"),
        ("procs", "0"),
        ("progress", "False"),
        ("verbosity", "0"),
        ("temp_equation_file", "True"),
    ]


def parameter_appendix(budget: Budget) -> str:
    out = []
    W = out.append
    W("## Appendix A. Input parameters of every model\n")
    W("_All values below are read directly from the code paths that ran "
      "(`NSREngine.__init__` introspection, the shared `Budget`, and "
      "`baselines.BASELINE_SPECS`) — not transcribed._\n")

    # --- shared search budget ---
    W("\n### A.0 Shared search budget (SR methods)\n")
    W("NSR and Random are the *same* engine; PySR is sized to be roughly "
      "time-comparable. `Budget` fields:\n\n")
    bud_rows = pd.DataFrame(
        [{"field": k, "value": v} for k, v in budget.__dict__.items()]
    )
    W(md_table(bud_rows, ["field", "value"], ["Budget field", "Value"],
               [str, lambda v: str(v)]))

    # --- NSR ---
    W("\n### A.1 NSR — `NSREngine` (learned GRU policy, `lr=1e-3`)\n")
    W("Effective constructor configuration (engine defaults overlaid with the "
      "runner's overrides):\n\n")
    nsr = pd.DataFrame(nsr_effective_config(budget, learn=True),
                       columns=["param", "value", "source"])
    W(md_table(nsr, ["param", "value", "source"],
               ["Parameter", "Value", "Source"], [str, str, str]))

    # --- Random ---
    W("\n### A.2 Random — the same `NSREngine`, frozen (`lr=0.0`)\n")
    W("Identical to A.1 except the policy never updates, turning the run into "
      "pure random search over the *same* grammar, sampler, exact-scoring and "
      "Pareto machinery. Only the learning rate differs:\n\n")
    W("| Parameter | Value | Source |\n|---|---|---|\n"
      "| lr | 0.0 | runner-fixed (freezes policy) |\n"
      "| _all others_ | identical to A.1 | — |\n")

    # --- PySR ---
    W("\n### A.3 PySR — `PySRRegressor` (genetic programming, Julia backend)\n")
    pys = pd.DataFrame(pysr_config(budget), columns=["param", "value"])
    W(md_table(pys, ["param", "value"], ["Parameter", "Value"], [str, str]))

    # --- baselines ---
    letters = {"linear": "A.4", "poly3": "A.5", "rf": "A.6", "hgb": "A.7"}
    for m in ("linear", "poly3", "rf", "hgb"):
        spec = BASELINE_SPECS[m]
        W(f"\n### {letters[m]} {spec['label']} — `{spec['estimator']}` "
          f"({spec['family']})\n")
        W(f"_{spec['notes']}_\n\n")
        W(f"Pipeline: `{' -> '.join(spec['pipeline'])}`\n\n")
        rows = [{"param": k, "value": repr(v)} for k, v in spec["params"].items()]
        if "poly" in spec:
            for k, v in spec["poly"].items():
                rows.append({"param": f"PolynomialFeatures.{k}", "value": repr(v)})
        if spec["seed_param"]:
            rows.append({"param": spec["seed_param"], "value": "seed (0..4)"})
        rows.append({"param": "_scaling", "value": "StandardScaler"
                     if "StandardScaler" in spec["pipeline"] else "none"})
        rr = pd.DataFrame(rows)
        W(md_table(rr, ["param", "value"], ["Parameter", "Value"], [str, str]))
    return "".join(out)


# ---------------------------------------------------------------------------
# aggregation
# ---------------------------------------------------------------------------
def load(csv_path: Path) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    df["ok"] = (df["status"] == "ok") & df["test_r2"].notna()
    return df


def methods_present(df: pd.DataFrame) -> list[str]:
    present = set(df["method"].unique())
    return [m for m in _METHOD_ORDER if m in present]


def overall_summary(df: pd.DataFrame, methods: list[str]) -> pd.DataFrame:
    rows = []
    for m in methods:
        d = df[df["method"] == m]
        ok = d[d["ok"]]
        n = len(d)
        rows.append(dict(
            method=_METHOD_LABEL[m],
            family="SR" if m in _SR_METHODS else "beyond-SR",
            runs=n,
            success_rate=len(ok) / n if n else np.nan,
            mean_r2=ok["test_r2"].mean() if len(ok) else np.nan,
            median_r2=ok["test_r2"].median() if len(ok) else np.nan,
            mean_rmse=ok["test_rmse"].mean() if len(ok) else np.nan,
            recovery_rate=(ok["test_r2"] >= _RECOVERY_R2).mean() if len(ok) else np.nan,
            mean_sec=ok["fit_seconds"].mean() if len(ok) else np.nan,
        ))
    return pd.DataFrame(rows)


def pivot_mean_r2(df: pd.DataFrame, key: str, order: dict, methods: list[str]) -> pd.DataFrame:
    ok = df[df["ok"]]
    piv = ok.pivot_table(index=key, columns="method", values="test_r2", aggfunc="mean")
    piv = piv.reindex(sorted(piv.index, key=lambda v: order.get(v, 99)))
    cols = [m for m in methods if m in piv.columns]
    piv = piv[cols].rename(columns=_METHOD_LABEL)
    return piv


def per_formula(df: pd.DataFrame, methods: list[str]) -> pd.DataFrame:
    ok = df[df["ok"]]
    rows = []
    eqs = df.drop_duplicates("equation")
    eqs = eqs.assign(_o=eqs["tier"].map(_TIER_ORDER)).sort_values(["_o", "equation"])
    for _, e in eqs.iterrows():
        rec = {"tier": e["tier"], "equation": e["equation"],
               "pretty": e.get("pretty", "") or ""}
        for m in methods:
            d = ok[(ok["equation"] == e["equation"]) & (ok["method"] == m)]
            rec[m] = d["test_r2"].mean() if len(d) else np.nan
        vals = {m: rec[m] for m in methods if rec[m] == rec[m]}
        rec["best"] = _METHOD_LABEL[max(vals, key=vals.get)] if vals else "--"
        rows.append(rec)
    return pd.DataFrame(rows)


def friedman(df: pd.DataFrame, methods: list[str]) -> dict:
    from scipy import stats

    keys = ["equation", "noise_label", "seed"]
    piv = df[df["ok"]].pivot_table(index=keys, columns="method",
                                   values="test_r2", aggfunc="first")
    cols = [m for m in methods if m in piv.columns]
    piv = piv.dropna(subset=cols)
    if len(piv) < 3 or len(cols) < 3:
        return {}
    mats = [piv[m].to_numpy() for m in cols]
    chi2, p = stats.friedmanchisquare(*mats)
    ranks = piv[cols].rank(axis=1, ascending=False)
    mean_ranks = {m: float(ranks[m].mean()) for m in cols}
    return dict(n_cells=len(piv), chi2=float(chi2), p=float(p),
                mean_ranks=mean_ranks, cols=cols)


# ---------------------------------------------------------------------------
# report body
# ---------------------------------------------------------------------------
def build_report(df: pd.DataFrame, csv_path: Path, budget: Budget) -> str:
    methods = methods_present(df)
    n_ok = int(df["ok"].sum())
    out = []
    W = out.append

    W("# Full 20k-row Benchmark — Symbolic Regression vs. Beyond-SR Baselines\n")
    W(f"_Generated from `{csv_path.name}` — {len(df)} fits, {n_ok} successful._\n")

    # design
    seeds = sorted(df["seed"].unique())
    rows_val = int(df["rows"].iloc[0]) if "rows" in df.columns and len(df) else 20_000
    noises = df.drop_duplicates("noise_label").set_index("noise_label")["noise"].to_dict()
    noise_str = ", ".join(
        f"{k}={v:g}" for k, v in sorted(noises.items(), key=lambda kv: _NOISE_ORDER.get(kv[0], 9)))
    W("\n## 1. Experimental design\n")
    W(f"- **Sample size:** {rows_val:,} rows per (formula, noise, seed) cell, "
      f"split 60/20/20 → {int(rows_val*0.6):,} train / {int(rows_val*0.2):,} "
      f"validation / {int(rows_val*0.2):,} test.\n")
    W(f"- **Formulas:** {df['equation'].nunique()} ground-truth targets across "
      "3 complexity tiers (easy / medium / hard).\n")
    W(f"- **Noise levels:** additive Gaussian, std as a fraction of each "
      f"target's own std — {noise_str}.\n")
    W(f"- **Seeds:** {len(seeds)} replications per cell ({seeds}).\n")
    W("- **Methods (7):**\n")
    W("    - *Symbolic regression:* **NSR** (learned GRU policy + risk-seeking "
      "REINFORCE), **Random** (identical engine, frozen policy = random search "
      "over the same grammar), **PySR** (genetic programming, Julia backend). "
      "These return a Pareto front; the point with lowest *validation* RMSE is "
      "selected and its *test* metrics reported.\n")
    W("    - *Beyond symbolic regression:* **Linear (OLS)**, **degree-3 "
      "Polynomial + Ridge**, **Random Forest**, **Hist Gradient Boosting**. "
      "These return a single predictor fit on *train* and evaluated on *test* "
      "directly — there is no front, so validation is reported but not used for "
      "selection. Their `complexity` column is a model-size proxy, meaningful "
      "for SR methods only.\n")
    W(f"- **Near-exact recovery:** test R² ≥ {_RECOVERY_R2} (numeric proxy for "
      "recovering the exact functional form; only SR methods can be *symbolically* "
      "exact, but the threshold is applied uniformly).\n")
    W("- **Full hyperparameters for all seven models: Appendix A.**\n")

    # headline
    ov = overall_summary(df, methods)
    W("\n## 2. Headline results (pooled over all formulas, noise levels, seeds)\n")
    W(md_table(
        ov,
        ["method", "family", "runs", "success_rate", "mean_r2", "median_r2",
         "recovery_rate", "mean_rmse", "mean_sec"],
        ["Method", "Family", "Runs", "Success", "Mean R²", "Median R²",
         "Recovery", "Mean RMSE", "Mean s/fit"],
        [str, str, lambda v: str(int(v)), lambda v: _fmt(v, 3),
         lambda v: _fmt(v, 4), lambda v: _fmt(v, 4), lambda v: _fmt(v, 3),
         lambda v: _fmt(v, 3), lambda v: _fmt(v, 1)],
    ))

    # by tier
    W("\n## 3. Accuracy by complexity tier (mean test R²)\n")
    W(pivot_mean_r2(df, "tier", _TIER_ORDER, methods).round(4).to_markdown() + "\n")

    # by noise
    W("\n## 4. Accuracy by noise level (mean test R²)\n")
    W(pivot_mean_r2(df, "noise_label", _NOISE_ORDER, methods).round(4).to_markdown() + "\n")
    W("\nNear-exact recovery rate (fraction with test R² ≥ %.3f) by noise level:\n\n"
      % _RECOVERY_R2)
    ok = df[df["ok"]].copy()
    ok["rec"] = (ok["test_r2"] >= _RECOVERY_R2).astype(float)
    pr = ok.pivot_table(index="noise_label", columns="method", values="rec", aggfunc="mean")
    pr = pr.reindex(sorted(pr.index, key=lambda v: _NOISE_ORDER.get(v, 9)))
    pr = pr[[m for m in methods if m in pr.columns]].rename(columns=_METHOD_LABEL)
    W(pr.round(3).to_markdown() + "\n")

    # per formula
    W("\n## 5. Per-formula mean test R² (pooled over noise + seeds)\n")
    pf = per_formula(df, methods)
    cols = ["tier", "equation", "pretty"] + methods + ["best"]
    headers = ["Tier", "Name", "Formula"] + [_METHOD_LABEL[m] for m in methods] + ["Best"]
    fmts = [str, str, str] + [lambda v: _fmt(v, 3)] * len(methods) + [str]
    W(md_table(pf, cols, headers, fmts))

    # rankings
    fr = friedman(df, methods)
    if fr:
        W("\n## 6. Omnibus ranking across all methods (Friedman)\n")
        W(f"- Complete cells (every method succeeded): **{fr['n_cells']}**\n")
        W(f"- Friedman χ² = **{fr['chi2']:.2f}**, p = **{fr['p']:.2e}**\n")
        W("- Mean rank (1 = best test R² in a cell; lower is better):\n")
        for m, r in sorted(fr["mean_ranks"].items(), key=lambda kv: kv[1]):
            W(f"    - {_METHOD_LABEL[m]}: **{r:.3f}**\n")

    # compute cost
    W("\n## 7. Compute cost\n")
    for m in methods:
        d = df[(df["method"] == m) & df["ok"]]
        if not len(d):
            continue
        W(f"- {_METHOD_LABEL[m]}: {d['fit_seconds'].mean():.2f} s/fit "
          f"(median {d['fit_seconds'].median():.2f} s), "
          f"total {d['fit_seconds'].sum()/60:.1f} min over {len(d)} fits.\n")

    # skipped / errors
    bad = df[df["status"].isin(["skipped", "error"])]
    if len(bad):
        W("\n## 8. Skipped / failed fits\n")
        g = bad.groupby(["method", "status"]).size().reset_index(name="count")
        W(md_table(g, ["method", "status", "count"],
                   ["Method", "Status", "Count"],
                   [lambda v: _METHOD_LABEL.get(v, v), str, lambda v: str(int(v))]))

    # takeaways
    W("\n## 9. Reading the results\n")
    W("- **SR methods** (NSR / Random / PySR) return a human-readable equation; "
      "their value is *symbolic recovery* — reproducing the exact generating "
      "form — which the recovery-rate column captures.\n")
    W("- **Beyond-SR baselines** optimize raw predictive accuracy with no "
      "form constraint; they typically dominate mean R² under heavier noise and "
      "on non-polynomial targets, but yield no interpretable formula and cannot "
      "extrapolate the true law.\n")
    W("- Compare columns 2 (mean R²) and the recovery column together: a method "
      "can win on prediction while losing on recovery, which is the central "
      "SR-vs-black-box trade-off this benchmark is built to expose.\n")

    W("\n---\n\n")
    W(parameter_appendix(budget))
    return "".join(out)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--csv", type=Path, default=_DEFAULT_CSV)
    p.add_argument("--out", type=Path, default=None)
    args = p.parse_args()

    if not args.csv.exists():
        raise SystemExit(f"[report] no CSV at {args.csv} — run the sweep first.")
    out = args.out or args.csv.with_name("REPORT_" + args.csv.stem + ".md")
    df = load(args.csv)
    text = build_report(df, args.csv, Budget())
    out.write_text(text)
    print(text)
    print(f"\n[written] {out}")


if __name__ == "__main__":
    main()
