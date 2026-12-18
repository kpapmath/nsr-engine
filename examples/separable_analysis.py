"""Pre-registered analysis of the 0.13 separable-discovery benchmark.

    python examples/separable_analysis.py runs_*.jsonl --output summary.json

Reads the JSON lines written by ``examples/separable_arms.py`` and applies
the rules fixed in ``docs/separable_preregistration.md``:

* E is the test maximum absolute relative error of the validation winner
  under a node cap (60 and 100). A missing or invalid prediction is +inf,
  which counts as a loss for that arm.
* Paired differences d = E(arm) - E(base) per (suite, seed). Two-sided
  Wilcoxon signed-rank test, ``zero_method="wilcox"``; pairs where both arms
  failed (d = 0 or nan) are dropped by that rule.
* Primary: arm ``sep`` vs ``base``, compute-matched, suites a, b, c1, c2
  pooled, at caps 60 and 100, Holm-adjusted over the two caps. A cap is
  positive if the adjusted p < 0.05, the median d < 0 and, on suite d at
  the same cap, ``sep`` is not significantly worse (not: p < 0.05 with a
  positive median d).
"""

from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict

import numpy as np
from scipy.stats import wilcoxon

PRIMARY_SUITES = ("a", "b", "c1", "c2")
CAPS = ("60", "100")
COMPARISONS = (("sep", "base"), ("log", "base"), ("sep", "log"), ("sep", "frozen"),
               ("oracle", "sep"), ("frozen", "base"))


def load(paths):
    records = []
    for path in paths:
        with open(path) as handle:
            for line in handle:
                item = json.loads(line)
                if "meta" not in item:
                    records.append(item)
    # One record per (budget, suite, seed): the first one written wins.
    seen, unique = set(), []
    for r in records:
        key = (r["budget"], r["suite"], r["seed"])
        if key not in seen:
            seen.add(key)
            unique.append(r)
    return unique


def error(run, cap, field="test"):
    if run is None:
        return math.inf
    entry = run["caps"].get(cap, {})
    value = (entry.get(field) or {}).get("max_abs_relative")
    return math.inf if value is None or not math.isfinite(value) else float(value)


def paired(records, arm, ref, cap, suites, field="test"):
    pairs = []
    for r in records:
        if r["suite"] not in suites or arm not in r["arms"]:
            continue
        a, b = error(r["arms"][arm], cap, field), error(r["arms"].get(ref), cap, field)
        pairs.append((r["suite"], r["seed"], a, b))
    return pairs


def test(pairs):
    a = np.array([p[2] for p in pairs])
    b = np.array([p[3] for p in pairs])
    with np.errstate(invalid="ignore"):
        d = a - b
    both_failed = ~np.isfinite(a) & ~np.isfinite(b)
    d = np.where(both_failed, 0.0, d)
    wins, losses = int(np.sum(d < 0)), int(np.sum(d > 0))
    out = dict(n=len(pairs), wins=wins, losses=losses, ties=int(np.sum(d == 0)),
               median_delta_pp=float(np.median(d) * 100) if len(d) else None,
               median_arm=float(np.median(a)) if len(a) else None,
               median_ref=float(np.median(b)) if len(b) else None,
               worst_arm=float(np.max(a)) if len(a) else None,
               worst_ref=float(np.max(b)) if len(b) else None, p=None)
    if np.sum(d != 0) >= 1:
        # A failure (+inf) ranks above every finite difference, keeping its sign.
        top = float(np.max(np.abs(d[np.isfinite(d)]), initial=1.0)) * 10
        ranked = np.where(np.isinf(d), np.sign(d) * top, d)
        try:
            out["p"] = float(wilcoxon(ranked, zero_method="wilcox").pvalue)
        except ValueError:
            out["p"] = None
    return out


def holm(pvalues):
    order = sorted(range(len(pvalues)), key=lambda k: pvalues[k])
    adjusted = [None] * len(pvalues)
    running = 0.0
    for rank, k in enumerate(order):
        value = min(1.0, (len(pvalues) - rank) * pvalues[k])
        running = max(running, value)
        adjusted[k] = running
    return adjusted


def analyze(records):
    out = dict(budgets={})
    for budget in sorted({r["budget"] for r in records}):
        rs = [r for r in records if r["budget"] == budget]
        section = dict(datasets=len(rs), suites=sorted({r["suite"] for r in rs}), primary={},
                       comparisons=defaultdict(dict), secondary={})
        # Primary.
        raw = {}
        for cap in CAPS:
            raw[cap] = test(paired(rs, "sep", "base", cap, PRIMARY_SUITES))
            raw[cap]["control_d"] = test(paired(rs, "sep", "base", cap, ("d",)))
        ps = [raw[cap]["p"] if raw[cap]["p"] is not None else 1.0 for cap in CAPS]
        for cap, adj in zip(CAPS, holm(ps)):
            r = raw[cap]
            control = r["control_d"]
            loses_d = (control["p"] is not None and control["p"] < 0.05
                       and control["median_delta_pp"] is not None and control["median_delta_pp"] > 0)
            r.update(p_holm=adj, positive=bool(adj < 0.05 and r["median_delta_pp"] is not None
                                               and r["median_delta_pp"] < 0 and not loses_d),
                     loses_on_controls=bool(loses_d))
            section["primary"][cap] = r
        # Per suite and per comparison.
        for arm, ref in COMPARISONS:
            for cap in CAPS:
                for suite in sorted({r["suite"] for r in rs}):
                    pairs = paired(rs, arm, ref, cap, (suite,))
                    if pairs:
                        section["comparisons"][f"{arm}-{ref}"][f"{suite}/{cap}"] = test(pairs)
                pairs = paired(rs, arm, ref, cap, PRIMARY_SUITES)
                if pairs:
                    section["comparisons"][f"{arm}-{ref}"][f"a-c/{cap}"] = test(pairs)
        # Extrapolation (cap 100), recovery on (a), unnecessary separation on (d).
        section["secondary"]["extrapolation_sep_vs_base"] = {
            suite: test(paired(rs, "sep", "base", "100", (suite,), field="extrapolation"))
            for suite in sorted({r["suite"] for r in rs})}
        recovery = defaultdict(list)
        unnecessary = defaultdict(list)
        seconds, work, rates = defaultdict(list), defaultdict(list), defaultdict(list)
        for r in rs:
            for arm, run in r["arms"].items():
                seconds[arm].append(run["fit_seconds"])
                work[arm].append(run["solver_work"] or 0)
                rates[arm].append((run.get("log_root_rate", 0), run.get("separation_rate", 0)))
                entry = run["caps"]["100"]
                if r["suite"] == "a":
                    clean = (entry.get("test_clean") or {}).get("max_abs_relative")
                    recovery[arm].append(bool(clean is not None and clean <= 1e-6))
                if r["suite"] == "d":
                    sampled = entry.get("sampled") or {}
                    unnecessary[arm].append(bool(sampled.get("separations")))
        section["secondary"]["recovery_rate_a"] = {k: float(np.mean(v)) for k, v in recovery.items()}
        section["secondary"]["unnecessary_separation_d"] = {k: float(np.mean(v))
                                                            for k, v in unnecessary.items()}
        section["secondary"]["median_fit_seconds"] = {k: float(np.median(v)) for k, v in seconds.items()}
        section["secondary"]["median_solver_work"] = {k: float(np.median(v)) for k, v in work.items()}
        section["secondary"]["mean_log_root_rate"] = {k: float(np.mean([a for a, _ in v]))
                                                      for k, v in rates.items()}
        section["secondary"]["mean_separation_rate"] = {k: float(np.mean([b for _, b in v]))
                                                        for k, v in rates.items()}
        section["secondary"]["incomplete"] = {
            arm: sum(1 for r in rs if arm in r["arms"] and not math.isfinite(error(r["arms"][arm], "100")))
            for arm in ("base", "log", "sep", "frozen", "oracle")}
        section["comparisons"] = dict(section["comparisons"])
        out["budgets"][budget] = section
    return out


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("paths", nargs="+")
    parser.add_argument("--output")
    args = parser.parse_args(argv)
    summary = analyze(load(args.paths))
    text = json.dumps(summary, indent=1, default=float)
    if args.output:
        with open(args.output, "w") as handle:
            handle.write(text)
    for budget, section in summary["budgets"].items():
        print(f"== budget {budget}: {section['datasets']} data sets")
        for cap, r in section["primary"].items():
            print(f"  primary cap {cap}: n={r['n']} median d={r['median_delta_pp']} pp "
                  f"wins/losses={r['wins']}/{r['losses']} p={r['p']} p_holm={r['p_holm']} "
                  f"positive={r['positive']} (d-suite median {r['control_d']['median_delta_pp']} pp, "
                  f"p={r['control_d']['p']})")


if __name__ == "__main__":
    main()
