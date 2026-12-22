"""Pre-registered analysis of the 0.13.2 benchmark (large separations).

    python examples/separable_fix2_analysis.py runs_*.jsonl --output summary.json

Reads the JSON lines written by ``examples/separable_fix2_arms.py`` and applies
the rules fixed in ``docs/separable_fix2_preregistration.md``:

* E is the test maximum absolute relative error of the validation winner
  under a node cap (60 and 100). A missing or invalid prediction is +inf,
  which counts as a loss for that arm.
* Paired differences d = E(arm) - E(ref) per (suite, seed). Two-sided
  Wilcoxon signed-rank test, ``zero_method="wilcox"``; a +inf difference
  ranks above every finite one and keeps its sign; pairs where both arms
  failed count as ties (d = 0) and are dropped by that rule.
* Primary 1: ``full`` vs ``child131``, compute-matched, suites a, b, c1, c2,
  g and h pooled, at caps 60 and 100, Holm-adjusted over the two caps. A cap
  is positive if the adjusted p < 0.05 and the median d < 0.
* Suite-d guard: ``full`` vs ``base`` on suite d at the same cap; a loss is
  p < 0.05 with a positive median d.
* Primary 2: recovery on noise-free suite h: the cap-100 validation winner
  has noise-free test E <= 1e-4. "Clearly above" ``child131``: ``full``
  recovers at least 3 more data sets, and the one-sided exact binomial test
  on the discordant pairs has p < 0.05.
* Success needs primary 1 positive at both caps without a suite-d loss at
  either cap, and primary 2 clearly above.
"""

from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict

import numpy as np
from scipy.stats import binomtest, wilcoxon

PRIMARY_SUITES = ("a", "b", "c1", "c2", "g", "h")
CAPS = ("60", "100")
RECOVERY = 1e-4
COMPARISONS = (("full", "child131"), ("full", "base"), ("child131", "base"), ("nodes", "child131"),
               ("credit", "nodes"), ("full", "credit"), ("full", "full_frozen"), ("full_oracle", "full"),
               ("full_frozen", "child131"))
ARMS = ("base", "child131", "nodes", "credit", "full", "full_frozen", "full_oracle")


def load(paths):
    records = []
    for path in paths:
        with open(path) as handle:
            for line in handle:
                item = json.loads(line)
                # Skip metadata lines and records of other runners (no budget).
                if "meta" not in item and "budget" in item:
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
        if r["suite"] not in suites or arm not in r["arms"] or ref not in r["arms"]:
            continue
        a, b = error(r["arms"][arm], cap, field), error(r["arms"][ref], cap, field)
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


def recovered(run):
    if run is None:
        return False
    clean = (run["caps"]["100"].get("test_clean") or {}).get("max_abs_relative")
    return bool(clean is not None and math.isfinite(clean) and clean <= RECOVERY)


def recovery(records, arm="full", ref="child131"):
    rs = [r for r in records if r["suite"] == "h" and r["description"].get("noise", 0) == 0
          and arm in r["arms"] and ref in r["arms"]]
    a = [recovered(r["arms"][arm]) for r in rs]
    b = [recovered(r["arms"][ref]) for r in rs]
    up = sum(1 for x, y in zip(a, b) if x and not y)
    down = sum(1 for x, y in zip(a, b) if y and not x)
    p = binomtest(up, up + down, 0.5, alternative="greater").pvalue if up + down else 1.0
    return dict(n=len(rs), arm=sum(a), ref=sum(b), arm_only=up, ref_only=down, p=float(p),
                clearly_above=bool(sum(a) - sum(b) >= 3 and p < 0.05))


def quantiles(values):
    finite = [v for v in values if v is not None and math.isfinite(v)]
    if not finite:
        return None
    q = np.quantile(finite, [0.1, 0.5, 0.9])
    return dict(n=len(values), p10=float(q[0]), median=float(q[1]), p90=float(q[2]))


def analyze(records):
    out = dict(budgets={})
    for budget in sorted({r["budget"] for r in records}):
        rs = [r for r in records if r["budget"] == budget]
        suites = sorted({r["suite"] for r in rs})
        section = dict(datasets=len(rs), suites=suites, primary={}, comparisons=defaultdict(dict),
                       secondary={})
        raw = {}
        for cap in CAPS:
            raw[cap] = test(paired(rs, "full", "child131", cap, PRIMARY_SUITES))
            raw[cap]["control_d"] = test(paired(rs, "full", "base", cap, ("d",)))
        ps = [raw[cap]["p"] if raw[cap]["p"] is not None else 1.0 for cap in CAPS]
        for cap, adj in zip(CAPS, holm(ps)):
            r = raw[cap]
            control = r["control_d"]
            loses_d = bool(control["p"] is not None and control["p"] < 0.05
                           and control["median_delta_pp"] is not None and control["median_delta_pp"] > 0)
            r.update(p_holm=adj, beats=bool(adj < 0.05 and r["median_delta_pp"] is not None
                                            and r["median_delta_pp"] < 0),
                     loses_on_controls=loses_d)
            r["positive"] = bool(r["beats"] and not loses_d)
            section["primary"][cap] = r
        section["primary"]["recovery_h"] = recovery(rs)
        section["primary"]["success"] = bool(all(section["primary"][c]["positive"] for c in CAPS)
                                             and section["primary"]["recovery_h"]["clearly_above"])
        for arm, ref in COMPARISONS:
            for cap in CAPS:
                for suite in suites:
                    pairs = paired(rs, arm, ref, cap, (suite,))
                    if pairs:
                        section["comparisons"][f"{arm}-{ref}"][f"{suite}/{cap}"] = test(pairs)
                pairs = paired(rs, arm, ref, cap, PRIMARY_SUITES)
                if pairs:
                    section["comparisons"][f"{arm}-{ref}"][f"primary/{cap}"] = test(pairs)
        sec = section["secondary"]
        sec["recovery_h"] = {arm: recovery(rs, arm, "child131") for arm in ARMS if arm != "child131"}
        sec["extrapolation_full_vs_child131"] = {
            suite: test(paired(rs, "full", "child131", "100", (suite,), field="extrapolation"))
            for suite in suites}
        per = defaultdict(lambda: defaultdict(list))
        for r in rs:
            for arm, run in r["arms"].items():
                p = per[arm]
                p["seconds"].append(run["fit_seconds"])
                p["work"].append(run["solver_work"] or 0)
                p["batch_seconds"].append(run.get("seconds_per_batch"))
                if run.get("unique"):
                    p["valid_fraction"].append(run["valid_unique"] / run["unique"])
                    if r["suite"] in PRIMARY_SUITES:
                        p["valid_fraction_planted"].append(run["valid_unique"] / run["unique"])
                sep = run.get("separated") or {}
                if sep.get("unique"):
                    p["separated_valid_fraction"].append(sep["valid"] / sep["unique"])
                    reasons = sep.get("reasons") or {}
                    p["separated_export_rejections"].append(
                        sum(v for k, v in reasons.items() if "serialization" in k) / sep["unique"])
                losses = run.get("child_losses") or {}
                if losses.get("median") is not None:
                    p["child_loss_median"].append(losses["median"])
                    p["child_loss_p90"].append(losses["p90"])
                for name, value in (run.get("head_entropy") or {}).items():
                    p[f"head_entropy_{name}"].append(value)
                p["separation_rate"].append(run.get("separation_rate", 0))
                p["log_root_rate"].append(run.get("log_root_rate", 0))
                if r["suite"] == "d":
                    sampled = run["caps"]["100"].get("sampled") or {}
                    p["separated_winner_d"].append(bool(sampled.get("separations")))
                # 0.13.2 diagnostics.
                nodes = run.get("nodes") or {}
                if nodes.get("separated"):
                    p["node_cap_share_separated"].append(nodes["separated_node_cap"] / nodes["separated"])
                if nodes.get("exported"):
                    p["projected_equals_exported"].append(nodes["equal"] / nodes["exported"])
                    p["projected_abs_diff"].append(nodes["abs_diff"] / nodes["exported"])
                rej = (run.get("rejections") or {}).get("export") or {}
                if run.get("unique"):
                    p["node_cap_share"].append(rej.get("node_cap", 0) / run["unique"])
                p["head_restarts"].append(run.get("head_restarts") or 0)
                cache = run.get("child_cache") or {}
                if cache:
                    p["cache_offers"].append(cache.get("child_cache_offers", 0))
                    p["cache_duplicates"].append(cache.get("child_cache_duplicates", 0))
                    p["cache_wins"].append(cache.get("child_cache_wins", 0))
                credit = run.get("delayed_credit") or {}
                if credit:
                    p["credit_improved"].append(credit.get("improved", 0))
                    p["credit_promoted"].append(credit.get("promoted", 0))
                    p["credit_delta_sum"].append(credit.get("delta_sum", 0.0))
                ctr = run.get("separation_counters") or {}
                if ctr:
                    p["numeric_failures"].append(ctr.get("numeric_failures", 0))
                    p["cp_refine_seconds"].append(ctr.get("cp_refine_seconds", 0.0))
                if r["suite"] in ("g", "h"):
                    counts = (run.get("rank_log") or {}).get("rank_counts") or {}
                    total = sum(counts.values())
                    if total:
                        p["log_share_of_separations"].append(
                            sum(v for k, v in counts.items() if k.startswith("log:")) / total)
                        p["rank3_share_of_separations"].append(
                            sum(v for k, v in counts.items() if ":r3" in k) / total)
        sec["per_arm"] = {arm: {k: (float(np.median([x for x in v if x is not None]))
                                    if any(x is not None for x in v) else None)
                                for k, v in stats.items()} for arm, stats in per.items()}
        sec["child_loss_distribution"] = {arm: quantiles(per[arm]["child_loss_median"]) for arm in per}
        sec["incomplete"] = {arm: sum(1 for r in rs if arm in r["arms"]
                                      and not math.isfinite(error(r["arms"][arm], "100")))
                             for arm in ARMS}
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
        for cap in CAPS:
            r = section["primary"][cap]
            print(f"  primary cap {cap}: n={r['n']} median d={r['median_delta_pp']} pp "
                  f"wins/losses={r['wins']}/{r['losses']} p={r['p']} p_holm={r['p_holm']} "
                  f"positive={r['positive']} (d vs base: median {r['control_d']['median_delta_pp']} pp, "
                  f"p={r['control_d']['p']})")
        print("  recovery h:", section["primary"]["recovery_h"], "success:", section["primary"]["success"])


if __name__ == "__main__":
    main()
