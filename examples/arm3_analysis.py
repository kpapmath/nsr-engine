"""Pre-registered analysis for docs/arm3_preregistration.md.

Usage: python examples/arm3_analysis.py RESULT.json [RESULT.json ...]
"""

import json
import math
import sys

import numpy as np
from scipy import stats


def pairs(reports, split):
    out = {}
    for report in reports:
        for name, entry in report["datasets"].items():
            comparison = entry["comparisons"].get(f"{split}/compute")
            if comparison is None:
                continue
            for run in comparison["runs"]:
                def error(arm):
                    test = run["arms"][arm]["test"]
                    return math.inf if not test else test["max_abs_relative"]
                out.setdefault(name, []).append(
                    dict(seed=run["seed"], baseline=error("baseline"), arm3=error("domain"),
                         work=(run["arms"]["baseline"]["solver_work"],
                               run["arms"]["domain"]["solver_work"]),
                         seconds=(run["arms"]["baseline"]["wall_seconds"],
                                  run["arms"]["domain"]["wall_seconds"])))
    return out


def describe(rows):
    b = np.array([r["baseline"] for r in rows])
    a = np.array([r["arm3"] for r in rows])
    with np.errstate(invalid="ignore"):
        d = np.where(np.isinf(a) & np.isinf(b), 0.0, a - b)
    finite = d[np.isfinite(d)]
    # Infinite differences take the extreme rank on their side.
    ranked = np.where(np.isposinf(d), 1e9, np.where(np.isneginf(d), -1e9, d))
    nonzero = ranked[ranked != 0]
    wilcoxon = (stats.wilcoxon(nonzero, zero_method="wilcox").pvalue
                if len(nonzero) else float("nan"))
    wins, losses = int((ranked < 0).sum()), int((ranked > 0).sum())
    sign = stats.binomtest(wins, wins + losses).pvalue if wins + losses else float("nan")
    work = np.array([r["work"] for r in rows], float)
    seconds = np.array([r["seconds"] for r in rows], float)
    return dict(
        n=len(rows), median_delta_pp=100 * float(np.median(ranked)),
        mean_delta_pp=100 * float(finite.mean()) if len(finite) else None,
        wins=wins, losses=losses, ties=int((ranked == 0).sum()),
        wilcoxon_p=float(wilcoxon), sign_p=float(sign),
        median_baseline_pct=100 * float(np.median(b)), median_arm3_pct=100 * float(np.median(a)),
        worst_baseline_pct=100 * float(np.max(b)), worst_arm3_pct=100 * float(np.max(a)),
        failures=dict(baseline=int(np.isinf(b).sum()), arm3=int(np.isinf(a).sum())),
        median_work=dict(baseline=float(np.median(work[:, 0])), arm3=float(np.median(work[:, 1]))),
        median_seconds=dict(baseline=float(np.median(seconds[:, 0])),
                            arm3=float(np.median(seconds[:, 1]))),
    )


def main(paths):
    reports = [json.loads(open(p).read()) for p in paths]
    result = {}
    for split in ("random", "stress"):
        by_dataset = pairs(reports, split)
        if not by_dataset:
            continue
        block = {name: describe(rows) for name, rows in sorted(by_dataset.items())}
        block["pooled"] = describe([r for rows in by_dataset.values() for r in rows])
        result[split] = block
    primary = result.get("random", {}).get("pooled")
    if primary:
        primary_met = primary["wilcoxon_p"] < 0.05 and primary["median_delta_pp"] < 0
        result["primary_endpoint_met"] = bool(primary_met)
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main(sys.argv[1:])
