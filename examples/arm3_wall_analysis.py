"""Pre-registered analysis for docs/arm3_wall_preregistration.md.

Usage: python examples/arm3_wall_analysis.py RESULT.json [RESULT.json ...]
"""

import json
import math
import sys

import numpy as np

from arm3_analysis import describe


def pairs(reports, split):
    out = {}
    for report in reports:
        for name, entry in report["datasets"].items():
            comparison = entry["comparisons"].get(f"{split}/wall")
            if comparison is None:
                continue
            for run in comparison["runs"]:
                def error(arm):
                    test = run["arms"][arm]["test"]
                    return math.inf if not test else test["max_abs_relative"]
                base, arm3 = run["arms"]["baseline"], run["arms"]["domain"]
                out.setdefault(name, []).append(
                    dict(seed=run["seed"], baseline=error("baseline"), arm3=error("domain"),
                         work=(base["solver_work"], arm3["solver_work"]),
                         seconds=(base["wall_seconds"], arm3["wall_seconds"]),
                         fit_ratio=arm3["fit_seconds"] / base["fit_seconds"]))
    return out


def main(paths):
    reports = [json.loads(open(p).read()) for p in paths]
    result = {}
    for split in ("random", "stress"):
        by_dataset = pairs(reports, split)
        if not by_dataset:
            continue
        block = {}
        for name, rows in sorted(by_dataset.items()) + [
                ("pooled", [r for rows in by_dataset.values() for r in rows])]:
            block[name] = describe(rows)
            ratios = np.array([r["fit_ratio"] for r in rows])
            block[name]["fit_time_ratio"] = dict(median=float(np.median(ratios)),
                                                 max=float(ratios.max()))
        result[split] = block
    primary = result.get("random", {}).get("pooled")
    if primary:
        result["matching_ok"] = primary["fit_time_ratio"]["median"] <= 1.10
        result["primary_endpoint_met"] = bool(primary["wilcoxon_p"] < 0.05
                                              and primary["median_delta_pp"] < 0)
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main(sys.argv[1:])
