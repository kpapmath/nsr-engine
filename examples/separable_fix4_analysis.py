"""Registered analysis of the 0.13.4 benchmark (docs/separable_fix4_preregistration.md).

    python examples/separable_fix4_analysis.py docs/separable_fix4_runs [--json OUT]
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from separable_fix2_analysis import holm, test  # noqa: E402

RECOVERY = 1e-4
H_SEEDS = tuple(range(4401, 4411))
D_SEEDS = (1201, 1202, 1203)
FAST_ARMS = ("s1", "s12", "s124")
# Holm-corrected together (docs/separable_fix4_preregistration.md).
CONTRASTS = (("s124", "s12", 60), ("s124", "s12", 100), ("s1", "full133", 60), ("s1", "full133", 100),
             ("s12", "full133", 60), ("s12", "full133", 100))
MEMORY_MB = 4096


def load(folder):
    runs = {}
    for path in Path(folder).glob("*.json"):
        r = json.loads(path.read_text())
        runs[(r["suite"], r["seed"], r["arm"])] = r
    return runs


def error(run, cap, field="test"):
    if run is None:
        return math.inf
    value = ((run["caps"].get(str(cap)) or {}).get(field) or {}).get("max_abs_relative")
    return float(value) if value is not None and math.isfinite(value) else math.inf


def recovered(run):
    return error(run, 100, "test_clean") <= RECOVERY


def best(run):
    front = None if run is None else (run.get("caps", {}).get("100") or {}).get("equation")
    return front


def _rounded(run, cap, digits):
    value = ((((run or {}).get("rounded") or {}).get(str(cap)) or {}).get(digits) or {}).get("max_abs_relative")
    return float(value) if value is not None and math.isfinite(value) else math.inf


def refusal(run, reason="serialization_range"):
    return int(((run or {}).get("export_refusals") or {}).get(reason, 0))


def analyze(runs):
    arms = sorted({k[2] for k in runs})
    out = dict(counts={a: sum(1 for k in runs if k[2] == a and k[0] == "h") for a in arms})
    # Primary 1: projected batches in 9 h on one core, per arm (suite h).
    throughput = {}
    for arm in arms:
        values = [runs[k]["projected_batches_9h"] for k in runs
                  if k[0] == "h" and k[2] == arm and runs[k].get("projected_batches_9h")]
        throughput[arm] = dict(n=len(values), median=float(np.median(values)) if values else None,
                               min=float(np.min(values)) if values else None,
                               cpu_seconds_per_batch=float(np.median(
                                   [runs[k]["cpu_seconds_per_batch"] for k in runs
                                    if k[0] == "h" and k[2] == arm and runs[k].get("cpu_seconds_per_batch")]))
                               if values else None)
    out["primary_throughput"] = dict(
        arms=throughput,
        success=all((throughput.get(a) or {}).get("median") is not None and throughput[a]["median"] >= 1000
                    for a in FAST_ARMS),
        stages12_success=all((throughput.get(a) or {}).get("median") is not None
                             and throughput[a]["median"] >= 1000 for a in ("s1", "s12")))
    # Primary 2: test error at caps 60 and 100 (suite h).
    medians = {arm: {cap: float(np.median([error(runs.get(("h", s, arm)), cap) for s in H_SEEDS]))
                     for cap in (60, 100)} for arm in arms}
    tests = []
    for arm, ref, cap in CONTRASTS:
        pairs = [(s, cap, error(runs.get(("h", s, arm)), cap), error(runs.get(("h", s, ref)), cap))
                 for s in H_SEEDS]
        tests.append(dict(arm=arm, ref=ref, cap=cap, **test(pairs)))
    adjusted = holm([t["p"] if t["p"] is not None else 1.0 for t in tests])
    for t, p in zip(tests, adjusted):
        t["p_holm"] = p
    by = {(t["arm"], t["ref"], t["cap"]): t for t in tests}

    def worse(t):        # a significant loss: Holm p < 0.05 and a positive median difference
        return t["p_holm"] < 0.05 and (t["median_delta_pp"] or 0) > 0

    def better(t):
        return t["p_holm"] < 0.05 and (t["median_delta_pp"] or 0) < 0

    out["primary_error"] = dict(
        medians=medians, tests=tests,
        stages12_no_loss=not any(worse(by[(a, "full133", c)]) for a in ("s1", "s12") for c in (60, 100)),
        stage4_success=bool(better(by[("s124", "s12", 60)]) and not worse(by[("s124", "s12", 100)])))
    # Primary 3: recovery (suite h, cap-100 winner, clean test labels).
    out["primary_recovery"] = {arm: sum(recovered(runs.get(("h", s, arm))) for s in H_SEEDS) for arm in arms}
    # Secondary.
    sec = {}
    s1 = [refusal(runs.get(("h", s, "s1"))) for s in H_SEEDS]
    s12 = [refusal(runs.get(("h", s, "s12"))) for s in H_SEEDS]
    drops = [1 - b / a for a, b in zip(s1, s12) if a > 0]
    refused_share = []
    for s in H_SEEDS:
        r = runs.get(("h", s, "s12"))
        if r and r.get("refused") and r.get("timers"):
            refused_share.append(sum((r["refused"].get("seconds") or {}).values()) / r["timers"]["wall"])
    same_best = [best(runs.get(("h", s, "s12"))) == best(runs.get(("h", s, "s1")))
                 for s in H_SEEDS if runs.get(("h", s, "s12")) and runs.get(("h", s, "s1"))]
    sec["stage2"] = dict(
        serialization_range_s1=s1, serialization_range_s12=s12,
        median_drop=float(np.median(drops)) if drops else None,
        drop_ok=bool(drops) and float(np.median(drops)) >= 0.9,
        refused_time_share=refused_share,
        refused_time_ok=bool(refused_share) and max(refused_share) < 0.05,
        same_best_front_point=f"{sum(same_best)}/{len(same_best)}")
    sec["invalid_starts_per_unique"] = {
        arm: [((runs.get(("h", s, arm)) or {}).get("refused") or {}).get("invalid_starts_per_unique")
              for s in H_SEEDS] for arm in arms}
    sec["front_by_size"] = {
        arm: [((runs.get(("h", s, arm)) or {}).get("front_by_size") or {}).get("levels") for s in H_SEEDS]
        for arm in arms if arm.startswith("s124")}
    sec["best_at_0.6"] = {
        arm: float(np.median([min([lv["best_error"] for lv in ((runs.get(("h", s, arm)) or {})
                                                              .get("front_by_size") or {}).get("levels", [])
                                   if lv["fraction"] == 0.6 and lv["best_error"] is not None] or [math.inf])
                              for s in H_SEEDS])) for arm in arms}
    for arm, ref in (("s124", "s124_frozen"), ("s124_oracle", "s124")):
        sec[f"{arm}_vs_{ref}"] = [dict(cap=cap, **test([(s, cap, error(runs.get(("h", s, arm)), cap),
                                                          error(runs.get(("h", s, ref)), cap))
                                                         for s in H_SEEDS])) for cap in (60, 100)]
    peaks = [r.get("peak_rss_mb") for r in runs.values() if r.get("peak_rss_mb") is not None]
    sec["peak_rss_mb"] = dict(max=max(peaks) if peaks else None, under_4gb=bool(peaks) and max(peaks) < MEMORY_MB)
    sec["controls_d"] = {arm: {cap: [error(runs.get(("d", s, arm)), cap) for s in D_SEEDS] for cap in (60, 100)}
                         for arm in ("full133", "s12", "s124")}
    # No regression on the controls: at both caps, s12 and s124 lose (higher
    # test error) on no more control sets than they win, against full133.
    verdict = {}
    for arm in ("s12", "s124"):
        for cap in (60, 100):
            pairs = [(error(runs.get(("d", s, arm)), cap), error(runs.get(("d", s, "full133")), cap))
                     for s in D_SEEDS]
            wins = sum(a < b for a, b in pairs)
            losses = sum(a > b for a, b in pairs)
            verdict[f"{arm}@{cap}"] = dict(wins=wins, losses=losses, ok=losses <= wins)
    sec["controls_no_regression"] = dict(by=verdict, ok=all(v["ok"] for v in verdict.values()))
    # Rounding (all arms): median test error of the selections with constants
    # rounded to 3 and 4 significant digits.
    sec["rounded_test_error"] = {
        arm: {cap: {d: float(np.median([_rounded(runs.get(("h", s, arm)), cap, d) for s in H_SEEDS]))
                    for d in ("3", "4")} for cap in (60, 100)} for arm in arms}
    # Arm 4b: the leave-edge-out score of the best front point (ParetoFront.best).
    sec["edge_best_point"] = {cap: [((runs.get(("h", s, "s124_edge")) or {}).get("edge") or {}).get(str(cap))
                                    for s in H_SEEDS] for cap in (60, 100)}
    sec["failures"] = {f"{k[0]}-{k[1]}-{k[2]}": r.get("failure") for k, r in runs.items() if r.get("failure")}
    out["secondary"] = sec
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("folder")
    parser.add_argument("--json")
    args = parser.parse_args()
    result = analyze(load(args.folder))
    text = json.dumps(result, indent=1, default=str)
    if args.json:
        Path(args.json).write_text(text)
    print(text)


if __name__ == "__main__":
    main()
