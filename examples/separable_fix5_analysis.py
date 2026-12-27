"""Registered analysis of the 0.13.5 benchmark (docs/separable_fix5_preregistration.md).

    python examples/separable_fix5_analysis.py docs/separable_fix5_runs [--json OUT]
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
H_SEEDS = tuple(range(5501, 5511))
C_SEEDS = tuple(range(5521, 5531))
P_SEEDS = (5541, 5542, 5543)
D_SEEDS = (1201, 1202, 1203)
HOURS = 8.5
TARGET_BATCHES = 1000
# Holm-corrected together (docs/separable_fix5_preregistration.md).
CONTRASTS = (("r1", "s12", 60), ("r1", "s12", 100), ("r123", "s12", 60), ("r123", "s12", 100),
             ("r1234", "r123", 60), ("r1234", "r123", 100))
COLLAPSE_WINDOW = 10
COLLAPSE_RATE = 0.02
ROUND_SHARE = 0.25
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


def projected(run):
    """Batches in 8.5 h on one core at the run's mean CPU seconds per batch."""
    if run is None or not run.get("cpu_seconds_per_batch"):
        return None
    return HOURS * 3600 / float(run["cpu_seconds_per_batch"])


def first_trigger(rates, window=COLLAPSE_WINDOW, rate=COLLAPSE_RATE):
    """1-based batch at which the mean rate of the last ``window`` batches first falls below ``rate``."""
    for b in range(window, len(rates) + 1):
        if float(np.mean(rates[b - window:b])) < rate:
            return b
    return None


def lost_share(run):
    """Batches after the first collapse trigger with no new structure, over all batches."""
    if run is None or run.get("failure"):
        return None
    rates = [r if r is not None else 0.0 for r in run.get("new_structure_rates") or []]
    if not rates:
        return None
    t = first_trigger(rates)
    if t is None:
        return 0.0
    return sum(1 for r in rates[t:] if r == 0) / len(rates)


def _median(values):
    values = [v for v in values if v is not None]
    return float(np.median(values)) if values else None


def analyze(runs):
    arms = sorted({k[2] for k in runs})
    out = dict(counts={f"{s}:{a}": sum(1 for k in runs if k[0] == s and k[2] == a)
                       for s in ("h", "c", "p", "d") for a in arms
                       if any(k[0] == s and k[2] == a for k in runs)},
               failures=[f"{k[0]}-{k[1]}-{k[2]}: {r['failure']}" for k, r in sorted(runs.items())
                         if r.get("failure")])

    # Primary 1: throughput (projected batches in 8.5 h on one core).
    tp = {}
    for suite, seeds, suite_arms in (("p", P_SEEDS, ("s12", "r123")),
                                     ("h", H_SEEDS, ("s12", "r1", "r123", "r1234"))):
        for arm in suite_arms:
            values = [projected(runs.get((suite, s, arm))) for s in seeds]
            tp[f"{suite}:{arm}"] = dict(n=sum(v is not None for v in values), median=_median(values),
                                        values=values, cpu_seconds_per_batch=_median(
                                            [(runs.get((suite, s, arm)) or {}).get("cpu_seconds_per_batch")
                                             for s in seeds]))

    def at_least(key):
        return tp[key]["median"] is not None and tp[key]["median"] >= TARGET_BATCHES

    out["primary_throughput"] = dict(arms=tp, target=TARGET_BATCHES, hours=HOURS,
                                     success=at_least("p:r123") and at_least("h:r123") and at_least("h:r1234"))

    # Primary 2: budget lost to collapse (suite c).
    lost = {arm: [lost_share(runs.get(("c", s, arm))) for s in C_SEEDS] for arm in ("s12", "r1")}
    m_s12, m_r1 = _median(lost["s12"]), _median(lost["r1"])
    recovered_half = bool(m_s12 is not None and m_s12 > 0 and m_r1 is not None and m_r1 <= 0.5 * m_s12)
    out["primary_collapse"] = dict(lost_share=lost, median=dict(s12=m_s12, r1=m_r1),
                                   triggers_s12=[first_trigger((runs.get(("c", s, "s12")) or {})
                                                               .get("new_structure_rates") or [])
                                                 for s in C_SEEDS],
                                   recovers_half=recovered_half)

    # Primary 3: test error at caps 60 and 100 (suite h).
    medians = {arm: {cap: float(np.median([error(runs.get(("h", s, arm)), cap) for s in H_SEEDS]))
                     for cap in (60, 100)} for arm in arms if any(k[0] == "h" and k[2] == arm for k in runs)}
    tests = []
    for arm, ref, cap in CONTRASTS:
        pairs = [(s, cap, error(runs.get(("h", s, arm)), cap), error(runs.get(("h", s, ref)), cap))
                 for s in H_SEEDS]
        tests.append(dict(arm=arm, ref=ref, cap=cap, **test(pairs)))
    adjusted = holm([t["p"] if t["p"] is not None else 1.0 for t in tests])
    for t, p in zip(tests, adjusted):
        t["p_holm"] = p
    by = {(t["arm"], t["ref"], t["cap"]): t for t in tests}

    def worse(t):
        return t["p_holm"] < 0.05 and (t["median_delta_pp"] or 0) > 0

    def better(t):
        return t["p_holm"] < 0.05 and (t["median_delta_pp"] or 0) < 0

    out["primary_error"] = dict(medians=medians, tests=tests)
    # Primary 4: recovery.
    out["primary_recovery"] = {arm: sum(recovered(runs.get(("h", s, arm))) for s in H_SEEDS)
                               for arm in medians}

    # Controls (suite d): wins and losses against s12 per arm and cap.
    controls = {}
    for arm in ("r123", "r1234"):
        for cap in (60, 100):
            w = l = 0
            for s in D_SEEDS:
                a, b = error(runs.get(("d", s, arm)), cap), error(runs.get(("d", s, "s12")), cap)
                if math.isfinite(a) or math.isfinite(b):
                    w += a < b
                    l += a > b
            controls[f"{arm}:{cap}"] = dict(wins=w, losses=l)
    out["controls"] = controls

    out["success"] = dict(
        stage1=bool(recovered_half and not any(worse(by[("r1", "s12", c)]) for c in (60, 100))),
        stages23_throughput=out["primary_throughput"]["success"],
        stage4=bool(better(by[("r1234", "r123", 60)]) and not worse(by[("r1234", "r123", 100)])),
        controls=all(v["losses"] <= v["wins"] for v in controls.values()))

    # Secondary.
    sec = {}
    sec["collapse_restarts"] = {
        f"{suite}:{arm}": [[dict(batch=e["batch"], rate_before=e["rate_before"], rate_after=e["rate_after"])
                            for e in ((runs.get((suite, s, arm)) or {}).get("collapse_restarts") or [])]
                           for s in seeds]
        for suite, seeds, arm in (("c", C_SEEDS, "r1"), ("h", H_SEEDS, "r1"), ("h", H_SEEDS, "r123"))}
    sec["timers"] = {}
    for suite, seeds, suite_arms in (("p", P_SEEDS, ("s12", "r123")), ("h", H_SEEDS, ("s12", "r123"))):
        for arm in suite_arms:
            rows = {}
            for s in seeds:
                t = (runs.get((suite, s, arm)) or {}).get("timers") or {}
                wall = t.get("wall")
                for k, v in t.items():
                    if k != "wall" and wall:
                        rows.setdefault(k, []).append(v / wall)
            sec["timers"][f"{suite}:{arm}"] = {k: round(float(np.median(v)), 4)
                                               for k, v in sorted(rows.items(), key=lambda kv: -np.median(kv[1]))}
    sec["invalid_starts_per_unique"] = {
        f"{suite}:{arm}": _median([((runs.get((suite, s, arm)) or {}).get("refused") or {})
                                   .get("invalid_starts_per_unique") for s in seeds])
        for suite, seeds, suite_arms in (("p", P_SEEDS, ("s12", "r123")), ("h", H_SEEDS, ("s12", "r123")))
        for arm in suite_arms}
    sec["polish_seconds"] = {
        f"h:{arm}": _median([((runs.get(("h", s, arm)) or {}).get("polish") or {}).get("seconds") for s in H_SEEDS])
        for arm in medians}
    sec["best_at"] = {}
    for arm in medians:
        for f in ("0.5", "0.6"):
            values = [(((runs.get(("h", s, arm)) or {}).get("front_by_size") or {}).get("best_at") or {}).get(f)
                      for s in H_SEEDS]
            sec["best_at"][f"{arm}:{f}"] = _median([v if v is not None else math.inf for v in values])
    # Arm 7: held-out edge error of the edge-aware choice against arm 3's selection.
    edge = []
    for cap in (60, 100):
        pairs, changed = [], 0
        for s in H_SEEDS:
            r7, r3 = runs.get(("h", s, "r123_edge")), runs.get(("h", s, "r123"))
            c7 = ((r7 or {}).get("chosen_edge") or {}).get(str(cap)) or {}
            e7 = (c7.get("edge_holdout") or {}).get("score")
            e3 = (((r3 or {}).get("edge_holdout") or {}).get(str(cap)) or {}).get("score")
            changed += bool(c7.get("changed"))
            pairs.append((s, cap, e7 if e7 is not None else math.inf, e3 if e3 is not None else math.inf))
        edge.append(dict(cap=cap, changed=changed, **test(pairs)))
    sec["edge_choice_vs_r123"] = edge
    # Rounding (arm 6) and the Stage 6 rule.
    flagged = points = 0
    for s in H_SEEDS:
        rnd = (((runs.get(("h", s, "r123_round3")) or {}).get("front_checks") or {}).get("rounding")) or {}
        flagged += rnd.get("flagged", 0)
        points += rnd.get("points", 0)
    share = flagged / points if points else None
    sec["rounding"] = dict(
        round3_flagged=flagged, round3_points=points, flagged_share=share,
        rule_fires=bool(share is not None and share > ROUND_SHARE),
        plain_test_error={f"{arm}:{cap}:{d}": _median(
            [((((runs.get(("h", s, arm)) or {}).get("rounded") or {}).get(str(cap)) or {}).get(d) or {})
             .get("max_abs_relative") for s in H_SEEDS])
            for arm in ("s12", "r123") for cap in (60, 100) for d in ("3", "4")},
        round3_test_error={cap: _median([error(runs.get(("h", s, "r123_round3")), cap) for s in H_SEEDS])
                           for cap in (60, 100)})
    if any(k[2] == "r123_seq3" for k in runs):
        flagged = points = 0
        for s in H_SEEDS:
            rnd = (((runs.get(("h", s, "r123_seq3")) or {}).get("front_checks") or {}).get("rounding")) or {}
            flagged += rnd.get("flagged", 0)
            points += rnd.get("points", 0)
        sec["rounding"]["seq3"] = dict(flagged=flagged, points=points,
                                       flagged_share=flagged / points if points else None,
                                       test_error={cap: _median([error(runs.get(("h", s, "r123_seq3")), cap)
                                                                 for s in H_SEEDS]) for cap in (60, 100)})
    sec["trained_vs_frozen"] = [dict(cap=cap, **test([(s, cap, error(runs.get(("h", s, "r1234")), cap),
                                                       error(runs.get(("h", s, "r1234_frozen")), cap))
                                                      for s in H_SEEDS])) for cap in (60, 100)]
    rss = [r.get("peak_rss_mb") for r in runs.values() if r.get("peak_rss_mb")]
    sec["peak_rss_mb"] = dict(max=max(rss) if rss else None, under_limit=bool(rss) and max(rss) < MEMORY_MB)
    sec["controls_errors"] = {f"{arm}:{s}": [error(runs.get(("d", s, arm)), c) for c in (60, 100)]
                              for arm in ("s12", "r123", "r1234") for s in D_SEEDS}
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
