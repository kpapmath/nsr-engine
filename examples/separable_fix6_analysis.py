"""0.13.6 registered analysis (docs/separable_fix6_preregistration.md).

    python examples/separable_fix6_analysis.py docs/separable_fix6_runs [--out FILE.json]

Reads every ``<suite>-<seed>-<arm>.json`` run, makes the validation
selections at caps 50, 60 and 100 from the saved front points (arm 9 from
the union of its two runs), and writes the primary endpoints, the success
criteria and the secondary tables.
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
HOURS = 8.5
H_SEEDS = tuple(range(6101, 6111))
T_SEEDS = tuple(range(6121, 6131))
D_SEEDS = (6141, 6142, 6143)
P_SEEDS = (6161, 6162, 6163)
R_SEEDS = (6101, 6102, 6103)
CAPS = (50, 60, 100)
H_CONTRASTS = tuple((a, b, c) for a, b in (("a3", "a1"), ("a4", "a3"), ("a5", "a4"), ("a5", "a1"))
                    for c in CAPS)
T_CONTRASTS = tuple((a, b, c) for a, b in (("a7", "a5"), ("a8", "a5"), ("a7", "a9"), ("a8", "a9"))
                    for c in (60, 100))
HISTORY_KEYS = ("unique", "valid_fraction", "new_structure_rate", "best_score")
MEMORY_MB = 4096


def suite_of(seed):
    if seed in H_SEEDS:
        return "h60" if seed <= 6105 else "h100"
    return {**{s: "t" for s in T_SEEDS}, **{s: "d" for s in D_SEEDS}, **{s: "p" for s in P_SEEDS}}[seed]


def load(folder):
    runs = {}
    for path in Path(folder).glob("*.json"):
        r = json.loads(path.read_text())
        runs[(r["seed"], r["arm"])] = r
    return runs


def _val(point, printed=False):
    rec = point.get("printed") if printed else point
    if rec is None:
        return None
    v = rec.get("validation")
    return None if v is None else v["max_abs_relative"]


def select(points, cap, printed=False):
    """``separable_arms.select`` on saved points: validation E, then size, then mean error."""
    best = None
    for p in points:
        rec = p.get("printed") if printed else p
        if rec is None:
            continue
        nodes = rec.get("nodes") if printed else p["nodes"]
        if nodes is None or nodes > cap or rec.get("validation") is None:
            continue
        v = rec["validation"]
        key = (v["max_abs_relative"], nodes, v["mean_abs_relative"], rec["equation"])
        if best is None or key < best[0]:
            best = (key, rec)
    return None if best is None else best[1]


def points_of(runs, seed, arm):
    if arm == "a9":
        a, b = runs.get((seed, "a9_60")), runs.get((seed, "a9_100"))
        if a is None or b is None:
            return None
        return (a.get("points") or []) + (b.get("points") or [])
    run = runs.get((seed, arm))
    return None if run is None else run.get("points") or []


def error(runs, seed, arm, cap, field="test", printed=False):
    points = points_of(runs, seed, arm)
    if points is None:
        return math.inf
    rec = select(points, cap, printed)
    value = None if rec is None else (rec.get(field) or {}).get("max_abs_relative")
    return float(value) if value is not None and math.isfinite(value) else math.inf


def contrasts(runs, seeds, spec):
    raw = []
    for a, b, cap in spec:
        pairs = [(s, cap, error(runs, s, a, cap), error(runs, s, b, cap)) for s in seeds]
        raw.append(dict(arm=a, ref=b, cap=cap, **test(pairs)))
    ps = [r["p"] if r["p"] is not None else 1.0 for r in raw]
    for r, adj in zip(raw, holm(ps)):
        r["holm_p"] = adj
        r["verdict"] = ("loss" if adj < 0.05 and r["median_delta_pp"] > 0 else
                        "gain" if adj < 0.05 and r["median_delta_pp"] < 0 else "none")
    return raw


def identical(a, b):
    if a is None or b is None:
        return None
    same_digests = a.get("digests") == b.get("digests") and bool(a.get("digests"))
    ha = [{k: h.get(k) for k in HISTORY_KEYS} for h in a.get("history") or []]
    hb = [{k: h.get(k) for k in HISTORY_KEYS} for h in b.get("history") or []]
    first = next((i for i, (x, y) in enumerate(zip(a.get("digests") or [], b.get("digests") or []))
                  if x != y), None)
    return dict(identical=bool(same_digests and ha == hb), digests=same_digests, history=ha == hb,
                first_difference=first)


def median(values):
    values = [v for v in values if v is not None]
    return float(np.median(values)) if values else None


def refusals_per_unique(run):
    if run is None or not run.get("unique"):
        return None
    n = (run.get("export_refusals") or {}).get("serialization_range", 0)
    refused = run.get("refused") or {}
    for stage in ("prefit", "export", "promotion"):
        n += (refused.get("by_stage", {}).get(stage) or {}).get("serialization_range", 0)
    return n / run["unique"]


def refusals_by_source(run):
    """``serialization_range`` refusals per unique structure from node counts and from exports."""
    if run is None or not run.get("unique"):
        return None
    src = run.get("export_refusals_by_source") or {}
    return dict(nodes=src.get("nodes:serialization_range", 0) / run["unique"],
                export=src.get("export:serialization_range", 0) / run["unique"])


def node_shares(runs, seeds, arm):
    structures = equal = below = 0
    for s in seeds:
        nodes = (runs.get((s, arm)) or {}).get("nodes") or {}
        exported = nodes.get("exported", 0)
        structures += exported
        equal += nodes.get("equal", 0)
        diff = nodes.get("diff") or {}
        below += sum(v for k, v in diff.items() if int(k) <= -10)
    return dict(structures=structures, equal=equal / structures if structures else None,
                exported_10_below=below / structures if structures else None)


def recovered(runs, seed, arm):
    cap = 60 if suite_of(seed) == "h60" else 100
    return error(runs, seed, arm, cap, "test_clean") <= RECOVERY


def timer_shares(runs, seeds, arm):
    rows = {}
    for s in seeds:
        t = (runs.get((s, arm)) or {}).get("timers") or {}
        wall = t.get("wall")
        if not wall:
            continue
        for k, v in t.items():
            if k != "wall":
                rows.setdefault(k, []).append(v / wall)
    return {k: round(float(np.median(v)), 4) for k, v in sorted(rows.items(), key=lambda kv: -np.median(kv[1]))}


def polish_gain(run, cap):
    """Log of the best training error at <= cap before the final polish over after it."""
    gains = ((run or {}).get("polish") or {}).get("gains") or {}
    return (gains.get(str(cap)) or {}).get("log_gain")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("folder")
    parser.add_argument("--out")
    args = parser.parse_args()
    runs = load(args.folder)
    out = dict(runs=len(runs))
    # 1. Throughput.
    out["primary_throughput"] = {
        suite: {arm: median([(runs.get((s, arm)) or {}).get("projected_batches_85h") for s in seeds])
                for arm in ("a1", "a2")}
        for suite, seeds in (("h", H_SEEDS), ("p", P_SEEDS))}
    # 2. Identity.
    ident = {s: identical(runs.get((s, "a2")), runs.get((s, "a1"))) for s in H_SEEDS}
    control = {s: identical(runs.get((s, "a1r")), runs.get((s, "a1"))) for s in R_SEEDS}
    out["primary_identity"] = dict(a2_vs_a1=ident, a1r_vs_a1=control,
                                   a2_identical=sum(bool(v and v["identical"]) for v in ident.values()),
                                   a1r_identical=sum(bool(v and v["identical"]) for v in control.values()))
    # 3. Node projection.
    out["primary_nodes"] = {arm: node_shares(runs, H_SEEDS, arm) for arm in ("a1", "a2", "a3", "a4", "a5")}
    # 4. Test error, suite h.
    out["primary_test_h"] = contrasts(runs, H_SEEDS, H_CONTRASTS)
    out["median_test_h"] = {arm: {str(c): median([error(runs, s, arm, c) for s in H_SEEDS]) for c in CAPS}
                            for arm in ("a1", "a2", "a3", "a4", "a5")}
    # 5. Printed models.
    printed = {}
    for s in H_SEEDS:
        full = error(runs, s, "a5", 100)
        pr = error(runs, s, "a5", 100, printed=True)
        printed[s] = dict(full=full, printed=pr, within_5pct=bool(math.isfinite(pr) and pr <= 1.05 * full))
    out["primary_printed"] = dict(per_seed=printed,
                                  share_within_5pct=sum(v["within_5pct"] for v in printed.values()) / len(H_SEEDS))
    # 6. Size caps, suite t.
    out["primary_test_t"] = contrasts(runs, T_SEEDS, T_CONTRASTS)
    out["median_test_t"] = {arm: {str(c): median([error(runs, s, arm, c) for s in T_SEEDS]) for c in (60, 100)}
                            for arm in ("a5", "a7", "a8", "a9")}
    # Controls.
    controls = {}
    for arm in ("a3", "a5"):
        for c in CAPS:
            d = [error(runs, s, arm, c) - error(runs, s, "a1", c)
                 if math.isfinite(error(runs, s, arm, c)) or math.isfinite(error(runs, s, "a1", c)) else 0.0
                 for s in D_SEEDS]
            controls[f"{arm}-{c}"] = dict(higher=sum(x > 0 for x in d), lower=sum(x < 0 for x in d))
    out["controls"] = controls
    # Success criteria.
    by_h = {(r["arm"], r["ref"], r["cap"]): r for r in out["primary_test_h"]}
    by_t = {(r["arm"], r["ref"], r["cap"]): r for r in out["primary_test_t"]}
    thr = out["primary_throughput"]
    same_seeds = [s for s in R_SEEDS if control[s] and control[s]["identical"]]
    refusal = {arm: median([refusals_per_unique(runs.get((s, arm))) for s in H_SEEDS]) for arm in ("a1", "a3", "a4")}
    nodes3 = out["primary_nodes"]["a3"]
    m = out["median_test_t"]
    stage5 = any(by_t[(a, "a5", 60)]["verdict"] == "gain" and by_t[(a, "a9", 60)]["verdict"] == "gain"
                 and m[a]["100"] is not None and m["a5"]["100"] is not None
                 and m[a]["100"] <= 1.05 * m["a5"]["100"] for a in ("a7", "a8"))
    only9 = (not stage5 and m["a9"]["60"] is not None and m["a5"]["60"] is not None
             and m["a9"]["60"] < m["a5"]["60"])
    out["success"] = dict(
        stage1=bool((thr["h"]["a2"] or 0) >= 1000 and (thr["p"]["a2"] or 0) >= 600
                    and all(ident[s] and ident[s]["identical"] for s in same_seeds)),
        stage2=bool(nodes3["equal"] is not None and nodes3["equal"] >= 0.8 and nodes3["exported_10_below"] < 0.05
                    and by_h[("a3", "a1", 100)]["verdict"] != "loss"),
        stage3=bool(refusal["a3"] is not None and refusal["a4"] is not None
                    and refusal["a4"] <= 0.5 * refusal["a3"]),
        stage4=by_h[("a5", "a4", 100)]["verdict"] == "gain",
        stage6=out["primary_printed"]["share_within_5pct"] >= 0.9,
        stage5=stage5, recommend_two_runs=bool(only9),
        controls=all(v["higher"] <= v["lower"] for v in controls.values()),
    )
    # Secondary.
    out["secondary"] = dict(
        timers={suite: {arm: timer_shares(runs, seeds, arm) for arm in ("a1", "a2")}
                for suite, seeds in (("h", H_SEEDS), ("p", P_SEEDS))},
        child_lp={arm: median([((runs.get((s, arm)) or {}).get("child_lp") or {}).get("child_lp_calls", 0)
                               / max(1, ((runs.get((s, arm)) or {}).get("child_lp") or {}).get("child_lp_fits", 0))
                               for s in H_SEEDS]) for arm in ("a1", "a2")},
        child_seconds_per_lp={arm: median([((runs.get((s, arm)) or {}).get("child_lp") or {}).get("child_lp_seconds", 0)
                                           / max(1, ((runs.get((s, arm)) or {}).get("child_lp") or {})
                                                 .get("child_lp_calls", 0)) for s in H_SEEDS]) for arm in ("a1", "a2")},
        refusals_per_unique=refusal,
        refusals_by_source={arm: [refusals_by_source(runs.get((s, arm))) for s in H_SEEDS]
                            for arm in ("a1", "a3", "a4")},
        invalid_starts_per_unique={arm: median([
            (sum(((runs.get((s, arm)) or {}).get("start_families") or {}).get("invalid", {}).values())
             / (runs.get((s, arm)) or {}).get("unique", 1)) if runs.get((s, arm)) else None for s in H_SEEDS])
            for arm in ("a1", "a3", "a4")},
        invalid_causes={arm: [(runs.get((s, arm)) or {}).get("invalid_causes") for s in H_SEEDS] for arm in ("a4",)},
        budget_binds={arm: {kind: median([(_bind_share(runs.get((s, arm))) or {}).get(kind) for s in H_SEEDS])
                            for kind in ("min_room", "node")} for arm in ("a1", "a3")},
        front_by_size={arm: _front_by_size(runs, H_SEEDS, arm) for arm in ("a1", "a3", "a4", "a5")},
        final_polish_gain={arm: {str(c): median([polish_gain(runs.get((s, arm)), c) for s in H_SEEDS])
                                 for c in (60, 100)} for arm in ("a4", "a5")},
        inline_polish=[(runs.get((s, "a5")) or {}).get("inline_polish") for s in H_SEEDS],
        size_caps={arm: [(runs.get((s, arm)) or {}).get("size_caps") for s in T_SEEDS] for arm in ("a7", "a8")},
        gap_targets=[((runs.get((s, "a8")) or {}).get("gap_targets") or {}).get("episodes") for s in T_SEEDS],
        recovery={arm: sum(recovered(runs, s, arm) for s in H_SEEDS) for arm in ("a1", "a2", "a3", "a4", "a5")},
        peak_rss_mb=max((r.get("peak_rss_mb") or 0) for r in runs.values()) if runs else None,
        memory_ok=all((r.get("peak_rss_mb") or 0) < MEMORY_MB for r in runs.values()),
        failures={f"{k[0]}-{k[1]}": r["failure"] for k, r in runs.items() if r.get("failure")},
        median_test_d={arm: {str(c): median([error(runs, s, arm, c) for s in D_SEEDS]) for c in CAPS}
                       for arm in ("a1", "a3", "a5")},
        extra_seconds_a5=median([((runs.get((s, "a5")) or {}).get("wall_seconds") or 0)
                                 - ((runs.get((s, "a4")) or {}).get("wall_seconds") or 0) for s in H_SEEDS]),
    )
    text = json.dumps(out, indent=1, default=str)
    if args.out:
        Path(args.out).write_text(text)
    print(text)


def _bind_share(run):
    sc = (run or {}).get("separation_counters") or {}
    d = sc.get("min_room_decisions") or 0
    return None if not d else dict(min_room=sc.get("min_room_binds", 0) / d,
                                   node=sc.get("node_binds", 0) / max(1, sc.get("node_decisions", 0)))


def _front_by_size(runs, seeds, arm):
    """Median best training error at <= 0.4, 0.5, 0.6 and 1.0 x max_nodes (``front_by_size`` deciles)."""
    out = {}
    for s in seeds:
        fbs = (runs.get((s, arm)) or {}).get("front_by_size") or {}
        for level in (fbs.get("deciles") or []) + (fbs.get("levels") or []):
            f = round(float(level["fraction"]), 2)
            if f in (0.4, 0.5, 0.6, 1.0) and level.get("best_error") is not None:
                out.setdefault(str(f), {})[s] = level["best_error"]
    return {k: median(list(v.values())) for k, v in sorted(out.items())}


if __name__ == "__main__":
    main()
