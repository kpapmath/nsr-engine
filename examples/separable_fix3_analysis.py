"""Pre-registered analysis of the 0.13.3 benchmark (robustness and throughput).

    python examples/separable_fix3_analysis.py \
        --survival docs/separable_fix3_runs/survival \
        --rerun docs/separable_fix3_runs/rerun0132 \
        --reference docs/separable_fix2_runs/compute \
        --output docs/separable_fix3_runs/summary.json

Rules fixed in docs/separable_fix3_preregistration.md:

* **Survival (primary).** Each of the six runs returned a front (the fit
  returned and the front has at least one point), its peak RSS is below
  4,096 MB (the larger of the in-process and the parent's measurement), and
  ``stop_reason`` is recorded. A run without ``run.json`` failed.
* **Throughput.** Median batches over the six runs >= 1,000. No upward trend:
  per run with >= 300 batches, r = mean(seconds of the last 100 batches) /
  mean(seconds of batches 100-199); median r <= 1.10 and no r > 1.25.
* **No scientific regression.** Per arm (``full``, ``child131``) and node cap
  (60, 100), all 78 data sets: d = E(0.13.3) - E(0.13.2), the 0.13.2 test
  (two-sided Wilcoxon signed-rank, +inf rules of
  ``separable_fix2_analysis.test``). Within seed noise if p >= 0.05 in all
  four tests. The 0.13.2 primary-1 contrast (``full`` - ``child131``) is
  recomputed on the re-run and reported beside the 0.13.2 value.
* Secondary measures are descriptive.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

from separable_fix2_analysis import CAPS, PRIMARY_SUITES, error, load, test

MEMORY_LIMIT_MB = 4096.0
MIN_BATCHES = 1000
TREND_MEDIAN, TREND_MAX = 1.10, 1.25


def trend(seconds):
    if len(seconds) < 300:
        return None
    return float(np.mean(seconds[-100:]) / np.mean(seconds[100:200]))


def survival(directory: Path) -> dict:
    queue = {}
    if (directory / "queue.jsonl").exists():
        for line in (directory / "queue.jsonl").open():
            item = json.loads(line)
            queue[item["seed"]] = item
    runs = []
    for seed_dir in sorted(directory.glob("seed_*")):
        seed = int(seed_dir.name.split("_")[1])
        parent = queue.get(seed, {})
        path = seed_dir / "run.json"
        if not path.exists():
            batches = sum(1 for _ in (seed_dir / "batches.jsonl").open()) \
                if (seed_dir / "batches.jsonl").exists() else 0
            runs.append(dict(seed=seed, status="died", batches=batches, front=False, peak_rss_mb=parent.get(
                "peak_rss_mb"), exit_code=parent.get("exit_code"), stop_reason=None, trend=None))
            continue
        run = json.loads(path.read_text())
        seconds = run.get("batch_seconds") or []
        peak = max(v for v in (run.get("peak_rss_mb"), parent.get("peak_rss_mb")) if v is not None)
        runs.append(dict(
            seed=seed, unary=run["unary"], status=run["status"], error=run.get("error"),
            batches=run["batches"], stop_reason=run.get("stop_reason"), front=bool(run.get("front")),
            peak_rss_mb=peak, peak_memory_mb=run.get("peak_memory_mb"), exit_code=parent.get("exit_code"), wall_seconds=run.get("wall_seconds"),
            seconds_per_batch=float(np.mean(seconds)) if seconds else None,
            seconds_per_batch_after_100=float(np.mean(seconds[100:])) if len(seconds) > 100 else None,
            trend=trend(seconds), export_refusals=run.get("export_refusals"),
            checkpoints=run.get("checkpoints"), memory=run.get("memory"),
            best=min(run["front"], key=lambda p: p["score"]) if run.get("front") else None,
            planted=run.get("planted"), node_counts=run.get("node_counts")))
    survived = [r for r in runs if r["status"] == "ok" and r["front"] and r["peak_rss_mb"] is not None
                and r["peak_rss_mb"] < MEMORY_LIMIT_MB and r["stop_reason"]]
    trends = [r["trend"] for r in runs if r["trend"] is not None]
    batches = [r["batches"] for r in runs]
    throughput = dict(
        median_batches=float(np.median(batches)) if batches else None,
        batches_ok=bool(batches and len(runs) == 6 and np.median(batches) >= MIN_BATCHES),
        trends=trends, median_trend=float(np.median(trends)) if trends else None,
        trend_ok=bool(len(trends) == 6 and np.median(trends) <= TREND_MEDIAN and max(trends) <= TREND_MAX))
    throughput["success"] = throughput["batches_ok"] and throughput["trend_ok"]
    return dict(runs=runs, survived=len(survived), success=bool(len(runs) == 6 and len(survived) == 6),
                throughput=throughput)


def regression(rerun_dir: Path, reference_dir: Path) -> dict:
    new = {(r["suite"], r["seed"]): r for r in load(sorted(rerun_dir.glob("*.jsonl")))
           if r["budget"] == "compute"}
    old = {(r["suite"], r["seed"]): r for r in load(sorted(reference_dir.glob("*.jsonl")))
           if r["budget"] == "compute"}
    keys = sorted(set(old))
    out = dict(datasets_reference=len(old), datasets_rerun=len(new), missing=[list(k) for k in keys
                                                                             if k not in new], tests={})
    within = True
    for arm in ("full", "child131"):
        for cap in CAPS:
            pairs = []
            identical = 0
            for k in keys:
                a = error(new[k]["arms"].get(arm), cap) if k in new else math.inf
                b = error(old[k]["arms"].get(arm), cap)
                identical += a == b
                pairs.append((k[0], k[1], a, b))
            result = test(pairs)
            result["identical"] = identical
            out["tests"][f"{arm}/{cap}"] = result
            within &= result["p"] is None or result["p"] >= 0.05
    out["within_noise"] = bool(within and not out["missing"])
    contrast = {}
    for label, records in (("0.13.3", new), ("0.13.2", old)):
        for cap in CAPS:
            pairs = [(k[0], k[1], error(r["arms"].get("full"), cap), error(r["arms"].get("child131"), cap))
                     for k, r in records.items() if k[0] in PRIMARY_SUITES]
            contrast[f"{label}/{cap}"] = test(pairs)
    out["primary1_contrast"] = contrast
    return out


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--survival", type=Path, required=True)
    parser.add_argument("--rerun", type=Path, default=None)
    parser.add_argument("--reference", type=Path, default=Path("docs/separable_fix2_runs/compute"))
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args(argv)
    summary = dict(survival=survival(args.survival))
    if args.rerun is not None and args.rerun.exists():
        summary["regression"] = regression(args.rerun, args.reference)
    s = summary["survival"]
    print(f"survival: {s['survived']}/6 success={s['success']}")
    for r in s["runs"]:
        print(f"  seed {r['seed']}: {r['status']} batches={r['batches']} stop={r['stop_reason']} "
              f"peak RSS={r['peak_rss_mb']} MB footprint={r.get('peak_memory_mb')} MB s/batch={r.get('seconds_per_batch')} trend={r['trend']}")
    print("throughput:", s["throughput"])
    if "regression" in summary:
        g = summary["regression"]
        print("regression within noise:", g["within_noise"], "missing:", len(g["missing"]))
        for k, v in g["tests"].items():
            print(f"  {k}: n={v['n']} identical={v['identical']} median d={v['median_delta_pp']} pp p={v['p']}")
        for k, v in g["primary1_contrast"].items():
            print(f"  full-child131 {k}: median d={v['median_delta_pp']} pp p={v['p']}")
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(summary, indent=1, default=str))


if __name__ == "__main__":
    main()
