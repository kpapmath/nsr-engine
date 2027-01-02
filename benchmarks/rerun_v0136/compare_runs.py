"""Compare two runs of the Section 4 experiments metric by metric (e.g. CPU vs GPU).

    python benchmarks/rerun_v0136/compare_runs.py \
        --a docs/paper_rerun_v0136/all_metrics_paper_vs_0136.csv --a-label "0.13.6 CPU" \
        --b docs/paper_gpu/all_metrics_paper_vs_0136.csv          --b-label "0.13.6 GPU" \
        --out docs/paper_gpu/CPU_vs_GPU.md

Each input is the all_metrics CSV written by make_reports.py (columns section, key, paper,
v0136). The `v0136` column of each file is compared; the paper column is carried along.
"""
from __future__ import annotations

import argparse
import math
from pathlib import Path

import pandas as pd

# metrics worth a headline row, in paper order
HEADLINE = [
    ("lib", "nsr.med_r2.10k"), ("lib", "nsr.med_r2.10M"), ("lib", "nsr_full.med_r2.10M"),
    ("lib", "nsr.rank.10k"), ("lib", "nsr.rank.10M"), ("lib", "nsr_full.rank.10M"),
    ("lib", "nsr.s_fit.10k"), ("lib", "nsr.s_fit.10M"), ("lib", "nsr_full.s_fit.10M"),
    ("lib", "full_vs_sub.p"),
    ("ts", "nsr.rank.10M"), ("ts", "nsr.med_r2.10M"), ("ts", "nsr.s_fit.10M"),
    ("pc", "best_cond.delta"), ("pc", "best_cond.p"), ("pc", "by_formula.p"),
    ("pc", "ladder.delta.hi"), ("pc", "ladder.ds_gap.hi"),
    ("conf", "mean"), ("conf", "p"), ("conf", "wins"), ("conf", "losses"), ("conf", "fail_rate"),
    ("nguyen", "policy.recovery"), ("nguyen", "random.recovery"), ("nguyen", "p"),
    ("abl", "sweep_vs_single.gain"), ("abl", "sweep_vs_random.gain"),
]


def _num(x):
    try:
        v = float(x)
        return v if math.isfinite(v) else None
    except (TypeError, ValueError):
        return None


def _fmt(x) -> str:
    v = _num(x)
    if v is None:
        return "n/a" if x is None or (isinstance(x, float) and math.isnan(x)) else str(x)
    if v != 0 and (abs(v) < 1e-3 or abs(v) >= 1e5):
        return f"{v:.2e}"
    if abs(v - round(v)) < 1e-12 and abs(v) >= 2:      # counts
        return f"{int(round(v)):,}"
    return f"{v:.4f}"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--a", type=Path, required=True)
    ap.add_argument("--b", type=Path, required=True)
    ap.add_argument("--a-label", default="run A")
    ap.add_argument("--b-label", default="run B")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--tol", type=float, default=1e-3, help="relative/absolute tolerance for 'same'")
    args = ap.parse_args()

    a = pd.read_csv(args.a).rename(columns={"v0136": "a"})
    b = pd.read_csv(args.b).rename(columns={"v0136": "b"})
    m = a.merge(b[["section", "key", "b"]], on=["section", "key"], how="outer")

    def same(r) -> bool:
        x, y = _num(r.a), _num(r.b)
        if x is None or y is None:
            return str(r.a) == str(r.b)
        return abs(x - y) <= args.tol * max(1.0, abs(x))

    m["same"] = m.apply(same, axis=1)
    L = [f"# {args.a_label} vs {args.b_label}", "",
         f"{len(m)} metrics compared; {int(m.same.sum())} equal within {args.tol:g}, "
         f"{int((~m.same).sum())} differ.", "",
         "## Headline metrics", "",
         f"| Section | Metric | Paper | {args.a_label} | {args.b_label} |", "|---|---|---|---|---|"]
    idx = m.set_index(["section", "key"])
    for sec, key in HEADLINE:
        if (sec, key) in idx.index:
            r = idx.loc[(sec, key)]
            L.append(f"| {sec} | {key} | {_fmt(r.paper)} | {_fmt(r.a)} | {_fmt(r.b)} |")
    L += ["", "## Every metric that differs", "",
          f"| Section | Metric | {args.a_label} | {args.b_label} |", "|---|---|---|---|"]
    for r in m[~m.same].sort_values(["section", "key"]).itertuples():
        L.append(f"| {r.section} | {r.key} | {_fmt(r.a)} | {_fmt(r.b)} |")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("\n".join(L) + "\n")
    print(f"wrote {args.out}: {int((~m.same).sum())} of {len(m)} metrics differ")


if __name__ == "__main__":
    main()
