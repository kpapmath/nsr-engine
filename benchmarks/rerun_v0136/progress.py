"""Progress of the 0.13.6 paper rerun: rows done per sweep, status counts, ETA.

    .venv/bin/python benchmarks/rerun_v0136/progress.py      # prints + writes PROGRESS.md
"""
import csv, os, time, subprocess
from pathlib import Path
H = Path(os.environ.get("NSR_RUN_DIR", Path(__file__).resolve().parent)).resolve()
# name, csv, expected rows, optional filter (column, value)
SWEEPS = [
    ("4.2 lib NSR (10k+10M)",       "library/scale_nsr.csv",      240),
    ("4.2 lib NSR full-data (10M)", "library/scale_nsr_full.csv", 120),
    ("4.3 ts NSR (10k+10M)",        "timeseries/ts_nsr.csv",       60),
    ("4.3 ts NSR full-data (10M)",  "timeseries/ts_nsr_full.csv",  30),
    ("4.4 policy contribution",     "policy_contribution/policy_contribution.csv", 1080),
    ("4.4 budget ladder",           "policy_contribution/budget_ladder.csv", int(os.environ.get("NSR_LADDER_FITS", 270))),
    ("4.4 screening",               "policy_decisive/screening.csv", 273),
    ("4.4 entropy tuning",          "policy_decisive/entropy_tuning.csv", 225),
    ("4.4 confirmatory",            "policy_decisive/confirmatory.csv", 550),
    ("4.5 Nguyen",                  "referee/nguyen.csv", 120),
    ("4.5 Nguyen hparam",           "referee/nguyen_hparam.csv", 54),
    ("4.6 ablations",               "referee/ablations.csv", 240),
]

def read(p):
    if p.name.startswith("scale_nsr_full"):   # main file + rebalancing parts, deduplicated
        seen = {}
        for q in sorted(p.parent.glob("scale_nsr_full*.csv")):
            with q.open() as fh:
                for r in csv.DictReader(fh):
                    seen[(r["equation"], r["noise_label"], r["seed"])] = r
        return list(seen.values())
    if not p.exists():
        return []
    with p.open() as fh:
        return list(csv.DictReader(fh))

def main():
    lines = [f"# 0.13.6 paper rerun - progress ({time.strftime('%Y-%m-%d %H:%M')})", "",
             "| Sweep | Done | Expected | % | Status | Fit-hours | Mean s/fit |",
             "|---|---:|---:|---:|---|---:|---:|"]
    tot_d = tot_e = 0
    for name, rel, exp in SWEEPS:
        rows = read(H / rel)
        st = {}
        secs = 0.0
        for r in rows:
            st[r.get("status", "?")] = st.get(r.get("status", "?"), 0) + 1
            try: secs += float(r.get("fit_seconds") or 0)
            except ValueError: pass
        n = len(rows); tot_d += min(n, exp); tot_e += exp
        s = ", ".join(f"{k}:{v}" for k, v in sorted(st.items())) or "-"
        lines.append(f"| {name} | {n} | {exp} | {100*n/exp:.0f}% | {s} | {secs/3600:.2f} | {secs/max(n,1):.1f} |")
    lines += ["", f"**Overall: {tot_d}/{tot_e} fits ({100*tot_d/tot_e:.1f}%)**", ""]
    try:
        ps = subprocess.run(["pgrep", "-fl", "rerun_v0136|run_scale|run_ts|run_policy|run_budget|run_screening|run_entropy|run_confirm|nguyen.py|ablations.py"],
                            capture_output=True, text=True).stdout.strip().splitlines()
        lines.append(f"Driver processes alive: {len([p for p in ps if 'progress.py' not in p])}")
    except Exception:
        pass
    txt = "\n".join(lines)
    (H / "PROGRESS.md").write_text(txt + "\n")
    print(txt)

if __name__ == "__main__":
    main()
