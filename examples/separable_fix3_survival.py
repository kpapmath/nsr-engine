"""0.13.3 long-run survival and throughput: one `full`-arm run per process.

    python examples/separable_fix3_survival.py --seed 3301 --unary exp,powC --out DIR \
        [--iters 2500] [--hours 9] [--profile 0-5,100-105,300-305] [--checkpoint-minutes 10]

The 0.13.2 benchmark `full` arm (examples/separable_fix2_arms.py) on a planted
rank-3 suite-h target (the 0.13.2 generator, untuned) on a 19x24x23 grid with
64% of cells observed: max_nodes=100, max_len=80, 35 free constants,
max_depth=14, batch 24, const_fit_rows=200, no unique/attempt budgets,
``--iters`` batches or ``--hours`` of wall time (progressive.max_wall_seconds,
with the arm's polish reserve), whichever comes first.

Writes to DIR:

* ``run.json``: stop reason, peak RSS, batches, seconds per batch, export
  refusals, the front, and the per-window profile by stage;
* ``checkpoint.json`` (+ ``.state``): the 0.13.3 checkpoint, every
  ``--checkpoint-minutes``;
* ``batches.jsonl``: one line per batch (seconds, unique, valid fraction,
  memory in use, the physical footprint on macOS, and the
  peak resident size), flushed as it goes, so a killed run still has its trace.

Benchmark-only: the generator never reaches the inference path.
"""

from __future__ import annotations

import os

for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_name, "1")

import argparse  # noqa: E402
import cProfile  # noqa: E402
import json  # noqa: E402
import pstats  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from dataclasses import replace  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))

from nsr_engine import NSREngine  # noqa: E402
from nsr_engine import export_guard, node_cost, run_state  # noqa: E402
from nsr_engine.neural_config import RunConfig  # noqa: E402
from separable_arms import settings  # noqa: E402
from separable_fix2_arms import config_for  # noqa: E402
from separable_fix2_generators import make_h  # noqa: E402

LEVELS = [19, 24, 23]
COVERAGE = 0.64

# Stages of a batch, as functions whose cumulative time cProfile reports.
STAGES = {
    "sample": ("_guided_policy.py", "sample"),
    "evaluate": ("guided.py", "evaluate_new"),
    "promote": ("guided.py", "promote"),
    "update": ("guided.py", "_update"),
    "export": ("guided.py", "export"),
    "node_count": ("node_cost.py", "_nodes"),
    "sympy_nodes": ("node_cost.py", "_sympy_nodes"),
    "partial_nodes": ("node_cost.py", "partial_nodes"),
    "child_search": ("_guided_policy.py", "_child_search"),
    "cp_refine": ("separable.py", "cp_refine"),
    "archive": ("discovery.py", "_archive"),
    "entropy": ("guided.py", "_entropy_bits"),
    "checkpoint": ("run_state.py", "write_checkpoint"),
}


def windows(spec: str) -> list[tuple[int, int]]:
    out = []
    for part in spec.split(","):
        if part:
            a, b = part.split("-")
            out.append((int(a), int(b)))
    return out


def stage_seconds(profile: cProfile.Profile) -> dict:
    stats = pstats.Stats(profile).stats
    out = {}
    for stage, (file, name) in STAGES.items():
        total = 0.0
        for (path, _, func), (_, _, _, cum, _) in stats.items():
            if func == name and path.endswith(file):
                total = max(total, cum)
        out[stage] = round(total, 3)
    return out


def top(profile: cProfile.Profile, n=25) -> list:
    stats = pstats.Stats(profile).stats
    rows = sorted(((v[3], v[2], f"{Path(k[0]).name}:{k[1]}:{k[2]}") for k, v in stats.items()), reverse=True)
    return [dict(function=f, cumulative=round(c, 3), own=round(t, 3)) for c, t, f in rows[:n]]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--unary", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--iters", type=int, default=2500)
    parser.add_argument("--hours", type=float, default=9.0)
    parser.add_argument("--profile", default="")
    parser.add_argument("--checkpoint-minutes", type=float, default=10.0)
    parser.add_argument("--max-memory-mb", type=float, default=None)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--option", action="append", default=[],
                        help="separation.<field>=<json> or run.<field>=<json> overrides")
    args = parser.parse_args()
    torch.set_num_threads(1)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    data = make_h(args.seed, cap=100, levels=LEVELS, coverage=COVERAGE)
    desc = data["description"]
    X = pd.DataFrame(data["X"], columns=["x0", "x1", "x2"])
    config = config_for("full", desc, wall_budget=3600 * args.hours)
    checkpoint = str(out / "checkpoint.json")
    run = RunConfig(checkpoint_path=checkpoint, checkpoint_minutes=args.checkpoint_minutes,
                    max_memory_mb=args.max_memory_mb,
                    resume_from=checkpoint + ".state" if args.resume else None)
    sections = dict(separation={}, run={})
    for item in args.option:
        key, value = item.split("=", 1)
        section, field = key.split(".")
        sections[section][field] = json.loads(value)
    config = replace(config, run=replace(run, **sections["run"]),
                     separation=replace(config.separation, **sections["separation"]))
    config.validate()
    options = settings(False) | dict(
        n_iters=args.iters, batch_size=24, const_fit_rows=200, unique_budget=None, max_attempts=None,
        unary_ops=args.unary.split(","), random_state=args.seed)

    wins = windows(args.profile)
    profiles = []
    current = dict(profile=None, window=None, started=None)
    log = open(out / "batches.jsonl", "a")
    last = dict(seconds=0.0)

    def start(window):
        current.update(profile=cProfile.Profile(), window=window, started=time.perf_counter())
        current["profile"].enable()

    def on_iteration(engine, iteration, metrics):
        seconds = metrics["seconds"]
        log.write(json.dumps(dict(batch=iteration, seconds=seconds,
                                  batch_seconds=seconds - last["seconds"], unique=metrics["unique"],
                                  valid_fraction=metrics["valid_fraction"],
                                  memory_mb=round(run_state.rss_mb(), 1),
                                  peak_rss_mb=round(run_state.peak_rss_mb(), 1),
                                  export_refusals=metrics.get("export_refusals"))) + "\n")
        log.flush()
        last["seconds"] = seconds
        if current["profile"] is not None and iteration >= current["window"][1]:
            current["profile"].disable()
            profiles.append(dict(window=current["window"],
                                 seconds=round(time.perf_counter() - current["started"], 2),
                                 stages=stage_seconds(current["profile"]), top=top(current["profile"])))
            current["profile"] = None
        for a, b in wins:
            if iteration + 1 == a and current["profile"] is None:
                start((a, b))

    if wins and wins[0][0] == 0:
        start(wins[0])
    model = NSREngine(**options, neural_config=config, on_iteration=on_iteration)
    t0 = time.perf_counter()
    status, error = "ok", None
    try:
        front = model.fit(X, data["y"])
    except Exception as exc:  # noqa: BLE001 - record and exit non-zero
        status, error, front = "error", f"{type(exc).__name__}: {exc}", None
    wall = time.perf_counter() - t0
    stats = getattr(model, "discovery_stats_", {}) or {}
    history = stats.get("history", [])
    seconds = [h["seconds"] for h in history]
    per_batch = np.diff([0.0] + seconds).tolist() if seconds else []
    summary = dict(
        seed=args.seed, unary=args.unary, status=status, error=error, wall_seconds=wall,
        batches=len(history), stop_reason=stats.get("stop_reason"), peak_rss_mb=stats.get("peak_rss_mb"),
        peak_memory_mb=stats.get("peak_memory_mb"),
        export_refusals=stats.get("export_refusals"), unique=stats.get("unique"),
        resumed=stats.get("resumed"), checkpoints=stats.get("checkpoints"), memory=stats.get("memory"),
        polish=stats.get("polish"), batch_seconds=per_batch,
        front=[] if front is None else [dict(equation=p.equation, nodes=p.complexity, score=p.score)
                                        for p in front.points],
        planted=dict(nodes=desc.get("planted_nodes"), rank=desc["rank"], noise=desc["noise"],
                     coverage=desc["coverage"], rows=desc["rows"]),
        profiles=profiles, nodes=stats.get("nodes"), invalid=dict(stats.get("invalid", {})),
        node_counts=dict(node_cost.FAST_STATS), node_seconds=dict(node_cost.TIMES),
        timed_out=list(export_guard.TIMED_OUT),
    )
    (out / "run.json").write_text(json.dumps(run_state._plain(summary), indent=1))
    print(json.dumps({k: summary[k] for k in ("seed", "status", "batches", "stop_reason", "peak_rss_mb",
                                              "wall_seconds")}))
    sys.exit(0 if status == "ok" else 1)


if __name__ == "__main__":
    main()
