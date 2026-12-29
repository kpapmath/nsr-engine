"""0.13.6 benchmark: one (suite, seed, arm) run per process.

    python examples/separable_fix6_bench.py --suite h60 --seed 6101 --arm a3 --out DIR [--batches 30]

Arms (all ``run.budget_mode="work"``; ``a1`` is the 0.13.5 recommended
configuration on the 0.13.4 ``s12`` arm, ``separable_fix6_fixture.config``):

* ``a1``  0.13.5 (``restart_on_collapse``, ``bounded_polish``, ``node_oracle``,
          ``SYMPY_CACHE_SIZE=20000``; collapse window 10 as in the 0.13.5 runs);
* ``a1r`` arm 1 again (determinism control: SymPy counts run under time limits);
* ``a2``  + Stage 1 (``throughput.lp_direct``; the timers are always split);
          must be result-identical to ``a1`` per batch;
* ``a3``  + Stage 2 (``separation.node_projection="exact"``);
* ``a4``  + Stage 3 (``exportable.constant_range``, ``exportable.dead_starts``);
* ``a5``  + Stage 4 (``run.inline_polish=INLINE_SHARE`` every ``INLINE_EVERY``
          batches) and ``front.print_digits=4``. Printed versions are made
          after the search and change no point, so arm 6 (selected on printed
          errors) is the same run;
* ``a7``  ``a5`` + ``run.size_caps=(60, 100)``, equal shares;
* ``a8``  ``a7`` + ``separation.gap_targets=GAP_SHARE``;
* ``a9_60`` / ``a9_100``  ``a5`` with ``max_nodes`` 60 / 100 and half the
          batches each; the analysis merges their fronts (arm 9).

Suites (all on the real-sized fixture, ``separable_fix6_fixture``):

* ``h60`` / ``h100``  planted separable targets at 60 / 100 printed nodes (6k grid);
* ``t``    two-cap targets (a 60-node planted formula + a small extra term);
* ``d``    non-separable controls (6k grid);
* ``p``    planted 100-node targets on the 14k-row grid (throughput).

Every returned front point is scored on validation, test, clean test and
extrapolation rows (and its printed version when there is one), so the
analysis can select under any cap from one run or from merged runs. The
per-batch history and a digest of each batch's sampled tokens are saved for
the arm 1 / arm 2 identity check.

Writes ``DIR/<suite>-<seed>-<arm>.json``. Benchmark-only: the generators never
reach the inference path.
"""

from __future__ import annotations

import os

for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_name, "1")
os.environ.setdefault("SYMPY_CACHE_SIZE", "20000")

import argparse  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import resource  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from dataclasses import replace  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))

import nsr_engine  # noqa: E402
import separable_fix6_fixture as fixture  # noqa: E402
from nsr_engine import NSREngine, run_state  # noqa: E402
from nsr_engine.front_checks import parse_printed  # noqa: E402
from separable_arms import scores, split  # noqa: E402

ARMS = ("a1", "a1r", "a2", "a3", "a4", "a5", "a7", "a8", "a9_60", "a9_100")
SUITES = ("h60", "h100", "t", "d", "p")
COLLAPSE = dict(collapse_window=10, collapse_rate=0.02, max_collapse_restarts=3)
INLINE_SHARE = 0.1
INLINE_EVERY = 10
PRINT_DIGITS = 4
SIZE_CAPS = (60, 100)
GAP_SHARE = 0.25


def arm_config(arm, description):
    arm = "a1" if arm == "a1r" else arm          # the determinism control is arm 1 again
    extra = dict(run=dict(COLLAPSE))
    if arm != "a1":
        extra["throughput"] = dict(lp_direct=True)
    if arm not in ("a1", "a2"):
        extra["separation"] = dict(node_projection="exact")
    if arm not in ("a1", "a2", "a3"):
        extra["exportable"] = dict(constant_range=True, dead_starts=True)
    if arm not in ("a1", "a2", "a3", "a4"):
        extra["run"].update(inline_polish=INLINE_SHARE, inline_polish_every=INLINE_EVERY)
        extra["front"] = dict(print_digits=PRINT_DIGITS)
    if arm in ("a7", "a8"):
        extra["run"].update(size_caps=SIZE_CAPS)
    if arm == "a8":
        extra["separation"].update(gap_targets=GAP_SHARE)
    return fixture.config("r135", description, **extra)


def dataset(suite, seed):
    if suite == "h60":
        return fixture.dataset(seed, cap=60)
    if suite == "h100":
        return fixture.dataset(seed, cap=100)
    if suite == "t":
        return fixture.dataset(seed, kind="two_cap")
    if suite == "d":
        return fixture.dataset(seed, kind="control")
    if suite == "p":
        return fixture.dataset(seed, cap=100, grid="14k")
    raise ValueError(suite)


def _point_record(p, columns, sets):
    out = dict(equation=p.equation, nodes=p.complexity, train=p.score)
    for name, (X, y) in sets.items():
        out[name] = scores(p.sympy_expr, X, y)
    info = p.printed
    if info is not None:
        record = {k: info.get(k) for k in ("equation", "digits", "error", "nodes", "method",
                                           "full_error", "plain_error", "sequential_error")}
        try:
            expr = parse_printed(info["equation"], columns)
            for name, (X, y) in sets.items():
                record[name] = scores(expr, X, y)
        except Exception as exc:  # reported
            record["failure"] = f"{type(exc).__name__}: {exc}"
        out["printed"] = record
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--suite", choices=SUITES, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--arm", choices=ARMS, required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--batches", type=int, default=30)
    args = parser.parse_args()
    torch.set_num_threads(1)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    data = dataset(args.suite, args.seed)
    desc = data["description"]
    train, val, test = split(len(data["y"]), args.seed)
    columns = [f"x{j}" for j in range(data["X"].shape[1])]
    X = pd.DataFrame(data["X"], columns=columns)
    y = data["y"]
    batches = args.batches // 2 if args.arm.startswith("a9") else args.batches
    options = fixture.options(args.seed, batches)
    if args.arm == "a9_60":
        options["max_nodes"] = 60
    digests = []

    def progress(engine, iteration, metrics):
        tokens = [" ".join(t) for t in engine.last_trace_.tokens]
        digests.append(hashlib.sha256("\n".join(tokens).encode()).hexdigest()[:16])
        print(f"batch {iteration} unique {metrics.get('unique')} seconds {metrics.get('seconds')}", flush=True)

    t0, c0 = time.perf_counter(), time.process_time()
    failure, front, engine = None, None, None
    try:
        engine = NSREngine(**options, neural_config=arm_config(args.arm, desc), on_iteration=progress)
        front = engine.fit(X.iloc[train], y[train])
    except Exception as exc:  # reported, counted as a loss
        failure = f"{type(exc).__name__}: {exc}"
    wall, cpu = time.perf_counter() - t0, time.process_time() - c0
    stats = getattr(engine, "discovery_stats_", {}) or {}
    history = stats.get("history", [])
    sets = dict(validation=(X.iloc[val], y[val]), test=(X.iloc[test], y[test]),
                test_clean=(X.iloc[test], data["clean"][test]),
                extrapolation=(pd.DataFrame(data["X_extrapolation"], columns=columns), data["y_extrapolation"]))
    points = [] if front is None else [_point_record(p, columns, sets) for p in front.points]
    cpu_hist = [h.get("cpu_seconds") for h in history]
    cpu_batches = np.diff([0.0] + [c for c in cpu_hist if c is not None]).tolist()
    wall_batches = np.diff([0.0] + [h["seconds"] for h in history]).tolist() if history else []
    keep = ("unique", "valid_fraction", "new_structure_rate", "best_score", "best_loss", "separation_rate",
            "log_root_rate", "node_budget", "collapse_restarts")
    result = dict(
        suite=args.suite, seed=args.seed, arm=args.arm, batches_requested=batches, failure=failure,
        description=desc, rows=dict(train=len(train), validation=len(val), test=len(test)),
        max_nodes=options["max_nodes"], wall_seconds=wall, cpu_seconds=cpu, batches=len(history),
        batch_cpu_seconds=cpu_batches, batch_wall_seconds=wall_batches,
        cpu_seconds_per_batch=float(np.mean(cpu_batches)) if cpu_batches else None,
        projected_batches_85h=(8.5 * 3600 / float(np.mean(cpu_batches))) if cpu_batches else None,
        digests=digests,
        history=[{k: h.get(k) for k in keep} for h in history],
        points=points,
        timers=stats.get("timers", {}).get("table"), nodes=stats.get("nodes"),
        node_fast_stats=dict(nsr_engine.node_cost.FAST_STATS),
        refused=stats.get("refused"), export_refusals=stats.get("export_refusals"),
        export_refusals_by_source=stats.get("export_refusals_by_source"),
        invalid_starts=engine.const_fit_stats_.extra.get("invalid_starts") if engine is not None else None,
        invalid_causes=stats.get("invalid_causes"), start_families=stats.get("start_families"),
        unique=stats.get("unique"), valid_unique=stats.get("valid_unique"),
        polish=stats.get("polish"), inline_polish=stats.get("inline_polish"),
        size_caps=stats.get("size_caps"), gap_targets=stats.get("gap_targets"),
        front_by_size=stats.get("front_by_size"), front_checks=stats.get("front_checks"),
        child_lp=stats.get("child_lp"), collapse_restarts=stats.get("collapse_restarts"),
        stop_reason=stats.get("stop_reason"),
        separation_counters=(engine.discovery_stats_.get("separation_counters") if engine is not None else None),
        peak_rss_mb=max(run_state.peak_rss_mb(),
                        resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20
                        if sys.platform == "darwin" else
                        resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024),
        config_fingerprint=None if engine is None else arm_config(args.arm, desc).fingerprint(),
        versions=dict(nsr_engine=nsr_engine.__version__),
    )
    path = out / f"{args.suite}-{args.seed}-{args.arm}.json"
    path.write_text(json.dumps(run_state._plain(result), indent=1, default=str))
    print(json.dumps({k: result.get(k) for k in ("suite", "seed", "arm", "batches", "cpu_seconds_per_batch",
                                                 "failure")}))


if __name__ == "__main__":
    np.seterr(all="ignore")
    _ = replace
    main()
