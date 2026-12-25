"""0.13.4 registered benchmark: one (data set, arm) run per process.

    python examples/separable_fix4_bench.py --suite h --seed 4401 --arm s124 --out DIR [--batches 30]

Arms (all ``run.budget_mode="work"``, the same number of batches):

* ``full133``  the 0.13.3 ``full`` arm (``config_for("full", ...)`` of
  ``separable_fix2_arms.py``), unchanged;
* ``s1``       + Stage 1 (``throughput.enabled``, ``lp_presolve=False``);
* ``s12``      + Stage 2 (``exportable.enabled``);
* ``s124``     + Stage 4 (``separation.size_targets=(0.4, 0.6, 0.8, 1.0)``);
* ``s124_frozen``  ``s124`` without policy training;
* ``s124_oracle``  ``s124`` with the planted rank and grouping;
* ``s124_edge``    ``s124`` with ``front.edge_check`` and ``edge_tiebreak``
  (arm 4b: only the report and ``ParetoFront.best`` change).

For every arm and cap, the selected point's test error is also reported with
its printed constants rounded to 3 and 4 significant digits (no refit).

Data: suite ``h`` is the 0.13.2 planted rank-3 generator on the 19 x 24 x 23
grid with 64% coverage (as in the 0.13.3 survival runs), planted within 60
exported nodes for even seeds and 100 for odd seeds; suite ``d`` is the
0.13.0 non-separable control suite. Selection under each node cap (60, 100)
on the validation rows and scoring on the test rows are those of the 0.13.2
benchmark (``separable_fix2_arms.run_arm``), unchanged.

Writes ``DIR/<suite>-<seed>-<arm>.json``. Benchmark-only: the generators never
reach the inference path.
"""

from __future__ import annotations

import os

for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_name, "1")

import argparse  # noqa: E402
import json  # noqa: E402
import resource  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from dataclasses import replace  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))

import nsr_engine  # noqa: E402
import separable_fix2_arms as arms  # noqa: E402
from nsr_engine import run_state  # noqa: E402
from nsr_engine.front_checks import round_constants  # noqa: E402
from nsr_engine.neural_config import ExportableConfig, FrontConfig, RunConfig, ThroughputConfig  # noqa: E402
from separable_arms import scores, settings, split  # noqa: E402
from separable_fix2_generators import make_dataset, make_h  # noqa: E402

LEVELS = [19, 24, 23]
COVERAGE = 0.64
SIZE_TARGETS = (0.4, 0.6, 0.8, 1.0)
ARMS = ("full133", "s1", "s12", "s124", "s124_frozen", "s124_oracle", "s124_edge")
_CONFIG_FOR = arms.config_for


def arm_config(arm, description):
    """The 0.13.4 arms, built on the unchanged 0.13.3 ``full`` arm."""
    config = _CONFIG_FOR("full", description)
    config = replace(config, run=RunConfig(budget_mode="work"))
    if arm == "full133":
        return config.validate()
    config = replace(config, throughput=ThroughputConfig(enabled=True, lp_presolve=False))
    if arm == "s1":
        return config.validate()
    config = replace(config, exportable=ExportableConfig(enabled=True))
    if arm == "s12":
        return config.validate()
    sep = replace(config.separation, size_targets=SIZE_TARGETS)
    if arm == "s124_oracle":
        sep = replace(sep, oracle=dict(rank=description["rank"], grouping=description["grouping"]))
    config = replace(config, separation=sep)
    if arm == "s124_edge":
        config = replace(config, front=FrontConfig(edge_check=True, edge_tiebreak=True))
    return config.validate()


def dataset(suite, seed):
    if suite == "h":
        return make_h(seed, cap=60 if seed % 2 == 0 else 100, levels=LEVELS, coverage=COVERAGE)
    return make_dataset(suite, seed)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--suite", choices=("h", "d"), required=True)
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
    if args.arm == "s124_oracle" and desc.get("grouping") is None:
        raise SystemExit("no planted grouping for this data set")
    indices = split(len(data["y"]), args.seed)
    options = settings(False) | dict(n_iters=args.batches, batch_size=24, const_fit_rows=200,
                                     unique_budget=None, max_attempts=None)

    captured = {}

    def config_for(arm, description, work_budget=None, wall_budget=None, smoke=False):
        return arm_config(args.arm, description)

    # run_arm fits ``arm`` with ``config_for``; it trains the policy unless the
    # arm is in FROZEN. The selection and scoring code is the 0.13.2 code.
    arms.config_for = config_for
    arms.FROZEN = ("s124_frozen",)
    original = arms.NSREngine

    class Engine(original):
        def fit(self, X, y):
            captured["engine"] = self
            front = super().fit(X, y)
            captured["front"] = front
            return front

    arms.NSREngine = Engine
    cpu0 = time.process_time()
    result = arms.run_arm(args.arm, data, args.seed, indices, options)
    cpu = time.process_time() - cpu0
    engine = captured.get("engine")
    front = captured.get("front")
    stats = getattr(engine, "discovery_stats_", {}) or {}
    # Rounded constants of each cap's selection, scored on the test rows.
    columns = [f"x{j}" for j in range(data["X"].shape[1])]
    X_test = __import__("pandas").DataFrame(data["X"][indices[2]], columns=columns)
    rounded = {}
    for cap, entry in result["caps"].items():
        point = None if front is None else next((p for p in front.points if p.equation == entry.get("equation")),
                                                None)
        if point is not None:
            rounded[cap] = {str(d): scores(round_constants(point.sympy_expr, d), X_test, data["y"][indices[2]])
                            for d in (3, 4)}
    edge = None
    if front is not None and args.arm == "s124_edge":
        edge = {}
        for cap in (60, 100):
            best = front.best(cap)
            edge[str(cap)] = None if best is None else dict(
                equation=best.equation, nodes=best.complexity, train_error=best.score,
                edge_score=best.provenance["edge"]["score"],
                unbroken=front.points and min((p for p in front.points if p.complexity <= cap),
                                              key=lambda p: (p.score, p.complexity)).equation)
    history = stats.get("history", [])
    cpu_per_batch = [h.get("cpu_seconds") for h in history]
    cpu_batches = np.diff([0.0] + [c for c in cpu_per_batch if c is not None]).tolist()
    result.update(
        suite=args.suite, arm=args.arm, batches_requested=args.batches, cpu_seconds=cpu,
        cpu_seconds_per_batch=float(np.mean(cpu_batches)) if cpu_batches else None,
        batch_cpu_seconds=cpu_batches,
        projected_batches_9h=(9 * 3600 / float(np.mean(cpu_batches))) if cpu_batches else None,
        stop_reason=stats.get("stop_reason"), timers=stats.get("timers", {}).get("table"),
        refused=stats.get("refused"), front_by_size=stats.get("front_by_size"),
        rounded=rounded, edge=edge, front_checks=stats.get("front_checks"),
        export_refusals=stats.get("export_refusals"),
        invalid_starts=engine.const_fit_stats_.extra.get("invalid_starts") if engine is not None else None,
        peak_rss_mb=max(run_state.peak_rss_mb(),
                        resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20
                        if sys.platform == "darwin" else
                        resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024),
        description=desc, versions=dict(nsr_engine=nsr_engine.__version__),
    )
    path = out / f"{args.suite}-{args.seed}-{args.arm}.json"
    path.write_text(json.dumps(run_state._plain(result), indent=1, default=str))
    print(json.dumps({k: result.get(k) for k in ("suite", "seed", "arm", "batches", "cpu_seconds_per_batch",
                                                 "failure")}))


if __name__ == "__main__":
    main()
