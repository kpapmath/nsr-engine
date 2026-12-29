"""0.13.6 Stage 3.1 diagnostic: where ``serialization_range`` refusals come from.

    python examples/separable_fix6_refusals.py --out FILE.json [--batches 8] [--ops exp,powC,log]
        [--set '{"exportable": {"constant_range": true}}']

Runs the real-sized fixture and records, for every export-guard refusal,
the check that raised it (``fold_constants``: a constant-only subtree out of
float64 range; ``check_number``: a number SymPy builds beyond the guard's
bound; ``check_literals``: a printed exponent beyond 308), the caller (screen
export, promotion export, node count) and the operators and start family of
the structure. Also counts invalid starts by family and cause.

Development data only: never part of a registered analysis.
"""

from __future__ import annotations

import os

for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_name, "1")
os.environ.setdefault("SYMPY_CACHE_SIZE", "20000")

import argparse  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
import traceback  # noqa: E402
from collections import Counter  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))

from nsr_engine import NSREngine, export_guard, guided, run_state  # noqa: E402
from separable_arms import split  # noqa: E402

import separable_fix6_fixture as fixture  # noqa: E402

CHECKS = ("fold_constants", "check_number", "check_literals")
CALLERS = ("_promote_throughput", "promote", "_export_new", "_sequential_path", "_refit_path",
           "_partial_nodes", "_exported_nodes", "child_node_cost", "exported_nodes", "_select_child")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True)
    parser.add_argument("--batches", type=int, default=8)
    parser.add_argument("--seed", type=int, default=1101)
    parser.add_argument("--ops", default="exp,powC,log")
    parser.add_argument("--set", default="{}")
    args = parser.parse_args()
    torch.set_num_threads(1)
    data = fixture.dataset(args.seed)
    train = split(len(data["y"]), args.seed)[0]
    X = pd.DataFrame(data["X"][train], columns=["x0", "x1", "x2"])
    y = data["y"][train]
    where = Counter()
    ops = Counter()
    original = export_guard.refuse

    def refuse(reason):
        if not export_guard._QUIET["on"] and reason == "serialization_range":
            names = [f.name for f in traceback.extract_stack(limit=40)]
            check = next((n for n in reversed(names) if n in CHECKS), "other")
            caller = next((n for n in reversed(names) if n in CALLERS), "other")
            where[f"{caller}:{check}"] += 1
            tokens = export_guard._LAST.get("tokens") or ()
            for op in set(t for t in tokens if t in ("exp", "powC", "log", "/", "*")):
                ops[op] += 1
        return original(reason)

    export_guard.refuse = refuse
    overrides = json.loads(args.set)
    config = fixture.config("r135", data["description"], **overrides)
    model = NSREngine(**fixture.options(args.seed, args.batches, tuple(args.ops.split(","))), neural_config=config)
    model.fit(X, y)
    stats = model.discovery_stats_
    out = dict(args=vars(args), unique=stats["unique"], where=dict(where.most_common()), ops=dict(ops),
               export_refusals=stats.get("export_refusals"), refused=stats.get("refused"),
               rejections=stats.get("rejections"), start_families=stats.get("start_families"),
               invalid_causes=stats.get("invalid_causes"), dead_starts=stats.get("dead_starts"),
               constant_range=stats.get("constant_range"),
               per_unique={k: v / max(1, stats["unique"]) for k, v in (stats.get("export_refusals") or {}).items()})
    Path(args.out).write_text(json.dumps(run_state._plain(out), indent=1, default=str))
    print(json.dumps(dict(unique=out["unique"], where=out["where"], per_unique=out["per_unique"]), default=str))


if __name__ == "__main__":
    np.seterr(all="ignore")
    _ = guided
    main()
