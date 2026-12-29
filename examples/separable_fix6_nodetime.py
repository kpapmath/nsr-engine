"""0.13.6 Stage 1.4 diagnostic: time of SymPy node counts by outcome and kind.

    python examples/separable_fix6_nodetime.py --out FILE.json [--batches 10] [--grid 14k]

Development data only.
"""
from __future__ import annotations

import os

for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_name, "1")
os.environ.setdefault("SYMPY_CACHE_SIZE", "20000")
import argparse, json, sys, time  # noqa: E401,E402
from collections import defaultdict  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from nsr_engine import NSREngine, export_guard, node_cost, run_state  # noqa: E402
from separable_arms import split  # noqa: E402
import separable_fix6_fixture as fixture  # noqa: E402


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True)
    parser.add_argument("--batches", type=int, default=10)
    parser.add_argument("--seed", type=int, default=1101)
    parser.add_argument("--grid", default="14k")
    parser.add_argument("--ops", default="exp,powC")
    parser.add_argument("--set", default="{}")
    args = parser.parse_args()
    torch.set_num_threads(1)
    data = fixture.dataset(args.seed, grid=args.grid)
    train = split(len(data["y"]), args.seed)[0]
    X = pd.DataFrame(data["X"][train], columns=["x0", "x1", "x2"])
    y = data["y"][train]
    calls = defaultdict(lambda: [0, 0.0])
    slow = []
    original = node_cost._sympy_nodes.__wrapped__ if hasattr(node_cost._sympy_nodes, "__wrapped__") else None
    inner = node_cost._sympy_nodes

    def timed(tokens, features, pow_domain, time_limit):
        before = dict(export_guard.REFUSALS)
        t0 = time.perf_counter()
        out = inner(tokens, features, pow_domain, time_limit)
        dt = time.perf_counter() - t0
        reason = next((k for k, v in export_guard.REFUSALS.items() if v != before.get(k, 0)), None)
        kind = "partial" if any(f.startswith("_q") for f in features) else "full"
        key = f"{kind}:{'ok' if out is not None else (reason or 'none')}"
        calls[key][0] += 1
        calls[key][1] += dt
        if dt > 1.0:
            slow.append(dict(seconds=round(dt, 2), key=key, tokens=len(tokens)))
        return out

    node_cost._sympy_nodes = timed
    _ = original
    config = fixture.config("r135", data["description"], **json.loads(args.set))
    model = NSREngine(**fixture.options(args.seed, args.batches, tuple(args.ops.split(","))), neural_config=config)
    model.fit(X, y)
    out = dict(args=vars(args), calls={k: dict(n=v[0], seconds=round(v[1], 2)) for k, v in calls.items()},
               slow=slow[:200], n_slow=len(slow), timers=model.discovery_stats_["timers"]["table"])
    Path(args.out).write_text(json.dumps(run_state._plain(out), indent=1))
    print(json.dumps(out["calls"]), len(slow))


if __name__ == "__main__":
    np.seterr(all="ignore")
    main()
