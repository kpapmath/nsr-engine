"""0.13.6 Stage 2.1: projected against exported nodes per structure, by construct.

    python examples/separable_fix6_nodes.py --out FILE.json [--batches 8] [--ops exp,powC]
        [--set '{"separation": {"node_projection": "exact"}}'] [--small]

For every new structure with a node projection: the sampler's running
projection, the exact count of the complete tree with generic constants
(``node_cost.exported_nodes``, what a perfect token-level projection could
know), and the exported count with the fitted constants. The difference
histograms are split by construct (separated or not, LOG root, depth,
operators). ``--small`` uses the small test fixture instead of the
real-sized one.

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
from collections import Counter, defaultdict  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from nsr_engine import NSREngine, guided, node_cost, run_state  # noqa: E402
from separable_arms import split  # noqa: E402

import separable_fix6_fixture as fixture  # noqa: E402


def _depth(tokens, arity):
    best, stack = 0, []
    for t in tokens:
        depth = (stack.pop() if stack else 0) + 1
        best = max(best, depth)
        stack += [depth] * arity.get(t, 0)
    return best


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True)
    parser.add_argument("--batches", type=int, default=8)
    parser.add_argument("--seed", type=int, default=1101)
    parser.add_argument("--ops", default="exp,powC")
    parser.add_argument("--set", default="{}")
    parser.add_argument("--small", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    records = []
    original = guided._record_nodes

    def record(engine, entry, projected, exported):
        original(engine, entry, projected, exported)
        records.append(dict(tokens=list(entry.key), projected=int(projected),
                            exported=None if exported is None else int(exported),
                            reason=entry.reason, sampled=entry.sampled))

    guided._record_nodes = record
    overrides = json.loads(args.set)
    if args.small:
        sys.path.insert(0, str(HERE.parent / "tests"))
        sys.path.insert(0, str(HERE.parent / "tests" / "data"))
        from dataclasses import replace

        from test_throughput import FAST, _small
        model, X, y = _small(n_iters=args.batches, **FAST, run=dict(budget_mode="work"))
        cfg = model.neural_config
        for section, fields in overrides.items():
            cfg = replace(cfg, **{section: replace(getattr(cfg, section), **fields)})
        model.neural_config = cfg.validate()
    else:
        data = fixture.dataset(args.seed)
        train = split(len(data["y"]), args.seed)[0]
        X = pd.DataFrame(data["X"][train], columns=["x0", "x1", "x2"])
        y = data["y"][train]
        config = fixture.config("r135", data["description"], **overrides)
        model = NSREngine(**fixture.options(args.seed, args.batches, tuple(args.ops.split(","))),
                          neural_config=config)
    model.fit(X, y)
    stats = model.discovery_stats_
    features = [f"x{j}" for j in range(X.shape[1])] if not args.small else ["x0", "x1", "x2"]
    features = list(model._guided_features) if hasattr(model, "_guided_features") else features
    arity = {op: 2 for op in model.binary_ops} | {op: 1 for op in model.unary_ops}
    by = defaultdict(Counter)
    rows = []
    for r in records:
        if r["exported"] is None:
            continue
        try:
            generic = node_cost.exported_nodes(tuple(r["tokens"]), tuple(features), model.pow_domain)
        except Exception:
            generic = None
        sep = bool(r["sampled"] and r["sampled"].get("separations"))
        log = bool(r["sampled"] and r["sampled"].get("log_root"))
        ops = "+".join(sorted({t for t in r["tokens"] if t in ("exp", "powC", "log")})) or "none"
        depth = _depth(r["tokens"], arity)
        d = r["exported"] - r["projected"]
        g = None if generic is None else generic - r["projected"]
        e = None if generic is None else r["exported"] - generic
        row = dict(projected=r["projected"], exported=r["exported"], generic=generic, separated=sep,
                   log_root=log, ops=ops, depth=depth, diff=d, generic_minus_projected=g,
                   exported_minus_generic=e)
        rows.append(row)
        for key in (f"separated={sep}", f"log_root={log}", f"ops={ops}", f"depth={min(depth, 12) // 3 * 3}+",
                    "all"):
            c = by[key]
            c["n"] += 1
            c["equal"] += d == 0
            c["below10"] += d <= -10
            c["above10"] += d >= 10
            c["abs"] += abs(d)
            if g is not None:
                c["generic_equal_projected"] += g == 0
                c["exported_equal_generic"] += e == 0
                c["exported_below_generic_10"] += e <= -10
    summary = {k: dict(v, equal_share=v["equal"] / v["n"], below10_share=v["below10"] / v["n"],
                       mean_abs=v["abs"] / v["n"]) for k, v in by.items()}
    out = dict(args=vars(args), summary=summary, rows=rows, nodes=stats.get("nodes"),
               counters={k: v for k, v in (stats.get("separation_counters") or {}).items()
                         if k.startswith(("node_", "min_room"))})
    Path(args.out).write_text(json.dumps(run_state._plain(out), indent=1, default=str))
    print(json.dumps(summary.get("all"), default=str))
    for k in sorted(summary):
        v = summary[k]
        print(f"{k:24s} n={v['n']:4d} equal={v['equal_share']:.2f} below10={v['below10_share']:.2f} "
              f"gen=proj {v.get('generic_equal_projected', 0) / v['n']:.2f} "
              f"exp=gen {v.get('exported_equal_generic', 0) / v['n']:.2f} "
              f"exp<gen-10 {v.get('exported_below_generic_10', 0) / v['n']:.2f}")


if __name__ == "__main__":
    np.seterr(all="ignore")
    main()
