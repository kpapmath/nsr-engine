"""0.13.5: the fixture corpus of node-count trees (``tests/data/fix5_node_corpus.json``).

    python examples/separable_fix5_node_corpus.py --out tests/data/fix5_node_corpus.json [--batches 4]

Runs the brief's configuration (``separable_fix5_profile``'s ``s12`` arm with
``exp, powC, log``) for a few batches on suite h seed 1101 (a development
seed) and records every distinct tree whose exported nodes were counted,
complete trees and partial trees with ``_q<k>`` placeholders, with SymPy's
count of each. Benchmark tooling only.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

from nsr_engine import NSREngine, node_cost  # noqa: E402
from separable_arms import settings, split  # noqa: E402
from separable_fix2_generators import make_h  # noqa: E402

import separable_fix5_bench as bench  # noqa: E402


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True)
    parser.add_argument("--batches", type=int, default=4)
    parser.add_argument("--seed", type=int, default=1101)
    args = parser.parse_args()
    torch.set_num_threads(1)
    data = make_h(args.seed, cap=100, levels=[19, 24, 23], coverage=0.64)
    train = split(len(data["y"]), args.seed)[0]
    X = pd.DataFrame(data["X"][train], columns=["x0", "x1", "x2"])
    seen = {}
    original = node_cost._nodes

    def recording(tokens, features, pow_domain, time_limit):
        value = original(tokens, features, pow_domain, time_limit)
        seen.setdefault((tuple(tokens), tuple(features)), None)
        return value

    node_cost._nodes = recording
    options = settings(False) | dict(n_iters=args.batches, batch_size=24, const_fit_rows=200,
                                     unique_budget=None, max_attempts=None, random_state=args.seed,
                                     unary_ops=["exp", "powC", "log"])
    NSREngine(**options, neural_config=bench.arm_config("s12", data["description"])).fit(X, data["y"][train])
    node_cost._nodes = original
    rows = []
    for tokens, features in seen:
        ref = node_cost._sympy_nodes(tokens, features, "abs", 10.0)
        holes = sum(1 for t in tokens if t.startswith("_q"))
        rows.append(dict(tokens=list(tokens), features=list(features), sympy=ref, holes=holes))
    Path(args.out).write_text(json.dumps(dict(seed=args.seed, batches=args.batches, trees=rows)))
    print(len(rows), "trees", sum(r["holes"] > 0 for r in rows), "partial")


if __name__ == "__main__":
    np.seterr(all="ignore")
    main()
