"""Node-aware budgets on a planted rank-3 log-separable target (0.13.2).

    python examples/separable_node_budget.py [seed] [batches]

A suite-h target (benchmark generator, never imported by the library):
``y = exp(c0 + sum_{r<=3} lam_r prod_v f_{r,v}(x_v))`` on a full 19 x 24 x 23
grid without noise, whose planted expression has at most 100 exported
nodes. Both runs get the planted rank and grouping (oracle) and the same
batches, so the comparison isolates what happens to large separations:

* ``0.13.1``: child search as released (token budgets only);
* ``0.13.2``: node-aware budgets plus the Stage 2-5 options.

The script reports, per run, how many separated structures were rejected at
the node cap, how many separated structures were exported, and the best
training error E (maximum absolute relative error) of a separated model
within 100 nodes. It prints whether E <= 1e-4 (recovery). It does not
promise recovery: the outcome measured when the example was written is in
``docs/separable_discovery.md``.
"""

import os

for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_name, "1")

import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import pandas as pd  # noqa: E402
import torch  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))

from nsr_engine import NSREngine  # noqa: E402
from nsr_engine.neural_config import enable  # noqa: E402
from separable_fix2_arms import (CHILD_SEPARATION, CREDIT_PROGRESSIVE, CREDIT_SEPARATION,  # noqa: E402
                                 FIX_DOMAIN, FIX_PROGRESSIVE, FIX_SEPARATION, FULL_SEPARATION,
                                 NODES_SEPARATION)
from separable_fix2_generators import make_h  # noqa: E402


def run(version, data, seed, batches):
    desc = data["description"]
    separation = dict(max_rank=3) | FIX_SEPARATION | CHILD_SEPARATION
    progressive = dict(FIX_PROGRESSIVE)
    if version == "0.13.2":
        separation |= NODES_SEPARATION | CREDIT_SEPARATION | FULL_SEPARATION
        progressive |= CREDIT_PROGRESSIVE
    separation["oracle"] = dict(rank=desc["rank"], grouping=desc["grouping"])
    config = enable("progressive", "domain", "separation", separation=separation,
                    domain=dict(FIX_DOMAIN), progressive=progressive)
    model = NSREngine(
        discovery_mode="hierarchical", score_metric="max_abs_relative", constant_fit="relative_slp",
        const_mode="free", standardize=False, affine_reward=False, boosting=False, save_front=False,
        max_nodes=100, max_len=110, max_depth=16, search_max_free_consts=42, refine_max_free_consts=42,
        n_iters=batches, batch_size=16, lambda_grid=[0.005], elite_frac=0.2, lr=1e-3,
        entropy_weight=0.005, reinforce_all_valid=True, reward_epsilon=1e-12, const_fit_max_nfev=13,
        refine_max_nfev=81, const_fit_rows=600, binary_ops=["+", "-", "*", "/"],
        unary_ops=["exp", "log", "sin", "cos", "sqrt", "square"], hidden_dim=64, embed_dim=24,
        random_state=seed, neural_config=config)
    t0 = time.perf_counter()
    front = model.fit(pd.DataFrame(data["X"], columns=["x0", "x1", "x2"]), data["y"])
    seconds = time.perf_counter() - t0
    stats = model.discovery_stats_
    separated = stats.get("separated", {})
    reasons = separated.get("reasons", {})
    points = [p for p in front.points if (p.provenance.get("sampled") or {}).get("separations")]
    best = min(points, key=lambda p: p.score) if points else None
    return dict(version=version, seconds=seconds, separated_unique=separated.get("unique", 0),
                separated_valid=separated.get("valid", 0), separated_node_cap=reasons.get("node_cap", 0),
                best_E=None if best is None else float(best.score),
                best_nodes=None if best is None else best.complexity,
                equation=None if best is None else best.equation)


def main(seed=1, batches=40):
    torch.set_num_threads(1)
    data = make_h(seed, cap=100, levels=[19, 24, 23], coverage=1.0, noise=0.0)
    desc = data["description"]
    print(f"planted (seed {seed}): {desc['planted_nodes']} exported nodes, rank {desc['rank']}")
    for factor in desc["factors"]:
        print("   ", " * ".join(f["text"] for f in factor))
    for version in ("0.13.1", "0.13.2"):
        r = run(version, data, seed, batches)
        recovered = r["best_E"] is not None and r["best_E"] <= 1e-4
        print(f"{version}: {r['seconds']:.0f}s, separated unique {r['separated_unique']}, "
              f"valid {r['separated_valid']}, rejected at the node cap {r['separated_node_cap']}; "
              f"best separated E {r['best_E']} ({r['best_nodes']} nodes), recovered: {recovered}")
        if r["equation"]:
            print("   ", r["equation"][:300])


if __name__ == "__main__":
    args = [int(a) for a in sys.argv[1:]]
    main(*args)
