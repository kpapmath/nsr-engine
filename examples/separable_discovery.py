"""Learned separable decomposition (0.13) on a synthetic separable target.

    python examples/separable_discovery.py

The target is ``y = exp(ln(u) * cos(w) + 0.3 * v**2 * exp(w))`` on a partial
grid of three inputs: in log space it is rank 2 with the grouping
``{u, w} x {v}`` (or rank 2 over singletons). The script prints the
training-only separability analysis, how often the policy chose LOG_ROOT and
SEPARATE, the validation winner and the decisions behind it. The generator
below is only for this example; nothing in the library knows it.
"""

import numpy as np
import pandas as pd

from nsr_engine import NSREngine
from nsr_engine.neural_config import enable


def data(seed=0):
    rng = np.random.default_rng(seed)
    axes = [np.linspace(0.5, 3, 9), np.linspace(1, 2, 8), np.linspace(-1, 1, 7)]
    X = np.stack(np.meshgrid(*axes, indexing="ij"), -1).reshape(-1, 3)
    X = X[rng.random(len(X)) < 0.85]                      # a partial grid
    y = np.exp(np.log(X[:, 0]) * np.cos(X[:, 2]) + 0.3 * X[:, 1] ** 2 * np.exp(X[:, 2]))
    return pd.DataFrame(X, columns=["u", "v", "w"]), y


def main():
    X, y = data()
    order = np.random.default_rng(1).permutation(len(y))
    train, val = order[: int(0.8 * len(y))], order[int(0.8 * len(y)):]
    config = enable(
        "progressive", "domain", "separation",
        progressive=dict(stage_iterations=(10, 30), stage_fractions=(0.25, 0.1), stage_min=(2, 4)),
        separation=dict(max_rank=2),
    )
    engine = NSREngine(
        discovery_mode="hierarchical", score_metric="max_abs_relative", const_mode="free",
        constant_fit="relative_slp", standardize=False, affine_reward=False, boosting=False,
        max_nodes=60, max_len=48, max_depth=12, search_max_free_consts=21,
        refine_max_free_consts=21, unary_ops=["exp", "log", "sin", "cos", "square"],
        lambda_grid=[0.005], batch_size=24, n_iters=1000, unique_budget=240, max_attempts=1200,
        hidden_dim=32, embed_dim=12, random_state=7, save_front=False, neural_config=config,
    )
    front = engine.fit(X.iloc[train], y[train])
    if not front.points:
        raise RuntimeError(front.empty_reason)

    report = engine.discovery_stats_["separability"]
    print(f"analysis: {report['source']} rows, levels {report['grid']['levels']}, "
          f"{report['grid']['observed_fraction']:.0%} of cells observed")
    for row in report["groupings"]:
        errors = ", ".join(f"R={r}: {row[f'rank{r}']['max_abs_log']:.1e}" for r in (1, 2))
        print(f"  grouping {row['grouping']}: max |ln error| {errors}")
    history = engine.discovery_stats_["history"]
    print("policy: LOG_ROOT rate", [round(h["log_root_rate"], 2) for h in history])
    print("policy: SEPARATE rate", [round(h["separation_rate"], 2) for h in history])

    def validation_error(point):
        from nsr_engine._expr import eval_sympy_on

        p = eval_sympy_on(point.sympy_expr, X.iloc[val])
        return np.inf if p is None else float(np.max(np.abs(p / y[val] - 1)))

    best = min(front.points, key=lambda p: (validation_error(p), p.complexity))
    print(f"winner: {best.complexity} nodes, train E {best.score:.2e}, "
          f"validation E {validation_error(best):.2e}")
    print("  ", best.equation)
    print("   decisions:", best.provenance.get("sampled", "direct generation"))
    print("work:", engine.discovery_report_["actual"]["work"])


if __name__ == "__main__":
    main()
