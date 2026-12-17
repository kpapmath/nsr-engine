"""The 0.12.0 neural discovery options on positive synthetic data.

    python examples/neural_upgrade.py

Shows the baseline, every option enabled at once, the machine-readable
budgets, deterministic replay of the candidate records, and exporting the
validation-selected winner.
"""

import json
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from nsr_engine import NSREngine
from nsr_engine.neural_config import NeuralDiscoveryConfig, enable
from nsr_engine.recorder import load, replay


def engine(config, **extra):
    return NSREngine(
        discovery_mode="hierarchical", score_metric="max_abs_relative",
        const_mode="free", constant_fit="relative_slp", standardize=False,
        affine_reward=False, boosting=False, max_nodes=59, max_len=13, max_depth=6,
        search_max_free_consts=16, refine_max_free_consts=16, lambda_grid=[0.01],
        n_iters=12, batch_size=16, unique_budget=160, max_attempts=320,
        hidden_dim=32, embed_dim=12, random_state=42, save_front=False,
        unary_ops=["exp", "square"], neural_config=config, **extra,
    )


def main():
    rng = np.random.default_rng(42)
    X = pd.DataFrame(rng.uniform(0.5, 2.0, (120, 2)), columns=["u", "v"])
    y = (1.5 + X.u * np.exp(-0.4 * X.v)).to_numpy()
    train, val = np.arange(90), np.arange(90, 120)
    records = Path(tempfile.mkdtemp()) / "candidates.jsonl"

    # Every stage enabled; each can be switched on alone the same way.
    config = enable(
        "recorder", "progressive", "domain", "exploration", "context", "decomposition",
        recorder=dict(path=str(records)),
        progressive=dict(stage_iterations=(10, 30, 100), max_solver_evaluations=200_000),
        domain=dict(normalize=False),
        exploration=dict(novelty_weight=0.1, restarts=1, curriculum=False),
        context=dict(width=16),
    )
    model = engine(config)
    front = model.fit(X.iloc[train], y[train])
    if not front:
        raise RuntimeError(front.empty_reason)

    # Select on validation rows only: max relative error, then size.
    def validation_error(point):
        pred = np.array([float(point.sympy_expr.subs(dict(u=a, v=b)))
                         for a, b in X.iloc[val].to_numpy()])
        return float(np.max(np.abs(pred / y[val] - 1)))

    winner = min(front.points, key=lambda p: (validation_error(p), p.complexity))
    print("winner:", winner.equation)
    print(f"nodes {winner.complexity}, train error {winner.score:.2%}, "
          f"validation error {validation_error(winner):.2%}")
    print("budgets:", json.dumps(model.discovery_report_["actual"], indent=1))
    print("rejections by stage:", model.discovery_stats_["rejections"])

    # Deterministic replay against the same fitting rows.
    header, rows = load(records)
    replayed = replay(rows, X.iloc[train].to_numpy(), y[train], header=header)
    print("replayed", len(replayed), "records; max difference",
          max(abs(r["replayed"] - r["recorded"]) for r in replayed))

    # The 0.11.0 search: neural_config=None (or a config with nothing enabled).
    baseline = engine(None).fit(X.iloc[train], y[train])
    assert NeuralDiscoveryConfig().guided is False
    print("baseline best train error", min(p.score for p in baseline.points))


if __name__ == "__main__":
    main()
