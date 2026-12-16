"""Small CPU fit on positive synthetic measurements."""

import numpy as np
import pandas as pd

from nsr_engine import NSREngine


def main():
    x = np.random.default_rng(42).uniform(-1, 1, (100, 2))
    X = pd.DataFrame(x, columns=["u", "v"])
    y = 1.5 + np.square(X.u + 0.4 * X.v)

    engine = NSREngine(
        discovery_mode="hierarchical", score_metric="max_abs_relative",
        const_mode="free", constant_fit="relative_slp", standardize=False,
        affine_reward=False, boosting=False, max_nodes=59, max_len=9,
        search_max_free_consts=16, refine_max_free_consts=16,
        lambda_grid=[0.01], n_iters=8, batch_size=12, hidden_dim=32,
        embed_dim=12, random_state=42, save_front=False,
    )
    front = engine.fit(X, y)
    if not front:
        raise RuntimeError(front.empty_reason)
    print(front.to_frame().to_string(index=False))
    best = min(front.points, key=lambda p: p.score)
    print(f"Worst training row {best.worst_row}, error {best.score:.2%}")
    print("Coefficients in prefix order", best.theta)
    print("Provenance", best.provenance)


if __name__ == "__main__":
    main()
