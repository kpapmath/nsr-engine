"""Child search (0.13.1) against 0.13.0 separation on a planted target.

    python examples/separable_child_search.py

The target is log-separable with rank 2 over three singleton groups:

    ln y = 0.3 * sin(u) * v * w + 0.2 * exp(-u)

on a full 10 x 10 x 10 grid, without noise. Both runs get the same solver-work
budget, seed, grammar and caps. The first uses 0.13.0 separation (one sample
per child). The second adds the 0.13.1 options: child search with a cache and
a minimum room, CP refinement, safe starts, stable export and the search-health
options. The script prints each run's validation winner, its held-out maximum
relative error and whether it reaches E <= 1e-4.

Measured on 2026-12-20 (macOS, 1 BLAS thread, as this script sets): 0.13.0
reached E = 0.361 and child search E = 0.034. Neither reached E <= 1e-4. The
search is sensitive to floating-point details: with several BLAS threads the
same settings gave 0.126 and 0.0086. This target was chosen after trying four
(the others, with several BLAS threads: 0.48 vs 0.044, 0.34 vs 0.077 and
1.00 vs 0.98); child search did not recover any of them exactly. It is an illustration, not evidence; see
docs/separable_discovery.md for the pre-registered results.

The generator below is only for this example; nothing in the library knows it.
"""

import os

for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_name, "1")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from nsr_engine import NSREngine  # noqa: E402
from nsr_engine.neural_config import enable  # noqa: E402

CHILD = dict(
    child_search=True, child_samples=4, min_child_room=0.0625, child_search_iterations=24,
    child_cache_size=3, child_cache_offer=1, child_credit_weight=0.5, cp_refine_iterations=100,
    failed_child_fallback=True, resolve_cache=True, head_entropy_floor=0.15,
    collapse_new_rate=0.1, training_reward="log_ratio")


def data():
    axes = [np.linspace(0.5, 2.0, 10), np.linspace(0.0, 2.0, 10), np.linspace(1.0, 3.0, 10)]
    X = np.stack(np.meshgrid(*axes, indexing="ij"), -1).reshape(-1, 3)
    u, v, w = X.T
    y = np.exp(0.3 * np.sin(u) * v * w + 0.2 * np.exp(-u))
    return pd.DataFrame(X, columns=["u", "v", "w"]), y


def run(name, X, y, train, val, work):
    if name == "0.13.0":
        config = enable("progressive", "domain", "separation", separation=dict(max_rank=3),
                        progressive=dict(max_solver_evaluations=work))
    else:
        config = enable("progressive", "domain", "separation",
                        separation=dict(max_rank=3, **CHILD),
                        domain=dict(safe_starts=True, stable_export=True),
                        progressive=dict(polish_reserve=0.1, max_solver_evaluations=work))
    engine = NSREngine(
        discovery_mode="hierarchical", score_metric="max_abs_relative", const_mode="free",
        constant_fit="relative_slp", standardize=False, affine_reward=False, boosting=False,
        max_nodes=100, max_len=80, max_depth=14, search_max_free_consts=35,
        refine_max_free_consts=35, unary_ops=["exp", "log", "sin", "cos", "sqrt", "square"],
        lambda_grid=[0.005], batch_size=16, n_iters=10_000, unique_budget=1200, max_attempts=6000,
        hidden_dim=64, embed_dim=24, random_state=7,
        save_front=False, neural_config=config,
    )
    front = engine.fit(X.iloc[train], y[train])
    if not front.points:
        print(f"{name}: no valid model ({front.empty_reason})")
        return None

    from nsr_engine._expr import eval_sympy_on

    def error(point, rows):
        p = eval_sympy_on(point.sympy_expr, X.iloc[rows])
        return np.inf if p is None else float(np.max(np.abs(p / y[rows] - 1)))

    best = min(front.points, key=lambda p: (error(p, val), p.complexity))
    E = error(best, val)
    print(f"{name}: {best.complexity} nodes, validation E {E:.2e}, "
          f"{'recovered' if E <= 1e-4 else 'not recovered'} (E <= 1e-4)")
    print("   ", best.equation)
    return E


def main(work=150_000):
    X, y = data()
    order = np.random.default_rng(1).permutation(len(y))
    train, val = order[: int(0.8 * len(y))], order[int(0.8 * len(y)):]
    for name in ("0.13.0", "0.13.1 child search"):
        run(name, X, y, train, val, work)


if __name__ == "__main__":
    main()
