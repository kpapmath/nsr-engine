"""Regenerate ``default_front.json``: the front default settings must reproduce.

Run once against a known-good engine.  ``test_free_constants.py`` refits with
the same settings and asserts the front is identical, which is how "every new
option defaults to off and changes nothing" is checked.

Torch's sampling and float reductions differ across platforms and versions,
so the same seed gives a different front on, say, Linux CI.  The file
therefore records the environment it was made in, and the exact comparison
only runs in a matching one; elsewhere the test is skipped rather than failed.
"""
from __future__ import annotations

import json
import platform
from pathlib import Path

import numpy as np
import pandas as pd

from nsr_engine import NSREngine

HERE = Path(__file__).resolve().parent


def make_data() -> tuple[pd.DataFrame, pd.Series]:
    rng = np.random.default_rng(0)
    X = pd.DataFrame({"x0": rng.uniform(-2, 2, 300), "x1": rng.uniform(-2, 2, 300)})
    y = pd.Series(X["x0"] ** 2 + 0.5 * X["x1"])
    return X, y


ENGINE_KWARGS = dict(
    n_iters=15, n_lambda=2, batch_size=32, max_len=10, hidden_dim=32,
    embed_dim=12, random_state=3, device="cpu", save_front=False,
    boosting_max_rounds=2,
)


def environment() -> dict[str, str]:
    import sympy
    import torch

    return {
        "system": platform.system(),
        "machine": platform.machine(),
        "torch": torch.__version__,
        "numpy": np.__version__,
        "sympy": sympy.__version__,
    }


def fit_front() -> list[dict]:
    X, y = make_data()
    front = NSREngine(**ENGINE_KWARGS).fit(X, y)
    return [
        {"equation": p.equation, "complexity": p.complexity, "score": p.mse}
        for p in sorted(front.points, key=lambda p: (p.complexity, p.equation))
    ]


if __name__ == "__main__":
    out = HERE / "default_front.json"
    payload = {"environment": environment(), "front": fit_front()}
    out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(out.read_text())
