"""Profile one separated batch, 0.13.1 (child131) against 0.13.2 (full).

    python examples/separable_fix2_profile.py > docs/separable_fix2_runs/profile.txt

Planted rank-3 suite-h target on a full 19x24x23 grid (seed 1101, no noise),
max_len=80, max_nodes=100, one batch of 32 with the oracle rank and grouping
(so that every sample separates). Reports wall seconds of the batch and the
top functions by cumulative time.
"""

import os

for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_name, "1")

import cProfile  # noqa: E402
import io  # noqa: E402
import pstats  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import pandas as pd  # noqa: E402
import torch  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))

from nsr_engine import NSREngine  # noqa: E402
from separable_arms import settings  # noqa: E402
from separable_fix2_arms import config_for  # noqa: E402
from separable_fix2_generators import make_h  # noqa: E402


def main():
    torch.set_num_threads(1)
    data = make_h(1101, cap=100, levels=[19, 24, 23], coverage=1.0, noise=0.0)
    desc = data["description"]
    X = pd.DataFrame(data["X"], columns=["x0", "x1", "x2"])
    for arm in ("child131", "full"):
        config = config_for(arm.replace("full", "full_oracle").replace("child131", "child131"), desc)
        if arm == "child131":
            sep = dict(config.separation.__dict__)
        options = settings(False, 400) | dict(n_iters=1, batch_size=32, random_state=1101)
        if arm == "child131":
            from nsr_engine.neural_config import enable
            from separable_fix_arms import CHILD_SEPARATION, FIX_DOMAIN, FIX_PROGRESSIVE, FIX_SEPARATION

            config = enable("progressive", "domain", "separation",
                            progressive=dict(stage_iterations=(10, 30, 100), stage_fractions=(0.25, 0.1, 0.04),
                                             stage_min=(2, 4, 4)) | FIX_PROGRESSIVE,
                            separation=dict(max_rank=4) | FIX_SEPARATION | CHILD_SEPARATION
                            | dict(oracle=dict(rank=desc["rank"], grouping=desc["grouping"])),
                            domain=dict(FIX_DOMAIN))
        model = NSREngine(**options, neural_config=config)
        profiler = cProfile.Profile()
        t0 = time.perf_counter()
        profiler.enable()
        model.fit(X, data["y"])
        profiler.disable()
        total = time.perf_counter() - t0
        history = model.discovery_stats_["history"]
        counters = model.discovery_stats_.get("separation_counters", {})
        print(f"== {arm}: fit {total:.1f}s, batch {history[0]['seconds']:.1f}s, "
              f"separation rate {history[0].get('separation_rate', 0):.2f}")
        print("   cp_refine:", {k: counters.get(k) for k in ("cp_refine_calls", "cp_refine_seconds", "cp_refine_gain")})
        print("   nodes:", {k: v for k, v in (model.discovery_stats_.get("nodes") or {}).items() if k != "diff"})
        out = io.StringIO()
        pstats.Stats(profiler, stream=out).sort_stats("cumulative").print_stats(28)
        print("\n".join(line for line in out.getvalue().splitlines()[6:] if line.strip()))
        print()


if __name__ == "__main__":
    main()
