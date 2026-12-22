"""Write tests/data/separation_0131_golden.json from a 0.13.1 checkout.

    python tests/data/make_separation_0131_golden.py      (at v0.13.1)

With every 0.13.2 option off, the current code must reproduce these child-search
samples, log-probabilities and a small fit's front (all 0.13.1 options on).
"""
import json
import platform
import sys

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, "tests")
import nsr_engine  # noqa: E402
from test_child_search import child_setup  # noqa: E402
from test_separable import engine, planted_grid  # noqa: E402
from nsr_engine.neural_config import enable  # noqa: E402

OPTIONS_0131 = dict(
    child_search=True, child_samples=3, min_child_room=0.1, child_cache_size=3, child_cache_offer=1,
    child_credit_weight=0.5, cp_refine_iterations=20, failed_child_fallback=True, resolve_cache=True,
    head_entropy_floor=0.15, collapse_new_rate=0.1, collapse_batches=2, training_reward="log_ratio")


def sample():
    policy, make_env, _ = child_setup(cp_refine_iterations=20)
    env = make_env()
    trace = policy.sample(12, 40, 12, 14, torch.Generator().manual_seed(1), env)
    return dict(tokens=[list(k) for k in trace.tokens],
                log_prob=[float(v) for v in trace.log_prob],
                clone_log_prob=[float(v) for v in trace.extra["clone_log_prob"]],
                child_losses=[[float(v) for v in info.child_losses] for info in env.infos])


def fit():
    X, y = planted_grid(0.2)
    config = enable("progressive", "domain", "separation",
                    separation=dict(als_iterations=60, table_iterations=10, child_fit_iterations=4,
                                    **OPTIONS_0131),
                    domain=dict(safe_starts=True, stable_export=True),
                    progressive=dict(polish_reserve=0.1))
    model = engine(config, n_iters=4, batch_size=10)
    front = model.fit(pd.DataFrame(X, columns=["a", "b", "c"]), y)
    return dict(equations=[p.equation for p in front.points], scores=[p.score for p in front.points],
                unique=model.discovery_stats_["unique"],
                work=model.discovery_report_["actual"]["solver_work"])


if __name__ == "__main__":
    out = dict(version=nsr_engine.__version__, sample=sample(), fit=fit())
    out["environment"] = {"system": platform.system(), "machine": platform.machine(),
                          "torch": torch.__version__, "numpy": np.__version__}
    json.dump(out, open("tests/data/separation_0131_golden.json", "w"), indent=0)
    print(out["version"], len(out["sample"]["clone_log_prob"]), len(out["fit"]["equations"]), out["fit"]["work"])
