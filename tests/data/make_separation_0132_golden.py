"""Write tests/data/separation_0132_golden.json from a 0.13.2 checkout.

    python tests/data/make_separation_0132_golden.py      (at v0.13.2)

Written for 0.13.3, before any 0.13.3 change, at commit 1f8b653 (v0.13.2). With
every 0.13.3 option off, the current code must reproduce:

* child-search samples with every 0.13.2 option of the benchmark ``full`` arm
  (node budgets, selection by nodes, guard, dedupe, cache offers);
* a small fit with the ``full`` options (front, unique structures, work);
* the exported text and node count of a corpus of policy-sampled trees with
  generic constants (``node_cost._export`` and ``exported_nodes``), the
  reference for the bounded export and the fast node count.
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

# The 0.13.2 benchmark `full` arm (examples/separable_fix2_arms.py), on the
# small test fixture.
OPTIONS_0132 = dict(
    child_search=True, child_samples=3, min_child_room=0.1, child_cache_size=3, child_cache_offer=1,
    child_credit_weight=0.5, cp_refine_iterations=20, failed_child_fallback=True, resolve_cache=True,
    head_entropy_floor=0.15, collapse_new_rate=0.1, collapse_batches=2, training_reward="log_ratio",
    node_budget=True, delayed_credit_weight=0.5, delayed_credit_decay=0.9, vp_all=True,
    rank_baseline=True, collapse_cooldown=10, collapse_per_head=True, collapse_give_up=3,
    child_cache_offer_prob=0.5, child_cache_no_repeat=True, log_evidence=True,
    child_select=("loss", "nodes"), child_select_tolerance=0.05, child_constant_guard=1e3,
    child_dedupe=True, cp_refine_method="structured")
SAMPLE_OPTIONS = {k: v for k, v in OPTIONS_0132.items()
                  if k not in ("delayed_credit_weight", "delayed_credit_decay", "rank_baseline",
                               "collapse_cooldown", "collapse_per_head", "collapse_give_up")}

CORPUS_GRAMMARS = {
    "benchmark": dict(binary_ops=["+", "-", "*", "/"],
                      unary_ops=["exp", "log", "sin", "cos", "sqrt", "square"]),
    "downstream": dict(binary_ops=["+", "-", "*", "/"], unary_ops=["exp", "powC", "log"]),
    "wide": dict(binary_ops=["+", "-", "*", "/", "pow"],
                 unary_ops=["exp", "expC", "powC", "log", "sqrt", "square", "reciprocal", "sin"]),
}


def sample():
    policy, make_env, _ = child_setup(**SAMPLE_OPTIONS)
    env = make_env()
    env.max_nodes = 48
    trace = policy.sample(12, 40, 12, 14, torch.Generator().manual_seed(1), env)
    return dict(tokens=[list(k) for k in trace.tokens],
                log_prob=[float(v) for v in trace.log_prob],
                clone_log_prob=[float(v) for v in trace.extra["clone_log_prob"]],
                child_losses=[[float(v) for v in info.child_losses] for info in env.infos])


def fit(unary_ops=None):
    X, y = planted_grid(0.2)
    config = enable("progressive", "domain", "separation",
                    separation=dict(als_iterations=60, table_iterations=10, child_fit_iterations=4,
                                    **OPTIONS_0132),
                    domain=dict(safe_starts=True, stable_export=True),
                    progressive=dict(polish_reserve=0.1, screen_per_constant=0.25, train_promote_every=2))
    extra = {} if unary_ops is None else dict(unary_ops=unary_ops)
    model = engine(config, n_iters=4, batch_size=10, **extra)
    front = model.fit(pd.DataFrame(X, columns=["a", "b", "c"]), y)
    return dict(equations=[p.equation for p in front.points], scores=[p.score for p in front.points],
                unique=model.discovery_stats_["unique"],
                work=model.discovery_report_["actual"]["solver_work"])


def corpus(name, n=600, seeds=(0, 1, 2)):
    """Policy samples (untrained GuidedPolicy) and their exported text and nodes."""
    from nsr_engine._guided_policy import GuidedPolicy
    from nsr_engine.node_cost import _export, exported_nodes

    features = ["x0", "x1", "x2"]
    grammar = CORPUS_GRAMMARS[name]
    lib = engine(**grammar)._library(features, torch.device("cpu"))
    out = []
    for seed in seeds:
        torch.manual_seed(seed)
        policy = GuidedPolicy(lib, 6, 12, False)
        trace = policy.sample(n // len(seeds), 30, 10, 10, torch.Generator().manual_seed(seed))
        for tokens in trace.tokens:
            tokens = list(tokens)
            try:
                text = str(_export(tokens, features, "abs"))
            except Exception as exc:  # recorded as the reason
                text = f"!{type(exc).__name__}"
            out.append(dict(tokens=tokens, nodes=exported_nodes(tokens, features, "abs"), text=text))
    return out


if __name__ == "__main__":
    out = dict(version=nsr_engine.__version__, sample=sample(), fit=fit(),
               fit_downstream=fit(["exp", "powC", "log"]),
               corpus={name: corpus(name) for name in CORPUS_GRAMMARS})
    out["environment"] = {"system": platform.system(), "machine": platform.machine(),
                          "torch": torch.__version__, "numpy": np.__version__}
    json.dump(out, open("tests/data/separation_0132_golden.json", "w"), indent=0)
    print(out["version"], len(out["sample"]["clone_log_prob"]), len(out["fit"]["equations"]),
          out["fit"]["work"], out["fit_downstream"]["work"],
          {k: len(v) for k, v in out["corpus"].items()})
