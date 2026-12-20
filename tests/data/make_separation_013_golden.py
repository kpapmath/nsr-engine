"""Write tests/data/separation_013_golden.json from a 0.13.0 checkout.

    PYTHONPATH=<0.13.0 checkout>/src python tests/data/make_separation_013_golden.py

With every 0.13.1 option off, the current code must reproduce these samples,
log-probabilities and a small fit's front token for token.
"""
import json
import platform
import sys

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, "tests")
import nsr_engine  # noqa: E402
from test_separable import engine, planted_grid, separation_setup  # noqa: E402
from nsr_engine.neural_config import enable  # noqa: E402

out = dict(version=nsr_engine.__version__)
policy, make_env, arrays, y = separation_setup()
env = make_env()
trace = policy.sample(12, 40, 12, 14, torch.Generator().manual_seed(1), env)
out["sample"] = dict(tokens=[list(k) for k in trace.tokens],
                     log_prob=[float(v) for v in trace.log_prob],
                     replay=[float(v) for v in policy.replay(trace).log_prob],
                     child_losses=[[float(v) for v in info.child_losses] for info in env.infos],
                     hints=[sorted((int(k), float(v)) for k, v in info.theta_hints.items())
                            for info in env.infos])
X, yy = planted_grid(0.2)
frame = pd.DataFrame(X, columns=["a", "b", "c"])
config = enable("progressive", "domain", "separation",
                separation=dict(als_iterations=60, table_iterations=10, child_fit_iterations=4))
model = engine(config, n_iters=3, batch_size=10)
front = model.fit(frame, yy)
out["fit"] = dict(equations=[p.equation for p in front.points], scores=[p.score for p in front.points],
                  unique=model.discovery_stats_["unique"], valid=model.discovery_stats_["valid_unique"],
                  work=model.discovery_report_["actual"]["solver_work"])
out["environment"] = {"system": platform.system(), "machine": platform.machine(),
                      "torch": torch.__version__, "numpy": np.__version__}
json.dump(out, open("tests/data/separation_013_golden.json", "w"), indent=0)
print(out["version"], len(out["fit"]["equations"]), out["fit"]["unique"], out["fit"]["work"])
