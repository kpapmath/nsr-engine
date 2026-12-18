import json, sys
import numpy as np, torch
sys.path.insert(0, "tests")
from test_neural_upgrade import library, ARITY
from nsr_engine._guided_policy import Environment, GuidedPolicy
from nsr_engine.neural_config import enable
from nsr_engine.dataset_encoder import summarize

def case_plain():
    lib = library()
    torch.manual_seed(3)
    p = GuidedPolicy(lib, 8, 16, True)
    t = p.sample(40, 11, 4, 2, torch.Generator().manual_seed(5))
    return t, p.replay(t).log_prob

def case_decomp():
    lib = library(unary=("sin",))
    cfg = enable("decomposition").decomposition
    torch.manual_seed(0)
    p = GuidedPolicy(lib, 6, 12, True, decomposition=cfg, binary_ops=("+", "-", "*", "/"))
    with torch.no_grad():
        p.controller.proj.bias[p.defer + 1:] += 3
    x = np.linspace(0.5, 2, 12)
    env = Environment({"x0": x, "x1": x[::-1].copy()}, 12, ARITY, y=1 + x ** 2,
                      z=np.column_stack([x, x[::-1]]), decomposition=cfg)
    t = p.sample(40, 11, 4, 3, torch.Generator().manual_seed(1), env)
    return t, p.replay(t).log_prob

def case_context():
    lib = library()
    x = np.linspace(0.5, 2, 12)
    m = np.column_stack([x, x[::-1]])
    torch.manual_seed(7)
    p = GuidedPolicy(lib, 6, 12, True, context_width=8, n_features=2)
    p.summary = summarize(m, 1 + x ** 2)
    env = Environment({"x0": m[:, 0], "x1": m[:, 1]}, 12, ARITY, domain_masks=True)
    t = p.sample(40, 11, 4, 2, torch.Generator().manual_seed(2), env)
    return t, p.replay(t).log_prob

out = {}
for name, f in [("plain", case_plain), ("decomposition", case_decomp), ("context", case_context)]:
    t, lp = f()
    out[name] = dict(tokens=[list(k) for k in t.tokens], log_prob=[float(v) for v in t.log_prob],
                     replay=[float(v) for v in lp])
import platform
# Sampling is bit-exact only on the platform and library versions that made it.
out["environment"] = {"system": platform.system(), "machine": platform.machine(),
                      "torch": torch.__version__, "numpy": np.__version__}
json.dump(out, open("tests/data/guided_012_golden.json", "w"))
print({k: sum(len(v["tokens"][i]) for i in range(40)) for k, v in out.items() if k != "environment"})
