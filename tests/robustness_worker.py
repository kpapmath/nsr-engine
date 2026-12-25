"""Child process of tests/test_robustness.py: export a list of trees, report timings.

    python tests/robustness_worker.py CASES.json

``CASES.json`` holds ``[{"tokens": [...], "theta": "generic" | float}, ...]``.
For each case it runs the three exports of the search loop and prints one JSON
line per call: ``node_cost.exported_nodes`` (generic constants),
``discovery._export`` and the guided (stable) export, both exact with the
case's constants. The last line is this process's own peak resident memory
and its resident memory after imports and setup, before the first export
(``{"peak_mb": ..., "baseline_mb": ...}``). On Linux that is ``VmHWM``: the ``ru_maxrss`` a parent
reads after ``wait4`` includes the forking parent's high-water mark from before
``exec``, so it measures the test runner, not the worker.
"""

from __future__ import annotations

import json
import os
import sys
import time

for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_name, "1")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from nsr_engine import NSREngine  # noqa: E402
from nsr_engine.discovery import _export as discovery_export  # noqa: E402
from nsr_engine.discovery import prepare  # noqa: E402
from nsr_engine.freeconst import compile_prefix  # noqa: E402
from nsr_engine.guided import Context  # noqa: E402
from nsr_engine.neural_config import enable  # noqa: E402
from nsr_engine.node_cost import exported_nodes, generic_theta  # noqa: E402

FEATURES = ["x0", "x1", "x2"]


def main(path):
    cases = json.load(open(path))
    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.uniform(0.5, 2.0, (40, 3)), columns=FEATURES)
    y = np.exp(X["x0"].to_numpy())
    config = enable("progressive", "domain", domain=dict(stable_export=True))
    engine = NSREngine(score_metric="max_abs_relative", const_mode="free", standardize=False,
                       affine_reward=False, boosting=False, save_front=False, max_nodes=100, neural_config=config,
                       binary_ops=["+", "-", "*", "/", "pow"],
                       unary_ops=["exp", "expC", "powC", "log", "sqrt", "square", "reciprocal"])
    X_, matrix, y_, features = prepare(engine, X, y)
    ctx = Context(engine, config, X_, matrix, y_, features)
    arrays = dict(zip(features, matrix.T))
    baseline = resident_mb()
    for case in cases:
        tokens = tuple(case["tokens"])
        program = compile_prefix(tokens, features=features, pow_domain="abs")
        theta = (generic_theta(program.n_params) if case["theta"] == "generic"
                 else np.full(program.n_params, float(case["theta"])))
        calls = (
            ("exported_nodes", lambda: exported_nodes(tokens, features)),
            ("discovery_export", lambda: discovery_export(program, theta, arrays, X_, y_, 1000)),
            ("guided_export", lambda: ctx.export(program, theta)),
        )
        for name, call in calls:
            started = time.perf_counter()
            try:
                value = call()
                outcome = "ok" if value is not None else "none"
            except Exception as exc:  # noqa: BLE001 - every outcome but a hang is fine
                outcome = f"{type(exc).__name__}: {str(exc)[:60]}"
            print(json.dumps(dict(tokens=" ".join(tokens), theta=case["theta"], call=name,
                                  seconds=time.perf_counter() - started, outcome=outcome)), flush=True)
    return baseline



def _status_mb(field):
    try:
        with open("/proc/self/status") as status:
            for line in status:
                if line.startswith(field + ":"):
                    return int(line.split()[1]) / 2 ** 10
    except OSError:
        pass
    return None


def resident_mb():
    """Current resident memory (Linux); elsewhere the peak so far, which is larger."""
    current = _status_mb("VmRSS")
    return current if current is not None else peak_mb()


def peak_mb():
    peak = _status_mb("VmHWM")
    if peak is not None:
        return peak
    import resource

    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return rss / 2 ** 20 if sys.platform == "darwin" else rss / 2 ** 10


if __name__ == "__main__":
    baseline_mb = main(sys.argv[1])
    print(json.dumps(dict(peak_mb=peak_mb(), baseline_mb=baseline_mb)), flush=True)
