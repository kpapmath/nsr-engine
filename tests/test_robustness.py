"""0.13.3: bounded export, fast node counts, checkpoints, resume and the memory stop.

* Export of constant chains (``exp``, ``expC``, ``powC``, ``*``, depth <= 8,
  generic constants and +-10) and of mixed trees returns within 2 s and
  allocates under 500 MB above the worker's resident memory after setup
  (reported by the worker itself; ``RLIMIT_AS`` set on Linux).
  In 0.13.2 ``exp(exp(exp(C)))`` with ``C = 20`` ran out of memory in mpmath.
* The fast node count agrees with SymPy on >= 10,000 policy-sampled trees and
  on the child-search samples of the node-budget tests.
* With the new options off, the 0.13.2 fixture (tests/data) is reproduced.
* Checkpoints change nothing; resume gives the tokens of an uninterrupted run;
  the memory stop polishes and returns the front.

Long checks run on request: ``NSR_SOAK=1`` (600 batches, flat seconds per
batch, no export allocation over 500 MB).
"""

from __future__ import annotations

import json
import os
import platform
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / "data"))

from nsr_engine import export_guard, fast_nodes, node_cost, run_state  # noqa: E402
from nsr_engine.export_guard import ExportRefused  # noqa: E402
from nsr_engine.neural_config import NeuralDiscoveryConfig, enable  # noqa: E402

GOLDEN = HERE / "data" / "separation_0132_golden.json"

# -- bounded export, in a child process -----------------------------------------------------

CHAIN_OPS = ("exp", "expC", "powC", "*")
THETAS = ("generic", 10.0, -10.0)


def _chain(op, depth):
    if op == "*":
        return ["*", "C"] * depth + ["C"]
    return [op] * depth + ["C"]


def _cases(op):
    cases = []
    for depth in range(1, 9):
        chain = _chain(op, depth)
        trees = [chain]
        if depth % 2 == 0:
            trees += [["+", "x0"] + chain, ["*", "x0"] + chain, ["exp", "*", "x0"] + chain,
                      ["powC", "+", "x1"] + chain, ["-", "log"] + chain + ["x2"]]
        for tokens in trees:
            cases += [dict(tokens=tokens, theta=theta) for theta in THETAS]
    if op == "exp":
        # Interleaved chains of every kind.
        for depth in (4, 6, 8):
            mixed = (["exp", "powC", "expC", "*", "C"] * depth)[: 2 * depth] + ["C"]
            mixed = _complete(mixed)
            cases += [dict(tokens=mixed, theta=theta) for theta in THETAS]
    return cases


def _complete(tokens):
    from nsr_engine.freeconst import compile_prefix

    out = list(tokens)
    while compile_prefix(tuple(out), features=["x0", "x1", "x2"], pow_domain="abs") is None:
        out.append("C")
    return out


def _run_child(cases, tmp_path, limit_seconds=600):
    path = tmp_path / "cases.json"
    path.write_text(json.dumps(cases))
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(filter(None, [str(HERE.parent / "src"),
                                                                     os.environ.get("PYTHONPATH")])))

    def limits():
        import resource

        resource.setrlimit(resource.RLIMIT_AS, (4 * 2 ** 30, 4 * 2 ** 30))

    proc = subprocess.Popen([sys.executable, str(HERE / "robustness_worker.py"), str(path)],
                            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, env=env,
                            preexec_fn=limits if sys.platform.startswith("linux") else None)
    timer = threading.Timer(limit_seconds, proc.kill)
    timer.start()
    out = proc.stdout.read().decode()
    _, status, usage = os.wait4(proc.pid, 0)
    proc.returncode = status
    timer.cancel()
    rows = [json.loads(line) for line in out.splitlines() if line.startswith("{")]
    # The worker reports its own peak: on Linux the parent's ru_maxrss for a forked
    # child includes this (pytest) process's resident set from before exec.
    own = [r for r in rows if "peak_mb" in r]
    if own:
        peak, baseline = own[-1]["peak_mb"], own[-1]["baseline_mb"]
    else:  # the worker died before reporting
        peak = usage.ru_maxrss / 2 ** 20 if sys.platform == "darwin" else usage.ru_maxrss / 2 ** 10
        baseline = 0.0
    return [r for r in rows if "peak_mb" not in r], status, peak, baseline


@pytest.mark.parametrize("op", CHAIN_OPS)
def test_constant_chain_exports_are_bounded_in_time_and_memory(op, tmp_path):
    cases = _cases(op)
    rows, status, peak, baseline = _run_child(cases, tmp_path)
    assert status == 0, f"worker exited with status {status} (peak {peak:.0f} MB)"
    assert len(rows) == 3 * len(cases)
    slow = [r for r in rows if r["seconds"] > 2.0]
    assert not slow, slow[:5]
    # Bounded export allocation: the peak above the worker's footprint after its
    # imports and setup (torch alone is ~900 MB resident with the default Linux wheel).
    assert peak - baseline < 500, f"peak RSS {peak:.0f} MB, {baseline:.0f} MB before the first export"


def test_the_0132_blowup_is_refused_before_sympy_builds_it():
    from nsr_engine.freeconst import compile_prefix

    program = compile_prefix(("exp", "exp", "exp", "C"), features=["x0"], pow_domain="abs")
    import sympy as sp

    before = export_guard.snapshot()
    started = time.perf_counter()
    with pytest.raises(ExportRefused) as info:
        program.to_sympy(np.array([20.0]), sp.Symbol, sp, exact=True)
    assert time.perf_counter() - started < 0.5
    assert str(info.value) == "serialization_range"
    assert export_guard.since(before) == {"serialization_range": 1}
    # In range, nothing changes: exp(exp(C)) at C = 2 still exports.
    assert program is not None
    small = compile_prefix(("exp", "exp", "C"), features=["x0"], pow_domain="abs")
    value = float(small.to_sympy(np.array([2.0]), sp.Symbol, sp, exact=True))
    assert value == pytest.approx(np.exp(np.exp(2.0)), rel=1e-14)


def test_number_guard_bounds_binary_exponent_and_precision():
    import sympy as sp

    assert export_guard.check_number(sp.Float(1e300)) == sp.Float(1e300)
    with pytest.raises(ExportRefused):
        export_guard.check_number(sp.Float("1e400"))
    with pytest.raises(ExportRefused):
        export_guard.check_number(sp.Float("1.5", 400))
    with pytest.raises(ExportRefused):
        export_guard.check_number(sp.Integer(2) ** 2000)


def test_nonfinite_constant_subtree_is_refused_with_its_reason():
    from nsr_engine.freeconst import compile_prefix

    import sympy as sp

    program = compile_prefix(("log", "-", "C", "C"), features=["x0"], pow_domain="abs")
    # log(|0| + 1e-10) is finite; a pole is not: 1/(C - C).
    pole = compile_prefix(("reciprocal", "-", "C", "C"), features=["x0"], pow_domain="abs")
    assert program.to_sympy(np.array([1.0, 1.0]), sp.Symbol, sp, exact=True) is not None
    with pytest.raises(ExportRefused) as info:
        pole.to_sympy(np.array([1.0, 1.0]), sp.Symbol, sp, exact=True)
    assert str(info.value) in ("serialization_range", "constant_subtree_nonfinite")


# -- fast node count --------------------------------------------------------------------------

PROPERTY_GRAMMARS = {
    "benchmark": dict(binary_ops=["+", "-", "*", "/"],
                      unary_ops=["exp", "log", "sin", "cos", "sqrt", "square"]),
    "downstream": dict(binary_ops=["+", "-", "*", "/"], unary_ops=["exp", "powC", "log"]),
    "wide": dict(binary_ops=["+", "-", "*", "/", "pow"],
                 unary_ops=["exp", "expC", "powC", "log", "sqrt", "square", "reciprocal", "sin", "cos"]),
}


def _policy_trees(grammar, seed, n, max_len):
    from test_separable import engine

    from nsr_engine._guided_policy import GuidedPolicy

    lib = engine(**PROPERTY_GRAMMARS[grammar])._library(["x0", "x1", "x2"], torch.device("cpu"))
    torch.manual_seed(seed)
    policy = GuidedPolicy(lib, 6, 12, False)
    with torch.no_grad():
        for p in policy.parameters():
            p.mul_(1.0 + seed % 4)     # sharper policies reach deeper, longer trees
    trace = policy.sample(n, max_len, 14, 20, torch.Generator().manual_seed(seed))
    return [list(t) for t in trace.tokens]


@pytest.mark.slow
def test_fast_node_count_agrees_with_sympy_on_10000_policy_samples():
    features = ["x0", "x1", "x2"]
    checked = fallback = 0
    mismatches = []
    for grammar in PROPERTY_GRAMMARS:
        for seed in range(4):
            for tokens in _policy_trees(grammar, 500 + seed, 850, 50):
                try:
                    fast = fast_nodes.fast_count(tokens, features)
                except ExportRefused:
                    continue
                if fast is None:
                    fallback += 1
                    continue
                expr = node_cost._export(tokens, features, "abs")
                if expr is None:
                    continue
                checked += 1
                if fast != node_cost._count(expr):
                    mismatches.append((" ".join(tokens), fast, node_cost._count(expr)))
    assert checked + fallback >= 10_000
    assert not mismatches, mismatches[:5]
    assert checked >= 7_000      # the fast path covers most trees


def test_fast_count_falls_back_where_the_printed_size_is_unknown():
    features = ["x0", "x1"]
    # Abs of a product of two complex factors (re of a product): left to SymPy.
    assert fast_nodes.fast_count(["powC", "exp", "*", "x0", "x1"], features) is None
    assert node_cost.exported_nodes(["powC", "exp", "*", "x0", "x1"], features) == node_cost._count(
        node_cost._export(["powC", "exp", "*", "x0", "x1"], features, "abs"))
    # Simple trees are counted without SymPy.
    assert fast_nodes.fast_count(["+", "x0", "*", "C", "x1"], features) == 5


def test_fast_count_agrees_on_the_node_budget_child_search_samples(monkeypatch):
    from make_separation_0132_golden import sample

    node_cost._exported_nodes.cache_clear()
    monkeypatch.setattr(fast_nodes, "CHECK", True)
    monkeypatch.setattr(fast_nodes, "MISMATCHES", [])
    before = dict(node_cost.FAST_STATS)
    sample()
    used = node_cost.FAST_STATS["fast"] - before.get("fast", 0)
    assert used > 0
    assert fast_nodes.MISMATCHES == []


def test_exported_nodes_is_cached_by_token_tuple():
    node_cost._exported_nodes.cache_clear()
    tokens = ["+", "x0", "exp", "*", "C", "x1"]
    first = node_cost.exported_nodes(tokens, ["x0", "x1"])
    second = node_cost.exported_nodes(tuple(tokens), ("x0", "x1"))
    assert first == second
    info = node_cost._exported_nodes.cache_info()
    assert info.hits == 1 and info.maxsize == 100_000


# -- 0.13.2 reproduction ---------------------------------------------------------------------

def _same_environment(golden):
    env = golden["environment"]
    return (env["system"] == platform.system() and env["machine"] == platform.machine()
            and env["torch"] == torch.__version__ and env["numpy"] == np.__version__
            and os.environ.get("OMP_NUM_THREADS") == "1")


# The one corpus tree whose export changes: an intermediate exp(C*1e10) (from
# x0*(1/x0) = 1 inside expC) is out of float64 range, so it is now refused
# before SymPy builds it. Its numeric evaluation overflows on every row, so it
# could never be a valid candidate.
REFUSED_IN_0133 = {
    "- log sin sqrt - square x2 - sqrt - exp x0 + x0 x2 sin powC - x2 x2 log expC reciprocal "
    "log * reciprocal x0 x0",
}


def _export_tokens(tokens, features=("x0", "x1", "x2")):
    """The corpus row of make_separation_0132_golden.corpus for stored tokens."""
    from nsr_engine.node_cost import _export, exported_nodes

    features = list(features)
    try:
        text = str(_export(tokens, features, "abs"))
    except Exception as exc:  # noqa: BLE001 - recorded as the reason, as in the golden
        text = f"!{type(exc).__name__}"
    return dict(tokens=tokens, nodes=exported_nodes(tokens, features, "abs"), text=text)


def test_corpus_export_text_and_nodes_match_0132():
    # Export the stored trees rather than re-sampling them: the policy samples
    # depend on the platform's torch build (checked by the slow test below when
    # the environment matches); export text and node counts must not.
    golden = json.loads(GOLDEN.read_text())
    node_cost._exported_nodes.cache_clear()
    for name, rows in golden["corpus"].items():
        for old in rows:
            new = _export_tokens(list(old["tokens"]))
            key = " ".join(old["tokens"])
            if key in REFUSED_IN_0133:
                assert new["nodes"] is None and new["text"] == "!ExportRefused"
                continue
            if old["text"].startswith("!"):
                # Formerly a failure of another kind; now possibly refused earlier.
                assert new["nodes"] is None
                continue
            assert (new["text"], new["nodes"]) == (old["text"], old["nodes"]), key


@pytest.mark.slow
def test_options_off_reproduce_0132_samples_and_fits():
    from make_separation_0132_golden import fit, sample

    golden = json.loads(GOLDEN.read_text())
    if not _same_environment(golden):
        pytest.skip("golden recorded on another platform or without OMP_NUM_THREADS=1")
    s = sample()
    assert s["tokens"] == golden["sample"]["tokens"]
    np.testing.assert_allclose(s["log_prob"], golden["sample"]["log_prob"], rtol=0, atol=1e-6)
    assert fit() == golden["fit"]
    assert fit(["exp", "powC", "log"]) == golden["fit_downstream"]


# -- run options -----------------------------------------------------------------------------

def _small_model(n_iters=6, **run):
    from make_separation_0132_golden import OPTIONS_0132
    from test_separable import engine, planted_grid

    X, y = planted_grid(0.2)
    config = enable("progressive", "domain", "separation",
                    separation=dict(als_iterations=60, table_iterations=10, child_fit_iterations=4,
                                    **OPTIONS_0132),
                    domain=dict(safe_starts=True, stable_export=True),
                    progressive=dict(polish_reserve=0.1, screen_per_constant=0.25, train_promote_every=2),
                    **({} if not run else dict(run=run)))
    model = engine(config, n_iters=n_iters, batch_size=10, unary_ops=["exp", "powC", "log"])
    return model, pd.DataFrame(X, columns=["a", "b", "c"]), y


def _outcome(model, front):
    return dict(equations=[p.equation for p in front.points], unique=model.discovery_stats_["unique"],
                history=[(h["attempts"], h["unique"], h["valid_fraction"], h["distinct_prefix_rate"])
                         for h in model.discovery_stats_["history"]],
                last=[list(t) for t in model.last_trace_.tokens])


def test_run_section_is_omitted_at_default_and_operational_fields_leave_the_fingerprint():
    base = enable("progressive")
    with_run = enable("progressive", run=dict(checkpoint_path="x.json", checkpoint_every=5,
                                              max_memory_mb=1000.0, debug_export_log="e.log"))
    assert "run" not in base.to_dict()
    assert base.fingerprint() == with_run.fingerprint()
    assert NeuralDiscoveryConfig.from_dict(with_run.to_dict()) == with_run
    assert enable("progressive", run=dict(budget_mode="operations")).fingerprint() != base.fingerprint()
    with pytest.raises(ValueError):
        enable("progressive", run=dict(checkpoint_every=5))
    with pytest.raises(ValueError):
        enable("progressive", run=dict(budget_mode="ticks"))


@pytest.mark.slow
def test_checkpoints_change_nothing_and_resume_reproduces_the_run(tmp_path, monkeypatch):
    model, X, y = _small_model()
    plain = _outcome(model, model.fit(X, y))
    assert model.discovery_stats_["stop_reason"] == "batches"
    assert model.discovery_stats_["peak_rss_mb"] > 0

    path = str(tmp_path / "ck.json")
    saved = {}
    write = run_state.write_checkpoint

    def keep_batch_3(p, readable, state, engine):
        seconds = write(p, readable, state, engine)
        if state is not None and readable["batches"] == 3:
            saved["state"] = Path(p + ".state").read_bytes()
        return seconds

    monkeypatch.setattr(run_state, "write_checkpoint", keep_batch_3)
    model, X, y = _small_model(checkpoint_path=path, checkpoint_every=1)
    assert _outcome(model, model.fit(X, y)) == plain
    readable = json.loads(Path(path).read_text())
    assert readable["final"] and readable["batches"] == 6 and readable["front"]
    assert readable["stop_reason"] == "batches"
    assert model.discovery_stats_["checkpoints"]["count"] == 7

    state = tmp_path / "at3.state"
    state.write_bytes(saved["state"])
    model, X, y = _small_model(resume_from=str(state))
    assert _outcome(model, model.fit(X, y)) == plain
    assert model.discovery_stats_["resumed"]["batches"] == 3


def test_resume_refuses_another_configuration(tmp_path):
    path = str(tmp_path / "ck.json")
    model, X, y = _small_model(n_iters=2, checkpoint_path=path, checkpoint_every=1)
    model.fit(X, y)
    other, X, y = _small_model(n_iters=3, resume_from=path + ".state")
    other.neural_config = enable("progressive", "domain", run=dict(resume_from=path + ".state"))
    with pytest.raises(ValueError, match="another configuration"):
        other.fit(X, y)


def test_memory_stop_polishes_and_returns_the_front(monkeypatch):
    readings = iter([100.0] * 25 + [10.0 ** 6] * 10_000)
    monkeypatch.setattr(run_state, "rss_mb", lambda: next(readings))
    model, X, y = _small_model(n_iters=50, max_memory_mb=1000.0)
    front = model.fit(X, y)
    stats = model.discovery_stats_
    assert stats["stop_reason"] == "memory"
    assert len(stats["history"]) < 50
    assert front.points
    assert stats["memory"]["limit_mb"] == 1000.0
    assert stats["polish"]["seconds"] >= 0


def test_stop_reason_wall_time():
    model, X, y = _small_model(n_iters=1000)
    model.neural_config = enable("progressive", "domain", progressive=dict(max_wall_seconds=3.0))
    model.fit(X, y)
    assert model.discovery_stats_["stop_reason"] == "wall_time"


def test_operation_budget_mode_reproduces_the_wall_mode_run():
    model, X, y = _small_model(n_iters=3)
    wall = _outcome(model, model.fit(X, y))
    model, X, y = _small_model(n_iters=3, budget_mode="operations")
    assert _outcome(model, model.fit(X, y)) == wall
    assert export_guard.MODE["budget"] == "wall"      # restored after the fit


def test_debug_export_log_writes_tokens_before_each_attempt(tmp_path):
    log = tmp_path / "exports.log"
    model, X, y = _small_model(n_iters=1, debug_export_log=str(log))
    model.fit(X, y)
    lines = log.read_text().splitlines()
    assert lines and all("\t" in line for line in lines)
    assert {line.split("\t")[0] for line in lines} <= {"nodes", "guided", "discovery"}
    assert export_guard._DEBUG["handle"] is None


def test_export_refusals_are_reported_per_run():
    model, X, y = _small_model(n_iters=2)
    model.fit(X, y)
    refusals = model.discovery_stats_["export_refusals"]
    assert isinstance(refusals, dict)
    assert set(refusals) <= set(export_guard.REASONS) | {"emergency_timeout"}
    per_batch = sum((h.get("export_refusals") or {}).get(k, 0)
                    for h in model.discovery_stats_["history"] for k in refusals)
    assert per_batch <= sum(refusals.values())


# -- soak --------------------------------------------------------------------------------------

@pytest.mark.slow
@pytest.mark.skipif(not os.environ.get("NSR_SOAK"), reason="about an hour; set NSR_SOAK=1 to run")
def test_soak_600_batches_flat_seconds_and_bounded_memory():
    seconds, rss = [], []

    def watch(engine, iteration, metrics):
        seconds.append(metrics["seconds"])
        rss.append(run_state.rss_mb())

    model, X, y = _small_model(n_iters=600)
    model.on_iteration = watch
    start = run_state.rss_mb()
    model.fit(X, y)
    per_batch = np.diff([0.0] + seconds)
    assert len(per_batch) == 600
    early, late = per_batch[100:200].mean(), per_batch[500:600].mean()
    print(f"soak: {early:.2f}s/batch at 100-200, {late:.2f}s/batch at 500-600, "
          f"rss {start:.0f}->{max(rss):.0f} MB")
    assert late < 1.5 * early + 0.05
    slope = np.polyfit(np.arange(100, 600), per_batch[100:], 1)[0]
    assert slope * 500 < 0.5 * early + 0.05
    assert max(rss) - start < 500
