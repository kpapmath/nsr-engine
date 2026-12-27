"""0.13.5: restart on collapse, throughput, bounded polish, front credit, edge-aware choice.

* ``run.restart_on_collapse``: a run forced to collapse (two operators, a
  negative entropy weight, a high learning rate) restarts, keeps every
  structure found before the restart in the front, and continues on the
  remaining batches; with a trigger that never fires the tokens are those of
  the run without the option; under ``budget_mode="work"`` two runs give the
  same tokens.
* Node counts: the fast count's SymPy fallback rate on a fixture corpus of
  policy-sampled trees is below a stated bound, and every fast count equals
  SymPy's.
* ``throughput.export_cache``: re-exporting unchanged constants does not call
  SymPy; the cached result equals a fresh export.
* ``run.bounded_polish``: a run with a wall limit ends within the wall limit
  plus one batch.
* ``separation.front_credit_weight``: off is the 0.13.4 configuration (the
  golden tests of earlier releases); on, the first batch's tokens are
  unchanged and only the rewards differ.
* ``ParetoFront.best(criterion=...)``: the rules, their ties, and determinism.
* ``front.edge_levels`` holds out whole outermost levels; ``round_method
  ="sequential"`` keeps the reported error reproducible.
"""

from __future__ import annotations

import math
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / "data"))

from nsr_engine import node_cost  # noqa: E402
from nsr_engine.neural_config import NeuralDiscoveryConfig, RunConfig, ThroughputConfig, enable  # noqa: E402
from nsr_engine.pareto import ParetoFront, ParetoPoint  # noqa: E402


def _collapsing(n_iters=24, **run):
    from test_separable import engine, planted_grid

    X, y = planted_grid(0.2)
    # One promotion stage, inside the batch: no polish after the search, so
    # the front is the archive itself.
    config = enable("progressive", run=dict(budget_mode="work", **run),
                    progressive=dict(stage_iterations=(10,), stage_fractions=(0.25,), stage_min=(2,)))
    model = engine(config, n_iters=n_iters, batch_size=8, unary_ops=["exp"], binary_ops=["+", "*"],
                   entropy_weight=-0.5, lr=0.05, max_len=12)
    return model, pd.DataFrame(X, columns=["a", "b", "c"]), y


def _tokens(model):
    return [list(t) for t in model.last_trace_.tokens]


# -- configuration ---------------------------------------------------------------------------

def test_new_fields_are_omitted_at_their_defaults_and_validated():
    base = enable("progressive", "separation", separation=dict(node_budget=True),
                  run=dict(budget_mode="work"))
    data = base.to_dict()
    for name in ("restart_on_collapse", "collapse_window", "bounded_polish"):
        assert name not in data["run"]
    assert "front_credit_weight" not in data["separation"]
    on = replace(base, run=replace(base.run, restart_on_collapse=True)).validate()
    assert on.fingerprint() != base.fingerprint()
    assert NeuralDiscoveryConfig.from_dict(on.to_dict()) == on
    fast = replace(base, throughput=ThroughputConfig(enabled=True, export_cache=True)).validate()
    assert NeuralDiscoveryConfig.from_dict(fast.to_dict()) == fast
    assert "export_cache" not in replace(base, throughput=ThroughputConfig(enabled=True)).to_dict()["throughput"]
    with pytest.raises(ValueError):
        replace(base, run=RunConfig(collapse_rate=0.0)).validate()
    with pytest.raises(ValueError):
        enable("separation", separation=dict(front_credit_weight=-1.0))
    with pytest.raises(ValueError):
        NeuralDiscoveryConfig.from_dict(dict(front=dict(round_method="exact")))


# -- Stage 1: restart on collapse ------------------------------------------------------------

def test_forced_collapse_restarts_keeps_the_front_and_uses_the_remaining_budget():
    model, X, y = _collapsing(restart_on_collapse=True, collapse_window=4, collapse_rate=0.2,
                              max_collapse_restarts=2)
    front = model.fit(X, y)
    stats = model.discovery_stats_
    events = stats["collapse_restarts"]
    assert 1 <= len(events) <= 2
    history = stats["history"]
    assert len(history) == 24 and stats["stop_reason"] == "batches"     # the whole budget is used
    first = events[0]
    assert first["rate_before"] < 0.2
    assert first["rate_after"] is not None
    assert history[first["batch"] - 1]["collapse_restart"] == 1
    # Every structure found before the restart is still in the archive: the
    # final front is at least as good as that of the run stopped at the
    # restart (the same tokens up to there).
    assert stats["unique"] > first["unique"]
    prefix, _, _ = _collapsing(n_iters=first["batch"])
    before = prefix.fit(X, y)
    assert min(p.score for p in front.points) <= min(p.score for p in before.points)
    best_before = {p.complexity: p.score for p in before.points}
    for nodes, score in best_before.items():
        assert min(p.score for p in front.points if p.complexity <= nodes) <= score


def test_restart_seed_is_deterministic_and_work_mode_runs_repeat():
    from nsr_engine.guided import _collapse_seed

    assert _collapse_seed(3, 1) == _collapse_seed(3, 1) != _collapse_seed(3, 2)
    runs = []
    for _ in range(2):
        model, X, y = _collapsing(restart_on_collapse=True, collapse_window=4, collapse_rate=0.2)
        front = model.fit(X, y)
        runs.append((_tokens(model), [p.equation for p in front.points],
                     [(e["batch"], e["seed"]) for e in model.discovery_stats_["collapse_restarts"]]))
    assert runs[0] == runs[1]


def test_a_trigger_that_never_fires_leaves_the_tokens_unchanged():
    plain, X, y = _collapsing()
    plain_front = plain.fit(X, y)
    quiet, _, _ = _collapsing(restart_on_collapse=True, collapse_window=1000, collapse_rate=0.01)
    quiet_front = quiet.fit(X, y)
    assert quiet.discovery_stats_["collapse_restarts"] == []
    assert _tokens(plain) == _tokens(quiet)
    assert [p.equation for p in plain_front.points] == [p.equation for p in quiet_front.points]


# -- Stage 2: node counts and the export cache ----------------------------------------------

# The corpus: every distinct tree counted in 4 batches of the brief's
# configuration (exp, powC, log; 19 x 24 x 23 suite h, development seed 1101),
# complete and partial, with SymPy's count (examples/separable_fix5_node_corpus.py).
CORPUS = HERE / "data" / "fix5_node_corpus.json"
FALLBACK_BOUND = 0.55          # with the oracle; 0.61 without it on this corpus


def test_fast_node_counts_with_the_oracle_fall_back_less_and_match_sympy(monkeypatch):
    import json

    from nsr_engine import fast_nodes
    from nsr_engine.export_guard import ExportRefused

    trees = json.loads(CORPUS.read_text())["trees"]
    rates = {}
    for oracle in (False, True):
        monkeypatch.setattr(fast_nodes, "ORACLE", oracle)
        known = fallback = 0
        for tree in trees:
            try:
                fast = fast_nodes.fast_count(tree["tokens"], tree["features"])
            except ExportRefused:
                continue
            if fast is None:
                fallback += 1
                continue
            known += 1
            if tree["sympy"] is not None:
                assert fast == tree["sympy"], " ".join(tree["tokens"])
        rates[oracle] = fallback / (known + fallback)
    assert rates[True] < FALLBACK_BOUND and rates[True] < rates[False], rates


def test_oracle_counts_are_cached_separately_from_plain_counts(monkeypatch):
    from nsr_engine import fast_nodes

    tokens = ("+", "x0", "-", "_q0", "x1")
    plain = node_cost.partial_nodes(tokens, ("x0", "x1"))
    monkeypatch.setattr(fast_nodes, "ORACLE", True)
    assert node_cost.partial_nodes(tokens, ("x0", "x1")) == plain
    info = node_cost._partial_nodes.cache_info()
    assert info.currsize >= 2


def test_export_cache_never_exports_unchanged_constants_again(monkeypatch):
    from test_throughput import _small

    model, X, y = _small(n_iters=2, throughput=dict(enabled=True, fit_rows=100, export_cache=True))
    calls = []
    from nsr_engine import guided

    original = guided.Context.export

    def counted(self, program, theta):
        calls.append((tuple(program.tokens) if hasattr(program, "tokens") else id(program), tuple(theta)))
        return original(self, program, theta)

    monkeypatch.setattr(guided.Context, "export", counted)
    model.fit(X, y)
    assert len(calls) == len(set(calls))          # no (structure, constants) exported twice
    stats = model.discovery_stats_["export_cache"]
    assert stats["misses"] == len(calls)


def test_cached_export_equals_a_fresh_export():
    from test_throughput import _small

    outs = []
    for cache in (False, True):
        model, X, y = _small(n_iters=2, throughput=dict(enabled=True, fit_rows=100, export_cache=cache))
        front = model.fit(X, y)
        outs.append(([(p.equation, p.complexity, p.score) for p in front.points], _tokens(model)))
    assert outs[0] == outs[1]


# -- Stage 3: bounded polish -----------------------------------------------------------------

@pytest.mark.slow
def test_bounded_polish_ends_within_the_wall_limit_plus_one_batch():
    from test_throughput import _small

    wall = 12.0
    model, X, y = _small(n_iters=500, progressive=dict(max_wall_seconds=wall, polish_reserve=0.3),
                         run=RunConfig(budget_mode="work", bounded_polish=True))
    t0 = time.perf_counter()
    model.fit(X, y)
    elapsed = time.perf_counter() - t0
    stats = model.discovery_stats_
    history = stats["history"]
    batch = max(np.diff([0.0] + [h["seconds"] for h in history]))
    assert stats["stop_reason"] == "wall_safety"
    assert history[-1]["seconds"] <= 0.7 * wall + batch + 1.0     # sampling stopped at 1 - reserve
    assert stats["polish"]["bounded"] and stats["polish"]["ended_at"] <= wall + batch + 1.0
    assert elapsed <= wall + batch + 5.0      # setup and the report outside the polish


# -- Stage 4: front credit -------------------------------------------------------------------

def test_front_gains_are_log_improvements_at_the_entrys_size_or_below():
    from nsr_engine.guided import _front_gains

    class E:
        def __init__(self, nodes, error):
            self.point = ParetoPoint("x", None, nodes, error, score_metric="max_abs_relative")

    snapshot = [(5, 0.4), (10, 0.2), (20, 0.1)]
    gains = _front_gains(snapshot, [E(8, 0.1), E(10, 0.3), E(3, 0.2), E(30, 0.05), None], 100, eps=0.0)
    assert gains[0] == pytest.approx(math.log(0.4 / 0.1))     # best within 8 nodes: 0.4
    assert gains[1] == 0.0                                    # no improvement
    assert gains[2] == pytest.approx(math.log(0.4 / 0.2))     # nothing that small: the smallest point
    assert gains[3] == pytest.approx(math.log(0.1 / 0.05))
    assert gains[4] == 0.0
    assert _front_gains([], [E(8, 0.1)], 100) == [0.0]


def test_front_credit_changes_only_the_reward():
    from test_throughput import _small

    runs = []
    for weight in (0.0, 1.0):
        model, X, y = _small(n_iters=2)
        sep = replace(model.neural_config.separation, front_credit_weight=weight)
        model.neural_config = replace(model.neural_config, separation=sep).validate()
        tokens = []
        model.on_iteration = lambda engine, i, metrics: tokens.append([list(t) for t in engine.last_trace_.tokens])
        model.fit(X, y)
        runs.append((tokens, model.discovery_stats_["history"]))
    assert runs[0][0][0] == runs[1][0][0]                    # the first batch is sampled identically
    assert "front_gain_mean" in runs[1][1][0] and "front_gain_mean" not in runs[0][1][0]
    assert runs[1][1][-1]["front_gain_hits"] >= 0


def test_front_by_size_reports_deciles_and_half_and_six_tenths():
    from test_throughput import _small

    model, X, y = _small(n_iters=2)
    model.fit(X, y)
    report = model.discovery_stats_["front_by_size"]
    assert [round(d["fraction"], 1) for d in report["deciles"]] == [k / 10 for k in range(1, 11)]
    assert set(report["best_at"]) == {"0.5", "0.6"}


# -- Stage 5: edge-aware choice --------------------------------------------------------------

def _point(nodes, error, edge=None, tolerance=None):
    prov = {}
    if edge is not None:
        prov["edge"] = dict(score=edge, **({} if tolerance is None else {"tiebreak_tolerance": tolerance}))
    return ParetoPoint(f"f{nodes}", None, nodes, error, score_metric="max_abs_relative", provenance=prov)


def test_best_criteria_and_ties():
    pts = [_point(40, 0.100, 0.30), _point(60, 0.0378, 0.21), _point(55, 0.0390, 0.14),
           _point(90, 0.0377, float("nan")), _point(30, 0.20)]
    front = ParetoFront(pts)
    assert front.best(100).complexity == 90                          # no stored tie-break: lowest error
    assert front.best(100, criterion="error").complexity == 90
    assert front.best(100, criterion="edge").complexity == 55          # lowest edge score; NaN is +inf
    assert front.best(100, criterion="error_then_edge").complexity == 60   # 2% default: 55 is 3.4% worse
    assert front.best(100, criterion="error_then_edge", edge_tolerance=0.05).complexity == 55
    assert front.best(50, criterion="edge").complexity == 40
    assert front.best(35, criterion="edge").complexity == 30            # no edge score inside: lowest error
    assert front.best(10, criterion="edge") is None
    # Equal edge scores: lower error, then fewer nodes.
    tied = ParetoFront([_point(50, 0.1, 0.2), _point(40, 0.1, 0.2), _point(45, 0.09, 0.2)])
    assert tied.best(100, criterion="edge").complexity == 45
    assert all(front.best(100, criterion="edge").complexity == 55 for _ in range(5))
    with pytest.raises(ValueError):
        front.best(100, criterion="edges")
    # The stored 0.13.4 tie-break is unchanged, and edge_tolerance overrides it.
    stored = ParetoFront([_point(60, 0.0378, 0.21, 0.02), _point(55, 0.0390, 0.14, 0.02)])
    assert stored.best(100).complexity == 60
    assert stored.best(100, edge_tolerance=0.05).complexity == 55


def test_edge_levels_hold_out_whole_outer_levels():
    from nsr_engine.front_checks import edge_masks

    grid = np.repeat(np.arange(10.0), 7)
    masks = edge_masks({"x0": grid}, 0.05, levels=2)
    low = next(m for name, side, m in masks if side == "low")
    high = next(m for name, side, m in masks if side == "high")
    assert set(grid[low]) == {0.0, 1.0} and set(grid[high]) == {8.0, 9.0}
    assert edge_masks({"x0": np.repeat(np.arange(4.0), 5)}, 0.05, levels=2) == []


def test_sequential_rounding_reproduces_its_reported_error():
    from test_throughput import _small

    model, X, y = _small(n_iters=2)
    model.neural_config = replace(model.neural_config, front=replace(
        model.neural_config.front, round_digits=3, round_method="sequential")).validate()
    front = model.fit(X, y)
    from nsr_engine._expr import eval_sympy_on

    methods = set()
    for p in front.points:
        info = p.provenance["rounding"]
        methods.add(info["method"])
        if not info["flagged"]:
            pred = eval_sympy_on(p.sympy_expr, X)
            err = float(np.max(np.abs(pred / y - 1)))
            assert err == pytest.approx(p.score, rel=1e-6, abs=1e-12)
    assert methods <= {"plain", "refit", "sequential"}
