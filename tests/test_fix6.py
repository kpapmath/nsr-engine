"""0.13.6: timers, direct LPs, node projection, wasted fits, inline polish, size caps, printed formulas.

* Timers: the per-stage table sums to the wall time within 2% (``other`` is
  under 2%), and the child-search LP seconds of ``discovery_stats_["child_lp"]``
  equal the ``child_search_lp`` row.
* ``throughput.lp_direct``: the step LPs give bitwise the solutions of
  ``scipy.optimize.linprog``; a run with it is identical to the run without.
* ``separation.node_projection="exact"``: the recorded projection equals the
  exact count of the complete tree; ``"current"`` is the 0.13.5 run.
* ``exportable.dead_starts``: the sampled tokens are unchanged, a structure
  that is non-finite at every start spends fewer starts.
* ``exportable.constant_range``: a structure whose fitted constants the export
  refuses exports under the option; with the option off the run is unchanged.
* ``run.inline_polish``: off is the 0.13.5 run; on, past rewards are unchanged
  and a bounded run still ends within the wall limit plus one batch.
* ``run.size_caps``: every episode's node budget is at most its cap, shares are
  honoured within one episode per batch, ``(max_nodes,)`` is the run without
  the option, rewards of a small-cap episode do not depend on larger points.
* ``separation.gap_targets``: budgets inside the front's gaps, within the caps,
  deterministic under ``budget_mode="work"``.
* ``front.print_digits``: printed models re-parsed from text reproduce their
  stored error, plain rounding is never kept when it is worse, the point's own
  expression is unchanged; ``best(use_printed=True)`` selects on them.
"""

from __future__ import annotations

import math
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / "data"))

from nsr_engine.neural_config import NeuralDiscoveryConfig, RunConfig, enable  # noqa: E402
from nsr_engine.pareto import ParetoFront, ParetoPoint  # noqa: E402


def _small(n_iters=4, run=None, **sections):
    from test_throughput import FAST, _small as small

    sections = dict(FAST, **sections)
    return small(n_iters=n_iters, run=RunConfig(budget_mode="work", **(run or {})), **sections)


def _outcome(model, front):
    return ([(p.equation, p.complexity, p.score) for p in front.points],
            [list(t) for t in model.last_trace_.tokens],
            [h["unique"] for h in model.discovery_stats_["history"]])


@pytest.fixture(scope="module")
def baseline():
    model, X, y = _small()
    front = model.fit(X, y)
    return model, front, _outcome(model, front), X, y


# -- configuration ---------------------------------------------------------------------------

def test_new_fields_are_omitted_at_their_defaults_and_validated():
    base = enable("progressive", "separation", separation=dict(node_budget=True),
                  run=dict(budget_mode="work"))
    data = base.to_dict()
    for name in ("inline_polish", "inline_polish_every", "size_caps", "size_cap_shares"):
        assert name not in data["run"]
    for name in ("node_projection", "gap_targets"):
        assert name not in data["separation"]
    on = replace(base, run=replace(base.run, size_caps=(60, 100), inline_polish=0.1)).validate()
    assert on.fingerprint() != base.fingerprint()
    assert NeuralDiscoveryConfig.from_dict(on.to_dict()) == on
    bad = [("run", dict(size_caps=(60, 60))), ("run", dict(size_cap_shares=(1.0,))),
           ("run", dict(inline_polish=1.0)), ("separation", dict(node_projection="psychic")),
           ("front", dict(print_digits=0)), ("separation", dict(gap_targets=0.5, node_budget=False)),
           ("run", dict(size_caps=(60, 100), size_cap_shares=(1.0, -1.0)))]
    for section, fields in bad:
        with pytest.raises(ValueError):
            replace(base, **{section: replace(getattr(base, section), **fields)}).validate()


# -- Stage 1: timers and direct LPs ----------------------------------------------------------

def test_timer_table_sums_to_wall_time_and_child_lp_seconds_agree(baseline):
    model = baseline[0]
    stats = model.discovery_stats_
    table = stats["timers"]["table"]
    wall = table["wall"]
    covered = sum(v for k, v in table.items() if k not in ("wall", "other"))
    assert abs(covered + table["other"] - wall) <= 1e-6 * wall + 0.01
    assert table["other"] <= 0.02 * wall
    child = stats.get("child_lp")
    if child is not None and child["child_lp_calls"]:
        row = table.get("child_search_lp", 0.0)
        assert child["child_lp_seconds"] == pytest.approx(row, rel=0.02, abs=0.05)
        assert child["child_slp_seconds"] >= child["child_lp_seconds"]


def test_direct_lps_equal_linprog_bitwise():
    from scipy.optimize import linprog

    from nsr_engine.relative import _direct_linprog, direct_available

    if not direct_available():
        pytest.skip("this SciPy has no private HiGHS wrapper; lp_direct falls back to linprog")

    rng = np.random.default_rng(1)
    for trial in range(200):
        n, m = int(rng.integers(3, 300)), int(rng.integers(1, 9))
        r = rng.normal(size=n) * 10 ** rng.uniform(-3, 3)
        J = rng.normal(size=(n, m)) * 10 ** rng.uniform(-3, 3, size=m)
        if trial % 7 == 0:
            J[:, 0] = 0.0
        A = np.column_stack((np.vstack((J, -J)), -np.ones(2 * n)))
        b = np.r_[-r, r]
        bounds = ([(None, None)] * m if trial % 3 == 0 else [(-v, v) for v in rng.uniform(0.1, 5, m)]) + [(0, None)]
        options = {"maxiter": 10_000, "time_limit": 60.0, **({"presolve": False} if trial % 2 else {})}
        ref = linprog(np.r_[np.zeros(m), 1.0], A_ub=A, b_ub=b, bounds=bounds, method="highs", options=options)
        x, ok = _direct_linprog(np.r_[np.zeros(m), 1.0], A, b, bounds, options)
        assert ok == ref.success
        assert (x is None and ref.x is None) or np.array_equal(x, ref.x)


def test_direct_lps_do_not_change_the_run(baseline):
    model, X, y = _small(throughput=dict(enabled=True, fit_rows=100, lp_direct=True))
    assert _outcome(model, model.fit(X, y)) == baseline[2]


# -- Stage 2: node projection ----------------------------------------------------------------

def test_exact_projection_records_the_exact_count_of_the_complete_tree(monkeypatch):
    from nsr_engine import guided, node_cost

    seen = []
    original = guided._record_nodes

    def record(engine, entry, projected, exported):
        seen.append((entry.key, projected))
        original(engine, entry, projected, exported)

    monkeypatch.setattr(guided, "_record_nodes", record)
    model, X, y = _small(n_iters=2, separation=dict(node_projection="exact"))
    model.fit(X, y)
    assert seen
    for key, projected in seen:
        exact = node_cost.partial_nodes(tuple(key), ("x0", "x1", "x2"), model.pow_domain)
        if exact is not None:
            assert projected == exact


def test_current_projection_is_the_default_run(baseline):
    model, X, y = _small(separation=dict(node_projection="current"))
    assert _outcome(model, model.fit(X, y)) == baseline[2]


# -- Stage 3: dead structures and constant range ---------------------------------------------

def test_dead_starts_leave_tokens_and_spend_fewer_starts_on_dead_structures(baseline):
    from nsr_engine.freeconst import FitStats, compile_prefix
    from nsr_engine.progressive import Problem, screen

    model, X, y = _small(exportable=dict(enabled=True, dead_starts=True))
    model.fit(X, y)
    assert [list(t) for t in model.last_trace_.tokens] == baseline[2][1]
    # A structure that overflows at every start: exp(exp(exp(C * x))).
    program = compile_prefix(("exp", "exp", "exp", "*", "C", "x0"), features=["x0"])
    arrays = {"x0": np.linspace(50.0, 60.0, 20)}
    starts = [np.array([v]) for v in (1.0, 2.0, 3.0)] * 3
    labels = ["default"] * 3 + ["scaled"] * 3 + ["safe"] * 3
    spent = {}
    for dead in (False, True):
        problem = Problem(program, arrays, np.ones(20), stats=FitStats())
        problem.dead_starts = dead
        with pytest.raises(ValueError):
            screen(problem, starts, iterations=2, labels=labels)
        spent[dead] = problem.stats.extra.get("residual_evaluations", 0)
    assert spent[True] == 3 and spent[False] == 9


def _context(monkeypatch, scale=None, **sections):
    """A finished small fit's search context and cache (captured at the end of the search)."""
    from nsr_engine import guided

    captured = {}
    keep = guided._front_by_size

    def remember(engine, config, points, entries):
        frame = sys._getframe(1)
        captured.update(ctx=frame.f_locals["ctx"], cache=frame.f_locals["cache"])
        return keep(engine, config, points, entries)

    monkeypatch.setattr(guided, "_front_by_size", remember)
    model, X, y = _small(n_iters=1, **sections)
    if scale is not None:
        X = X.assign(a=X["a"] * scale)
    model.fit(X, y)
    return captured["ctx"], model


@pytest.mark.parametrize("on", [False, True])
def test_constant_range_exports_an_overflow_prone_fit_and_off_refuses_it(monkeypatch, on):
    from nsr_engine import guided
    from nsr_engine.progressive import FitState

    ctx, model = _context(monkeypatch, scale=1e-150, exportable=dict(enabled=True, constant_range=on))
    # C1 * (C2 * x0) with x0 near 1e-150: evaluated in this order every value is
    # in float64 range, so the fit's checks pass, but SymPy merges the
    # constants into one 1e400 literal, which the export refuses.
    key = ("*", "C", "*", "C", "x0")
    entry = guided.Entry(key, "fp", 1, model._compile(key))
    entry.state = FitState(np.array([1e200, 1e200]), 0.5,
                           trail=[(0.9, np.array([1.0, 1.0])), (0.7, np.array([2.0, 0.5])),
                                  (0.5, np.array([1e200, 1e200]))])
    if on:
        guided._export_new(ctx, entry)
        assert entry.point is not None and entry.point.complexity == 3
        assert list(entry.state.theta) == [2.0, 0.5]        # the best iterate that exports
        assert ctx.stats.extra["range_recovered"] >= 1
    else:
        with pytest.raises(guided._Rejected, match="serialization_range"):
            guided._export_new(ctx, entry)


def test_constant_range_off_is_the_default_run(baseline):
    model, X, y = _small(exportable=dict(enabled=True, constant_range=False))
    assert _outcome(model, model.fit(X, y)) == baseline[2]


# -- Stage 4: inline polish ------------------------------------------------------------------

def test_inline_polish_keeps_past_rewards_and_polishes_the_archive(baseline):
    model, X, y = _small(n_iters=4, run=dict(inline_polish=0.3, inline_polish_every=2))
    model.fit(X, y)
    stats = model.discovery_stats_
    hist, base = stats["history"], baseline[0].discovery_stats_["history"]
    # Batches before the first inline polish are the run without it.
    assert hist[0]["unique"] == base[0]["unique"] and hist[1]["unique"] == base[1]["unique"]
    assert hist[0]["valid_fraction"] == base[0]["valid_fraction"]
    assert stats["inline_polish"]["events"] == 2 and stats["inline_polish"]["polished"] >= 1
    assert stats["timers"]["table"].get("inline_polish", 0) > 0


def test_inline_polish_off_is_the_default_run(baseline):
    model, X, y = _small(run=dict(inline_polish=0.0))
    assert _outcome(model, model.fit(X, y)) == baseline[2]


def test_bounded_run_with_inline_polish_ends_within_the_wall_limit_plus_one_batch():
    wall = 12.0
    model, X, y = _small(n_iters=500, progressive=dict(max_wall_seconds=wall, polish_reserve=0.3),
                         run=dict(bounded_polish=True, inline_polish=0.2, inline_polish_every=2))
    t0 = time.perf_counter()
    model.fit(X, y)
    elapsed = time.perf_counter() - t0
    stats = model.discovery_stats_
    batch = max(np.diff([0.0] + [h["seconds"] for h in stats["history"]]))
    assert stats["stop_reason"] == "wall_safety"
    assert stats["polish"]["ended_at"] <= wall + batch + 1.0
    assert elapsed <= wall + batch + 5.0


# -- Stage 5: size caps and gap targets ------------------------------------------------------

def test_single_cap_at_max_nodes_is_the_run_without_caps(baseline):
    model, X, y = _small(run=dict(size_caps=(48,)))
    assert _outcome(model, model.fit(X, y)) == baseline[2]


def test_size_caps_budgets_and_shares(monkeypatch):
    from nsr_engine import _guided_policy, guided

    budgets = []
    original = _guided_policy.GuidedPolicy.sample

    def sample(self, size, *args, **kwargs):
        env = args[-1] if args else kwargs.get("env")
        budgets.append(list(env.row_budgets))
        return original(self, size, *args, **kwargs)

    monkeypatch.setattr(_guided_policy.GuidedPolicy, "sample", sample)
    caps, shares = (24, 48), (1.0, 3.0)
    model, X, y = _small(n_iters=3, run=dict(size_caps=caps, size_cap_shares=shares))
    model.fit(X, y)
    for batch in budgets:
        assert set(batch) <= set(caps)
        for cap, share in zip(caps, shares):
            assert abs(batch.count(cap) - share / sum(shares) * len(batch)) < 1
    stats = model.discovery_stats_
    assert stats["size_caps"]["episodes"] == {"24": sum(b.count(24) for b in budgets),
                                              "48": sum(b.count(48) for b in budgets)}
    # Every structure first sampled under the small cap exports within it
    # when its budget held (node-aware budgets), and the apportionment rule:
    assert guided._apportion((0.25, 0.75), 10) == [3, 7]
    assert guided._apportion((1 / 3, 1 / 3, 1 / 3), 10) == [4, 3, 3]


def test_small_cap_rewards_do_not_depend_on_larger_points():
    import torch

    from nsr_engine.guided import _level_advantages

    levels = [0, 0, 0, 1, 1, 1]
    valid = torch.ones(6, dtype=torch.bool)

    def small(other):
        values = torch.tensor([1.0, 2.0, 3.0] + other, dtype=torch.float64)
        return _level_advantages(values, valid, levels)[:3]

    assert torch.equal(small([10.0, 20.0, 30.0]), small([-5.0, 0.0, 7.0]))


def test_gap_targets_are_inside_the_front_gaps_within_the_caps_and_deterministic():
    from nsr_engine.guided import front_gaps

    points = [(5, 1.0), (10, 0.5), (40, 0.1), (45, 0.09), (90, 0.01), (100, 0.2)]
    gaps = front_gaps(points, 60)
    assert all(high <= 60 and high - low >= 2 for _, low, high in gaps)
    assert gaps[0][1:] == (5, 10)          # the steepest drop per node
    runs = []
    for _ in range(2):
        model, X, y = _small(n_iters=4, separation=dict(gap_targets=0.25))
        model.fit(X, y)
        record = model.discovery_stats_["gap_targets"]
        runs.append((record, [list(t) for t in model.last_trace_.tokens]))
        for batch in record["batches"]:
            spans = [(g["low"], g["high"]) for g in batch["gaps"]]
            for b in batch["budgets"]:
                assert any(lo < b < hi for lo, hi in spans) and b <= model.max_nodes
    assert runs[0] == runs[1]


# -- Stage 6: printed formulas ---------------------------------------------------------------

def test_printed_versions_reproduce_their_error_and_leave_the_point(baseline):
    from nsr_engine._expr import eval_sympy_on
    from nsr_engine.front_checks import parse_printed

    model, X, y = _small(front=dict(print_digits=3))
    front = model.fit(X, y)
    reference = {p.equation: p.score for p in baseline[1].points}
    assert {p.equation: p.score for p in front.points} == reference      # points unchanged
    for p in front.points:
        info = p.printed
        assert info is not None and info["digits"] == 3
        expr = parse_printed(info["equation"], X.columns)
        values = eval_sympy_on(expr, X)
        err = float(np.max(np.abs(values / y - 1)))
        assert err == pytest.approx(info["error"], rel=1e-9, abs=1e-12)
        if info["method"] == "plain" and info["sequential_error"] is not None:
            assert info["plain_error"] < info["sequential_error"]
        if info["method"] == "sequential":
            assert info["sequential_error"] <= info["plain_error"]
    best = front.best(model.max_nodes, use_printed=True)
    assert best.printed["error"] == min(p.printed["error"] for p in front.points
                                        if p.printed["nodes"] <= model.max_nodes)
    summary = model.discovery_stats_["front_checks"]["printed"]
    assert summary["points"] == len(front.points)


def test_best_use_printed_needs_printed_versions():
    point = ParetoPoint("x", None, 3, 0.1, score_metric="max_abs_relative")
    with pytest.raises(ValueError):
        ParetoFront([point]).best(10, use_printed=True)
    printed = ParetoPoint("y", None, 4, 0.2, score_metric="max_abs_relative",
                          provenance=dict(printed=dict(equation="y", error=0.05, nodes=4)))
    assert ParetoFront([point, printed]).best(10, use_printed=True) is printed
    assert ParetoFront([point, printed]).best(3, use_printed=True) is None
    assert math.isfinite(printed.printed["error"])


def test_every_new_option_together_runs_and_reports():
    model, X, y = _small(n_iters=4, throughput=dict(enabled=True, fit_rows=100, lp_direct=True),
                         separation=dict(node_projection="exact", gap_targets=0.25),
                         exportable=dict(enabled=True, constant_range=True, dead_starts=True),
                         front=dict(print_digits=4),
                         run=dict(inline_polish=0.1, inline_polish_every=2, size_caps=(24, 48)))
    front = model.fit(X, y)
    stats = model.discovery_stats_
    assert front.points and all(p.printed is not None for p in front.points)
    for key in ("invalid_causes", "size_caps", "gap_targets", "inline_polish"):
        assert key in stats


def test_expression_error_is_inf_for_a_formula_nonfinite_on_a_fitting_row(monkeypatch):
    # 0.13.6 benchmark bug: one printed formula with a pole on a fitting row
    # failed the whole fit ("nonfinite relative residual").
    import sympy as sp

    from nsr_engine.front_checks import expression_error

    ctx, _ = _context(monkeypatch)
    column = ctx.X_raw.columns[0]
    value = float(ctx.X_raw[column].iloc[0])
    pole = 1 / (sp.Symbol(column) - sp.Float(value))
    assert expression_error(ctx, pole) == math.inf
    assert math.isfinite(expression_error(ctx, sp.Float(1.0) + 0 * sp.Symbol(column)))


def test_lp_direct_falls_back_to_linprog_without_the_private_wrapper(monkeypatch):
    from nsr_engine import relative

    monkeypatch.setitem(relative._DIRECT_OK, "ok", False)
    monkeypatch.setitem(relative.LP_DIRECT, "on", True)
    r = np.array([1.0, -2.0, 0.5])
    jac = np.array([[1.0], [2.0], [0.5]])
    from nsr_engine.freeconst import FitStats

    stats = FitStats()
    step = relative._step(r, jac, [(-10.0, 10.0)], np.arange(3), stats)
    assert np.isfinite(step).all() and stats.extra.get("lp_direct_unavailable", 0) >= 1
