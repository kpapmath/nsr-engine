"""0.13.4: throughput, export-first fitting, the work budget mode, size targets, refit.

* The per-stage timer table is reported and, with ``other``, adds up to the
  wall time of the fit (within 5%).
* ``exportable``: a structure whose constant subtree overflows at every start
  is refused before any fit call (no iteration, no LP, no Jacobian); a
  structure that exports is fitted exactly as without the option; line
  search keeps the constants inside the export guard's range.
* ``budget_mode="work"``: the same seed gives the same front under CPU
  contention, and with ``workers=1`` and ``workers=2``.
* ``size_targets``: off, the configuration is the 0.13.3 one (token identity
  with 0.13.3 is the golden test of ``test_robustness``); on, the front has
  points within every budget level.
* ``refit_point``: with the stored configuration, a point that exported in
  the search refits without ``unstable_serialization``; a refit whose export
  fails returns the original point, flagged.
* Planted 3-product recovery at 19 x 24 x 23 and 100 printed nodes
  (``NSR_PLANTED_RECOVERY=1``, as in 0.13.2).
"""

from __future__ import annotations

import multiprocessing as mp
import os
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / "data"))

from nsr_engine import export_guard, refit_point, timers  # noqa: E402
from nsr_engine.freeconst import FitStats, compile_prefix  # noqa: E402
from nsr_engine.neural_config import (ExportableConfig, NeuralDiscoveryConfig, RunConfig,  # noqa: E402
                                      ThroughputConfig, enable)
from nsr_engine.progressive import FitState, Problem, advance, screen  # noqa: E402

FEATURES = ["x0", "x1", "x2"]


def _small(n_iters=3, **sections):
    from test_robustness import _small_model

    model, X, y = _small_model(n_iters=n_iters)
    config = model.neural_config
    model.neural_config = replace(config, **{
        k: (replace(getattr(config, k), **v) if isinstance(v, dict) else v) for k, v in sections.items()
    }).validate()
    return model, X, y


def _front(model, front):
    return ([(p.equation, p.complexity, p.score) for p in front.points],
            [list(t) for t in model.last_trace_.tokens])


FAST = dict(throughput=ThroughputConfig(enabled=True, fit_rows=100),
            exportable=ExportableConfig(enabled=True))


# -- configuration ---------------------------------------------------------------------------

def test_new_sections_are_omitted_at_their_defaults():
    base = enable("progressive", "separation", separation=dict(node_budget=True))
    data = base.to_dict()
    assert "throughput" not in data and "exportable" not in data
    assert "size_targets" not in data["separation"]
    assert "run" not in data
    same = replace(base, run=RunConfig(workers=4))
    assert same.fingerprint() == base.fingerprint()          # workers never changes the search
    assert replace(base, run=RunConfig(budget_mode="work")).fingerprint() != base.fingerprint()
    sized = replace(base, separation=replace(base.separation, size_targets=(0.4, 1.0))).validate()
    assert NeuralDiscoveryConfig.from_dict(sized.to_dict()) == sized
    with pytest.raises(ValueError):
        replace(base, run=RunConfig(workers=2)).validate()   # workers needs the throughput path
    with pytest.raises(ValueError):
        enable("progressive", "separation", separation=dict(size_targets=(0.5,)))  # needs node_budget


# -- timers ----------------------------------------------------------------------------------

def test_timer_table_is_reported_and_adds_up_to_the_wall_time():
    model, X, y = _small(n_iters=2)
    t0 = time.perf_counter()
    model.fit(X, y)
    wall = time.perf_counter() - t0
    table = model.discovery_stats_["timers"]["table"]
    covered = sum(v for k, v in table.items() if k != "wall")
    assert abs(covered - table["wall"]) <= 0.05 * table["wall"] + 1e-3
    assert table["wall"] <= wall
    for row in ("sampling", "fit_lp", "export", "polish"):
        assert row in table, table
    assert table["other"] <= 0.05 * table["wall"] + 0.5
    for batch in model.discovery_stats_["history"]:
        assert batch["timers"] and batch["cpu_seconds"] > 0


def test_timers_charge_nested_sections_exclusively():
    timers.TIMERS.reset()
    with timers.section("a"):
        time.sleep(0.02)
        with timers.section("b"):
            time.sleep(0.03)
    seconds = timers.TIMERS.snapshot()
    assert set(seconds) == {"a", "a/b"}
    assert 0.015 < seconds["a"] < 0.05 and 0.025 < seconds["a/b"] < 0.08
    timers.unwind(0)


# -- subtree cache ---------------------------------------------------------------------------

@pytest.mark.parametrize("tokens", [
    ["+", "*", "C", "exp", "x0", "*", "C", "*", "x1", "x2"],
    ["/", "+", "C", "square", "-", "x0", "x1", "+", "powC", "x2", "log", "*", "x0", "x1"],
    ["-", "*", "C", "sin", "/", "x0", "x1", "expC", "+", "x2", "x0"],
    ["*", "x0", "x1"],
])
def test_parameter_free_subtree_cache_is_bit_identical(tokens):
    rng = np.random.default_rng(3)
    arrays = {k: rng.uniform(0.5, 2, 300) for k in FEATURES}
    program = compile_prefix(tuple(tokens), features=FEATURES)
    assert program is not None
    fixed: dict = {}
    for _ in range(3):
        theta = rng.normal(size=program.n_params)
        plain = program.evaluate(arrays, theta, 300)
        cached = program.evaluate(arrays, theta, 300, fixed=fixed)
        assert plain.tobytes() == cached.tobytes()
        if program.n_params:
            v0, j0 = program.evaluate_jac(arrays, theta, 300)
            v1, j1 = program.evaluate_jac(arrays, theta, 300, fixed=fixed)
            assert np.asarray(v0).tobytes() == np.asarray(v1).tobytes() and j0.tobytes() == j1.tobytes()


# -- exportable ------------------------------------------------------------------------------

def _problem(tokens, n=60, seed=0, checks=True, target=None):
    rng = np.random.default_rng(seed)
    arrays = {k: rng.uniform(1, 2, n) for k in FEATURES}
    program = compile_prefix(tuple(tokens), features=FEATURES)
    y = target(arrays) if target is not None else arrays["x0"] * 2.0
    problem = Problem(program, arrays, y, stats=FitStats())
    problem.range_checks = checks
    return program, problem


def test_overflowing_constant_subtree_is_refused_before_any_fit_call():
    # x0 + C / ((C^2)^2)^2 at C ~ 1e154: the float evaluation absorbs the
    # overflow (1 / inf = 0) so the rows are finite, but the constant subtree
    # overflows, which the export refuses (serialization_range).
    tokens = ["+", "x0", "/", "C", "square", "square", "square", "C"]
    _, problem = _problem(tokens)
    starts = [np.array([1.0, 1e154]), np.array([2.0, 1e200]), np.array([-1.0, 1e300])]
    assert all(np.isfinite(problem.loss(s)) for s in starts)        # the old path would fit them
    before = dict(problem.stats.extra)
    with pytest.raises(ValueError, match="serialization_range"):
        screen(problem, starts, iterations=5, multistart=2, ls_nfev=10)
    extra = problem.stats.extra
    for key in ("iterations", "lp_calls", "jacobian_evaluations", "ls_calls"):
        assert extra.get(key, 0) == before.get(key, 0), key
    assert extra["range_starts"] == 3
    # Without the checks the same starts are fitted.
    _, loose = _problem(tokens, checks=False)
    screen(loose, starts, iterations=5)
    assert loose.stats.extra.get("iterations", 0) > 0


def test_checks_do_not_change_the_fit_of_an_exportable_structure():
    tokens = ["+", "*", "C", "x0", "*", "C", "exp", "*", "C", "x1"]
    starts = [np.array([1.0, 0.5, 0.3]), np.array([2.0, -1.0, 0.1])]
    out = []
    for checks in (False, True):
        _, problem = _problem(tokens, checks=checks,
                              target=lambda a: 1.5 * a["x0"] + 0.2 * np.exp(0.7 * a["x1"]))
        state, report = screen(problem, starts, iterations=8, multistart=2, ls_nfev=10)
        state = advance(problem, state, 20)
        out.append((state.theta.tobytes(), state.loss, report["winner"]))
    assert out[0] == out[1]


def test_line_search_never_accepts_constants_outside_the_range():
    # The fit wants C ~ 13.6; a stand-in range check refusing C > 8 must keep
    # every accepted step inside (the projection is the line search's
    # feasibility test), and the refused trials are counted.
    tokens = ["+", "x0", "/", "x1", "square", "square", "square", "C"]
    target = lambda a: a["x0"] + 1e-9 * 0  # noqa: E731
    _, free = _problem(tokens, checks=False, target=target)
    unconstrained = advance(free, FitState(np.array([2.0]), free.loss(np.array([2.0]))), 80)
    assert unconstrained.theta[0] > 8
    _, problem = _problem(tokens, target=target)
    problem.refused = lambda theta: "serialization_range" if abs(theta[0]) > 8 else None
    state = advance(problem, FitState(np.array([2.0]), problem.loss(np.array([2.0]))), 80)
    assert abs(state.theta[0]) <= 8
    assert problem.stats.extra["range_trials"] > 0
    assert state.loss >= unconstrained.loss


def test_invalid_starts_of_one_family_are_cut_after_k():
    _, problem = _problem(["+", "x0", "/", "x1", "C"])
    problem.max_invalid_starts = 3
    bad = [np.array([0.0])] * 5          # x1 / 0: invalid
    good = [np.array([1.0])]
    state, report = screen(problem, bad + good, iterations=2, labels=["default"] * 5 + ["safe"])
    assert report["invalid_starts"] == 3 and report["skipped_starts"] == 2
    assert report["winner"] == "safe"


# -- work budget mode, workers ---------------------------------------------------------------

def _busy(seconds, stop):
    end = time.time() + seconds
    while time.time() < end and not stop.is_set():
        sum(i * i for i in range(10_000))


def test_work_mode_gives_the_same_front_under_cpu_contention():
    run = RunConfig(budget_mode="work")
    model, X, y = _small(n_iters=3, run=run, **FAST)
    quiet = _front(model, model.fit(X, y))
    ctx = mp.get_context("spawn")
    stop = ctx.Event()
    hogs = [ctx.Process(target=_busy, args=(600, stop)) for _ in range(max(2, os.cpu_count() or 2))]
    for h in hogs:
        h.start()
    try:
        model, X, y = _small(n_iters=3, run=run, **FAST)
        busy = _front(model, model.fit(X, y))
    finally:
        stop.set()
        for h in hogs:
            h.join(10)
    assert busy == quiet


def test_workers_do_not_change_the_search():
    out = []
    for workers in (1, 2):
        model, X, y = _small(n_iters=3, run=RunConfig(budget_mode="work", workers=workers), **FAST)
        front = model.fit(X, y)
        out.append((_front(model, front), {k: v for k, v in model.const_fit_stats_.extra.items()}))
    assert out[0] == out[1]


def test_work_mode_wall_limit_is_a_safety_stop_between_batches():
    model, X, y = _small(n_iters=50, run=RunConfig(budget_mode="work"),
                         progressive=dict(max_wall_seconds=1e-3), **FAST)
    model.fit(X, y)
    stats = model.discovery_stats_
    assert stats["stop_reason"] == "wall_safety"
    assert len(stats["history"]) <= 1


# -- size targets ----------------------------------------------------------------------------

def test_size_targets_give_front_points_within_every_level():
    levels = (0.4, 0.6, 0.8, 1.0)
    model, X, y = _small(n_iters=6, separation=dict(size_targets=levels), **FAST)
    model.fit(X, y)
    report = model.discovery_stats_["front_by_size"]["levels"]
    assert [r["fraction"] for r in report] == list(levels)
    for row in report:
        assert row["sampled"] > 0 and row["front_points"] > 0, report
    sizes = [r["mean_nodes"] for r in report if r["mean_nodes"] is not None]
    assert sizes[0] < sizes[-1]      # small budgets sample smaller structures


def test_size_targets_off_keeps_the_0133_policy():
    from nsr_engine._guided_policy import GuidedPolicy  # noqa: F401

    model, X, y = _small(n_iters=1)
    model.fit(X, y)
    assert model.policy_.size_embed is None
    assert "size_targets" not in model.neural_config.to_dict()["separation"]


# -- refit -----------------------------------------------------------------------------------

def test_refit_with_the_stored_config_never_fails_on_a_point_that_exported():
    model, X, y = _small(n_iters=3)
    front = model.fit(X, y)
    assert front.points
    for point in front.points:
        record = point.provenance["search"]
        assert record["config_fingerprint"] == model.neural_config.fingerprint()
        refit = refit_point(point, X, y, iterations=20)
        assert refit.provenance["refit"]["status"] == "ok", refit.provenance["refit"]
        assert refit.score <= point.score * (1 + 1e-9) + 1e-12
        assert refit.provenance["refit"]["search_config"]
    again = model.refit_point(front.points[-1], X, y, iterations=5)
    assert again.provenance["refit"]["status"] == "ok"


def test_failed_refit_returns_the_original_point_flagged():
    model, X, y = _small(n_iters=3)
    front = model.fit(X, y)
    point = front.points[-1]
    tight = replace(model.neural_config, domain=replace(model.neural_config.domain, stable_export=False))
    # Force a failing export: a node cap below the point's size.
    record = dict(point.provenance["search"])
    record["engine"] = dict(record["engine"], max_nodes=max(1, point.complexity - 1))
    small = replace(point, provenance=dict(point.provenance, search=record))
    out = refit_point(small, X, y, iterations=5, config=tight)
    assert out.provenance["refit"]["status"] == "export_failed"
    assert out.equation == point.equation and out.theta == point.theta and out.score == point.score


def test_saved_front_keeps_the_search_record(tmp_path):
    import json

    model, X, y = _small(n_iters=2)
    front = model.fit(X, y)
    frame = front.to_save_frame()
    record = json.loads(frame["provenance"].iloc[0])["search"]
    assert NeuralDiscoveryConfig.from_dict(record["config"]).fingerprint() == model.neural_config.fingerprint()


# -- front checks (Stage 4b) -----------------------------------------------------------------

def _with_front(**front):
    from nsr_engine.neural_config import FrontConfig

    model, X, y = _small(n_iters=3)
    model.neural_config = replace(model.neural_config, front=FrontConfig(**front)).validate()
    return model, X, y


def test_front_checks_off_keep_the_config_and_its_fingerprint():
    from nsr_engine.neural_config import FrontConfig

    base = enable("progressive")
    assert "front" not in base.to_dict()
    with pytest.raises(ValueError):
        replace(base, front=FrontConfig(edge_tiebreak=True)).validate()     # needs edge_check
    assert replace(base, front=FrontConfig(round_digits=3)).fingerprint() != base.fingerprint()


def test_edge_check_leaves_the_search_unchanged_and_only_reorders_ties():
    model, X, y = _small(n_iters=3)
    plain = model.fit(X, y)
    reference = _front(model, plain)
    model, X, y = _with_front(edge_check=True, edge_tiebreak=True, edge_tolerance=0.02)
    front = model.fit(X, y)
    assert _front(model, front) == reference                     # same tokens, same front
    for point in front.points:
        edge = point.provenance["edge"]
        assert set(edge["by_edge"]) and edge["score"] == max(edge["by_edge"].values())
    for cap in (None, 10, 25, 100):
        top = plain.best(cap)
        chosen = front.best(cap)
        if top is None:
            assert chosen is None
            continue
        assert chosen.score <= top.score + abs(top.score) * 0.02 + 1e-15
        tied = [p for p in front.points if (cap is None or p.complexity <= cap)
                and p.score <= top.score + abs(top.score) * 0.02 + 1e-15]
        assert chosen.provenance["edge"]["score"] == min(p.provenance["edge"]["score"] for p in tied)
    summary = model.discovery_stats_["front_checks"]
    assert summary["edge"]["edges"] > 0


def test_edge_masks_hold_out_whole_outer_levels():
    from nsr_engine.front_checks import edge_masks

    grid = np.repeat(np.arange(23.0), 10)
    masks = edge_masks({"x0": grid}, 0.05)
    assert [(m[0], m[1], int(m[2].sum())) for m in masks] == [("x0", "low", 20), ("x0", "high", 20)]
    assert set(grid[masks[1][2]]) == {21.0, 22.0}                # the two highest levels


def test_rounded_constants_reproduce_the_reported_error_within_tolerance():
    import sympy as sp

    from nsr_engine._expr import eval_sympy_on

    model, X, y = _with_front(round_digits=3, round_tolerance=0.02)
    front = model.fit(X, y)
    summary = model.discovery_stats_["front_checks"]["rounding"]
    assert summary["points"] == len(front.points)
    for point in front.points:
        info = point.provenance["rounding"]
        values = np.asarray(eval_sympy_on(point.sympy_expr, X), dtype=np.float64)
        error = float(np.max(np.abs(values / np.asarray(y) - 1)))
        if info["flagged"]:
            assert point.score == info["error_before"]           # kept unrounded
            continue
        assert error == pytest.approx(point.score, rel=1e-9, abs=1e-12)
        assert point.score <= info["error_before"] * 1.02 + 1e-15
        for f in point.sympy_expr.atoms(sp.Float):
            assert float(f) == float(f"{float(f):.3g}")         # 3 significant digits


# -- planted recovery (slow) -----------------------------------------------------------------

RECOVERY_SEEDS_0134 = (1, 2, 3, 4, 5)


def recovery_run_0134(seed, batches=60):
    """The 0.13.2 planted rank-3 recovery run with the 0.13.4 options on."""
    from test_node_budget import recovery_run_0132  # noqa: F401  (same settings, below)
    sys.path.insert(0, str(ROOT / "examples"))
    from separable_fix2_arms import (CHILD_SEPARATION, CREDIT_PROGRESSIVE, CREDIT_SEPARATION,
                                     FIX_DOMAIN, FIX_PROGRESSIVE, FIX_SEPARATION, FULL_SEPARATION,
                                     NODES_SEPARATION)
    from separable_fix2_generators import make_h

    import torch

    from nsr_engine import NSREngine

    torch.set_num_threads(1)
    data = make_h(seed, cap=100, levels=[19, 24, 23], coverage=1.0, noise=0.0)
    grouping = data["description"]["grouping"]
    separation = (dict(max_rank=3) | FIX_SEPARATION | CHILD_SEPARATION | NODES_SEPARATION | CREDIT_SEPARATION
                  | FULL_SEPARATION | dict(oracle=dict(rank=3, grouping=grouping),
                                           size_targets=(0.4, 0.6, 0.8, 1.0)))
    config = enable("progressive", "domain", "separation", separation=separation, domain=dict(FIX_DOMAIN),
                    progressive=FIX_PROGRESSIVE | CREDIT_PROGRESSIVE,
                    throughput=dict(enabled=True, lp_presolve=False), exportable=dict(enabled=True),
                    run=dict(budget_mode="work"))
    model = NSREngine(
        discovery_mode="hierarchical", score_metric="max_abs_relative", constant_fit="relative_slp",
        const_mode="free", standardize=False, affine_reward=False, boosting=False, save_front=False,
        max_nodes=100, max_len=110, max_depth=16, search_max_free_consts=42, refine_max_free_consts=42,
        n_iters=batches, batch_size=16, lambda_grid=[0.005], elite_frac=0.2, lr=1e-3,
        entropy_weight=0.005, reinforce_all_valid=True, reward_epsilon=1e-12, const_fit_max_nfev=13,
        refine_max_nfev=81, const_fit_rows=600, binary_ops=["+", "-", "*", "/"],
        unary_ops=["exp", "log", "sin", "cos", "sqrt", "square"], hidden_dim=64, embed_dim=24,
        random_state=seed, neural_config=config)
    X = pd.DataFrame(data["X"], columns=FEATURES)
    front = model.fit(X, data["y"])
    best = min(front.points, key=lambda p: p.score)
    return dict(seed=seed, E=float(best.score), nodes=best.complexity, equation=best.equation,
                planted_nodes=data["description"]["planted_nodes"])


@pytest.mark.slow
@pytest.mark.skipif(not os.environ.get("NSR_PLANTED_RECOVERY"),
                    reason="about 100 minutes on 4 cores; set NSR_PLANTED_RECOVERY=1 to run")
@pytest.mark.xfail(strict=False, reason="0/5 in 0.13.2 at these settings; see docs/separable_discovery.md")
def test_0134_options_recover_a_planted_rank3_target_within_100_nodes():
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        os.environ.setdefault(name, "1")
    with mp.get_context("spawn").Pool(min(4, len(RECOVERY_SEEDS_0134))) as pool:
        results = pool.map(recovery_run_0134, RECOVERY_SEEDS_0134)
    recovered = [r for r in results if r["E"] <= 1e-4]
    print("planted recovery 0.13.4:", f"{len(recovered)}/{len(results)}",
          [(r["seed"], f"{r['E']:.2e}", r["nodes"]) for r in results])
    assert recovered, results
