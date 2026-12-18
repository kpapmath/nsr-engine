"""Deterministic contracts for neural proposals, minimax fitting and evaluation."""

from pathlib import Path
from types import SimpleNamespace
import runpy

import numpy as np
import pandas as pd
import pytest
import torch

sp = pytest.importorskip("sympy")
optimize = pytest.importorskip("scipy.optimize")

from nsr_engine import NSREngine, ParetoPoint, optimize_front
from nsr_engine._expr import eval_sympy_on
from nsr_engine._neural_policy import PrefixPolicy
from nsr_engine.discovery import _archive, _export, _update, node_count
from nsr_engine.engine import _metric_from_residuals, _OOCExpr
from nsr_engine.freeconst import FitStats, compile_prefix, count_params, fit_theta
from nsr_engine.relative import signed_relative


def engine(**kwargs):
    options = dict(discovery_mode="hierarchical", const_mode="free", standardize=False,
                   affine_reward=False, boosting=False, score_metric="max_abs_relative",
                   save_front=False, n_iters=2, batch_size=12, max_len=7, max_nodes=15,
                   hidden_dim=12, embed_dim=5, random_state=9, const_fit_max_nfev=9,
                   refine_max_nfev=21)
    return NSREngine(**(options | kwargs))


def solve(tokens, x, y, starts, **kwargs):
    return fit_theta(compile_prefix(tokens), {"x": np.array(x)}, np.array(y),
                     objective="max_abs_relative", affine=False, starts=starts,
                     max_nfev=41, **kwargs)


def test_directions_and_invalid_rows():
    np.testing.assert_array_equal(signed_relative([3, 3], [2, 4]), [.5, -.25])
    for y, expected in ((2, .5), (4, .25)):
        assert _metric_from_residuals(np.array([y - 3]), "max_abs_relative",
                                      y=np.array([y])) == expected
        assert _metric_from_residuals(np.log([y / 3]), "max_rel") == pytest.approx(expected)
    # Negative targets are allowed (relative error |ŷ/y - 1|); zeros need a
    # stabilized or absolute objective; nonfinite targets are always rejected.
    with pytest.raises(ValueError, match="nonzero targets"):
        engine().fit([[1], [1]], [1, 0])
    for bad in (np.nan, np.inf):
        with pytest.raises(ValueError, match="finite targets"):
            engine().fit([[1], [1]], [1, bad])
    with pytest.raises(ValueError):
        signed_relative([1, np.nan], [1, 2])
    with pytest.raises(ValueError, match="starting point"):
        solve(["/", "C", "x"], [0, 1], [1, 2], [[1]])


def test_log_target_streaming_direction():
    pytest.importorskip("pyarrow")
    model = NSREngine(score_metric="max_rel", affine_reward=False, standardize=False,
                      boosting=False, save_front=False)
    store = SimpleNamespace(gather=lambda s: ({"x": np.log([3., 3., 3.])[s]},
                                              np.log([2., 4., 4.])[s]))
    result = model._exact_score_streaming([_OOCExpr(("x",), 1, 0.)], store, 0, 3, 1)
    assert result[0][1] == pytest.approx(.5)


def test_minimax_signed_steps_custom_and_ls_control():
    for start in (0, 100, -2):
        theta, error, _ = solve(["C"], [1, 1], [1, 4], [[start]])
        assert theta[0] == pytest.approx(1.6)
        assert error == pytest.approx(.6)
    ls, loss, _ = solve(["C"], [1, 1], [1, 4], [[1]], constant_fit="least_squares")
    assert ls[0] == pytest.approx(2.5)
    assert loss == pytest.approx(1.5)

    def custom(fun, jac, x, budget):
        assert np.allclose(jac(x).ravel(), [1., .25])
        assert np.allclose(fun(x), x[0] / np.array([1., 4.]) - 1)
        return np.array([2.5])

    theta, loss, _ = solve(["C"], [1, 1], [1, 4], [[2.5], [1.6]], optimizer=custom, n_solve=1)
    assert theta[0] == pytest.approx(1.6)
    assert loss == pytest.approx(.6)


def test_active_set_finds_single_violating_row():
    x = np.linspace(.5, 1.5, 200)
    x[51] = 100
    y = np.ones_like(x)
    stats = FitStats()
    args = (["*", "C", "x"], x, y, [[0.]])
    full = solve(*args)
    cut = solve(*args, active_rows=2, seed=3, stats=stats)
    assert cut[0] == pytest.approx(full[0])
    assert cut[1] == pytest.approx(full[1])
    assert cut[0][0] == pytest.approx(2 / 100.5)
    assert stats.extra["lp_calls"] > 1


def test_failed_solver_preserves_incumbent_and_flags(monkeypatch):
    monkeypatch.setattr(optimize, "linprog", lambda *a, **k: SimpleNamespace(success=False))
    stats = FitStats()
    theta, loss, _ = solve(["C"], [0, 0], [1, 4], [[2.5], [1.7]], stats=stats)
    assert stats.extra["solver_failures"] == 1
    assert theta[0] == 1.7
    assert loss == pytest.approx(.7)


def test_nonlinear_derivative_and_monotonicity():
    x = np.linspace(-1, 1, 37)
    y = np.exp(-.4 * x) + .75
    tokens = ["+", "expC", "x", "C"]
    program = compile_prefix(tokens)
    arrays = {"x": x}
    initial = np.zeros(2)
    _, jac = program.evaluate_jac(arrays, initial, len(x))
    for j, h in enumerate(np.eye(2) * 1e-6):
        diff = (program.evaluate(arrays, initial + h) - program.evaluate(arrays, initial - h)) / 2e-6
        np.testing.assert_allclose(jac[:, j], diff, atol=1e-9)
    stats = FitStats()
    _, loss, _ = solve(tokens, x, y, [initial], stats=stats)
    assert loss < 1e-7
    assert stats.extra["evaluations"] <= 41


@pytest.mark.parametrize("hierarchical", [False, True])
def test_masks_replay_context_and_gradients(hierarchical):
    torch.manual_seed(12)
    model = engine(unary_ops=["sin", "powC", "expC"], entropy_weight=0.)
    lib = model._library(["x0", "x1"], torch.device("cpu"))
    policy = PrefixPolicy(lib, 8, 16, hierarchical)
    sample = policy.sample(48, 11, 4, 1, torch.Generator().manual_seed(7))

    def depth(node):
        return 1 + max((depth(c) for c in node.children), default=0)

    for tokens in sample.tokens:
        assert len(tokens) <= 11 and count_params(tokens) <= 1
        assert depth(compile_prefix(tokens).root) <= 4
    sums = torch.zeros(48)
    for decision in sample.decisions:
        assert decision.mask.gather(1, decision.action[:, None]).all()
        sums.index_add_(0, decision.rows, decision.log_prob)
    torch.testing.assert_close(policy.replay(sample).log_prob, sums)
    if hierarchical:
        assert any(d.controller and (d.action == policy.defer).any() for d in sample.decisions)
        prev = torch.tensor([lib.start_id])
        state = torch.zeros(1, 16)
        inputs = (prev, torch.zeros(1), torch.ones(1, 2))
        a, _ = policy.decoder_step(prev, state, state, *inputs)
        b, _ = policy.decoder_step(prev, state, state + 1, *inputs)
        assert not torch.allclose(a, b)
    before = {name: getattr(policy, name).proj.weight.clone() for name in sample.entropy}
    metrics = _update(model, policy, torch.optim.Adam(policy.parameters()), sample,
                      [-len(t) for t in sample.tokens])
    for name in sample.entropy:
        assert metrics[name + "_grad_norm"] > 0
        assert not torch.equal(before[name], getattr(policy, name).proj.weight)


@pytest.mark.parametrize("mode", ["hierarchical", "flat"])
def test_export_cache_and_refinement(mode):
    model = engine(discovery_mode=mode, binary_ops=[], unary_ops=[], max_len=1,
                   max_nodes=1, batch_size=24, save_front=True)
    X = pd.DataFrame({"a": [0., 0.]})
    front = model.fit(X, [1., 4.])
    p, = front.points
    assert p.score == pytest.approx(.6)
    assert p.theta == pytest.approx((1.6,))
    assert p.complexity == 1
    assert p.worst_row == 0
    assert p.provenance["solver"] == "relative_slp"
    assert model.discovery_stats_["unique"] == 2
    assert model.const_fit_stats_.n_fits == 2  # one screen, one full fit
    assert model.discovery_stats_["cache_hits"] == 46
    assert optimize_front(front, X, [1., 4.]).points[0] is p
    saved = pd.read_csv(model.front_path_)
    assert saved.iloc[0].score == pytest.approx(.6)
    assert sp.sympify(str(saved.iloc[0].equation)) == pytest.approx(1.6)
    other, = model.fit(X, [2., 8.]).points
    assert other.theta == pytest.approx((3.2,))


def test_node_boundary_pareto_and_roundtrip():
    xs = sp.symbols("x:58")
    expr = sp.Add(*xs)
    assert node_count(expr, 59) == 59
    with pytest.raises(ValueError, match="node_cap"):
        node_count(sp.sin(expr), 59)
    points = [ParetoPoint("", None, n, e) for n, e in [(1, .6), (2, .7), (3, .5), (4, .5)]]
    assert _archive(points) == [points[0], points[2]]
    X = pd.DataFrame({"a": [2e-8, .2, 1.]})
    program = compile_prefix(["/", "C", "x0"])
    y = 1.6 / X.a.to_numpy()
    expr, size, loss, _ = _export(program, [1.6], {"x0": X.a.to_numpy()}, X, y, 59)
    assert loss < 1e-12
    np.testing.assert_allclose(eval_sympy_on(sp.sympify(str(expr)), X), y, rtol=1e-12)
    with pytest.raises(ValueError, match="node_cap"):
        _export(program, [1.6], {"x0": X.a.to_numpy()}, X, y, size - 1)


def test_no_eligible_candidate_and_config_errors(monkeypatch):
    model = engine(max_nodes=1)
    sample = SimpleNamespace(tokens=[("square", "x0")], entropy={})
    monkeypatch.setattr(PrefixPolicy, "sample", lambda *args: sample)
    front = model.fit([[1], [2]], [1, 2])
    assert not front and "node_cap" in front.empty_reason
    for bad in (dict(affine_reward=True), dict(boosting=True), dict(template="x"),
                dict(max_nodes=0), dict(constant_fit="relative_slp", const_optimizer=lambda: None)):
        with pytest.raises(ValueError):
            engine(**bad)
    with pytest.raises(ValueError, match="sample_weight"):
        engine().fit([[1]], [1], sample_weight=[1])
    with pytest.raises(NotImplementedError):
        engine().fit_memmap(None, train_lo=0, train_hi=2)


def test_reproducibility_and_paired_initialization():
    X = np.linspace(.5, 2., 10)[:, None]
    models = [engine(train_policy=train, n_iters=1, max_attempts=8)
              for train in (False, True, True)]
    fronts = [m.fit(X, X.ravel()**2) for m in models]
    assert models[0].last_trace_.tokens == models[1].last_trace_.tokens
    assert fronts[1].to_frame().equals(fronts[2].to_frame())
    for name in ("controller", "decoder"):
        weights = [getattr(m.policy_, name).proj.weight for m in models]
        assert not torch.equal(weights[0], weights[1])
        assert torch.equal(weights[1], weights[2])


def test_group_split_and_held_out_labels():
    runner = runpy.run_path(str(Path(__file__).resolve().parents[1] / "examples/neural_study.py"))
    X = pd.DataFrame({"x0": np.repeat(np.arange(1., 13.), 2)})
    y = 1 + X.x0.to_numpy()**2
    indices = runner["split"](X, 7)
    assert sum(len(set(X.iloc[idx].x0)) for idx in indices) == 12
    changed = y.copy()
    changed[indices[2]] *= 100
    opts = dict(standardize=False, affine_reward=False, boosting=False, const_mode="free",
                score_metric="max_abs_relative", n_iters=1, batch_size=8, unique_budget=8,
                max_len=3, max_nodes=9, save_front=False, hidden_dim=12, embed_dim=4)
    a, b = [runner["run_arm"]("hierarchical", opts, 7, X, target, indices)
            for target in (y, changed)]
    assert a["test"] != b["test"]
    for field in ("equation", "theta", "validation", "train_max_abs_relative"):
        assert a[field] == b[field]
