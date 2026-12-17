"""Contracts for the opt-in stages of NeuralDiscoveryConfig (0.12.0)."""

from pathlib import Path
from types import SimpleNamespace
import runpy

import numpy as np
import pandas as pd
import pytest
import torch

sp = pytest.importorskip("sympy")
optimize = pytest.importorskip("scipy.optimize")

from nsr_engine import NSREngine
from nsr_engine._guided_policy import (Environment, GuidedPolicy, _aux_fit, _summary_vector,
                                       merge, subset)
from nsr_engine._neural_policy import PrefixPolicy
from nsr_engine._structure import canonical, fingerprint
from nsr_engine.dataset_encoder import DatasetEncoder, summarize
from nsr_engine.discovery import node_count
from nsr_engine.domain import INVALID, SAFE, UNCERTAIN, Builder, analyze
from nsr_engine.freeconst import compile_prefix
from nsr_engine.guided import ReplayBuffer, _update, choose
from nsr_engine.neural_config import NeuralDiscoveryConfig, enable
from nsr_engine.progressive import FitState, Problem, advance, scaled_starts, screen
from nsr_engine.recorder import load, replay

ROOT = Path(__file__).resolve().parents[1]
ARITY = {"+": 2, "-": 2, "*": 2, "/": 2, "exp": 1, "sqrt": 1, "reciprocal": 1, "log": 1,
         "square": 1, "sin": 1}


def engine(config=None, **kwargs):
    options = dict(discovery_mode="hierarchical", const_mode="free", standardize=False,
                   affine_reward=False, boosting=False, score_metric="max_abs_relative",
                   save_front=False, n_iters=2, batch_size=12, max_len=7, max_nodes=15,
                   hidden_dim=12, embed_dim=5, random_state=9, const_fit_max_nfev=9,
                   refine_max_nfev=21, neural_config=config)
    return NSREngine(**(options | kwargs))


def library(features=("x0", "x1"), unary=("sin", "exp")):
    return engine(unary_ops=list(unary))._library(list(features), torch.device("cpu"))


# -- stage 2: progressive fitting ---------------------------------------------

def test_constant_predictor_minimax():
    problem = Problem(compile_prefix(["C"]), {"x": np.zeros(2)}, np.array([1., 4.]))
    for start in (0., 100., -2.):
        state, _ = screen(problem, [[start]], iterations=3)
        assert state.theta[0] == pytest.approx(1.6)
        assert state.loss == pytest.approx(0.6)
    front = engine(enable("progressive"), binary_ops=[], unary_ops=[], max_len=1,
                   max_nodes=1).fit(pd.DataFrame({"a": [0., 0.]}), [1., 4.])
    p, = front.points
    assert p.theta == pytest.approx((1.6,)) and p.score == pytest.approx(0.6)


def test_monotone_incumbent_and_failure_retention(monkeypatch):
    x = np.linspace(-1, 1, 41)
    y = np.exp(-0.4 * x) + 0.75
    problem = Problem(compile_prefix(["+", "expC", "x", "C"]), {"x": x}, y)
    state = FitState(np.zeros(2), problem.loss(np.zeros(2)))
    losses = [state.loss]
    for _ in range(6):
        state = advance(problem, state, 2)
        losses.append(state.loss)
    assert all(b <= a for a, b in zip(losses, losses[1:]))
    assert losses[-1] < 1e-6
    stats = problem.stats.extra
    assert stats["iterations"] <= 12 and stats["jacobian_evaluations"] == stats["iterations"]
    assert stats["residual_evaluations"] >= stats["iterations"]
    monkeypatch.setattr(optimize, "linprog", lambda *a, **k: SimpleNamespace(success=False))
    start = FitState(np.array([0.1, 2.0]), problem.loss([0.1, 2.0]))
    kept = advance(problem, start, 5)
    assert kept.loss == start.loss and np.array_equal(kept.theta, start.theta)
    assert problem.stats.extra["solver_failures"] == 1


def test_cache_promotion_resumes_and_ranking_changes():
    x = np.linspace(0.2, 2.0, 50)
    y = 3.0 * np.exp(-1.3 * x) + 0.2
    arrays = {"x": x}
    nonlinear = Problem(compile_prefix(["+", "*", "C", "expC", "x", "C"]), arrays, y)
    affine = Problem(compile_prefix(["+", "*", "C", "x", "C"]), arrays, y)
    cheap, _ = screen(nonlinear, [np.array([1., -0.5, 0.])], iterations=1)
    line, _ = screen(affine, [np.ones(2)], iterations=1)
    assert cheap.loss > line.loss            # the screen prefers the wrong structure
    resumed = advance(nonlinear, cheap, 60)
    assert resumed.iterations > cheap.iterations and resumed.loss < line.loss
    assert cheap.iterations == 1             # the cached state is not mutated


def test_promotion_mixture_and_converged_skip():
    config = enable("progressive", progressive=dict(exploration_fraction=0.25,
                                                    diverse_fraction=0.25))
    entries = []
    for k in range(12):
        point = SimpleNamespace(score=k / 10, complexity=1 + k % 4)
        state = FitState(np.ones(1), k / 10, converged=k == 0)
        entries.append(SimpleNamespace(point=point, state=state, fingerprint=str(k),
                                       key=(str(k),), program=SimpleNamespace(n_params=1)))
    chosen = choose(entries, 4, config, np.random.default_rng(0))
    assert len(chosen) == 4 and entries[0] not in chosen and entries[1] in chosen
    assert len({e.point.complexity for e in chosen}) >= 2


def test_scaled_starts_recover_bad_default_starts():
    x = np.linspace(780., 820., 30)
    y = 2.0 / np.exp(x / 800.)
    program = compile_prefix(["/", "C", "expC", "x0"])
    problem = Problem(program, {"x0": x}, y)
    defaults = [np.ones(2), -np.ones(2), np.full(2, 3.), np.full(2, -3.)]
    with pytest.raises(ValueError, match="starting point"):
        screen(problem, defaults, iterations=2)
    starts = scaled_starts(program, {"x0": x}, y)
    state, report = screen(problem, defaults + starts, iterations=30,
                           labels=["default"] * 4 + ["scaled"] * len(starts))
    assert report["invalid_by_family"]["default"] == 4 and report["winner"] != "default"
    assert state.loss < 1e-3


# -- stage 3: domains -----------------------------------------------------------

def test_domain_statuses_and_masks():
    x = np.array([0., 1., 2.])
    arrays = {"x0": x, "x1": x + 1}
    status = lambda tokens: analyze(tokens, arrays, 3, ARITY).status  # noqa: E731
    assert status(["/", "C", "x0"]) == INVALID            # a zero row for every C
    assert status(["/", "C", "-", "x1", "x1"]) == INVALID
    assert status(["/", "C", "+", "x0", "C"]) == UNCERTAIN  # C = 1 is fine
    assert status(["/", "x0", "x1"]) == SAFE
    assert status(["sqrt", "x0"]) == SAFE and status(["log", "x0"]) == SAFE
    assert status(["exp", "*", "C", "x1"]) == UNCERTAIN
    assert status(["reciprocal", "x0"]) == INVALID
    builder = Builder(arrays, 3, ARITY)
    for token in ["/", "C"]:
        builder.push(token)
    assert builder.would_invalidate("x0") and not builder.would_invalidate("x1")


def test_sampler_domain_masks_avoid_proven_invalid_trees():
    lib = library(unary=("reciprocal", "sin"))
    x = {"x0": np.array([0., 1., 2.]), "x1": np.array([1., 2., 3.])}
    torch.manual_seed(1)
    policy = GuidedPolicy(lib, 6, 12, True)
    env = Environment(x, 3, {**ARITY}, domain_masks=True)
    trace = policy.sample(64, 7, 4, 2, torch.Generator().manual_seed(2), env)
    assert sum(i.domain_masked for i in env.infos) > 0
    for tokens in trace.tokens:
        assert analyze(tokens, x, 3, ARITY).status != INVALID
    torch.testing.assert_close(policy.replay(trace).log_prob, trace.log_prob)


def test_normalized_export_counts_inlined_scales():
    rng = np.random.default_rng(0)
    X = pd.DataFrame({"a": rng.uniform(900, 1100, 30)})
    y = 3e-4 * X.a.to_numpy() + 0.5
    config = enable("progressive", "domain", domain=dict(normalize=True))
    model = engine(config, binary_ops=["+", "*"], unary_ops=[], max_len=5, n_iters=4,
                   batch_size=16, max_nodes=59)
    front = model.fit(X, y)
    assert front
    for p in front.points:
        expr = sp.sympify(p.equation)
        assert node_count(expr, 59) == p.complexity
        pred = np.array([float(expr.subs("a", v)) for v in X.a])
        assert np.max(np.abs(pred / y - 1)) == pytest.approx(p.score, rel=1e-8, abs=1e-12)


# -- stage 4: exploration ---------------------------------------------------------

def test_structural_duplicates():
    assert fingerprint(("+", "x0", "C"), ARITY) == fingerprint(("+", "C", "x0"), ARITY)
    assert fingerprint(("-", "x0", "C"), ARITY) != fingerprint(("-", "C", "x0"), ARITY)
    assert fingerprint(("*", "x0", "x1"), ARITY) != fingerprint(("*", "x0", "x0"), ARITY)
    assert canonical(("+", "x1", "*", "C", "x0"), ARITY) == "+(*(C,x0),x1)"
    assert len(fingerprint(("sin",) * 50 + ("x0",), ARITY)) == 16


def test_replay_separation_subset_merge_and_buffer():
    lib = library()
    torch.manual_seed(4)
    policy = GuidedPolicy(lib, 6, 12, True)
    trace = policy.sample(10, 7, 4, 2, torch.Generator().manual_seed(3))
    full = policy.replay(trace).log_prob
    parts = merge([subset(trace, [7]), subset(trace, [2, 5])])
    torch.testing.assert_close(policy.replay(parts).log_prob, full[[7, 2, 5]])
    buffer = ReplayBuffer(3, 2)
    for k in range(6):
        buffer.offer(f"s{k}", float(k), k % 2, subset(trace, [k]))
    assert sorted(buffer.items) == ["s3", "s4", "s5"]
    model = engine()
    rewards = [-float(len(t)) for t in trace.tokens]
    plain = _update(model, policy, None, trace, rewards, 0.0, None, 0.0)
    assert "imitation_loss" not in plain
    optimizer = torch.optim.Adam(policy.parameters())
    metrics = _update(model, policy, optimizer, trace, rewards, 0.01,
                      buffer.sample(2, np.random.default_rng(0)), 0.5)
    assert metrics["imitation_loss"] > 0
    assert len(trace.tokens) == 10  # replay never enters the on-policy batch


def test_adaptive_exploration_metrics_and_restarts():
    X = np.linspace(.5, 2., 20)[:, None]
    config = enable("exploration", exploration=dict(restarts=2, curriculum=True))
    model = engine(config, n_iters=4, batch_size=8)
    model.fit(X, 1 + X.ravel() ** 2)
    history = model.discovery_stats_["history"]
    assert {h["restart"] for h in history} == {0, 1}
    for key in ("distinct_prefix_rate", "distinct_structure_rate", "valid_fraction",
                "operator_entropy_bits", "delegation_frequency", "entropy_weight",
                "rolling_new_structure_rate", "decoder_grad_norm", "size_quartiles"):
        assert key in history[-1]
    weights = [h["entropy_weight"] for h in history]
    assert all(config.exploration.entropy_min <= w <= config.exploration.entropy_max
               for w in weights)


# -- stage 5: dataset context --------------------------------------------------------

def test_encoder_invariances_and_constant_features():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(40, 3))
    X[:, 2] = 5.0
    y = np.exp(X[:, 0]) + 1
    torch.manual_seed(0)
    encoder = DatasetEncoder(8)
    c, f = encoder(summarize(X, y))
    assert torch.isfinite(c).all() and torch.isfinite(f).all()
    order = rng.permutation(40)
    c2, f2 = encoder(summarize(X[order], y[order]))
    torch.testing.assert_close(c, c2, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(f, f2, atol=1e-5, rtol=1e-5)
    cols = [2, 0, 1]
    c3, f3 = encoder(summarize(X[:, cols], y))
    torch.testing.assert_close(c, c3, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(f[cols], f3, atol=1e-5, rtol=1e-5)
    c4, _ = encoder(summarize(X[:, :2], y))  # variable feature count
    assert c4.shape == c.shape


def test_context_changes_logits_and_gradients_reach_encoder_and_controller():
    lib = library()
    torch.manual_seed(5)
    policy = GuidedPolicy(lib, 6, 12, True, context_width=8, n_features=2)
    rng = np.random.default_rng(1)
    X = rng.uniform(0.5, 2, (30, 2))
    policy.summary = summarize(X, X[:, 0] ** 2)
    trace = policy.sample(16, 7, 4, 2, torch.Generator().manual_seed(1))
    first = policy.replay(trace).log_prob.detach()
    policy.summary = summarize(X, np.exp(X[:, 1]))
    assert not torch.allclose(policy.replay(trace).log_prob, first)
    loss = -policy.replay(trace).log_prob.mean()
    loss.backward()
    for module in (policy.encoder, policy.controller, policy.decoder, policy.query):
        assert sum(float(p.grad.abs().sum()) for p in module.parameters() if p.grad is not None) > 0


def test_pretrained_checkpoint_roundtrip(tmp_path):
    from nsr_engine.pretrain import pretrain, save

    policy, report = pretrain(steps=3, eval_tasks=2, rows=16, log=None, embed=5, hidden=12,
                              width=8, unary=("sin", "exp"))
    assert report["train_structures"] and report["eval_structures"]
    path = tmp_path / "ckpt.pt"
    save(policy, report, path)
    config = enable("context", context=dict(width=8, pretrained=str(path)))
    model = engine(config, unary_ops=["sin", "exp"], n_iters=1, train_policy=False)
    rng = np.random.default_rng(2)
    X = rng.uniform(0.5, 2, (20, 2))
    model.fit(X, X[:, 0] + 1)
    torch.testing.assert_close(model.policy_.encoder.phi[0].weight, policy.encoder.phi[0].weight)


# -- stage 6: decomposition -------------------------------------------------------------

def _decomposition_policy(seed=0):
    lib = library(unary=("sin",))
    config = enable("decomposition").decomposition
    torch.manual_seed(seed)
    return GuidedPolicy(lib, 6, 12, True, decomposition=config, binary_ops=("+", "-", "*", "/")), config


def test_signed_targets_are_summarized_without_the_relative_solver():
    z = np.random.default_rng(0).normal(size=(5, 2))
    for target in (np.array([-1., 0., 2., -3., 0.]), None):
        cond, corr = _summary_vector(target, np.ones(5), z)
        assert np.isfinite(cond).all() and np.isfinite(corr).all()
    x = np.linspace(-1, 1, 9)
    env = Environment({"x0": x, "x1": x}, 9, ARITY,
                      decomposition=enable("decomposition").decomposition)
    g, theta = _aux_fit(("*", "C", "x0"), env, 2.5 * x)   # negative and zero targets
    assert theta[0] == pytest.approx(2.5, rel=1e-6)
    np.testing.assert_allclose(g, 2.5 * x, atol=1e-8)


def test_decomposition_conditions_second_child_and_trains_both():
    policy, config = _decomposition_policy()
    x = np.linspace(0.5, 2, 12)
    y = 1 + x ** 2
    env = Environment({"x0": x, "x1": x[::-1].copy()}, 12, ARITY, y=y,
                      z=np.column_stack([x, x[::-1]]), decomposition=config)
    # Bias the controller towards decomposing at the root.
    with torch.no_grad():
        policy.controller.proj.bias[policy.defer + 1:] += 6
    trace = policy.sample(24, 9, 4, 2, torch.Generator().manual_seed(0), env)
    decomposed = [i for i, info in enumerate(env.infos) if info.decompositions]
    assert decomposed
    conditioned = [d for d in trace.decisions if d.cond is not None and (d.cond[:, :2].sum(1) > 0).any()]
    assert conditioned
    d = conditioned[0]
    rows = d.cond[:, :2].sum(1) > 0
    state = torch.zeros(int(rows.sum()), 12)
    prev = torch.full((int(rows.sum()),), policy.lib.start_id)
    extras = (state, d.parent[rows], d.argument[rows], d.budget[rows])
    level = int(d.controller)
    a, _ = policy._step(level, prev, state, (None, None), d.cond[rows], d.cond_features[rows],
                        None if level else extras)
    b, _ = policy._step(level, prev, state, (None, None), torch.zeros_like(d.cond[rows]),
                        torch.zeros_like(d.cond_features[rows]), None if level else extras)
    assert not torch.allclose(a, b)
    (-policy.replay(trace).log_prob.mean()).backward()
    assert float(policy.cond_controller.weight.grad.abs().sum()) > 0
    assert float(policy.controller.proj.weight.grad.abs().sum()) > 0
    assert float(policy.decoder.proj.weight.grad.abs().sum()) > 0


def test_division_decomposition_masked_for_zero_targets():
    policy, config = _decomposition_policy()
    x = np.linspace(-1, 1, 5)
    env = Environment({"x0": x, "x1": x}, 5, ARITY, y=x, z=np.column_stack([x, x]),
                      decomposition=config)
    trace = policy.sample(4, 9, 4, 2, torch.Generator().manual_seed(0), env)
    root = trace.decisions[0]
    assert root.controller
    for k, (op, _) in enumerate(policy.decomp_actions):
        assert bool(root.mask[0, policy.defer + 1 + k]) == (op != "/")


def test_disabled_options_reproduce_baseline_policy():
    lib = library()
    for hierarchical in (False, True):
        torch.manual_seed(3)
        a = PrefixPolicy(lib, 8, 16, hierarchical)
        torch.manual_seed(3)
        b = GuidedPolicy(lib, 8, 16, hierarchical)
        ta = a.sample(30, 11, 4, 2, torch.Generator().manual_seed(5))
        tb = b.sample(30, 11, 4, 2, torch.Generator().manual_seed(5))
        assert ta.tokens == tb.tokens
        torch.testing.assert_close(ta.log_prob, tb.log_prob)


def test_recorder_only_config_keeps_baseline_front(tmp_path):
    X = np.linspace(.5, 2., 12)[:, None]
    y = 1 + X.ravel() ** 2
    base = engine().fit(X, y)
    path = tmp_path / "records.jsonl"
    model = engine(enable("recorder", recorder=dict(path=str(path))))
    recorded = model.fit(X, y)
    assert base.to_frame().equals(recorded.to_frame())
    header, records = load(path)
    assert header["features"] == ["x0"] and "X" not in header.get("rows", {})
    assert any(r["failure"] for r in records) or all(r["theta"] is not None for r in records)
    assert len([r for r in records if r["stage"] == "screen"]) == model.discovery_stats_["unique"]
    replayed = replay(records, X, y, header=header)
    for r in replayed:
        if r["stage"] == "screen":
            assert r["replayed"] == pytest.approx(r["recorded"], rel=1e-9, abs=1e-12)
    with pytest.raises(ValueError, match="fingerprint"):
        replay(records, X, y * 2, header=header)
    # Refits are recorded too, and replay uses the recorded power semantics.
    assert any(r["stage"] == "full" for r in records)
    import nsr_engine.recorder as recorder_module
    seen = []
    real = recorder_module.compile_prefix

    def spy(*args, pow_domain, **kwargs):
        seen.append(pow_domain)
        return real(*args, pow_domain=pow_domain, **kwargs)

    recorder_module.compile_prefix = spy
    try:
        replay(records, X, y, header={**header, "pow_domain": "positive"})
    finally:
        recorder_module.compile_prefix = real
    assert seen and set(seen) == {"positive"}


def test_guided_recorder_keeps_rejected_candidates(tmp_path):
    X = pd.DataFrame({"a": [0., 1., 2., 3.]})
    config = enable("progressive", "domain", "recorder", recorder=dict(path=str(tmp_path / "r.jsonl")))
    model = engine(config, unary_ops=["reciprocal"], n_iters=3, batch_size=16)
    model.fit(X, [1., 2., 3., 4.])
    _, records = load(tmp_path / "r.jsonl")
    assert len({tuple(r["prefix"]) for r in records}) == model.discovery_stats_["unique"]
    report = model.discovery_report_
    assert report["actual"]["work"]["iterations"] >= 0 and "rejections" in model.discovery_stats_


# -- interface and evaluation -----------------------------------------------------------

def test_config_roundtrip_and_validation():
    config = enable("progressive", "decomposition", progressive=dict(stage_iterations=(5, 7),
                                                                    stage_fractions=(.5, .2),
                                                                    stage_min=(1, 1)))
    assert NeuralDiscoveryConfig.from_dict(config.to_dict()) == config
    assert config.guided and not NeuralDiscoveryConfig().guided
    with pytest.raises(ValueError):
        enable("progressive", progressive=dict(stage_fractions=(2.0, .1, .1)))
    with pytest.raises(ValueError):
        enable("unknown")
    with pytest.raises(ValueError, match="unknown sections"):
        NeuralDiscoveryConfig.from_dict({"progresive": {"enabled": True}})
    with pytest.raises(ValueError, match="hierarchical"):
        engine(enable("decomposition"), discovery_mode="flat")
    with pytest.raises(ValueError, match="max_abs_relative"):
        NSREngine(neural_config=NeuralDiscoveryConfig())


def test_node_cap_boundary_59_60():
    xs = sp.symbols("x:59")
    assert node_count(sp.Add(*xs[:58]), 59) == 59
    with pytest.raises(ValueError, match="node_cap"):
        node_count(sp.Add(*xs[:58]) * xs[58], 59)


def test_held_out_labels_do_not_change_selection():
    runner = runpy.run_path(str(ROOT / "examples/neural_arms.py"))
    X = pd.DataFrame({"x0": np.repeat(np.linspace(0.5, 3., 15), 2),
                      "x1": np.repeat(np.linspace(1., 2., 15), 2)})
    y = 1 + X.x0.to_numpy() ** 2
    indices = runner["split"](X, 3)
    assert not set(map(tuple, X.iloc[indices[0]].to_numpy())) & set(
        map(tuple, X.iloc[indices[2]].to_numpy()))
    changed = y.copy()
    changed[indices[2]] *= 50
    settings = runner["settings"](smoke=True) | dict(unique_budget=10, max_attempts=20, n_iters=2)
    a, b = [runner["run_arm"]("decomposition", settings, 3, X, target, indices)
            for target in (y, changed)]
    for field in ("equation", "theta", "validation", "train_max_abs_relative"):
        assert a[field] == b[field]
    assert a["test"] != b["test"]


def test_export_refuses_out_of_range_literals_without_parsing():
    # Constants fitted to exp(c) with c ~ 2e12 fold into a literal that SymPy cannot parse in bounded time.
    from nsr_engine.discovery import check_literals

    check_literals("2.3171663688877974 - 0.5*exp(-2.7601562859778544e+39*x0**2)")
    check_literals("1.0e-300*x0 + 1.7976931348623157e+308")
    for text in ("2.3 - 9.8035446152385597e+862533707692*exp(-x0**2)", "x0 + 1.0e-400",
                 "x" * 40000):
        with pytest.raises(ValueError):
            check_literals(text)


def test_minimax_lp_has_a_time_limit(monkeypatch):
    # HiGHS can loop indefinitely on a badly scaled LP; a timed-out LP must count as a failure.
    import scipy.optimize
    from types import SimpleNamespace

    from nsr_engine import relative
    from nsr_engine.freeconst import FitStats

    seen = {}

    def fake(*args, options=None, **kwargs):
        seen.update(options or {})
        return SimpleNamespace(success=False, status=1, x=np.zeros(2))

    monkeypatch.setattr(scipy.optimize, "linprog", fake)
    with pytest.raises(ValueError):
        relative._step(np.ones(3), np.ones((3, 1)), [(-1, 1)], np.arange(3), FitStats())
    assert 0 < seen["maxiter"] <= 100_000 and 0 < seen["time_limit"] <= 60
