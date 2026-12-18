"""Objectives for signed and zero-containing targets, and signed separation."""

import numpy as np
import pandas as pd
import pytest
import torch

from nsr_engine import NSREngine
from nsr_engine._expr import eval_sympy_on
from nsr_engine._guided_policy import Environment, GuidedPolicy, SeparationEnv, log_root_length
from nsr_engine._structure import fingerprint
from nsr_engine.discovery import configure, prepare
from nsr_engine.engine import _metric_from_residuals
from nsr_engine.freeconst import compile_prefix
from nsr_engine.guided import Context, Entry, _project_linear, evaluate_new
from nsr_engine.neural_config import SeparationConfig, enable
from nsr_engine.progressive import Problem
from nsr_engine.relative import RELATIVE, Objective, fit_relative, signed_relative
from nsr_engine.separable import analyze, cp_als

FAST = dict(als_iterations=150, als_starts=2, lawson_iterations=3, resolve_iterations=10,
            table_iterations=150, table_starts=2, child_fit_iterations=4)
ARITY = {"+": 2, "-": 2, "*": 2, "/": 2, "exp": 1, "neg": 1, "log": 1, "square": 1,
         "sin": 1, "cos": 1}


def grid():
    lv = [np.linspace(0.5, 3, 7), np.linspace(1, 2, 6), np.linspace(-1, 1, 5)]
    return np.stack(np.meshgrid(*lv, indexing="ij"), -1).reshape(-1, 3)


def planted_log(X):
    return np.log(X[:, 0]) * np.cos(X[:, 2]) + 0.3 * X[:, 1] ** 2 * np.exp(X[:, 2])


def planted_signed(X):
    """Rank-2 separable in y itself, with both signs and no zeros on the grid."""
    return np.sin(2 * X[:, 0]) * X[:, 1] + 0.25 * np.cos(3 * X[:, 2]) + 0.05


def engine(config=None, **kwargs):
    options = dict(discovery_mode="hierarchical", const_mode="free", standardize=False,
                   affine_reward=False, boosting=False, score_metric="max_abs_relative",
                   save_front=False, n_iters=2, batch_size=8, max_len=40, max_nodes=48,
                   max_depth=12, hidden_dim=12, embed_dim=6, random_state=3,
                   search_max_free_consts=17, refine_max_free_consts=17,
                   const_fit_max_nfev=9, refine_max_nfev=21,
                   unary_ops=["exp", "log", "sin", "cos", "square"], neural_config=config)
    return NSREngine(**(options | kwargs))


def context(config, X, y, **kwargs):
    model = engine(config, **kwargs)
    configure(model)
    frame, matrix, yy, features = prepare(model, X, y)
    return Context(model, config, frame, matrix, yy, features), model


# -- objective -------------------------------------------------------------------


def test_relative_objective_is_bitwise_legacy_on_positive_targets():
    rng = np.random.default_rng(0)
    y = rng.uniform(0.1, 9, 200)
    p = y * (1 + rng.normal(0, 0.1, 200))
    np.testing.assert_array_equal(signed_relative(p, y), p / y - 1.0)
    program = compile_prefix(["+", "C", "*", "C", "x"])
    x = rng.uniform(0, 1, 200)
    problem = Problem(program, {"x": x}, y)
    pred, jac = program.evaluate_jac({"x": x}, np.array([0.3, 2.0]), 200)
    residual, J = problem.linearize(np.array([0.3, 2.0]))
    np.testing.assert_array_equal(residual, pred / y - 1.0)
    np.testing.assert_array_equal(J, jac / y[:, None])


def test_relative_error_of_negative_and_mixed_targets():
    y = np.array([-2.0, -4.0, 1.0, 5.0])
    p = np.array([-3.0, -3.0, 1.5, 5.0])
    np.testing.assert_allclose(np.abs(signed_relative(p, y)), np.abs(p / y - 1))
    # Sign convention: positive when the prediction is above the target.
    np.testing.assert_allclose(signed_relative(p, y), (p - y) / np.abs(y))
    assert _metric_from_residuals(y - p, "max_abs_relative", y=y) == pytest.approx(0.5)


def test_stabilized_and_absolute_objectives_and_rescaling():
    y = np.array([0.0, 0.05, -2.0, 4.0])
    p = np.array([0.1, 0.0, -1.0, 4.4])
    stab = Objective("stabilized", 0.5)
    np.testing.assert_allclose(signed_relative(p, y, stab), (p - y) / np.maximum(np.abs(y), 0.5))
    np.testing.assert_allclose(signed_relative(p, y, Objective("absolute")), p - y)
    for objective in (stab, Objective("absolute"), RELATIVE):
        target = y if objective is not RELATIVE else y + 3
        scaled = objective.rescaled(4.0)
        np.testing.assert_allclose(signed_relative(p / 4, target / 4, scaled),
                                   signed_relative(p, target, objective), rtol=1e-15)
    with pytest.raises(ValueError, match="nonzero"):
        signed_relative(p, y)
    with pytest.raises(ValueError, match="error_floor"):
        Objective("stabilized")
    with pytest.raises(ValueError, match="only to error_mode='stabilized'"):
        Objective("relative", 0.1)
    with pytest.raises(ValueError, match="error_mode must be"):
        Objective("squared")


@pytest.mark.parametrize("y_of, objective", [
    (lambda x: -(2 + 3 * x), None),                                  # all negative
    (lambda x: 3 * x - 1.6, None),                                   # mixed signs, nonzero
    (lambda x: 3 * x - 1.5, Objective("absolute")),                  # a zero target
    (lambda x: 3 * x - 1.5, Objective("stabilized", 0.25)),
])
def test_relative_slp_recovers_affine_targets_of_any_sign(y_of, objective):
    x = np.linspace(0, 1, 21)
    y = y_of(x)
    program = compile_prefix(["+", "C", "*", "C", "x"])
    theta, loss, _ = fit_relative(program, {"x": x}, y, starts=[np.ones(2)], max_nfev=20,
                                  objective=objective)
    assert loss < 1e-9
    np.testing.assert_allclose(program.evaluate({"x": x}, theta, len(x)), y, atol=1e-8)


def test_nonlinear_slp_on_negative_targets_matches_mirrored_positive_fit():
    x = np.linspace(0.2, 2, 40)
    y = 1.7 * np.exp(0.6 * x) + 0.4
    program = compile_prefix(["+", "C", "*", "C", "exp", "*", "C", "x"])
    neg = compile_prefix(["neg", "+", "C", "*", "C", "exp", "*", "C", "x"])
    starts = [np.array([0.2, 1.0, 0.5])]
    _, loss_pos, _ = fit_relative(program, {"x": x}, y, starts=starts, max_nfev=40)
    _, loss_neg, _ = fit_relative(neg, {"x": x}, -y, starts=starts, max_nfev=40)
    assert loss_pos < 1e-8 and loss_neg == pytest.approx(loss_pos, abs=1e-12)


# -- engine ----------------------------------------------------------------------


def test_engine_validates_error_mode():
    with pytest.raises(ValueError, match="error_floor"):
        engine(error_mode="stabilized")
    with pytest.raises(ValueError, match="require score_metric='max_abs_relative'"):
        NSREngine(error_mode="absolute")
    with pytest.raises(ValueError, match="error_mode must be"):
        engine(error_mode="mse")
    model = engine()
    assert model.error_mode == "relative" and model.error_floor is None


@pytest.mark.parametrize("mode, floor, y_of", [
    ("relative", None, lambda X: -np.exp(0.3 * X[:, 0]) - X[:, 1]),
    ("relative", None, lambda X: X[:, 0] - 1.55),
    ("stabilized", 0.5, lambda X: np.where(X[:, 0] > 1.4, X[:, 0] * X[:, 1], 0.0)),
    ("absolute", None, lambda X: np.where(X[:, 0] > 1.4, X[:, 0] * X[:, 1], 0.0)),
])
@pytest.mark.parametrize("guided", [False, True])
def test_front_scores_are_the_selected_objective_on_exported_models(mode, floor, y_of, guided):
    X = grid()[:, :2]
    y = y_of(X)
    config = enable("progressive", "domain") if guided else None
    model = engine(config, error_mode=mode, error_floor=floor, n_iters=3,
                   discovery_mode="hierarchical")
    front = model.fit(pd.DataFrame(X, columns=["a", "b"]), y)
    assert front.points
    d = {"relative": np.abs(y), "stabilized": np.maximum(np.abs(y), 0.5 if floor else 0),
         "absolute": np.ones_like(y)}[mode]
    for point in front.points:
        pred = eval_sympy_on(point.sympy_expr, pd.DataFrame(X, columns=["a", "b"]))
        assert point.score == pytest.approx(float(np.max(np.abs(pred - y) / d)), rel=1e-9, abs=1e-12)


def test_domain_normalization_keeps_the_objective_in_raw_units():
    X = grid()[:, :2]
    y = 40 * np.where(X[:, 0] > 1.4, X[:, 0] - X[:, 1], 0.0)
    config = enable("progressive", "domain", domain=dict(normalize=True))
    ctx, _ = context(config, X, y, error_mode="absolute")
    assert ctx.y_scale != 1.0 and ctx.objective.unit == 1.0 / ctx.y_scale
    key = ("*", "C", "-", "x0", "x1")
    entry = Entry(key, fingerprint(key, ctx.arity), 1)
    evaluate_new(ctx, entry)
    pred = eval_sympy_on(entry.point.sympy_expr, ctx.X_raw)
    assert entry.point.score == pytest.approx(float(np.max(np.abs(pred - y))), rel=1e-9)


# -- separation on signed targets ------------------------------------------------


def test_analysis_of_negative_targets_decomposes_log_of_minus_y():
    X = grid()
    y = -np.exp(planted_log(X))
    arrays = {f"x{i}": X[:, i] for i in range(3)}
    cfg = SeparationConfig(enabled=True, **FAST)
    a = analyze(arrays, y, tuple(arrays), cfg)
    assert a.report["target_sign"] == -1 and a.report["table_space"] == "log"
    np.testing.assert_allclose(a.log_tensor.rows, np.log(-y))
    singles = tuple((v,) for v in arrays)
    assert a.table[(singles, 2)] < 0.5 * a.table[(singles, 1)]
    positive = analyze(arrays, -y, tuple(arrays), cfg)
    assert positive.table[(singles, 2)] == pytest.approx(a.table[(singles, 2)], rel=1e-12)


@pytest.mark.parametrize("objective", [None, Objective("absolute")])
def test_analysis_of_mixed_sign_targets_decomposes_y_under_the_objective(objective):
    X = grid()
    y = planted_signed(X)
    assert (y < 0).any() and (y > 0).any()
    arrays = {f"x{i}": X[:, i] for i in range(3)}
    a = analyze(arrays, y, tuple(arrays), SeparationConfig(enabled=True, **FAST), objective=objective)
    assert a.log_tensor is None and a.table_tensor is a.y_tensor
    assert a.report["target_sign"] == 0 and a.report["table_space"] == "y"
    d = np.abs(a.y_tensor.values) if objective is None else np.ones(a.y_tensor.shape)
    np.testing.assert_allclose(a.y_tensor.scale, d)
    # x0 and x1 share the first term, so {x0, x1} | {x2} is rank 2 with an offset.
    pair = (("x0", "x1"), ("x2",))
    assert a.table[(pair, 1)] < 1e-6 or a.table[(pair, 2)] < 1e-6


def test_scattered_mixed_sign_targets_use_a_surrogate_of_y():
    rng = np.random.default_rng(0)
    X = rng.uniform([0.5, 1, -1], [3, 2, 1], (300, 3))
    y = planted_signed(X)
    arrays = {f"x{i}": X[:, i] for i in range(3)}
    cfg = SeparationConfig(enabled=True, **(FAST | dict(surrogate_levels=6)))
    a = analyze(arrays, y, tuple(arrays), cfg)
    assert a.report["source"] == "surrogate" and a.report["surrogate_space"] == "y"
    assert a.y_tensor is not None and a.log_tensor is None


def test_weighted_cp_minimizes_the_scaled_error():
    rng = np.random.default_rng(1)
    a, b = rng.uniform(0.1, 3, 8), rng.uniform(0.1, 3, 7)
    T = np.outer(a, b) * (1 + 0.05 * rng.normal(size=(8, 7)))
    scale = np.abs(T)
    plain = cp_als(T, None, 1, starts=2, iterations=200, lawson=6, seed=0)
    weighted = cp_als(T, None, 1, starts=2, iterations=200, lawson=6, seed=0, scale=scale)
    rel = lambda r: np.max(np.abs(r.raw[0] @ r.raw[1].T + r.offset - T) / scale)  # noqa: E731
    assert rel(weighted) < rel(plain)
    assert weighted.max_error == pytest.approx(rel(weighted), rel=1e-9)
    ones = cp_als(T, None, 1, starts=1, iterations=60, seed=0, scale=np.ones_like(T))
    unweighted = cp_als(T, None, 1, starts=1, iterations=60, seed=0)
    # Unit denominators are the plain fit (from a different initial offset).
    assert ones.max_error == pytest.approx(unweighted.max_error, rel=1e-3)
    with pytest.raises(ValueError, match="scale must be positive"):
        cp_als(T, None, 1, scale=np.zeros_like(T))


def make_policy(seed=0, bias_log=8.0, bias_sep=0.0):
    lib = engine()._library(["x0", "x1", "x2"], torch.device("cpu"))
    torch.manual_seed(seed)
    policy = GuidedPolicy(lib, 6, 12, True, separation=SeparationConfig(enabled=True, **FAST))
    with torch.no_grad():
        policy.controller.proj.bias[policy.log_action] += bias_log
        policy.controller.proj.bias[policy.sep_action] += bias_sep
    return policy


@pytest.mark.parametrize("sign", [1, -1, 0])
def test_log_root_follows_the_target_sign_and_replays(sign):
    X = grid()
    base = np.exp(planted_log(X))
    y = {1: base, -1: -base, 0: planted_signed(X)}[sign]
    arrays = {f"x{i}": X[:, i] for i in range(3)}
    cfg = SeparationConfig(enabled=True, **FAST)
    sep_env = SeparationEnv(cfg, analyze(arrays, y, tuple(arrays), cfg), list(arrays), log_sign=sign)
    env = Environment(arrays, len(y), ARITY, y=y, separation=sep_env)
    policy = make_policy()
    trace = policy.sample(16, 40, 12, 14, torch.Generator().manual_seed(0), env)
    roots = [info.log_root for info in env.infos]
    if sign == 0:
        assert not any(roots)
    else:
        assert sum(roots) >= 12
        prefix = ("exp",) if sign == 1 else ("neg", "exp")
        for key, info in zip(trace.tokens, env.infos):
            if info.log_root:
                assert key[:len(prefix)] == prefix and log_root_length(key, sign) == len(prefix)
                assert info.log_sign == sign
    torch.testing.assert_close(policy.replay(trace).log_prob, trace.log_prob, rtol=0, atol=0)


def test_negative_log_root_true_structure_and_variable_projection():
    X = grid()
    y = -np.exp(planted_log(X))
    true = ("neg", "exp", "+", "C", "+", "*", "C", "*", "log", "x0", "cos", "x2",
            "*", "C", "*", "square", "x1", "exp", "x2")
    config = enable("progressive", "domain", "separation")
    ctx, _ = context(config, X, y)
    assert ctx.sign == -1
    theta = _project_linear(ctx, true, np.array([5.0, -2.0, 7.0]), [0, 1, 2])
    # Domain normalization divides y by y_scale: ln(-y / s) = L - ln s.
    np.testing.assert_allclose(theta, [-np.log(ctx.y_scale), 1.0, 0.3], atol=1e-8)
    entry = Entry(true, fingerprint(true, ctx.arity), 1)
    evaluate_new(ctx, entry, {k: 1.0 for k in range(3)}, [0, 1, 2])
    assert entry.reason is None and entry.point.score < 1e-8
    exported = eval_sympy_on(entry.point.sympy_expr, ctx.X_raw)
    np.testing.assert_allclose(exported, y, rtol=1e-7)


def test_direct_separation_of_signed_targets_is_exact_for_the_true_structure():
    X = grid()
    y = planted_signed(X)
    # C0 + C1 * (sin(2 x0) x1) * 1 + C2 * cos(3 x2) * 1, written in the layout.
    true = ("+", "C", "+", "*", "C", "*", "*", "sin", "*", "C", "x0", "x1", "C",
            "*", "C", "*", "C", "cos", "*", "C", "x2")
    config = enable("progressive", "domain")
    ctx, _ = context(config, X, y)
    entry = Entry(true, fingerprint(true, ctx.arity), 1)
    evaluate_new(ctx, entry, {0: 0.05, 1: 1.0, 2: 2.0, 3: 1.0, 4: 0.25, 5: 1.0, 6: 3.0})
    assert entry.reason is None and entry.point.score < 1e-8


def test_fit_on_mixed_sign_and_zero_targets_with_separation():
    X = grid()
    for y, kwargs in ((planted_signed(X), {}),
                      (np.where(X[:, 2] > 0, planted_signed(X), 0.0),
                       dict(error_mode="stabilized", error_floor=0.1)),
                      (-np.exp(planted_log(X)), {})):
        config = enable("progressive", "domain", "separation",
                        progressive=dict(stage_iterations=(3, 5), stage_fractions=(0.5, 0.5),
                                         stage_min=(1, 1)),
                        separation=FAST)
        model = engine(config, n_iters=3, batch_size=10, **kwargs)
        front = model.fit(pd.DataFrame(X, columns=["a", "b", "c"]), y)
        report = model.discovery_stats_["separability"]
        assert report["usable"] and report["target_sign"] == (-1 if (y < 0).all() else 0)
        history = model.discovery_stats_["history"]
        if (y < 0).all():
            assert report["table_space"] == "log"
        else:
            assert report["table_space"] == "y"
            assert all(h["log_root_rate"] == 0 for h in history)
        assert front.points
        for point in front.points:
            sampled = point.provenance.get("sampled") or {}
            if sampled.get("log_root"):
                assert sampled.get("log_sign") == -1
