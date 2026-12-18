"""0.13: separability analysis, LOG_ROOT and SEPARATE actions."""

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from nsr_engine import NSREngine
from nsr_engine._expr import eval_sympy_on
from nsr_engine._guided_policy import (GROUPING, RANK, SPLIT, Environment, GuidedPolicy,
                                       SeparationEnv, merge, separation_layout, subset)
from nsr_engine._structure import fingerprint
from nsr_engine.discovery import configure, node_count, prepare
from nsr_engine.freeconst import compile_prefix
from nsr_engine.guided import Context, Entry, evaluate_new
from nsr_engine.neural_config import NeuralDiscoveryConfig, SeparationConfig, enable
from nsr_engine.separable import (absolute_minimax, analyze, cp_als, cp_full, detect_grid, gauge,
                                  group_tensor, groupings, mode_update, mode_update_kronecker,
                                  ungroup_tensor)

ROOT = Path(__file__).resolve().parents[1]
ARITY = {"+": 2, "-": 2, "*": 2, "/": 2, "exp": 1, "sqrt": 1, "reciprocal": 1, "log": 1,
         "square": 1, "sin": 1, "cos": 1}
FAST = dict(als_iterations=150, als_starts=2, lawson_iterations=3, resolve_iterations=10,
            table_iterations=150, table_starts=2,
            child_fit_iterations=4)


def planted_grid(holes=0.0, seed=0):
    rng = np.random.default_rng(seed)
    lv = [np.linspace(0.5, 3, 7), np.linspace(1, 2, 6), np.linspace(-1, 1, 5)]
    X = np.stack(np.meshgrid(*lv, indexing="ij"), -1).reshape(-1, 3)
    if holes:
        X = X[rng.random(len(X)) >= holes]
    logy = np.log(X[:, 0]) * np.cos(X[:, 2]) + 0.3 * X[:, 1] ** 2 * np.exp(X[:, 2])
    return X, np.exp(logy)


def engine(config=None, **kwargs):
    options = dict(discovery_mode="hierarchical", const_mode="free", standardize=False,
                   affine_reward=False, boosting=False, score_metric="max_abs_relative",
                   save_front=False, n_iters=2, batch_size=8, max_len=40, max_nodes=48,
                   max_depth=12, hidden_dim=12, embed_dim=6, random_state=3,
                   search_max_free_consts=17, refine_max_free_consts=17,
                   const_fit_max_nfev=9, refine_max_nfev=21,
                   unary_ops=["exp", "log", "sin", "cos", "square"], neural_config=config)
    return NSREngine(**(options | kwargs))


def separation_setup(seed=0, holes=0.2, bias_log=8.0, bias_sep=4.0, oracle=None):
    X, y = planted_grid(holes)
    arrays = {f"x{i}": X[:, i] for i in range(3)}
    cfg = SeparationConfig(enabled=True, oracle=oracle, **FAST)
    lib = engine()._library(list(arrays), torch.device("cpu"))
    torch.manual_seed(seed)
    policy = GuidedPolicy(lib, 6, 12, True, separation=cfg)
    with torch.no_grad():
        policy.controller.proj.bias[policy.log_action] += bias_log
        policy.controller.proj.bias[policy.sep_action] += bias_sep
    analysis = analyze(arrays, y, tuple(arrays), cfg, seed=0)
    sep_env = SeparationEnv(cfg, analysis, list(arrays))

    def make_env():
        return Environment(arrays, len(y), ARITY, y=y, separation=sep_env, domain_masks=True)

    return policy, make_env, arrays, y


@pytest.fixture(scope="module")
def sampled():
    policy, make_env, arrays, y = separation_setup()
    env = make_env()
    trace = policy.sample(12, 40, 12, 14, torch.Generator().manual_seed(1), env)
    return policy, env, trace, arrays, y


# -- stage 1: analysis --------------------------------------------------------

def test_grid_detection_coverage_and_duplicate_noise():
    X, y = planted_grid(holes=0.25)
    X = np.vstack([X, X[:10]])                    # duplicates of ten cells
    logy = np.log(np.r_[y, y[:10] * 1.01])
    arrays = {f"x{i}": X[:, i] for i in range(3)}
    support, report = detect_grid(arrays, ("x0", "x1", "x2"), min_coverage=0.5)
    assert support is not None and report["usable"]
    assert report["levels"] == [7, 6, 5]
    assert report["observed_fraction"] == pytest.approx(len(np.unique(X, axis=0)) / 210)
    assert 0 < report["coverage"]["x0"]["min"] <= report["coverage"]["x0"]["mean"] <= 1
    assert report["duplicate_rows"] == 10
    mean, mask, counts = support.cell_tensor(logy)
    assert mask.sum() == len(np.unique(X, axis=0)) and counts.max() == 2
    from nsr_engine.separable import duplicate_noise

    noise = duplicate_noise(support, logy)
    assert noise["duplicate_cells"] == 10 and noise["max_abs"] == pytest.approx(math.log(1.01) / 2)
    scattered = {k: v + np.random.default_rng(0).normal(0, 1e-3, len(v)) for k, v in arrays.items()}
    assert detect_grid(scattered, ("x0", "x1", "x2"))[0] is None


def test_em_imputation_fills_holes_with_the_low_rank_model():
    rng = np.random.default_rng(0)
    factors = [rng.normal(size=(n, 2)) for n in (6, 7, 5)]
    T = cp_full(factors, 0.4)
    mask = rng.random(T.shape) > 0.3
    result = cp_als(np.where(mask, T, np.nan), mask, 2, starts=3, iterations=600)
    full = result.full()
    assert result.max_error < 1e-4
    assert np.abs(full - T)[~mask].max() < 1e-3        # holes are predicted, not just ignored


def test_als_recovers_planted_factors_up_to_gauge():
    rng = np.random.default_rng(2)
    factors = [rng.normal(size=(n, 2)) for n in (8, 6, 5)]   # three modes: CP is unique
    result = cp_als(cp_full(factors, 0.0), None, 2, starts=2, iterations=1000, offset=False)
    units, weights, norm = gauge(factors)
    np.testing.assert_allclose(result.full(), cp_full(units, 0.0, weights), atol=1e-6)
    for got, want in zip(result.factors, units):
        # Same column space; each unit column matches up to the canonical sign.
        for r in range(2):
            cos = abs(got[:, r] @ want[:, r]) / (np.linalg.norm(got[:, r]) * np.linalg.norm(want[:, r]))
            assert cos > 1 - 1e-6
    assert np.all(np.diff(np.abs(result.weights)) <= 0) and sorted(norm["order"]) == [0, 1]
    for A in result.factors:
        np.testing.assert_allclose(np.sqrt(np.mean(A ** 2, 0)), 1.0)
        assert (A.sum(0) >= 0).all()


@pytest.mark.parametrize("weighted", [False, True])
@pytest.mark.parametrize("constraints", ["none", "one", "two_with_offset"])
def test_span_constrained_normal_equations_match_kronecker_solve(weighted, constraints):
    rng = np.random.default_rng(1)
    X, K = rng.normal(size=(6, 35)), rng.normal(size=(35, 3))
    W = rng.random((6, 35)) if weighted else None
    B = rng.normal(size=(6, 2))
    cons = {"none": {}, "one": {1: B},
            "two_with_offset": {0: B, 2: np.c_[B[:, 0], np.ones(6)]}}[constraints]
    a, ca = mode_update(X, W, K, cons)
    b, cb = mode_update_kronecker(X, W, K, cons)
    np.testing.assert_allclose(a, b, atol=1e-9)
    for key in cons:
        np.testing.assert_allclose(ca[key], cb[key], atol=1e-9)
        np.testing.assert_allclose(a[:, key], cons[key] @ ca[key], atol=1e-12)


def test_span_constrained_als_keeps_column_in_span_and_absorbs_errors():
    rng = np.random.default_rng(4)
    factors = [rng.normal(size=(n, 2)) for n in (8, 7)]
    T = cp_full(factors, 0.0)
    # A slightly wrong formula for column 0 of mode 0.
    basis = (factors[0][:, 0] + 0.05 * rng.normal(size=8))[:, None]
    result = cp_als(T, None, 2, starts=1, iterations=200, constraints={(0, 0): basis}, offset=False)
    col = result.raw[0][:, 0]
    np.testing.assert_allclose(col, basis[:, 0] * result.coefficients[(0, 0)][0], atol=1e-10)
    # Re-solving the other factors absorbs part of the error of the fixed column.
    frozen = [factors[0].copy(), factors[1].copy()]
    frozen[0][:, 0] = basis[:, 0]
    assert result.max_error < np.abs(cp_full(frozen) - T).max()


def test_groupings_and_grouped_tensors_roundtrip():
    assert len(groupings(("a", "b", "c"), 16)) == 4
    assert len(groupings(("a", "b", "c", "d"), 16)) == 14
    parts = groupings(tuple("abcde"), 6, seed=3)
    assert len(parts) == 6 and (("a",), ("b",), ("c",), ("d",), ("e",)) in parts
    assert any(len(p) == 2 for p in parts) and parts == groupings(tuple("abcde"), 6, seed=3)
    T = np.arange(2 * 3 * 4.0).reshape(2, 3, 4)
    grouping = (("x0", "x2"), ("x1",))
    G = group_tensor(T, ["x0", "x1", "x2"], grouping)
    assert G.shape == (8, 3)
    np.testing.assert_array_equal(ungroup_tensor(G, T.shape, ["x0", "x1", "x2"], grouping), T)


def test_analysis_reports_errors_by_rank_and_grouping_on_training_rows():
    X, y = planted_grid(holes=0.2)
    arrays = {f"x{i}": X[:, i] for i in range(3)}
    cfg = SeparationConfig(enabled=True, **FAST)
    a = analyze(arrays, y, ("x0", "x1", "x2"), cfg, seed=0)
    assert a.report["source"] == "grid" and a.report["usable"]
    table = {tuple(tuple(g) for g in e["grouping"]): e for e in a.report["groupings"]}
    best = table[(("x0", "x2"), ("x1",))]
    # ln y = ln(x0) cos(x2) + 0.3 x1^2 exp(x2): rank 2 over {x0, x2} x {x1}.
    assert best["rank2"]["max_abs_log"] < 1e-5
    assert best["rank1"]["max_abs_log"] > 0.1
    assert a.report["best"]["rank"] >= 2
    b = analyze(arrays, y, ("x0", "x1", "x2"), cfg, seed=0)
    assert b.report["groupings"] == a.report["groupings"]          # deterministic


def test_surrogate_supplies_quantile_grid_for_scattered_rows():
    rng = np.random.default_rng(0)
    X = np.column_stack([rng.uniform(0.5, 3, 400), rng.uniform(1, 2, 400), rng.uniform(-1, 1, 400)])
    y = np.exp(np.log(X[:, 0]) * np.cos(X[:, 2]) + 0.3 * X[:, 1] ** 2 * np.exp(X[:, 2]))
    cfg = SeparationConfig(enabled=True, surrogate_levels=6, surrogate_rows=300, **FAST)
    a = analyze({f"x{i}": X[:, i] for i in range(3)}, y, ("x0", "x1", "x2"), cfg, seed=0)
    assert a.report["source"] == "surrogate"
    assert a.report["surrogate"]["oof_rmse"] < 0.05 and a.report["surrogate_levels"] == [6, 6, 6]
    assert a.log_tensor.mask.all() and a.log_tensor.values.shape == (6, 6, 6)


# -- stage 2: actions ---------------------------------------------------------

def test_layout_is_a_complete_prefix():
    for rank in (1, 2, 3):
        for groups in (2, 3):
            seq = separation_layout(rank, groups)
            tokens = [item[1] if item[0] == "tok" else "x0" for item in seq]
            assert compile_prefix(tokens, features=["x0"]) is not None
            assert sum(1 for t in tokens if t == "C") == rank + 1
            assert sum(1 for item in seq if item[0] == "child") == rank * groups


def test_variable_masks_are_enforced_in_children(sampled):
    policy, env, trace, arrays, y = sampled
    separated = [(k, info) for k, info in enumerate(env.infos) if info.separations]
    assert separated
    for k, info in separated:
        tokens = trace.tokens[k]
        for sep in info.separations:
            for j, (r, g) in enumerate(sep.children):
                child = tokens[sep.starts[j]:sep.ends[j]]
                used = {t for t in child if t in arrays}
                assert used <= set(sep.grouping[g])
    # The masks themselves are in the trace (so replay sees them).
    feature_ids = policy.feature_ids.tolist()
    decoder = [d for d in trace.decisions if not d.controller]
    assert any((~d.mask[:, feature_ids]).any() for d in decoder)


def test_replay_reproduces_log_probabilities_with_new_actions(sampled):
    policy, env, trace, _, _ = sampled
    heads = {d.head for d in trace.decisions}
    assert {RANK, GROUPING, SPLIT} <= heads
    ctrl = torch.cat([d.action for d in trace.decisions if d.controller and not d.head])
    assert (ctrl == policy.log_action).any() and (ctrl == policy.sep_action).any()
    torch.testing.assert_close(policy.replay(trace).log_prob, trace.log_prob, rtol=0, atol=0)
    parts = merge([subset(trace, [3]), subset(trace, [0, 5])])
    # Smaller batches only change float rounding in the batched matmuls.
    torch.testing.assert_close(policy.replay(parts).log_prob, trace.log_prob[[3, 0, 5]])


def test_children_targets_condition_decisions_and_hints_are_recorded(sampled):
    _, env, trace, _, _ = sampled
    info = next(i for i in env.infos if i.separations and i.linear_slots)
    sep = info.separations[0]
    assert len(info.linear_slots) == sep.rank + 1
    assert all(slot in info.theta_hints for slot in info.linear_slots)
    assert len(info.child_losses) >= len(sep.children)
    conditioned = [d for d in trace.decisions if d.cond is not None and (d.cond[:, 0] > 0).any()]
    assert conditioned


def test_oracle_restricts_rank_and_grouping():
    oracle = {"rank": 2, "grouping": [["x0", "x2"], ["x1"]]}
    policy, make_env, _, _ = separation_setup(oracle=oracle, bias_sep=8.0)
    env = make_env()
    policy.sample(8, 40, 12, 14, torch.Generator().manual_seed(2), env)
    seps = [s for i in env.infos for s in i.separations if len(s.tensor.variables) == 3]
    assert seps
    for s in seps:
        assert s.rank == 2 and s.grouping == (("x0", "x2"), ("x1",))


def test_disabled_separation_reproduces_012_sampler_token_for_token():
    golden = json.loads((ROOT / "tests/data/guided_012_golden.json").read_text())
    import platform

    here = {"system": platform.system(), "machine": platform.machine(),
            "torch": torch.__version__, "numpy": np.__version__}
    if here != golden["environment"]:
        pytest.skip("the 0.12 sampler fixture is bit-exact only where it was generated "
                    f"({golden['environment']}); this is {here}")
    source = (ROOT / "tests/data/make_guided_012_golden.py").read_text().split("out = {}")[0]
    namespace: dict = {}
    exec(compile(source, "make_guided_012_golden.py", "exec"), namespace)
    for name, case in (("plain", "case_plain"), ("decomposition", "case_decomp"),
                       ("context", "case_context")):
        trace, replayed = namespace[case]()
        assert [list(t) for t in trace.tokens] == golden[name]["tokens"]
        np.testing.assert_allclose(trace.log_prob.numpy(), golden[name]["log_prob"], rtol=0, atol=1e-6)
        np.testing.assert_allclose(replayed.detach().numpy(), golden[name]["replay"], rtol=0, atol=1e-6)


def test_gradients_reach_controller_decoder_heads_and_conditioning(sampled):
    policy, _, trace, _, _ = sampled
    policy.zero_grad()
    (-policy.replay(trace).log_prob.mean()).backward()
    for name in ("controller.proj.weight", "controller.embed.weight", "decoder.proj.weight",
                 "rank_head.weight", "rank_aux.weight", "group_query.weight", "group_phi.weight",
                 "group_aux.weight", "split_head.weight", "cond_controller.weight",
                 "cond_decoder.weight", "cond_feature"):
        parameter = dict(policy.named_parameters())[name]
        assert parameter.grad is not None and float(parameter.grad.abs().sum()) > 0, name


# -- export, scoring and configuration -----------------------------------------

def _context(config, X, y, **kwargs):
    model = engine(config, **kwargs)
    configure(model)
    frame, matrix, yy, features = prepare(model, X, y)
    return Context(model, config, frame, matrix, yy, features), model


TRUE = ("exp", "+", "C", "+", "*", "C", "*", "log", "x0", "cos", "x2",
        "*", "C", "*", "square", "x1", "exp", "x2")


def test_exported_expression_equals_in_search_prediction_on_every_row():
    X, y = planted_grid(holes=0.2)
    config = enable("progressive", "domain", "separation")
    ctx, _ = _context(config, X, y)
    entry = Entry(TRUE, fingerprint(TRUE, ctx.arity), 1)
    evaluate_new(ctx, entry, {k: 1.0 for k in range(3)}, [0, 1, 2])
    assert entry.report["winner"] == "separation_vp"     # the LP-projected warm start
    assert entry.reason is None and entry.point.score < 1e-8
    pred = entry.program.evaluate(ctx.arrays, entry.state.theta, ctx.n) * ctx.y_scale
    exported = eval_sympy_on(entry.point.sympy_expr, ctx.X_raw)
    np.testing.assert_allclose(exported, pred, rtol=1e-10, atol=0)
    assert entry.point.complexity == node_count(entry.point.sympy_expr, 10 ** 6)


def test_node_cap_is_enforced_on_the_inlined_tree():
    X, y = planted_grid(holes=0.0)
    config = enable("separation", separation=dict(separate=False))
    big, _ = _context(config, X, y, max_nodes=60, max_len=40)
    entry = Entry(TRUE, fingerprint(TRUE, big.arity), 1)
    evaluate_new(big, entry)
    size = entry.point.complexity
    assert size > len(TRUE)                       # inlining adds Abs, +1e-10, ... nodes
    small, _ = _context(config, X, y, max_nodes=size - 1, max_len=size - 1)
    entry = Entry(TRUE, fingerprint(TRUE, small.arity), 1)
    evaluate_new(small, entry)
    assert entry.point is None and small.rejections["export"]["node_cap"] == 1


def test_variable_projection_solves_outer_coefficients_by_lp():
    X, y = planted_grid(holes=0.0)
    config = enable("progressive", "separation")
    ctx, _ = _context(config, X, y)
    from nsr_engine.guided import _project_linear

    theta = _project_linear(ctx, TRUE, np.array([5.0, -2.0, 7.0]), [0, 1, 2])
    np.testing.assert_allclose(theta, [0.0, 1.0, 0.3], atol=1e-8)


def test_log_root_scoring_identity_at_small_errors():
    x = np.linspace(0.5, 2, 50)
    y = np.exp(np.sin(x) + x)
    for delta in (1e-2, 1e-3, 1e-4):
        bump = delta * np.cos(7 * x)
        log_error = float(np.max(np.abs((np.log(y) + bump) - np.log(y))))
        relative = float(np.max(np.abs(np.exp(np.log(y) + bump) / y - 1)))
        assert abs(relative - log_error) <= log_error ** 2
    # The child is fitted by absolute minimax on ln y; its loss matches the
    # true relative error of exp(child) to first order.
    program = compile_prefix(("+", "*", "C", "sin", "x0", "*", "C", "x0"), features=["x0"])
    pred, theta, loss = absolute_minimax(program, {"x0": x}, len(x), np.log(y) + 1e-3 * np.cos(9 * x),
                                         [np.ones(2) * 0.5], iterations=20)
    relative = float(np.max(np.abs(np.exp(pred) / y - 1)))
    assert loss < 2e-3 and abs(relative - float(np.max(np.abs(pred - np.log(y))))) < 1e-5
    signed = absolute_minimax(program, {"x0": x}, len(x), -np.sin(x) * 2, [np.ones(2)], iterations=20)
    assert signed[2] < 1e-8                         # signed targets are fine


def test_configuration_errors_and_roundtrip():
    with pytest.raises(ValueError, match="max_len=20 < 40"):
        configure(engine(enable("separation"), max_len=20, max_nodes=50))
    with pytest.raises(ValueError, match="search_max_free_consts=10 < 17"):
        configure(engine(enable("separation"), max_len=40, max_nodes=50, search_max_free_consts=10))
    with pytest.raises(ValueError, match="hierarchical"):
        configure(engine(enable("separation"), discovery_mode="flat"))
    configure(engine(enable("separation", separation=dict(separate=False)), max_len=7, max_nodes=50,
                     search_max_free_consts=2))     # LOG_ROOT alone needs no extra room
    with pytest.raises(ValueError, match="separation"):
        enable("separation", separation=dict(max_rank=0))
    with pytest.raises(ValueError, match="oracle"):
        enable("separation", separation=dict(oracle={"rank": 9, "grouping": [["x0"], ["x1"]]}))
    config = enable("separation", separation=dict(budget_splits=(1.0, 0.5)))
    assert NeuralDiscoveryConfig.from_dict(json.loads(json.dumps(config.to_dict()))) == config
    assert "separation" not in enable("progressive").to_dict()     # 0.12 fingerprints unchanged


def test_fit_with_separation_reports_analysis_and_promotes_separated_candidates():
    X, y = planted_grid(holes=0.1)
    config = enable("progressive", "domain", "separation",
                    progressive=dict(stage_iterations=(3, 5), stage_fractions=(0.5, 0.5),
                                     stage_min=(1, 1)),
                    separation=FAST)
    model = engine(config, n_iters=3, batch_size=10)
    front = model.fit(pd.DataFrame(X, columns=["a", "b", "c"]), y)
    stats = model.discovery_stats_
    assert stats["separability"]["usable"] and stats["separability"]["source"] == "grid"
    assert {"separation_rate", "log_root_rate", "separation_work"} <= set(stats["history"][0])
    assert model.discovery_report_["actual"]["work"]["separation_evaluations"] > 0
    assert front.points or front.empty_reason
    for point in front.points:
        assert point.complexity <= 48
        assert set(map(str, point.sympy_expr.free_symbols)) <= {"a", "b", "c"}


def test_head_choice_embeddings_cover_every_grouping_candidate():
    """Four inputs give 14 groupings; each candidate index has its own embedding."""
    rng = np.random.default_rng(0)
    X = np.stack(np.meshgrid(*[np.linspace(0.5, 2, 4)] * 4, indexing="ij"), -1).reshape(-1, 4)
    y = np.exp(np.sin(X[:, 0]) * X[:, 1] + X[:, 2] * np.cos(X[:, 3]))
    arrays = {f"x{i}": X[:, i] for i in range(4)}
    cfg = SeparationConfig(enabled=True, **FAST)
    lib = engine()._library(list(arrays), torch.device("cpu"))
    torch.manual_seed(0)
    policy = GuidedPolicy(lib, 6, 12, True, separation=cfg)
    with torch.no_grad():
        policy.controller.proj.bias[policy.sep_action] += 8
    sep_env = SeparationEnv(cfg, analyze(arrays, y, tuple(arrays), cfg), list(arrays))
    env = Environment(arrays, len(y), ARITY, y=y, separation=sep_env)
    trace = policy.sample(16, 40, 12, 14, torch.Generator().manual_seed(0), env)
    picks = torch.cat([d.action for d in trace.decisions if d.head == GROUPING])
    assert len(sep_env.groupings(tuple(arrays))) == 14 and int(picks.max()) >= 4
    torch.testing.assert_close(policy.replay(trace).log_prob, trace.log_prob, rtol=0, atol=0)
