"""0.13.1: child search, safe starts, failed-child fallback, stable export, search health."""

import json
import math
import os
import platform
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from nsr_engine import _guided_policy as gp
from nsr_engine._guided_policy import Environment, GuidedPolicy, SeparationEnv, merge, subset
from nsr_engine._structure import fingerprint
from nsr_engine.freeconst import compile_prefix
from nsr_engine.guided import Entry, _Health, evaluate_new
from nsr_engine.neural_config import NeuralDiscoveryConfig, SeparationConfig, enable
from nsr_engine.progressive import FitState, Problem, linear_slots, safe_starts, scaled_starts
from nsr_engine.separable import analyze

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_separable import ARITY, FAST, _context, engine, planted_grid  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
CHILD = dict(child_search=True, child_samples=3, min_child_room=0.1)


def child_setup(seed=0, bias_log=8.0, bias_sep=4.0, **overrides):
    X, y = planted_grid(0.2)
    arrays = {f"x{i}": X[:, i] for i in range(3)}
    cfg = SeparationConfig(enabled=True, **(FAST | CHILD | overrides))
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

    return policy, make_env, sep_env


@pytest.fixture(scope="module")
def searched():
    policy, make_env, sep_env = child_setup()
    env = make_env()
    trace = policy.sample(12, 40, 12, 14, torch.Generator().manual_seed(1), env)
    return policy, env, trace, sep_env


# -- options off -----------------------------------------------------------------

def test_options_off_reproduce_013_samples_and_fit_token_for_token():
    golden = json.loads((ROOT / "tests/data/separation_013_golden.json").read_text())
    here = {"system": platform.system(), "machine": platform.machine(),
            "torch": torch.__version__, "numpy": np.__version__}
    if here != golden["environment"]:
        pytest.skip(f"the 0.13.0 fixture is bit-exact only where it was generated ({golden['environment']})")
    from test_separable import separation_setup

    policy, make_env, _, _ = separation_setup()
    env = make_env()
    trace = policy.sample(12, 40, 12, 14, torch.Generator().manual_seed(1), env)
    assert [list(t) for t in trace.tokens] == golden["sample"]["tokens"]
    np.testing.assert_allclose(trace.log_prob.numpy(), golden["sample"]["log_prob"], rtol=0, atol=1e-6)
    for info, losses in zip(env.infos, golden["sample"]["child_losses"]):
        # Fitted values: equal up to BLAS summation order (thread count).
        np.testing.assert_allclose(info.child_losses, losses, rtol=1e-9, atol=1e-12)
    X, y = planted_grid(0.2)
    config = enable("progressive", "domain", "separation",
                    separation=dict(als_iterations=60, table_iterations=10, child_fit_iterations=4))
    model = engine(config, n_iters=3, batch_size=10)
    front = model.fit(pd.DataFrame(X, columns=["a", "b", "c"]), y)
    assert [p.equation for p in front.points] == golden["fit"]["equations"]
    assert model.discovery_report_["actual"]["solver_work"] == golden["fit"]["work"]


def test_new_fields_are_omitted_at_their_defaults():
    for config in (NeuralDiscoveryConfig(), enable("progressive", "domain"),
                   enable("progressive", "domain", "separation")):
        data = config.to_dict()
        assert "polish_reserve" not in data["progressive"]
        assert "safe_starts" not in data["domain"] and "stable_export" not in data["domain"]
        assert not {"child_search", "training_reward"} & set(data.get("separation", {}))
        assert NeuralDiscoveryConfig.from_dict(data) == config
    on = enable("separation", separation=dict(child_search=True, child_samples=5))
    assert on.to_dict()["separation"]["child_samples"] == 5
    assert NeuralDiscoveryConfig.from_dict(on.to_dict()) == on
    with pytest.raises(ValueError):
        enable("separation", separation=dict(child_budget="huge"))
    with pytest.raises(ValueError):
        enable("separation", separation=dict(min_child_room=1.5))


# -- child search ------------------------------------------------------------------

def test_child_search_replay_subset_and_merge_are_exact(searched):
    policy, _, trace, _ = searched
    assert len(trace.extra["clone_log_prob"]) > 0               # K > 1 clones were sampled
    replay = policy.replay(trace)
    torch.testing.assert_close(replay.log_prob, trace.log_prob, rtol=0, atol=1e-5)
    torch.testing.assert_close(replay.extra["clone_log_prob"], trace.extra["clone_log_prob"],
                               rtol=0, atol=1e-5)
    keep = [1, 4, 6]
    torch.testing.assert_close(policy.replay(subset(trace, keep)).log_prob, trace.log_prob[keep],
                               rtol=0, atol=1e-4)
    merged = merge([subset(trace, [k]) for k in keep] + [subset(trace, [0, 2])])
    torch.testing.assert_close(policy.replay(merged).log_prob, trace.log_prob[[1, 4, 6, 0, 2]],
                               rtol=0, atol=1e-4)
    # The gradient of a sample reaches the decoder through its selected children.
    policy.zero_grad()
    (-policy.replay(trace).log_prob.mean()).backward()
    assert float(policy.decoder.proj.weight.grad.abs().sum()) > 0


def test_selected_child_is_the_argmin_of_recorded_losses(searched):
    _, env, trace, _ = searched
    records = [x for info in env.infos for x in info.child_search]
    assert records
    for x in records:
        key = [(v if math.isfinite(v) else math.inf, n, k)
               for k, (v, n) in enumerate(zip(x["losses"], x["tokens"]))]
        assert min(key)[2] == x["selected"]
        assert len(x["losses"]) >= 3
    for info in env.infos:
        if info.child_search:
            # The winner's loss is the child loss that conditions the rest. A
            # winner's own nested children come first, so the winners' losses
            # form an ordered subsequence of the sample's child losses.
            remaining = iter(info.child_losses)
            assert all(any(v == w for v in remaining)
                       for w in (x["losses"][x["selected"]] for x in info.child_search))


def test_child_cache_is_deterministic_for_a_seed():
    caches, tokens = [], []
    for _ in range(2):
        policy, make_env, sep_env = child_setup()
        for batch in range(2):
            trace = policy.sample(8, 40, 12, 14, torch.Generator().manual_seed(batch), make_env())
            tokens.append(trace.tokens)
        caches.append(sep_env.child_cache)
    assert caches[0] == caches[1] and caches[0]
    assert tokens[:2] == tokens[2:]


def test_minimum_child_room_mask_is_respected(searched):
    _, env, _, sep_env = searched
    min_room = math.ceil(0.1 * 40)
    searchedchildren = [x for info in env.infos for x in info.child_search]
    assert searchedchildren and all(x["budget"] >= min_room for x in searchedchildren)
    assert sep_env.counter["min_room_decisions"] > 0
    assert sep_env.counter["min_room_binds"] > 0


def test_child_credit_updates_clone_log_probs(searched):
    policy, env, trace, _ = searched
    sep = SeparationConfig(enabled=True, **(CHILD | dict(child_credit_weight=1.0)))
    health = _Health(sep, policy)
    term, info = health.loss_terms(env)(policy.replay(trace))
    assert term is not None and term.requires_grad and "child_credit_mean" in info
    assert health.baselines


# -- stage 2: safe starts and failed children -----------------------------------------

def _nested(rng, depth):
    """Random nested exp/pow structure; constants inside every growth argument."""
    if depth == 0:
        return [f"x{rng.integers(3)}"]
    kind = rng.integers(4)
    inner = _nested(rng, depth - 1)
    if kind == 0:
        return ["exp", "*", "C"] + inner
    if kind == 1:
        return ["powC"] + inner
    if kind == 2:
        return ["+", "C", "*", "C"] + inner
    return ["*", "expC"] + inner + _nested(rng, depth - 1)


def test_safe_starts_are_finite_where_013_starts_overflow():
    rng = np.random.default_rng(0)
    arrays = {f"x{i}": np.linspace(-900.0 + 300 * i, 900.0, 200) for i in range(3)}
    y = np.linspace(1.0, 4.0, 200)
    hard = 0
    for _ in range(400):
        tokens = _nested(rng, int(rng.integers(2, 5)))
        program = compile_prefix(tokens, features=list(arrays))
        if program is None or not program.n_params:
            continue
        problem = Problem(program, arrays, y)
        m = program.n_params
        old = [np.ones(m), -np.ones(m), np.full(m, 3.0), np.full(m, -3.0)] + scaled_starts(program, arrays, y)
        if any(np.isfinite(problem.loss(s)) for s in old):
            continue
        hard += 1
        assert any(np.isfinite(problem.loss(s)) for s in safe_starts(program, arrays, y)), tokens
    assert hard >= 10


def test_linear_slots_are_jointly_affine():
    program = compile_prefix(("+", "C", "+", "*", "C", "exp", "*", "C", "x0", "*", "x0", "C"),
                             features=["x0"])
    slots = linear_slots(program)
    assert slots == [0, 1, 3]
    x = {"x0": np.linspace(0.1, 1, 9)}
    theta = np.array([0.5, 2.0, 0.3, -1.0])
    base = program.evaluate(x, np.where(np.isin(np.arange(4), slots), 0.0, theta))
    total = base.copy()
    for s in slots:
        unit = np.where(np.isin(np.arange(4), slots), 0.0, theta)
        unit[s] = 1.0
        total += theta[s] * (program.evaluate(x, unit) - base)
    np.testing.assert_allclose(total, program.evaluate(x, theta))


def test_failed_child_fallback_gives_a_finite_hint_start(monkeypatch):
    monkeypatch.setattr(gp, "_child_fit", lambda *a, **k: (None, (), math.inf))
    policy, make_env, _ = child_setup(child_search=False, min_child_room=0.0, failed_child_fallback=True)
    env = make_env()
    trace = policy.sample(12, 40, 12, 14, torch.Generator().manual_seed(1), env)
    checked = 0
    for tokens, info in zip(trace.tokens, env.infos):
        if not info.separations:
            continue
        program = compile_prefix(tokens, features=list(env.arrays))
        start = np.ones(program.n_params)
        for slot, value in info.theta_hints.items():
            start[slot] = value
        for sep in info.separations:
            if sep.slot.sep is not None:
                continue        # nested: its constants belong to a failed outer child
            assert sep.failed == set(range(sep.rank))
            positions = [gp.count_params(tokens[:p]) for p in sep.scale_positions]
            assert all(start[s] == 0.0 for s in positions[1:])     # every C_r starts switched off
        out = program.evaluate(env.arrays, start)
        assert out is not None and np.isfinite(out).all()
        checked += 1
    assert checked


# -- stage 3: export ---------------------------------------------------------------------

UNSTABLE = [  # synthetic structures whose printed form SymPy rewrites on parsing
    (("/", "/", "+", "cos", "exp", "exp", "x1", "x2", "x1", "C"), (1.036,)),
    (("*", "C", "exp", "+", "x2", "log", "-", "x0", "x2"), (1.982,)),
    (("sqrt", "*", "square", "sqrt", "x1", "C"), (1.401,)),
    (("log", "*", "square", "sqrt", "*", "cos", "exp", "C", "cos", "x2", "C"), (1.144, 1.903)),
]


@pytest.mark.parametrize("tokens,theta", UNSTABLE)
def test_stable_export_round_trips_by_value(tokens, theta):
    from nsr_engine._expr import eval_sympy_on, require_sympy

    sp = require_sympy()
    X, y = planted_grid(0.0)
    for stable in (False, True):
        config = enable("progressive", "domain", domain=dict(stable_export=stable))
        ctx, model = _context(config, X, y, unary_ops=["exp", "log", "sin", "cos", "square", "sqrt"])
        entry = Entry(tokens, fingerprint(tokens, ctx.arity), 1, program=model._compile(tokens),
                      state=FitState(np.array(theta), 0.0))
        if not stable:
            with pytest.raises(ValueError, match="unstable_serialization"):
                ctx.point(entry, "screen")
            continue
        point = ctx.point(entry, "screen")
        assert str(sp.sympify(point.equation)) == point.equation          # a printed fixed point
        pred = entry.program.evaluate(ctx.arrays, np.array(theta), ctx.n) * ctx.y_scale
        np.testing.assert_allclose(eval_sympy_on(sp.sympify(point.equation), ctx.X_raw), pred,
                                   rtol=1e-10, atol=0)


def test_safe_start_families_are_reported_in_fits():
    X, y = planted_grid(0.0)
    tokens = ("+", "C", "*", "C", "exp", "*", "C", "exp", "*", "C", "x0")
    config = enable("progressive", "domain", domain=dict(safe_starts=True))
    ctx, _ = _context(config, X * 40, y)
    entry = Entry(tokens, fingerprint(tokens, ctx.arity), 1)
    evaluate_new(ctx, entry)
    assert entry.reason is None
    assert {"safe", "safe_lp", "shrink"} <= set(ctx.start_families["total"])


# -- stage 4: search health -----------------------------------------------------------------

def test_collapse_guard_restores_head_entropy():
    policy, make_env, _ = child_setup(child_search=False, min_child_room=0.0, bias_sep=8.0)
    with torch.no_grad():
        policy.rank_head.bias[0] += 50.0                 # a degenerate rank head
    trace = policy.sample(16, 40, 12, 14, torch.Generator().manual_seed(1), make_env())
    assert trace.extra["head_entropy"]["rank"] < 1e-6
    sep = SeparationConfig(enabled=True, collapse_new_rate=0.2, collapse_batches=3)
    health = _Health(sep, policy)
    assert [health.collapsed(0.05) for _ in range(3)] == [False, False, True]
    assert not health.collapsed(0.5)
    policy.restart_heads(7)
    trace = policy.sample(16, 40, 12, 14, torch.Generator().manual_seed(1), make_env())
    assert trace.extra["head_entropy"]["rank"] > 0.3


def test_entropy_floor_penalizes_low_head_entropy():
    policy, make_env, _ = child_setup(child_search=False, min_child_room=0.0)
    with torch.no_grad():
        policy.rank_head.bias[0] += 10.0
    env = make_env()
    trace = policy.sample(16, 40, 12, 14, torch.Generator().manual_seed(1), env)
    sep = SeparationConfig(enabled=True, head_entropy_floor=0.5, head_entropy_weight=1.0)
    term, info = _Health(sep, policy).loss_terms(env)(policy.replay(trace))
    assert term is not None and info["head_entropy_deficit"] > 0
    policy.zero_grad()
    term.backward()
    assert float(policy.rank_head.bias.grad.abs().sum()) > 0


# -- planted recovery (slow) -----------------------------------------------------------------

# Fixed before the first run; the rate is reported, not tuned.
RECOVERY_SEEDS = (1, 2, 3, 4, 5)
RECOVERY_SEPARATION = dict(
    max_rank=3, child_search=True, child_samples=4, child_budget="equal", min_child_room=0.0625,
    child_search_iterations=24, child_projection=True, child_cache_size=3, child_cache_offer=1,
    child_credit_weight=0.5, child_credit_decay=0.9, cp_refine_iterations=100,
    failed_child_fallback=True, resolve_cache=True, head_entropy_floor=0.15, head_entropy_weight=0.05,
    collapse_new_rate=0.1, collapse_batches=5, training_reward="log_ratio")


def recovery_run(seed, batches=60):
    """One planted rank-3 log-separable fit with the oracle rank and grouping."""
    sys.path.insert(0, str(ROOT / "examples"))
    from separable_fix_generators import make_g

    from nsr_engine import NSREngine

    torch.set_num_threads(1)
    data = make_g(seed, levels=12, coverage=1.0, noise=0.0)
    grouping = data["description"]["grouping"]
    config = enable("progressive", "domain", "separation",
                    separation=RECOVERY_SEPARATION | dict(oracle=dict(rank=3, grouping=grouping)),
                    domain=dict(safe_starts=True, stable_export=True),
                    progressive=dict(polish_reserve=0.1))
    model = NSREngine(
        discovery_mode="hierarchical", score_metric="max_abs_relative", constant_fit="relative_slp",
        const_mode="free", standardize=False, affine_reward=False, boosting=False, save_front=False,
        max_nodes=120, max_len=110, max_depth=16, search_max_free_consts=42, refine_max_free_consts=42,
        n_iters=batches, batch_size=16, lambda_grid=[0.005], elite_frac=0.2, lr=1e-3,
        entropy_weight=0.005, reinforce_all_valid=True, reward_epsilon=1e-12, const_fit_max_nfev=13,
        refine_max_nfev=81, const_fit_rows=600, binary_ops=["+", "-", "*", "/"],
        unary_ops=["exp", "log", "sin", "cos", "sqrt", "square"], hidden_dim=64, embed_dim=24,
        random_state=seed, neural_config=config)
    X = pd.DataFrame(data["X"], columns=["x0", "x1", "x2"])
    front = model.fit(X, data["y"])
    best = min(front.points, key=lambda p: p.score)
    return dict(seed=seed, E=float(best.score), nodes=best.complexity, equation=best.equation)


@pytest.mark.slow
@pytest.mark.skipif(not os.environ.get("NSR_PLANTED_RECOVERY"),
                    reason="about 20-45 minutes on 4 cores; set NSR_PLANTED_RECOVERY=1 to run")
@pytest.mark.xfail(strict=False, reason=(
    "measured 0/5 at these fixed settings on 2026-12-19 (best E 0.043-0.17 after 60 batches of 16); "
    "see docs/separable_discovery.md, 'Planted recovery'"))
def test_child_search_recovers_a_planted_log_separable_target():
    import multiprocessing as mp
    import os

    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        os.environ.setdefault(name, "1")
    with mp.get_context("spawn").Pool(min(4, len(RECOVERY_SEEDS))) as pool:
        results = pool.map(recovery_run, RECOVERY_SEEDS)
    recovered = [r for r in results if r["E"] <= 1e-4]
    print("planted recovery:", f"{len(recovered)}/{len(results)}",
          [(r["seed"], f"{r['E']:.2e}") for r in results])
    assert recovered, results
