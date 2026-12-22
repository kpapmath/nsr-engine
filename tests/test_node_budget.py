"""0.13.2: node-aware budgets, and the 0.13.1 fixture with the new options off."""

import json
import platform
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent / "data"))

ROOT = Path(__file__).resolve().parents[1]


def _here():
    return {"system": platform.system(), "machine": platform.machine(),
            "torch": torch.__version__, "numpy": np.__version__}


def test_options_off_reproduce_0131_child_search_and_fit():
    golden = json.loads((ROOT / "tests/data/separation_0131_golden.json").read_text())
    if _here() != golden["environment"]:
        pytest.skip(f"the 0.13.1 fixture is bit-exact only where it was generated ({golden['environment']})")
    from make_separation_0131_golden import fit, sample

    got = sample()
    assert got["tokens"] == golden["sample"]["tokens"]
    np.testing.assert_allclose(got["log_prob"], golden["sample"]["log_prob"], rtol=0, atol=1e-6)
    np.testing.assert_allclose(got["clone_log_prob"], golden["sample"]["clone_log_prob"], rtol=0, atol=1e-6)
    for mine, theirs in zip(got["child_losses"], golden["sample"]["child_losses"]):
        np.testing.assert_allclose(mine, theirs, rtol=1e-9, atol=1e-12)
    got = fit()
    assert got["equations"] == golden["fit"]["equations"]
    assert got["work"] == golden["fit"]["work"]


# -- shared fixtures ---------------------------------------------------------------------

from nsr_engine.neural_config import enable  # noqa: E402
from nsr_engine.node_cost import NodeCosts, exported_nodes  # noqa: E402


def _child(**overrides):
    from test_child_search import child_setup

    return child_setup(**overrides)


GRAMMARS = {
    "test": None,   # the ARITY of test_separable (with reciprocal)
    "benchmark": dict(binary_ops=["+", "-", "*", "/"],
                      unary_ops=["exp", "log", "sin", "cos", "sqrt", "square"]),
}


# -- Stage 1: projected against exported nodes -----------------------------------------------

@pytest.mark.parametrize("grammar", sorted(GRAMMARS))
def test_projection_matches_export_for_every_token_with_leaf_arguments(grammar):
    from test_separable import engine

    options = GRAMMARS[grammar] or {}
    lib = engine(**options)._library(["x0", "x1", "x2"], torch.device("cpu"))
    vocab = lib.vocab[:len(lib.arity)]
    arity = [int(a) for a in lib.arity.tolist()]
    nc = NodeCosts(vocab, arity)
    is_var = [t in ("x0", "x1", "x2") for t in vocab]
    for t, a in enumerate(arity):
        tokens = [vocab[t]] + ["x0", "x1"][:a]
        ids = [t] + [vocab.index(v) for v in tokens[1:]]
        assert nc.project(ids, arity, is_var) == exported_nodes(tokens, ["x0", "x1", "x2"]), tokens


def test_node_masks_keep_separated_samples_near_the_cap_and_report_the_rate():
    """Projected equals exported for most samples; separated overruns are rare and small.

    The guarantee is not exact: SymPy rewrites (flattening, like terms) can
    raise a partial tree's exact count after its tokens are committed, and
    exact corrections run only near a limit. Rates measured on 2026-12-21:
    55/95 exact, 3/71 separated samples over the cap by 1-5 nodes (caps
    40/60, seeds 0-2, macOS); on Linux CI 1/38 over, by 12 nodes. Samples
    differ by platform (floating point), so only the rate is bounded
    tightly. The engine still rejects those at export.
    """
    exact = total = sep = sep_over = 0
    worst = 0
    for seed in (0, 1):
        for cap in (40, 60):
            policy, make_env, _ = _child(seed=seed, node_budget=True)
            env = make_env()
            env.max_nodes = cap
            trace = policy.sample(12, cap, 12, 14, torch.Generator().manual_seed(seed + 5), env)
            for tokens, info in zip(trace.tokens, env.infos):
                n = exported_nodes(tokens, list(env.arrays))
                if n is None:
                    continue
                total += 1
                exact += n == info.projected_nodes
                if info.separations:
                    sep += 1
                    sep_over += n > cap
                    worst = max(worst, n - cap)
    print(f"projected == exported: {exact}/{total}; separated over the cap: {sep_over}/{sep}, worst +{worst}")
    assert sep >= 10
    assert exact >= 0.4 * total
    assert sep_over <= 0.1 * sep and worst <= 0.25 * 60


def test_node_masks_cut_the_node_cap_rejections_of_separated_samples():
    def over(node_budget):
        policy, make_env, _ = _child(node_budget=node_budget)
        env = make_env()
        env.max_nodes = 30
        trace = policy.sample(24, 40, 12, 14, torch.Generator().manual_seed(1), env)
        return sum((exported_nodes(t, list(env.arrays)) or 0) > 30
                   for t, info in zip(trace.tokens, env.infos) if info.separations)

    assert over(True) < over(False)


def test_node_budget_replay_is_exact():
    policy, make_env, _ = _child(node_budget=True, child_dedupe=True, child_select=("loss", "nodes"),
                                 child_select_tolerance=0.05, child_constant_guard=1e3,
                                 child_cache_no_repeat=True, child_cache_offer_prob=0.5)
    env = make_env()
    env.max_nodes = 48
    trace = policy.sample(12, 40, 12, 14, torch.Generator().manual_seed(1), env)
    replay = policy.replay(trace)
    assert torch.allclose(replay.log_prob, trace.log_prob, atol=1e-6)


def test_config_check_is_in_nodes():
    from test_separable import engine

    config = enable("separation", separation=dict(node_budget=True, max_rank=4, min_child_room=0.25))
    with pytest.raises(ValueError):
        engine(config, max_nodes=20, max_len=200).fit(pd.DataFrame({"a": [1.0, 2.0, 3.0], "b": [1.0, 2.0, 3.0]}),
                                                       np.array([1.0, 2.0, 3.0]))


# -- Stage 2: delayed credit -----------------------------------------------------------------

def _credit_fit(seed=3):
    from test_separable import engine, planted_grid

    X, y = planted_grid(0.2)
    config = enable("progressive", "domain", "separation", "exploration",
                    separation=dict(child_search=True, child_samples=2, min_child_room=0.0625,
                                    als_iterations=40, table_iterations=10, child_fit_iterations=3,
                                    delayed_credit_weight=0.5, vp_all=True, rank_baseline=True),
                    progressive=dict(train_promote_every=1, screen_per_constant=0.25))
    model = engine(config, n_iters=4, batch_size=8, random_state=seed)
    front = model.fit(pd.DataFrame(X, columns=["a", "b", "c"]), y)
    return model, front


def test_delayed_credit_is_deterministic_and_reported():
    m1, f1 = _credit_fit()
    m2, f2 = _credit_fit()
    s1, s2 = m1.discovery_stats_["delayed_credit"], m2.discovery_stats_["delayed_credit"]
    assert s1 == s2
    assert s1["promotions"] >= 3 and s1["promoted"] >= 1
    assert [p.equation for p in f1.points] == [p.equation for p in f2.points]


def test_delayed_credit_terms_use_exact_replay():
    from nsr_engine._guided_policy import subset
    from nsr_engine.guided import _DelayedCredit
    from nsr_engine.neural_config import SeparationConfig

    policy, make_env, _ = _child()
    env = make_env()
    trace = policy.sample(6, 40, 12, 14, torch.Generator().manual_seed(2), env)
    credit = _DelayedCredit(SeparationConfig(enabled=True, delayed_credit_weight=1.0, delayed_credit_decay=0.5))
    credit.remember(trace, trace.tokens, [1.0] * 6, batch=0)
    credit.credit(trace.tokens[2], 0.3, batch=2)
    term, info = credit.terms(policy)
    expected = -1.0 * 0.3 * 0.5 ** 2 * policy.replay(subset(trace, [2])).log_prob.mean()
    assert info["delayed_credit_items"] == 1
    assert torch.allclose(term, expected) and torch.allclose(
        policy.replay(subset(trace, [2])).log_prob, trace.log_prob[2:3], atol=1e-6)
    assert credit.terms(policy)[0] is None     # consumed once


# -- Stage 3: collapse guard and cache ---------------------------------------------------------

def _health(**overrides):
    from nsr_engine.guided import _Health
    from nsr_engine.neural_config import SeparationConfig

    sep = SeparationConfig(enabled=True, collapse_new_rate=0.1, collapse_batches=2, **overrides)
    return _Health(sep, policy=None)


def test_collapse_guard_cooldown_suppresses_quick_restarts():
    h = _health(collapse_cooldown=5)
    fired = []
    for _ in range(12):
        if h.collapsed(0.0):
            h.record_restart(None, 0.0)
            fired.append(h.batch)
    assert fired == [2, 8]
    assert h.suppressed["cooldown"] > 0


def test_collapse_guard_restarts_only_heads_below_the_floor_and_gives_up():
    h = _health(collapse_per_head=True, head_entropy_floor=0.2, collapse_give_up=2)
    assert h.restart_heads_for({"rank": 0.05, "grouping": 0.5, "log": 0.1}) == ["rank", "log"]
    assert h.restart_heads_for({"rank": 0.5}) == []
    for _ in range(12):
        if h.collapsed(0.0):
            h.record_restart(["rank"], 0.0)
    assert h.gave_up and len(h.events) == 2 and h.suppressed.get("gave_up")


def test_restart_heads_resets_only_the_named_heads():
    policy, _, _ = _child()
    before = {k: v.clone() for k, v in policy.state_dict().items()}
    policy.restart_heads(7, ["rank"])
    after = policy.state_dict()
    changed = {k for k in before if not torch.equal(before[k], after[k])}
    assert changed and all(k.startswith(("rank_head", "rank_aux")) for k in changed)


def test_cache_offers_never_rebuild_a_selected_structure():
    policy, make_env, sep_env = _child(child_cache_size=3, child_cache_offer=1, child_cache_no_repeat=True)
    selected = set()
    forced_wins = 0
    for batch in (0, 0, 1, 1, 2, 2, 3, 3):    # repeated seeds re-sample the same prefixes
        env = make_env()
        policy.sample(10, 40, 12, 14, torch.Generator().manual_seed(batch), env)
        winners = [r for info in env.infos for r in info.child_search]
        for r in winners:
            if r["forced"][r["selected"]]:
                forced_wins += 1
                assert r["pair"] not in selected
        selected |= {r["pair"] for r in winners}
    if not sep_env.counter.get("child_cache_offers", 0) and not sep_env.counter.get("child_cache_duplicates", 0):
        pytest.skip("no cache hit was sampled on this platform; the invariant above held vacuously")
    assert sep_env.counter.get("child_cache_duplicates", 0) >= 1
    print("forced wins", forced_wins, "duplicates withheld", sep_env.counter["child_cache_duplicates"])


# -- Stage 5: numerical failures -------------------------------------------------------------

def test_injected_svd_failure_fails_the_separation_not_the_sample(monkeypatch):
    import nsr_engine.separable as separable

    def broken(*args, **kwargs):
        raise np.linalg.LinAlgError("SVD did not converge")

    policy, make_env, sep_env = _child()
    monkeypatch.setattr(separable, "cp_als", broken)
    env = make_env()
    trace = policy.sample(8, 40, 12, 14, torch.Generator().manual_seed(1), env)
    assert len(trace.tokens) == 8
    assert sep_env.counter["numeric_failures"] >= 1
    assert sep_env.counter["numeric_failures_by"]["cp_als"] >= 1
    separated = [i for i in env.infos if i.separations]
    assert separated and all(set(range(s.rank)) <= s.failed for i in separated for s in i.separations)


def test_injected_svd_failure_in_stage1_leaves_the_table_usable(monkeypatch):
    import nsr_engine.separable as separable
    from nsr_engine.neural_config import SeparationConfig
    from test_separable import FAST, planted_grid

    real = separable.cp_als
    calls = []

    def flaky(*args, **kwargs):
        calls.append(1)
        if len(calls) % 2:
            raise np.linalg.LinAlgError("SVD did not converge")
        return real(*args, **kwargs)

    monkeypatch.setattr(separable, "cp_als", flaky)
    X, y = planted_grid(0.2)
    arrays = {f"x{i}": X[:, i] for i in range(3)}
    analysis = separable.analyze(arrays, y, tuple(arrays), SeparationConfig(enabled=True, **FAST), seed=0)
    assert analysis.report["numeric_failures"]
    assert any(np.isfinite(v) for v in analysis.table.values())
    assert any(not np.isfinite(v) for v in analysis.table.values())


def test_structured_cp_refine_matches_dense_on_a_small_grid_and_is_fast_at_19x24x23():
    import time

    from nsr_engine.separable import cp_als, cp_full, cp_refine

    rng = np.random.default_rng(0)
    F = [rng.uniform(0.5, 2, (n, 2)) for n in (6, 7, 5)]
    T = np.log(cp_full(F) + 0.3)
    r0 = cp_als(T, None, 2, starts=2, iterations=40, seed=1)
    dense = cp_refine(T, None, r0, iterations=60)
    structured = cp_refine(T, None, r0, iterations=60, method="structured")
    assert structured.max_error <= r0.max_error
    assert structured.max_error <= 1.5 * dense.max_error + 1e-12

    F = [rng.uniform(0.5, 2, (n, 3)) for n in (19, 24, 23)]
    T = np.log(cp_full(F) + 0.3)
    r0 = cp_als(T, None, 3, starts=2, iterations=40, seed=1)
    t0 = time.perf_counter()
    counter = {}
    refined = cp_refine(T, None, r0, iterations=60, method="structured", counter=counter)
    assert time.perf_counter() - t0 < 10.0
    assert refined.max_error <= r0.max_error
    assert counter["als_cells"] > 0


# -- planted recovery (slow) -----------------------------------------------------------------

RECOVERY_SEEDS_0132 = (1, 2, 3, 4, 5)


def recovery_run_0132(seed, batches=60):
    """Planted rank-3 log-separable target on a full 19x24x23 grid, no noise,
    oracle rank and grouping, total exported size <= 100 (suite h generator)."""
    sys.path.insert(0, str(ROOT / "examples"))
    from separable_fix2_arms import (CHILD_SEPARATION, CREDIT_PROGRESSIVE, CREDIT_SEPARATION,
                                     FIX_DOMAIN, FIX_PROGRESSIVE, FIX_SEPARATION, FULL_SEPARATION,
                                     NODES_SEPARATION)
    from separable_fix2_generators import make_h

    from nsr_engine import NSREngine

    torch.set_num_threads(1)
    data = make_h(seed, cap=100, levels=[19, 24, 23], coverage=1.0, noise=0.0)
    grouping = data["description"]["grouping"]
    separation = (dict(max_rank=3) | FIX_SEPARATION | CHILD_SEPARATION | NODES_SEPARATION | CREDIT_SEPARATION
                  | FULL_SEPARATION | dict(oracle=dict(rank=3, grouping=grouping)))
    config = enable("progressive", "domain", "separation", separation=separation, domain=dict(FIX_DOMAIN),
                    progressive=FIX_PROGRESSIVE | CREDIT_PROGRESSIVE)
    model = NSREngine(
        discovery_mode="hierarchical", score_metric="max_abs_relative", constant_fit="relative_slp",
        const_mode="free", standardize=False, affine_reward=False, boosting=False, save_front=False,
        max_nodes=100, max_len=110, max_depth=16, search_max_free_consts=42, refine_max_free_consts=42,
        n_iters=batches, batch_size=16, lambda_grid=[0.005], elite_frac=0.2, lr=1e-3,
        entropy_weight=0.005, reinforce_all_valid=True, reward_epsilon=1e-12, const_fit_max_nfev=13,
        refine_max_nfev=81, const_fit_rows=600, binary_ops=["+", "-", "*", "/"],
        unary_ops=["exp", "log", "sin", "cos", "sqrt", "square"], hidden_dim=64, embed_dim=24,
        random_state=seed, neural_config=config)
    X = pd.DataFrame(data["X"], columns=["x0", "x1", "x2"])
    front = model.fit(X, data["y"])
    best = min(front.points, key=lambda p: p.score)
    return dict(seed=seed, E=float(best.score), nodes=best.complexity, equation=best.equation,
                planted_nodes=data["description"]["planted_nodes"])


@pytest.mark.slow
@pytest.mark.skipif(not __import__("os").environ.get("NSR_PLANTED_RECOVERY"),
                    reason="about 100 minutes on 4 cores; set NSR_PLANTED_RECOVERY=1 to run")
@pytest.mark.xfail(strict=False, reason=(
    "measured 0/5 at these fixed settings on 2026-12-22 (best E 0.054-0.21 after 60 batches of 16, "
    "64-86 nodes); see docs/separable_discovery.md, 'Measured results (0.13.2)'"))
def test_full_options_recover_a_planted_rank3_target_within_100_nodes():
    import multiprocessing as mp
    import os

    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        os.environ.setdefault(name, "1")
    with mp.get_context("spawn").Pool(min(4, len(RECOVERY_SEEDS_0132))) as pool:
        results = pool.map(recovery_run_0132, RECOVERY_SEEDS_0132)
    recovered = [r for r in results if r["E"] <= 1e-4]
    print("planted recovery 0.13.2:", f"{len(recovered)}/{len(results)}",
          [(r["seed"], f"{r['E']:.2e}", r["nodes"]) for r in results])
    assert recovered, results
