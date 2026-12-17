"""Cross-check search, final scoring, and Pareto selection."""

import numpy as np
import pytest
import torch

from nsr_engine import NSREngine, ParetoFront, ParetoPoint, PrefixEvaluator
from nsr_engine.engine import _GRUPolicy, _OOCExpr, _sample_batch, _sequence_log_probs
from nsr_engine.main import _build_engine, _fit_front, parse_args


@pytest.mark.parametrize("metric", ["mse", "r2"])
def test_dominance_matches_pairwise_rule_in_original_order(metric):
    rng = np.random.default_rng(16)
    values = [np.nan, np.inf, -np.inf, 0.1, 0.1, 0.3, 0.2]
    points = [
        ParetoPoint(str(i), None, int(rng.integers(1, 8)), value, metric)
        for i, value in enumerate(values * 8)
    ]
    expected = [
        p for p in points
        if not any(
            q.complexity <= p.complexity and q.score <= p.score
            and (q.complexity < p.complexity or q.score < p.score)
            for q in points
        )
    ]
    assert ParetoFront(points).dominance_filter().points == expected


@pytest.mark.parametrize("metric", ["lp", "rmse", "mbd", "r2", "adjusted_r2", "mae"])
@pytest.mark.parametrize("affine", [True, False])
def test_training_exact_and_streaming_scores_agree(metric, affine):
    pytest.importorskip("pyarrow")
    engine = NSREngine(score_metric=metric, metric_q=2, affine_reward=affine, standardize=False)
    x = np.array([1., 2., np.nan, 3., 4., 7., 8.])
    y = np.array([1., 3., 2., np.nan, 4., 3., 5.])
    arrays = {"x": x}
    engine._reset_fit_state(["x"])
    candidates = [_OOCExpr((token,), 1, 0.0) for token in ("x", "1.0")]

    class Store:
        def gather(self, rows):
            return {"x": x[rows]}, y[rows]

    fixed = engine._exact_eval_arrays(candidates, arrays, y)
    compiled = engine._exact_eval_compiled(candidates, arrays, y)
    streamed = engine._exact_score_streaming(candidates, Store(), 0, len(y), 2)
    for i, pred in enumerate((x, np.ones_like(x))):
        mask = np.isfinite(y) & np.isfinite(pred)
        score = engine._score(pred[mask], y[mask])
        assert fixed[i][1] == pytest.approx(score)
        assert compiled[i][1:] == pytest.approx(fixed[i][1:])
        assert streamed[i][1:] == pytest.approx(fixed[i][1:])
        if metric == "lp":
            _, _, b0, b1 = fixed[i]
            residual = y[mask] - (b0 + b1 * pred[mask])
            assert score == pytest.approx(np.sqrt(np.mean(residual ** 2)))


def test_cli_separate_constant_limits_and_lp_refinement(monkeypatch):
    monkeypatch.setattr("sys.argv", [
        "nsr-engine", "--no-boosting", "--constant-opt", "--score-metric", "lp",
        "--metric-q", "3", "--refine-max-free-consts", "9", "--search-max-free-consts", "4",
    ])
    args = parse_args()
    engine = _build_engine(args)
    assert engine.search_max_free_consts == 4
    assert not engine.refine_constants
    monkeypatch.setattr(NSREngine, "fit", lambda *args: ParetoFront([]))
    monkeypatch.setattr("nsr_engine.main.optimize_front", lambda *args, **kwargs: kwargs)
    options = _fit_front(args, None, None)
    assert options["metric_q"] == 3
    assert options["max_free_consts"] == 9


@pytest.mark.parametrize("flags", [[], ["--no-constant-opt"]])
def test_cli_skips_unrequested_constant_refinement(monkeypatch, flags):
    monkeypatch.setattr("sys.argv", ["nsr-engine", "--no-boosting", *flags])
    args = parse_args()
    assert not _build_engine(args).refine_constants
    front = ParetoFront([])
    monkeypatch.setattr(NSREngine, "fit", lambda *args: front)
    monkeypatch.setattr("nsr_engine.main.optimize_front", lambda *a, **k: pytest.fail())
    assert _fit_front(args, None, None) is front


def test_cli_rejects_removed_constant_limit_alias(monkeypatch):
    monkeypatch.setattr("sys.argv", ["nsr-engine", "--max-free-consts=9"])
    with pytest.raises(SystemExit) as exc:
        parse_args()
    assert exc.value.code == 2


def test_replay_matches_sampled_log_probabilities_and_gradients():
    device = torch.device("cpu")
    engine = NSREngine(const_mode="fixed", binary_ops=("+", "pow"))
    lib = engine._library(["x", "y"], device)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(7)
        policy = _GRUPolicy(len(lib.vocab), 8, 12)
        seqs, logp, entropy = _sample_batch(policy, lib, 32, 8, device, True, 3)
    assert len(set(map(len, seqs))) > 1
    replay = _sequence_log_probs(policy, lib, seqs, 8, device, True, 3)
    torch.testing.assert_close(replay, logp)
    params = tuple(policy.parameters())
    sampled_grad = torch.autograd.grad(logp.sum(), params, retain_graph=True)
    replay_grad = torch.autograd.grad(replay.sum(), params)
    for actual, expected in zip(replay_grad, sampled_grad):
        torch.testing.assert_close(actual, expected)
    assert all(torch.isfinite(g).all() for g in torch.autograd.grad(entropy.sum(), params))


def test_compiled_filter_runs_once_per_distinct_key_and_batch():
    device = torch.device("cpu")
    calls = []
    stats = []

    def accept(key):
        calls.append(key)
        return True

    engine = NSREngine(
        binary_ops=[], unary_ops=[], const_tokens=[], evaluator=PrefixEvaluator(),
        candidate_filter=accept, lr=0, batch_size=16, n_iters=2, max_len=1,
        on_iteration=lambda engine, iteration, data: stats.append(data),
    )
    engine._reset_fit_state(["x"])
    x = np.arange(6, dtype=np.float64)
    engine._train_one_lambda(
        lam=0.0, lib=engine._library(["x"], device),
        sample_step=lambda: ({"x": x}, x, 1.0), device=device, seed=3,
    )
    assert calls == [("x",), ("x",)]
    assert [s["n_valid"] for s in stats] == [16, 16]


def test_overflowing_affine_mean_is_rejected():
    engine = NSREngine()
    pred = np.full(4, np.finfo(np.float64).max)
    with np.errstate(over="raise", invalid="raise"):
        assert engine._score(pred, np.arange(4.0)) is None


def test_nonfinite_score_cannot_enter_candidate_pool(monkeypatch):
    device = torch.device("cpu")
    engine = NSREngine(binary_ops=[], unary_ops=[], const_tokens=[],
                       max_len=1, n_iters=1, batch_size=8)
    engine._reset_fit_state(["x"])
    monkeypatch.setattr(engine, "_score", lambda *args: float("nan"))
    x = np.arange(4.0)
    pool = engine._train_one_lambda(
        lam=0.0, lib=engine._library(["x"], device),
        sample_step=lambda: ({"x": x}, x, 1.0), device=device, seed=3,
    )
    assert pool == {}


def test_constant_screen_skips_rows_with_no_weight():
    from nsr_engine.freeconst import _value_mse, compile_prefix

    # Only the undefined division has positive weight.
    program = compile_prefix(("/", "C", "x"))
    arrays = {"x": np.array([0., 1., 2.])}
    weight = np.array([1., 0., 0.])
    for affine in (True, False):
        score = _value_mse(program, arrays, np.ones(3), np.ones(1), affine, weight)
        assert score == np.inf
