"""Free constants, the power operator, templates and the other 0.10.0 options.

Every dataset is synthetic, generated here with a fixed seed and no noise.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sp = pytest.importorskip("sympy")
pytest.importorskip("scipy")
torch = pytest.importorskip("torch")

from nsr_engine import (  # noqa: E402
    NSREngine,
    ParetoFront,
    PrefixEvaluator,
    ResidualBoostedNSR,
    register_metric,
)
from nsr_engine._expr import eval_sympy_on  # noqa: E402
from nsr_engine.engine import (  # noqa: E402
    _FREE_CONST_TOKEN,
    _OOCExpr,
    _merge_fronts,
    _metric_from_residuals,
    _sample_batch,
    _GRUPolicy,
    _target_metric_scale,
)
from nsr_engine.freeconst import compile_prefix, fit_theta, pow_numpy  # noqa: E402
from nsr_engine.templates import parse_template  # noqa: E402

DATA = Path(__file__).resolve().parent / "data"

# A small budget that still finds every planted structure below.
BUDGET = dict(
    n_iters=30, n_lambda=2, batch_size=48, max_len=7, hidden_dim=32,
    embed_dim=12, random_state=0, device="cpu", save_front=False,
    boosting=False, refine_constants=False,
)


def _x(n: int = 2000, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    return pd.DataFrame({"x": rng.uniform(0.0, 5.0, n)})


def _x_sym() -> "sp.Symbol":
    return sp.Symbol("x")


def _linear_coeffs(arg: "sp.Expr") -> tuple[float, float] | None:
    """``(a, b)`` of an expression ``a*x + b`` in ``x``, or ``None``."""
    x = _x_sym()
    try:
        a = float(sp.diff(arg, x))
        b = float(arg.subs(x, 0))
    except (TypeError, ValueError):
        return None
    if sp.simplify(sp.diff(arg, x, 2)) != 0:
        return None
    return a, b


# ---------------------------------------------------------------------------
# Section 1: free constants
# ---------------------------------------------------------------------------

def test_free_mode_recovers_decay_rate():
    X = _x()
    y = pd.Series(3.7 * np.exp(-0.39 * X["x"]))
    front = NSREngine(const_mode="free", unary_ops=("exp", "log", "square"), **BUDGET).fit(X, y)
    rates = []
    for p in front.points:
        for e in p.sympy_expr.atoms(sp.exp):
            co = _linear_coeffs(e.args[0])
            if co is not None:
                rates.append(co[0])
    assert any(abs(r - (-0.39)) <= 0.01 * 0.39 for r in rates), rates


def test_free_mode_recovers_log_shift():
    X = _x()
    y = pd.Series(np.log(X["x"] + 0.4))
    front = NSREngine(const_mode="free", unary_ops=("exp", "log", "square"), **BUDGET).fit(X, y)
    shifts = []
    for p in front.points:
        for lg in p.sympy_expr.atoms(sp.log):
            for ab in lg.atoms(sp.Abs):
                co = _linear_coeffs(ab.args[0])
                if co is not None and co[0] != 0:
                    shifts.append(co[1] / co[0])
    assert any(abs(s - 0.4) <= 0.01 * 0.4 for s in shifts), shifts


def _exponents(front: ParetoFront) -> list[float]:
    out = []
    for p in front.points:
        for pw in p.sympy_expr.atoms(sp.Pow):
            try:
                out.append(float(pw.exp))
            except TypeError:
                continue
    return out


def test_pow_recovers_power_law():
    X = _x()
    y = pd.Series(X["x"] ** 1.7)
    front = NSREngine(
        const_mode="free", binary_ops=("+", "-", "*", "/", "pow"),
        unary_ops=("exp", "log"), scale_mode="scale", **BUDGET,
    ).fit(X, y)
    assert any(abs(e - 1.7) <= 0.017 for e in _exponents(front)), _exponents(front)


def test_powC_recovers_shifted_power_law():
    X = _x()
    y = pd.Series(2.0 * (X["x"] + 0.4) ** -1.2)
    front = NSREngine(const_mode="free", unary_ops=("powC", "exp", "log"), **BUDGET).fit(X, y)
    best = min(front.points, key=lambda p: p.score)
    assert best.score < 1e-12 * float(np.var(y))
    # The exponent's printed form varies (``Abs(u)**-1.2`` or ``1/Abs(u**1.2)``),
    # so read it off the expression itself: the log-log slope against x + 0.4.
    (sym,) = best.sympy_expr.free_symbols
    f = sp.lambdify(sym, best.sympy_expr, "numpy")
    u = np.array([0.5, 4.0])
    slope = np.diff(np.log(np.abs(f(u - 0.4)))) / np.diff(np.log(u))
    assert abs(float(slope[0]) - (-1.2)) <= 0.012, (best.equation, slope)


def test_expC_recovers_exponential_base():
    X = _x()
    y = pd.Series(0.675 ** X["x"])
    front = NSREngine(const_mode="free", unary_ops=("expC", "log", "square"), **BUDGET).fit(X, y)
    rates = []
    for p in front.points:
        for e in p.sympy_expr.atoms(sp.exp):
            co = _linear_coeffs(e.args[0])
            if co is not None:
                rates.append(co[0])
    target = math.log(0.675)
    assert any(abs(r - target) <= 0.01 * abs(target) for r in rates), rates


def test_default_settings_reproduce_the_stored_front():
    """No new option is on by default, so the front must match 0.9 exactly."""
    sys.path.insert(0, str(DATA))
    try:
        import make_default_front
    finally:
        sys.path.remove(str(DATA))
    stored = json.loads((DATA / "default_front.json").read_text(encoding="utf-8"))
    here = make_default_front.environment()
    if here != stored["environment"]:
        pytest.skip(
            "the reference front is bit-exact only where it was generated "
            f"({stored['environment']}); this is {here}"
        )
    assert make_default_front.fit_front() == stored["front"]


def test_cache_round_trip_keeps_theta(tmp_path):
    eng = NSREngine(const_mode="free", cache_dir=tmp_path, **BUDGET)
    expr = _OOCExpr(tokens=("exp", "*", "C", "x"), complexity=4, approx_mse=0.5,
                    theta=(-0.39,))
    eng._save_cache(0, 0.01, [expr])
    data = json.loads(next(tmp_path.glob("*.json")).read_text())
    assert data["version"] == 4 and data["const_mode"] == "free"

    loaded = NSREngine(const_mode="free", cache_dir=tmp_path, **BUDGET)._load_cache(0)
    assert loaded[expr.tokens].theta == (-0.39,)
    # A pool searched with free constants means nothing to a fixed-mode engine.
    assert NSREngine(cache_dir=tmp_path, **BUDGET)._load_cache(0) is None


def test_printed_equation_reproduces_the_score():
    X = _x()
    y = pd.Series(3.7 * np.exp(-0.39 * X["x"]) + 0.3 * X["x"])
    front = NSREngine(const_mode="free", unary_ops=("exp", "log"), **BUDGET).fit(X, y)
    assert front.points
    y_arr = y.to_numpy()
    for p in front.points:
        for expr in (p.sympy_expr, sp.sympify(p.equation)):
            pred = eval_sympy_on(expr, X)
            mse = float(np.mean((y_arr - pred) ** 2))
            assert mse == pytest.approx(p.score, rel=1e-9, abs=1e-24)


def test_rounds_keep_their_own_theta():
    X = _x()
    eng = NSREngine(const_mode="free", unary_ops=("exp",), **{**BUDGET, "n_iters": 10})
    r1, r2 = eng._round_engine(1), eng._round_engine(2)
    r1.fit(X, pd.Series(np.exp(-0.39 * X["x"])))
    r2.fit(X, pd.Series(np.exp(-1.2 * X["x"])))
    assert r1._theta_cache is not r2._theta_cache
    shared = set(r1._theta_cache) & set(r2._theta_cache)
    assert shared
    assert any(r1._theta_cache[k] != r2._theta_cache[k] for k in shared)


def test_boosting_with_free_constants_runs():
    X = _x()
    y = pd.Series(np.exp(-0.39 * X["x"]) + 0.5 * X["x"] ** 2)
    eng = NSREngine(const_mode="free", unary_ops=("exp", "square"),
                    **{**BUDGET, "boosting": True, "boosting_max_rounds": 2})
    front = eng.fit(X, y)
    assert front.points
    # Free-constant points survive the merge with their theta.
    assert any(p.theta for p in front.points)


def test_merge_fronts_keeps_theta():
    from nsr_engine import ParetoPoint

    a = ParetoPoint("e1", None, 3, 1.0, theta=(0.5,), n_free_consts=1, const_mode="free")
    b = ParetoPoint("e2", None, 1, 2.0)
    merged = _merge_fronts(ParetoFront([a]), ParetoFront([b]))
    assert {p.equation: p.theta for p in merged.points}["e1"] == (0.5,)


def test_nonfinite_candidates_do_not_crash():
    X = _x()
    y = pd.Series(np.exp(1.5 * X["x"]))       # spans ~1 to 1.8e3
    front = NSREngine(
        const_mode="free", unary_ops=("exp", "log", "square"),
        binary_ops=("+", "-", "*", "/", "pow"), **{**BUDGET, "n_iters": 10},
    ).fit(X, y)
    assert isinstance(front, ParetoFront)
    prog = compile_prefix(("exp", "exp", "*", "C", "x"))
    A = {"x": X["x"].to_numpy()}
    theta, mse, _ = fit_theta(prog, A, y.to_numpy(), starts=[np.array([5.0])], max_nfev=30)
    assert np.all(np.isfinite(theta))


def test_free_mode_jacobian_matches_finite_differences():
    rng = np.random.default_rng(1)
    A = {"x": rng.uniform(0.1, 3.0, 200)}
    for toks in (("exp", "*", "C", "x"), ("log", "+", "x", "C"), ("pow", "x", "C"),
                 ("powC", "+", "x", "C"), ("expC", "x"), ("/", "C", "+", "x", "C")):
        prog = compile_prefix(toks)
        th = np.full(prog.n_params, 0.7)
        v, J = prog.evaluate_jac(A, th, 200)
        for k in range(prog.n_params):
            t2 = th.copy()
            t2[k] += 1e-7
            fd = (prog.evaluate(A, t2) - v) / 1e-7
            np.testing.assert_allclose(J[:, k], fd, rtol=1e-4, atol=1e-6)


def test_constant_subtrees_are_pruned_and_sequences_complete():
    eng = NSREngine(const_mode="free", unary_ops=("exp", "log", "powC"),
                    binary_ops=("+", "-", "*", "/", "pow"), **BUDGET)
    eng._reset_fit_state(["x", "z"])
    lib = eng._library(["x", "z"], torch.device("cpu"))
    torch.manual_seed(0)
    policy = _GRUPolicy(len(lib.vocab), 8, 16)
    seqs, _, _ = _sample_batch(policy, lib, 512, 9, torch.device("cpu"), constrain=True)
    unary = {"exp", "log", "powC"}
    binary = {"+", "-", "*", "/", "pow"}
    for s in seqs:
        assert compile_prefix(s) is not None and len(s) <= 9
        for i, tok in enumerate(s[:-1]):
            if tok in unary:
                assert s[i + 1] != _FREE_CONST_TOKEN, s
        for i in range(len(s) - 2):
            if s[i] in binary and s[i + 1] == "C":
                assert s[i + 2] != "C", s


def test_refinement_does_not_undo_free_constants():
    from nsr_engine.refinement import optimize_front

    X = _x()
    y = pd.Series(3.7 * np.exp(-0.39 * X["x"]))
    front = NSREngine(const_mode="free", unary_ops=("exp", "log"), **BUDGET).fit(X, y)
    refined = optimize_front(front, X, y)
    for before, after in zip(front.points, refined.points):
        assert after.score <= before.score
        assert after.theta == before.theta


def test_search_max_free_consts_flags_instead_of_fitting():
    X = _x(500)
    y = pd.Series(np.exp(-0.39 * X["x"]))
    eng = NSREngine(const_mode="free", search_max_free_consts=0,
                    unary_ops=("exp",), **{**BUDGET, "n_iters": 5})
    eng.fit(X, y)
    assert eng.const_fit_stats_.n_fits == 0
    assert eng.const_fit_stats_.n_flagged > 0


def test_both_mode_keeps_fixed_constants_and_adds_C():
    eng = NSREngine(const_mode="both", **BUDGET)
    assert "C" in eng.const_tokens and "2.0" in eng.const_tokens


def test_param_unary_ops_need_free_constants():
    with pytest.raises(ValueError, match="const_mode"):
        NSREngine(unary_ops=("powC",), **BUDGET)


def test_n_jobs_matches_serial_fit():
    X = _x(800)
    y = pd.Series(3.7 * np.exp(-0.39 * X["x"]))
    kw = dict(const_mode="free", unary_ops=("exp", "log"), **{**BUDGET, "n_iters": 8})
    a = NSREngine(**kw).fit(X, y)
    b = NSREngine(n_jobs=3, **kw).fit(X, y)
    assert [p.equation for p in a.points] == [p.equation for p in b.points]


def test_saved_front_reports_constant_columns(tmp_path):
    X = _x(500)
    y = pd.Series(np.exp(-0.39 * X["x"]))
    front = NSREngine(const_mode="free", unary_ops=("exp",), **{**BUDGET, "n_iters": 8}).fit(X, y)
    frame = pd.read_csv(front.save(tmp_path / "f.csv", X=X, y=y))
    assert list(frame.columns) == ParetoFront.SAVE_COLUMNS + ParetoFront.CONST_COLUMNS
    assert set(frame["const_mode"]) == {"free"}
    assert (frame["n_const_fits"] > 0).all()


# ---------------------------------------------------------------------------
# Section 2: pow
# ---------------------------------------------------------------------------

def test_pow_numerics_and_overflow():
    a = np.array([2.0, -2.0, 0.0, 1e10, 0.0])
    b = np.array([2.0, 2.0, -1.0, 1e5, 2.0])
    out = pow_numpy(a, b)
    assert out[0] == 4.0 and out[1] == 4.0           # |a| ** b
    assert np.isnan(out[2]) and np.isnan(out[3])      # pole, overflow
    assert out[4] == 0.0
    pos = pow_numpy(a, b, "positive")
    assert pos[0] == 4.0 and np.isnan(pos[1]) and np.isnan(pos[4])


def test_pow_sympy_matches_numeric():
    prog = compile_prefix(("pow", "x", "C"))
    x = np.linspace(-2, 2, 41)
    expr = prog.to_sympy([1.7], sp.Symbol, sp)
    num = prog.evaluate({"x": x}, [1.7])
    np.testing.assert_allclose(sp.lambdify(sp.Symbol("x"), expr)(x), num, rtol=1e-12)


# ---------------------------------------------------------------------------
# Section 3a: multiplicative boosting
# ---------------------------------------------------------------------------

def test_multiplicative_boosting_recovers_three_factors():
    rng = np.random.default_rng(0)
    n = 2000
    X = pd.DataFrame({"x1": rng.uniform(0, 1, n), "x2": rng.uniform(0, 5, n),
                      "x3": rng.uniform(0, 10, n)})
    y = pd.Series((1 - X.x1) * 0.675 ** X.x2 * (1 + 0.3 * X.x3))
    eng = NSREngine(
        const_mode="free", unary_ops=("log", "expC"), boost_mode="multiplicative",
        boosting_term_selection="univariate", boosting_max_rounds=4,
        **{**BUDGET, "boosting": True, "max_len": 4, "n_iters": 25},
    )
    front = eng.fit(X, y)
    kept = [r for r in eng.boost_rounds_ if r["added"]]
    assert len(kept) == 3
    assert [len(r["term"].free_symbols) for r in kept] == [1, 1, 1]
    assert {str(next(iter(r["term"].free_symbols))) for r in kept} == {"x1", "x2", "x3"}
    best = min(front.points, key=lambda p: p.score)
    pred = eval_sympy_on(best.sympy_expr, X)
    assert 1 - np.mean((y - pred) ** 2) / np.var(y) > 1 - 1e-9


def test_log_multiplicative_rejects_mixed_sign_target():
    X = _x(100)
    booster = ResidualBoostedNSR(lambda k: None, mode="log_multiplicative")
    with pytest.raises(ValueError, match="one sign"):
        booster.fit(X, pd.Series(X["x"] - 2.5))


# ---------------------------------------------------------------------------
# Section 3b: templates
# ---------------------------------------------------------------------------

def test_template_recovers_planted_hole():
    rng = np.random.default_rng(0)
    n = 2000
    X = pd.DataFrame({"x1": rng.uniform(0, 1, n), "x2": rng.uniform(0, 5, n),
                      "x3": rng.uniform(0, 10, n)})
    y = pd.Series(2 * np.log(X.x2 + 0.5) + X.x1 * X.x3)
    eng = NSREngine(
        const_mode="free", unary_ops=("log", "exp", "square"), scale_mode="scale",
        template="C*log(x2 + C) + G1(x1, x3)", **{**BUDGET, "max_len": 5},
    )
    front = eng.fit(X, y)
    best = min(front.points, key=lambda p: p.score)
    assert best.score < 1e-12 * float(np.var(y))
    pred = eval_sympy_on(best.sympy_expr, X)
    np.testing.assert_allclose(pred, y.to_numpy(), rtol=1e-6, atol=1e-6)


def test_template_parsing_and_hole_restrictions():
    t = parse_template("log(1 - x1) + G1(x1, x2) + log(1 - x3*G2(x1, x2, x3)) + C", ["x1", "x2", "x3"])
    assert t.n_holes == 2 and t.n_consts == 1
    assert t.hole_vars == [("x1", "x2"), ("x1", "x2", "x3")]
    with pytest.raises(ValueError):
        parse_template("x1 + 2", ["x1"])
    with pytest.raises(ValueError):
        parse_template("G1(x9)", ["x1"])


def test_template_sampling_respects_hole_variables():
    eng = NSREngine(const_mode="free", template="G1(x1) + exp(G2(x2))", **BUDGET)
    eng._reset_fit_state(["x1", "x2"])
    lib = eng._library(["x1", "x2"], torch.device("cpu"))
    torch.manual_seed(0)
    policy = _GRUPolicy(len(lib.vocab), 8, 16)
    seqs, _, _ = _sample_batch(policy, lib, 256, 9, torch.device("cpu"), constrain=True)
    from nsr_engine.templates import split_trees

    for s in seqs:
        trees = split_trees(s, 2, set(eng.unary_ops))
        assert trees is not None, s
        assert "x2" not in trees[0] and "x1" not in trees[1], s


# ---------------------------------------------------------------------------
# Section 3c: metrics
# ---------------------------------------------------------------------------

def test_worst_case_metrics():
    r = np.array([-1.0, 0.5, 3.0])
    assert _metric_from_residuals(r, "minimax") == 2.0
    assert _metric_from_residuals(r, "lp", q=2) == pytest.approx(math.sqrt(np.mean(r * r)))
    assert _metric_from_residuals(r, "max_rel") == pytest.approx(math.expm1(3.0))
    assert _target_metric_scale(np.array([0.0, 4.0]), "minimax") == 2.0


def test_worst_case_metric_with_subsample_warns(capsys):
    NSREngine(score_metric="minimax", step_subsample_size=100, **BUDGET)
    assert "worst-case" in capsys.readouterr().out


def test_register_metric_drives_a_fit():
    register_metric(
        "max_abs_test",
        lambda resid, y: float(np.max(np.abs(resid))),
        lambda y: float(np.max(np.abs(y - y.mean()))),
    )
    X = _x(300)
    y = pd.Series(2 * X["x"] + 1)
    front = NSREngine(score_metric="max_abs_test", **{**BUDGET, "n_iters": 5}).fit(X, y)
    assert min(p.score for p in front.points) < 1e-6
    with pytest.raises(ValueError):
        register_metric("mse", lambda r, y: 0.0, lambda y: 1.0)


def test_minimax_fit_runs_end_to_end():
    X = _x(400)
    y = pd.Series(np.exp(-0.39 * X["x"]))
    front = NSREngine(const_mode="free", score_metric="minimax", unary_ops=("exp",),
                      **{**BUDGET, "n_iters": 8}).fit(X, y)
    assert front.points and all(p.score_metric == "minimax" for p in front.points)


# ---------------------------------------------------------------------------
# Section 3d / 3e: hooks and exploration
# ---------------------------------------------------------------------------

def test_hooks_are_called():
    X = _x(300)
    y = pd.Series(np.log(X["x"]) + X["x"])
    calls: list[int] = []
    seen: list[tuple[str, ...]] = []

    def no_log(tokens):
        seen.append(tokens)
        return "log" not in tokens

    class Counting(PrefixEvaluator):
        n = 0

        def compile(self, tokens):
            Counting.n += 1
            return super().compile(tokens)

    front = NSREngine(
        evaluator=Counting(), candidate_filter=no_log,
        on_iteration=lambda eng, it, stats: calls.append(it),
        **{**BUDGET, "n_iters": 6},
    ).fit(X, y)
    assert calls == list(range(6)) * 2
    assert seen and Counting.n > 0
    assert all("log" not in p.equation for p in front.points)


def test_min_len_forbids_short_sequences():
    eng = NSREngine(**BUDGET)
    lib = eng._library(["x"], torch.device("cpu"))
    torch.manual_seed(0)
    policy = _GRUPolicy(len(lib.vocab), 8, 16)
    seqs, _, _ = _sample_batch(policy, lib, 256, 8, torch.device("cpu"), min_len=4)
    assert min(len(s) for s in seqs) >= 4


def test_diversity_bonus_and_min_len_in_boosting_run():
    X = _x(300)
    y = pd.Series(X["x"] ** 2 + X["x"])
    eng = NSREngine(diversity_bonus=0.05, min_len=3,
                    **{**BUDGET, "boosting": True, "boosting_max_rounds": 2, "n_iters": 6})
    assert eng.fit(X, y).points
    assert eng._round_engine(1)._min_len_active is None
    assert eng._round_engine(2)._min_len_active == 3


def test_worst_case_metrics_drive_boosting_and_keep_old_tuples_unchanged():
    """The new metrics are residual metrics too, without changing the 0.9 tuples
    that downstream code patches to add metrics of its own."""
    from nsr_engine.boosting import _RESIDUAL_METRICS, ResidualBoostedNSR
    from nsr_engine.engine import _SCORE_METRICS

    assert "minimax" not in _SCORE_METRICS and "minimax" not in _RESIDUAL_METRICS
    for metric in ("minimax", "lp", "max_rel"):
        assert ResidualBoostedNSR(lambda k: None, residual_metric=metric).residual_metric == metric
