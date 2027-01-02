"""NSR runner for the cross-library comparison: residual-boosted NSR.

Replaces the plain, one-shot NSR arm.  The engine's affine-invariant reward
fits ``b0 + b1*expr`` -- it can scale and shift *one* expression but cannot fit
a linear combination of several (``nsr_engine/boosting.py:1-22``).  Half of
``equations.get_policy_suite()`` are multi-term additive sums
(``square_plus_linear``, ``sin_plus_linear``, ``bilinear_plus_linear``,
``sqrt_plus_product``, ``poly_trig_mix``), which is precisely the case where a
one-shot fit locks onto whichever single term correlates best and collapses
the rest into a linear surrogate.  ``ResidualBoostedNSR`` runs a fresh engine
per round against the residual left by the previous ones, so round ``k`` only
has to explain one more term.

``max_rounds`` is capped per equation at its number of additive terms and no
higher, read from ``_TERM_COUNTS`` below -- a fourth round cannot be spent
fitting noise, and the three single-term equations (``product``, ``square``,
``damped_product``) run one round only, with the same configuration a one-shot
engine would have used. Not byte-identical, though: round 1's engine seed is
``seed + 100`` (``ResidualBoostedNSR`` requires the seed to vary with the round
index so a later round is a genuinely new search, and round indices start at
1), not the plain arm's ``seed``. So a single-term cell's result is a different
draw of the same search, not a literal replay of the retired one-shot arm.

``step_subsample_size``
    Rows drawn per REINFORCE iteration for each round's reward.  Only the
    policy-gradient signal is subsampled: the final exact scoring of every
    round still runs over the whole training split, so each round's front is
    chosen on all the data.  Reused from ``budget.nsr_step_subsample``, the
    same lever the retired plain-NSR arm used.

``count_affine_wrapper``
    Charges the affine wrapper ``b0 + b1*(.)`` against complexity.  The engine
    default is ``False``, which reads 1-2 tokens below a GP engine's count for
    the same model; ``nsrlab_build_brief.md`` R1 added this flag precisely for
    cross-engine comparison, so it is on here.
"""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path

_HERE = Path(__file__).resolve().parent
for _p in (str(_HERE), str(_HERE.parent)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import operators  # noqa: E402
from selection import ScaleResult, select_and_score  # noqa: E402

# Number of additive terms in each policy-suite target (see equations.py),
# read directly off the ``fn`` lambdas: how many ``+``/``-``-separated pieces
# the ground truth is built from. Caps `max_rounds` so a later round cannot be
# spent fitting noise once every term has been found.
_TERM_COUNTS: dict[str, int] = {
    "linear": 1,
    "product": 1,
    "square": 1,
    "square_plus_linear": 2,
    "sin_plus_linear": 2,
    "bilinear_plus_linear": 2,
    "poly_trig_mix": 3,
    "damped_product": 1,
    "sqrt_plus_product": 2,
}


def available() -> bool:
    try:
        import nsr_engine  # noqa: F401
        return True
    except Exception:
        return False


def engine_kwargs(eq, budget, *, seed: int, step: int | None) -> dict:
    """Constructor arguments for one round's weak learner."""
    kwargs = dict(
        n_iters=budget.n_iters,
        n_lambda=budget.n_lambda,
        batch_size=budget.batch_size,
        max_len=budget.max_len,
        hidden_dim=budget.hidden_dim,
        embed_dim=budget.embed_dim,
        prefilter_per_complexity=budget.prefilter_per_complexity,
        exact_prefilter_multiple=budget.exact_prefilter_multiple,
        unary_ops=operators.nsr_unary_ops(tuple(eq.extra_unary)),
        score_metric=str(getattr(budget, "nsr_residual_metric", "rmse")),
        lr=1e-3,
        random_state=seed,
        device=os.environ.get("NSR_BENCH_DEVICE", "cpu"),
        # Sweeps run thousands of fits; each writes its own front where the
        # driver wants it, so the engine must not also drop a file per fit
        # into the working directory (`save_front` is on by default).
        save_front=False,
        # The round is the weak learner: ResidualBoostedNSR drives the rounds,
        # so the engine must not boost again inside one (default since 0.7.0).
        boosting=False,
        count_affine_wrapper=bool(getattr(budget, "nsr_count_affine_wrapper", True)),
    )
    if step:
        kwargs["step_subsample_size"] = int(step)
    return kwargs


def _format_rounds(rounds: list[dict]) -> str:
    """``ResidualBoostedNSR.rounds_`` as one CSV-safe field.

    ``round:added:gain:cum_score``, semicolon separated -- enough to
    reconstruct the per-round accuracy curve without carrying sympy terms
    (already in ``selected``) through the CSV.
    """
    return ";".join(
        f"{r['round']}:{int(bool(r['added']))}:{r['gain']:.4g}:{r.get('cum_score', float('nan')):.6g}"
        for r in rounds
    )


def _run(eq, split, budget, *, seed, step: int | None) -> ScaleResult:
    from nsr_engine import NSREngine, ResidualBoostedNSR
    from nsr_engine.refinement import optimize_constants

    kwargs = engine_kwargs(eq, budget, seed=seed, step=step)
    rounds = _TERM_COUNTS.get(eq.name, 3)
    min_gain = float(getattr(budget, "nsr_boost_min_gain", 0.01))
    residual_metric = str(getattr(budget, "nsr_residual_metric", "rmse"))

    # A *fresh* engine per round whose seed varies with the round index, as
    # ResidualBoostedNSR requires -- reusing one engine, or one seed, would make
    # every round repeat the same search and boosting would add nothing.
    def factory(round_idx: int):
        return NSREngine(**{**kwargs, "random_state": seed + 100 * round_idx})

    booster = ResidualBoostedNSR(
        factory,
        max_rounds=rounds,
        min_gain=min_gain,
        # Accuracy layer 2 inside layer 1: refit each picked term's constants
        # against the residual before it is subtracted, bounded internally to
        # an 8k-row subsample, so this stays cheap at 6M rows.
        term_refiner=(optimize_constants
                      if getattr(budget, "nsr_boost_refine_terms", True) else None),
        term_selection="elbow",
        residual_metric=residual_metric,
    )

    t0 = time.perf_counter()
    try:
        front = booster.fit(split["X_train"], split["y_train"])
    except Exception as exc:      # one bad fit must not kill the sweep
        return ScaleResult(
            eq.name, eq.tier, "nsr", seed,
            test_r2=float("nan"), test_rmse=float("nan"), val_rmse=float("nan"),
            complexity=0, n_front=0, fit_seconds=time.perf_counter() - t0,
            selected="", status="error", detail=repr(exc)[:120],
        )
    fit_seconds = time.perf_counter() - t0

    candidates = [(p.sympy_expr, p.complexity) for p in front.points]
    res = select_and_score(
        candidates, split,
        equation=eq.name, tier=eq.tier, method="nsr", seed=seed,
        fit_seconds=fit_seconds,
        detail=(f"front={len(front.points)} step_subsample={step} "
                f"rounds_kept={len(booster.terms_)}/{rounds} "
                f"residual_metric={residual_metric}"),
    )
    res.boost_rounds = _format_rounds(booster.rounds_)
    return res


def run_nsr_boosted(eq, split, budget, *, seed) -> ScaleResult:
    """Reward computed on a fresh subsample each iteration (at 10M)."""
    return _run(eq, split, budget, seed=seed,
                step=getattr(budget, "nsr_step_subsample", None))


def run_nsr_full(eq, split, budget, *, seed) -> ScaleResult:
    """Reward computed on every training row, every iteration (the engine's
    default). Identical to ``run_nsr_boosted`` otherwise; it prices the
    subsampled reward (paper Table 4.2, Finding 4)."""
    return _run(eq, split, budget, seed=seed, step=None)
