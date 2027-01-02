"""NSR runner: residual boosting with an RMSE residual objective.

**Why boosting is the right NSR configuration for these targets.**  The engine's
affine-invariant reward fits ``b0 + b1*expr`` -- it can scale and shift *one*
expression but cannot fit a linear combination of several
(``nsr_engine/boosting.py:1-22``).  Both targets here are three-term additive
sums of comparable magnitude, which is precisely the case where a one-shot fit
locks onto whichever single term correlates best and collapses the rest into a
linear surrogate.  ``ResidualBoostedNSR`` runs a fresh engine per round against
the residual left by the previous ones, so round ``k`` only has to explain one
more term.

This is also the one asymmetry in the comparison worth stating plainly: PySR,
Operon and gplearn evolve multi-term expressions natively, and PySINDy fits a
linear combination by construction.  Boosting is NSR's equivalent mechanism, not
an extra advantage handed to it -- without it NSR would be the only arm
structurally unable to express the target.  ``max_rounds`` is set to the number
of terms in the target and no higher, so a fourth round cannot be spent fitting
noise.

**RMSE, in both places it can be chosen.**  ``score_metric="rmse"`` on the weak
learner makes each round's reward and front an RMSE front; ``residual_metric
="rmse"`` makes the booster's own round-acceptance rule agree with it.  Setting
only the first leaves the booster accepting rounds on an MSE gain while the
search inside them optimises RMSE.  Because the two are monotonically related
the same round usually wins either way, but ``min_gain`` means something
different under each: 0.02 in MSE is 0.01 in RMSE, and ``ts_budget`` carries the
converted value so the stopping behaviour is preserved rather than accidentally
tightened.

**Two arms, one setting apart.**

``nsr``
    ``step_subsample_size`` rows drawn afresh per REINFORCE iteration for the
    policy-gradient reward.  Only the reward is subsampled: the final exact
    scoring of every round still runs over the whole training split, so each
    round's front is chosen on all the data.
``nsr_full``
    ``step_subsample_size=None`` -- the reward is computed on all 6,000,000
    training rows, every iteration, every round.  Everything else (seed, budget,
    operators, boosting, selection) is identical, so the pair isolates exactly
    one question: does the full-data reward buy anything?

The arms are only distinguishable at 10M.  At 10,000 rows the training split is
6,000 rows, below any subsample cap, so both would run byte-identical code; the
driver therefore schedules ``nsr_full`` at 10M only.

``count_affine_wrapper`` is on, charging ``b0 + b1*(.)`` against complexity.  The
engine default is off, which reads 1-2 tokens below a GP engine's count for the
same model; ``nsrlab_build_brief.md`` R1 added the flag for cross-engine
comparison, which is what this is.
"""

from __future__ import annotations

import os
import time

import ts_path  # noqa: F401  -- sets sys.path order; must precede the rest

_HERE = ts_path.HERE

import operators  # noqa: E402
from selection import TSResult, select_and_score  # noqa: E402


def available() -> bool:
    try:
        import nsr_engine  # noqa: F401
        return True
    except Exception:
        return False


def engine_kwargs(eq, budget, *, seed: int, step: int | None) -> dict:
    """Constructor arguments for one round's weak learner.

    Kept as its own function so ``dump_parameters``-style reporting and the
    guard test can assert on the resolved configuration without running a fit.
    """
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

    ``round:added:gain:cum_score``, semicolon separated.  Enough to reconstruct
    the per-round accuracy curve in the report without carrying the sympy terms
    (which are already in ``selected``) through the CSV.
    """
    return ";".join(
        f"{r['round']}:{int(bool(r['added']))}:{r['gain']:.4g}:{r.get('cum_score', float('nan')):.6g}"
        for r in rounds
    )


def _run(eq, split, budget, *, seed, method: str, step: int | None) -> TSResult:
    from nsr_engine import NSREngine, ResidualBoostedNSR
    from nsr_engine.refinement import optimize_constants

    kwargs = engine_kwargs(eq, budget, seed=seed, step=step)
    rounds = int(getattr(budget, "nsr_boost_rounds", 3))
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
        # against the residual before it is subtracted, so later rounds fit a
        # cleaner residual. Bounded internally to an 8k-row subsample, so this
        # stays cheap at 6M rows.
        term_refiner=(optimize_constants
                      if getattr(budget, "nsr_boost_refine_terms", True) else None),
        term_selection="elbow",
        residual_metric=residual_metric,
    )

    t0 = time.perf_counter()
    try:
        front = booster.fit(split["X_train"], split["y_train"])
    except Exception as exc:      # one bad fit must not kill the sweep
        return TSResult(
            eq.name, eq.tier, method, seed,
            test_r2=float("nan"), test_rmse=float("nan"), val_rmse=float("nan"),
            complexity=0, n_front=0, fit_seconds=time.perf_counter() - t0,
            selected="", status="error", detail=repr(exc)[:120],
        )
    fit_seconds = time.perf_counter() - t0

    candidates = [(p.sympy_expr, p.complexity) for p in front.points]
    res = select_and_score(
        candidates, split,
        equation=eq.name, tier=eq.tier, method=method, seed=seed,
        fit_seconds=fit_seconds,
        detail=(f"front={len(front.points)} step_subsample={step} "
                f"rounds_kept={len(booster.terms_)}/{rounds} "
                f"residual_metric={residual_metric}"),
    )
    res.boost_rounds = _format_rounds(booster.rounds_)
    return res


def run_nsr_boosted(eq, split, budget, *, seed) -> TSResult:
    """Reward computed on a fresh subsample each iteration (at 10M)."""
    return _run(eq, split, budget, seed=seed, method="nsr",
                step=getattr(budget, "nsr_step_subsample", None))


def run_nsr_full(eq, split, budget, *, seed) -> TSResult:
    """Reward computed on the entire training split, every iteration.

    The engine's own default.  At 6M rows this costs ~120x more per expression
    evaluation than the 50k subsample; the arm exists to measure whether that
    buys any accuracy.
    """
    return _run(eq, split, budget, seed=seed, method="nsr_full", step=None)
