"""Search budget for the cross-library comparison.

Extends ``runners.Budget`` rather than editing it: the existing dataclass is
consumed by the paper-reproducing sweeps (``run_nsr_beats_random.py``,
``nguyen.py``, ``ablations.py``) and its defaults must not shift underneath
them.  Everything added here is new fields with defaults, so a plain
``runners.Budget`` still works anywhere a ``ScaleBudget`` is accepted.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass, field
from pathlib import Path

_HERE = Path(__file__).resolve().parent
for _p in (str(_HERE), str(_HERE.parent)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from runners import Budget  # noqa: E402


@dataclass
class ScaleBudget(Budget):
    """Per-method knobs, plus the row-count-dependent scaling levers."""

    # --- NSR ---------------------------------------------------------------
    # Rows drawn per REINFORCE iteration for the reward. `None` means "use every
    # row", which at 10M would put a full 6M-row numpy pass behind each of the
    # ~n_lambda*n_iters*batch_size sampled expressions. Setting it is not
    # optional at scale; the final exact scoring still uses the full split.
    nsr_step_subsample: int | None = None
    # Charge the affine wrapper `b0 + b1*(.)` against complexity. Off by default
    # in the engine, which makes NSR's complexity read 1-2 tokens below a GP
    # engine's for the same model -- see nsrlab_build_brief.md R1.
    nsr_count_affine_wrapper: bool = True
    # ResidualBoostedNSR: the engine's affine reward fits one global
    # `b0 + b1*expr` and cannot set the relative weights of a multi-term sum, so
    # the NSR arm runs a fresh engine per round against the residual left by the
    # previous ones instead of a single one-shot fit. `nsr_boost_min_gain` is a
    # fraction of RMSE (see `runner_nsr_boosted.py`); rounds are capped per
    # equation at its number of additive terms, not by this flag.
    nsr_boost_min_gain: float = 0.01
    nsr_residual_metric: str = "rmse"
    nsr_boost_refine_terms: bool = True

    # --- PySR --------------------------------------------------------------
    # Minibatch the evolutionary fitness. PySR still scores hall-of-fame
    # candidates on the full dataset, so this bounds the dominant cost but not
    # all of it.
    pysr_batching: bool = False
    pysr_batch_size: int = 1000
    pysr_precision: int = 32
    # PySR enforces parallelism="serial" whenever deterministic=True
    # (pysr/sr.py:1865), so it cannot be both reproducible and multi-core.
    #
    # "auto" lets the per-fit thread budget decide: one thread -> serial and
    # deterministic; several -> multithreading, and the row records
    # deterministic=False. Set an explicit value here to force either regardless
    # of the thread budget. `pysr_deterministic`/`pysr_procs` are consulted only
    # when `pysr_parallelism` is forced.
    pysr_parallelism: str = "auto"
    pysr_deterministic: bool = True
    pysr_procs: int = 0

    # --- Operon ------------------------------------------------------------
    # Operon self-limits by wall clock, which is how its budget is matched to
    # the others rather than by generation count.
    operon_time_limit: int = 60
    operon_population: int = 1000
    operon_max_length: int = 30
    operon_max_depth: int = 10

    # --- PySINDy -----------------------------------------------------------
    # --- gplearn -----------------------------------------------------------
    # Classic Koza-style GP. Note `max_samples` is deliberately NOT used as the
    # scale lever: it zeroes sample weights but still evaluates every program on
    # the full array, and adds a second full pass for the out-of-bag score, so
    # below 1.0 it doubles cost and reduces nothing. `gplearn_search_rows` caps
    # the rows handed to `fit` instead.
    gplearn_population: int = 1000
    gplearn_generations: int = 20
    gplearn_tournament: int = 20
    gplearn_parsimony: float = 0.001
    gplearn_search_rows: int | None = None

    pysindy_thresholds: tuple[float, ...] = (
        1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1, 3e-1, 1.0,
    )
    pysindy_alpha: float = 1e-5
    pysindy_chunk_rows: int = 100_000
