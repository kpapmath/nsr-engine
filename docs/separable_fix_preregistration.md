# Pre-registration: child search for separable discovery (0.13.1 Stage 6)

Written 2026-12-19, before any registered run. The analysis script
`examples/separable_fix_analysis.py`, the runner `examples/separable_fix_arms.py`
and the generators `examples/separable_fix_generators.py` were written at the
same time. They are not changed after the runs start. SHA-256 hashes of these
files, of the 0.13.0 runner and generators they reuse, and of the library
sources they exercise are in `separable_fix_preregistration.sha256`.

## Question

Under the same solver work, does child search (best-of-K children with a
child cache, a minimum child room, child projection, child-level credit and
a joint CP refinement), on top of the Stage 2-4 fixes, lower the held-out
maximum absolute relative error of the validation-selected model compared
with 0.13.0 separation? Does it recover planted rank-3 log-separable
targets that 0.13.0 does not?

## Data (synthetic, generators isolated from the library)

`make_dataset(suite, seed)` in `examples/separable_fix_generators.py`.

* **Suites a, b, c1, c2, d, e**: the 0.13.0 generators, unchanged
  (`examples/separable_generators.py`; see `separable_preregistration.md`).
* **Suite g** (new): `ln y = c0 + sum_{r<=3} lam_r prod_v f_{r,v}(x_v)` over
  3 inputs on a product grid with 15-25 levels per input (drawn per seed).
  * Every factor is a random formula of the benchmark grammar (`+ - * /`,
    `exp log sin cos sqrt square`, the variable and constants): 3-7 tokens,
    at most 2 constants, smooth and nondegenerate on the box.
  * Per input, the three factors and a constant are linearly independent on
    the levels (relative singular value > 1e-6). This only rejects exact
    collinearity, which makes the planted rank larger than the CP rank.
  * The log range is normalized to 2.
  * Odd seeds observe the full grid; even seeds a random 50-100% of cells.
  * Noise rotates with the seed: `seed % 3` = 0, 1, 2 gives 0, 0.1% and 1%
    multiplicative noise `1 + sigma * clip(N(0, 1), +-3)`.

Split: the 0.13.0 seeded random 60/20/20 split of rows. Extrapolation set:
per input and side, 50 rows 15% of the range beyond the box, noise-free.

## Seeds

* Suites a-e: 601-620 (20 per suite, 120 data sets).
* Suite g: 501-530 (30 data sets: 10 per noise level, 15 full grids).

None was used before. Pilot work is declared below.

## Arms (`examples/separable_fix_arms.py`)

All arms share data, split, grammar, `max_nodes=100`, `max_len=80`,
`max_depth=14`, 35 free constants in search and refinement, and the policy
and solver settings of `separable_arms.settings()`. Separation arms use
`max_rank=4`.

1. `base`: `enable("progressive", "domain")`, as in 0.13.0.
2. `sep013`: 0.13.0 separation (`sep` of 0.13.0), unchanged.
3. `sep_fix`: `sep013` + Stages 2-4: `domain.safe_starts`,
   `domain.stable_export`, `failed_child_fallback`, `resolve_cache`,
   `head_entropy_floor=0.15` (weight 0.05), the collapse guard
   (`collapse_new_rate=0.1`, `collapse_batches=5`),
   `training_reward="log_ratio"` and `progressive.polish_reserve=0.1`.
4. `child`: `sep_fix` + child search: `child_samples=4`, `child_budget="equal"`,
   `min_child_room=0.0625` (5 tokens at `max_len=80`),
   `child_search_iterations=24`, `child_projection`, `child_cache_size=3`,
   `child_cache_offer=1`, `child_credit_weight=0.5` (decay 0.9) and
   `cp_refine_iterations=100`.
5. `child_frozen`: `child` with `train_policy=False`.
6. `child_oracle`: `child` with the planted rank and grouping (suites a, b,
   c1, c2, e, g). Reference only, never claimed.

Budget:

* `base` gets 400 unique structures and 2,000 attempts.
* **Compute-matched (primary run).** Arms 2-6 get `base`'s solver work on
  the same data set as `max_solver_evaluations`, with 3x the unique and
  attempt ceilings. Solver work includes residual, Jacobian, decomposition
  and separation evaluations: Stage-1 analysis, CP fits and refinements,
  re-solves and every child-search fit.
* **Wall-matched (secondary run).** `sep013` and `child` get `base`'s fit
  time as `max_wall_seconds`, with `base` re-run in the same invocation.
* Four processes run in parallel on a 4-core CPU (BLAS and torch at one
  thread each) for the compute-matched run, three for the wall-matched run.

## Selection and endpoints

The validation winner (E, then nodes, then mean relative error) is chosen
under each node cap, 60 and 100, from the same front. It is frozen before
the test or extrapolation labels are read. E is the test maximum absolute
relative error. A missing or invalid prediction gives E = +inf, a loss.

**Primary 1.**

* Data: compute-matched run, suites a, b, c1, c2 and g pooled (110 pairs).
* Difference: d = E(child) - E(sep013).
* Test: two-sided Wilcoxon signed-rank, `zero_method="wilcox"`; a +inf
  difference ranks above every finite one and keeps its sign.
* Caps 60 and 100 are tested separately, Holm-adjusted over the two.
* A cap is positive if the Holm-adjusted p < 0.05 and the median d < 0, and
  `child` does not lose to `base` on suite d at that cap (a loss: two-sided
  Wilcoxon p < 0.05 with a positive median d).

**Primary 2.** Recovery on the 10 noise-free suite-g data sets: the cap-100
validation winner has noise-free test E <= 1e-4. `child` is clearly above
`sep013` if it recovers at least 3 more data sets and the one-sided exact
binomial test on the discordant pairs gives p < 0.05.

**Success** needs both: primary 1 positive at both caps, and primary 2
clearly above.

**Secondary** (reported, no claim on their own):

* `child` - `child_frozen`: does learning help now? Per suite and pooled.
* suite d: `child` - `base` (the guard above, reported in full);
* `sep_fix` - `sep013`, `child` - `sep_fix`, `child` - `base`,
  `child_oracle` - `child` (reference);
* the valid-unique fraction (planted suites; gate: at least 0.5 for the
  separation arms), separated export rejections, child-loss distributions
  and per-head entropy, per arm;
* the time per batch, solver work, fit time;
* extrapolation E, paired `child` - `sep013`, per suite (cap 100);
* recovery on suite g per arm, and the wall-matched run with the same analysis.

## Rules fixed in advance

* No seed, suite or arm is excluded or added after the fact.
* A crash in a run is recorded as a failure (E = +inf). A process crash is
  reported; no rerun is substituted unless it is labelled post hoc and kept
  out of the registered analysis.
* Library defaults and the settings above are not changed after the
  registered runs start. A library bug found during the runs is reported. If
  it is fixed, any affected rerun is labelled post hoc.
* If `child` loses to `child_frozen` or ties it, that is reported as is.

## Pilot (declared)

Before these settings were fixed:

* Instrumented runs on suite-g seed 402 (12 batches, `sep013` and `child`)
  measured the diagnostics reported in `docs/separable_discovery.md`.
* Planted-recovery runs on suite-g style data (12 x 12 x 12, seeds 1-8,
  oracle rank and grouping) found that CP-ALS stalls on exact but
  ill-conditioned rank-3 tensors. This led to `cp_refine_iterations` and to
  the generator's exact-collinearity check above.
* Smoke runs (`--smoke`) of all arms on seeds 901 (suites a and g) and a
  full-size pilot on seed 902 (suites a and g) checked that the runner and
  analysis work and measured the cost.

Pilot outputs are not part of any registered analysis.
