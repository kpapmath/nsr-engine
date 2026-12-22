# Pre-registration: large separations (0.13.2 Stage 7)

Written 2026-12-21, before any registered run. The analysis script
`examples/separable_fix2_analysis.py`, the runner
`examples/separable_fix2_arms.py`, the queue `examples/separable_fix2_queue.py`
and the generators `examples/separable_fix2_generators.py` were written at the same time. They
are not changed after the runs start. SHA-256 hashes of these files, of the
0.13.1 and 0.13.0 runners and generators they reuse, and of the library
sources they exercise are in `separable_fix2_preregistration.sha256`.

## Question

Under the same solver work, do node-aware budgets, delayed credit for large
structures, search-health, child-quality and robustness changes (0.13.2
Stages 1-5) lower the held-out maximum absolute relative error of the
validation-selected model compared with the 0.13.1 child-search arm? Do
they recover planted rank-3 log-separable targets that fit the node cap,
where 0.13.1 does not? Does the trained policy beat the untrained one?

## Data (synthetic, generators isolated from the library)

`make_dataset(suite, seed)` in `examples/separable_fix2_generators.py`.

* **Suites a, b, c1, c2, d, e**: the 0.13.0 generators, unchanged.
* **Suite g**: the 0.13.1 generator, unchanged
  (`examples/separable_fix_generators.py`).
* **Suite h** (new): `y = exp(c0 + sum_{r<=3} lam_r prod_v f_{r,v}(x_v))` on a
  product grid of 3 inputs with 15-25 levels each (drawn per seed).
  * Factors are random formulas of the benchmark grammar with 2-3 tokens
    (cap 60) or 2-5 tokens (cap 100) and at most 1 constant, smooth and
    nondegenerate on the box; per input the three factors and a constant
    are linearly independent on the levels (relative singular value > 1e-6).
  * The planted expression, written as the engine exports a separation,
    must have at most `cap` SymPy nodes: cap 60 for even seeds, 100 for odd
    seeds. Draws are repeated until it fits.
  * The log range is normalized to about 2.
  * Seeds = 1 (mod 4) observe the full grid; others a random 50-100% of
    cells.
  * Noise rotates with the seed: `seed % 3` = 0, 1, 2 gives 0, 0.1% and 1%
    multiplicative noise `1 + sigma * clip(N(0, 1), +-3)`.

Split: the 0.13.0 seeded random 60/20/20 split of rows. Extrapolation set:
per input and side, 50 rows 15% of the range beyond the box, noise-free.

## Seeds

* Suites a, b, c1, c2, d, e: 1201-1208 (8 per suite, 48 data sets).
* Suite g: 1301-1306 (6 data sets).
* Suite h: 1401-1424 (24 data sets; caps 60 and 100 alternate; the 8 seeds
  with `seed % 3 == 0` are noise-free and form primary 2).

The counts were set from the pilot's cost (about 11 minutes per suite-a data
set and 58 minutes per suite-h data set for all seven arms) so that the
compute-matched run takes about 10 hours on 4 cores. Jobs run heavy first
through `examples/separable_fix2_queue.py`, one output file per data set
in `docs/separable_fix2_runs/compute/`.

None was used before. Pilot work is declared below.

## Arms (`examples/separable_fix2_arms.py`)

All arms share data, split, grammar, `max_nodes=100` (exported nodes),
`max_len=80`, `max_depth=14`, 35 free constants in search and refinement,
and the policy and solver settings of `separable_arms.settings()`.
Separation arms use `max_rank=4`.

0. `base`: `enable("progressive", "domain")` (0.12 arm 3); fitted first on
   every data set to set the budget of the others.
1. `child131`: the 0.13.1 `child` arm, unchanged (Stage 2-4 fixes of 0.13.1
   plus child search; `cp_refine_iterations=100` with the dense solver).
2. `nodes`: `child131` + `node_budget=True` (Stage 1).
3. `credit`: `nodes` + Stage 2: `delayed_credit_weight=0.5` (decay 0.9) with
   a stage-2 promotion every 4 batches during training
   (`progressive.train_promote_every=4`), `progressive.screen_per_constant=0.25`,
   `vp_all=True`, `rank_baseline=True` (decay 0.9).
4. `full`: `credit` + Stages 3-5: `collapse_cooldown=10`,
   `collapse_per_head=True`, `collapse_give_up=3`,
   `child_cache_offer_prob=0.5`, `child_cache_no_repeat=True`,
   `log_evidence=True`, `child_select=("loss", "nodes")` with
   `child_select_tolerance=0.05`, `child_constant_guard=1e3`,
   `child_dedupe=True`, `cp_refine_method="structured"`.
5. `full_frozen`: `full` with `train_policy=False`.
6. `full_oracle`: `full` with the planted rank and grouping (suites a, b,
   c1, c2, e, g, h). Reference only, never claimed.

Budget:

* `base` gets 400 unique structures and 2,000 attempts.
* **Compute-matched (primary run).** Arms 1-6 get `base`'s solver work on
  the same data set as `max_solver_evaluations`, with 3x the unique and
  attempt ceilings. Solver work includes residual, Jacobian, decomposition
  and separation evaluations: Stage-1 analysis (including the y-space table
  of `log_evidence`), CP fits and refinements, re-solves, every child-search
  fit and the in-training promotions of delayed credit.
* **Wall-matched (secondary run).** `child131` and `full` get `base`'s fit
  time as `max_wall_seconds`, with `base` re-run in the same invocation, on
  suite h seeds 1401, 1402, 1404, 1405 and suite g seeds 1301, 1302
  (`docs/separable_fix2_runs/wall/`), after the compute-matched run.
* Four processes run in parallel on a 4-core CPU (BLAS and torch at one
  thread each).

## Selection and endpoints

The validation winner (E, then nodes, then mean relative error) is chosen
under each node cap, 60 and 100, from the same front. It is frozen before
the test or extrapolation labels are read. E is the test maximum absolute
relative error. A missing or invalid prediction gives E = +inf, a loss.

**Primary 1.**

* Data: compute-matched run, suites a, b, c1, c2, g and h pooled.
* Difference: d = E(full) - E(child131).
* Test: two-sided Wilcoxon signed-rank, `zero_method="wilcox"`; a +inf
  difference ranks above every finite one and keeps its sign.
* Caps 60 and 100 are tested separately, Holm-adjusted over the two.
* A cap is positive if the Holm-adjusted p < 0.05 and the median d < 0, and
  `full` does not lose to `base` on suite d at that cap (a loss: two-sided
  Wilcoxon p < 0.05 with a positive median d).

**Primary 2.** Recovery on the noise-free suite-h data sets: the cap-100
validation winner has noise-free test E <= 1e-4. `full` is clearly above
`child131` if it recovers at least 3 more data sets and the one-sided exact
binomial test on the discordant pairs gives p < 0.05.

**Success** needs both: primary 1 positive at both caps without a suite-d
loss, and primary 2 clearly above.

**Secondary** (reported, no claim on their own):

* `full` - `full_frozen`: does learning add anything? Per suite and pooled.
  If it does not, that is reported as the finding.
* suite d: `full` - `base` (the guard above, reported in full);
* the ladder `nodes` - `child131`, `credit` - `nodes`, `full` - `credit`,
  and `full_oracle` - `full` (reference);
* node-cap rejections: share of separated structures rejected at the node
  cap, and of all unique structures, per arm;
* projected against exported nodes (share equal, mean absolute difference);
* the rank and LOG distribution of sampled separations on suites g and h,
  against the Stage-1 table's best (grouping, rank) in the data's
  separability report;
* head restarts (count, suppressed by cool-down, given up), cache offers,
  wins and withheld duplicates;
* delayed credit: promotions, structures improved, total reward gain;
* numerical failures caught, `cp_refine` seconds;
* the time per batch, solver work, fit time;
* extrapolation E, paired `full` - `child131`, per suite (cap 100);
* recovery on suite h per arm, and the wall-matched run with the same
  analysis.

## Rules fixed in advance

* No seed, suite or arm is excluded or added after the fact.
* A crash in a run is recorded as a failure (E = +inf). A process crash is
  reported; no rerun is substituted unless it is labelled post hoc and kept
  out of the registered analysis.
* Library defaults and the settings above are not changed after the
  registered runs start. A library bug found during the runs is reported. If
  it is fixed, any affected rerun is labelled post hoc.
* If `full` loses to `full_frozen` or ties it, that is reported as is.

## Pilot (declared)

Before these settings were fixed:

* Smoke runs (`--smoke`) of all arms on suite-h seed 1101 checked that the
  runner and analysis work, and gave the diagnostics quoted in
  `docs/separable_discovery.md` (node-cap rejections, `cp_refine` seconds).
* A profile of one separated batch (`examples/separable_fix2_profile.py`,
  suite-h seed 1101, full 19 x 24 x 23 grid) before and after.
* Full-size runs of all arms on seed 1199 (suites a and h) measured the
  cost per data set, which set the number of seeds above.
* Instrumented sampler runs on the test fixture (caps 40 and 60) measured
  projected against exported nodes and led to context-aware slot
  reservations and to exact corrections only near a limit.

Pilot outputs are not part of any registered analysis.
