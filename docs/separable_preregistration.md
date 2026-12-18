# Pre-registration: learned separable decomposition (0.13 Stage 4)

Written 2026-12-18, before any registered run. The analysis script
`examples/separable_analysis.py`, the runner `examples/separable_arms.py` and
the generators `examples/separable_generators.py` were written at the same
time. They are not changed after the runs start. SHA-256 hashes of these four
files and of the library sources they exercise are in
`separable_preregistration.sha256`.

## Question

Under the same solver work, does the `separation` section (LOG_ROOT +
SEPARATE) lower the held-out maximum absolute relative error of the
validation-selected model on low-rank separable targets, compared with the
0.12 arm 3 (progressive + domain) given the same larger token and constant
caps, without hurting non-separable controls?

## Data (synthetic, generators isolated from the library)

`make_dataset(suite, seed)` in `examples/separable_generators.py`. Odd seeds
have 3 inputs (10 levels each, 1,000 rows). Even seeds have 4 inputs (6
levels each, 1,296 rows). The suites are:

* **a.** `ln y = c0 + Σ_{r≤R} λ_r f_{r,1}(x_i) f_{r,2}(x_j)` on a full grid.
  * Rank R is drawn from 1–4, each term uses a random pair of inputs, and
    every factor is a random one-variable expression of 3–9 nodes from a
    generic generator.
  * The log range is normalized to 2.
* **b.** The same family on 1,000 uniformly scattered rows.
* **c1, c2.** Suite a with multiplicative noise `1 + σ·clip(N(0,1), ±3)`,
  σ = 0.1% and 1%.
* **d.** Non-separable controls, rotating by seed:
  `exp(a·x0·x1/4) + b·x2`, `2 + sin(a·x0·x1) + b·x2`, or
  `(x0 + a·x1 + 1)/(x2 + b·x0 + x_last)`.
* **e.** A rank 1–2 planted log-space part plus `amp·sin(x_i·x_j)`, with
  amp in 0.1–0.3.

Split: a seeded random 60/20/20 split of rows (train/validation/test).

Extrapolation set: per input and side, 50 rows with that input 15% of its
range beyond the box. Labels are noise-free.

## Arms (`examples/separable_arms.py`)

All arms share data, split, grammar (`+ - * /`, `exp log sin cos sqrt
square`), `max_nodes=100`, `max_len=80`, `max_depth=14`, 35 free constants in
search and refinement, and the policy and solver settings in `settings()`.

1. `base`: `enable("progressive", "domain")`.
2. `log`: arm 1 + `separation` with `separate=False` (LOG_ROOT only).
3. `sep`: arm 1 + `separation` (LOG_ROOT + SEPARATE). Default settings,
   except `max_rank=4` to cover the planted ranks. This also applies to arms
   4 and 5.
4. `frozen`: arm 3 with `train_policy=False`.
5. `oracle`: arm 3 with the planted rank and grouping given. It runs on
   suites a, b, c1, c2 and e, and is a reference only, never claimed.

Budget:

* `base` gets 400 unique structures and 2,000 attempts.
* **Compute-matched (primary run).** Arms 2–5 get `base`'s solver work on
  the same data set as `max_solver_evaluations`, with 3× the unique and
  attempt ceilings. Solver work includes residual, Jacobian, decomposition
  and separation evaluations, Stage-1 analysis included.
* **Wall-matched (secondary run).** Arms `log` and `sep` get `base`'s fit
  time as `max_wall_seconds`, with `base` re-run in the same invocation.
* Three processes run in parallel on a 4-core CPU, one suite each.

## Seeds

301–320 (20 per suite, 120 data sets). None was used before. Pilot seeds
901–904 (suites a, b, d) were used only to calibrate cost and to find bugs.
They are not analysed (see "Pilot" below).

## Selection and endpoints

The validation winner (E, then nodes, then mean relative error) is chosen
under each node cap, 60 and 100, from the same front. It is frozen before
the test or extrapolation labels are read. E is the test maximum absolute
relative error. A missing or invalid prediction gives E = +∞, which counts
as a loss.

**Primary.**

* Data: compute-matched run, suites a, b, c1, c2 pooled (80 pairs).
* Difference: d = E(sep) − E(base).
* Test: two-sided Wilcoxon signed-rank, `zero_method="wilcox"`. A +∞
  difference ranks above every finite one and keeps its sign.
* Caps 60 and 100 are tested separately, Holm-adjusted over the two.
* **A cap is positive** if all three hold:
  * the Holm-adjusted p < 0.05;
  * the median d < 0;
  * `sep` does not lose on suite d at that cap. Losing means a two-sided
    Wilcoxon p < 0.05 with a positive median d.

  This is the decision rule "arm 3 beats arm 1 on (a)–(c) without losing on
  (d)".

**Secondary** (reported, no claim on their own):

* the same test per suite (a, b, c1, c2, d, e) and per cap;
* `log` − `base`, `sep` − `log`, `sep` − `frozen`, `frozen` − `base`, and
  `oracle` − `sep` (reference);
* the wall-matched run with the same analysis;
* exact recovery rate on suite a: the share of models whose noise-free test
  E is ≤ 1e-6 (a numerical proxy for exact structure, since constants are
  fitted);
* unnecessary separation on suite d: the share of cap-100 winners whose
  provenance records a SEPARATE decision;
* extrapolation E, paired `sep` − `base`, per suite (cap 100);
* median wall time and solver work per arm, the median, the worst seed, and
  wins and losses.

## Rules fixed in advance

* No seed, suite or arm is excluded or added after the fact.
* A crash in a run is recorded as a failure (E = +∞). A process crash is
  reported, and no rerun is substituted unless it is labelled post hoc and
  kept out of the registered analysis.
* Library defaults and the settings above are not changed after the
  registered runs start. A library bug found during the runs is reported. If
  it is fixed, any affected rerun is labelled post hoc.

## Pilot (declared)

Round 1 (seeds 901–902, suites a, b, d) ran before these settings were
fixed. It found two problems:

* the grouping head's embedding table was too small for four inputs (a
  crash);
* the Stage-1 table cost more than the whole matched budget on four-input
  scattered data.

Both were fixed, along with these changes:

* the budget head now chooses the fraction of the room given to the
  children (0.25, 0.5, 1.0) instead of a decay across rank terms;
* the analysis table is a cheaper screening fit (`table_iterations=15`);
* `surrogate_levels=8`.

Round 2 (seeds 903–904) checked that the fixed code runs. It found one
more runner bug: the oracle rank 4 exceeded the default `max_rank=3`. The
benchmark arms now use `max_rank=4`, and a configuration error is recorded
as a failed run instead of stopping the runner. Pilot outputs are
in `docs/separable_pilot/`. They are not part of any registered analysis.
