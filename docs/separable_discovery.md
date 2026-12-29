# Learned separable decomposition (0.13.0-0.13.4)

This opt-in `separation` section of `NeuralDiscoveryConfig` lets the
hierarchical controller decide to model `ln y` and to split a slot into a
low-rank sum of products of smaller formulas, each restricted to a group of
variables. It is off by default. With it off, the sampler reproduces the
0.12.0 hierarchy token for token, and no 0.11/0.12 search path, default or
saved model changes.

The task: given raw numeric `X` and finite `y`, find compact expressions that
minimize `E = max_i |ŷ_i − y_i| / d_i`. With the default
`error_mode="relative"`, `d = |y|` and `E = max_i |ŷ_i / y_i − 1|`, the 0.12
objective, now for nonzero targets of either sign. See
[Targets of any sign](#targets-of-any-sign) for zeros and the other
objectives.

* **The policy is the only source of structure.** It decides whether to take
  the log, whether to separate, the rank, the grouping of variables, the
  token budget and every token of every child.
* **Numerics only fit constants and compute the numeric targets** that
  those decisions condition on.
* **No hand-written structure.** Nothing encodes a formula template, a
  skeleton, an error threshold, a node threshold other than the caller's
  `max_nodes`, input identities, column names or a particular equation.
  The generic partitions of the slot's variables are enumerated, and the
  policy chooses among them.

```python
from nsr_engine import NSREngine
from nsr_engine.neural_config import enable

config = enable("progressive", "domain", "separation")
engine = NSREngine(
    discovery_mode="hierarchical", score_metric="max_abs_relative",
    constant_fit="relative_slp", const_mode="free", standardize=False,
    affine_reward=False, boosting=False,
    max_nodes=100, max_len=80, search_max_free_consts=35, refine_max_free_consts=35,
    max_depth=14, neural_config=config,
)
front = engine.fit(X_train, y_train)
engine.discovery_stats_["separability"]     # training-only analysis report
```

[examples/separable_discovery.py](../examples/separable_discovery.py) runs it
on a synthetic separable target.

0.13.1 adds child search and fixes for candidates that failed before fitting
or at export, all opt-in: see
[Child search and fixes (0.13.1)](#child-search-and-fixes-0131) and
[examples/separable_child_search.py](../examples/separable_child_search.py).

## Why

Many responses are close to low-rank separable in log space:

ln y ≈ Σ_{r=1..R} Π_g f_{r,g}(x_{S_g})

where the groups S_g partition the inputs. Split this way, each factor is a
short formula in one or two variables. Found whole, the expression needs
80–100 nodes and 25–35 coupled constants. A product of poor factors scores
badly, so partial progress earns little reward.

## Stage 1: separability analysis (`nsr_engine.separable`)

Everything uses the fitting rows only and is deterministic for a seed.

1. **Grid detection** (`detect_grid`).
   * Distinct levels per feature are found to 12 significant digits.
   * The report gives the levels per feature, the per-feature slice coverage
     (minimum and mean over levels) and the observed fraction of cells.
   * Duplicate cells are averaged. Their pooled spread is reported as a noise
     estimate (`noise_log`).
   * The grid is used if every feature has 2 to `max_grid_levels` levels, the
     grid has at most `max_cells` cells, and at least `grid_coverage` of them
     are observed.
2. **Surrogate** (`Surrogate`), used for rows that are not on a usable grid.
   * It is a thin-plate RBF interpolant on robustly standardized features,
     with a fixed generic recipe.
   * The smoothing is chosen from a fixed list by `surrogate_folds`-fold
     cross-validation on a seeded subsample. The out-of-fold RMS and maximum
     error are reported.
   * It is evaluated on `surrogate_levels` per-feature quantile levels
     (2%–98%).
   * **The surrogate only supplies child targets. It never scores a
     candidate.** Every candidate is fitted and scored on the original rows.
3. **Masked CP-ALS** (`cp_als`).
   * It fits `offset + Σ_r Π_m A_m[:, r]` to a tensor with holes, after
     grouping the slot's variables into modes.
   * Each sweep imputes the holes with the current model (EM). It then solves
     every mode by its normal equations, followed by a line-search
     extrapolation step.
   * Several seeded starts are used: the first is SVD-based. Rank `R`
     warm-starts from rank `R − 1`.
   * Optional Lawson reweighting multiplies the weights of observed cells by
     their absolute residuals, so the factors approach the **minimax** fit,
     not only least squares.
4. **Span constraints.** `cp_als(..., constraints={(mode, r): B})` keeps
   column `r` of `mode` in `span(B)`, where `B` is a fixed formula's values,
   optionally with a constant column. The coefficients are re-solved in every
   update. `mode_update` builds only `R × R` Gram blocks per row.
   `mode_update_kronecker` is the expanded reference, and the tests check
   that the two agree.
5. **Gauge** (`gauge`). Columns get unit RMS and a canonical sign (a
   nonnegative sum). The scales and signs go into the weights and are
   recorded, and ranks are ordered by |weight|.

`discovery_stats_["separability"]` holds:

* the grid or surrogate diagnostics;
* for every candidate grouping and rank, the discrete model's maximum
  absolute error on the fitting rows (in `ln y`, and as a relative error);
* the work spent.

The table is a screening fit (`table_starts`, `table_iterations`, no Lawson),
because it is a diagnostic and an optional policy input. A (grouping, rank)
that the policy actually picks is refitted once with the full settings
(`als_starts`, `als_iterations`, `lawson_iterations`) and cached.

## Stage 2: actions of the hierarchical controller

* **LOG_ROOT.** At the root, the controller may choose `LOG`, but only when
  every training target has the same sign.
  * For positive targets, the tree becomes `exp(child)` and the child's
    numeric target is `ln y`.
  * For negative targets, it becomes `neg(exp(child))`, exported as
    `-exp(child)`, and the child's target is `ln(−y)`.
  * With mixed signs or any zero, LOG is masked.
  * After sampling, the whole child is fitted to its log target by
    **absolute** minimax, because max|ŷ/y − 1| ≈ max|ln|ŷ| − ln|y|| for
    small errors. That fit is used as a warm start and its loss is reported
    (`log_child_loss`).
  * The candidate's score is always the selected objective on `y`.
* **SEPARATE**, followed by three head decisions:
  1. **Rank** `R` in 1…`max_rank`.
  2. **Grouping**: a partition of the slot's active variables into at least
     two groups. With at most `max_groupings` partitions, all of them are
     offered. Otherwise a seeded random sample is offered, which always
     contains the all-singletons partition and a two-group partition.
  3. **Budget**: the fraction (`budget_splits`) of the slot's remaining token
     room that the children may use, shared equally.

  SEPARATE is offered at any controller slot whose target is defined and
  lies on a product grid: the root (`y`), the `ln y` child, the second child
  of an earlier 0.12 decomposition (grid rows only), or a child of an
  earlier separation (`nested`). The slot becomes
  `C0 + Σ_r C_r · Π_g child_{r,g}`.
  * Child `(r, g)` may only use the variables of group `g`. Other variable
    tokens are masked.
  * Rank, grouping and the depth or constant budget are masked when the
    layout would not fit `max_len`, `max_depth` or the free-constant cap.
  * The fixed tokens are emitted in prefix order between the children. The
    sampler reserves their tokens and constants.
* **Child targets and conditioning.** A child's target is its unit column
  of the current CP factors, on the level grid of its group. Its summary
  feeds the 0.12 conditioning vector and the per-feature correlations, so
  every decision inside a child sees its own target. With
  `analysis_conditioning`, the Stage-1 error for each rank and for each
  (grouping, rank) is an extra input of the rank and grouping heads.
* **Child fitting.** A completed child is fitted to its signed target by
  absolute minimax SLP (`child_loss="absolute"`). The alternative,
  `"exp_relative"`, minimizes `max|exp((f − t)/s) − 1|`, which equals
  `|f − t|/s` to first order. Signed targets never reach the
  positive-target solver.
* **Sequential replacement.** Children are completed in prefix order. Before
  each later child starts, the completed ones are fitted. The CP factors are
  then re-solved with those children span-constrained (`resolve_iterations`
  sweeps, warm-started). Each later child's target therefore absorbs the
  errors of earlier children.
* **Joint fit and credit.** The complete expression is always fitted
  against the original `y` with the max-relative minimax solver.
  * One start carries the children's constants and the re-solved outer
    scales: `C0` is the offset, and `C_r = Π_g c_{g,r}`.
  * When the separation is the `ln y` child, a second start solves `C0` and
    the `C_r` exactly by one LP on `ln y` (variable projection: `ln ŷ` is
    affine in them).
  * The policy is credited with the joint loss.
  * `aux_reward_weight` (default 0) adds `−log(ε + mean child loss)` as a
    training-only shaping term. It is reported per batch
    (`aux_reward_mean`) and never enters final scoring.
* **Masks and replay.** These all enter the stored trace and the
  log-probabilities:
  * every decision: LOG, SEPARATE, the rank, grouping and budget heads, and
    the tokens;
  * every mask, including the variable masks and the head masks;
  * the head inputs: the conditioning vector, the Stage-1 error features
    and the candidate group memberships.

  Replay, `subset` and `merge` reproduce the log-probabilities, so the 0.12
  replay buffer works unchanged.
* **Export.** Candidates are ordinary prefixes (`exp`, `+`, `*` and `C` need
  not be in the grammar). They are compiled, fitted and exported like any
  other candidate. Nodes are counted on the final SymPy tree after inlining,
  and `max_nodes` is enforced there. Separated candidates are promoted and
  resumed by the progressive stages like any other.
  `provenance["sampled"]` records the decisions behind a structure.
* **Configuration check.** With `separate=True`, `fit` raises a clear
  `ValueError` unless `max_len ≥ ⌈0.8·max_nodes⌉` and both free-constant caps
  are `≥ ⌊0.35·max_nodes⌋`. `LOG_ROOT` alone needs no extra room.

## Targets of any sign

`score_metric="max_abs_relative"` takes two engine parameters (new in
0.13.0) that set the minimized error `max_i |ŷ_i − y_i| / d_i`:

| `error_mode` | `d_i` | Targets |
| --- | --- | --- |
| `"relative"` (default) | `|y_i|` | finite, nonzero, either sign |
| `"stabilized"` | `max(|y_i|, error_floor)` | finite; zeros allowed |
| `"absolute"` | 1 | finite; zeros allowed |

`error_floor` (target units, `> 0`) is required with `"stabilized"` and is
rejected otherwise. Zeros under `"relative"`, and nonfinite targets in any
mode, raise a `ValueError` that names the alternatives.

* **One objective throughout.** The constant solvers (relative SLP, the
  progressive problems, least-squares control, custom optimizers) minimize
  `(ŷ − y)/d`. Rewards come from the exported score, and so does the front's
  `score`. Under domain normalization the targets are divided by a power of
  two, and the floor or unit is divided by the same exact factor, so scores
  stay in raw units.
* **Backward compatible.** For positive targets under `"relative"`, the
  residual is computed as `ŷ/|y| − y/|y|`, which is bitwise `ŷ/y − 1`. All
  0.11/0.12 paths and fronts are unchanged; a test checks this, alongside
  the 0.12 golden sampler fixture.
* **Signed LOG.** As above: `exp(child)` for positive targets,
  `-exp(child)` for negative ones, and masked otherwise. The variable
  projection start of the outer coefficients solves its LP on `ln(−y)` under
  a negated root.
* **Direct separation of signed targets.** Without a common sign there is
  no log tensor.
  * Stage 1 decomposes `y` itself. On scattered rows the surrogate is fitted
    to `y`, not `ln y`.
  * The error table measures the objective's error `|model − y| / d` on the
    rows (`report["table_space"] == "y"`, `"target_sign"`, `"objective"`).
  * The root `y` tensor carries the objective's per-cell denominators.
    Whenever `y` itself is separated (also for one-signed targets, when the
    policy chooses SEPARATE without LOG), CP-ALS weights the cells by
    `1/d²`, and its Lawson steps reweight by the scaled residual. The factors
    therefore approach the minimax fit of the selected objective, not of the
    plain absolute error.
  * Weighted fits start without an offset.
* **Children** fit their factor columns by absolute minimax (or
  `exp_relative`), as before. A factor column is a dimensionless direction
  of the decomposition, so it has no target objective of its own. The joint
  fit and the score use the selected objective.
* **Encoder and profile.** For targets with negatives or zeros, the 0.12
  dataset summary uses a signed log scale, `asinh(y/s)` with `s` the median
  nonzero |y|. The training profile reports the negative and zero fractions.

Exploratory benchmark (not pre-registered;
[examples/signed_targets_benchmark.py](../examples/signed_targets_benchmark.py),
raw output in `docs/signed_runs/`):

* Seeds 1, 3, 5 and 7: 4 per suite. Each uses 3 inputs and 1,000 grid rows
  from the registered planted generator.
* `base` gets 200 unique structures. The other arms are compute-matched to
  it.
* The endpoint is the test error, under each suite's objective, of the
  validation winner within 100 nodes. There were no incomplete runs.

| Suite (objective) | base median | log median (W/L vs base) | sep median (W/L vs base) |
| --- | --- | --- | --- |
| positive (relative) | 0.634 | 0.635 (2/2) | 0.329 (4/0) |
| negative (relative) | 0.686 | 0.722 (2/2) | 0.382 (3/1) |
| mixed, `(x0−m)·exp(L/2)` (relative) | 1.000 | — | 0.599 (4/0) |
| mixed additive, `L − c`, near-zero targets (relative) | 1.000 | — | 1.000 (1/0) |
| zeros (stabilized, floor 5% of median \|y\|) | 0.982 | — | 0.711 (3/1) |
| zeros (absolute) | 0.906 | — | 0.373 (4/0) |

How to read these results:

* With four seeds per suite, they are a functional check that the signed
  paths work end to end, not evidence of an effect.
* Negative targets behave like their positive mirror, as the `-exp`
  construction intends.
* On mixed signs and zeros, `base` mostly finds only `0` (E = 1 under
  relative error). Direct separation of `y` gives `sep` its gains there.
* The additive mixed case, with targets within ~1% of zero, stays
  unsolved by both arms under relative error. This is the limitation below.

Limitations:

* **Relative error near zero.** Relative error is harsh near zero
  crossings: a target of 1% of the median |y| needs a fit 100 times tighter
  there. For such data, `"stabilized"` with a floor near the noise level is
  usually the meaningful objective.
* **Absolute objective with LOG.** A log-space child fit approximates
  relative, not absolute, error. Under `"absolute"`, LOG candidates still
  get their final constants from the absolute joint fit, but their warm
  starts are relative-error starts.

## Configuration (`SeparationConfig`, all off by default)

| Field | Default | Meaning |
| --- | --- | --- |
| `enabled` | `False` | switch the section on |
| `log_root` | `True` | offer LOG at the root |
| `separate` | `True` | offer SEPARATE (needs Stage 1) |
| `max_rank` | 3 | largest rank R |
| `max_groupings` | 16 | partitions offered per slot (sampled beyond this) |
| `budget_splits` | (0.25, 0.5, 1.0) | learned fractions of the room for the children |
| `nested` | `True` | allow SEPARATE inside a child |
| `grid_coverage` | 0.5 | minimum observed fraction of cells for grid mode |
| `max_grid_levels` | 64 | most levels per feature for grid mode |
| `max_cells` | 20000 | most cells of a grid or surrogate tensor |
| `surrogate_levels` | 8 | quantile levels per feature for the surrogate grid |
| `surrogate_folds` | 5 | folds choosing the RBF smoothing |
| `surrogate_rows` | 1500 | rows used by the surrogate fit |
| `table_starts`, `table_iterations` | 1, 15 | screening fits of the analysis table |
| `als_starts`, `als_iterations` | 2, 150 | full CP fit of a chosen grouping and rank |
| `lawson_iterations` | 4 | Lawson steps (2 sweeps each) |
| `resolve_iterations` | 10 | sweeps per span-constrained re-solve |
| `span_offset` | `False` | add a constant column to child bases (affects targets only) |
| `child_fit_iterations` | 8 | SLP iterations per child fit |
| `child_loss` | `"absolute"` | or `"exp_relative"` |
| `analysis_conditioning` | `True` | Stage-1 errors as head inputs |
| `aux_reward_weight` | 0.0 | training-only child-loss shaping |
| `oracle` | `None` | benchmark reference only: fix rank and grouping |

## Cost model

Separation work is counted in `FitStats.extra["separation_evaluations"]`
and enters `solver_work`, `max_solver_evaluations` and compute matching. It
is measured in row-evaluation units:

`(ALS sweeps × tensor cells + child-fit evaluations × support points) / training rows`

The Stage-1 table is charged at the start of the fit. A chosen (grouping,
rank) costs one full CP fit the first time. After that, every separated
sample costs, per child, one child fit on the level grid (small) and one
re-solve of `resolve_iterations` (+ up to 4 Lawson) sweeps over the tensor.

* On a 1,000-cell grid with 600 training rows, the table costs a few hundred
  units for 3 inputs and about 1,400 for 4.
* A separated sample with four children costs about 100–250 units. An
  ordinary screen costs 20–60.
* LOG_ROOT alone adds one absolute-minimax fit of the child per sample and
  runs no Stage-1 analysis.

## Limitations

* **Separability is a hypothesis, not a guarantee.** It is a structural
  hypothesis the policy may select. The analysis table says how well a
  discrete low-rank model fits the training rows. It does not say that short
  formulas exist for the factors, or that the policy will find them.
* **Extrapolation.** Separated fits can extrapolate poorly beyond the
  training box. Factors are fitted on the observed levels only, and a
  product amplifies the extrapolation error of each factor.
* **Surrogates can invent structure.** On sparse or noisy scattered data, the
  RBF surrogate's smooth low-rank-looking tensor can suggest separations the
  data do not support. Its out-of-fold error is in the report, and
  candidates are always scored on the original rows.
* **Scattered data.** On scattered rows, SEPARATE is offered only for the
  root `y` and `ln y` targets, whose tensors come from the surrogate. The
  second child of a 0.12 decomposition has a per-row target and needs a
  grid.
* **Compute.** The cost is real and is charged to the arm. At small budgets
  the Stage-1 table and the re-solves take budget from the search itself.
* **Maximum relative error saturates.** For under-predictions,
  `max|ŷ/y − 1|` saturates near 1. A partly right separated candidate on a
  target with a wide dynamic range therefore scores almost like a wrong one,
  which weakens the learning signal. This affects every arm, but it is the
  main obstacle the policy faces before it finds good children.

## Measured results

The design is pre-registered in
[separable_preregistration.md](separable_preregistration.md), with hashes in
`separable_preregistration.sha256`. The design:

* seeds 301–320 on suites a, b, c1, c2, d and e (120 data sets);
* five arms, compute-matched;
* analysis by `examples/separable_analysis.py`.

Raw output is in `docs/separable_runs/`. The analysis is
`compute_analysis.json`, and all 120 data sets completed. One `frozen` run
had no valid model and counts as a loss (E = ∞). The wall-matched secondary
run is reported below. All nine hashed files matched `separable_preregistration.sha256` after both runs. The signed-target change ([Targets of any sign](#targets-of-any-sign)) was made afterwards. It edits five of the hashed library files, so those hashes now describe the code as benchmarked, not the current code.

**Primary endpoint (registered rule): positive at both node caps.** `sep`
is compared with `base` on suites a–c2 pooled (80 pairs), using the test E
of the validation winner. Δ is E(`sep`) − E(`base`), in percentage points.

| Cap | `base` median E | `sep` median E | Median Δ | `sep` wins/losses | Wilcoxon p (Holm) | Suite d (controls) |
| --- | --- | --- | --- | --- | --- | --- |
| 60 | 0.670 | 0.501 | −13.5 pp | 68/9 | 1.1e-10 | −16.8 pp, 17/3, not a loss |
| 100 | 0.637 | 0.501 | −10.6 pp | 66/13 | 1.2e-9 | −14.8 pp, 16/4, not a loss |

`sep` wins on every suite at both caps (per-suite p ≤ 0.016). Its worst
seed is no worse than `base`'s worst seed: 1.02 against 1.03.

**What the secondary comparisons say about *why*.** Read the primary
result with these in mind:

* **The learned policy adds nothing measurable.**
  * `sep` against `frozen`, the same action space with an untrained policy:
    median Δ 0.0 pp, 28 wins and 37 losses at cap 60 (p = 0.45). At cap 100,
    27 wins and 39 losses (p = 0.37).
  * `frozen` beats `base` by as much as `sep` does: −15.3 pp, 69/10.
  * The gain therefore comes from the separation action and its numerics:
    the sum-of-products layout, CP child targets, warm starts and the LP
    variable projection. It does not come from learning when to use them.
  * The policy chose SEPARATE in about 9% of samples and LOG in about 8%,
    the same rates as the frozen policy.
* **The gain is not specific to separable targets.**
  * `sep` improves the non-separable controls (suite d) by about as much as
    the planted suites: −16.8 pp at cap 60.
  * 95% of its cap-100 winners on suite d contain a SEPARATE decision.
    `frozen` shows the same, so this is not unnecessary separation that
    learning failed to avoid.
  * The layout `C0 + Σ C_r Π child` with fitted outer constants acts as a
    useful generic parametric family at this budget. Its value does not
    depend on the target being low-rank.
* **No exact recovery.** No arm recovered a suite-a model with noise-free
  test E ≤ 1e-6. All errors remain large, with median E about 0.45–0.65.
  These are better approximations, not discovered laws.
* **LOG_ROOT alone** gives a small gain at cap 60: −2.9 pp, 53/22, p = 2e-4
  (uncorrected, secondary). It shows no clear gain at cap 100: −1.1 pp,
  p = 0.08. Most of `sep`'s gain is over `log`: −8.2 pp at cap 60.
* **The oracle grouping and rank (reference)** improve on `sep` by a median
  4.1 pp (p ≈ 0.055 at both caps). Choosing the grouping is not where most
  of the remaining error comes from.
* **Extrapolation** (15% beyond the box, cap 100): `sep` has the lower
  median on every suite, but only c2 reaches p < 0.05 (p = 0.044,
  uncorrected). Both arms have catastrophic worst cases, up to 1e25–1e42 on
  the planted suites, from exponentials leaving the box.
* **Cost.** Median fit time is 96 s for `sep` and 96 s for `base`. Median
  solver work is 18.9k units for `sep` against 17.8k for `base`.
  * The matched arms overshoot the work limit by about 6%, because the
    budget is checked between batches.
  * Removing that overshoot is unlikely to erase a 10–14 pp median
    difference, but it has not been tested.

**Wall-matched secondary run** (`wall_analysis.json`, all 120 complete). In
this run, `log` and `sep` get `base`'s fit time. The pattern is the same:

* `sep` − `base` on a–c2 (80 pairs):
  * cap 60: −17.2 pp, 68 wins / 8 losses, Holm p = 3.8e-11;
  * cap 100: −14.0 pp, 68/11, p = 1.1e-10.
* The controls (suite d) improve too: −15.5 and −13.3 pp.
* `log` − `base`: −2.3 pp at cap 60 (p = 0.003) and 0.0 at cap 100.
* 90% of `sep`'s cap-100 winners on suite d contain a SEPARATE decision.
* Median fit time is 93 s for `sep` and 87 s for `base`, so `sep`
  overshoots the time limit by about 7% in the median, the same kind of
  between-batch check.
* No arm recovered an exact model.

**Conclusion.**

* **The registered claim holds.** Under matched compute and matched wall time, the separation
  section lowers held-out maximum relative error on planted separable
  targets without hurting the controls.
* **The narrower claim does not.** "The policy learns to find separable
  structure" is not supported: the benefit is the same with a frozen policy
  and on non-separable targets.

## Child search and fixes (0.13.1)

Every 0.13.1 option is off by default. With all of them off, 0.13.0 is
reproduced token for token: `tests/data/separation_013_golden.json` holds
samples, log-probabilities, child losses and a small fit's front made by the
0.13.0 release, and `tests/test_child_search.py` checks them. The 0.11/0.12
paths, the 0.12 golden fixture and saved configurations are unchanged; new
fields are omitted from `to_dict()` at their defaults, so earlier
configuration fingerprints do not change.

### Why

On separable targets 0.13.0 chose sensible structures (LOG, SEPARATE, a good
grouping) but filled them badly. An instrumented 12-batch run on a planted
rank-3 suite-g data set (seed 402, 2,587 training rows, `max_len=80`,
`examples/separable_fix_diagnostics.py`) showed:

| Measure (seed 402, 12 batches of 16) | 0.13.0 `sep013` | 0.13.1 `child` |
| --- | --- | --- |
| Unique / valid structures | 284 / 115 (0.405) | 284 / 153 (0.539) |
| Separated unique (valid) | 28 (14) | 21 (18) |
| Rejected: no finite start | 29 | 20 |
| Rejected: unstable serialization | 61 (11 separated) | 0 |
| Rejected: serialization parity | 25 (3 separated) | 33 |
| Rejected: node cap | 54 | 78 |
| Invalid starts, default / scaled | 174 / 107 | 120 / 77 (+ safe 28, shrink 160) |
| Child loss, median / p90 (unit columns) | 1.48 / 9.37 | 0.318 / 1.04 |
| Warm-start E of separated candidates, median | 0.85 | 0.76 |
| Best training E | 0.446 | 0.2005 |
| Seconds per batch / solver work | 6.8 / 15,513 | 8.75 / 20,246 |

The right column is the `child` arm of the benchmark below (Stages 2-4
plus child search) on the same data, seed and number of batches; it is not
compute-matched (it used 31% more solver work).

* The remaining "no finite start" structures are invalid for every
  constant (for example a division by `x2 - x2`, or `exp(exp(exp(.)))` of a
  wide input); the safe starts cannot and should not rescue them.
* The parity rejections that remain are real disagreements between the
  engine and the exported expression (for example `sin(423 x + 4e5)`, or
  values that cancel to ~1e-10). Several miss the 1e-10 / 1e-12 tolerances
  narrowly. The tolerances were kept.
* More structures hit the node cap because more candidates now reach a
  fit; the cap is the caller's `max_nodes`.

* In 0.13.0 each child got `room // n_children` tokens and one sample from
  the policy; the median child loss was 1.48 on unit-RMS factor columns, so
  the children did not fit their targets.
* Rejections before fitting were candidates whose every start overflowed;
  export rejected fitted candidates because SymPy re-wrote the printed
  form when it parsed it (`unstable_serialization`).

### Stage 1: child search

`SeparationConfig(child_search=True)`:

* **Best of K.** When a child slot of an outermost separation opens, the
  sampler copies the sample's whole state into `child_samples` clone rows:
  the policy's hidden states and previous tokens, the partial tree, the
  stack, masks, budgets and targets. Each clone samples one complete child
  from that same state with the same variable mask and room. When all are
  complete, each candidate is fitted to the child's target and the lowest
  loss wins; ties go to fewer tokens, then to the earlier candidate. The
  sample continues from the winner's state, so its tokens, its hidden state
  and its log-probability are exactly those of a policy that sampled the
  winner. Nested separations inside a child sample their own children once.
* **The trace.** Two pseudo-decisions record the search: `FORK` (new clone
  rows and their source rows) and `JOIN` (the parent row and its winner).
  Replay applies them in order, so replay, `subset` and `merge` reproduce
  every log-probability; clone rows are renumbered after the samples in
  `FORK` order. `Trace.extra["clone_log_prob"]` holds each candidate's
  log-probability.
* **The gradient.** A sample's log-probability includes only its selected
  children, so the policy gradient of the full-model reward flows through
  the chosen child (the structure that was scored). The other candidates
  enter training only through the optional child credit.
* **Child credit** (`child_credit_weight > 0`, training only). Every
  candidate gets the reward `-log(1e-12 + loss)` with a baseline per
  (child depth, group size), an exponential average with decay
  `child_credit_decay`. The term is `-weight * mean((r - b) * log p)` over
  all candidates, and it is reported per batch as `child_credit_mean`. It
  never enters final scoring.
* **Child cache.** Fit-wide, keyed by a hash of the quantized unit target
  column (two decimals), the group's variables and the child's room. It
  keeps the `child_cache_size` best (loss, tokens, constants). At a fork,
  `child_cache_offer` of them are offered as extra candidates: a clone that
  is forced to emit the cached tokens while the masks allow them (then it
  continues as an ordinary sample). Its tokens are still policy decisions
  with recorded log-probabilities; a cached winner is self-imitation. The
  cache is filled in sampling order and is deterministic for a seed; replay
  never reads it.
* **Room.** `min_child_room` (a fraction of `max_len`, rounded up) masks
  ranks, groupings and budget splits that cannot give every child that many
  tokens; `min_room_binds` / `min_room_decisions` report how often the mask
  removes an option that was otherwise feasible. `child_budget="equal"`
  shares the room equally (0.13.0); `"greedy"` lets each child use what is
  left, keeping the minimum for later children.
* **Child fits.** `child_search_iterations` SLP steps per candidate (8 in
  0.13.0). With `child_projection`, the child's outer scale is free: the
  fit minimizes `max |a f(theta) - t|`, each start gets its least-squares
  `a` first (variable projection), and the SLP refines `a` and `theta`
  together. The separated layout absorbs `a` in `C_r`, so the projection
  ranks children by shape. With `span_offset`, an offset is free too. Every
  candidate's loss, R² and maximum error against the unit column are in
  `provenance["sampled"]["child_search"]`.
* **CP refinement** (`cp_refine_iterations`). CP-ALS stalls on exact but
  ill-conditioned low-rank tensors (nearly collinear factors). After the
  ALS of a chosen (grouping, rank), a trust-region least-squares step on all
  factors and the offset jointly (`separable.cp_refine`) is kept if it
  lowers the maximum error. Its evaluations are charged as ALS cells.

### Stage 2: candidates that fail before fitting

* **Safe starts** (`domain.safe_starts`). Two vectors that are finite by
  construction for nested `exp`/`pow`: constants inside the argument of
  `exp` (`sinh`, `cosh`, `tan`), `pow`, `expC` and `powC`, and the constant
  of `expC`/`powC` itself, start at 0 (or, in the second vector, at a small
  value `0.1 / range` of the argument on the rows); elsewhere an added
  constant starts at 0, a factor or divisor at 1, and a lone root constant
  at the median `|y|`. Each is followed by a `safe_lp` start: the constants
  the expression is jointly affine in along its top sum
  (`progressive.linear_slots`) are solved by the existing minimax LP, on
  `ln |y|` under a log root. A `shrink` family adds the default starts times
  0.1 and 0.01. Invalid starts by family are in
  `discovery_stats_["start_families"]`.
* **Failed children** (`failed_child_fallback`). A child whose fit fails
  gets the safe start as its hint and its rank term the scale `C_r = 0`, so
  the joint fit starts from a finite point; the outer LP start is computed
  as before.

### Stage 3: export

`domain.stable_export`: when the printed expression is not a fixed point of
`str(sympify(.))` (numbers distributed over sums, `re()`/`im()` of symbols,
`1/sqrt(...)` rewrites), export re-parses until the printed form stops
changing (at most 4 rounds) and returns that expression; the existing value
parity check on the training rows (`rtol=1e-10`) is applied to it.
Candidates whose values disagree, or whose literals overflow
(`serialization_range`), are still rejected. `discovery_stats_
["export_resettled"]` counts the settled exports.

### Stage 4: search health

* **Head entropy** of LOG, SEPARATE (binary, where offered), rank, grouping
  and budget is reported per batch (`history[k]["head_entropy"]`).
  `head_entropy_floor` adds `weight * sum relu(floor - H)` to the training
  loss.
* **Collapse guard.** After `collapse_batches` consecutive batches whose
  share of new structures is below `collapse_new_rate`, the separation
  heads and the LOG/SEPARATE logits are re-initialized (seeded) and the
  optimizer is rebuilt (`head_restarts`).
* **Training reward** (`training_reward`). `"log_ratio"` trains on
  `max |ln(f/y)|` for one-signed targets (a wrong-signed or zero prediction
  counts as 50); `"smooth"` on the 4-norm of the objective's residual.
  Selection, the front and final scores stay on the selected objective. The
  reward used is recorded per batch.
* **Polish reserve** (`progressive.polish_reserve`). The search stops at
  `1 - reserve` of the wall and work limits; the final promotions get the
  rest. `discovery_stats_["polish"]` reports the reserve and what it used.
* **Re-solve cache** (`resolve_cache`). Span-constrained re-solves with an
  identical tensor, grouping, rank, warm start and constraint bases are
  reused (they recur when children come from the cache).

### Configuration (0.13.1 fields, all off by default)

| Field | Default | Benchmark `child` | Meaning |
| --- | --- | --- | --- |
| `SeparationConfig.child_search` | False | True | best-of-K child candidates |
| `child_samples` | 4 | 4 | K |
| `child_budget` | "equal" | "equal" | room split ("equal", "greedy") |
| `min_child_room` | 0.0 | 0.0625 | minimum room per child, fraction of `max_len` |
| `child_search_iterations` | 24 | 24 | SLP steps per candidate fit |
| `child_projection` | True | True | free outer scale (variable projection) |
| `child_cache_size` / `child_cache_offer` | 3 / 1 | 3 / 1 | children kept / offered per key |
| `child_credit_weight` / `child_credit_decay` | 0.0 / 0.9 | 0.5 / 0.9 | child-level REINFORCE term |
| `cp_refine_iterations` | 0 | 100 | joint CP refinement evaluations |
| `failed_child_fallback` | False | True | safe start and `C_r = 0` for failed children |
| `resolve_cache` | False | True | reuse identical re-solves |
| `head_entropy_floor` / `head_entropy_weight` | 0.0 / 0.05 | 0.15 / 0.05 | per-head entropy floor (nats) |
| `collapse_new_rate` / `collapse_batches` | 0.0 / 5 | 0.1 / 5 | collapse guard |
| `training_reward` | "objective" | "log_ratio" | training-only error |
| `DomainConfig.safe_starts` | False | True | safe, LP and shrink starts |
| `DomainConfig.stable_export` | False | True | settle the printed form |
| `ProgressiveConfig.polish_reserve` | 0.0 | 0.1 | share of the limits kept for the final polish |

The benchmark values were fixed before the registered run; they were not
tuned against it.

### Cost model

Child search is charged like the rest of separation work, in row-evaluation
units: every candidate fit adds its evaluations times the child's support
points, CP refinement adds its cells, and both enter `solver_work` and
compute matching. Per separated sample with `n` children, child search
costs about `K + offered` child fits per child instead of one, plus one
re-solve per child (shared through `resolve_cache` when identical). Safe
starts add up to 4 starts (each with an LP on at most 1,500 rows) and
`2 x` the default starts to every screen.

**Where the time goes.** A profile of the `child` arm (suite g, 2,587
rows, `max_len=80`, 6 batches of 16, about 90 s):

| Part | Seconds |
| --- | --- |
| Export (SymPy): `to_sympy` 26 s, `sympify` 15 s | 47 |
| Constant fits (mostly the minimax LP, `linprog` 24 s) | 25 |
| Sampling, including child-search fits at JOIN (7.6 s) | 14 |
| Other | ~4 |

Export, not child search, dominates. Declaring the symbols real did not make
it faster. The waste removed (the re-solve cache, and a quarter of the SLP
steps for candidates that start from cached constants) was not timed on its
own. Per batch the `child` arm took 8.75 s against 6.8 s for `sep013` in the
diagnostic above, because it fits K + 1 candidates per child; the benchmark
charges that work to it.

### Measured results (0.13.1)

The design is pre-registered in
[separable_fix_preregistration.md](separable_fix_preregistration.md), with
hashes in `separable_fix_preregistration.sha256`; all 33 hashed files still
matched after the compute-matched run. Seeds 601-620 on suites a-e (120 data
sets) and 501-530 on suite g (30), six arms, compute-matched to `base`; four
workers took 15.4 hours. Raw output is in `docs/separable_fix_runs/` and the
analysis in `compute_analysis.json` / `.txt`. All 900 runs completed; none
lacked a valid model.

**Registered outcome: not a success.** Primary 1 is positive at both caps;
primary 2 fails because no arm recovered any target.

**Primary 1: `child` against `sep013`** on suites a, b, c1, c2 and g pooled
(110 pairs), test E of the validation winner, Δ = E(`child`) − E(`sep013`):

| Cap | `sep013` median E | `child` median E | Median Δ | Wins/losses | Wilcoxon p (Holm) | Suite d: `child` − `base` |
| --- | --- | --- | --- | --- | --- | --- |
| 60 | 0.462 | 0.346 | −10.2 pp | 89/21 | 1.3e-11 | −18.7 pp, 19/1, not a loss |
| 100 | 0.454 | 0.252 | −17.8 pp | 105/5 | 1.1e-18 | −25.0 pp, 20/0, not a loss |

At cap 100 `child` wins on every suite (p ≤ 5e-4 per suite; suite d −6.5 pp,
p = 0.001). At cap 60 the pooled gain holds, but its worst case is worse:
1.41 against 0.78 for `sep013`.

**Primary 2: recovery.** On the 10 noise-free suite-g data sets, no arm
reached test E ≤ 1e-4: 0/10 for `base`, `sep013`, `sep_fix`, `child`,
`child_frozen` and even `child_oracle`. The fixed-settings unit test agrees
(0/5 with the oracle rank and grouping; best E 0.043-0.17). Child search
makes children much better and models much more accurate, but it does not
produce exact laws at this budget.

**Secondary: what the gain comes from.**

* **Learning still adds nothing measurable.** `child` against
  `child_frozen` (the same machinery, untrained policy): median Δ 0.0 pp at
  both caps, 49/43 (p = 0.25) at cap 60 and 42/48 (p = 0.46) at cap 100; no
  suite reaches p < 0.05. Child credit, the entropy floor and the collapse
  guard did not make the trained policy better than an untrained one. As in
  0.13.0, the gain comes from what the actions do (now: best-of-K children,
  the cache, longer projected child fits, CP refinement), not from learning
  when or how to use them.
* **Most of the gain is child search, not the Stage 2-4 fixes.**
  `sep_fix` − `sep013`: −2.7 pp at cap 60 and −3.2 pp at cap 100 (pooled,
  p ≤ 1.3e-5). `child` − `sep_fix`: −7.8 pp and −11.5 pp (p ≤ 1.5e-5).
* **Children.** The median child loss on unit columns fell from 1.31
  (`sep013`) and 1.31 (`sep_fix`) to 0.45 (`child`) and 0.13 with the oracle
  grouping and rank. `child_oracle` beats `child` by 5.8 pp at cap 100
  (p = 1.8e-8), mostly on suites e and g: choosing the grouping and rank is
  still a real source of error.
* **Valid fraction.** Valid unique structures on the planted suites: 0.393
  (`sep013`), 0.461 (`sep_fix`), 0.479 (`child`). This is **below the
  prompt's gate of 0.5**; reported, not tuned. Among separated structures
  the valid fraction rose from 0.59 to 0.85, and the share of separated
  candidates rejected at export fell from 0.38 to 0.10. The remaining
  invalid structures are mostly unseparated ones that are invalid for every
  constant.
* **Head entropy.** The LOG and SEPARATE heads stay at about 0.27 nats in
  every arm, above the 0.15 floor, so the floor rarely acted. The budget
  head's entropy falls from 1.09 to 0.48 under child search because the
  minimum room masks splits, not because of collapse.
* **Time.** `child` takes 19.1 s per batch against 9.3 s for `sep013`
  (K + 1 child fits per child). Under compute matching it runs fewer
  batches for the same solver work.
* **Extrapolation** (15% beyond the box, cap 100): `child` has the lower
  median on six suites (b and c1 at p < 0.05, uncorrected) and a higher one
  on suite e (+34.6 pp, 8/11, p = 0.077).

**Wall-matched secondary** (`base`, `sep013`, `child`; `sep013` and `child`
get `base`'s fit time on each data set; three workers; `wall_analysis.json`).
Same endpoints, secondary only:

| Cap | `sep013` median E | `child` median E | Median Δ | Wins/losses | Wilcoxon p (Holm) | Suite d: `child` − `base` |
| --- | --- | --- | --- | --- | --- | --- |
| 60 | 0.439 | 0.336 | −7.4 pp | 74/36 | 9.0e-5 | −25.8 pp, 20/0 |
| 100 | 0.437 | 0.268 | −13.3 pp | 86/24 | 1.3e-12 | −25.9 pp, 20/0 |

With the same seconds, child search does about half as many batches
(16.9 s against 7.6 s per batch) and still wins, by less. At cap 60 it shows
no gain on suites b (+2.4 pp, 9/11) and g (+2.6 pp, 13/17); at cap 100 it
wins on every suite (g: −5.7 pp, 18/12, p = 0.017). Recovery: 0/10 again.
The hashed files still matched after this run.

**Example.** [examples/separable_child_search.py](../examples/separable_child_search.py)
runs 0.13.0 separation and child search on `ln y = 0.3 sin(u) v w + 0.2 exp(-u)`
with the same solver work: E = 0.361 against 0.034 (one BLAS thread; 0.126
against 0.0086 with several, the search being sensitive to floating-point
details). Neither reaches E ≤ 1e-4. The target was chosen after trying four;
child search was better on all four (0.48 vs 0.044, 0.34 vs 0.077, 1.00 vs
0.98) and recovered none exactly.

### Limitations (0.13.1)

* **No exact recovery.** Better children give much lower error, but no arm
  recovered a planted target in the benchmark, the unit test or the example.
  CP targets themselves can be slightly wrong: on exact rank-3 grids CP-ALS
  stalls near 2e-3, and `cp_refine` reaches machine precision only from a
  good basin.
* **The policy does not learn.** As in 0.13.0, an untrained policy with the
  same actions does as well. Child credit and the entropy options did not
  change that.
* **Cost.** Child search roughly doubles the time per batch (16.9-19.1 s
  against 7.6-9.3 s). It still wins under a wall-clock budget, by less, and
  not on suites b and g at cap 60.
* **Valid fraction** stays below one half on the planted suites (0.48),
  mostly structures that are invalid for every constant.
* **Worst cases.** At cap 60 the pooled worst case of `child` (1.41) is worse
  than that of `sep013` (0.78), and suite-e extrapolation is worse at the
  median.

## Large separations (0.13.2)

0.13.1 child search made separated models more accurate but recovered no
planted target. Diagnostics of that release showed why large separations
lost: they were rejected at the node cap after the policy had spent its token
budget (a token budget says little about exported size), their score was
judged after a short screen while many constants were still unfitted, their
later improvements in promotion and polish never reached the policy, and a
few numerical failures (an SVD that did not converge) could end a fit.
0.13.2 adds options for each of these, all off by default. With them off,
0.13.1 is reproduced token for token (checked against a fixture made by the
0.13.1 release, `tests/data/separation_0131_golden.json`), as are the
0.11/0.12/0.13.0 paths and saved models.

The policy is still the only source of structure: every new option either
masks choices that cannot fit the caller's `max_nodes`, changes how
constants are fitted, or changes the training signal. No template, prior,
formula family or threshold other than the caller's `max_nodes` is added.

### Stage 1: node-aware budgets (`node_budget`)

* **Cost model, measured, not hand-written** (`nsr_engine.node_cost`). For
  each grammar the cost of every token is measured once on the export
  itself (`to_sympy`, then `sympify`, then the preorder node count used by
  `node_cap`), both at the root and in every (parent, argument) context,
  because SymPy rewrites depend on context: `a - b` exports as
  `Add(a, Mul(-1, b))` (3 nodes for `-`), `log` as `log(Abs(a) + 1e-10)` (4),
  a constant under `-` folds into one number. The cost of a separation
  skeleton (`C0 + sum_r C_r prod_g child`) is measured the same way, in its
  parent's context. Subtrees without a variable count as one node, as export
  folds them.
* **Running projection and exact corrections.** The sampler keeps a running
  projection of exported nodes per row. Near a limit (when the room left is
  within a quarter of `max_nodes`) it replaces the projection by the exact
  count of the partial tree, exported with placeholder symbols for the open
  slots, at each child's end and every `max_nodes // 8` projected nodes.
* **Masks.** Tokens, the LOG and SEPARATE actions, the rank, grouping and
  budget heads, `min_child_room` and child-search clones all respect the
  node room as well as the token room. Every open slot reserves the
  cheapest leaf in its own context. Each child gets a node room and a token
  room (equal split, or the learned split of the budget head).
* **Config check in nodes.** With `node_budget`, a separation of `max_rank`
  over two groups with every child at its minimum room must fit
  `max_nodes` (in nodes) and `max_len` (in tokens), or the fit is refused
  with a `ValueError`.
* **Reports.** `discovery_stats_["nodes"]`: structures, projected against
  exported (equal, over, under, a histogram of differences), separated
  structures and how many of them hit `node_cap`. Per batch,
  `metrics["node_budget"]`: decisions, binds, masked steps, corrections and
  overruns.

The projection is not exact. On random policy samples (caps 40 and 60)
projected equals exported for about 60-90% of samples, depending on how
often exact corrections run, and about 4% of separated samples still exceed
the cap by 1-5 nodes. SymPy can make a partial tree's exact count grow
after its tokens are committed (flattened sums, combined like terms). Those
samples are still rejected at export, as before.

### Stage 2: credit for large structures

* **Delayed credit** (`delayed_credit_weight`, `delayed_credit_decay`, with
  `ProgressiveConfig.train_promote_every`). Every `train_promote_every`
  batches, a stage-2 promotion runs during training, on the same selection
  rule as the final polish. When a structure's training reward improves,
  the gain (capped at 5) is credited once to the trace that sampled it,
  with weight `decay ** age` (age in batches), through an exact replay of
  that trace. The improved reward also goes to the replay buffer. Reported
  in `discovery_stats_["delayed_credit"]` and per batch: promotions,
  structures promoted, improved, credited, total and largest gain.
* **Screen effort per constant** (`ProgressiveConfig.screen_per_constant`).
  The screen gets `screen_iterations + ceil(k * m)` iterations for `m` free
  constants, and the least-squares proposal grows in proportion. The extra
  work is charged as solver work.
* **Variable projection for every separation** (`vp_all`). For each
  separation the outer offset and scales get one minimax LP start: under a
  log root against `ln |y|`, otherwise against `y` with the objective's
  denominators. Affinity is checked numerically on the LP rows, so nested
  separations are projected where the composition is affine and skipped
  elsewhere. The start family is `separation_vp_all`.
* **Rank-aware baseline** (`rank_baseline`, `rank_baseline_decay`). The
  dense REINFORCE term compares a sample's tokens with the running mean of
  samples of the same (LOG, rank, groups) kind, and its rank, grouping and
  budget decisions with samples of the same LOG choice. A large separation
  is no longer penalized for being compared with small unseparated models.

### Stage 3: search health

* **Collapse guard** (`collapse_cooldown`, `collapse_per_head`,
  `collapse_give_up`). A restart is suppressed within `collapse_cooldown`
  batches of the last one. In per-head mode only the heads whose entropy is
  below `head_entropy_floor` are re-initialized (`rank`, `grouping`,
  `budget`, `log`, `separate`). After `collapse_give_up` restarts in a row
  that did not raise the new-structure rate, the guard stops. Every restart
  is reported with its cause, the heads, and the rate before and after
  (`discovery_stats_["head_restart_events"]`).
* **Cache offers** (`child_cache_offer_prob`, `child_cache_no_repeat`).
  Cached children are offered at a rate (drawn from a separate generator, so
  the policy's sampling stream is unchanged). A cached child is never forced
  where that prefix with that child was already selected, so the cache
  cannot rebuild an evaluated structure. Offers, wins and withheld
  duplicates are reported (`discovery_stats_["child_cache"]`).
* **LOG evidence** (`log_evidence`). The LOG logit gets a learned linear
  term, zero at initialization, of the best Stage-1 error in `ln y` and of
  the error in `y` at the same (grouping, rank). When a separation of the
  root `y` is chosen on sign-definite data, the y-space table is computed
  then, once per fit, and charged as separation work.
* **Domain feedback** into decoder masks was not added. The existing
  generation masks already run inside separation children (every emitted
  token goes through the abstract builder). A feedback loop from
  `domain_invalid` rejections would be a learned or hand-written rule on top
  of them; it is left out. `domain_invalid` counts are reported per arm in
  the benchmark.

### Stage 4: child quality

* **Selection** (`child_select`, `child_select_tolerance`,
  `child_round_digits`). Among the K candidates of a child search, the
  order is loss first, then optionally exported nodes and a rounding-robust
  loss (constants rounded to `child_round_digits` significant digits, outer
  scale refitted). Losses within the relative tolerance tie. The order, the
  keys and the winner are recorded in `provenance["sampled"]`.
* **Constant guard** (`child_constant_guard`): a candidate whose fitted
  constants exceed this multiple of the input range (or of its inverse) is
  not selected; binds are counted.
* **Deduplication** (`child_dedupe`): candidates that compute the same
  function on the support are counted once; the duplicates are neither
  selected nor cached. They are not resampled, as that would need another
  fork of the clone rows; the number of duplicates is reported.

### Stage 5: robustness and cost

* **Numerical failures** (always on; no effect when nothing fails). A
  `LinAlgError`, `FloatingPointError`, `ValueError`, overflow or non-finite
  result in Stage 1, CP-ALS, `cp_refine` or a re-solve fails that table cell
  or that separation (every rank term is marked failed and starts switched
  off), not the fit. Counted in `separation_counters["numeric_failures"]`
  by place.
* **Structured `cp_refine`** (`cp_refine_method="structured"`). A
  Levenberg-Marquardt step on the normal equations, with `J^T J` assembled
  block by block from per-cell products of the other modes (bincount),
  without a dense cells-by-parameters Jacobian. On a 19 x 24 x 23 grid it
  took 1.3-1.4 s against 22-24 s for the dense solver (100 evaluations).
  The error was the same at rank 3; at rank 4 it was worse in one test
  (0.10 against 0.047). Seconds and error reduction are reported
  (`cp_refine_seconds`, `cp_refine_gain`).

**Profile of one separated batch** (`examples/separable_fix2_profile.py`,
suite-h seed 1101, full 19 x 24 x 23 grid, `max_len=80`, `max_nodes=100`,
32 samples with the oracle rank and grouping; raw output in
`docs/separable_fix2_runs/profile.txt`):

| | 0.13.1 (`child131`) | 0.13.2 (`full`) |
| --- | --- | --- |
| batch seconds | 62 | 73 |
| `cp_refine` seconds | 19.4 | 2.2 |
| exact node corrections (SymPy) | none | 15 |
| screen (more iterations per constant) | 11 | 19 |
| separated rejected at the node cap | not measured | 0 of 3 |

`cp_refine` is no longer a cost. The batch is still slower because of the
exact node corrections and the larger screens.

### Configuration (0.13.2 fields, all off by default)

| Field | Default | Benchmark `full` | Meaning |
| --- | --- | --- | --- |
| `SeparationConfig.node_budget` | False | True | node-aware masks and rooms |
| `delayed_credit_weight` / `delayed_credit_decay` | 0.0 / 0.9 | 0.5 / 0.9 | delayed credit |
| `ProgressiveConfig.train_promote_every` | 0 | 4 | stage-2 promotion during training (batches) |
| `ProgressiveConfig.screen_per_constant` | 0.0 | 0.25 | extra screen iterations per constant |
| `vp_all` | False | True | minimax LP start for every separation |
| `rank_baseline` / `rank_baseline_decay` | False / 0.9 | True / 0.9 | baselines per (LOG, rank, groups) |
| `collapse_cooldown` | 0 | 10 | batches between restarts |
| `collapse_per_head` | False | True | restart only heads below the floor |
| `collapse_give_up` | 0 | 3 | stop after this many restarts without effect |
| `child_cache_offer_prob` | 1.0 | 0.5 | rate of cache offers |
| `child_cache_no_repeat` | False | True | never rebuild a selected prefix + child |
| `log_evidence` | False | True | Stage-1 ln y and y errors into the LOG logit |
| `child_select` / `child_select_tolerance` | ("loss",) / 0.0 | ("loss", "nodes") / 0.05 | child selection order |
| `child_round_digits` | 3 | 3 | digits for the "robust" key |
| `child_constant_guard` | 0.0 | 1000 | constant guard (multiple of input range) |
| `child_dedupe` | False | True | drop duplicate candidates |
| `cp_refine_method` | "dense" | "structured" | CP refinement solver |

Benchmark values were fixed before the registered run, not tuned against
it.

### Cost model (0.13.2)

All new work is charged in the same units as before and enters
`solver_work` and compute matching: in-training promotions (their fit
evaluations), the larger screens and least-squares proposals, the LP starts
of `vp_all` (residual evaluations on at most 1,500 rows), the y-space table
of `log_evidence` (ALS cells), and `cp_refine` (cells per residual,
cells times rank squared per normal-equation assembly). Exact node
corrections and the node cost tables are SymPy time, not solver work. They
show up in wall time only, which the wall-matched secondary run measures.

### Measured results (0.13.2)

The design is pre-registered in
[separable_fix2_preregistration.md](separable_fix2_preregistration.md), with
hashes in `separable_fix2_preregistration.sha256`; all 37 hashed files still
matched after the compute-matched, wall-matched and planted-recovery runs.
Only afterwards did `src/nsr_engine/__init__.py` change (the version string). Seeds 1201-1208 on suites a-e (48 data
sets), 1301-1306 on suite g (6) and 1401-1424 on suite h (24), seven arms,
compute-matched to `base`; four workers took 13.1 hours (12:27-01:35).
Raw output is in `docs/separable_fix2_runs/compute/`, the analysis in
`docs/separable_fix2_runs/summary_compute.json`. No run crashed; every arm
has a finite cap-100 error on every data set.

**Registered outcome: not a success.** Neither primary endpoint holds.

| Primary 1: `full` - `child131`, suites a, b, c1, c2, g, h (62 pairs) | cap 60 | cap 100 |
| --- | --- | --- |
| median E, `full` / `child131` | 0.318 / 0.333 | 0.262 / 0.229 |
| median paired d | -2.3 pp | +0.5 pp |
| wins / losses | 35 / 27 | 30 / 32 |
| Wilcoxon p (Holm) | 0.73 (1.0) | 0.76 (1.0) |
| suite d, `full` - `base` | -17.6 pp, p = 0.039 (no loss) | -17.6 pp, p = 0.008 (no loss) |

Primary 2: on the 8 noise-free suite-h data sets no arm recovered the target
(E <= 1e-4): 0/8 for `full`, `child131` and every other arm, `full_oracle`
included.

**Secondary results** (no claims; medians over data sets):

* **Learning.** `full` - `full_frozen`: -0.3 pp at both caps (31/26 and
  32/26, p = 0.33 and 0.36). The trained policy still ties the untrained
  one.
* **The ladder.** `nodes` - `child131` -0.6 / -0.4 pp (p = 0.42 / 0.39),
  `credit` - `nodes` +0.1 / +0.3 pp (p = 0.99 / 0.42), `full` - `credit`
  +0.8 / +1.2 pp (p = 0.34 / 0.43). No step is distinguishable from zero.
* **Reference.** `full_oracle` - `full`: -6.4 pp at both caps (p = 0.002 and
  2e-5): knowing the rank and grouping still helps; the heads do not find
  them.
* **Against `base`.** `full` - `base`: -35 pp at both caps (56/5 and 60/2),
  the same as `child131` - `base`.
* **Per suite** (cap 100, `full` - `child131`): a +2.0, b -6.9, c1 -0.3, c2
  -5.6, d +1.9, e +3.1, g +0.5, h +2.4 pp; none with p < 0.15.
* **Node cap.** Rejections at the node cap fell from 34.7% of unique
  structures (`child131`) to 10.9-11.6% with node budgets; separated
  structures rejected at the node cap: 0 in every node-budget arm. The valid
  fraction on planted suites rose from 0.47 to 0.64-0.66 (`base` 0.40).
* **Projection.** Projected equalled exported for only about 31% of
  structures (median per run), with a mean absolute difference of 6.3-9.2
  nodes: far from the limit the projection is not corrected and SymPy's
  rewrites make the export smaller than projected. The projection is
  conservative where it matters (no separated node-cap rejections).
* **Few batches.** Under compute matching the separation arms ran a median
  of 3-5 batches of 32 (`base` set the work: about 18,000 evaluations);
  `full` ran the fewest (median 3) because of the larger screens. Delayed
  credit's in-training promotion (every 4 batches) ran on 26 data sets for
  `credit` and 17 for `full`, improving 169 and 110 structures in total.
  No collapse-guard restart was triggered in any arm.
* **LOG and rank on suite h.** Every suite-h target is log-separable, yet
  LOG was chosen for about 5% of separations (`full`); rank 3 was sampled
  for 23% (`full_oracle`: 100%). Stage 1's best cell in the table was the
  planted (rank 3, three groups) on 1 of the 24 suite-h data sets (mostly
  rank 4 over two groups, 14 of 24).
* **Child quality.** In `full` the constant guard bound 630 candidates,
  selection by nodes changed the winner 400 times, 43 duplicates were
  dropped, and 52 cache offers were withheld as repeats (7 made).
* **Numerical failures** caught: 1 (`child131`) and 2 (`nodes`) in 78 data
  sets; 0 in the other arms. Before 0.13.2 each would have ended the fit.
* **Cost.** Seconds per batch: `base` 6.8, `child131` 21.4, `nodes` 28.6,
  `credit` 30.4, `full` 24.6. `cp_refine` time per fit: 32 s (`child131`)
  against 2.4 s (`full`).
* **Extrapolation** (cap 100, `full` - `child131`, median per suite): a -52,
  b -33, e -42, c1 +4, c2 +43, d +3, g +5, h +14 pp; mixed.

**Wall-matched secondary** (suite h seeds 1401, 1402, 1404, 1405 and suite
g seeds 1301, 1302; `child131` and `full` get `base`'s fit time; 3 workers,
29 minutes; `docs/separable_fix2_runs/wall/`, `summary_wall.json`):

| data set | `base` E (cap 100) | `child131` E | `full` E | batches `base` / `child131` / `full` |
| --- | --- | --- | --- | --- |
| g 1301 | 0.640 | 0.714 | 0.405 | 13 / 1 / 5 |
| g 1302 | 0.594 | 0.264 | 0.279 | 14 / 9 / 6 |
| h 1401 | 0.485 | 0.528 | 0.190 | 13 / 1 / 4 |
| h 1402 | 0.712 | 0.445 | 0.350 | 14 / 9 / 5 |
| h 1404 | 0.433 | 0.126 | 0.236 | 13 / 8 / 4 |
| h 1405 | 0.752 | 0.622 | 0.730 | 14 / 1 / 3 |

`full` - `child131`: 3 wins and 3 losses at both caps (median -0.3 pp at
cap 60, -4.0 pp at cap 100; p = 1.0 and 0.69): a tie on six data sets, no
recovery (0/2 noise-free). On two data sets `child131` overran its wall
budget badly (505 s and 844 s against 166 s and 205 s): its first batch,
with the dense `cp_refine` on a large grid, cannot be interrupted, and it
finished a single batch. `full` stayed within 0-25% of the budget.

**Example** (`examples/separable_node_budget.py 1 40`, suite-h seed 1, full
19 x 24 x 23 grid, no noise, planted 61 exported nodes, oracle rank and
grouping, 40 batches of 16, `max_nodes=100`; output in
`docs/separable_fix2_runs/example_node_budget.txt`):

| | 0.13.1 | 0.13.2 |
| --- | --- | --- |
| separated structures (unique) | 44 | 53 |
| valid | 7 | 37 |
| rejected at the node cap | 34 | 0 |
| best separated E (nodes) | 0.071 (100) | 0.088 (76) |
| seconds | 1,134 | 2,206 |

Node-aware budgets do what the prompt asked for here: 0.13.1 lost 34 of 44
separated structures to the node cap, 0.13.2 none. Neither run recovered
the target, and the best separated model of 0.13.2 is not more accurate. The
example does not show a recovery.

**Planted recovery test** (`tests/test_node_budget.py`, slow; settings
fixed before the run): suite-h targets on full 19 x 24 x 23 grids, no noise,
oracle rank and grouping, all 0.13.2 options of `full`, `max_nodes=100`, 60
batches of 16, seeds 1-5. Measured on 2026-12-22: **0/5 recovered** (E <=
1e-4); best E 0.088, 0.090, 0.069, 0.054 and 0.205, with 76, 76, 86, 64 and
79 nodes (`docs/separable_fix2_runs/planted_recovery.txt`, 99 minutes on 4
cores). The 0.13.1 test (12^3 grids, 120 nodes) measured 0/5 with best E
0.043-0.17. The test is marked as an expected failure with this rate; the
settings were not changed to make it pass.

### Limitations (0.13.2)

* **No recovery, and no gain over 0.13.1.** The registered comparison is a
  tie at both caps. Node budgets did what they were built for (no separated
  structure lost to the node cap; a third of all structures saved from it),
  but that did not lower the selected model's error.
* **The policy still does not learn.** The trained `full` ties
  `full_frozen`. Under compute matching the arms get only a few batches;
  whether the delayed-credit and baseline changes would matter with a
  longer search is not measured here.
* **The heads miss the structure.** The oracle helps by 6 pp; LOG is rarely
  chosen on log-separable data, and the Stage-1 table's best cell is rarely
  the planted one with the screening settings used.
* **The node projection is approximate** (about 4% of separated samples on
  the test fixture still exceed the cap by a few nodes; far from the cap the
  projection over-counts).
* **Cost.** The node-aware arms are slower per batch than `child131` (exact
  corrections in SymPy, larger screens).
* **Domain feedback** into the decoder masks was not implemented; duplicate
  child candidates are dropped, not resampled.


## Robustness and throughput (0.13.3)

0.13.3 is an engineering release: long separation runs should survive, and
run fast enough to search. It does not try to change what the search
prefers. All new options are off by default. With them off, and wherever a
new guard does not bind, 0.13.2 is reproduced token for token: sampled
tokens and log-probabilities, fitted models, and the exported text and node
counts of a 1,800-tree corpus, against a fixture made by the 0.13.2 release
(`tests/data/separation_0132_golden.json`, with the one exception below).

### Why

0.13.2 runs of the `full` arm on 19 x 24 x 23 grids died after hours. The
cause was a free constant of large magnitude reaching SymPy inside an `exp`
(or a power): mpmath evaluates it at full precision, which can allocate tens
of gigabytes inside one C call. The SIGALRM time budget cannot interrupt it.
The runs also slowed and grew in memory with the batch index.

### Stage 1: bounded export

* **Numeric pre-check** (`export_guard.fold_constants`): before SymPy builds
  anything, every constant-only subtree is evaluated in float64. A
  non-finite value is refused as `constant_subtree_nonfinite`; a value past
  2^1100 in magnitude as `serialization_range`. Inside the range SymPy
  still builds the constants as before, so exported text is unchanged. (The
  brief suggested inserting `Float(value, 17)` for folded subtrees; that
  changes the exported text of trees that 0.13.2 printed differently, so it
  was not done.)
* **SymPy number guard** (`export_guard.check_number`): every node that
  `Program.to_sympy` builds is checked; a SymPy number with a binary
  exponent above 1,100 or more than 256 bits of precision is refused
  (`serialization_range`). `discovery.check_literals` refuses over-long or
  out-of-range literals before `sympify`.
* **Fast node count** (`nsr_engine.fast_nodes`): counts the exported nodes
  of a token tree without SymPy, by emulating SymPy's automatic evaluation
  and the print-and-reparse step of the export (`Abs` of `exp`, powers of
  `Abs`, number distribution over sums, `exp` of sums, fraction combining in
  `as_numer_denom` and others). Where it meets a construct it does not
  model it returns None and the count falls back to SymPy. Results are kept
  in a bounded LRU cache (`node_cost._exported_nodes`, 100,000 entries).

  | Check | Result |
  |---|---|
  | Node-budget tests (with `NSR_FAST_NODES_CHECK=1`, every fast count compared to SymPy) | no mismatch |
  | 10,000 policy-sampled trees (benchmark grammar), fast against SymPy | no mismatch |
  | Partial trees with holes, development harness | no mismatch; 74-92% counted without SymPy |
  | Golden corpus, 1,800 trees | 1,398 counted fast (78%), 1 refused |
  | Time per tree on the corpus, fast / SymPy | median 0.09 / 1.2 ms, mean 0.24 / 12.6 ms |

  One rule (`repeated_base`) stays a fallback: removing it gave one
  disagreement in about 7,200 trees.
* **Stalled rows**: a sampler row whose partial node count timed out is not
  counted again in that batch (counted as `node_stalled_skips`). One
  development batch had a row time out 32 times, on a partial tree that grew
  to a 78,080-node SymPy expression (4.9 s each).
* **Refusals by reason** are counted per run
  (`discovery_stats_["export_refusals"]`) and per batch
  (`history[*]["export_refusals"]`, when non-zero): `serialization_range`,
  `constant_subtree_nonfinite`, `serialization_length`, `timeout` (and
  `emergency_timeout` in the operations budget mode).

SymPy calls in the search loop, and their bounds:

| Call | Where | Bound in 0.13.3 |
|---|---|---|
| `Program.to_sympy` | candidate export, node counts | numeric pre-check, number guard, time budget |
| `sympify` / reprint (`_settle`) | export, recipes | literal check before `sympify`; time budget |
| `nsimplify` of power-of-two scales | separation export | exact small rationals only (unchanged) |
| `eval_sympy_on` | export check against the in-search prediction | runs on an expression that passed the guards |
| recipe rebuild (`_ExprRecipe.build`) | front points, on access | the same text as the export |
| `simplify`, `str` (classic path) | 0.11 path | unchanged (`_time_budget`) |

### Stage 2: run options (`NeuralDiscoveryConfig.run`, `RunConfig`)

| Field | Default | Meaning |
|---|---|---|
| `checkpoint_path` | None | where to write the checkpoint (a readable JSON and a `.state` pickle) |
| `checkpoint_every` | 0 | every k batches (0: off) |
| `checkpoint_minutes` | 0.0 | or every so many minutes (0: off) |
| `resume_from` | None | a checkpoint to continue from |
| `max_memory_mb` | None | stop gracefully once memory in use exceeds this |
| `debug_export_log` | None | append every export and node count attempt, flushed and fsynced, before it runs |
| `budget_mode` | `"wall"` | `"operations"`: no wall-clock limits on exports and counts, only a 60 s emergency bound |

* Checkpoints are written to a temporary file, fsynced and renamed, so a
  crash leaves the last complete one. The state is streamed (no in-memory
  copy) and holds the search context, the policy, the optimizer, the RNG
  states (torch, numpy, Python) and the loop's locals. Writing one does not
  draw from any RNG, so a run with checkpoints gives the same tokens as one
  without (tested).
* `resume_from` gives the same tokens and the same front as an
  uninterrupted run (tested), and refuses a checkpoint written under a
  different configuration (by fingerprint). Elapsed time carries over.
* The memory stop is checked at the start of each batch and before each new
  candidate; the run ends with its current front and
  `stop_reason="memory"`.
* Every run reports `discovery_stats_["stop_reason"]` (`batches`,
  `wall_time`, `work`, `unique_budget`, `attempts` or `memory`),
  `peak_rss_mb` (`ru_maxrss`), and `peak_memory_mb` (the highest memory in
  use sampled once per batch). On macOS memory in use is the physical
  footprint: the resident size there also counts freed memory that malloc
  keeps for reuse (measured: 408 MB resident against 19 MB footprint after
  freeing a 400 MB array).
* The run section is omitted from `to_dict()` at its defaults, and the
  operational fields (paths, cadences, the memory limit, the debug log) are
  not part of the configuration fingerprint; `budget_mode` is, when not
  `"wall"`.

### Stage 3: profiling and throughput

Profiles of the `full` arm (suite h seed 1101, `exp, powC, log`, 19 x 24 x
23, 64% observed, batch 24, 35 free constants) gave, per batch:

| Stage | Seconds per batch |
|---|---|
| Sampling (with partial node counts) | 9-58 |
| Evaluation (constant fits) | 24-29 |
| Promotion | about 2.5 |
| In-training promotion (every few batches) | 11-20 |
| SymPy partial node counts | 4-9 |
| Exports | 3-6 |
| `cp_refine` | about 9 |

About 60 s per batch on an idle core: the 30 s target was not met. The
constant fits alone take 24-29 s per batch and are the search itself, so
they were not changed. What grew with the batch index was removed:

* **Delayed-credit traces** were kept as torch tensors, about 13,000 small
  tensors per batch; their per-object overhead grew resident memory by tens
  of MB per batch. They are now packed into one bytes object per trace
  (bit-exact; tested by the golden reproduction).
* **Front and candidate points** held SymPy expressions with their
  assumption caches. Points now keep the exported text and rebuild the
  expression on access (`_ExprRecipe`; the rebuilt expression is
  `srepr`-identical, checked on 108 exports); the returned front holds
  plain expressions.
* **Stalled rows** (above) removed the batches with tens of seconds of
  repeated partial-count timeouts (one development batch: 87 s to 58 s,
  timeouts 33 to 2).
* `SeparationConfig.cp_refine_every` (default 1, unchanged): refine new CP
  decompositions only every k batches, the brief's "every k batches"
  option for the part that could be thinned. A decomposition found in
  another batch is refined the first time a refining batch uses it.

The caches that remain grow by a few KB per new structure (`cp_cache`,
`child_cache`) or are bounded (`resolve_cache` at 4,096 entries, the
delayed-credit store at 1,024 traces, the node-count LRU at 100,000).

### Stage 4: tests (`tests/test_robustness.py`)

* Export of long chains of each operator in a child process: under 2 s and
  500 MB (on Linux under an `RLIMIT_AS` of 4 GB); a constant that would blow
  up is refused, not computed.
* Fast count against SymPy (node-budget tests, the corpus, 10,000 sampled
  trees), a fallback case, the LRU cache.
* Unchanged behaviour: the 0.13.2 golden fixture (needs the fixture's
  platform and `OMP_NUM_THREADS=1`).
* Checkpoints do not change tokens; resume equals an uninterrupted run;
  resume refuses another configuration; the memory stop; `stop_reason`;
  the operations budget; the debug log; refusals per run.
* `NSR_SOAK=1`: 600 batches with flat seconds per batch and bounded memory.

### Deviations from the brief

* Folded constants are not re-inserted as `Float(value, 17)` (exported
  text would change); the float64 fold is a check only.
* One tree of the 1,800-tree corpus is now refused (`serialization_range`;
  a constant subtree past 2^1100) where 0.13.2 exported it.
* The time budgets of the export and the node counts stay wall-clock by
  default, so results stay machine dependent as in 0.13.2;
  `budget_mode="operations"` replaces them with a 60 s emergency bound.
* The 30 s per batch target was not met (above).

### Measured results (0.13.3)

Pre-registered in `docs/separable_fix3_preregistration.md` (hashes in
`.sha256`), run 2026-12-23/24 on a 4-core macOS machine, 4 processes at a
time; outputs and the analysis in `docs/separable_fix3_runs/`.

**Survival: success.** Each run uses the `full` arm on a planted suite-h
target (19 x 24 x 23, 64% observed), cap 100, with a 9 h budget.

| Seed | Unary | Batches | s/batch | Peak RSS (MB) | Peak footprint (MB) | Stop | Best E | Nodes (planted) |
|---|---|---|---|---|---|---|---|---|
| 3301 | exp | 364 | 80 | 3,074 | 617 | wall_time | 0.153 | 67 (49) |
| 3302 | exp | 407 | 72 | 2,665 | 559 | wall_time | 0.449 | 52 (48) |
| 3303 | exp, powC | 153 | 191 | 2,107 | 534 | wall_time | 0.0137 | 86 (53) |
| 3304 | exp, powC | 192 | 152 | 3,144 | 626 | wall_time | 0.0069 | 71 (46) |
| 3305 | exp, powC, log | 195 | 150 | 2,628 | 569 | wall_time | 0.0356 | 85 (41) |
| 3306 | exp, powC, log | 192 | 152 | 3,147 | 618 | wall_time | 0.0085 | 98 (48) |

All six returned a front and none died. Peak RSS stayed under 4 GB, and the
memory stop (3,500 MB of footprint) never fired. Checkpoints were written 38
to 46 times per run, costing 290-550 s per run in total. Seed 3304 refused
297 exports: 252 `serialization_range`, 26 `constant_subtree_nonfinite`,
17 `timeout` and 2 `serialization_length`. In 0.13.2 those exports could
end in an out-of-memory error.

**Throughput: failure.**
* **Batches:** the median is 193.5 batches in 9 h, against a registered
  minimum of 1,000.
* **Trend, `exp` runs:** only these two runs reached 300 batches. Their
  trend ratios are 1.11 and 0.99 (median 1.05).
* **Trend, `powC` runs:** these four slowed during the run. Seed 3304 took
  97 s per batch over batches 0-49 and 214 s over batches 150-191.
* **The trend rule:** the frozen analysis script requires a ratio for all
  six runs, so it reports `trend_ok=False`. The preregistration text asks
  only for runs with at least 300 batches, and under that reading the two
  ratios pass. The throughput failure holds either way.
* **Where the time went:** the runner's `batches.jsonl` leaves out
  per-stage seconds, but every batch's `history[*].stage_seconds` is in
  each run's final `checkpoint.json`. Each batch still adds about 24 new
  structures, so the growth is in the cost per structure. Three stages
  account for it (first 30 against last 30 batches, seed 3303: 106 to
  232 s per batch):
  * `sample`, +46 s: the policy comes to separate nearly every
    structure. The separation rate rises from 0.12-0.17 to 0.60-0.89 in
    the four `powC` runs (0.16 to 0.23 and 0.53 with `exp` alone), and
    child searches per batch rise from 14-24 to 95-186. Each search gets
    cheaper (1.4 to 0.3-0.7 s, through the child cache), but not fast
    enough to offset the extra searches.
  * `evaluate`, +40 s: separated structures need one absolute-minimax LP
    fit per group. A profile of seed 3303 resumed at batch 152 shows about
    330 such fits per batch, against 18 at the start, and 8 times the
    solver steps. Evaluating a structure goes from 0.9-2.0 s to 2.9-4.0 s.
  * `train_promote`, +34 s on average: every fourth batch promotes
    `ceil(stage_fractions[1] * n)` of all n valid stage-1 structures in the
    cache. Its cost therefore grows linearly with the run: 40-90 s to
    160-217 s per promoting batch with `powC`, about 25-50 s per 1,000
    cached structures. This term grows in every arm.

  Node counts and exports explain little of it: in seed 3304, partial
  SymPy counts took 3.4 s per batch and exports 5.2 s per batch.

**No regression: within seed noise.** This re-ran the 0.13.2 compute-matched
benchmark on 78 data sets.

| Arm / cap | Identical E | Median d (pp) | Wilcoxon p |
|---|---|---|---|
| full / 60 | 68 | 0.0 | 0.24 |
| full / 100 | 68 | 0.0 | 0.28 |
| child131 / 60 | 77 | 0.0 | 0.32 |
| child131 / 100 | 77 | 0.0 | 0.32 |

The 0.13.2 primary contrast (`full` - `child131`) stays a tie. At cap 60
the median difference is -2.28 pp (p = 0.47), against 0.13.2's -2.28 pp
(p = 0.73). At cap 100 it is -0.49 pp (p = 0.94), against 0.13.2's
+0.47 pp (p = 0.76).

### Limitations (0.13.3)

* **Too slow to search long.** At 1.2-3 minutes per batch, a 9 h run gives
  150-400 batches. The constant fits are the floor. The `powC` grammars
  get slower as the run goes on, because the policy learns to separate
  almost every structure (more child searches and minimax fits), and
  because the stage-2 promotion during training scales with the size of
  the cache (see "Where the time went" above).
* **Memory still grows slowly**, through caches that are bounded or small
  per entry (about 6 MB per batch of footprint early in a run).
* **The fast count covers about 78%** of exported trees; the rest still go
  through SymPy under a wall-clock budget.

## Throughput, export-first fitting, size targets, refit (0.13.4)

0.13.3 survived 9-hour separation runs but completed only 216-280 of 2,500
requested batches, refused thousands of fitted formulas at export, and left
fronts below 60 nodes thin. 0.13.4 adds options for each of these, all off by
default. With them off, 0.13.3 is reproduced token for token (the 0.13.2 and
0.13.3 golden and reproduction tests pass unchanged), and the 0.11-0.13.2
paths, defaults and saved configurations are unchanged: every new section and
field is left out of `to_dict` and the fingerprint at its default.

### Stage 1: throughput (`NeuralDiscoveryConfig.throughput`)

**Timer table.** Every guided fit reports exclusive seconds per stage in
`discovery_stats_["timers"]["table"]` (and by full section path in
`["paths"]`), and every batch in `history[*]["timers"]`. Rows: `sampling`,
`cp_targets`, `child_search`, `child_search_lp`, `fit_starts`, `fit_lp`,
`fit_least_squares`, `fit_line_search`, `fit_jacobian`, `fit_other`,
`export_guard`, `node_count_fast`, `node_count_sympy`, `export`, `promote_other`,
`train_promote_other`, `policy_update`, `rewards`, `diagnostics`, `polish`,
`checkpoint`, `separability_analysis`, `setup`, `report`, and `other`, the
wall time outside every section (tested below 5% of wall). `history[*]
["cpu_seconds"]` is the process CPU time since the fit started.

`ThroughputConfig(enabled=True)` changes only how constants are fitted during
the search; every exported score is still the all-row error.

* `fit_rows` (1,500): search-time fits (screens, promotions during the
  search and training) evaluate residuals and Jacobians on a fixed subset of
  the training rows, always including the rows of the smallest and largest
  target. The final promotions (polish) and every export use all rows. In
  0.13.3, `const_fit_rows` (`active_rows`) only seeded the LP's constraint
  set: the loss, the Jacobian and the constraint-generation check used every
  row on every path (screens, promotions, the child search, the polish). So
  the brief's "confirm active_rows on every path" did not hold. This option is
  the fix.
* `halving` / `halving_keep` (0.5 / 0.5): successive halving over each group
  of fits (a batch's screens, each promotion round). Every fit runs half its
  iterations, the better half by loss (ties by order) runs the rest, and the
  others stop. This is a rank rule over the batch, not an error threshold.
* A cache of parameter-free subtrees per fitting problem: the values of
  feature-only subtrees (`exp(x2)`, `x0*x1`, ...) are computed once per fit
  instead of at every residual and Jacobian evaluation. It is bit-identical
  (tested), and it is the per-structure "compiled residual" in this
  interpreter. A cache across fits was not kept: at about 7,000 rows it would
  hold several hundred MB over a run.
* `lp_presolve` (`True`): `False` turns HiGHS presolve off on the step LPs,
  about 15-20% faster on these small LPs. The optimum is the same; at a
  degenerate vertex the step can differ, so this is not bit-exact.
* The LP setup was already vectorized (one `column_stack` per LP). About 70%
  of LP time is the HiGHS solve itself and about 20% `linprog`'s own input
  handling, which was left alone.
* CP decompositions were already cached per (target tensor, grouping, rank)
  for the whole run (0.13.0). The hit rate is now reported in
  `history[*]["child_search"]["cp_cache_hit_rate"]`.
* `RunConfig.workers` (1): fits of a batch's new structures and promotion
  rounds run in a pool of worker processes. Starts are seeded from each
  structure's tokens, so a fit depends only on its structure and the data, and
  results are merged in submission order. `workers=1` and `workers=2` give the
  same front and tokens (tested). Needs `throughput.enabled`. It is left out of
  the fingerprint like the other operational run fields.
* Checkpoints: the time of each checkpoint is reported in
  `discovery_stats_["checkpoints"]` and in the `checkpoint` row.

### Stage 2: do not fit unexportable formulas (`NeuralDiscoveryConfig.exportable`)

* `range_checks`: the export guard's float64 check of every constant-only
  subtree (`export_guard.exportable_constants`, which folds the same values
  as export) runs on every start before fitting, on every line-search trial
  and least-squares proposal, and after each fitting round. A refused trial
  counts as invalid, so the accepted constants stay inside the guard's range.
  A structure with no start in range is refused before any fit call, with the
  reason export would give (`serialization_range`,
  `constant_subtree_nonfinite`).
* `max_invalid_starts` (3): after this many invalid starts of one start
  family (`default`, `scaled`, `safe`, `shrink`, ...), the remaining starts
  of that family are skipped for this structure.
* Reported in `discovery_stats_["refused"]`: refusals by reason and stage
  (`prefit`, `export`, `promotion`), seconds and counts on refused
  candidates, invalid starts per unique structure, and the check counters
  (`range_starts`, `range_trials`, `range_proposals`, `skipped_starts`).

Deviations from the brief:

* **No sampling mask was added.** In free-constant mode every constant-only
  subtree contains a `C`, whose value is unknown at sampling time, so no token
  choice makes an overflow *certain*. Parameter-free constant subtrees were
  already masked by the domain section's generation masks. A mask could only
  encode a threshold on the start values, which the brief excludes.
* **Box projection is a feasibility test of the line search**, not a fixed
  box. The guard's range is a property of whole subtrees (for example
  `exp(exp(C))` overflows from about `C = 6.56`), not of single constants, so
  no box on the constants matches it. Rejecting trials outside the range
  keeps every accepted step inside it (tested with a tighter stand-in range).
* The invalid-start cut counts starts per start family, because the safe
  starts come last and must still be tried.

### Stage 3: reproducible runs (`RunConfig.budget_mode="work"`)

`"work"` removes the wall clock from every decision inside a batch:

| Budget | `"wall"` (default) | `"work"` |
|---|---|---|
| Fit deadlines (`progressive.max_wall_seconds`) in screens, promotions and the polish | wall clock | none; the solver-evaluation budget (`max_solver_evaluations`) and iteration counts decide |
| The polish reserve | share of the wall budget | share of the work budget |
| Export (SymPy, 2 s) and exported node counts (2 s) | `SIGALRM` budgets | operation-bounded; a 60 s emergency bound only, counted as `emergency_timeout` |
| Child search | iteration and sample counts (unchanged) | same |
| HiGHS `time_limit` (60 s) | far backstop beside an iteration cap | same (an emergency bound) |
| `progressive.max_wall_seconds` | ends the search | checked between batches only: `stop_reason="wall_safety"` |

Checkpoint timing (`checkpoint_minutes`) and the memory stop do not change
the search. The same seed under `"work"` gives the same front and tokens
with and without CPU contention (tested with one busy process per core).

### Stage 4: size targets (`SeparationConfig.size_targets`)

`size_targets=(0.4, 0.6, 0.8, 1.0)` (default `()`: off; needs `node_budget`):

* Every sampled row draws a level from the fractions, from its own random
  stream (seeded by the run seed and batch), so the policy's generator is
  unchanged. Its node cap is `round(f * max_nodes)`. The node masks use it in
  place of `max_nodes`.
* The policy sees `f` at every decision: `tanh(W f)` is added to the state
  of every token and head step (a `Linear(1, hidden)` created after all other
  parameters, so their initialization is unchanged).
* Credit per level: the elite threshold, the dense all-valid baseline and the
  0.13.2 rank baselines are taken within each level.
* Children: the minimum child room stays a share of the caller's
  `max_nodes`, so a split that does not fit a small budget is refused by the
  existing SEPARATE mask rather than producing 1-3 token children.
* Reported in `discovery_stats_["front_by_size"]` for every guided fit: for
  each level (or 0.4/0.6/0.8/1.0 when the option is off), the front points
  within the budget and the best fitting-row error. With the option on, also
  the structures first sampled at each level, how many were valid, and their
  mean size.

### Stage 4b: returned formulas (`NeuralDiscoveryConfig.front`)

Both checks run after the polish, on the training rows only. The search's
tokens and rewards are the same with them on or off (tested).

* `edge_check`: for every input and each end of its range, the outermost
  whole levels holding at least `edge_fraction` (5%) of the rows are held out
  (two levels of a 23-level grid input). The point's constants are refitted
  from their search values on the other rows (`edge_iterations` steps), and
  the held-out rows are scored with the search objective. The point's edge
  score is the largest held-out error (`provenance["edge"]`). With
  `edge_tiebreak`, `ParetoFront.best(max_nodes)` returns, among the points
  within a relative `edge_tolerance` (2%) of the best error under the cap,
  the one with the lowest edge score. Nothing else is reordered, and the
  score never enters the reward.
* `round_digits`: every printed constant of a point is rounded to that many
  significant digits. A second candidate is the constants rounded, the
  constants the formula is affine in re-solved exactly (the minimax LP of the
  safe starts), `round_iterations` refit steps, and a second rounding. The
  better candidate replaces the point if its error is within a relative
  `round_tolerance` (2%) of the unrounded error. Otherwise the point is kept
  unrounded and flagged (`provenance["rounding"]`: digits, errors before and
  after, method, flag). The returned expression reproduces the reported
  error (tested).
* `discovery_stats_["front_checks"]` summarizes both, with their solver work
  counted apart from the search's. Saved fronts carry both in the
  `provenance` column.

### Stage 5: refitting a front point (`refit_point`)

Every front point of a guided fit carries the record of its search in
`provenance["search"]`: the full `NeuralDiscoveryConfig.to_dict()`, its
fingerprint, the data fingerprint, the column names, and the engine settings
that fitting and export read. Saved fronts keep it in the `provenance`
column.

```python
from nsr_engine import refit_point

front = model.fit(X_train, y_train)
point = front.best(100)
refit = refit_point(point, X_train, y_train, iterations=100)   # the search's config
info = refit.provenance["refit"]   # status, iterations, loss before/after, config fingerprint
```

`refit_point` continues from the point's constants with its own feature and
target scales, and exports exactly as the search did. Pass `config=` only to
change the settings on purpose: refitting with a different config can fail
where the search succeeded. For example, `stable_export=False` where the
search used `True` gives `unstable_serialization` on points that exported
fine. A refit whose export fails returns the original point unchanged, with
`provenance["refit"]["status"] == "export_failed"` and the reason; nothing is
raised. `NSREngine.refit_point` is the same function.

### Stage 6: tests (`tests/test_throughput.py`)

The timer table adds up to the wall time with `other` under 5%; nested
sections are charged exclusively. Overflowing constant subtrees are refused
before any iteration, LP, Jacobian or least-squares call, and exportable
structures fit exactly as without the checks. Line-search trials never leave
the range, and the invalid-start cut works per family. The subtree cache is
bit-identical. Work mode gives identical fronts under CPU contention and with
1 or 2 workers; the wall limit is a safety stop between batches. Size targets
give front points at every level, and with them off the policy has no size
input. Refits with the stored config never fail on points that exported, a
failing refit returns the original point flagged, and saved fronts keep the
record. The edge check leaves the search unchanged and only reorders ties;
edge masks hold out whole outer levels; rounded constants reproduce the
reported error within the tolerance. The planted rank-3 recovery at
19 x 24 x 23 and 100 nodes runs with `NSR_PLANTED_RECOVERY=1`, as in 0.13.2.

### Profile before and after (development seed 1101, 50 batches)

The brief's configuration: the 0.13.3 `full` arm, suite h seed 1101
(`exp, powC, log`, 19 x 24 x 23, 64% observed, batch 24, 35 free constants,
`max_nodes=100`), 50 batches. Before is 0.13.3 with the timers. After is
Stages 1-2 (`throughput.enabled`, `lp_presolve=False`, `exportable.enabled`,
`budget_mode="work"`), measured before the subtree cache was added. The
shares are of the timed seconds. The machine was shared (load 20-70), so the
CPU seconds are the comparable measure. Pilot data, not registered:
`docs/separable_fix4_runs/pilot_profiles/`.

| Row | Before (0.13.3) | After (Stages 1-2) |
|---|---|---|
| CPU seconds per batch (mean of 50) | 109.6 | 47.1 |
| ... batches 1-10 / 41-50 | 68.7 / 129.6 | 36.2 / 58.6 |
| Projected batches in 9 h on one core | about 300 | about 690 |
| `fit_least_squares` | 19.1% | 5.7% |
| `fit_lp` | 16.3% | 13.5% |
| `fit_line_search` (residuals) | 14.2% | 2.2% |
| `sampling` | 10.6% | 22.1% |
| `fit_jacobian` | 8.7% | 1.4% |
| `child_search_lp` | 7.3% | 12.3% |
| `node_count_sympy` | 6.2% | 13.8% |
| `export` | 4.6% | 10.6% |
| `cp_targets` | 4.6% | 8.7% |
| `fit_starts` | 4.2% | 1.8% |
| Attempts / unique / valid unique | 1,200 / 1,154 / 883 | 1,200 / 1,156 / 884 |

Constant fitting went from 63% of the time to 25%. What remains is the
structure search around it: sampling with its SymPy partial node counts,
child-search LPs, exports and CP targets. Stages 1-2 do not touch these, and
together they now take about 70%. Cost per batch still grows with the batch
index.

### Measured results (0.13.4)

Pre-registered in `docs/separable_fix4_preregistration.md` (version 2;
hashes in `separable_fix4_preregistration.sha256`; version 1 was withdrawn
when the brief changed, and its six runs are kept unread in
`separable_fix4_runs_v1_withdrawn/`). The registration declares the
deviations from the brief:

* every arm runs 30 batches of 24 under `budget_mode="work"`;
* throughput is projected from CPU seconds per batch (`9 h / mean`), not
  measured over 9 hours, because the shared 4-core machine had neither the
  540 core-hours nor a meaningful wall clock;
* the data are 10 new suite-h seeds (4401-4410; 19 x 24 x 23, 64% observed,
  planted within 60 nodes for even seeds and 100 for odd) and 3 suite-d
  controls.

There were 79 runs, none failed, and every run's peak resident memory was
under 1 GB (largest 974 MB). Results: `docs/separable_fix4_runs/`, analysis
`analysis.json` (`examples/separable_fix4_analysis.py`).

**Primary 1, throughput: met as registered, with a caveat.** Median projected
batches in 9 h (median CPU seconds per batch):

| Arm | Projected batches | CPU s / batch |
|---|---|---|
| `full133` (0.13.3) | 1,864 | 17.5 |
| `s1` (Stage 1) | 2,334 | 13.9 |
| `s12` (Stages 1-2) | 2,321 | 14.0 |
| `s124` (+ size targets) | 3,155 | 10.3 |

All the Stage 1-2 arms exceed 1,000, but so does the 0.13.3 baseline. With
the benchmark grammar (`exp log sin cos sqrt square`, no `powC`) and only 30
batches, a batch is much cheaper than in the brief's 9-hour runs, and the
mean misses the later, costlier batches. On the brief's own configuration
the 50-batch profile above projects about 690 batches (from about 300), so
**the brief's target of 1,000 batches in 9 hours on that configuration is
not met.** Stages 1-2 make a batch 1.25x (benchmark) to 2.3x (brief
configuration) cheaper.

**Primary 2, test error: Stages 1-2 no loss; Stage 4 failed.** Median test
max relative error of the validation-selected point (10 seeds):

| Arm | Cap 60 | Cap 100 |
|---|---|---|
| `full133` | 20.9% | 16.5% |
| `s1` | 20.2% | 15.6% |
| `s12` | 23.9% | 19.2% |
| `s124` | 36.2% | 36.2% |
| `s124_frozen` | 33.8% | 27.1% |
| `s124_oracle` | 43.7% | 43.7% |
| `s124_edge` (4b) | 36.2% | 36.2% |

Paired Wilcoxon tests, Holm-corrected over six:

| Contrast | Wins / losses | Median d (pp) | p | Holm p |
|---|---|---|---|---|
| `s124` - `s12`, cap 60 | 2 / 8 | +7.37 | 0.084 | 0.42 |
| `s124` - `s12`, cap 100 | 1 / 9 | +11.32 | 0.0039 | **0.023** |
| `s1` - `full133`, cap 60 | 4 / 6 | +1.29 | 0.77 | 1.0 |
| `s1` - `full133`, cap 100 | 5 / 5 | -1.07 | 0.63 | 1.0 |
| `s12` - `full133`, cap 60 | 4 / 6 | +1.71 | 0.77 | 1.0 |
| `s12` - `full133`, cap 100 | 3 / 7 | +1.83 | 0.49 | 1.0 |

* Stages 1-2: no significant loss at either cap (criterion met). The
  differences are seed noise; the fronts differ because the fits do.
* **Stage 4: not met, and worse.** At equal batches, size targets lose
  significantly at cap 100 (+11.3 pp) and do not gain at cap 60.

**Primary 3, recovery: 0/10 in every arm**, including the true-grouping arm.

**Success criteria:**

| Criterion | Result |
|---|---|
| Stages 1-2: ≥ 1,000 projected batches and no loss | Met on the registered benchmark; the brief's configuration projects about 690 |
| Stage 4: gain at 60 without a loss at 100 | Not met: a significant loss at cap 100 |
| Controls: no regression | Not met: against `full133`, `s12` loses 2 of 3 control sets at cap 100 (wins all 3 at cap 60); `s124` loses 2/3 at cap 60 and 3/3 at cap 100 |

**Secondary.**

* Stage 2, as registered: `serialization_range` refusals fell by a median
  of 40% (`s1` to `s12`), not the targeted 90%. Time on refused candidates
  was at most 0.7% of wall time in every `s12` run (target < 5%: met).
  Invalid starts per unique structure fell from 3.9 (`full133`) to 2.2
  (`s12`). The cap-100 selection was the same in `s1` and `s12` in 1 of 10
  seeds. Exploratory: by stage, refusals after fitting (export and
  promotion) were already rare, 21 in all ten `s1` runs and 28 in all ten
  `s12` runs. Almost all counted refusals come from SymPy node counts
  during sampling, before any fit, which Stage 2 does not address. The
  remaining after-fit refusals are probably SymPy's exact-number checks
  (`check_number`), which the float64 pre-check cannot see (not verified).
* Size levels (`s124`): about 175 structures were sampled per level, and
  the median front had 5.5-6 points within each level. The best
  fitting-row error within 0.6 x `max_nodes` was 34.8% (`s124`) against
  21.0% (`s12`). Exploratory: the mean sampled size rose with the budget
  in only some seeds (29.8 / 46.6 / 52.5 / 60.2 nodes for seed 4402) and
  not at all in others (25 / 30 / 25 / 25 for seed 4401). In 30 batches the
  policy did not learn to use larger budgets, and only a quarter of the
  samples had the full budget, so the arm had fewer large structures than
  `s12`. The size-conditioned arms show no benefit within this budget.
* Trained vs frozen (`s124` - `s124_frozen`): 5 / 5 at both caps (p 0.77,
  0.63). True grouping (`s124_oracle` - `s124`): 5 / 5 at both caps (p 0.56).
* Arm 4b: the edge score of `ParetoFront.best(100)` ranged from 0.18 to
  0.79. The tie-break did not change the chosen point in any seed.
* Rounded constants (median test error, cap 100, 3 / 4 significant digits;
  unrounded in parentheses): `full133` 16.9% / 16.6% (16.5%), `s12` 23.5%
  / 20.1% (19.2%), `s124` 42.6% / 36.6% (36.2%).
* CP cache hit rate: median 66-68% in every arm. Untimed wall time: 0.0%.

### Limitations (0.13.4)

* **Still too slow on the brief's configuration.** About 690 projected
  batches in 9 hours, not 1,000. The remaining cost is structure search:
  SymPy partial node counts in sampling, exports and child-search LPs. A
  wider fast node count and cheaper child searches are the next levers.
* **Size targets did not help** at 30 batches and hurt at cap 100. They
  may need far more batches, or a schedule that keeps most samples at the
  full budget. Neither was tested here.
* **Most export refusals happen before fitting** (node counts during
  sampling), so Stage 2's pre-fit checks remove little of them.
* **The benchmark is short.** 30 batches cannot show the learning effects
  a 9-hour run would, and the trained and frozen policies tie.

## Restart on collapse, throughput, front credit, edge-aware choice (0.13.5)

A downstream study ran 0.13.4 on four real 3-input targets (2,645-14,303
fitting rows, `exp, powC[, log]`, 8.5 h wall safety stops). Its selected
formulas beat the published reference models on held-out error, but: one
search collapsed (new-structure rate below 0.02 from about batch 240) and
spent 2,260 of its 2,500 batches re-sampling cached structures; throughput
was 15-30% of the requested budget; the polish after the wall stop was
unbounded (24-55 min); small formulas were not competitive on two targets;
the selected formulas extrapolated badly at one edge; and three-digit
constants raised the held-out error. 0.13.5 adds an option for each of
these. All are off by default; with them off, 0.13.4 is reproduced token for
token (the 0.11-0.13.4 golden and reproduction tests pass unchanged), and
every new field is left out of `to_dict` and the fingerprint at its default.

### Stage 1: restart on collapse (`RunConfig.restart_on_collapse`)

`restart_on_collapse=True` (with `collapse_window=50`, `collapse_rate=0.02`,
`max_collapse_restarts=3`) watches the new-structure rate of every batch
since the start or the last restart. When the mean of the last
`collapse_window` of them is below `collapse_rate`, and the separation
collapse guard (if on) has no head reset whose effect is still being
measured, the search restarts:

* a fresh policy and generator, seeded from `random_state` and the restart
  count (`np.random.SeedSequence([random_state, 9311, k])`), and a fresh
  optimizer, replay buffer, adaptive entropy weight and delayed-credit store;
  the guard's streak and its child and rank credit baselines are reset;
* the novelty bonus counts only samples since the restart; the
  new-structure rate (which drives the trigger) still counts against
  everything ever seen;
* the archive, the front, the fitted-structure cache and the CP cache are
  kept, and the search continues on the remaining batches, work and wall
  budget. The front at the end is the archive of all restarts.

`discovery_stats_["collapse_restarts"]` lists each restart: batch, wall and
CPU seconds, work, attempts and unique structures at the trigger, the seed,
the rate before and the mean rate over the next `collapse_window` batches.
Only the run's own rates decide the trigger, so under `budget_mode="work"` it
is the same on any machine (tested). Cached structures re-sampled after a
restart count as attempts; they are not fitted, exported or node-counted
again (the cache lookup comes first, as before).

**Why there is no stop on a flat best score.** In the study, several runs
improved after long plateaus: D (`exp, powC`) was flat for about 3.5 h and
then went from 18.4% to 13.8%; D (`exp, powC, log`) was flat for about 6 h
and then went from 23.1% to 16.0%; A (`exp, powC, log`) was flat for about
3 h and then went from 4.77% to 3.39%. A patience rule short enough to save
time would have cut off the best formulas. The signal acted on is collapse
(no new structures), not stagnation. No patience option was added.

### Stage 2: throughput (`ThroughputConfig`, all off by default)

* `node_oracle`: the fast node count (`fast_nodes`) used to send a tree to
  SymPy whenever a sum had as many negative as positive terms, because SymPy
  then decides `could_extract_minus_sign` by its canonical order. The oracle
  builds only that sum in SymPy (from its tuple form, which is the evaluated
  expression) and asks it; results are cached. The counts are SymPy's: on the
  fixture corpus (487 trees, 325 partial, from the brief's configuration) no
  count differs and the fallback rate falls from 0.61 to 0.51; in an 8-batch
  A/B (seed 1101) whole-tree SymPy counts fell from 741 to 616 and SymPy
  partial-count time by 16%.
* `SYMPY_CACHE_SIZE`: SymPy's own cache (1,000 entries by default) is read
  at import, so it is an environment variable, not a config field. At
  20,000 the corpus counts took 21 s instead of 31 s with identical results.
  Recommended for long runs: `SYMPY_CACHE_SIZE=20000 python ...`.
* `export_cache` (`export_cache_size=20000`): export results by structure and
  exact constants, so unchanged constants are never exported again (tested:
  no `(structure, constants)` pair is exported twice, and cached results equal
  fresh ones). In development it hit once in 665 exports: the search does
  not re-export unchanged constants, so the 40% export share of the collapsed
  run came from promotions with changed constants, not from repeats.
* `child_halving`: successive halving over the candidates of one child
  search (`halving`/`halving_keep`). In an 8-batch A/B it did not reduce the
  child LP count (7,491 against 7,364 in 8 batches; the second phase restarts
  the SLP) and it changed which children win toward trees that cost 1.6 to 4
  times the SymPy node-count and export time (46.2 against 24.3 CPU seconds
  per batch in a 20-batch profile). Not recommended; it was taken out of the
  benchmarked bundle before the registered runs (pre-registration version 2).
* `child_warm_rows`: each child-search LP starts its constraint set from the
  rows with the largest linearized errors at the previous step and grows by
  constraint generation (the same all-row optimum). No gain: 34 against
  32 ms per child fit, more LPs per fit. Not recommended.
* Reported: `discovery_stats_["child_lp"]` (child fits, LP calls and seconds),
  `discovery_stats_["export_cache"]`, and the fast-count fallbacks
  (`node_cost.FAST_STATS`).

**Where the time goes** (development profile, seed 1101, the brief's
configuration, 20 batches, 0.13.4 `s12`): SymPy partial node counts in
sampling 22%, exports 16%, the constant-fit LPs 13%, the polish 13%,
least-squares proposals 7%, child-search LPs 6%. About 80% of export time is
SymPy's own construction (assumption queries in `Abs.eval` dominate), which
cannot be shortened without changing the exported text. The fast node count
still falls back to SymPy on 44-55% of the trees it sees in this
configuration, mostly `abs_inner_sign` (SymPy's `signsimp` inside `Abs`
rewrites inner sums into unevaluated forms that the model does not follow),
`re_product`/`re_form` (`Abs` of complex products) and `power_of_product`.

**Invalid starts** (the brief's 5-8 per unique structure against 2.2 in the
0.13.4 benchmark). In development with `exp, powC, log` (4 batches, every
start counted, before the per-family cut), 31-34% of the all-ones and
screen starts, 38% of the scaled starts, 29% of the shrunk starts and 24% of
the safe starts were not finite; with the benchmark grammar the rates are
about two thirds of that. Almost all are overflow in deep trees of the
untrained policy (nested `exp`/`powC`), not refusals. About a fifth to two
fifths come from structures that are not finite at any start; since the cut
is per start family, such a structure spends up to three starts in every
family. The "safe" starts are finite only for their own parameterized
subtrees: additive constants at 0 can make a constants-only denominator
zero. The causes are structural; no fix that changes the count without
changing the starts was found, and the counter was left as it is.

### Stage 3: bounded polish (`RunConfig.bounded_polish`)

Under `budget_mode="work"` with `progressive.max_wall_seconds` and no
`max_solver_evaluations`, `bounded_polish=True` stops sampling at
`(1 - polish_reserve)` of the wall limit, and the polish's fits and
promotion rounds stop at the wall limit (the polish is the only part that
then reads the clock, so the sampled tokens are still a prefix of the same
run without a limit). With `max_solver_evaluations` the existing work-share
reserve applies. `discovery_stats_["polish"]` records `seconds` and `work`
in both cases, and with the option also `bounded`, `wall_limit`, `ended_at`
and `budget_stops`. Tested: a run with a 12 s limit and a 30% reserve ends
within the limit plus one batch.

### Stage 4: front credit (`SeparationConfig.front_credit_weight`)

With weight `w > 0`, a new structure's training reward gains `w * g`, where
`g = max(0, log((b + eps) / (e + eps)))` is its improvement of the archive's
best error `b` at its own node count or below (the smallest archived
point's error when none is that small), `e` its error and `eps` the
`reward_epsilon`. The archive is taken before the batch; a structure that is
already archived, or repeated within the batch, earns nothing. Sampling is
unchanged (tested: the first batch's tokens are the same with and without
it) and the option combines with `size_targets`. It encodes no threshold
and no size other than `max_nodes`. Every guided fit now also reports
`front_by_size["deciles"]` (front points and best error within each tenth
of `max_nodes`) and `front_by_size["best_at"]` (best error within 0.5 and
0.6 x `max_nodes`), and per batch `front_gain_mean` and `front_gain_hits`
when the option is on.

### Stage 5: edge-aware choice among near-equal formulas

`ParetoFront.best(max_nodes, criterion=None, edge_tolerance=None)`:

| criterion | returns, among the points within `max_nodes` |
|---|---|
| `None` (default) | 0.13.4: the lowest error, or with a stored `edge_tiebreak` the lowest edge score within its tolerance (`edge_tolerance` overrides that tolerance) |
| `"error"` | the lowest error (ties: fewer nodes), ignoring edges |
| `"edge"` | the lowest edge score among points that have one (ties: lower error, then fewer nodes); the lowest error if none has one |
| `"error_then_edge"` | among the points with error at most `best * (1 + edge_tolerance)` (default: the stored tolerance, else 0.02), the lowest edge score (same ties) |

A NaN edge score counts as infinite; the result depends only on the points.
`FrontConfig.edge_levels=k` holds out the `k` outermost distinct levels of
each input at each end instead of the `edge_fraction` rule (inputs with
fewer than `2k + 1` levels are skipped). `front_checks["edge"]["table"]`
lists, for every front point by size, its error, the best error at or below
its size and its edge score, so a caller can apply a documented rule, for
example: *the point with the lowest edge score among those within 5% of the
best error under the cap*, which is `front.best(cap,
criterion="error_then_edge", edge_tolerance=0.05)`. The edge score stays out
of the training reward; no training penalty was added (`front.edge_weight`
is not implemented, so it is not a benchmark arm).

### Stage 6: rounding

`FrontConfig.round_method="sequential"` adds a third rounding candidate to
the two of 0.13.4: the constants are rounded one at a time, largest
magnitude first, and after each every constant not yet rounded is refitted
(`round_iterations` steps, the search's solver with the rounded constants
held). As before, the best candidate replaces the point only if its error is
within `round_tolerance` of the unrounded error, and the returned expression
reproduces the reported error (tested). Whether the benchmark runs it is
decided by the registered rule below.

### Stage 7: tests (`tests/test_fix5.py`)

A run forced to collapse (two operators, an entropy penalty, a high learning
rate) restarts, keeps every structure found before the restart in the front
(the final front is at least as good at every size as the run stopped at the
restart), and uses the whole batch budget; a trigger that never fires leaves
the tokens unchanged; two work-mode runs give the same tokens and restart
seeds. On the fixture corpus the fast counts with the oracle match SymPy on
every tree and fall back on fewer than 55% of them (0.51; 0.61 without). The
export cache never exports a (structure, constants) pair twice and changes
no result. A bounded polish ends within the wall limit plus one batch. Front
gains are the documented log improvements, and front credit changes only
the reward. `ParetoFront.best` criteria, ties and NaN handling are tested,
as are edge levels and sequential rounding. The planted 3-product recovery
at 19 x 24 x 23 and 100 nodes runs with `NSR_PLANTED_RECOVERY=1`, as before.

### Stage 8: the registered benchmark

Pre-registered in
[separable_fix5_preregistration.md](separable_fix5_preregistration.md)
(version 2; hashes in `separable_fix5_preregistration.sha256`), run with
`examples/separable_fix5_queue.py`, analysed with
`examples/separable_fix5_analysis.py`; results and logs in
`docs/separable_fix5_runs/` (`analysis.json`). 98 runs completed; work
budgets of 30 (suites h, d), 60 (suite c) and 40 (suite p) batches of 24.

**One data set failed.** The suite-h generator refused seed 5509 ("generator
produced invalid labels") before any fitting, in all seven arms. As
registered, those runs count as failures (`inf`) in every arm, so they are
ties in every paired test and enter every median as `inf`. No seed was
replaced.

| criterion | result | |
|---|---|---|
| Stage 1: collapse lost share of `r1` at most half that of `s12` (suite c), no loss on suite h | 0.20 vs 0.675; no difference on h (Holm p = 1.0) | **met** |
| Stages 2-3: projected batches in 8.5 h >= 1,000 (`r123` on p; `r123`, `r1234` on h) | 1,221; 2,607; 2,470 | **met, as projected** |
| Stage 4: `r1234` gain against `r123` at cap 60, no loss at cap 100 | 4 wins / 4 losses (p = 0.78); 2 / 6 (p = 0.33), Holm p = 1.0 | **not met** |
| Controls (suite d): `r123`, `r1234` no more losses than wins against `s12` | `r123` identical; `r1234` 2/1 and 3/0 | met |

**Restart on collapse (suite c).** Every `s12` run collapsed (first trigger
at batches 16-45) and spent a median 67.5% of its batches with no new
structure; with restarts, 20% (8-32%). Each run restarted 1-3 times, and
the new-structure rate over the 10 batches after a restart was 0.29-0.96.
Unique structures per run: median 166 against 510. *Exploratory (not
registered):* the cap-60 and cap-100 test errors of `r1` were lower than
those of `s12` on 9 and 8 of the 10 sets, with no loss (medians 54.8% to
40.5% and 52.7% to 34.3%). On suite h the trigger never fired (0 restarts in
54 runs), so `r1` is token-identical to `s12` there.

**Throughput.** Median CPU seconds per batch and projected batches in 8.5 h:

| suite | `s12` | `r123` (oracle, SymPy cache, bounded polish) | `r1234` |
|---|---|---|---|
| p (brief's operators, about 4,000 rows) | 28.1 s, 1,087 | 25.1 s, 1,221 (-11%) | |
| h | 13.1 s, 2,335 | 11.7 s, 2,607 (-10%) | 12.4 s, 2,470 |

Median share of time by timer row (%):

| row | p `s12` | p `r123` | h `s12` | h `r123` |
|---|---|---|---|---|
| SymPy node counts | 17.5 | 14.3 | 20.5 | 15.3 |
| exports | 13.5 | 14.6 | 19.4 | 20.3 |
| constant-fit LPs | 16.0 | 15.6 | 15.9 | 15.3 |
| polish | 12.1 | 12.0 | 10.7 | 11.0 |
| least squares | 9.3 | 9.5 | 5.8 | 5.7 |
| child-search LPs | 5.3 | 5.7 | 7.4 | 7.8 |
| fast node counts | 0.3 | 0.9 | 0.4 | 1.2 |

The node-count share fell but stayed far above the brief's 2%, and exports,
LPs and the polish are unchanged. The criterion is met only as a projection
on one dedicated core at the mean cost of short runs, which is
optimistic (cost per batch grows with the run). Even the 0.13.4 baseline
projects above 1,000 here, while the downstream 8.5-hour runs on 4 processes
on 4 cores reached 15-30% of their budget; the benchmark shows a 10-11%
saving, not that 1,000 real batches fit in 8.5 hours. The 14,000-row target
was not tested. Invalid starts per unique structure were unchanged (4.16 on
p, 2.25 on h). Peak memory was at most 1,088 MB.

**Front credit failed.** `r1234` against `r123`: at cap 60, 4 wins and 4
losses (median 24.3% against 25.3%); at cap 100, 2 wins and 6 losses (20.9%
against 20.1%); Holm p = 1.0 for both. It did shift the front toward small
sizes: the median best training error within 0.5 x `max_nodes` was 0.240
against 0.344, and within 0.6 x, 0.220 against 0.241. That is a better small
front, not better selections. Trained against frozen (`r1234` against
`r1234_frozen`, uncorrected): 5 wins, 4 losses at each cap, p = 0.59 and
0.51. Recovery was 0/10 in every arm.

**Edge-aware choice.** With a 5% tolerance, `error_then_edge` chose a
different point than the lowest training error in none of the 20
selections: on this suite no near-equal point had a better edge score. Its
held-out edge error against `r123`'s validation selection: 1 win and 9 ties
at cap 60 (p = 0.32), 10 ties at cap 100.

**Rounding.** 16 of 84 returned front points (19%) were flagged after
3-digit rounding, under the registered 25%, so the sequential-rounding arm
was not run. Plain rounding of the cap selections (no refit), median test
error, against the unrounded 25.3% (cap 60) and 20.1% (cap 100): 20.2% and
18.9% at 3 digits, 20.0% and 19.9% at 4 digits. The `round_digits=3` arm
(rounding-robust refit) gave 25.3% and 20.2%. On this suite rounding did not
hurt the selected formulas.

**Bounded polish** was inactive in the benchmark (no wall limit; declared).
The polish took a median 45-49 s per run in every arm. It is covered by the
test that ends within the wall limit plus one batch.

### Recommendations

* Use `run.restart_on_collapse=True` for long runs. It is a no-op unless the
  search collapses, and then it recovers most of the budget a collapse
  would waste.
* Set `SYMPY_CACHE_SIZE=20000` and `throughput.node_oracle=True`: identical
  results, about 10% less time per batch.
* For long runs with a wall limit, use `run.bounded_polish=True` under
  `budget_mode="work"` so the run ends within the limit.
* Do not use `front_credit_weight` to improve selected formulas. It may help
  when the small front matters for itself, but that was not tested as an
  endpoint.
* `export_cache`, `child_halving` and `child_warm_rows` are not recommended.
* Use `front.best(cap, criterion="error_then_edge", edge_tolerance=...)` and
  `front_checks["edge"]["table"]` to inspect extrapolation. The benchmark
  shows no gain from it on planted data.


## Real-sized throughput, exact node projection, fewer wasted fits, printed formulas (0.13.6)

A downstream study ran 0.13.5 on four real 3-input targets (2,645-14,303
fitting rows, `max_nodes=100`, 80 tokens, 35 free constants, 8.5 h wall
stops). It reported: 261-445 batches per run (62-106 s per batch) instead
of the 1,000 the 0.13.5 projection suggested; child-search LP time in
`discovery_stats_["child_lp"]` that did not match the `child_search_lp`
timer row; node projections that were often far from the exported size;
many `serialization_range` refusals and invalid starts; a final polish that
still improved the best formulas (so the search had left them under-fitted);
empty front bands at 40-60 nodes; and printed constants that raised the
error. 0.13.6 adds an option for each. All are off by default; with them
off, 0.13.5 is reproduced token for token (the 0.11-0.13.5 golden and
reproduction tests pass unchanged), and every new field is left out of
`to_dict` and the fingerprint at its default.

### Stage 1: real-sized fixture, timers, direct LPs

**Fixture** (`examples/separable_fix6_fixture.py`). The real targets are not
available here. The fixture matches their shape: a full 19 x 24 x 23 grid
(10,488 points, 6,293 fitting rows after the 60/20/20 split) and a
26 x 28 x 32 variant (13,977 fitting rows), with planted separable targets
(`make_h`) or non-separable controls, and the brief's configuration (0.13.4
`s12` + `restart_on_collapse` + `bounded_polish` + `node_oracle`,
`SYMPY_CACHE_SIZE=20000`, `max_nodes=100`, 80 tokens, 35 free constants).

20-batch profiles (`examples/separable_fix6_profile.py`, seed 1101, three
profiles at once on 4 cores; development data, `docs/separable_fix6_dev/`):

| fixture | wall s / batch (no polish) | CPU s / batch | child LPs / fit | ms / child LP | SymPy fallbacks | final polish s |
|---|---|---|---|---|---|---|
| 6k, `exp, powC` | 36.6 | 33.1 | 19.0 | 2.44 | 38% | 132 |
| 14k, `exp, powC` | 46.0 | 41.0 | 18.8 | 1.13 | 36% | 301 |
| 6k, `exp, powC, log` | 62.9 | 54.5 | 18.3 | 2.80 | 42% | 126 |

The real runs averaged 62-106 s per batch over 261-445 batches. The
fixture's first 20 batches are within a factor of 1.5 of the lower end
only with `log` (63 s); without it they are cheaper. Per-batch cost grows
with the archive: a long profile (6k, `exp, powC`, stopped at batch 78 to
free the machine for the benchmark) took 33-34 CPU s per batch in batches
0-29, 38-48 in batches 30-59 and 42-54 in batches 60-78 (under load from
other profiles). At 50 s per batch, 8.5 h is about 610 batches, in line
with the real runs. The 30-batch registered runs measure only the early
cost. The largest rows of the 6k timer table were
`cp_targets` (20%, the structured CP refinement, about 5 s per new tensor),
the final polish (15%), sampling (14%), constant-fit LPs (11%), exports (8%)
and child-search LPs (6.5%). On the 14k grid, SymPy node counts were 32% in
one 20-batch profile (a few slow structures) but 6% in a 12-batch timing
run of the same configuration (597 counts, 36 s, none over 1 s).

**Timers.** The two child-LP numbers measured different things.
`child_lp_seconds` timed the whole SLP of child-search fits only. The
`child_search_lp` timer row counted LP time only, but it also included the
LPs of `_child_fit` (notably `_log_child_fit`, which fits the whole log-root
child on all fitting rows: 6k-14k rows per LP, against the child search's
small level grid). Now `child_lp_seconds` is LP time only (timed inside
`absolute_minimax`), the SLP total is `child_slp_seconds`, and `_child_fit`
has its own counters (`child_fit_fits`, `child_fit_lp_calls`,
`child_fit_lp_seconds`, `child_fit_rows`) and timer rows (`child_fit_lp`,
`child_fit`). The timer table sums to the wall time: `other` was at most
0.01% of the wall time in every profile (test: within 2%).

**`ThroughputConfig.lp_direct`** (default off). The step LPs call SciPy's
HiGHS wrapper directly, with the same matrix, bounds, options and status
handling as `scipy.optimize.linprog(method="highs")`. That skips linprog's
input validation and copying. The solutions are bitwise those of linprog
(600 random LPs in development, 200 in the tests), so a run with it is
identical to the run without. It saves 15-20% per LP (n=24: 0.99 to 0.82
ms; n=456: 5.8 to 5.0 ms), about 2-3% of a batch. Child-search LP calls per
fit were not reduced: an SLP iteration changes its trust region, so it
needs a new LP, and HiGHS cannot be warm-started through SciPy.
`lp_direct` uses SciPy's private HiGHS wrapper (present in SciPy 1.13, where
it was measured; gone in SciPy 1.17). Where it is missing, the option falls
back to `linprog`, with the same solutions and no saving, and counts
`lp_direct_unavailable` in the fit statistics.

Not done: lazy exports and new fast node-count rules. Exports
determine the archive's points and rewards, so exporting only what "can
enter the front" changes the run (and needs the exported size it would
skip). The most frequent fast-count fallbacks (`abs_inner_sign` 35%,
`print_order`, `power_of_product`, `re_product`) need SymPy's sign
normalisation inside `Abs` to be modelled exactly. At 6% of a 6k batch,
that is not worth the risk of a mismatch.

### Stage 2: node projection (`SeparationConfig.node_projection`)

`"current"` (default) is the 0.13.5 running estimate, corrected exactly
only near the limit. `"exact"` corrects it with the exact partial count
(`node_cost.partial_nodes`, placeholders for open slots) at every
`max_nodes // 16` tokens and at every child end, and records the exact
count of the complete tree as the projection.

Development (seed 1101, 10 batches, 6k fixture,
`examples/separable_fix6_nodes.py`):

| projection | structures | projected = exported | exported >= 10 below | projected = generic count | mean abs diff | node corrections |
|---|---|---|---|---|---|---|
| current | 212 | 15% | 27% | 25% | 28.4 | 650 |
| exact | 199 | 53% | 20% | 100% | 15.0 | 3,204 |

With `"exact"`, the projection is always the exported size *with generic
constants*. What remains is the fitted constants. Structures of 75-175
generic nodes exported as 1-8 nodes: the fit drives constants to values
that SymPy folds away (a zero coefficient, an exponent that makes a factor
constant), so the export is a much smaller formula than the one sampled. A
token-level projection cannot know this before the fit, so the brief's
targets (80% equal, under 5% far below) are not reachable by projection
alone. The separated structures, where the child search fixes the
constants, were 84% equal with none far below.

### Stage 3: constant range and dead structures (`ExportableConfig`)

Where the `serialization_range` refusals come from
(`examples/separable_fix6_refusals.py`, 10 batches, `exp, powC, log`): 32
of 33 came from node counts of partial trees with *generic* constants (a
constant-only subtree such as `exp(exp(C))` that overflows at the generic
value, in `fold_constants`), and only one from exporting fitted constants.
They are now counted by source in
`discovery_stats_["export_refusals_by_source"]` (`nodes:<reason>`,
`export:<reason>`).

**`constant_range`** (default off). The SLP keeps its last 8 accepted
iterates. When the export refuses the fitted constants for their range
(`serialization_range`, `constant_subtree_nonfinite`, `serialization_length`),
the best earlier iterate that exports is used instead (at a screen, and at a
promotion if it is better than the point it would replace). Counted in
`invalid_causes` (`range_refusals`, `range_recovered`). It can only act on
the exports of fitted constants, which were the small part above.

**`dead_starts`** (default off). Before the start screen, the first start
of each family is evaluated. If none is finite, the structure is dead: the
remaining starts are not evaluated, and the structure is refused as before
(the sampled tokens and the result are unchanged, only the starts skipped
are saved). `invalid_causes` reports `nonfinite`, `refused`,
`dead_structures`, `dead_skipped_starts` and the families with no finite
start.

### Stage 4: inline polish (`RunConfig.inline_polish`)

`inline_polish` (a share of the work, default 0) and `inline_polish_every`
(batches, default 25). Every period, the archive's best point at <= each
decile of `max_nodes` (and at <= each caller cap) gets the final polish's
last stage (`progressive.stage_iterations[-1]` steps on all fitting rows),
once per set of constants, while the inline polish's work stays within the
share of the run's work so far (work units, so deterministic under
`budget_mode="work"`). Rewards already computed are not changed. It runs
in its own timer row (`inline_polish`). `discovery_stats_["polish"]["gains"]`
now reports the final polish's gain at 0.4, 0.5, 0.6 and 1.0 x
`max_nodes` and at the caps (best fitting-row error before and after it).

### Stage 5: size caps and gap targets

**Why the 0.4-0.6 band is thin** (`examples/separable_fix6_bands.py`, seed
6201, a noise-free planted 41-node target on the 6k fixture,
`max_nodes=100`, 30 batches). Of 688 structures, 50 were projected and 56
exported in the 40-60 band (8%), and 44 were refused for `node_cap`. The
band's best point went from 0.135 after the search's own fit to 0.0749
after the final polish. A further offline polish of every band structure
(the final polish's last stage) changed it to 0.07491, and no band structure
reached the planted formula (error 4e-15; none recovered it, none beat it).
So the cause is *not sampled*: few structures land in the band, and the
planted one is not among them. Under-fitting by the search (fixed by the
final polish) is second; the budget's refusals are a minor part. Size caps
and gap targets act on sampling; inline polish acts on the search's
under-fitting.

**`RunConfig.size_caps`** and **`size_cap_shares`** (default `None`). Each
episode is sampled under one caller cap (the largest must be `max_nodes`).
Shares are equal by default, and episodes are apportioned per batch by
largest remainder. The cap is a policy input (a learned embedding of the
cap's fraction, added to the hidden state). Node-aware budgets use it in
place of `max_nodes`, including the minimum child room. Rewards are
standardised within each cap's episodes (the 0.13.4 per-level mechanism),
so a 60-node episode is compared only with 60-node episodes. One archive
and one front are kept. `size_caps=(max_nodes,)` is the run without the
option. Reported in `discovery_stats_["size_caps"]` (episodes and best
error per cap).

**`SeparationConfig.gap_targets`** (a share of episodes, default 0). Those
episodes get a node budget drawn uniformly inside one of the current
front's three largest gaps. A gap is the drop in log error between
neighbouring front points, per node of distance, for neighbours at least 2
nodes apart, at sizes <= the caps. The draw is seeded by `random_state` and
the batch. Reported per batch in `discovery_stats_["gap_targets"]`.

### Stage 6: printed formulas (`FrontConfig.print_digits`)

When set, every returned point also gets `point.printed` (equation text,
constants, training error, nodes, method, and the full, plain and
sequential errors). The constants are rounded one at a time to
`print_digits` significant digits, largest magnitude first. After each,
the remaining constants are refitted on all fitting rows
(`print_iterations` steps). Integer exponents are exact in the export and
are not rounded. Plain rounding of the exported expression is kept only if
it is strictly better on the training rows. A sequential version with more
nodes than the point is not eligible: when the refit undoes a collapse of
the fitted constants, it prints a different formula. The stored error is
computed from the printed text itself, so re-parsing it
(`front_checks.parse_printed`) and evaluating reproduces the error. The
point's own expression and score are unchanged.
`ParetoFront.best(cap, use_printed=True)` selects on printed errors among
points whose printed version is within the cap. A summary table is in
`discovery_stats_["front_checks"]["printed"]`.

### Stage 7: tests (`tests/test_fix6.py`)

The timer table sums to wall time and the child-LP seconds agree. Direct
LPs are bitwise linprog's and leave the run unchanged. Every new option off
(and `size_caps=(max_nodes,)`) reproduces the default run token for token.
The exact projection is the exact count of the complete tree. Dead starts
leave the tokens unchanged and spend 3 starts instead of 9 on an
overflowing structure. A structure whose merged constants overflow the
export exports under `constant_range` (the best exportable iterate) and is
refused without it. Inline polish leaves the batches before it unchanged
and ends a bounded run within the wall limit plus one batch. Size-cap
budgets are within their cap and honour the shares to within one episode,
and small-cap advantages do not depend on larger-cap rewards. Gap targets
lie inside the front's gaps and are deterministic. Printed models
reproduce their error from text, plain rounding is never kept when worse,
and points are unchanged. All new options run together.

### Stage 8: the registered benchmark

Pre-registered in `docs/separable_fix6_preregistration.md` (hashes in
`docs/separable_fix6_runs/REGISTRATION`, amendments in `AMENDMENTS`), 118
runs on the real-sized fixture, 30 batches each (15 for each arm-9 half),
three at a time. Analysis: `examples/separable_fix6_analysis.py`, output
`docs/separable_fix6_runs/analysis.json`.

Two amendments were made during the runs. First, two crashes in secondary
items of the analysis script were fixed after the first three runs; no
endpoint changed. Second, a bug was found:
`front_checks.expression_error` raised (instead of returning `inf`) when a
printed formula was non-finite on a fitting row, which failed the whole
fit. Two runs failed this way: `h60-6102-a5` and `t-6125-a8`. Both count as
failures (infinite error) in the registered analysis. The bug is fixed
after the runs (with a test). The post-hoc reruns of the two runs are
reported separately below.

**Success criteria** (each as registered):

| stage | criterion | result |
|---|---|---|
| 1 | arm 2 >= 1,000 projected batches (suite h) and >= 600 (suite p), identical to arm 1 | **not met**: 733 (h), 1,249 (p); identical on 10/10 seeds (`a1r` = `a1` on 3/3) |
| 2 | arm 3 projected = exported >= 80%, >= 10 below < 5%, no loss at cap 100 | **not met**: 51% and 16%; no loss |
| 3 | arm 4 halves `serialization_range` refusals per unique (vs arm 3) | **not met**: 0.377 to 0.352 |
| 4 | arm 5 gain against arm 4 at cap 100 | **not met**: 6 wins, 2 losses, 2 ties, Holm p = 1.0 |
| 6 | printed selection within 5% of full precision on >= 90% of seeds | **met**: 9/10 (the tenth is the failed run) |
| 5 | arm 7 or 8 gains at cap 60 against arms 5 and 9, <= 5% worse at 100 | **not met**; arm 9 does not beat arm 5 at cap 60 either (median 0.0787 vs 0.0785) |
| controls | arms 3, 5 no more higher than lower test errors than arm 1 at each cap | **not met**: arm 3 at cap 60 (3 higher, 0 lower) and cap 100 (2, 1); arm 5 at cap 100 (2, 1); 3 sets only |

**Throughput (endpoint 1).** Median projected batches in 8.5 h (one core,
30-batch runs): suite h 737 (arm 1) and 733 (arm 2); suite p (13,977 rows)
1,216 and 1,249. `lp_direct` cut the time per child LP from 2.37 to 2.11
ms (18.1 LPs per fit in both), but that is too small to show in a batch.
On suite h the largest timer rows were sampling (15%), SymPy node counts
(13-14%), `cp_targets` (12%), the final polish (10-11%) and constant-fit
LPs (10%). On suite p, the final polish was 27-29%. Suite p projects
*more* batches than suite h: the fits use 200-row subsets, so the rows
matter mainly in the polish, and its structures were cheaper. Peak memory
was at most 1,625 MB.

**Node projection (endpoint 3).** Pooled over suite h (about 6,000
structures per arm): projected = exported 18.1% (arms 1, 2) and 51.3% (arm
3); exported >= 10 below the projection 27.0% and 16.3%. `min_room_binds`
per decision: 0.37 and 0.39. The rest is the fitted constants, as in
development.

**Test error, suite h (endpoint 4)**, median test max relative error:

| arm | cap 50 | cap 60 | cap 100 |
|---|---|---|---|
| 1 `a1` (0.13.5) | 0.0863 | 0.0826 | 0.0672 |
| 2 `a2` | 0.0863 | 0.0826 | 0.0672 |
| 3 `a3` exact projection | 0.0866 | 0.0823 | 0.0606 |
| 4 `a4` + constant range, dead starts | 0.1024 | 0.0912 | 0.0757 |
| 5 `a5` + inline polish | 0.0997 | 0.0929 | 0.0665 |

None of the twelve Holm-corrected contrasts is a gain or a loss. Two
uncorrected results stand out. `a4 - a3` at cap 100: 1 win, 9 losses
(p = 0.02, Holm p = 0.23). `a5 - a1` at cap 60: 2 wins, 8 losses (p = 0.11).
No planted formula was recovered in any arm (0/10).

**Printed formulas (endpoint 5).** With 4 digits, the printed selection's
test error was within 5% of arm 5's full-precision selection on 9 of 10
seeds, and on all 9 runs that finished. It was often slightly lower
(0.0681 vs 0.0684, 0.0612 vs 0.0645): rounding and refitting does not cost
accuracy at 4 digits.

**Size caps (endpoint 6, suite t)**, median test error:

| arm | cap 60 | cap 100 |
|---|---|---|
| 5 `a5` | 0.0785 | 0.0579 |
| 7 `a7` size caps (60, 100) | 0.0761 | 0.0617 |
| 8 `a8` + gap targets | 0.0968 | 0.0968 |
| 9 two dedicated runs, merged | 0.0787 | 0.0674 |

Arm 7 against arm 5: 7 wins, 3 losses at cap 60 (Holm p = 1.0), and 3 wins,
7 losses at cap 100. Gap targets are a registered **loss**: against arm 5 at
cap 100 (1 win, 9 losses, Holm p = 0.027) and against arm 9 at caps 60 and
100 (Holm p = 0.035 and 0.016). Arm 7 split its episodes exactly (360 per
cap per run); arm 8 gave 174 episodes per run to gap targets.

**Secondary.**
- `serialization_range` refusals per unique: arm 1 0.147, arm 3 0.377, arm
  4 0.352. The exact projection makes about five times as many partial node
  counts. Each count can hit `fold_constants` with generic constants, so
  arm 3 counts more refusals, and nearly all come from node counts (for
  example 0.24-0.41 per unique from counts, 0.004-0.02 from exports, arm 4).
  These are counting events, not lost fits.
- Invalid starts per unique: 5.11, 5.26 and 5.53 (arms 1, 3, 4).
- Final-polish gain (log of the best training error before / after it):
  arm 4 0.17 (cap 60) and 0.21 (cap 100); arm 5 0.003 and 0.013. Inline
  polish moves almost all of the polish's gain into the search (10% of the
  work, median 112 s more per run), but the selected formulas' test error
  did not improve.
- Best training error at <= 0.4 / 0.5 / 0.6 / 1.0 x `max_nodes`
  (`front_by_size`), median: arm 1 0.162 / 0.085 / 0.080 / 0.060; arm 3
  0.177 / 0.082 / 0.073 / 0.053; arm 5 0.192 / 0.085 / 0.085 / 0.055.
- Controls (suite d, 3 sets): median cap-100 test error 0.268 (arm 1),
  0.186 (arm 3), 0.242 (arm 5); at cap 60, 0.317, 0.340, 0.291.

*Exploratory, not registered:* arm 4 changes two things at once.
`dead_starts` skips only starts that would be non-finite anyway, but it
changes the evaluation counts. `constant_range` replaces refused points
with earlier, worse iterates. Either can make the runs diverge from arm 3
after the first such structure. The two options were not benchmarked
apart, so the uncorrected loss of arm 4 is not attributed to either.

### Recommendations (0.13.6)

* Use `front.print_digits=4` and `ParetoFront.best(cap, use_printed=True)`
  when the formula will be used as printed. Its error is reproduced from
  the text, and at 4 digits it costs nothing in test error.
* `throughput.lp_direct` is safe (identical results) but saves little.
* `separation.node_projection="exact"` makes the node budget honest about
  generic sizes, at about 10% more CPU per batch. It did not change test
  error. Use it when node budgets need to be predictable.
* `exportable.constant_range`, `exportable.dead_starts` and
  `run.inline_polish` are not recommended for accuracy. Inline polish only
  moves the polish's gain into the search.
* Do not use `separation.gap_targets`: it was a registered loss.
  `run.size_caps` did not help at cap 60, and two dedicated runs did not
  help either. Neither is recommended.
* For long real runs, expect fewer batches than a short run projects:
  per-batch cost grows with the archive.

*Post hoc, outside the registered analysis:* with the `expression_error`
fix, the two failed runs were rerun (`docs/separable_fix6_runs/posthoc/`).
Both finished. On `h60-6102`, arm 5's cap-100 test error was 0.121 at full
precision and 0.117 printed, so the printed criterion would hold on 10/10
seeds. On `t-6125`, arm 8 gave 0.191 at cap 100 against arm 5's 0.089, in
line with the registered loss of gap targets.
