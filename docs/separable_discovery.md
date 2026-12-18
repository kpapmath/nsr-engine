# Learned separable decomposition (0.13.0)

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
