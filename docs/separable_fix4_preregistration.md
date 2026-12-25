# Pre-registration: throughput, export-first fitting, size targets (0.13.4 Stage 7)

**Version 2**, written 2026-12-25 after the brief was extended (Stage 4b:
`front.edge_check`, `front.round_digits`; arm 4b; rounding endpoints; explicit
success criteria) and before any version-2 run.

Version 1 (commit `2064511`, same date) was withdrawn when the brief
changed. Its queue was stopped after six runs (suite h seed 4401, the six
version-1 arms). Those outputs were moved unread to
`docs/separable_fix4_runs_v1_withdrawn/`. They are not part of any
analysis, and their seed is rerun here under version 2. With the Stage 4b
options off the library gives the same tokens as at version 1 (the
version-1 arms do not use them).

Written before any registered run of this version. The runner
`examples/separable_fix4_bench.py`, the queue `examples/separable_fix4_queue.py`
and the analysis `examples/separable_fix4_analysis.py` were written at the
same time and are not changed after the runs start. The 0.13.2 code they
reuse (`examples/separable_fix2_*.py`, `examples/separable_arms.py`,
`examples/separable_fix_*.py`, `examples/separable_generators.py`) is
unchanged since 0.13.2. SHA-256 hashes of these files and of the library
sources are in `separable_fix4_preregistration.sha256`.

## Deviations from the brief, declared before the runs

The brief asks for batches completed in 9 hours with 3 seeds on 4 cores, and
for >= 10 seeds of six arms at that budget. That is 60+ runs of 9 hours (about
540 core-hours); the machine available has 4 cores and was shared with other
long jobs throughout (load average 50-70 on 2026-12-25), so neither the
compute nor a meaningful wall clock is available. Instead:

1. **Every arm runs a fixed work budget of 30 batches of 24 samples**
   (`n_iters=30`, no unique or attempt budget, `run.budget_mode="work"`),
   so every run is reproducible and independent of machine load.
2. **Throughput is measured in CPU seconds per batch** (`time.process_time`
   of the fitting process, one thread, one process per run) and the primary
   throughput endpoint is the projection `9 h / (mean CPU seconds per batch)`,
   which is what a run with one dedicated core (3 seeds on 4 cores) would
   complete if the per-batch cost stayed at its 30-batch mean. Per-batch cost
   grows with the batch index in 0.13.2/0.13.3 (more promotions and a larger
   archive), so the projection is optimistic for every arm alike; the ratio
   between arms is the robust part. It is reported as a projection, never as
   a measured 9-hour count.
3. The datasets are reduced to the planted 19 x 24 x 23 suite-h sets at 60 and
   100 nodes (10 new seeds) and three suite-d non-separable controls, not the
   full 78-set 0.13.2 suite.
4. "No loss in error at equal work" is tested at equal batches (equal
   sampled structures and fit iterations per batch), the only work measure
   the arms share.

## Questions

1. **Throughput.** Do Stages 1-2 make a batch cheap enough that a 9-hour run
   would complete at least 1,000 batches?
2. **Accuracy.** Does size-conditioned sampling (Stage 4) lower the test error
   of the best formula within 60 nodes, and do Stages 1-2 leave the test error
   unchanged?
3. **Recovery.** How many planted targets are recovered?

## Data

* Suite h (primary): `make_h(seed, cap=60 if seed is even else 100,
  levels=[19, 24, 23], coverage=0.64)` of `examples/separable_fix2_generators.py`
  (untuned, its own noise rotation 0 / 0.1% / 1% by `seed % 3`), seeds
  4401-4410. None of these seeds was used before; development used seed 1101.
* Suite d (non-separable controls, secondary): `make_dataset("d", seed)`,
  seeds 1201-1203 (the 0.13.2 registered control sets).
* Split, selection and scoring: `separable_fix2_arms.run_arm`, unchanged
  (60/20/20 split by seed; under each cap of 60 and 100 nodes, the front point
  with the lowest validation max relative error; test and clean-test errors of
  that point).

## Arms (all `budget_mode="work"`, 30 batches, `workers=1`)

| arm | configuration |
|---|---|
| `full133` | the 0.13.3 `full` arm (`config_for("full", ...)`), unchanged |
| `s1` | + `throughput.enabled` (`fit_rows=1500`, `halving=0.5`, `halving_keep=0.5`, `lp_presolve=False`) |
| `s12` | + `exportable.enabled` (`range_checks`, `max_invalid_starts=3`) |
| `s124` | + `separation.size_targets=(0.4, 0.6, 0.8, 1.0)` |
| `s124_frozen` | `s124` with `train_policy=False` |
| `s124_oracle` | `s124` with the planted rank and grouping (`separation.oracle`) |
| `s124_edge` (4b) | `s124` with `front.edge_check` and `front.edge_tiebreak` (`edge_fraction=0.05`, `edge_tolerance=0.02`) |

Settings: `separable_arms.settings()` (`max_nodes=100`, `max_len=80`, 35 free
constants, the benchmark grammar `+ - * /`, `exp log sin cos sqrt square`)
with `batch_size=24`, `const_fit_rows=200`. Suite d is run with `full133`,
`s12` and `s124` only.

## Primary endpoints

1. **Throughput:** the median over the 10 suite-h seeds of the projected
   batches in 9 h is at least 1,000 for each of `s1`, `s12` and `s124`.
2. **Test error:** the median test max relative error of the cap-60 and
   cap-100 selections per arm over the 10 suite-h seeds. Four paired
   two-sided Wilcoxon signed-rank tests with the 0.13.2 rules
   (`separable_fix2_analysis.test`: failures rank above every finite
   difference, both failed = tie), six tests Holm-corrected together:
   `s124` vs `s12` at caps 60 and 100; `s1` vs `full133` and `s12` vs
   `full133` at caps 60 and 100. A *loss* is Holm p < 0.05 with a positive
   median difference, a *gain* Holm p < 0.05 with a negative one.
3. **Recovery:** per arm, the number of suite-h sets whose cap-100 selection
   has clean-test max relative error <= 1e-4 (the 0.13.2 definition).

## Success criteria (from the brief)

* **Stages 1-2:** the median projected batches of `s1` and of `s12` are at
  least 1,000, and neither `s1` nor `s12` has a loss against `full133` at
  cap 60 or 100.
* **Stage 4:** `s124` has a gain against `s12` at cap 60 and no loss at
  cap 100.
* **Controls:** at both caps, `s12` and `s124` each have no more losses
  than wins (higher vs lower test error) against `full133` on the three
  suite-d sets.

Each criterion is reported as met or not met.

## Secondary (descriptive)

* Stage 2: export refusals for `serialization_range` per seed (`s12` vs `s1`;
  the brief's target is a >= 90% reduction), the share of wall time spent on
  refused candidates in `s12` (target < 5%), invalid starts per unique
  formula, and whether the cap-100 selection is the same in `s1` and `s12`.
* Per size level (`s124*`): the front points within 0.4/0.6/0.8/1.0 x
  `max_nodes`, the structures sampled at each level, and the best fitting-row
  error within 0.6 x `max_nodes` (reported for all arms).
* Trained vs frozen (`s124` vs `s124_frozen`) and the true grouping
  (`s124_oracle` vs `s124`): the same Wilcoxon test at both caps, no
  correction, no claim.
* Arm 4b: the leave-edge-out score of `ParetoFront.best(60)` and
  `ParetoFront.best(100)`, and whether the tie-break changed the point.
* Every arm: the test error of the cap-60 and cap-100 selections with
  their printed constants rounded to 3 and 4 significant digits (plain
  rounding, `front_checks.round_constants`, no refit).
* Peak resident memory of every run (target < 4,096 MB), the timer table,
  the CP cache hit rate, and the suite-d control errors.

## Rules fixed in advance

* No seed, data set or arm is excluded or added after the fact. A run that
  fails is a failure (`inf` error), not rerun.
* Library code and these files are not changed after the registered runs
  start. A bug found during the runs is reported; any rerun after a fix is
  labelled post hoc and kept out of the registered analysis.
* Later analysis not listed here is labelled exploratory.

## Pilot (declared)

Before these settings were fixed, on suite-h seed 1101 only: a 6-batch
cProfile and an 8-batch stage-timer profile of the 0.13.3 `full` arm; the
50-batch before and after timer profiles of Stage 1 (still running when this
was written); 2-batch smoke runs of `full133` and `s124` with this runner
(16.1 and 9.4 CPU seconds per batch), and a 1-batch smoke run of
`s124_edge`. They are not part of any registered analysis.
