# Pre-registration: restart on collapse, throughput, front credit, edge-aware choice (0.13.5 Stage 8)

**Version 2**, written 2026-12-26 before any version-2 run.

Version 1 (same date, same text except the arm-3 bundle) was withdrawn
about five minutes after its queue started, before any run finished: a
development profile that finished after the launch showed that one option of
its arm 3, `throughput.child_halving`, doubled the SymPy node-count and export
time (46.2 against 24.3 CPU seconds per batch on the brief's configuration;
isolated in 8-batch A/B runs on seed 1101). The three suite-p runs that had
started were stopped and wrote no result. Version 2 removes `child_halving`
from arm 3; nothing else changed.

Written before any registered run. The runner
`examples/separable_fix5_bench.py`, the queue `examples/separable_fix5_queue.py`
and the analysis `examples/separable_fix5_analysis.py` were written at the
same time and are not changed after the runs start. The 0.13.2-0.13.4 code
they reuse (`examples/separable_fix4_bench.py`, `examples/separable_fix2_*.py`,
`examples/separable_arms.py`, `examples/separable_fix_generators.py`,
`examples/separable_generators.py`) is unchanged. SHA-256 hashes of these
files and of the library sources are in `separable_fix5_preregistration.sha256`.

## Deviations from the brief, declared before the runs

The brief asks for batches completed in 8.5 h of wall time on 4 cores with 4
processes, and >= 10 seeds of seven arms. As in 0.13.4, neither the compute
(hundreds of core-hours) nor a meaningful wall clock is available: the
4-core machine is shared (load average 6-8 while this was written).
Instead:

1. **Every run has a fixed work budget** of a number of batches of 24 samples
   (`n_iters`, no unique or attempt budget, `run.budget_mode="work"`): 30
   batches on suites h and d, 60 on the collapse-prone suite c, 40 on the
   throughput suite p. Runs are reproducible and independent of machine load.
2. **Throughput is projected** from CPU seconds per batch (`time.process_time`
   of the fitting process, one thread): `8.5 h / mean CPU seconds per batch`,
   the batches one dedicated core would complete if the per-batch cost stayed
   at its mean over the run. Cost per batch grows with the batch index, so
   the projection is optimistic for every arm alike. It is reported as a
   projection, never as a measured 8.5-hour count. The brief's second target
   (600 batches at 14,000 rows) is not tested: no data set of that size is
   in the registered suites.
3. The four real targets of the brief are not available. The throughput
   suite p uses the brief's configuration (the 0.13.4 `s12` arm, `exp, powC,
   log`, 35 free constants, `max_nodes=100`, 80 tokens, batch 24) on planted
   suite-h data (about 4,000 fitting rows).
4. **No wall limit is set** in the benchmark runs, so Stage 3 (bounded
   polish, which acts only under a wall safety limit) is present in arms 3-7
   but inactive there; it is tested by `tests/test_fix5.py`. Polish time is
   reported.
5. **Restart-on-collapse window.** Runs of 30-60 batches cannot fill the
   default 50-batch window, so arms 2-7 use `collapse_window=10` (rate 0.02,
   at most 3 restarts). The library default stays 50.
6. **Stage 2 bundle.** Arms 3-7 use `throughput.node_oracle`, and run with
   the environment variable `SYMPY_CACHE_SIZE=20000` (SymPy reads it at
   import; identical results, about a third less time per SymPy node count
   on the fixture corpus). `throughput.export_cache`,
   `throughput.child_warm_rows` and `throughput.child_halving` are not in the
   bundle: in development (seed 1101) the export cache hit once in 665
   exports, warm rows did not lower the LP time per child fit (34 vs 32 ms),
   and child halving did not lower the child LP count (7,491 vs 7,364 LPs in
   8 batches) while doubling SymPy node-count and export time.
7. The edge-aware choice (arm 7) uses `ParetoFront.best(cap,
   criterion="error_then_edge", edge_tolerance=0.05)`, which ranks by the
   training error; arm 3's point is the 0.13.2 validation selection. The
   held-out edge error of both is computed on the training rows by the
   0.13.4 edge machinery with the two outermost levels of each input held
   out (`edge_levels=2`, 30 refit steps).

## Data

* **Suite h** (primary): `make_h(seed, cap=60 if even else 100, levels=[19,
  24, 23], coverage=0.64)`, seeds 5501-5510 (never used before; 0.13.4 used
  4401-4410, development used 1101).
* **Suite c** (collapse-prone): suite-h data of seeds 5521-5530 fitted with
  `lr=0.05`, `entropy_weight=-0.02` (an entropy penalty), no entropy warm-up.
  In the pilot (seed 1101, arm `s12`) the new-structure rate fell to 0 from
  batch 8 and stayed there for 60 batches.
* **Suite p** (throughput): suite-h data of seeds 5541-5543 with the brief's
  operators `exp, powC, log`.
* **Suite d** (non-separable controls): `make_dataset("d", seed)`, seeds
  1201-1203 (the registered control sets of 0.13.2-0.13.4).
* Split, selection and scoring: `separable_fix2_arms.run_arm`, unchanged.

## Arms (all `budget_mode="work"`, `workers=1`)

| arm | configuration |
|---|---|
| 1 `s12` | the 0.13.4 `s12` arm, unchanged (baseline) |
| 2 `r1` | + Stage 1: `run.restart_on_collapse` (window 10, rate 0.02, at most 3) |
| 3 `r123` | + Stages 2-3: `node_oracle`, `SYMPY_CACHE_SIZE=20000`, `run.bounded_polish` |
| 4 `r1234` | + Stage 4: `separation.front_credit_weight=0.5` |
| 5 `r1234_frozen` | arm 4 with `train_policy=False` |
| 6 `r123_round3` | arm 3 with `front.round_digits=3` (the 0.13.4 rounding) |
| 7 `r123_edge` | arm 3 with `front.edge_check`, `edge_levels=2`; edge-aware choice as above |
| 6b `r123_seq3` | conditional (Stage 6 rule below): arm 6 with `front.round_method="sequential"` |

Suite h: arms 1-7. Suite c: arms 1-2. Suite p: arms 1 and 3. Suite d: arms 1, 3, 4.

## Primary endpoints

1. **Throughput:** median projected batches in 8.5 h, per arm: suite p (arms
   1, 3) and suite h (arms 1-4).
2. **Budget lost to collapse** (suite c): per run, the first collapse trigger
   is the first batch at which the mean new-structure rate of the last 10
   batches is below 0.02 (the same rule for both arms, computed from the
   run's history). The lost share is the number of later batches with no new
   structure, over all batches (0 if there is no trigger). Median per arm.
3. **Test error:** median test max relative error of the cap-60 and cap-100
   validation selections over the 10 suite-h seeds. Paired two-sided
   Wilcoxon signed-rank tests with the 0.13.2 rules
   (`separable_fix2_analysis.test`), six tests Holm-corrected together:
   `r1 - s12`, `r123 - s12`, `r1234 - r123`, each at caps 60 and 100. A loss
   is Holm p < 0.05 with a positive median difference; a gain, with a
   negative one.
4. **Recovery:** suite-h sets whose cap-100 selection has clean-test max
   relative error <= 1e-4, per arm.

## Success criteria

* **Stage 1:** the median lost share of `r1` on suite c is at most half that
  of `s12` (and that of `s12` is positive), and `r1` has no loss against
  `s12` on suite h at either cap.
* **Stages 2-3:** the median projected batches are at least 1,000 for `r123`
  on suite p and for `r123` and `r1234` on suite h.
* **Stage 4:** `r1234` has a gain against `r123` at cap 60 and no loss at
  cap 100.
* **Controls:** on suite d, at each cap, `r123` and `r1234` each have no more
  losses than wins against `s12`.

Each criterion is reported as met or not met.

## Stage 6 rule (fixed in advance)

If, pooled over the 10 suite-h runs of `r123_round3`, more than a quarter of
the returned front points are flagged by the rounding check (error after
rounding to 3 digits above the 2% tolerance), arm 6b `r123_seq3` is run on the
same 10 seeds and its flagged share and test errors are reported. Otherwise
arm 6b is not run.

## Secondary (descriptive)

* Collapse restarts per run (batch, rate before and after) on suites c and h.
* The timer table (median share of wall time per row) for arms 1 and 3 on
  suites p and h; invalid starts per unique structure; polish seconds.
* Best training error within 0.5 and 0.6 x `max_nodes` (`front_by_size`).
* Arm 7 against arm 3: the held-out edge error of the chosen point at caps
  60 and 100 (Wilcoxon, uncorrected), and how often the edge-aware choice
  differs from the lowest-error point.
* Rounding: the test error of the cap selections with constants rounded to 3
  and 4 digits (plain, no refit) for arms 1 and 3; arm 6's flagged share and
  test errors.
* Trained against frozen (arm 4 against arm 5), uncorrected, no claim.
* Peak resident memory of every run (target < 4,096 MB); control errors.

## Rules fixed in advance

* No seed, data set or arm is excluded or added after the fact. A run that
  fails is a failure (`inf` error), not rerun.
* Library code and these files are not changed after the registered runs
  start. A bug found during the runs is reported; any rerun after a fix is
  labelled post hoc and kept out of the registered analysis.
* Later analysis not listed here is labelled exploratory.

## Pilot (declared)

Development used suite-h seed 1101 only: 20-batch timer profiles of `s12`
and the Stage 1-3 arm on the brief's configuration, a 6-batch A/B of
`child_warm_rows` and 8-batch A/B runs of `child_halving`, `node_oracle` and
the SymPy cache size, a 4-batch run that produced the node-count fixture corpus
(`tests/data/fix5_node_corpus.json`), invalid-start breakdowns (4 batches),
and the collapse-prone pilots (`s12` and `r1`, 60 batches; a first pilot with
`lr=0.03`, no entropy bonus, did not collapse persistently and was replaced).
None is part of any registered analysis.
