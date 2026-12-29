# 0.13.6 benchmark: preregistration

Written before any registered run. Fixed here: seeds, data sets, budgets,
arms, endpoints, tests and success rules. The SHA-256 of this file (and of
the scripts below) is recorded in `docs/separable_fix6_runs/REGISTRATION`
before the first run starts.

Scripts (frozen with this file): `examples/separable_fix6_bench.py` (one
run), `examples/separable_fix6_queue.py` (the run queue),
`examples/separable_fix6_analysis.py` (the analysis below),
`examples/separable_fix6_fixture.py` (data and configuration), and the
unchanged `examples/separable_arms.py`, `examples/separable_fix2_generators.py`,
`examples/separable_fix4_bench.py`.

## Deviations from the brief, declared before the runs

The brief asks for batches completed in 8.5 h of wall time and at least 10
seeds of nine arms. As in 0.13.4 and 0.13.5, the compute for that is not
available here (one machine, 4 cores). Therefore:

1. **Every run has a fixed work budget** of 30 batches of 24 samples
   (`budget_mode="work"`, `workers=1`, one core per run, three runs at a
   time). "Batches in 8.5 h" is *projected* as 8.5 h divided by the run's
   mean CPU seconds per batch. Real runs got slower per batch as their
   archive grew; a 30-batch run measures the early cost only (stated with
   every throughput number). The Stage 1 development profiles (150 batches,
   one seed) are reported next to it as the cost over a longer run.
2. **"Equal wall time" is equal batches.** Arm 5's inline polish spends
   extra work inside the 30 batches (at most 10% of the run's work so far);
   its extra seconds are reported. Arm 9's two runs get 15 batches each.
3. **Arm 6 is arm 5's run.** Printed versions are made after the final
   polish and change no point and no sampled token, so the arm-5 run with
   `front.print_digits=4` is both arm 5 (selected on full-precision
   validation errors) and arm 6 (selected on printed validation errors).
4. **The synthetic 0.13.2-0.13.5 suites are not rerun.** The brief lists
   them as data sets; they are covered by the unchanged-path tests (every
   new option off reproduces 0.13.5 token for token, `tests/test_fix6.py`
   and the golden tests of earlier releases). Their registered runs are not
   repeated.
5. **Determinism control.** SymPy node counts and exports run under wall
   time limits (1-2 s), so two runs of one configuration can differ when a
   count times out under load. Arm 1 is therefore run twice (`a1`, `a1r`)
   on three suite-h seeds; the arm 1 / arm 2 identity endpoint is judged
   against the `a1` / `a1r` agreement on the same seeds.
6. **Collapse window.** As in 0.13.5, 30-batch runs cannot fill the default
   50-batch window: every arm uses `collapse_window=10`, rate 0.02, at most
   3 restarts.

## Data sets (the real-sized fixture, `examples/separable_fix6_fixture.py`)

All grids are full products; split, selection and scoring are the 0.13.4
ones (`separable_arms.split`, 60/20/20; `separable_arms.select`: validation
max relative error, then size; `separable_arms.scores`).

* **Suite h** (planted separable): `fixture.dataset(seed, cap=60)` for
  seeds 6101-6105 and `fixture.dataset(seed, cap=100)` for seeds
  6106-6110 (19 x 24 x 23 grid, 6,292 fitting rows; planted targets
  within 60 and 100 printed nodes). Ten seeds, never used before.
* **Suite t** (two caps): `fixture.dataset(seed, kind="two_cap")`, seeds
  6121-6130: a 60-node planted formula plus a small extra separable term
  (3% of the log range), so a more accurate representation needs more
  nodes.
* **Suite d** (non-separable controls): `fixture.dataset(seed,
  kind="control")`, seeds 6141-6143 (same grid).
* **Suite p** (14k rows): `fixture.dataset(seed, cap=100, grid="14k")`
  (26 x 28 x 32 grid, 13,977 fitting rows), seeds 6161-6163. Throughput only.

Engine settings for every run: `fixture.options` (the 0.13.4/0.13.5
benchmark settings: `max_len=80`, `max_nodes=100`, 35 free constants,
batch 24, `const_fit_rows=200`, operators `exp, powC`), `SYMPY_CACHE_SIZE=20000`.

## Arms (`examples/separable_fix6_bench.arm_config`)

| arm | configuration |
|---|---|
| 1 `a1` | 0.13.5: the 0.13.4 `s12` arm + `restart_on_collapse`, `bounded_polish`, `node_oracle` (baseline) |
| 1r `a1r` | arm 1 again (determinism control) |
| 2 `a2` | + Stage 1: `throughput.lp_direct` (the split timer rows are always on) |
| 3 `a3` | + Stage 2: `separation.node_projection="exact"` |
| 4 `a4` | + Stage 3: `exportable.constant_range`, `exportable.dead_starts` |
| 5 `a5` | + Stage 4: `run.inline_polish=0.1`, `inline_polish_every=10`; and `front.print_digits=4` |
| 6 | arm 5's run, the point selected on printed validation errors |
| 7 `a7` | arm 5 + `run.size_caps=(60, 100)`, equal shares |
| 8 `a8` | arm 7 + `separation.gap_targets=0.25` |
| 9 `a9_60` + `a9_100` | arm 5 with `max_nodes=60`, and arm 5 (`max_nodes=100`), 15 batches each; fronts merged |

Suite h: arms 1-5 (and 6), and `a1r` on seeds 6101-6103. Suite t: arms 5, 7,
8, 9. Suite d: arms 1, 3, 5. Suite p: arms 1 and 2.

## Primary endpoints

1. **Throughput:** median projected batches in 8.5 h, arms 1 and 2, on suite
   h (6,293 rows) and suite p (13,977 rows).
2. **Identity:** the number of suite-h seeds on which arm 2's per-batch
   token digests and per-batch history (unique count, valid fraction, new
   structure rate, best score; timings excluded) equal arm 1's, next to the
   same count for `a1r` against `a1`.
3. **Node projection:** pooled over suite-h runs, the share of structures
   with projected = exported nodes, and the share with exported at least 10
   below the projection (`discovery_stats_["nodes"]`), arms 1 and 3.
4. **Test error:** median test max relative error of the validation
   selections at caps 50, 60 and 100 (0.5, 0.6, 1.0 x `max_nodes`) on suite
   h, per arm. Paired two-sided Wilcoxon signed-rank tests with the 0.13.2
   rules (`separable_fix2_analysis.test`): `a3 - a1`, `a4 - a3`, `a5 - a4`,
   `a5 - a1` at the three caps, twelve tests Holm-corrected together. A loss
   is Holm p < 0.05 with a positive median difference; a gain, with a
   negative one.
5. **Printed models (arm 6):** per suite-h seed and cap 100, the test error
   of the selection on printed validation errors (`ParetoFront` points'
   `printed` versions, re-parsed from text) against arm 5's full-precision
   selection; the share of seeds within 5% (printed <= 1.05 x full).
6. **Size caps (suite t):** test error of the cap-60 and cap-100 selections
   of arms 7, 8 and 9 against arm 5. Paired two-sided Wilcoxon, eight tests
   (`a7 - a5`, `a8 - a5`, `a7 - a9`, `a8 - a9` at caps 60 and 100)
   Holm-corrected together. Arm 9's selection is made on the union of the
   two runs' fronts (points scored on validation as in every arm).

## Success criteria (each reported as met or not met)

* **Stage 1:** arm 2's median projected batches are at least 1,000 on suite
  h and at least 600 on suite p, and arm 2 is identical to arm 1 on every
  seed where `a1r` is identical to `a1`.
* **Stage 2:** pooled over suite h, arm 3 has projected = exported for at
  least 80% of structures and exported >= 10 below the projection for under
  5%, and `a3 - a1` is not a loss at cap 100.
* **Stage 3:** arm 4's median `serialization_range` refusals per unique
  structure (export refusals during the search plus refused screens and
  promotions with that reason) are at most half of arm 3's.
* **Stage 4:** `a5 - a4` is a gain at cap 100.
* **Stage 6:** arm 6's printed selection is within 5% of arm 5's
  full-precision test error on at least 90% of suite-h seeds (cap 100).
* **Stage 5:** arm 7 or arm 8 has a gain at cap 60 against both arm 5 and
  arm 9, and its median cap-100 test error is not more than 5% (relative)
  above arm 5's. If only arm 9 beats arm 5 at cap 60 (median), the
  recommendation is two dedicated runs.
* **Controls:** on suite d, at each cap, arms 3 and 5 each have no more
  seeds with a higher test error than with a lower one against arm 1.

## Secondary (descriptive)

* The timer table (median share of wall time per row), arms 1 and 2, suites
  h and p; child LP calls per fit and seconds per call.
* Invalid starts and `serialization_range` refusals per unique structure,
  arms 1, 3, 4, also split by source (`export_refusals_by_source`: node
  counts with generic constants against exports of fitted constants; in
  development 32 of 33 came from node counts); `invalid_causes` (dead
  structures, starts skipped).
* `min_room_binds` and node-bind shares per decision; `node_cap` refusals.
* `front_by_size` at 0.4, 0.5, 0.6 and 1.0 x `max_nodes`, per arm.
* Final-polish gain (log of the best error before / after the final polish
  at caps 60 and 100), arms 4 and 5; inline polish events, structures
  polished and improved.
* Size-cap episodes per cap and gap-target records (arms 7, 8).
* Exact recovery: suite-h sets whose cap-100 (h100) or cap-60 (h60)
  selection has clean-test max relative error <= 1e-4, per arm.
* Peak resident memory of every run (target < 4,096 MB).

## Rules fixed in advance

* No seed, data set or arm is excluded or added after the fact. A run that
  fails is a failure (`inf` error), not rerun.
* Library code and these files are not changed after the registered runs
  start. A bug found during the runs is reported; any rerun after a fix is
  labelled post hoc and kept out of the registered analysis.
* Later analysis not listed here is labelled exploratory.

## Pilot (declared)

Development used seed 1101 (and 6201 for the Stage 5 band diagnosis, which
is not a registered seed) on the real-sized fixture: 20-batch timer
profiles on the 6k and 14k grids and with the operators `exp, powC, log`, a
150-batch profile on the 6k grid, the node-projection diagnostic (10
batches, current and exact), the refusal-origin diagnostic (10 batches),
the SymPy node-count timing diagnostic (12 batches, 14k), the band
diagnosis (30 batches), and two-batch smoke runs of the bench script (seed
1, suite t, arm `a8`). Before the registration, every registered data set
was generated once (no fitting) to check that none is refused by its
generator; none was. None of this is part of any registered analysis.
