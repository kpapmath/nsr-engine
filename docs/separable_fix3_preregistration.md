# Pre-registration: robustness and throughput (0.13.3 Stage 5)

Written 2026-12-23, before any registered run. The runner
`examples/separable_fix3_survival.py`, the queue
`examples/separable_fix3_queue.py` and the analysis
`examples/separable_fix3_analysis.py` were written at the same time. They are
not changed after the runs start. The 0.13.2 runner, generators and analysis
they reuse (`examples/separable_fix2_*.py`, `examples/separable_arms.py`,
`examples/separable_fix_*.py`) are unchanged since 0.13.2. SHA-256 hashes of
these files and of the library sources they exercise are in
`separable_fix3_preregistration.sha256`.

## Questions

1. **Survival.** Do long separation runs of the 0.13.2 `full` arm, which in
   0.13.2 could die of an out-of-memory error in SymPy/mpmath or hang,
   now finish and return a front within a bounded memory?
2. **Throughput.** How many batches does such a run complete in 9 hours on
   one core, and does the time per batch grow with the batch index?
3. **No scientific regression.** With the 0.13.3 guards in place, does the
   0.13.2 registered benchmark give the same results within seed noise?

This release does not try to change what the search prefers; no accuracy
claim is made.

## Survival and throughput runs (primary)

* Runner: `separable_fix3_survival.py`, one process per run, one core each
  (BLAS and torch at one thread), 3 runs at a time
  (`separable_fix3_queue.py survival --workers 3`).
* Arm: the 0.13.2 benchmark `full` arm (`config_for("full", ...)` of
  `examples/separable_fix2_arms.py`), unchanged. No 0.13.3 throughput option
  is enabled (`cp_refine_every` stays 1). Run options: checkpoints every 10
  minutes, `max_memory_mb=3500` (a graceful stop), wall budgets as below.
* Settings: `separable_arms.settings()` with `max_nodes=100`, `max_len=80`,
  35 free constants, `max_depth=14`, batch 24, `const_fit_rows=200`, no
  unique or attempt budget, `n_iters=2500`,
  `progressive.max_wall_seconds = 9 h` (the arm's 10% polish reserve
  included).
* Data: the 0.13.2 suite-h generator (`make_h`, untuned) with
  `cap=100`, `levels=[19, 24, 23]`, `coverage=0.64`, its own noise rotation.
* Seeds and grammars (binary `+ - * /` in all):

  | seed | unary operators |
  |---|---|
  | 3301, 3302 | `exp` |
  | 3303, 3304 | `exp, powC` |
  | 3305, 3306 | `exp, powC, log` |

  None of these seeds was used before. Development used seed 1101 only.

**Survival success:** all six runs return a front (the fit returns and the
front has at least one point), the peak resident memory of each is below
4,096 MB (the larger of the in-process measurement and the parent's
`wait4` measurement), and `stop_reason` is recorded. On macOS the peak
resident size also counts freed memory that malloc keeps for reuse, so it
overstates memory in use; the in-process physical footprint (sampled once
per batch as `peak_memory_mb`, which the 3,500 MB memory stop also uses) is
reported beside it, but the registered criterion is the peak resident size. A run that dies or
exits with an error is a failure; it is not resumed or rerun within the
registered analysis. A memory stop (`stop_reason == "memory"`) counts as
returning a front and is reported.

**Throughput:** the median number of completed batches over the six runs
is at least 1,000, and there is no upward trend after batch 100: per run
with at least 300 batches, `r = mean(last 100 batch seconds) /
mean(seconds of batches 100-199)`; the median `r` is at most 1.10 and no
run has `r > 1.25`.

## No scientific regression (re-run of 0.13.2)

* The registered 0.13.2 compute-matched benchmark (78 data sets: suites a,
  b, c1, c2, d, e seeds 1201-1208, g 1301-1306, h 1401-1424), arms `base`,
  `child131` and `full` with `separable_fix2_arms.py --budget compute`
  (`base` sets the budget of the others, as registered in 0.13.2), on one
  worker beside the survival runs (`separable_fix3_queue.py rerun`).
* Reference: `docs/separable_fix2_runs/compute/` (the 0.13.2 results).
* Per arm (`full`, `child131`) and node cap (60, 100), all 78 data sets:
  `d = E(0.13.3) - E(0.13.2)`, two-sided Wilcoxon signed-rank with the
  0.13.2 rules (`separable_fix2_analysis.test`: `zero_method="wilcox"`, +inf
  ranks above every finite difference, both failed = tie).
* **Within seed noise** if p >= 0.05 in all four tests (no correction:
  a stricter test for a regression). The 0.13.2 primary-1 contrast
  (`full` - `child131`, suites a, b, c1, c2, g, h) is recomputed on the
  re-run and reported beside the 0.13.2 value.

Where a 0.13.3 guard binds (a refused export, a row whose partial count
timed out, the fast node count) the tokens can differ from 0.13.2; where none
binds they are the same (tested). Wall-clock timeouts make both releases
machine dependent; differences are expected to be few.

## Secondary (descriptive, no claim)

* Per survival run: batches, seconds per batch (mean, after batch 100, per
  stage from `history[*]["stage_seconds"]`), the trend ratio, peak RSS and
  its trajectory, `stop_reason`, export refusals by reason, node counts by
  path (fast, SymPy full, SymPy partial), timeouts and stalled rows,
  checkpoint count and seconds, the best front point (score, nodes) and the
  planted node count.
* The dev measurements of Stage 3 (seed 1101), including `cp_refine_every=5`.
* Re-run: share of data sets with identical E per arm and cap.

## Rules fixed in advance

* No seed, grammar or arm is excluded or added after the fact.
* Library defaults and the settings above are not changed after the
  registered runs start. A library bug found during the runs is reported;
  if it is fixed, any affected rerun is labelled post hoc and kept out of the
  registered analysis.
* Failures are reported as failures.

## Pilot (declared)

Before these settings were fixed, on suite-h seed 1101 only (19 x 24 x 23,
coverage 0.64 and 1.0): profiles of batches 0-5, 100-105 and 300-305 of the
`full` arm, runs of up to 600 batches with stage timers and resident-memory
traces, an object census, and runs with `cp_refine_every=5`. They led to the
Stage 3 changes (packed delayed-credit traces, expression recipes, the
stalled-row guard, the fast node count's coverage). Pilot outputs are not part
of any registered analysis.
