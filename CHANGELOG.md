# Changelog

## 0.13.6

Real-sized throughput measurements, exact node projection, fewer wasted
fits, inline polish, size caps and gap targets, and printed-precision
formulas. All new options are off by default. With them off, 0.13.5 is
reproduced token for token (the 0.11-0.13.5 golden and reproduction tests
pass unchanged), and every new field is left out of `to_dict` and the
fingerprint at its default. See
[docs/separable_discovery.md](docs/separable_discovery.md#real-sized-throughput-exact-node-projection-fewer-wasted-fits-printed-formulas-0136).

### Added

- `ThroughputConfig.lp_direct`: the step LPs call SciPy's HiGHS wrapper
  directly. The solutions are bitwise `linprog`'s, and each LP is 15-20%
  faster. It needs SciPy's private wrapper (SciPy 1.13; not in 1.17); without
  it the option falls back to `linprog`, with the same results.
- `SeparationConfig.node_projection="exact"`: the sampler's node count is
  corrected with exact partial counts at every `max_nodes // 16` tokens
  and child end. The recorded projection is the exact count of the
  complete tree.
- `ExportableConfig.constant_range`: when the export refuses fitted
  constants for their range, the best earlier exportable SLP iterate is
  used. `ExportableConfig.dead_starts`: a structure whose first start of
  every family is non-finite spends no more starts. `invalid_causes` in
  `discovery_stats_`.
- `RunConfig.inline_polish` / `inline_polish_every`: periodic polish of the
  archive's best point at each size decile and caller cap, within a work
  share.
- `RunConfig.size_caps` / `size_cap_shares`: episodes sampled under caller
  caps, given to the policy as an input, with rewards standardised per
  cap; one archive and front. `SeparationConfig.gap_targets`: a share of
  episodes with node budgets inside the current front's largest gaps.
- `FrontConfig.print_digits` / `print_iterations`: a printed version of
  every returned point (`point.printed`), by sequential rounding with
  refits or plain rounding, whichever is better. It reproduces its stored
  error from its text. `ParetoFront.best(..., use_printed=True)`.
- `discovery_stats_`: export refusals by source
  (`export_refusals_by_source`), child-fit LP counters, the final polish's
  gain per size level (`polish["gains"]`), `size_caps`, `gap_targets`,
  `inline_polish`.
- `tests/test_fix6.py`. Real-sized fixture, profile and diagnostic scripts,
  and the pre-registered benchmark: `examples/separable_fix6_*.py`,
  `docs/separable_fix6_preregistration.md`, `docs/separable_fix6_runs/`.

### Changed

- Timers: `child_lp_seconds` is LP time only (the SLP total is
  `child_slp_seconds`). The child-fit LPs have their own rows
  (`child_fit_lp`, `child_fit`) and are no longer counted under
  `child_search_lp`. The timer table sums to the wall time.

### Fixed

- `front_checks.expression_error` returns `inf` for a formula that is
  non-finite on a fitting row instead of raising. Before, one such rounded
  formula failed the whole fit (found in the benchmark; affects
  `round_digits` and `print_digits`).

### Measured

Pre-registered: 118 runs on a real-sized fixture (6,292 and 13,977 fitting
rows), 30-batch work budgets, 10 seeds per main arm. Two runs failed
because of the bug above and count as failures.

- **Throughput: not met.** About 735 projected batches in 8.5 h on 6,292
  rows (target 1,000) and 1,250 on 13,977 rows (target 600). `lp_direct`
  results were identical to 0.13.5 on 10/10 seeds, but too small a saving
  to show per batch. Per-batch cost grows with the archive (about 33 to 50
  CPU s by batch 70 in development), consistent with the real runs' 62-106
  s.
- **Node projection: not met.** Exact projection raised projected =
  exported from 18% to 51% and cut ">= 10 below" from 27% to 16% (targets
  80% and 5%). The rest is fitted constants that collapse subtrees, which
  no projection can know before the fit. No change in test error.
- **Refusals: not met.** Almost all `serialization_range` refusals come
  from node counts with generic constants, not from fits. `constant_range`
  acts only on the small export share (0.377 to 0.352 per unique).
- **Inline polish: not met.** It takes up almost all of the final
  polish's gain (0.21 to 0.013 in log error), but no test-error gain.
- **Printed formulas: met.** At 4 digits, the printed selection was within
  5% of full precision on 9/10 seeds (all 9 that finished; 10/10 with the
  failed run rerun post hoc after the fix), often slightly better.
- **Size caps: not met; gap targets: a loss.** `size_caps=(60, 100)`: no
  significant change (7/10 wins at cap 60, 3/10 at cap 100). Gap targets
  were worse than both the single run and two dedicated runs (Holm p <=
  0.035). Two dedicated runs did not beat the single run either.
- **Controls** (3 sets): not met at cap 60 for exact projection (3 higher,
  0 lower).

## 0.13.5

Restart on collapse, throughput work, bounded polish, front-aware credit,
edge-aware choice and sequential rounding. All new options are off by
default. With them off, 0.13.4 is reproduced token for token (the
0.11-0.13.4 golden and reproduction tests pass unchanged), and every new
field is left out of `to_dict` and the fingerprint at its default. See
[docs/separable_discovery.md](docs/separable_discovery.md#restart-on-collapse-throughput-front-credit-edge-aware-choice-0135).

### Added

- `RunConfig.restart_on_collapse` (`collapse_window=50`, `collapse_rate=0.02`,
  `max_collapse_restarts=3`): when the rolling new-structure rate stays below
  the rate (after the separation collapse guard's last reset has been
  measured), a fresh policy and generator, seeded from `random_state` and the
  restart count, continue on the remaining budget; the archive, front and
  caches are kept. Reported in `discovery_stats_["collapse_restarts"]`. No
  stop on a flat best score was added (the downstream runs improved after
  plateaus of 3-6 hours).
- `ThroughputConfig.node_oracle`: sign ties in the fast node count are
  decided by SymPy on that sum alone; the counts are SymPy's (no mismatch on
  the fixture corpus), with fewer whole-tree SymPy fallbacks.
- `ThroughputConfig.export_cache`, `child_halving`, `child_warm_rows`
  (measured; not recommended, see the docs), and child-search LP counts
  and seconds in `discovery_stats_["child_lp"]`.
- `RunConfig.bounded_polish`: under `budget_mode="work"` with only a wall
  limit, sampling stops at `1 - polish_reserve` of it and the polish is
  bounded by it; a run ends within the limit plus one batch.
- `SeparationConfig.front_credit_weight`: a training-reward bonus for the
  log improvement of the archive's best error at a structure's own size or
  below. `front_by_size` now also reports size deciles and the best error
  within 0.5 and 0.6 x `max_nodes`.
- `ParetoFront.best(..., criterion="error" | "edge" | "error_then_edge",
  edge_tolerance=...)`; `FrontConfig.edge_levels`; a per-point edge table
  in `front_checks["edge"]["table"]`.
- `FrontConfig.round_method="sequential"`: round one constant at a time and
  refit the rest.
- `tests/test_fix5.py`, the node-count fixture corpus
  `tests/data/fix5_node_corpus.json`, and benchmark files
  `examples/separable_fix5_*.py` with a pre-registration.

### Measured

Pre-registered (98 runs, work budgets; one suite-h data set, seed 5509, was
refused by the generator before fitting and counts as a failure in every
arm):

- **Restart on collapse: met.** On a collapse-prone suite the median share of
  batches with no new structure fell from 67.5% to 20%. *Exploratory:* lower
  test error on 9 and 8 of 10 sets at caps 60 and 100, no losses. It never
  fired on the main suite, so results there are token-identical.
- **Throughput: met only as a projection.** CPU seconds per batch fell by
  10-11% (28.1 to 25.1 on the brief's operators; 13.1 to 11.7). Projected to
  8.5 h on one core: 1,221 and 2,607 batches. The baseline also projects
  above 1,000, so this does not show that 1,000 real batches fit in the
  downstream 8.5-hour runs. SymPy node counts stay at 14-15% of the time
  (target 2%); exports, LPs and the polish are unchanged.
- **Front credit: not met.** No gain at cap 60 (4/4) and 2 wins against 6
  losses at cap 100 (Holm p = 1.0), though the best error within half of
  `max_nodes` improved (0.240 against 0.344).
- **Edge-aware choice:** within 5% it never picked a different point.
- **Rounding:** 19% of front points flagged at 3 digits, so sequential
  rounding was not triggered. Plain 3- and 4-digit rounding did not raise
  the selected formulas' test error.
- Controls: no losses. Recovery 0/10 in every arm. Peak memory at most
  1.1 GB.

## 0.13.4

Throughput, export-first fitting, reproducible budgets, size targets, checks
of returned formulas, and a refit API. All new options are off by default.
With them off, 0.13.3 is reproduced token for token (the 0.13.2/0.13.3 golden
and reproduction tests pass). The 0.11-0.13.2 paths, defaults and saved
configurations are unchanged. See
[docs/separable_discovery.md](docs/separable_discovery.md#throughput-export-first-fitting-size-targets-refit-0134).

### Added

- A per-stage timer table in `discovery_stats_["timers"]` and per batch
  (`history[*]["timers"]`, `history[*]["cpu_seconds"]`); untimed wall time
  under 5% (0.0% in the benchmark).
- `NeuralDiscoveryConfig.throughput` (`ThroughputConfig`): search-time fits
  on a row subset (`fit_rows`), successive halving over each group of fits,
  a bit-exact cache of parameter-free subtrees per fit, and HiGHS presolve
  off (`lp_presolve=False`).
- `RunConfig.workers`: a deterministic process pool for a batch's fits
  (`workers=1` and `2` give the same tokens).
- `RunConfig.budget_mode="work"`: no wall clock inside a batch; the wall
  limit is a safety stop between batches (`stop_reason="wall_safety"`).
  The same seed gives the same front under CPU contention.
- `NeuralDiscoveryConfig.exportable` (`ExportableConfig`): the export guard's
  constant-subtree check before fitting, on every line-search trial and
  after every round, and a cut after K invalid starts per start family.
  Refusals are reported by stage, with time on refused candidates and
  invalid starts per unique structure (`discovery_stats_["refused"]`).
- `SeparationConfig.size_targets`: per-row node budgets as fractions of
  `max_nodes`, a size-conditioned policy and per-level credit.
  `discovery_stats_["front_by_size"]` is reported for every guided fit.
- `NeuralDiscoveryConfig.front` (`FrontConfig`): `edge_check` (a
  leave-edge-out score per front point; with `edge_tiebreak`,
  `ParetoFront.best` uses it only to break ties within 2%) and
  `round_digits` (rounding-robust final constants, flagged when rounding
  costs more than `round_tolerance`).
- `ParetoFront.best(max_nodes=None)`.
- `refit_point` / `NSREngine.refit_point`: every front point stores its
  search record (`provenance["search"]`); a refit uses it by default, and a
  failed export returns the original point flagged instead of raising.
- The CP cache hit rate in `history[*]["child_search"]`.
- `nsr_engine.timers`, `nsr_engine.front_checks`, `nsr_engine.refit`, and
  benchmark files `examples/separable_fix4_*.py` with a pre-registration.

### Measured (pre-registered, 79 runs, 30 batches per run, work budgets)

- Throughput: on the registered benchmark, the median CPU seconds per batch
  fell from 17.5 (0.13.3) to 14.0 (Stages 1-2) and 10.3 (with size
  targets), projecting 1,864 / 2,321 / 3,155 batches in 9 h. On the brief's
  own configuration (`exp, powC, log`, 50 batches) it fell from 109.6 to
  47.1 CPU seconds, about 300 to 690 batches in 9 h: **the 1,000-batch
  target is not met there**. Constant fitting fell from 63% to 25% of the
  time; sampling with its SymPy node counts, exports and child-search LPs
  now dominate.
- Test error: Stages 1-2 show no significant change against 0.13.3 at
  caps 60 and 100 (Holm p = 1.0). **Size targets failed.** At equal batches
  they are significantly worse at cap 100 (+11.3 pp, Holm p = 0.023) and
  not better at cap 60. Recovery was 0/10 in every arm. On the
  non-separable controls, `s12` and `s124` lose more sets than they win at
  cap 100.
- Stage 2: refusals fell 40% (target 90%: not met); time on refused
  candidates is at most 0.7% of wall time (target < 5%: met); invalid
  starts per unique structure went from 3.9 to 2.2. Most refusals come from
  node counts during sampling, not from fitted formulas.
- Peak resident memory under 1 GB in every run.

## 0.13.3

Robustness and throughput for long separation runs. All new options are off
by default. With them off, and wherever a new guard does not bind, 0.13.2 is
reproduced token for token (checked against a fixture made by the 0.13.2
release); the 0.11-0.13.1 paths, defaults and saved configurations are
unchanged. See
[docs/separable_discovery.md](docs/separable_discovery.md#robustness-and-throughput-0133).

### Added

- `NeuralDiscoveryConfig.run` (`RunConfig`): atomic checkpoints
  (`checkpoint_path`, `checkpoint_every`, `checkpoint_minutes`) that do not
  change the RNG stream; `resume_from`, which gives the same tokens as an
  uninterrupted run; `max_memory_mb`, a graceful stop with the current
  front; `debug_export_log`; `budget_mode="operations"` (no wall-clock
  limits on exports and node counts, a 60 s emergency bound only).
- `discovery_stats_` reports `stop_reason`, `peak_rss_mb`,
  `peak_memory_mb` and `export_refusals` by reason; `history[*]` carries
  `stage_seconds`, `memory_mb` and, when non-zero, `export_refusals`.
- `nsr_engine.fast_nodes`: exported node counts without SymPy (SymPy
  fallback for unmodelled constructs; about 78% of a 1,800-tree corpus,
  median 0.09 ms against 1.2 ms), with a bounded LRU cache. Checked against
  SymPy on the node-budget tests and 10,000 policy-sampled trees.
- `SeparationConfig.cp_refine_every` (default 1): refine new CP
  decompositions only every k batches.
- `nsr_engine.export_guard`, `nsr_engine.run_state`.
- Benchmark files: `examples/separable_fix3_*.py` and the pre-registration
  `docs/separable_fix3_preregistration.md` with hashes.

### Fixed

- Export could allocate tens of gigabytes in mpmath (a large constant in an
  `exp` or a power) where the time budget could not interrupt it. Constant
  subtrees are now evaluated in float64 first, and SymPy numbers are bounded
  in magnitude (2^1100) and precision (256 bits); out-of-range values are
  refused (`serialization_range`, `constant_subtree_nonfinite`). One tree of
  the 0.13.2 golden corpus is refused for this reason.
- Memory that grew with the batch index: delayed-credit traces are stored
  packed, and search points keep exported text instead of SymPy
  expressions (the front's expressions are rebuilt, identical).
- A sampler row whose partial node count timed out is not counted again in
  the same batch.

### Results

Pre-registered (`docs/separable_fix3_preregistration.md`; runs in
`docs/separable_fix3_runs/`):

- **Survival: success.** 6/6 runs of the `full` arm returned a front after
  9 h (`stop_reason="wall_time"`), peak RSS 2,107-3,147 MB (< 4,096), peak
  physical footprint 534-626 MB. No run died; no memory stop.
- **Throughput: failure.** Median 193.5 batches in 9 h (registered: >= 1,000):
  72-80 s per batch with `exp`, 150-191 s with `powC`. Only the two `exp`
  runs reached 300 batches; their trend ratios are 1.11 and 0.99, while the
  four `powC` runs slowed visibly (seed 3304: 97 s per batch over batches
  0-49, 214 s over 150-191). Measured from `history[*].stage_seconds`
  afterwards: the policy comes to separate most structures (separation
  rate 0.12-0.17 rising to 0.60-0.89; 5-14 times the child searches and
  minimax fits per batch), and the stage-2 promotion during training
  scales with the size of the cache.
- **No regression: within seed noise.** Re-run of the 0.13.2 compute
  benchmark, 78 data sets: `full` identical on 68, `child131` on 77; all
  four Wilcoxon tests p >= 0.24.

## 0.13.2

All new options are off by default. With them off, 0.13.1 is reproduced
token for token (checked against a fixture made by the 0.13.1 release), and
the 0.11/0.12/0.13.0 paths, defaults and saved configurations are unchanged.
See [docs/separable_discovery.md](docs/separable_discovery.md#large-separations-0132).

### Added

- Node-aware budgets (`SeparationConfig.node_budget`): a per-grammar cost
  model measured on the export itself (`nsr_engine.node_cost`; root and
  per-(parent, argument) costs, separation skeletons in context, folding of
  constant subtrees), a running projection of exported nodes with exact
  corrections near a limit, node masks on tokens, LOG/SEPARATE, the rank,
  grouping and budget heads, `min_child_room` and child-search clones, node
  rooms per child, and a config check in nodes. Projected against exported
  nodes is reported in `discovery_stats_["nodes"]`.
- Delayed credit (`delayed_credit_weight`, `delayed_credit_decay`,
  `ProgressiveConfig.train_promote_every`): stage-2 promotions during
  training whose reward gains are credited to the sampling trace (exact
  replay, batch-age weighting) and offered to the replay buffer.
- `ProgressiveConfig.screen_per_constant`: screen iterations and the
  least-squares proposal grow with the number of free constants.
- `vp_all`: a minimax LP start for the outer offset and scales of every
  separation (log root against `ln |y|`, otherwise `y` with the objective's
  denominators; affinity checked numerically).
- `rank_baseline`: REINFORCE baselines per (LOG, rank, groups) for tokens
  and per LOG choice for the separation heads.
- Collapse guard options: `collapse_cooldown`, `collapse_per_head` (restart
  only heads below the entropy floor), `collapse_give_up`; restart events
  with cause and effect in `discovery_stats_["head_restart_events"]`.
- Cache options: `child_cache_offer_prob`, `child_cache_no_repeat` (a cached
  child is never forced where it would rebuild a selected structure);
  offers, wins and withheld duplicates reported.
- `log_evidence`: the LOG logit sees the best Stage-1 errors in `ln y` and in
  `y` (learned, zero-initialized); `Analysis.y_table` computes the y-space
  table lazily.
- Child quality: `child_select` (loss, then exported nodes and/or a
  rounding-robust loss, with `child_select_tolerance`), `child_constant_guard`,
  `child_dedupe`; the selection is recorded in provenance.
- `cp_refine_method="structured"`: Levenberg-Marquardt on the CP normal
  equations without a dense Jacobian (about 15x faster on 19 x 24 x 23
  grids).
- Benchmark files: `examples/separable_fix2_*.py` (suite h: planted
  rank-3 log-separable targets that fit a 60- or 100-node cap),
  `examples/separable_node_budget.py`, and the pre-registration
  `docs/separable_fix2_preregistration.md` with hashes.

### Fixed

- A numerical failure (`LinAlgError` and similar, or non-finite factors)
  in Stage 1, CP-ALS, `cp_refine` or a re-solve now fails that table cell or
  separation instead of the fit. Counted in
  `discovery_stats_["separation_counters"]["numeric_failures"]`.
- Infinite Stage-1 table cells are ignored by the rank and grouping head
  features.

### Results

The pre-registered benchmark (78 data sets, seven arms, compute-matched;
`docs/separable_fix2_preregistration.md`) is **not a success**:

- `full` (Stages 1-5) against the 0.13.1 child-search arm ties at both node
  caps: median paired difference -2.3 pp at cap 60 and +0.5 pp at cap 100
  (p = 0.73 and 0.76, 62 pairs). No arm recovered any of the 8 noise-free
  planted suite-h targets (E <= 1e-4), the oracle arm included.
- Node budgets worked as intended: no separated structure was rejected at
  the node cap (node-cap rejections of all structures 35% -> 11%; valid
  fraction on planted suites 0.47 -> 0.65), but the selected models were not
  more accurate.
- The trained policy still ties the untrained one (-0.3 pp, p = 0.33 and
  0.36). Under compute matching the arms ran a median of 3-5 batches.
- `cp_refine` time per fit fell from 32 s to 2.4 s; batches are still
  slower than 0.13.1 (24.6 s against 21.4 s), mostly SymPy node corrections
  and larger screens. In the wall-matched secondary (6 data sets) `full` and
  `child131` tie 3-3; `child131` overran its wall budget on two large grids.

- The planted-recovery test (19 x 24 x 23 grids, oracle rank and grouping,
  `max_nodes=100`) recovered 0 of 5 seeds (best E 0.054-0.21); it is marked
  as an expected failure with the measured rate.

## 0.13.1

All new options are off by default. With them off, 0.13.0 is reproduced
token for token (checked against a fixture made by the 0.13.0 release), and
the 0.11/0.12 search paths, defaults and saved configurations are unchanged.
See [docs/separable_discovery.md](docs/separable_discovery.md#child-search-and-fixes-0131).

### Added

- Child search (`SeparationConfig.child_search`): every child of an
  outermost separation is sampled K times from the same policy state (clone
  rows); the candidate with the lowest loss on its CP target is kept (ties:
  fewer tokens). FORK/JOIN decisions in the trace keep replay, `subset` and
  `merge` exact. The policy gradient flows through the chosen child; an
  optional child-level credit (`child_credit_weight`) trains on every
  candidate with the reward `-log(1e-12 + loss)` and a baseline per (depth,
  group size).
- A fit-wide child cache keyed by (target, group, room) that offers cached
  children again as forced candidates; `min_child_room`, which masks ranks,
  groupings and splits that starve a child (bindings reported); a greedy
  budget option; longer child fits with a free outer scale; child R² and
  maximum error in `provenance["sampled"]`.
- `separable.cp_refine` (`cp_refine_iterations`): joint trust-region
  refinement of a CP decomposition. CP-ALS stalls on exact but
  ill-conditioned rank-3 tensors; on planted 12³ grids the refinement reached
  machine precision where 3,000 ALS sweeps stopped near 2e-3.
- Safe starts (`DomainConfig.safe_starts`): finite starts for nested
  `exp`/`pow`, an LP solve of the outer affine constants, and shrunk default
  starts. Invalid starts are reported by family in
  `discovery_stats_["start_families"]`.
- `failed_child_fallback`: a failed child gets a safe start and its rank term
  a zero scale, so the joint fit starts finite.
- `DomainConfig.stable_export`: export settles SymPy's re-printing to a fixed
  point instead of rejecting it; value-parity tolerances are unchanged.
- Search health: per-head entropy per batch, an entropy floor, a collapse
  guard that restarts the separation heads, a training-only `training_reward`
  (`"log_ratio"`, `"smooth"`), a polish reserve
  (`ProgressiveConfig.polish_reserve`) and a re-solve cache.
- `discovery_stats_["separated"]`, `["child_losses"]`, `["polish"]` and
  `["export_resettled"]`.
- Suite g (planted rank-3 log-separable targets), the six-arm benchmark
  `examples/separable_fix_arms.py`, its analysis and diagnostics, and the
  pre-registration `docs/separable_fix_preregistration.md`.

### Measured

Pre-registered (`docs/separable_fix_preregistration.md`), 150 synthetic data
sets, six arms, compute-matched. **The registered success criterion was not
met.**

- Primary 1 (positive): `child` beats 0.13.0 separation on suites a-c2 and g,
  median −10.2 pp at cap 60 (89/21, Holm p = 1.3e-11) and −17.8 pp at cap 100
  (105/5, p = 1.1e-18), with no loss on the non-separable controls.
- Primary 2 (failed): no arm recovered any noise-free planted target
  (E ≤ 1e-4): 0/10 for every arm, the oracle arm included.
- Learning adds nothing: `child` ties `child_frozen` (untrained policy),
  median Δ 0.0 pp at both caps (p = 0.25, 0.46). The gain comes from child
  search itself (−7.8/−11.5 pp over the Stage 2-4 fixes alone, which give
  −2.7/−3.2 pp).
- Median child loss 1.31 → 0.45; separated export rejections 38% → 10%;
  valid fraction on planted suites 0.39 → 0.48 (below the 0.5 gate);
  time per batch 9.3 s → 19.1 s.
- Wall-matched secondary: `child` still beats 0.13.0 separation, −7.4 pp at
  cap 60 (74/36, p = 9e-5) and −13.3 pp at cap 100 (86/24, p = 1.3e-12), but
  shows no gain on suites b and g at cap 60.

## 0.13.0

### Added

- Learned separable decomposition: an opt-in `separation` section of
  `NeuralDiscoveryConfig` (`SeparationConfig`, off by default). See
  [docs/separable_discovery.md](docs/separable_discovery.md).
  - LOG_ROOT: the hierarchical controller may model `ln y` at the root
    (exported as `exp(child)`). The child is fitted to `ln y` by absolute
    minimax, and candidates are always scored on `y`.
  - SEPARATE, with learned rank, grouping and budget heads: a slot becomes
    `C0 + sum_r C_r prod_g child_{r,g}`, and each child is masked to the
    variables of its group.
  - Child targets come from masked CP-ALS of the slot target. The fitted
    children are span-constrained when the remaining factors are re-solved
    (sequential replacement).
  - The joint relative minimax fit is warm-started from the children's
    constants. The outer offset and scales get an exact LP (variable
    projection) start under a log root.
  - Every new decision, mask and head input is in the stored trace, so
    replay, `subset` and `merge` stay exact.
- `nsr_engine.separable`, the training-only Stage-1 analysis:
  - grid detection with coverage and duplicate-noise reports;
  - a K-fold-smoothed thin-plate RBF surrogate for scattered rows, used for
    child targets only;
  - masked CP-ALS with EM imputation, line search, seeded starts, Lawson
    minimax reweighting and span constraints, solved by normal equations;
  - a canonical gauge.

  The report is in `discovery_stats_["separability"]`.
- Separation work is counted as `separation_evaluations` and enters solver
  work and compute matching. `provenance["sampled"]` records the separation
  decisions behind a structure.
- `fit` raises a clear configuration error when SEPARATE cannot reach a full
  tree: `max_len < 0.8 max_nodes` or a free-constant cap below
  `0.35 max_nodes`.
- `examples/separable_discovery.py`.
- The pre-registered five-arm benchmark: `examples/separable_arms.py`, with
  isolated generators in `examples/separable_generators.py` and the analysis
  in `examples/separable_analysis.py`.

- Targets of any sign for `score_metric="max_abs_relative"`, through new
  engine parameters `error_mode` (`"relative"` by default, `"stabilized"`,
  `"absolute"`) and `error_floor`.
  - The relative objective now accepts nonzero targets of either sign, with
    `E = max|ŷ/y − 1|`.
  - Targets containing zeros need `"stabilized"`
    (`d = max(|y|, error_floor)`) or `"absolute"`.
  - Constant fitting, progressive problems, rewards, export scores, recorder
    replay and every separation fit use the selected objective. For
    positive relative targets the residuals are bitwise unchanged.
  - LOG_ROOT is offered only for one-signed targets: `exp(child)` on
    `ln y`, or `-exp(child)` on `ln(−y)`. It is masked for mixed signs and
    zeros.
  - Targets without a common sign are decomposed directly in `y`.
  - A separation of the root `y` tensor weights CP-ALS cells by the
    objective's denominators. `cp_als` has a new `scale` argument for this.
  - `tests/test_signed_targets.py` covers these cases, and
    `examples/signed_targets_benchmark.py` is an exploratory benchmark on
    positive, negative, mixed-sign and zero-containing targets.

### Changed

- Negative targets are accepted under `max_abs_relative` instead of
  raising. Zeros and nonfinite targets still raise, with a message naming
  `error_mode`.
- Direct separation of `y`, without LOG, now minimizes the objective's
  weighted error instead of the unweighted absolute error. This changes
  the separation code after the pre-registered run started. The registered
  benchmark uses the code hashed before this change.
- Nothing else changes when `separation` is off. The sampler reproduces 0.12.0 token for
  token, which a golden fixture tests. A default separation section is left
  out of `NeuralDiscoveryConfig.to_dict()`, so 0.12 config fingerprints are
  unchanged.

## 0.12.0

### Added

- `NSREngine(neural_config=...)` with a typed `NeuralDiscoveryConfig`
  (`nsr_engine.neural_config`). Every section is off by default, and
  `neural_config=None` keeps the 0.11.0 search. See
  [docs/neural_upgrade.md](docs/neural_upgrade.md).
- Candidate recorder (JSON lines, bounded, no raw rows by default) with
  data and config fingerprints and deterministic replay, for the baseline
  and the new search.
- `examples/neural_diagnostic.py`: paired refits of newly sampled
  structures on identical rows to separate structure quality from fitting
  quality.
- Progressive coefficient fitting: resumable minimax SLP states with
  separate iteration, residual, Jacobian and LP counts; data-scaled and
  least-squares proposals ranked by actual maximum relative error;
  promotion of low-error, size-diverse and random candidates before
  pruning; caps on solver work and wall time.
- Interval and sign reasoning (`nsr_engine.domain`) for generation masks
  and pre-fit rejection of provably invalid trees, data-scaled starts,
  constant-column masking and optional power-of-two normalization inlined
  into the exported expression.
- Collapse diagnostics, adaptive entropy with hysteresis, a capped
  novelty bonus, a diverse elite replay buffer trained by a separate
  imitation loss, policy restarts and a depth curriculum.
- A Deep Sets dataset encoder conditioning controller and decoder, and an
  optional synthetic pretraining runner (`python -m nsr_engine.pretrain`).
- Learned numerical decomposition for the hierarchical controller.
- `examples/neural_arms.py`: a seven-arm benchmark with matched-attempt and
  matched-compute modes, a held-out input stress split and a CSV runner.

### Changed

- Removed the deprecated `--max-free-consts` alias. Use
  `--refine-max-free-consts` for refinement and `--search-max-free-consts`
  for search.
- The candidate filter runs once per distinct expression per batch.
  Repeated draws still contribute their full weight to training.
- Pareto filtering now scans the best scores by complexity and retains
  tied points in input order.
- Validation uses slices for contiguous windows and a reusable training
  mask for K-fold splits. Splits reject mismatched feature and target lengths.
- `fit_relative` also counts `residual_evaluations` and
  `jacobian_evaluations` in `FitStats.extra`. Fits are unchanged.

### Fixed

- Search discards non-finite scores before adding expressions to the
  candidate pool or priority queue. This can change the front when
  extreme predictions overflow an affine fit.
- Weighted constant screening skips starts with no positive weight
  on the rows where the expression is defined.
- Fixed-constant in-memory scoring and CLI refinement now honor
  `metric_q` for the `lp` metric. Scores and rankings may change when
  the exponent differs from 8.
- The CLI now runs layer 2 only with `--constant-opt`. Previously, the
  engine also refined each front internally, even with `--no-constant-opt`.
  This can change CLI results. The Python API defaults are unchanged.
- Exporting a candidate with relative-error scoring could hang without
  limit. Fitted constants such as `exp(c)` with a huge `c` fold into one
  SymPy literal (for example `9.8e+862533707692`), and parsing that
  literal runs in C code the 2-second export budget cannot interrupt.
  Literals outside float64 range are now rejected as
  `serialization_range` before parsing. This affected the 0.11.0 search
  as well as the new one.
- The minimax constant fit could also hang without limit: SciPy's HiGHS
  solver had no time limit and looped on one badly scaled LP, in the
  0.11.0 search (one LP with columns scaled up to 1e12 ran 36,000+
  simplex iterations). Each LP is now capped at 10,000 iterations, a
  deterministic limit; normal LPs here take at most 34. A capped LP counts
  as a solver failure. A 60-second wall-clock limit remains as a backstop.

## 0.11.0

### Added

- Opt-in neural discovery for strictly positive targets. Use
  `score_metric="max_abs_relative"` with either the flat GRU or
  `discovery_mode="hierarchical"` for learned subtree delegation.
- Relative minimax constant fitting with `constant_fit="relative_slp"`,
  separate construction and exported node limits, and per-point provenance.
  This path supports in-memory CPU fits with free constants, standardization
  disabled, no affine reward and no boosting. Install `nsr-engine[refine]`.
- A runnable example and a four-arm comparison of policy training,
  hierarchy and coefficient fitting in `examples/neural_study.py`.

### Fixed

- In-memory and streaming `max_rel` now compute the prediction-to-target
  ratio for log targets. The previous inverted ratio could change rankings.

## 0.10.1

### Fixed

- Fresh installs on Intel macOS could not fit. pip paired torch 2.2.2, the last
  Intel-macOS torch build, which was compiled against NumPy 1.x, with NumPy 2,
  and every fit failed with `RuntimeError: Numpy is not available`. On that
  platform the package now requires `numpy<2`. Other platforms are unchanged.

## 0.10.0

Every new option is off by default, and the defaults reproduce the 0.9 front
exactly. A stored reference front, `tests/data/default_front.json`, checks
this.

### Added

- **Free constants.** `const_mode="free"` or `"both"` adds a placeholder `C`.
  Its values are fitted per candidate during the search, by Levenberg–Marquardt
  with variable projection and analytic Jacobians. Fits are cached per sequence
  and per boosting round, refitted on all rows at exact scoring, and written
  into the printed equation (`ParetoPoint.theta`, `n_free_consts`).
  Constant-only subtrees are pruned from the grammar.
- **Powers.** The `pow` binary op, and the `powC` (`|a|^C`) and `expC`
  (`exp(C*a)`) unary ops; `pow_domain` chooses `"abs"` or `"positive"`.
- **Templates.** `template="C*log(x2 + C) + G1(x1, x3)"`: fixed skeleton,
  free constants, holes the policy fills (optionally restricted to some
  variables).
- **Multiplicative boosting.** `boost_mode="multiplicative"` fits on the
  ratio, weighted by `ŷ²`, with joint product polishing.
  `boost_mode="log_multiplicative"` boosts on `log|y|`. A new term selection,
  `boosting_term_selection="univariate"`, takes one-variable terms.
- **Metrics.** `minimax`, `lp` (with `metric_q`) and `max_rel`, plus
  `register_metric(name, fn, scale_fn)`.
- **Hooks.** `evaluator=` (`nsr_engine.PrefixEvaluator`), `on_iteration=` and
  `candidate_filter=`: supported replacements for monkeypatching private
  functions.
- **Search options.** `diversity_bonus` and `min_len` (boosting rounds 2 and
  later).
- **`fit(X, y, sample_weight=...)`.**
- **CLI flags** for all of the above: `--const-mode`, `--template`,
  `--boost-mode`, `--metric-q`, `--pow-domain`, …

### Changed

- `--max-free-consts` is renamed `--refine-max-free-consts` (engine:
  `refine_max_free_consts`), to separate it from the new
  `search_max_free_consts`. The old flag still works, with a deprecation
  warning.
- The cache format is now version 4: it stores fitted constants and the
  constant mode. Free-mode runs ignore version 3 caches; fixed-mode runs still
  read them.
- The new metrics live in separate tuples (`_EXTRA_SCORE_METRICS`,
  `_EXTRA_RESIDUAL_METRICS`). Code that patched `_SCORE_METRICS` or
  `_metric_from_residuals` to add its own metrics keeps working.

### Measured

Benchmark: original suite plus the constants tier, 3 seeds, test R² ≥ 0.999
counts as recovery.

| Configuration | Recovered | Wall time vs fixed |
|---|---|---|
| fixed | 30/42 | 1× |
| `const_mode="free"` | 35/42 | 2.34× |
| free with `pow`, `powC`, `expC` | 31/42 | 6.5× |

Paired by equation and seed, free alone succeeds 7 times and fixed alone 2
(sign test p = 0.18): a consistent direction, not yet a significant one.
