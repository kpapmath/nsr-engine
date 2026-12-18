# Changelog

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
