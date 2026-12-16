# Changelog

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
