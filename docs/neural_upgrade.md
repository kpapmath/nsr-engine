# Neural discovery options (0.12.0)

These options extend the [0.11.0 neural discovery path](neural_discovery.md).
All are off by default. `neural_config=None` runs the 0.11.0 search
unchanged, and so does a config with no section enabled (only the
recorder may be on). Each stage can be switched on alone.

The neural policy remains the only source of new structures. Solvers only
fit constants. Nothing in the library encodes a target equation, a node
threshold other than the caller's `max_nodes`, an error threshold, column
names or input identities. There are no templates, enumerated formula
families, evolutionary operators or external archives.

```python
from nsr_engine import NSREngine
from nsr_engine.neural_config import enable

config = enable(
    "recorder", "progressive", "domain", "exploration", "context", "decomposition",
    recorder=dict(path="candidates.jsonl"),
    progressive=dict(stage_iterations=(10, 30, 100), max_solver_evaluations=500_000,
                     max_wall_seconds=3600),
)
engine = NSREngine(
    discovery_mode="hierarchical", score_metric="max_abs_relative",
    constant_fit="relative_slp", const_mode="free", standardize=False,
    affine_reward=False, boosting=False, max_nodes=59, max_len=21,
    search_max_free_consts=16, refine_max_free_consts=16,
    unique_budget=600, max_attempts=3000, n_iters=3000, neural_config=config,
)
front = engine.fit(X_train, y_train)            # training rows only
if not front:
    raise RuntimeError(front.empty_reason)       # explains why nothing fit
print(engine.discovery_report_)                  # config, budgets, actual work
```

`enable("progressive")` turns on one section. `enable(..., domain=dict(...))`
overrides fields of a section. `NeuralDiscoveryConfig.from_dict` and
`to_dict` round-trip the JSON form, and `NSREngine(neural_config={...})`
accepts the dict. [examples/neural_upgrade.py](../examples/neural_upgrade.py)
runs every option, selects a validation winner, replays the records and
fits the baseline.

## Stage 1: candidate recorder and paired diagnostic

`RecorderConfig(enabled=True, path=..., max_records=20000)` writes JSON
lines before Pareto pruning, for the baseline and the guided search. The
header holds the feature order, column names, a SHA-256 fingerprint of
the fitting rows, the config and its fingerprint, the seed, scales and
solver settings. Each record has the complete prefix, the structural
fingerprint, constant slots, starts, fitted parameters, screening loss,
nodes, solver work, failure reason, seconds and stage (`screen`, `full`,
`promotionK`). Rejected candidates are recorded too. Raw observations are
stored only with `store_rows=True`. Records past the bound are counted as
dropped.

`nsr_engine.recorder.replay(records, X, y, header=header)` re-evaluates
recorded constants. It refuses data whose fingerprint differs. Replay of
the same rows reproduces every recorded screening loss exactly in the
tests and the example.

`examples/neural_diagnostic.py` samples new prefixes from a frozen 0.11.0
hierarchical policy, without replacement by canonical structure, until it
has the target number of valid unique structures. Each is screened as
0.11.0 screens it, which decides the 0.11.0 archive. The same structures
are then refitted on identical fitting rows with larger budgets by the
frozen solver (`max_nfev` 13, 30, 100, 300) and by the progressive solver
(cumulative 2, 10, 30, 100 iterations, resumed rather than restarted). The
report gives achieved counts and shortfalls, loss quantiles, Spearman
correlation between screen and reference losses, top-decile recall,
improvement by screening decile, best loss per size band, front sizes,
recovered winners (on the reference front but not the screened front,
and how many the archive had discarded), solver work and seconds. Start
failures are refitted separately with data-scaled starts. Proven domain
failures are reported apart from optimizer failures. `--smoke` runs in a
few seconds. `--replay records.jsonl --csv data.csv --target y` checks a
recording against a CSV.

## Stage 2: progressive fitting before pruning

`ProgressiveConfig` replaces the single cheap screen followed by an
archive-only refit. One iteration is one Jacobian evaluation, the LP
solves of one step (constraint generation may need several) and a
backtracking line search on residual-only evaluations. `FitStats.extra`
reports `iterations`, `residual_evaluations`, `jacobian_evaluations`,
`lp_calls`, `ls_calls`, `invalid_starts`, `solver_failures`,
`deadline_exits` and `decomposition_evaluations` separately. Solver work
is residual plus Jacobian plus auxiliary evaluations. A 0.11.0
evaluation counts as one of each. Structurally affine parameters still
go to the direct minimax LP.

* New structures get `screen_iterations` (default 2). Starts are ranked by
  actual maximum relative error. The relative least-squares initializer
  proposes one more start, ranked the same way. The best `multistart`
  starts are refined. The 0.11.0 starts are always included.
* Promotions resume the stored `FitState` (constants, trust radius,
  iterations, convergence) from the best feasible incumbent. A fit never
  returns a worse loss than its incumbent, including on solver failure,
  deadline or budget exhaustion. A structure that later exports
  differently keeps its previous point.
* Within each batch, `stage_fractions[0]` of the new valid structures (at
  least `stage_min[0]`) receive `stage_iterations[0]` more iterations
  before the policy update. The remaining stages run after the search on
  shrinking subsets of all valid structures. Selection mixes the lowest
  errors, one structure per size band in turn (`diverse_fraction`) and a
  seeded random draw (`exploration_fraction`). Converged and
  parameter-free structures are skipped. Final Pareto pruning happens
  only after the last stage.
* Rewards are computed once per sample, after that batch's promotion.
  Later promotions never rewrite rewards already used. A repeat sample of
  a structure is rewarded with the loss known at that time.
* Entries are cached per fit by prefix. Data and solver settings are
  fixed within a fit and recorded in the report. Each entry stores its
  achieved iterations, so a cheap result can be promoted later.
* `max_solver_evaluations` and `max_wall_seconds` are checked before each
  batch and each promotion, and the deadline also inside the iteration
  loop. A batch that starts within budget is finished, so work can exceed
  the cap by at most one batch.
* Every finalist is scored on every fitting row. Nonfinite rows make a
  constant vector infeasible rather than being dropped.

## Stage 3: domains and initialization

`DomainConfig` propagates signs and intervals through partial and complete
trees in `nsr_engine.domain`. A parameter-free subtree is evaluated exactly
on the training rows with the operator semantics of the compiled
evaluator. A subtree with free parameters gets a bound valid for every
parameter value. Statuses are `invalid` (some row is nonfinite for every
parameter value, such as a parameter-free denominator that is zero on a
row), `uncertain` (some values may fail, such as `C / (x + C)`) and
`safe`. A denominator interval that contains zero is only uncertain.
`exp`, `sinh`, `cosh`, `cube`, `square`, `tan`, `reciprocal`, `/` and
`pow`/`powC` (including `nan ** 0 = 1`) follow the existing semantics.

* `generation_masks` removes a leaf whose placement would complete a
  provably invalid subtree. If every leaf would, the sample is left alone
  and counted as unavoidable. Masks are stored in the trace, so replay
  and log-probabilities stay exact.
* `prefit_check` rejects completed invalid trees before fitting.
  Uncertain trees are kept: constrained starts and the all-row runtime
  check decide.
* `scaled_starts` adds deterministic starts from training ranges and
  robust scales by parameter role (additive offsets, coefficients,
  exponential rates, powers), with several sign patterns. A structure
  whose default starts are all nonfinite but whose scaled start succeeds
  is counted in `recovered_starts`.
* Zero inputs are handled by the exact domain checks. Constant training
  columns are masked from generation (`drop_constant_features`). The
  training profile is in `discovery_stats_["profile"]`.
* `normalize=True` divides features and the target by powers of two
  internally, so the inverse is exact in float64. The inverse scales are
  written into the exported expression, nodes are counted again on the
  final tree and the cap is applied to that count.

Rejections are reported per stage and reason in
`discovery_stats_["rejections"]` (`generation`, `prefit`, `fit`,
`export`, `promotion`).

## Stage 4: exploration and collapse

`ExplorationConfig` logs, per batch, the distinct-prefix rate, the
distinct- and new-structure rates (canonical fingerprints: commutative
children sorted, constants ignored, variables and operand order kept;
16 hex digits), valid fraction, operator entropy in bits, delegation and
decomposition frequencies, gradient norms per module, size quartiles,
entropy weight, mean novelty and replay size.

* Adaptive entropy raises the weight by `entropy_factor` when the rolling
  new-structure rate falls below `low_novelty` and lowers it above
  `high_novelty`, within `[entropy_min, entropy_max]`. Between the two
  thresholds it holds.
* The training reward is
  `-log(epsilon + E) - lambda * exported_nodes + novelty_weight * novelty`
  with `novelty = min(novelty_cap, 1 / sqrt(times seen))`. Novelty and
  entropy never enter the front, which ranks by `E` and size.
* The replay buffer keeps one trajectory per structure, at most
  `replay_per_band` per size band and `replay_size` in all. Its complete
  controller and decoder decisions and masks are replayed as a separate
  imitation loss weighted by `replay_weight`. They are never added to the
  on-policy batch.
* `restarts` splits the budget across independently initialized
  policies that share the candidate cache. `curriculum` raises the depth
  limit from `curriculum_start_depth` to `max_depth` over each restart and
  samples with the full depth with probability
  `curriculum_full_probability`.

## Stage 5: dataset context

`ContextConfig` adds a Deep Sets encoder (`nsr_engine.dataset_encoder`).
Each (row, feature) cell of a seeded row sample (all rows up to
`max_rows`) is encoded with the robustly standardized feature and log
target, then mean-pooled over rows. Per-feature statistics (quantiles,
scale, zero fraction, constant flag, sign balance, rank and log
correlations, pairwise interaction summaries) are joined with validity
masks. Features are mean-pooled into a dataset context. Memory is linear
in rows and quadratic only in features. The context sets the initial
states and adds logit biases for the controller and decoder. Variable
tokens get feature-specific embeddings and a query-key score, so the
policy handles any feature count. Tests check row-permutation invariance
on a fixed row set, consistent feature relabelling, finite output with
constant features, context-dependent logits and gradients into the
encoder. `context.enabled=False` is the context-free ablation.

Trained inside one fit, the encoder only adapts the policy to that data
set. Transferable priors require training across many data sets.
`python -m nsr_engine.pretrain --smoke --output ckpt.pt` trains on random
valid trees with random constants and numerical domains by supervised
imitation, separating training and evaluation tasks by canonical structure
and recording seeds and the split rule. It also trains a context-free
model for comparison. `ContextConfig(pretrained="ckpt.pt")` loads matching
weights by token name. Pretraining is off by default. The smoke run checks
the mechanics only. Its held-out likelihood with and without context was
about the same (10.37 and 10.32 nats), so it shows no transfer.

## Stage 6: numerical decomposition

`DecompositionConfig` gives the hierarchical controller extra actions
`DECOMPOSE(op, split)` for `op` among `+ - * /` that are also in
`binary_ops`. Direct generation through DEFER and ordinary operators
stays available at every slot. The operator becomes a node. The first
child receives `split` of the remaining token budget. Both children start
as controller slots, which delegate to the decoder or decompose further;
there is no fixed skeleton. A decomposition is offered only where the slot
has a defined target: the root (`y`) or the second child of an earlier
decomposition.

When the first child `g` is complete, its constants are fitted to the
parent target `t` with the stable loss `(g - t) / (|t| + median|t|)`. The
second child's provisional target is `t - g` for `+`, `g - t` for `-`,
`t / g` for `*` (only if `g` is nonzero on every row) and `g / t` for `/`
(offered only if `t` is nonzero on every row). Otherwise the target is
marked undefined and deeper decompositions there are masked. Targets may
be negative or zero. They feed only the conditioning summaries (sign
balance, zero fraction, quantiles, scale ratio, correlation with each
feature), never the positive-target solver, and no rows are dropped. The
summaries condition every decision in the second child. The fitted
constants of `g` seed one start of the joint fit, which always fits the
complete expression against the original `y`. The policy is credited with
that loss. Tests check that the conditioning changes second-child logits
and that both children's decisions and the conditioning layers receive
gradients. With decomposition off the sampler reproduces the 0.11.0
hierarchy token for token.

## Benchmarks

`examples/neural_arms.py` runs seven arms with paired seeds, splits,
operator vocabulary, node cap (59 by default) and budgets: the 0.11.0
baseline, then progressive fitting, domain checks and initialization,
exploration, dataset context and decomposition, each added to the
previous arm, and a frozen-policy control with arm 6's solver and grammar.
`--budget attempts` matches unique prefixes and attempts.
`--budget compute` gives arms 2–7 the solver work arm 1 used on the same
seed, with a looser attempt ceiling. `--split stress` holds out the 20% of
input groups farthest from the training centre. `--csv data.csv
--features a b --target y --group run` runs on a CSV, and identical input
vectors or group values never straddle splits. The validation winner (E,
then size, then mean absolute relative error) is frozen before test labels
are read. Each run's JSON has the settings, versions, split indices,
expressions, constants, rejection reasons, solver counts, diversity
metrics and test metrics: maximum and mean absolute relative error, R²
and worst signed error. Summaries give the median, the worst seed and the
paired differences from the baseline, with incomplete runs counted.

## Measured results

All runs used CPU, one torch thread, Python 3.12, torch 2.2.2 and NumPy
1.26 on an Intel Mac. They use the synthetic `wave` and `surface` targets
(640 rows, two inputs). Test labels never entered fitting, normalization,
profiling, replay or selection.

### Diagnostic (stage 1)

Run with `python examples/neural_diagnostic.py` (full mode, seeds 11, 23,
37, 400 rows). Results are in
[neural_diagnostic_full.json](neural_diagnostic_full.json). Every run
reached the target: 300 to 319 valid unique structures from 352 to 384
attempts. The policy was frozen throughout. Losses are training maxima of
`|prediction / y - 1|`.

| Data | Seed | Best at 0.11.0 screen | Best after any refit | Spearman screen vs best | Top-decile recall | New front members (all discarded by the archive) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| wave | 11 | 32.55% | 9.86% | 0.83 | 0.53 | 3 |
| wave | 23 | 22.41% | 22.22% | 0.79 | 0.55 | 5 |
| wave | 37 | 35.64% | 23.99% | 0.88 | 0.80 | 4 |
| surface | 11 | 31.96% | 14.88% | 0.84 | 0.60 | 4 |
| surface | 23 | 29.35% | 27.37% | 0.80 | 0.58 | 5 |
| surface | 37 | 36.30% | 30.77% | 0.87 | 0.77 | 3 |

* About 72–78% of structures improve with more budget, but the median
  improvement is only 0.1–1.4 percentage points. The gains are
  concentrated in a few structures. In every seed, every structure that
  entered the best-loss front only after refitting had already been
  discarded by the 0.11.0 archive, which keeps 2–4 points before refit.
* At 100 cumulative iterations the progressive solver matched the
  best-by-size-band losses of the 0.11.0 solver at `max_nfev=300` in most
  bands, using 50k–71k instead of 136k–174k units of work and 30–43 s
  instead of 52–62 s per 300 structures.
* Each seed had 12–18 structures whose default starts were all
  nonfinite. Data-scaled starts recovered 0–2 of them. None reached the
  front. Proven domain failures (4–12 per seed) are counted separately.
  Export rejections (`unstable_serialization`, `serialization_parity`)
  were 21–31 per seed, more than the start failures.
* The decision rule recorded in the JSON (a median relative gain in the
  best loss above 10%, or top-decile recall below 0.6) favours **more
  compute in fitting before pruning** for both data sets. The median
  relative gains were 33% (wave) and 15% (surface). However, even the
  refitted best losses stay at 10–31%, so most of the remaining error is
  structural.

### Seven arms (stage 7)

Run with `python examples/neural_arms.py --budget attempts` and
`--budget compute` (seeds 11, 23, 37, 49, 61, 600 unique prefixes, 3,000
attempts, `max_len=21`, `max_nodes=59`, random 60/20/20 group split).
Results are in [neural_arms_full.json](neural_arms_full.json). Split
indices are omitted there. `split(X, seed)` regenerates them. E is the
maximum absolute relative error on test rows of the frozen validation
winner. Δ is the arm minus the baseline on the same seed. "Better / worse"
counts seeds. Work is solver residual, Jacobian and auxiliary
evaluations. Every arm completed every seed, and every selected model was
within 59 nodes.

**wave, attempts-matched**

| Arm | Median test E | Worst seed | Median paired Δ | Better / worse | Median nodes | Median work | Median s |
| --- | ---: | ---: | ---: | :---: | ---: | ---: | ---: |
| baseline | 11.84% | 27.00% | +0.00 pp | — | 12 | 33,672 | 24 |
| progressive | 13.31% | 23.77% | -1.62 pp | 3 / 2 | 12 | 39,479 | 43 |
| domain | 8.35% | 10.05% | -3.49 pp | 4 / 1 | 15 | 42,915 | 45 |
| exploration | 9.89% | 11.97% | -2.19 pp | 4 / 1 | 17 | 43,039 | 49 |
| context | 7.56% | 11.87% | -2.22 pp | 4 / 1 | 14 | 42,625 | 52 |
| decomposition | 11.31% | 37.81% | +1.53 pp | 2 / 3 | 18 | 65,846 | 55 |
| frozen | 22.88% | 34.82% | +11.04 pp | 1 / 4 | 16 | 47,288 | 44 |

**wave, compute-matched**

| Arm | Median test E | Worst seed | Median paired Δ | Better / worse | Median nodes | Median work | Median s |
| --- | ---: | ---: | ---: | :---: | ---: | ---: | ---: |
| baseline | 11.84% | 27.00% | +0.00 pp | — | 12 | 33,672 | 24 |
| progressive | 9.13% | 25.40% | -2.63 pp | 4 / 1 | 13 | 34,085 | 38 |
| domain | 8.37% | 9.94% | -3.46 pp | 4 / 1 | 15 | 33,700 | 35 |
| exploration | 10.67% | 15.89% | -2.40 pp | 3 / 2 | 17 | 34,485 | 40 |
| context | 7.56% | 14.08% | -2.22 pp | 4 / 1 | 14 | 34,457 | 38 |
| decomposition | 11.09% | 37.32% | +0.76 pp | 2 / 3 | 15 | 34,660 | 27 |
| frozen | 26.68% | 35.36% | +11.09 pp | 1 / 4 | 16 | 34,338 | 28 |

**surface, attempts-matched**

| Arm | Median test E | Worst seed | Median paired Δ | Better / worse | Median nodes | Median work | Median s |
| --- | ---: | ---: | ---: | :---: | ---: | ---: | ---: |
| baseline | 16.71% | 23.76% | +0.00 pp | — | 14 | 34,800 | 26 |
| progressive | 15.71% | 16.81% | -0.57 pp | 4 / 1 | 18 | 39,800 | 44 |
| domain | 15.64% | 28.96% | -0.12 pp | 3 / 2 | 20 | 41,778 | 44 |
| exploration | 15.74% | 16.60% | -0.14 pp | 4 / 1 | 10 | 42,661 | 48 |
| context | 15.73% | 16.57% | -0.47 pp | 4 / 1 | 10 | 43,197 | 48 |
| decomposition | 16.22% | 104.68% | -0.59 pp | 3 / 2 | 12 | 65,189 | 55 |
| frozen | 31.44% | 104.68% | +14.30 pp | 0 / 5 | 13 | 47,107 | 43 |

**surface, compute-matched**

| Arm | Median test E | Worst seed | Median paired Δ | Better / worse | Median nodes | Median work | Median s |
| --- | ---: | ---: | ---: | :---: | ---: | ---: | ---: |
| baseline | 16.71% | 23.76% | +0.00 pp | — | 14 | 34,800 | 26 |
| progressive | 16.14% | 17.38% | -0.57 pp | 4 / 1 | 14 | 34,812 | 39 |
| domain | 16.35% | 28.71% | +0.70 pp | 2 / 3 | 18 | 34,827 | 36 |
| exploration | 16.15% | 17.90% | -0.10 pp | 4 / 1 | 10 | 34,823 | 40 |
| context | 16.04% | 18.19% | -0.62 pp | 4 / 1 | 10 | 35,470 | 40 |
| decomposition | 16.46% | 37.74% | -0.25 pp | 4 / 1 | 11 | 35,860 | 30 |
| frozen | 31.44% | 104.68% | +14.30 pp | 0 / 5 | 17 | 36,087 | 29 |

Reading these with five seeds per cell. The smallest two-sided sign-test
p-value possible with five pairs is 0.0625, so **no arm shows a
significant win**, and none is claimed.

* Progressive fitting, with or without domain checks, improved the median
  in three of four cells. In compute-matched mode it fitted about a third more
  valid structures for the same work.
* Domain checks and scaled starts gave the largest and most consistent
  wave gain (−3.5 pp, worst seed 27.0% → 10.1%) but hurt one surface seed.
* Exploration and context arms were mostly small improvements over the
  baseline. Their increments over the previous arm were inconsistent.
* Numerical decomposition cost more work and time at matched attempts. It
  had the highest or joint-highest worst seed in three of four cells, up
  to 104.7% on surface. It is not ready as a default.
* The frozen-policy control was worse than the baseline on 18 of 20
  seed-cells (median Δ +11 to +14 pp) and worse than the trained arm 6
  on 14 of 20. Policy
  training matters at this budget.

The [smoke JSON](neural_arms_smoke.json) (one seed, 96 rows, all seven arms,
both budgets, random and stress splits) and the
[smoke diagnostic](neural_diagnostic_smoke.json) check the machinery only.

### Pre-registered arm 3 vs baseline (20 seeds)

The design, primary endpoint and analysis were fixed before any run, in
[arm3_preregistration.md](arm3_preregistration.md) and
`examples/arm3_analysis.py`. Their SHA-256 hashes are in
`arm3_preregistration.sha256` and still match. The setup:

* compute-matched;
* fresh seeds 101–120;
* `wave` and `surface`;
* random and stress splits;
* 59-node cap.

Δ is arm 3 minus baseline in test max relative error, in percentage
points. The two-sided Wilcoxon signed-rank test is the pre-registered
test.

| Comparison | n | median Δ | wins/losses | Wilcoxon p | median E base → arm 3 | worst seed base → arm 3 |
| --- | --- | --- | --- | --- | --- | --- |
| **random, pooled (primary)** | 40 | **−2.50** | 26/14 | **0.0016** | 16.2% → 13.0% | 40.2% → 25.4% |
| random, wave | 20 | −3.83 | 14/6 | 0.0042 | 15.0% → 9.7% | 30.2% → 18.4% |
| random, surface | 20 | −0.28 | 12/8 | 0.15 | 16.4% → 16.3% | 40.2% → 25.4% |
| stress, surface | 20 | −0.93 | 11/9 | 0.43 | 20.7% → 20.4% | 67.9% → 39.2% |
| stress, wave (seeds 101–116, as registered) | 16 | −4.45 | 10/6 | 0.25 | 17.1% → 15.5% | 89.1% → 42.3% |
| stress, wave (all 20, 117–120 post hoc) | 20 | −2.80 | 11/9 | 0.23 | 17.1% → 16.6% | 89.1% → 42.3% |
| stress, pooled (post hoc) | 40 | −1.38 | 22/18 | 0.19 | | |

**The primary endpoint is met**: p = 0.0016 with a negative median.
* The sign test on the same 40 pairs gives p = 0.081.
* The gain comes mostly from `wave`. On `surface` and on the stress
  split the direction is the same but not significant.
* Arm 3 lowered the worst seed in every cell.
* There were no fit failures in either arm.

Two qualifications:

* **Wall time.** Solver work was matched: median 33.8k for arm 3 vs
  33.5k for the baseline. Wall time was not. Arm 3 took 44 s against
  28 s, about 1.55×. Most of the extra time goes to domain analysis and
  promotion bookkeeping, which are not counted as solver work.
* **The wave/stress run hung.** Arm 3 hung at seed 117. A fitted
  `exp(c)` produced a literal around 1e+862533707692 that SymPy's parser
  could not finish converting (see CHANGELOG, Fixed).
  * Seeds 101–116 are kept from the original log,
    `arm3_wave_stress_seeds101-116.log`.
  * Seeds 117–120 were rerun after the fix, in
    `arm3_wave_stress_117_120_rerun.json`. The baseline for seed 117
    reproduced exactly.
  * That rerun departs from the registered rule "no rerun is
    substituted", so it is labelled post hoc. It touches only a
    secondary endpoint.

### Pre-registered arm 3 vs baseline, wall-time matched (20 seeds)

The design was fixed before the runs in
[arm3_wall_preregistration.md](arm3_wall_preregistration.md), with the
analysis in `examples/arm3_wall_analysis.py`. Hashes are in
`arm3_wall_preregistration.sha256`. All four hashes still match: the
pre-registration, both analysis scripts and `examples/neural_arms.py`.
The LP time-limit fix described below changed library code, not these
files.

The setup:

* `--budget wall --wall-fraction 1.0`: arm 3's search deadline is the
  baseline's fit time for the same seed;
* fresh seeds 201–220;
* `wave` and `surface`;
* random and stress splits.

Matching worked: arm 3's total fit time was a median 1.01× the
baseline's, at most 1.06×. Within that time arm 3 used about 68% of the
baseline's solver work (22.5k vs 32.7k).

| Comparison | n | median Δ | wins/losses | Wilcoxon p | median E base → arm 3 | worst seed base → arm 3 |
| --- | --- | --- | --- | --- | --- | --- |
| random, surface | 20 | −0.40 | 13/7 | 0.37 | 16.4% → 16.1% | 36.8% → 27.5% |
| random, wave (seeds 201–206, registered) | 6 | −1.58 | 5/1 | | | |
| **random, pooled, registered data only** | 26 | −0.52 | 18/8 | 0.20 | | |
| random, wave (all 20, 207–220 post hoc) | 20 | −3.68 | 16/4 | 0.0032 | 14.1% → 10.7% | 28.5% → 20.9% |
| random, pooled (14 pairs post hoc) | 40 | −1.08 | 29/11 | 0.0067 | 16.1% → 14.8% | 36.8% → 27.5% |
| stress, surface | 20 | −1.37 | 15/5 | 0.040 | 21.7% → 19.7% | 43.4% → failure |
| stress, wave | 20 | −5.54 | 13/7 | 0.33 | 20.4% → 16.5% | 61.8% → 70.8% |
| stress, pooled | 40 | −2.14 | 28/12 | 0.038 | 21.4% → 19.5% | |

**The registered primary endpoint could not be evaluated as designed.**
The wave/random process hung in the baseline arm at seed 207. SciPy's
HiGHS LP solver looped without a time limit inside the 0.11.0 minimax
fit; the fix is in the CHANGELOG.

* Seeds 201–206 are kept from `arm3wall_wave_random_seeds201-206.log`.
  On the 26 registered pairs the result is not significant (p = 0.20).
* After the fix, seeds 207–220 were rerun with both arms, in
  `arm3wall_wave_random_207_220_rerun.json`.
* The rerun used the first version of the fix, a 5-second time limit
  per LP. The library now uses a deterministic cap of 10,000 iterations
  instead. Normal LPs take at most 34 iterations, and on seed 207 both
  versions give the same model.
* With those 14 post hoc pairs the full pool of 40 gives p = 0.0067,
  median −1.08 pp. This is labelled post hoc.
* The rerun ran alone on the machine, not alongside three other
  processes. Arm 3 then reached more unique structures within the same
  time (median 586 vs about 460).

On the secondary stress split, pooled, arm 3 is better (p = 0.038). It
also has the only test failure of the run: on surface/stress seed 202 the
selected formula has a pole inside the extrapolated region. It counts as
a loss.

**Reading:** under equal wall time arm 3 is no worse on any cell. The
gain is clearest on `wave`. The evidence for the pooled random-split
claim depends on post hoc pairs and on a less loaded machine, so the
wall-matched result is suggestive, not confirmed.

### Limitations

* Synthetic two-input targets and one machine. The seven-arm table has
  five seeds. Only arm 3 vs baseline has 20 seeds.
* Compute matching counts solver evaluations, not wall time. Arm 3 runs
  about 1.55× longer than the baseline.
* Compute matching is enforced between batches and promotions, so arms
  can exceed the baseline's work by up to one batch (at most 6.4% here).
* Decomposition summaries and the auxiliary child fit add work that is
  counted, but its effect on policy credit is noisy.
* Novelty was not separated from adaptive entropy and replay in the full
  run. `--arms baseline exploration no_novelty` makes that comparison.
* Pretraining was only smoke-tested. It showed no held-out benefit.

### Next experiment

Two pre-registrations are done:

* Compute-matched arm 3 met its primary endpoint.
* Wall-matched arm 3 points the same way, but its primary pool was
  incomplete without post hoc reruns.

The next experiment is the wall-matched design again, now that both
hangs are fixed:

* fresh seeds;
* one dataset and split per process, under the same load for every cell;
* a real CSV data set, which is still missing.
