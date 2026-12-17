# Neural discovery for positive targets

Further opt-in options (recorder, progressive fitting, domain reasoning,
exploration control, dataset context, numerical decomposition) are
described in [neural_upgrade.md](neural_upgrade.md).

This opt-in CPU path asks whether a learned policy can find a short expression
when a numerical solver fits its constants. Install the existing extras with
`python -m pip install -e ".[refine]"`. Run `python examples/neural_discovery.py`
for a complete synthetic example.

```python
from nsr_engine import NSREngine

engine = NSREngine(
    discovery_mode="hierarchical", score_metric="max_abs_relative",
    const_mode="free", constant_fit="relative_slp",
    max_nodes=59, max_len=59, search_max_free_consts=16, refine_max_free_consts=16,
    standardize=False, affine_reward=False, boosting=False, random_state=42,
    lambda_grid=[0.01], unique_budget=128, max_attempts=640,
)
front = engine.fit(X_train, y_train)
if not front:
    raise RuntimeError(front.empty_reason)
for p in front.points:
    print(p.equation, p.complexity, p.score, p.worst_row, p.theta, p.provenance)
```

## Input and output

Use in-memory `fit` with a finite two-dimensional numeric matrix and a
one-dimensional target of strictly positive finite values. Rows align by
position. Arrays use `x0`, `x1`, … in equations. DataFrame columns must be
unique Python identifiers. Names are restored only at export. Use an array
for arbitrary headers. A prefix in the provenance always uses positional
identifiers. The learner receives training rows only.

The signed error is `prediction / y - 1`. The point score is the largest
absolute error across **all** training rows, in fractions. The historical
`ParetoPoint.mse` field backs `score` even for this metric. `worst_row` is a
zero-based training position. `theta` follows free parameters in prefix
order. SymPy may combine several into one printed coefficient. The default
CSV also records these fields and the policy, solver, seed, first attempt,
prefix and fit stage. Select a frozen point on validation data before
reporting test performance.

For the separate `max_rel` metric pass log targets. Both in-memory and chunked
scoring now use `abs(expm1(-residual))` because the engine defines residual as
`log(y) - log(prediction)`. Earlier builds used the reciprocal ratio. This
correction can change existing `max_rel` rankings.

## Search and budgets

* `discovery_mode="flat"` uses the engine's GRU. In `"hierarchical"` mode a
  second GRU chooses an operator or delegates the entire current slot. It can
  delegate at the root. The shared decoder carries its state across subtrees
  and sees the controller state, parent, argument index and remaining token
  and constant budgets. Neither solver proposes structures.
* Both policies use the same prefix grammar. The sampler reserves one leaf
  per pending slot, limits depth from root depth 1 and counts `C`, `powC` and
  `expC` before sampling. Delegation consumes no expression nodes.
  `max_len` limits construction to at most 256 tokens. `max_depth` and
  `max_nodes` independently default to `max_len`. Invalid numeric domains are
  rejected during evaluation. No training rows are dropped.
* One policy runs for up to `n_iters` batches total, cycling through
  `lambda_grid` in order. `unique_budget` counts distinct complete prefixes
  including rejected ones. `max_attempts` includes repeats. The first limit
  reached stops the run. Identical prefixes share one screening result for
  this fit. Different derivations keep their own masks and action histories.
* Reward is `-log(reward_epsilon + score) - lambda * complexity`, with default
  epsilon `1e-12`. Invalid samples receive negative infinity and are excluded
  from updates. Replay sums conditional log probabilities across both levels.
  The loss uses detached elite advantages, an optional standardized batch
  advantage (`reinforce_all_valid`) and a fixed `entropy_weight`.
  `train_policy=False` freezes both levels. The last sampled trace is in
  `last_trace_`. Replaying it after an update uses the new weights.
* `discovery_stats_` records attempts, unique prefixes, cache hits, invalid
  reasons and per-batch entropy and pre-clipping gradient norms. The
  `on_iteration` callback receives the batch diagnostics.
  `const_fit_stats_` includes fit time, fit counts and `extra` counters for
  objective/Jacobian evaluations, LP and least-squares calls and failures.
* Every candidate goes through SymPy construction with fitted values,
  canonical printing and one parse of generated text. There is no rewrite
  search. Text is limited to 32,768 characters. A two-second conversion
  timer applies on the POSIX main thread. Elsewhere only structural and text
  limits apply. Export checks float64 predictions and relative residuals
  against the compiled program, then scores the returned expression. Count
  one node per occurrence in SymPy preorder, including exponents, numbers
  and repeated subtrees. Division uses the actual denominator on valid rows.
  A candidate over the cap cannot enter the archive. One representative is
  kept per tied loss and size.

## Constant fitting

`relative_slp` uses compiled derivatives divided by the raw targets. A
structurally affine parameterization goes to an unbounded-step minimax LP.
Nonlinear steps use signed bounds of `radius * max(1, abs(theta_j))`.
Each iteration compares the actual losses at multipliers 1, 1/2, 1/4 and
1/8 with the unchanged incumbent. The radius expands after improvement and
shrinks on rejection. Nonlinear solutions are local. Failed LPs increment
`solver_failures` and retain the best feasible iterate, possibly a start.
No finite start means rejection.

The LP starts with all rows up to `const_fit_rows`. Above that size it uses
seeded rows plus both target extremes. All violated rows beyond
`2e-7 * (1 + t)` are added, with a full LP on the ninth pass if necessary.
All actual losses and Jacobians use every training row.

Screening ranks starts by relative error and solves at most two per
nonlinear structure. Starts are ±1, `const_screen_starts` and
`n_random_starts` seeded Gaussian draws. The default screening budget
`const_fit_max_nfev` is 13 evaluations per solved start including its initial
evaluation. Unselected starts cost one evaluation each. `refine_constants=True`
refits eligible archive points with the same solver, adding the incumbent
to the starts and allowing `refine_max_nfev` evaluations per start (default
200). Both budgets must be at least five. Exact zero can terminate fitting
early. The archive retains the screening result if a refit fails or worsens
its error. A lower refinement constant cap skips refitting larger structures.

The control `constant_fit="least_squares"` fits raw residuals. Its solved
endpoints compete on the same worst relative error. A callable
`const_optimizer(fun, jac, x0, max_nfev)` instead receives signed relative
residuals and their Jacobian. Omit `constant_fit` or set it to `"custom"`.
The original optimizer path for other metrics retains its original behavior.

### Current limits

CPU only, one process, one policy per fit. Use the three disabled options
and free constants shown above. No memmap, row weights, templates, custom
evaluators, candidate filters, disk search caches, diversity bonus or
minimum lengths. Operators with clipped or complex export semantics
(`arcsin`, `arccos`, `arctanh`, `sigmoid`, `cbrt`) are excluded. This path
uses its own masks, replay and archive. Legacy PQT, semantic pruning,
lambda scaling, annealing, MSE thresholds and prefilter settings do not
apply. General-purpose `optimize_front` leaves these points unchanged.
Training parity cannot guarantee a valid expression on unseen inputs.

## Reproduce the comparison

Run from the checkout with the package installed in editable mode.

```sh
python -m pytest tests/ -q
python examples/neural_study.py --smoke --seeds 11 23 42 --output docs/neural_smoke.json
python examples/neural_study.py --seeds 11 23 37 49 61 --unique 1000 --attempts 5000 --max-len 59 --max-nodes 59 --output study.json
python examples/neural_study.py --smoke --csv observations.csv --target y --output csv-results.json
```

The smoke run uses 96 rows of one nonlinear interaction target. The larger
configuration uses two synthetic targets or the supplied CSV, with every
non-target column numeric. Identical input rows stay in one split. The
split reserves roughly 20% of unique inputs each for validation and test.
There is no fitted preprocessing. Each arm uses the same split, vocabulary,
node cap and unique-prefix budget. The hierarchical arms start with the
same weights and sampling seed. The validation minimum breaks ties by
size then equation. Test labels are used once per selected equation.
Invalid predictions fail that split. The report excludes incomplete or
failed pairs from the paired means and records the exclusion counts.

### Measured smoke results

The [saved JSON](neural_smoke.json) contains the settings, versions, split
indices, expressions, per-seed scores, failure counts, timings and paired
differences. Each arm finished 48 unique prefixes per seed. The table
averages test metrics over seeds 11, 23 and 42 and sums work over those runs.

| Policy and solver | Mean of test maxima | Mean absolute relative error | Mean R² | Attempts | Solver evaluations | Wall time |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Frozen hierarchy, minimax | 34.21% | 13.34% | −0.233 | 146 | 1,925 | 1.75 s |
| Trained flat, minimax | 31.42% | 13.46% | −0.118 | 198 | 1,477 | 2.00 s |
| Trained hierarchy, least squares | 35.16% | 13.88% | −0.301 | 146 | 1,864 | 1.55 s |
| Trained hierarchy, minimax | 34.21% | 13.34% | −0.233 | 146 | 1,993 | 1.64 s |

The trained and frozen minimax hierarchies selected the same equations in
all three pairs. Training showed no gain here. The trained hierarchy with
minimax fitting averaged 2.78 percentage points worse than flat minimax
and 0.96 points better than the hierarchy with least squares. The latter
comparison includes the effect of the solver on subsequent policy updates.
All four mean R² values were negative. These small runs check the experiment
and do not establish recovery rates or an advantage at larger budgets.
