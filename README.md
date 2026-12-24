# nsr-engine

Neural Symbolic Regression engine: a GRU policy trained with risk-seeking REINFORCE (Petersen et al. 2021) that discovers closed-form mathematical expressions from data.

Single-objective training is turned into a **Pareto front** by sweeping a complexity penalty λ over a log-spaced grid and pooling all discovered expressions.

## Install

```bash
pip install nsr-engine                  # core (numpy, pandas, torch)
pip install "nsr-engine[sympy]"         # + sympy for human-readable formulas
pip install "nsr-engine[memmap,sympy]"  # + pyarrow for out-of-core fit_memmap
pip install "nsr-engine[refine]"        # + scipy/scikit-learn for the accuracy layers
```

From source:

```bash
git clone https://github.com/kpapmath/nsr-engine
cd nsr-engine
pip install -e ".[sympy,memmap,refine,dev]"
```

## Quick start

```python
import pandas as pd
import numpy as np
from nsr_engine import NSREngine

rng = np.random.default_rng(0)
n = 5000
a = rng.standard_normal(n)
b = rng.standard_normal(n)
X = pd.DataFrame({"a": a, "b": b})
y = pd.Series(0.5 * a + 0.3 * b + 0.05 * rng.standard_normal(n))

engine = NSREngine(
    n_lambda=8,       # number of lambda values to sweep
    n_iters=300,      # REINFORCE iterations per lambda
    batch_size=64,    # expressions sampled per iteration
    max_len=10,       # maximum token sequence length
    score_metric="mse",  # "mse", "rmse", "mae", "mape", "mbd", "r2", or "adjusted_r2"
    random_state=42,
)
front = engine.fit(X, y)

print(front.to_frame())
print("elbow formula:", front.elbow().equation)
```

`fit` **boosts residuals by default** (since 0.7.0): round 1 is an ordinary
fit, and each later round searches the residual the previous rounds leave, so
the front can hold sums of terms — see [accuracy layers](#accuracy-layers). It
costs up to `boosting_max_rounds` (3) fits instead of one; `NSREngine(boosting=False)`
restores the single fit.


## Accuracy layers

Three post-hoc passes sit on top of the engine's output. They operate on the
sympy expressions the engine emits — no change to the policy or the reward — and
each is **accept-if-better**, so enabling one can never make the training fit
worse. Layer 1 runs by default, in both the Python API and the CLI; layers 2
and 3 are opt-in.

| Layer | What it fixes | API |
|---|---|---|
| 1 — Residual boosting | The affine reward fits **one** expression, not a sum. Two additive terms of comparable magnitude collapse into a linear surrogate. Each round runs a fresh engine on the previous residual, so the rounds sum to `intercept + Σₖ bₖ·exprₖ`. | `ResidualBoostedNSR` |
| 2 — Constant optimization | Constants are quantized to the token set plus the affine `b0, b1`, so interior weights (the `1.5` in `1.5*log(x4)`) are unreachable. Refits every float by least squares. | `optimize_constants`, `optimize_front` |
| 3 — Joint refit + prune | Boosting scales each term once and never revisits it. Re-weights the discovered terms jointly with LASSO and drops the redundant ones. | `joint_refit_prune` |

Layer 1 is the engine default — `NSREngine(...).fit(X, y)` already boosts, and
`engine.boost_terms_` holds the discovered terms afterwards:

```python
from nsr_engine import NSREngine, joint_refit_prune

engine = NSREngine(n_lambda=4, n_iters=150, max_len=17, random_state=42,
                   unary_ops=("square", "abs", "log", "exp", "sqrt"),
                   boosting_max_rounds=3, boosting_min_gain=0.02)   # layer 1
front = engine.fit(X, y)

refined = joint_refit_prune(engine.boost_terms_, X, y)              # layer 3
```

`ResidualBoostedNSR` is still there for full control of the rounds — a
per-round refiner (layer 2 inside layer 1), a different engine per round, or
any engine that yields a `ParetoFront`. Its rounds must not boost again:

```python
from nsr_engine import NSREngine, ResidualBoostedNSR, joint_refit_prune, optimize_constants

def engine_factory(round_idx: int) -> NSREngine:
    return NSREngine(n_lambda=4, n_iters=150, max_len=17, random_state=42 + round_idx,
                     unary_ops=("square", "abs", "log", "exp", "sqrt"),
                     boosting=False)   # the round *is* the weak learner

booster = ResidualBoostedNSR(engine_factory, max_rounds=3, min_gain=0.02,
                             term_refiner=optimize_constants)   # layers 1 + 2
front = booster.fit(X, y)

refined = joint_refit_prune(booster.terms_, X, y)               # layer 3
```

On a two-additive-term target (`exp(x2) - 1.5*log(x4)`, medium noise) this moves
elbow test R² from **0.66** (plain NSR) to **0.835** (boosting) to **0.879**
(joint refit). Boosting is accept-if-better — round 1 is plain NSR, and its
front is merged back into the result — so it runs by default; layers 2 and 3
are opt-in:

```bash
python main.py --constant-opt --joint-refit   # layer 1 is already on
python main.py --no-boosting                  # single fit, ~1/3 the cost
```

Full detail, measured results across the benchmark grid, and known limitations
are in the [accuracy layers guide](docs/accuracy_layers.md). A runnable
progression is in `examples/accuracy_layers.py`.

## Full pipeline example

The repository includes a runnable end-to-end pipeline that generates data or
loads a CSV, optionally runs holdout, K-fold, or time-series validation, trains
the engine, prints the Pareto front, and selects the elbow formula.

```bash
python main.py
```

The example wrapper and package module entry point are equivalent:

```bash
python examples/full_pipeline.py
python -m nsr_engine.main
```

By default the example uses the entire dataset for the final fit
(`--validation-mode none`). Add `--validation-mode sequential` for a single
chronological train/test split:

```bash
python main.py --validation-mode sequential --train-frac 0.8 --test-frac 0.2
```

K-fold, expanding-window, walk-forward, and blocked time-series validation are
also available:

```bash
python main.py --validation-mode k-fold --folds 5
python main.py --validation-mode expanding-window --folds 5
python main.py --validation-mode walk-forward --folds 5
python main.py --validation-mode blocked-time-series --folds 5
```

Validation modes:

| Mode | Behavior |
| --- | --- |
| `none` | Fit the final Pareto front on all rows. This is the default. |
| `sequential` | Chronological single train/test split; past rows train, immediately subsequent rows test. |
| `holdout` | Single train/test split like `sequential`, but may be randomized with `--shuffle`. |
| `k-fold` | K-fold validation; folds are ordered by default and randomized only with `--shuffle`. |
| `expanding-window` | Expanding-window time-series validation; each fold adds more historical rows to training. |
| `walk-forward` | Alias-style walk-forward mode using the same expanding training window behavior. |
| `blocked-time-series` | Contiguous non-overlapping train/validation blocks; each validation block immediately follows its training block. |

For a quicker smoke run:

```bash
python main.py --iters 20 --lambdas 3 --rows 1000
```

To run on your own CSV data, provide the target column and optionally a
comma-separated feature list:

```bash
python main.py --input-csv data.csv --target-col y --feature-cols a,b,c
```

After installation, the same CLI is available as:

```bash
nsr-engine
nsr-engine --help
```

Every command-line input, with its default and available options, is documented
in the [CLI reference](docs/cli_reference.md).

## Pipeline case examples

Functional examples for each distinct pipeline path are split into standalone
scripts. See `docs/pipeline_examples.md` for the full summary.

```bash
python examples/generated_train_test.py
python examples/generated_validation.py
python examples/csv_input.py
python examples/custom_metric_library.py
python examples/cached_run.py
python examples/memmap_out_of_core.py
```

The defaults are small CPU-sized smoke examples; increase `--iters`,
`--lambdas`, and `--rows` for stronger searches.

## Token grammar

| Type       | Tokens                     |
|------------|----------------------------|
| Binary ops | `+ - * /` (default), `pow` (opt-in) |
| Unary ops  | `square abs log` (default) |
| Constants  | `-1.0 -0.5 0.5 1.0 2.0`   |
| Variables  | column names of input `X`  |

Sequences are in prefix (Polish) notation; the arity-tracking constraint guarantees every sampled sequence is a valid, complete expression tree.

The default unary set is `square`, `abs`, `log`. Many more are available on
opt-in via `unary_ops=[...]` (or `--unary-ops`): `sqrt`, `cbrt`, `exp`,
`log10`, `log2`, `sin`, `cos`, `tan`, `sinh`, `cosh`, `tanh`, `arcsin`,
`arccos`, `arctan`, `arcsinh`, `arctanh`, `sigmoid`, `neg`, `sign`, `cube`, and
`reciprocal`. See the [CLI reference](docs/cli_reference.md#unary-operators)
for the full list and each operator's numeric behavior.

## Free constants, powers and templates

*New in 0.10.0. Every option below is off by default; with the defaults the
engine returns exactly the 0.9 front.*

### Free constants

By default an expression's constants come from the menu
`-1 -0.5 0.5 1 2`, so `3.7 * exp(-0.39 * x)` can only be approximated by a
longer chain of menu constants. With `const_mode="free"` the menu is replaced
by one placeholder token `C`. Every `C` in a sampled expression is fitted by
Levenberg–Marquardt before the expression is scored, so the policy is rewarded
for a *structure* at its best constants:

```python
front = NSREngine(const_mode="free", unary_ops=("exp", "log")).fit(X, y)
print(front.elbow().equation)        # 3.7*exp(-0.39*x)
```

| `const_mode` | Constant tokens |
|---|---|
| `"fixed"` (default) | the menu (`const_tokens`), as before |
| `"free"` | `C` only, every occurrence fitted |
| `"both"` | the menu and `C`; the policy learns when an exact simple constant is enough |

How it is kept fast (free mode costs about 2.3× the wall time of fixed mode on
the benchmark budget, and recovers more formulas; see the [CHANGELOG](CHANGELOG.md#measured)):

* The outer `b0 + b1 * expr` stays closed form (variable projection), so the
  optimiser only sees the constants *inside* the expression.
* Each expression is compiled once and gets an analytic Jacobian.
* In-search fits use at most `const_fit_rows` rows (600) and stop early when
  a candidate cannot reach the current elite quantile (`const_early_exit`).
* Fitted constants are cached per token sequence, and per boosting round,
  since each round has a different target.
* Constant-only subtrees such as `+ C C` are forbidden in the grammar
  (`prune_constant_subtrees`), because they add no expressiveness.
* Expressions with more than `search_max_free_consts` (6) constants are
  scored at `C = 1` and flagged, not fitted.

Exact scoring refits from the cached values on every training row. The printed
equation carries the fitted numbers, so it reproduces the reported score. A
point's `n_free_consts` and `theta` record the constants. `complexity` still
counts nodes, with `C` counted as one node like any other leaf.

### Powers

| Token | Arity | Meaning |
|---|---|---|
| `pow` | binary | `pow(a, b) = |a|^b` (`pow_domain="abs"`), or `a^b` for `a > 0` and NaN elsewhere (`pow_domain="positive"`) |
| `powC` | unary | `|a|^C`, a free exponent: needs free or both mode |
| `expC` | unary | `exp(C * a)`, a free rate: needs free or both mode |

`powC` and `expC` are shortcuts: `x**1.7` costs 2 nodes instead of 3 for
`pow x C`, which makes the right structure easier for the policy to find.
Add them with `binary_ops=(..., "pow")` and `unary_ops=(..., "powC", "expC")`.

### Templates

Fix the part of the model you already know and search only for the rest.
Each `C` in the template is a free constant, and each `G1`, `G2`, … is a hole
the policy fills with an expression:

```python
engine = NSREngine(
    const_mode="free",
    template="C*log(x2 + C) + G1(x1, x3)",   # G1 may only use x1 and x3
)
front = engine.fit(X, y)                       # e.g. 1.5*log(x2 + 0.3) + x1*x3
```

A bare `G1` may use every feature. Template constants and hole constants are
fitted jointly. Templates run as a single fit, without boosting.

### Multiplicative boosting

`boost_mode="multiplicative"` fits a product `f1 * f2 * …` instead of a sum.
Each round's target is `y / ŷ`, weighted by `ŷ²` so the ratio residual
matches the additive one. Each new factor is then polished jointly with the
others. `boost_mode="log_multiplicative"` boosts additively on `log|y|`.
`boosting_term_selection="univariate"` picks one-variable terms, which is what
separable products need.

### Neural discovery on positive targets

Use [neural discovery](docs/neural_discovery.md) to compare a flat GRU with
a learned controller and subtree decoder. Both support minimax coefficient
fitting on raw targets and a hard limit on exported SymPy nodes. See the
[runnable example](examples/neural_discovery.py) and the
[four-arm CPU experiment](examples/neural_study.py).

Opt-in options added in 0.12.0 ([docs](docs/neural_upgrade.md)) add a candidate
recorder and a fitting-versus-structure diagnostic, progressive coefficient
fitting, domain reasoning, exploration control, a dataset encoder and learned
numerical decomposition, each switched on through `neural_config`. See
[examples/neural_upgrade.py](examples/neural_upgrade.py) and the
[seven-arm benchmark](examples/neural_arms.py).

The opt-in `separation` section ([docs](docs/separable_discovery.md)) lets the
hierarchical controller model `ln y` at the root and split a slot into a
low-rank sum of products of children restricted to groups of variables, with
child targets from a training-only CP decomposition. See
[examples/separable_discovery.py](examples/separable_discovery.py).
0.13.1 adds opt-in child search (best-of-K children with a cache) and fixes
for candidates that failed before fitting or at export
([child search](docs/separable_discovery.md#child-search-and-fixes-0131),
[example](examples/separable_child_search.py)).
0.13.2 adds opt-in node-aware budgets (masks and rooms in exported nodes),
delayed credit, search-health and child-quality options, a faster
structured `cp_refine` and catching of numerical failures
([large separations](docs/separable_discovery.md#large-separations-0132),
[example](examples/separable_node_budget.py)); its pre-registered benchmark
ties 0.13.1.

`max_abs_relative` accepts nonzero targets of either sign. For targets with
zeros, pass `error_mode="stabilized"` with an `error_floor`, or
`error_mode="absolute"`
([targets of any sign](docs/separable_discovery.md#targets-of-any-sign)).

### Worst-case metrics

`score_metric` also accepts `"minimax"` (max |residual|), `"lp"` (the
`metric_q`-norm, a smooth stand-in for the max, default q = 8) and
`"max_rel"` (relative error for log targets). For raw non-zero targets use
`"max_abs_relative"` with the neural discovery settings above. Register your own with
`nsr_engine.register_metric(name, fn, scale_fn)`: `fn(resid, y) -> float` is a
loss (lower is better), and `scale_fn(y) -> float` is the loss of the best
constant model, which normalises the reward.

### Hooks

These are supported replacements for monkeypatching private functions:

* `evaluator=`: an object with `compile(tokens)`. It takes over evaluation
  everywhere; see `nsr_engine.PrefixEvaluator`.
* `on_iteration=fn(engine, iteration, stats)`: called after each training
  iteration, for logging or live plots.
* `candidate_filter=fn(tokens) -> bool` runs once per distinct expression in
  each batch. Return `False` to enforce rules such as "no `log` of `x2`".

`diversity_bonus` rewards structures not seen before in the fit.
`min_len` keeps boosting rounds 2 and later from returning bare constants.

### CLI

```bash
nsr-engine --const-mode free --unary-ops square,log,exp,powC,expC \
    --binary-ops '+,-,*,/,pow'
nsr-engine --const-mode free --template "C*log(x2 + C) + G1(x1, x3)"
nsr-engine --boost-mode multiplicative --term-selection univariate
nsr-engine --score-metric lp --metric-q 8
```

See the [CLI reference](docs/cli_reference.md#free-constants-powers-and-templates)
for every flag. Use `--search-max-free-consts` during search and
`--refine-max-free-consts` for post-hoc refinement.

## Out-of-core training

For datasets too large to fit in RAM, build a `MemmapDataset` from Parquet files and use `fit_memmap`:

```python
from nsr_engine.memmap_store import build_memmap_dataset

store = build_memmap_dataset(
    files=list(Path("data/").glob("*.parquet")),
    feature_cols=["a", "b", "c"],
    target_col="y",
    memmap_path=Path("cache/train.mmap"),
)

front = engine.fit_memmap(store, train_lo=0, train_hi=store.n_rows)
```

## Key parameters

| Parameter | Default | Description |
|-----------|---------|-------------|
| `n_lambda` | 10 | Lambda grid size |
| `lambda_min / lambda_max` | 1e-4 / 1e-1 | Lambda sweep range |
| `n_iters` | 200 | REINFORCE iters per lambda |
| `batch_size` | 64 | Expressions per iteration |
| `max_len` | 15 | Max token sequence length |
| `elite_frac` | 0.05 | Risk-seeking quantile ε |
| `entropy_weight` | 0.005 | Entropy bonus coefficient |
| `standardize` | True | Scale feature columns before training |
| `scale_mode` | `"zscore"` | How they are scaled: `"zscore"`, `"scale"`, `"minmax"`, `"geometric"`, or `"log"`. The middle three preserve a strictly positive domain; `"zscore"` centers and so does not. See the [CLI reference](docs/cli_reference.md#scale-mode-values) |
| `minmax_range` | `(1e-3, 1.0)` | Target interval of `scale_mode="minmax"` |
| `affine_reward` | True | Score residuals after a least-squares affine fit |
| `score_metric` | `"mse"` | Accuracy metric: `"mse"`, `"rmse"`, `"mae"`, `"mape"`, `"mbd"`, `"r2"`, `"adjusted_r2"`, `"minimax"`, `"lp"`, `"max_rel"`, `"max_abs_relative"`, or a registered name |
| `const_mode` | `"fixed"` | `"fixed"`, `"free"` or `"both"`; see [Free constants](#free-constants-powers-and-templates) |
| `template` | None | Template with `C` constants and `G1..Gk` holes |
| `boost_mode` | `"additive"` | `"additive"`, `"multiplicative"` or `"log_multiplicative"` |
| `cache_dir` | None | Cache lambda runs to disk (JSON) |
| `save_front` | True | Write the front `fit` returns to `front_dir` as CSV |
| `front_dir` | `"nsr_pareto_front"` | Where that file goes, created on demand |

## Saved fronts

`fit` writes the front it returns to `nsr_pareto_front/` as CSV — one file per
fit, named `[<cache_prefix>-]front-<timestamp>-seed<random_state>.csv`, and an
existing file is never overwritten. A search costs minutes to hours, so the
default is to keep its result rather than let it live only in the returned
object.

```python
engine = NSREngine(n_iters=200)
front = engine.fit(X, y)
print(engine.front_path_)      # nsr_pareto_front/front-20260922-174706-seed42.csv
```

| Column | |
|---|---|
| `point` | position in the front, ordered by complexity as `to_frame()` orders it |
| `complexity` | the point's complexity |
| `score_metric` / `score` | the metric dominance was decided on, and its value |
| `is_elbow` | 1 on the point `front.elbow()` returns |
| `fit_rows` / `fit_rmse` / `fit_r2` | scored on the data the fit saw, from the returned SymPy expression; `fit_rows` is how many rows the expression was finite on |
| `equation` | the expression, in full |

`fit_rmse` and `fit_r2` are **in-sample**. A front is a menu of
accuracy/complexity trade-offs, and picking between its points on in-sample
error alone lands on the most complex one every time — score the candidates on
held-out data for that.

Turn it off with `save_front=False`, or move it with
`front_dir="somewhere/else"`. Writing is best-effort: if the directory is not
writable the fit still returns its front, with a warning. Under boosting the
per-round fronts are merged into the one that gets saved, so a fit writes one
file, not one per round. Any front can be written directly:

```python
front.save("front.csv", X=X, y=y)       # X/y optional; they fill in fit_* columns
```

The CLI does the same, with `--front-dir` and `--no-save-front`; it saves the
front *after* the accuracy layers it applied, which is the one it prints.

## Scoring metrics

`score_metric` controls how expressions are ranked after the optional affine
fit `b0 + b1 * expression`.

| Value | Meaning | Direction |
|-------|---------|-----------|
| `"mse"` | Mean squared error | Lower is better |
| `"rmse"` | Root mean squared error | Lower is better |
| `"mae"` | Mean absolute error | Lower is better |
| `"mape"` | Mean absolute percentage error, reported as percent | Lower is better |
| `"mbd"` | Absolute mean bias deviation | Lower is better |
| `"r2"` | Coefficient of determination | Higher is better |
| `"adjusted_r2"` | Adjusted R squared using one effective predictor | Higher is better |
| `"minimax"` | Max absolute residual (intercept at the residuals' mid-range) | Lower is better |
| `"lp"` | `(mean |r|^q)^(1/q)` with `q = metric_q` (8): a smooth max | Lower is better |
| `"max_rel"` | Max relative error on exponentiated log targets | Lower is better |
| `"max_abs_relative"` | Max absolute relative error on non-zero raw targets (either sign), as a fraction | Lower is better |

For `r2` and `adjusted_r2`, `front.to_frame()` reports the actual R squared
value while Pareto dominance maximizes it internally.

## Reference

Petersen et al. (2021). *Deep Symbolic Regression: Recovering Mathematical Expressions from Data via Risk-Seeking Policy Gradients*. ICLR 2021.
