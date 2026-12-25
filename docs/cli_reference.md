# Full Pipeline CLI Reference

`nsr-engine` is a Python library, but it ships a runnable end-to-end pipeline
that can be driven entirely from the command line. This document lists every
CLI input, its default, and the available options it accepts. The last section
covers the separate [pretraining command](#pretraining-command).

For installation and a first run, see the [Quickstart](quickstart.md). For the
`NSREngine(...)` Python constructor arguments, see the
[library reference in the Quickstart](quickstart.md#nsrengine-arguments).

## Entry points

The same CLI is available three ways:

```bash
python main.py            # from the repository root
python -m nsr_engine.main # from the installed package
nsr-engine                # console script after `pip install`
```

Show all inputs with their argparse help:

```bash
python main.py --help
```

## Common usage

Run with synthetic data. By default (`--validation-mode none`) the final front
is fitted on every row and nothing is held out:

```bash
python main.py
```

Hold out a chronological test split (`0.8 / 0.2` by default):

```bash
python main.py --validation-mode sequential
```

Add a validation split (train/test/validation fractions must sum to `1.0`;
`--validation-frac` needs `--validation-mode sequential` or `holdout`):

```bash
python main.py --validation-mode sequential --train-frac 0.7 --test-frac 0.2 --validation-frac 0.1
```

Cross-validate with five folds:

```bash
python main.py --validation-mode k-fold --folds 5
```

Fast smoke run with small settings:

```bash
python main.py --iters 20 --lambdas 3 --rows 1000
```

Run on your own CSV by naming the target column. When `--feature-cols` is
omitted, every non-target column is used as a feature:

```bash
python main.py --input-csv data.csv --target-col y --feature-cols a,b,c
```

Enable extra unary operators and pick a different accuracy metric:

```bash
python main.py --unary-ops square,abs,log,sqrt,sin,cos,tanh --metric r2
```

The front is saved to `nsr_pareto_front/` as CSV unless you say otherwise —
the whole front, not just the elbow the run prints:

```bash
python main.py --front-dir runs/2026-09-22   # elsewhere
python main.py --no-save-front               # nowhere
```

## Data arguments

| Argument | Default | Available options | Explanation |
| --- | --- | --- | --- |
| `--input-csv` | `None` | Path to a `.csv` file | Load a CSV instead of generating synthetic data. |
| `--target-col` | `None` | Any column name in the CSV | Target column. Required when `--input-csv` is used. |
| `--feature-cols` | `None` | Comma-separated column names | Feature columns. Defaults to all CSV columns except the target. |
| `--rows` | `3000` | Any positive integer | Synthetic row count when `--input-csv` is not used. |
| `--seed` | `7` | Any integer | Synthetic data seed and base split seed. |

## Split arguments

| Argument | Default | Available options | Explanation |
| --- | --- | --- | --- |
| `--validation-mode` | `none` | `none`, `sequential`, `holdout`, `k-fold`, `expanding-window`, `walk-forward`, `blocked-time-series` | Validation strategy. `none` fits the final front on every row. `sequential` is a chronological train/test split; `holdout` is the same split, randomized with `--shuffle`. The other four run `--folds` folds. Aliases such as `kfold`, `expanding` and `blocked` are accepted. See [Validation workflows](methodology.md#validation-workflows). |
| `--train-frac` | `0.8` | Float in `(0, 1)` | Fraction of rows used for `fit` in `sequential` or `holdout` mode. |
| `--test-frac` | `0.2` | Float in `(0, 1)` | Fraction of rows used for final held-out evaluation in `sequential` or `holdout` mode. |
| `--validation-frac` | `None` | Float in `(0, 1)` or unset | Optional validation fraction, accepted only in `sequential` or `holdout` mode. When set, train/test/validation fractions must sum to `1.0`. |
| `--folds` | `5` | Integer `>= 2` | Number of folds for `k-fold`, `expanding-window`, `walk-forward` and `blocked-time-series`. |
| `--shuffle` / `--no-shuffle` | `False` | Flag | Shuffle rows before splitting. Used only by `holdout` and `k-fold`; `sequential` and the time-series modes always keep row order. |

## Engine arguments

| Argument | Default | Available options | Explanation |
| --- | --- | --- | --- |
| `--lambda-grid` | `None` | Comma-separated floats | Explicit lambda values. Overrides `--lambdas`, `--lambda-min`, and `--lambda-max`. |
| `--lambdas`, `--n-lambda` | `10` | Any positive integer | Number of lambda values to generate. |
| `--lambda-min` | `1e-4` | Any positive float | Lower bound for the generated log-spaced lambda grid. |
| `--lambda-max` | `1e-1` | Any positive float | Upper bound for the generated log-spaced lambda grid. |
| `--iters`, `--n-iters` | `200` | Any positive integer | REINFORCE iterations per lambda. |
| `--batch-size` | `64` | Any positive integer | Expressions sampled per iteration. |
| `--max-len` | `15` | Any positive integer | Maximum prefix token sequence length (max expression node count). No upper bound: a candidate too slow to convert to sympy, or nested too deeply for the interpreter's recursion limit, is dropped from the front with a warning rather than failing the run. |
| `--elite-frac` | `0.05` | Float in `(0, 1]` | Risk-seeking elite quantile fraction. |
| `--entropy-weight` | `0.005` | Any non-negative float | Entropy bonus weight. Higher values encourage exploration. |
| `--entropy-floor` | `None` | Non-negative float or unset | Lower bound on the (annealed) entropy coefficient, to guard against policy collapse. Unset means no floor. |
| `--restarts-per-lambda` | `1` | Any positive integer | Independent policy restarts per lambda. Their candidate pools are combined, so one collapsed run cannot sink a lambda. Costs that multiple of the search time. |
| `--grad-clip-norm` | `1.0` | Any positive float | Maximum global gradient norm per policy update. |
| `--hidden-dim` | `128` | Any positive integer | GRU hidden state size. |
| `--embed-dim` | `32` | Any positive integer | Token embedding size. |
| `--lr` | `1e-3` | Any positive float | Adam learning rate. |
| `--random-state` | `None` | Any integer or unset | Engine random seed. Defaults to `--seed` when omitted. |
| `--cache-dir` | `None` | Path to a directory | Directory for JSON candidate caches. |
| `--cache-prefix` | `"full_pipeline"` | Any string | Cache filename prefix, and the stem of the saved front's filename. |
| `--front-dir` | `nsr_pareto_front` | Path to a directory | Where the Pareto front CSV is written. Created on demand. |
| `--save-front` / `--no-save-front` | saving on | flag | Write the reported front to `--front-dir`, one file per front, never overwriting an existing one. `--no-save-front` prints it and writes nothing. |
| `--binary-ops` | `+,-,*,/` | Subset of `+ - * / pow` | Comma-separated binary operators. `pow` is opt-in. See [Operator tokens](#operator-tokens). |
| `--unary-ops` | `square,abs,log` | Subset of the [available unary ops](#operator-tokens) | Comma-separated unary operators. |
| `--const-tokens` | `-1.0,-0.5,0.5,1.0,2.0` | Comma-separated `float(...)`-parseable values | Constant terminal tokens. |
| `--device` | `"auto"` | `"auto"`, `"cpu"`, `"cuda"`, `"mps"`, or any Torch device string | `"auto"` selects CUDA, then Apple MPS, then CPU. |
| `--step-subsample-size` | `None` | Positive integer or `none` | Rows used per training reward calculation. `none` uses all rows. |
| `--standardize` / `--no-standardize` | `True` | Flag | Enable or disable per-column feature scaling. |
| `--scale-mode` | `zscore` | `zscore`, `scale`, `minmax`, `geometric`, `log`, `none` | How feature columns are scaled. See [Scale mode values](#scale-mode-values). |
| `--minmax-range` | `0.001,1` | `LO,HI` with `LO < HI` | Target interval of `--scale-mode minmax`. `LO > 0` keeps the column strictly positive. |
| `--affine-reward` / `--no-affine-reward` | `True` | Flag | Enable or disable least-squares affine scoring. |
| `--count-affine-wrapper` / `--no-count-affine-wrapper` | `False` | Flag | Charge the affine wrapper `b0 + b1 * (.)` in complexity: `+1` for a non-unit slope, `+1` for a non-zero intercept. Applies only with `--affine-reward`. Turn on for like-for-like complexity against other engines. |
| `--metric`, `--score-metric` | `"mse"` | `"mse"`, `"rmse"`, `"mae"`, `"mape"`, `"mbd"`, `"r2"`, `"adjusted_r2"`, `"minimax"`, `"lp"`, `"max_rel"`, `"max_abs_relative"` | Accuracy metric. See [Score metric values](#score-metric-values). |
| `--prefilter-per-complexity` | `16` | Any positive integer | Candidates kept per complexity, ranked by exact score, before SymPy conversion. |
| `--prefilter-metric` | `exact` | `exact`, `approx` | Score that ranks the prefilter. `exact` scores candidates on the full dataset before truncating, so truncation cannot drop a front member. `approx` is the pre-0.4 behaviour and is kept only for reproducing old runs. |
| `--exact-prefilter-multiple` | `8` | Positive integer or `none` | Cost guard for `--prefilter-metric exact`: cut the pool to this multiple of `--prefilter-per-complexity` by approximate score before exact scoring. `none` scores the whole pool for an unconditional guarantee. |

## Accuracy layer arguments

Three post-hoc layers. Layer 1 (residual boosting) is **on by default**;
layers 2 and 3 are opt-in. They need the `refine` extra
(`pip install "nsr-engine[refine]"`). See the
[accuracy layers guide](accuracy_layers.md) for what each one does and when it
helps.

| Argument | Default | Available options | Explanation |
| --- | --- | --- | --- |
| `--boosting` / `--no-boosting` | `True` | Flag | Layer 1. Fit additive terms by re-running the engine on each round's residual, instead of a single fit. On by default: round 1 is plain NSR, so the boosted front is never worse than the unboosted one. Pass `--no-boosting` for a single fit at roughly `1/--boosting-max-rounds` of the cost. |
| `--boosting-max-rounds` | `3` | Any integer `>= 1` | Hard cap on the number of additive terms. |
| `--boosting-min-gain` | `0.02` | Any float | After round 1, keep a round only if it cuts training MSE by at least this relative amount. |
| `--term-selection` | `"elbow"` | `"elbow"`, `"min_mse"`, `"univariate"` | Which point of each round's front becomes that round's term. `"elbow"` keeps terms compact; `"min_mse"` recovers more per round; `"univariate"` (0.10.0) takes the simplest one-variable term within 1% of the best one-variable term, which suits separable products. |
| `--constant-opt` / `--no-constant-opt` | `False` | Flag | Layer 2. Refit float constants by least squares. With boosting it refines each term before subtraction; under `--no-boosting`, every point of the front. |
| `--refine-max-free-consts` | `12` | Any positive integer | Skip layer-2 constant optimization for expressions with more constants than this. More free parameters is slow and overfits. Use `--search-max-free-consts` to limit fitting during search. |
| `--max-nfev` | `200` | Any positive integer | Maximum residual evaluations per least-squares solve. |
| `--joint-refit` / `--no-joint-refit` | `False` | Flag | Layer 3. Re-weight the boosted terms jointly and prune redundant ones. Needs boosting, so it is incompatible with `--no-boosting`. |
| `--joint-refit-estimator` | `"lasso_cv"` | `"lasso_cv"`, `"ols"` | Estimator for the joint refit. `"lasso_cv"` gives sparse weights so redundant terms can be pruned; `"ols"` skips the sparsity penalty. |
| `--coef-rel-tol` | `1e-3` | Any positive float | Prune a term when `|w| <= coef_rel_tol * max|w|`. |
| `--fit-subsample` | `8000` | Non-negative integer | Shared by layers 2 and 3: maximum rows the constant fit and the joint refit see, drawn from a seeded RNG. `0` uses every row. Reported scores always use every row, so this trades fit cost against weight precision, never against score accuracy. |

Boosting runs up to `--boosting-max-rounds` full engine fits, so the default
run costs roughly that multiple of a single fit. Early stopping cuts it short
when a round does not earn its place, and each round caches under its own prefix
(`<cache-prefix>_round<k>`), so `--cache-dir` works across re-runs. `--no-boosting`
buys back the cost when the target is known to be a single term, or when a run
has to stay inside a fixed budget.

Examples:

```bash
# Default: boosting, tuned
python main.py --boosting-max-rounds 3 --boosting-min-gain 0.02

# All three layers, with a chronological held-out test
python main.py --constant-opt --joint-refit --validation-mode sequential

# Layer 2 alone: refine the constants of a single ordinary fit
python main.py --no-boosting --constant-opt
```

When boosting is combined with a `--metric` other than `mse`, terms are still
selected using that metric, but the boosted front's points are reported in
MSE.

## Free constants, powers and templates

New in 0.10.0. All off by default: without these flags a run is identical to
0.9. See the README section of the same name for the ideas behind them.

| Argument | Default | Available options | Explanation |
| --- | --- | --- | --- |
| `--const-mode` | `"fixed"` | `"fixed"`, `"free"`, `"both"` | `"fixed"` draws constants from `--const-tokens`. `"free"` replaces them with a placeholder `C` that is fitted, per candidate, before the candidate is scored. `"both"` keeps the fixed tokens and adds `C`. |
| `--prune-constant-subtrees` / `--no-prune-constant-subtrees` | `True` | Flag | With `C` available, forbid constant-only subtrees (`unary(C)`, `binary(C, C)`): they add no expressiveness and cost a fit each. |
| `--const-fit-rows` | `600` | Positive integer | Evenly spaced rows of each training step the in-search fit uses. Exact scoring always refits on every training row. |
| `--const-fit-max-nfev` | `60*(m+1)` | Positive integer | Optimiser evaluations per in-search fit of `m` constants. |
| `--search-max-free-consts` | `6` | Positive integer | Candidates with more `C`s are scored at `C = 1`, unfitted, and counted as flagged. |
| `--n-random-starts` | `0` | Non-negative integer | Extra `N(0, 1)` starting points per fit, in addition to `C = 1`, `C = -1` and `C = ±3`. |
| `--const-early-exit` / `--no-const-early-exit` | `True` | Flag | Abandon a fit whose first 6 evaluations score below the previous iteration's elite (MSE metric only). |
| `--n-jobs` | `1` | Positive integer | Threads that fit a batch's new candidates in parallel. Results are identical to `1`. |
| `--pow-domain` | `"abs"` | `"abs"`, `"positive"` | Base of `pow`/`powC`: `|a|`, or `a` with NaN for `a <= 0`. |
| `--template` | `None` | Sympy expression | A fixed skeleton with free constants `C` and holes `G1(x1, x2)`, `G2`, ... the policy fills (a bare `Gk` may use every feature). Runs a single fit, no boosting. |
| `--metric-q` | `8` | Float `>= 1` | Exponent `q` of `--score-metric lp`. |
| `--boost-mode` | `"additive"` | `"additive"`, `"multiplicative"`, `"log_multiplicative"` | Boost a sum of terms, a product of factors fitted on the ratio `y / ŷ` (weighted by `ŷ²`), or a sum on `log\|y\|` (one-signed, non-zero target). |
| `--diversity-bonus` | `0.0` | Non-negative float | Reward bonus for a token structure not yet seen in the lambda run. |
| `--min-len` | `None` | Positive integer | Minimum sequence length in boosting rounds 2 and later, so a late round cannot return a bare constant. |

Operators: `pow` is a binary token (`--binary-ops '+,-,*,/,pow'`); `powC`
(`|a|^C`) and `expC` (`exp(C*a)`) are unary tokens with a free constant
and need `--const-mode free` or `both`.

```bash
# Free constants with power shortcuts
python -m nsr_engine.main --const-mode free --binary-ops '+,-,*,/,pow' \
    --unary-ops square,log,exp,powC,expC
# Search inside a known skeleton
python -m nsr_engine.main --const-mode free --template "C*log(x2 + C) + G1(x1, x3)"
# A product of one-variable factors
python -m nsr_engine.main --boost-mode multiplicative --term-selection univariate
```

## Operator tokens

The expression grammar is built from binary operators, unary operators, and
constant terminals. `--binary-ops`, `--unary-ops`, and `--const-tokens` select
which tokens are active; anything you pass must be a recognized token.

### Binary operators

| Token | Default? | Numeric behavior |
| --- | --- | --- |
| `+` | default | `a + b` |
| `-` | default | `a - b` |
| `*` | default | `a * b` (non-finite → NaN) |
| `/` | default | `a / b` with `abs(b) < 1e-9` → NaN |
| `pow` | opt-in (0.10.0) | `abs(a) ** b`, or `a ** b` with `a <= 0` → NaN under `--pow-domain positive`; `0 ** negative` and non-finite results → NaN |

Enable `pow` with `--binary-ops '+,-,*,/,pow'`. Passing an unrecognized binary
operator raises an error listing the supported set.

### Unary operators

The three defaults are unchanged. The remaining operators are available on
opt-in via `--unary-ops`, as are the free-constant tokens `powC` (`abs(a) ** C`)
and `expC` (`exp(C * a)`), which need `--const-mode free` or `both`; passing an unrecognized name raises an error listing
the supported set. Every operator is domain-guarded so invalid inputs produce
`NaN` (which scoring masks out) rather than crashing.

| Token | Default? | Numeric behavior |
| --- | --- | --- |
| `square` | default | `x ** 2` |
| `abs` | default | `abs(x)` |
| `log` | default | `log(abs(x) + 1e-10)` |
| `cube` | opt-in | `x ** 3` (non-finite → NaN) |
| `neg` | opt-in | `-x` |
| `sign` | opt-in | `sign(x)` |
| `sqrt` | opt-in | `sqrt(abs(x))` |
| `cbrt` | opt-in | signed cube root of `x` |
| `reciprocal` | opt-in | `1 / x` with `abs(x) < 1e-9` → NaN |
| `log10` | opt-in | `log10(abs(x) + 1e-10)` |
| `log2` | opt-in | `log2(abs(x) + 1e-10)` |
| `exp` | opt-in | `exp(x)` (overflow → NaN) |
| `sin` | opt-in | `sin(x)` |
| `cos` | opt-in | `cos(x)` |
| `tan` | opt-in | `tan(x)` (non-finite → NaN) |
| `sinh` | opt-in | `sinh(x)` (overflow → NaN) |
| `cosh` | opt-in | `cosh(x)` (overflow → NaN) |
| `tanh` | opt-in | `tanh(x)` |
| `arcsin` | opt-in | `arcsin(clip(x, -1, 1))` |
| `arccos` | opt-in | `arccos(clip(x, -1, 1))` |
| `arctan` | opt-in | `arctan(x)` |
| `arcsinh` | opt-in | `arcsinh(x)` |
| `arctanh` | opt-in | `arctanh(clip(x, -1 + 1e-7, 1 - 1e-7))` |
| `sigmoid` | opt-in | `1 / (1 + exp(-clip(x, -50, 50)))` |

The same menu is available to the Python API through
`NSREngine(unary_ops=[...])`.

### Constant terminals

| Default | Available options |
| --- | --- |
| `-1.0 -0.5 0.5 1.0 2.0` | Any comma-separated values parseable by `float(...)`, e.g. `--const-tokens -2.0,-1.0,1.0,2.0,3.14` |

## Scale mode values

New in 0.8.0. Per-column, fitted on the training rows only, and unwound before the front is
reported: the returned SymPy formulas are always expressed against the raw
columns, so the mode never leaks into the printed equation.

The choice matters most on a **strictly positive** dataset. `zscore` centers,
and `x - mean` is negative for roughly half the rows, so every `log`, `sqrt`
and fractional `pow` in the library spends those rows in its domain guard
instead of on signal. The other modes condition the columns without leaving the
positive orthant.

| Value | Transform | Keeps a positive column positive? | Use when |
| --- | --- | --- | --- |
| `zscore` | `(x - mean) / std` | No | The default, and the right one for signed data. |
| `scale` | `x / rms` | Yes | Positive data. Scale-only: no centering, so row-to-row *ratios* survive and a monomial target `c * a**p * b**q` keeps its exact form, the rescaling being absorbed into `c` by the affine wrapper's slope. Equals `zscore` on a zero-mean column. |
| `minmax` | affine onto `--minmax-range` | Yes, when `LO > 0` | Positive, bounded, outlier-free columns. It shifts, so ratios and power-law form are distorted, and it is the most outlier-sensitive of the modes. |
| `geometric` | `(x / GM) ** (1 / std_log)` | Yes | Positive columns spanning several orders of magnitude. The multiplicative analogue of `zscore`: the z-score taken in log space and mapped back, leaving a column with geometric mean 1. |
| `log` | `(log x - mean_log) / std_log` | No | The same z-score left *in* log space. Best conditioned, but signed — prefer `geometric` while `log` is in the unary library, since one `log` token recovers this column from that one. |
| `none` | — | — | Equivalent to `--no-standardize`. |

`geometric` and `log` require strictly positive columns and raise otherwise.
Rows outside the training range that are non-positive become `NaN` and are
dropped by the usual finite masks rather than aborting the fit.

## Score metric values

All metrics are computed on residuals after the optional affine wrapper
`b0 + b1 * expression`.

| Value | Meaning | Direction |
| --- | --- | --- |
| `"mse"` | Mean squared error. | Lower is better. |
| `"rmse"` | Root mean squared error. | Lower is better. |
| `"mae"` | Mean absolute error. | Lower is better. |
| `"mape"` | Mean absolute percentage error, reported as a percentage. Zero target denominators use a small epsilon. | Lower is better. |
| `"mbd"` | Absolute mean bias deviation. | Lower is better. |
| `"r2"` | Coefficient of determination. | Higher is better. |
| `"adjusted_r2"` | Adjusted R squared using one effective predictor, the generated expression. | Higher is better. |
| `"minimax"` | Worst-case absolute residual (with the intercept at the residuals' mid-range: half their range). | Lower is better. |
| `"lp"` | `(mean abs(r) ** q) ** (1 / q)` with `q = --metric-q` (default 8): a smooth max. | Lower is better. |
| `"max_rel"` | Max relative error of `exp(prediction)` against `exp(y)`, for a log-target fit. | Lower is better. |
| `"max_abs_relative"` | Max absolute relative error on the raw, non-zero targets (either sign), as a fraction. Needs `--const-mode free --no-standardize --no-affine-reward --no-boosting`; see the [neural discovery guide](neural_discovery.md). | Lower is better. |

For `"r2"` and `"adjusted_r2"`, `front.to_frame()` reports the actual metric
value. Pareto dominance still works correctly by maximizing those metrics
internally.

## Pretraining command

`python -m nsr_engine.pretrain` runs the optional synthetic pretraining of the
context-conditioned policy (new in 0.12.0). It trains a context-conditioned
policy and a context-free one for comparison, saves the first to `--output`,
writes both reports to the same path with a `.json` suffix, and prints their
evaluation and final training NLL. Fits never use the checkpoint unless
`ContextConfig(pretrained=...)` names it; see the
[neural upgrade guide](neural_upgrade.md).

```bash
python -m nsr_engine.pretrain --smoke --output ckpt.pt
```

| Argument | Default | Available options | Explanation |
| --- | --- | --- | --- |
| `--output` | required | Path to a file | Where the context-conditioned checkpoint is written; the JSON report goes next to it. |
| `--smoke` | off | Flag | Short run: 60 training steps and 20 evaluation tasks, instead of 2,000 and 200. |
| `--steps` | `None` | Any positive integer | Training steps. Overrides the `--smoke` / full default. |
| `--seed` | `0` | Any integer | Seed for the synthetic tasks and the policies. |
| `--features` | `2` | Any positive integer | Number of input features in the synthetic tasks. |
