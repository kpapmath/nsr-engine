# Pre-registration: arm 3 (progressive + domain) vs baseline

Written 2026-12-16, before any of the runs below were started. The analysis script
`examples/arm3_analysis.py` was written at the same time and is not changed after the runs.

## Question

Does `neural_config=enable("progressive", "domain")` lower the held-out maximum absolute
relative error of the validation-selected model compared with the 0.11.0 default search,
when both get the same constant-solver work?

## Design

- Arms: `baseline` and `domain` (arm 3) from `examples/neural_arms.py`, unchanged settings
  (`settings(smoke=False, max_nodes=59)`).
- Budget: compute-matched (`--budget compute`). Arm 3 stops once its solver work reaches the
  baseline's work for the same seed and split.
- Seeds: 101–120 (20 seeds). None of them was used in an earlier run.
- Datasets: the synthetic `wave` and `surface` targets, 640 rows.
- Splits: `random` (group split 60/20/20) and `stress` (extrapolation split).
- The model is chosen on validation error, then size, then mean error. Test labels are scored
  once per frozen winner.

## Endpoints

- **Primary.** Random split, both datasets pooled: 40 paired differences
  d = E_test(arm 3) − E_test(baseline). Two-sided Wilcoxon signed-rank test, α = 0.05.
  Arm 3 is declared better only if p < 0.05 and the median of d is negative.
- **Secondary** (reported, no claim on their own): the same test per dataset; the stress split,
  pooled and per dataset; the sign test (wins/losses); the worst seed per arm; the median solver
  work and wall time per arm.

## Rules fixed in advance

- If an arm produces no valid test prediction, its E_test is set to +∞, which counts as a loss for
  that arm. Two such failures in one pair give d = 0 and the pair is dropped by the zero-difference
  rule (`zero_method="wilcox"`).
- No seed, dataset or split is excluded or added after the fact. If a run crashes, the crash
  is reported, and no rerun is substituted.
- The 59-node cap and the library defaults are not changed.
