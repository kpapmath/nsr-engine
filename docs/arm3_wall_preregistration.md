# Pre-registration: arm 3 vs baseline, wall-time matched

Written 2026-12-17, before any registered run. It follows
[arm3_preregistration.md](arm3_preregistration.md), whose compute-matched primary
endpoint was met with arm 3 using about 1.55x the baseline's wall time. The analysis
script is `examples/arm3_wall_analysis.py`. It reuses `describe` from
`examples/arm3_analysis.py`, which is unchanged. Neither script is changed after the runs.

## Question

Does `enable("progressive", "domain")` still lower the held-out maximum absolute relative
error of the validation-selected model when it gets no more wall time than the 0.11.0
default search?

## Design

- Arms: `baseline` and `domain` (arm 3) from `examples/neural_arms.py`, with the settings
  unchanged.
- Budget: `--budget wall --wall-fraction 1.0`. Arm 3's search loop and progressive fits
  stop at the baseline's fit time for the same seed and split. The final front build and
  refinement run after the deadline. There is no solver-work cap.
- Pilot (not registered): seeds 7 and 8, both datasets, random split. Arm 3's fit time was
  1.00–1.07x the baseline's, with about 65% of its solver work. The pilot was used only to
  check the matching. Its errors are not part of any endpoint.
- Seeds: 201–220. None of them has been used before.
- Datasets: synthetic `wave` and `surface`, 640 rows. No real CSV data set was available.
- Splits: `random` and `stress`. There are four processes, one per dataset and split,
  run in parallel on a 4-CPU machine. Both arms of a seed run in the same process, one
  after the other.

## Endpoints

- **Primary.** Random split, pooled over both datasets: 40 paired differences
  d = E_test(arm 3) − E_test(baseline). Two-sided Wilcoxon signed-rank test, α = 0.05.
  The endpoint is met only if p < 0.05 and median d < 0.
- **Matching check.** On the primary pairs, the median of arm 3 fit seconds divided by
  baseline fit seconds must be ≤ 1.10. Otherwise the comparison is reported as not
  wall-matched, whatever its p-value.
- **Secondary** (no claim on their own): each dataset separately, the stress split, the
  sign test, the worst seed, solver work and fit-time ratios.

## Rules fixed in advance

- A missing test prediction counts as E = +∞, the same as in the earlier pre-registration.
- No seed, dataset or split is excluded or added. A crashed or hung cell is reported as
  such and is not rerun inside this registration.
- The 59-node cap and the library defaults are unchanged.
