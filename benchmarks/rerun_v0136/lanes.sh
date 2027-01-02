#!/bin/sh
# 0.13.6 rerun of every Section 4 experiment of the paper. Four lanes, one fit
# at a time per lane (workers=1), so per-fit seconds stay comparable.
# Usage: sh benchmarks/rerun_v0136/lanes.sh <lane>   (run from repo root)
# Overridable: NSR_PYTHON (interpreter), NSR_RUN_DIR (results folder), NSR_LADDER_SEEDS
# (budget-ladder seeds; the paper's design is "0 1 2"), NSR_BENCH_DEVICE (read by the drivers:
# cpu | cuda | mps | auto; default cpu).
P="${NSR_PYTHON:-.venv/bin/python} -u"; R="${NSR_RUN_DIR:-benchmarks/rerun_v0136}"; B=benchmarks
mkdir -p "$R/logs"
case "$1" in
1)
 $P $B/library_comparison/run_scale_comparison.py --threads-per-fit 1 --methods nsr --rows-only 10000 --timeout 900 --out $R/library/scale_nsr.csv --front-dir $R/library/fronts
 $P $B/library_comparison/run_scale_comparison.py --threads-per-fit 1 --methods nsr --rows-only 10000000 --timeout 3600 --out $R/library/scale_nsr.csv --front-dir $R/library/fronts
 $P $B/timeseries_comparison/run_ts_comparison.py --threads-per-fit 1 --methods nsr --rows-only 10000 --timeout 1800 --out $R/timeseries/ts_nsr.csv
 $P $B/timeseries_comparison/run_ts_comparison.py --threads-per-fit 1 --methods nsr --rows-only 10000000 --timeout 7200 --out $R/timeseries/ts_nsr.csv
 $P $B/policy_contribution/run_policy_contribution.py --workers 1 --out $R/policy_contribution/policy_contribution.csv
 $P $B/policy_contribution/run_budget_ladder.py --workers 1 ${NSR_LADDER_SEEDS:+--seeds $NSR_LADDER_SEEDS} --out $R/policy_contribution/budget_ladder.csv ;;
2)
 $P $B/library_comparison/run_scale_comparison.py --threads-per-fit 1 --methods nsr_full --rows-only 10000000 --timeout 3600 --equations poly_trig_mix bilinear_plus_linear sin_plus_linear product --out $R/library/scale_nsr_full.csv --front-dir $R/library/fronts ;;
5|6)
 # Rebalancing: the full-data library arm is ~60 CPU-hours, so its remaining
 # equations are split over the lanes that finish early. Each part writes its
 # own CSV, seeded with the main one so finished cells are skipped; the
 # analysis concatenates scale_nsr_full*.csv and drops duplicate cells.
 if [ "$1" = 5 ]; then WAIT=4; EQS="sqrt_plus_product square"; else WAIT=1; EQS="square_plus_linear damped_product"; fi
 until grep -q "LANE $WAIT COMPLETE" $R/logs/lane$WAIT.log; do sleep 120; done
 OUT=$R/library/scale_nsr_full_part$1.csv
 [ -f $OUT ] || cp $R/library/scale_nsr_full.csv $OUT
 $P $B/library_comparison/run_scale_comparison.py --threads-per-fit 1 --methods nsr_full --rows-only 10000000 --timeout 3600 --equations $EQS --out $OUT --front-dir $R/library/fronts ;;
3)
 $P $B/timeseries_comparison/run_ts_comparison.py --threads-per-fit 1 --methods nsr_full --rows-only 10000000 --timeout 7200 --out $R/timeseries/ts_nsr_full.csv
 $P $B/nguyen.py --workers 1 --timeout 360 --out $R/referee/nguyen.csv
 $P $B/ablations.py --workers 1 --timeout 420 --out $R/referee/ablations.csv
 $P $B/nguyen.py --hparam --workers 1 --out $R/referee/nguyen_hparam.csv ;;
4)
 $P $B/policy_decisive/run_screening.py --workers 1 --seeds 0 1 2 --out $R/policy_decisive/screening.csv
 $P $B/policy_decisive/run_entropy_tuning.py --workers 1 --out $R/policy_decisive/entropy_tuning.csv
 $P $B/policy_decisive/run_confirmatory.py --workers 1 --out $R/policy_decisive/confirmatory.csv ;;
esac
echo "=== LANE $1 COMPLETE $(date) ==="
