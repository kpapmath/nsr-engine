#!/bin/sh
# Registered compute-matched run: 4 workers, disjoint (suite, seed) shares.
cd "$(dirname "$0")/../.."
PY=.venv/bin/python
OUT=docs/separable_fix_runs
for k in 0 1 2 3; do
  (
    GS=""; for s in $(seq $((501 + k)) 4 530); do GS="$GS $s"; done
    AS=""; for s in $(seq $((601 + k)) 4 620); do AS="$AS $s"; done
    $PY examples/separable_fix_arms.py --budget compute --suites g --seeds $GS --output $OUT/compute_w$k.jsonl
    $PY examples/separable_fix_arms.py --budget compute --suites a b c1 c2 d e --seeds $AS --output $OUT/compute_w$k.jsonl
  ) > $OUT/compute_w$k.log 2>&1 &
done
wait
