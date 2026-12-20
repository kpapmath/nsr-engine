#!/bin/sh
# Registered wall-matched secondary: base, sep013, child; 3 workers.
cd "$(dirname "$0")/../.."
PY=.venv/bin/python
OUT=docs/separable_fix_runs
for k in 0 1 2; do
  (
    GS=""; for s in $(seq $((501 + k)) 3 530); do GS="$GS $s"; done
    AS=""; for s in $(seq $((601 + k)) 3 620); do AS="$AS $s"; done
    $PY examples/separable_fix_arms.py --budget wall --arms base sep013 child --suites g --seeds $GS --output $OUT/wall_w$k.jsonl
    $PY examples/separable_fix_arms.py --budget wall --arms base sep013 child --suites a b c1 c2 d e --seeds $AS --output $OUT/wall_w$k.jsonl
  ) > $OUT/wall_w$k.log 2>&1 &
done
wait
