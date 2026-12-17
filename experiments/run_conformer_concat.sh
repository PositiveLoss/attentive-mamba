#!/usr/bin/env bash
# Conformer 5 x 256 trained on packed 30-120 s pieces, three seeds: the attention reference for
# run_conmamba_long.sh. WAIT_PID: start only after that process ends. Safe to re-run.
set -uo pipefail
cd "$(dirname "$0")/.."
while [ -n "${WAIT_PID:-}" ] && kill -0 "$WAIT_PID" 2>/dev/null; do sleep 30; done
R=${R:-runs/ls100_conformer_concat}; mkdir -p "$R"
run() { # gpu seed
  local gpu=$1 name=conformer_concat_s$2 seed=$2
  grep -q '"kind": "done"' "$R/$name/log.jsonl" 2>/dev/null || \
    GPU=$gpu scripts/train_single_gpu.sh configs/baseline_conformer_concat.yaml "$R/$name" train.seed=$seed >> "$R/$name.out" 2>&1 || { echo "FAILED train $name"; return; }
  [ -f "$R/$name/eval.json" ] || GPU=$gpu scripts/evaluate.sh "$R/$name" >> "$R/$name.out" 2>&1 || { echo "FAILED eval $name"; return; }
  echo "finished $name $(date +%T)"
}
( run 0 0; run 0 2 ) &
( run 1 1 ) &
wait
