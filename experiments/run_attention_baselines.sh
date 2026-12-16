#!/usr/bin/env bash
# Transformer and Conformer, three seeds each, same data and recipe as run_seeds.sh. Safe to re-run.
set -uo pipefail
cd "$(dirname "$0")/.."
R=${R:-runs/ls100_attention}; mkdir -p "$R"
run() { # gpu architecture seed
  local gpu=$1 cfg=configs/baseline_$2.yaml name=$2_s$3 seed=$3
  grep -q '"kind": "done"' "$R/$name/log.jsonl" 2>/dev/null || \
    GPU=$gpu scripts/train_single_gpu.sh "$cfg" "$R/$name" train.seed=$seed >> "$R/$name.out" 2>&1 || { echo "FAILED train $name"; return; }
  [ -f "$R/$name/eval.json" ] || GPU=$gpu scripts/evaluate.sh "$R/$name" >> "$R/$name.out" 2>&1 || { echo "FAILED eval $name"; return; }
  echo "finished $name $(date +%T)"
}
# A conformer run takes about as long as three transformer runs.
( run 1 conformer 0; run 1 conformer 1 ) &
( run 0 transformer 0; run 0 transformer 1; run 0 transformer 2; run 0 conformer 2 ) &
wait
