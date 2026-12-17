#!/usr/bin/env bash
# Attention baselines, three seeds each, same data and recipe as run_seeds.sh. Safe to re-run.
set -uo pipefail
cd "$(dirname "$0")/.."
R=${R:-runs/ls100_attention}; mkdir -p "$R"
run() { # gpu config-suffix run-prefix seed
  local gpu=$1 cfg=configs/baseline_$2.yaml name=$3_s$4 seed=$4
  grep -q '"kind": "done"' "$R/$name/log.jsonl" 2>/dev/null || \
    GPU=$gpu scripts/train_single_gpu.sh "$cfg" "$R/$name" train.seed=$seed >> "$R/$name.out" 2>&1 || { echo "FAILED train $name"; return; }
  [ -f "$R/$name/eval.json" ] || GPU=$gpu scripts/evaluate.sh "$R/$name" >> "$R/$name.out" 2>&1 || { echo "FAILED eval $name"; return; }
  echo "finished $name $(date +%T)"
}
( run 1 conformer conformer_5L 0; run 1 transformer_rel transformer_rel 0; run 1 conformer conformer_5L 2 ) &
( run 0 conformer conformer_5L 1; run 0 transformer_rel transformer_rel 1; run 0 transformer_rel transformer_rel 2
  for s in 0 1 2; do run 0 transformer transformer $s; done ) &
wait
