#!/usr/bin/env bash
# Conformer blocks with a bidirectional Attentive Mamba or Mamba2 mixer in place of self-attention.
# Three seeds each, same data and recipe as run_seeds.sh. Safe to re-run.
set -uo pipefail
cd "$(dirname "$0")/.."
R=${R:-runs/ls100_conmamba}; mkdir -p "$R"
run() { # gpu mixer seed
  local gpu=$1 cfg=configs/conmamba_$2.yaml name=$2_s$3 seed=$3
  grep -q '"kind": "done"' "$R/$name/log.jsonl" 2>/dev/null || \
    GPU=$gpu scripts/train_single_gpu.sh "$cfg" "$R/$name" train.seed=$seed >> "$R/$name.out" 2>&1 || { echo "FAILED train $name"; return; }
  [ -f "$R/$name/eval.json" ] || GPU=$gpu scripts/evaluate.sh "$R/$name" >> "$R/$name.out" 2>&1 || { echo "FAILED eval $name"; return; }
  echo "finished $name $(date +%T)"
}
( run 0 attentive_mamba 0; run 0 mamba2 1; run 0 attentive_mamba 2 ) &
( run 1 mamba2 0; run 1 attentive_mamba 1; run 1 mamba2 2 ) &
wait
