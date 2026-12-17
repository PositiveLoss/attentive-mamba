#!/usr/bin/env bash
# ConMamba (Attentive Mamba mixer) variants aimed at long input: LayerNorm in the conv module, and training on
# packed 30-120 s pieces. Three seeds each, same recipe as run_conmamba.sh. Safe to re-run.
set -uo pipefail
cd "$(dirname "$0")/.."
R=${R:-runs/ls100_conmamba_long}; mkdir -p "$R"
run() { # gpu variant seed
  local gpu=$1 cfg=configs/conmamba_attentive_mamba_$2.yaml name=$2_s$3 seed=$3
  grep -q '"kind": "done"' "$R/$name/log.jsonl" 2>/dev/null || \
    GPU=$gpu scripts/train_single_gpu.sh "$cfg" "$R/$name" train.seed=$seed >> "$R/$name.out" 2>&1 || { echo "FAILED train $name"; return; }
  [ -f "$R/$name/eval.json" ] || GPU=$gpu scripts/evaluate.sh "$R/$name" >> "$R/$name.out" 2>&1 || { echo "FAILED eval $name"; return; }
  echo "finished $name $(date +%T)"
}
( run 0 concat 0; run 0 ln 1; run 0 concat 2 ) &
( run 1 ln 0; run 1 concat 1; run 1 ln 2 ) &
wait
