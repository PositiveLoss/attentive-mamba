#!/usr/bin/env bash
# Ablation on train-clean-100: one run per GPU, same tokenizer, data, frontend, schedule and seed.
# Safe to re-run: finished runs are skipped, interrupted ones resume from last.pt.
set -uo pipefail
cd "$(dirname "$0")/.."
R=${R:-runs/ls100}; mkdir -p "$R"
A=configs/attentive_mamba_small.yaml; M=configs/baseline_mamba2.yaml
run() { # gpu name config overrides...
  local gpu=$1 name=$2 cfg=$3; shift 3
  grep -q '"kind": "done"' "$R/$name/log.jsonl" 2>/dev/null || \
    GPU=$gpu scripts/train_single_gpu.sh "$cfg" "$R/$name" "$@" >> "$R/$name.out" 2>&1 || { echo "FAILED train $name"; return; }
  [ -f "$R/$name/eval.json" ] || GPU=$gpu scripts/evaluate.sh "$R/$name" >> "$R/$name.out" 2>&1 || { echo "FAILED eval $name"; return; }
  echo "finished $name $(date +%T)"
}
( run 0 attentive_w4_bi $A; run 0 attentive_w2_bi $A model.attention_window=2; run 0 attentive_w4_uni $A model.bidirectional=false ) &
( run 1 mamba2_bi $M; run 1 attentive_w8_bi $A model.attention_window=8; run 1 mamba2_uni $M model.bidirectional=false ) &
wait
