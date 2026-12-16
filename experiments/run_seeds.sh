#!/usr/bin/env bash
# Seed repeats of the main comparison. Same settings as run_ablation.sh except train.seed.
# WAIT_PID: GPU 0 starts only after that process (the ablation queue) exits. Safe to re-run.
set -uo pipefail
cd "$(dirname "$0")/.."
R=${R:-runs/ls100_seeds}; mkdir -p "$R"
A=configs/attentive_mamba_small.yaml; M=configs/baseline_mamba2.yaml
run() { # gpu name config seed
  local gpu=$1 name=$2 cfg=$3 seed=$4
  grep -q '"kind": "done"' "$R/$name/log.jsonl" 2>/dev/null || \
    GPU=$gpu scripts/train_single_gpu.sh "$cfg" "$R/$name" train.seed=$seed >> "$R/$name.out" 2>&1 || { echo "FAILED train $name"; return; }
  [ -f "$R/$name/eval.json" ] || GPU=$gpu scripts/evaluate.sh "$R/$name" >> "$R/$name.out" 2>&1 || { echo "FAILED eval $name"; return; }
  echo "finished $name $(date +%T)"
}
( run 1 attentive_w4_bi_s1 $A 1; run 1 mamba2_bi_s1 $M 1; run 1 mamba2_bi_s2 $M 2 ) &
( while [ -n "${WAIT_PID:-}" ] && kill -0 "$WAIT_PID" 2>/dev/null; do sleep 10; done; run 0 attentive_w4_bi_s2 $A 2 ) &
wait
