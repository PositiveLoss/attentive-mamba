#!/usr/bin/env bash
# The 37M Attentive ConMamba continued on yodas_xl + radiofree-asr (configs/yodas_xl_conmamba_small_radiofree.yaml),
# both GPUs, then the usual evaluation. Needs ROOT/train-radiofree.jsonl from experiments/prepare_radiofree.py.
set -uo pipefail
cd "$(dirname "$0")/.."
R=${R:-runs/yodas_xl_conmamba}; name=small_rf
grep -q '"kind": "done"' "$R/$name/log.jsonl" 2>/dev/null || \
  scripts/train_ddp.sh configs/yodas_xl_conmamba_small_radiofree.yaml "$R/$name" >> "$R/$name.out" 2>&1 || \
  { echo "FAILED train $name"; exit 1; }
[ -f "$R/$name/eval.json" ] || scripts/evaluate.sh "$R/$name" --splits fleurs-test fleurs-dev test test-cs \
  >> "$R/$name.out" 2>&1 || { echo "FAILED eval $name"; exit 1; }
echo "finished $name $(date +%T)"
