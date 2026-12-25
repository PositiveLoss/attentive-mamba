#!/usr/bin/env bash
# The 37M Attentive ConMamba continued once more, on yodas_xl + radiofree-asr + VoxPopuli en + Russian LibriSpeech +
# Common Voice ru (configs/yodas_xl_conmamba_small_extra.yaml), both GPUs, then the usual evaluation. Needs the
# manifests of experiments/prepare_radiofree.py and experiments/prepare_extra.py.
set -uo pipefail
cd "$(dirname "$0")/.."
R=${R:-runs/yodas_xl_conmamba}; name=small_extra
grep -q '"kind": "done"' "$R/$name/log.jsonl" 2>/dev/null || \
  scripts/train_ddp.sh configs/yodas_xl_conmamba_small_extra.yaml "$R/$name" >> "$R/$name.out" 2>&1 || \
  { echo "FAILED train $name"; exit 1; }
[ -f "$R/$name/eval.json" ] || scripts/evaluate.sh "$R/$name" --splits fleurs-test fleurs-dev test test-cs \
  >> "$R/$name.out" 2>&1 || { echo "FAILED eval $name"; exit 1; }
echo "finished $name $(date +%T)"
