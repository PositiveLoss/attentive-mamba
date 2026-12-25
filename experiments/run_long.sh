#!/usr/bin/env bash
# The 107M Attentive ConMamba (tags/last.pt) continued on the 5090 h set with training pieces of up to 5 minutes
# (configs/yodas_xl_conmamba_base_long.yaml), both GPUs, then the usual evaluation. Needs the manifests of
# experiments/prepare_radiofree.py and experiments/prepare_extra.py.
set -uo pipefail
cd "$(dirname "$0")/.."
R=${R:-runs/yodas_xl_conmamba}; name=base_long
grep -q '"kind": "done"' "$R/$name/log.jsonl" 2>/dev/null || \
  scripts/train_ddp.sh configs/yodas_xl_conmamba_base_long.yaml "$R/$name" >> "$R/$name.out" 2>&1 || \
  { echo "FAILED train $name"; exit 1; }
[ -f "$R/$name/eval.json" ] || scripts/evaluate.sh "$R/$name" --splits fleurs-test fleurs-dev test test-cs \
  >> "$R/$name.out" 2>&1 || { echo "FAILED eval $name"; exit 1; }
echo "finished $name $(date +%T)"
