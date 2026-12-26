#!/usr/bin/env bash
# The base_clean model fine-tuned for language switches (configs/yodas_xl_conmamba_base_cs.yaml), both GPUs, then
# the usual evaluation. Needs runs/yodas_xl_conmamba/base_clean/best.pt and the clean/ manifests of
# experiments/audit_clean.py.
set -uo pipefail
cd "$(dirname "$0")/.."
R=${R:-runs/yodas_xl_conmamba}; name=base_cs
grep -q '"kind": "done"' "$R/$name/log.jsonl" 2>/dev/null || \
  scripts/train_ddp.sh configs/yodas_xl_conmamba_base_cs.yaml "$R/$name" >> "$R/$name.out" 2>&1 || \
  { echo "FAILED train $name"; exit 1; }
[ -f "$R/$name/eval.json" ] || scripts/evaluate.sh "$R/$name" --splits fleurs-test fleurs-dev test test-cs test-cs-pause \
  >> "$R/$name.out" 2>&1 || { echo "FAILED eval $name"; exit 1; }
echo "finished $name $(date +%T)"
