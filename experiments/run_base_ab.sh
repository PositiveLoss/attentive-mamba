#!/usr/bin/env bash
# The 107M base_yo continued on the audited 5056 h plus audiobooks-xxl-asr: base_ab (2 epochs, half the audiobooks),
# then base_ab2 (1 epoch, 10% of them). Each stage resumes or is skipped when done, so it can simply run again.
set -uo pipefail
cd "$(dirname "$0")/.."
R=${R:-runs/yodas_xl_conmamba}
for name in base_ab base_ab2; do
  grep -q '"kind": "done"' "$R/$name/log.jsonl" 2>/dev/null || \
    scripts/train_ddp.sh "configs/yodas_xl_conmamba_$name.yaml" "$R/$name" >> "$R/$name.out" 2>&1 || \
    { echo "FAILED train $name"; exit 1; }
  [ -f "$R/$name/eval.json" ] || scripts/evaluate.sh "$R/$name" --splits fleurs-test fleurs-dev test test-cs test-cs-pause \
    >> "$R/$name.out" 2>&1 || { echo "FAILED eval $name"; exit 1; }
  echo "finished $name $(date +%T)"
done
