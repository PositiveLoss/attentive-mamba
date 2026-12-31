#!/usr/bin/env bash
# The 107M base_yo continued on the audited 5056 h plus audiobooks-xxl-asr: base_ab (half the audiobooks, stopped after
# epoch 1 of 2 as its language tags fell), then base_ab2 (1 epoch, 30% of them) and base_ab3 (1 epoch, 10%).
# base_ab4 (STAGES=base_ab4) is base_ab3 trained 8 more epochs on the same mix.
# wide, wide2 (STAGES="wide wide2") are a 190M model (d_model 1024) trained from scratch on that mix.
# Each stage resumes or is skipped when done, so it can simply run again.
set -uo pipefail
cd "$(dirname "$0")/.."
R=${R:-runs/yodas_xl_conmamba}
for name in ${STAGES:-base_ab2 base_ab3}; do
  grep -q '"kind": "done"' "$R/$name/log.jsonl" 2>/dev/null || \
    scripts/train_ddp.sh "configs/yodas_xl_conmamba_$name.yaml" "$R/$name" >> "$R/$name.out" 2>&1 || \
    { echo "FAILED train $name"; exit 1; }
  [ -f "$R/$name/eval.json" ] || scripts/evaluate.sh "$R/$name" --splits fleurs-test fleurs-dev test test-cs test-cs-pause \
    >> "$R/$name.out" 2>&1 || { echo "FAILED eval $name"; exit 1; }
  echo "finished $name $(date +%T)"
done
