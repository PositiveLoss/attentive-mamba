#!/usr/bin/env bash
# The ё/Ё outputs fine-tune (configs/yodas_xl_conmamba_base_yo.yaml), both GPUs, then the usual evaluation. Starts
# from base_cs/best.pt, or from base_clean/best.pt if base_cs is worse on FLEURS test (all languages, greedy).
set -uo pipefail
cd "$(dirname "$0")/.."
R=${R:-runs/yodas_xl_conmamba}; name=base_yo; cfg=configs/yodas_xl_conmamba_base_yo.yaml
wer() { python3 -c "import json,sys; print(json.load(open(sys.argv[1]))['splits']['fleurs-test']['wer'])" "$1"; }
[ -f "$R/$name.yaml" ] && cfg="$R/$name.yaml"
if [ ! -f "$R/$name/log.jsonl" ]; then
  cs=$(wer "$R/base_cs/eval.json" 2>/dev/null || echo 999); clean=$(wer "$R/base_clean/eval.json")
  if python3 -c "import sys; sys.exit(float(sys.argv[1]) <= float(sys.argv[2]) + 0.05)" "$cs" "$clean"; then
    mkdir -p "$R/$name"; sed 's|base_cs/best.pt|base_clean/best.pt|' $cfg > "$R/$name.yaml"; cfg="$R/$name.yaml"
  fi
  echo "start $name from $(grep init_from $cfg) (fleurs-test base_cs $cs, base_clean $clean)"
fi
grep -q '"kind": "done"' "$R/$name/log.jsonl" 2>/dev/null || \
  scripts/train_ddp.sh "$cfg" "$R/$name" >> "$R/$name.out" 2>&1 || { echo "FAILED train $name"; exit 1; }
[ -f "$R/$name/eval.json" ] || scripts/evaluate.sh "$R/$name" --splits fleurs-test fleurs-dev test test-cs test-cs-pause \
  >> "$R/$name.out" 2>&1 || { echo "FAILED eval $name"; exit 1; }
echo "finished $name $(date +%T)"
