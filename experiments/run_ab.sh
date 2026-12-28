#!/usr/bin/env bash
# The 37M model continued with Yehor/audiobooks-xxl-asr (configs/yodas_xl_conmamba_small_ab.yaml). Needs
# DATA/train-audiobooks.jsonl (experiments/prepare_audiobooks.py). The audiobook clips are first audited by the 107M
# base_yo model (runs/yodas_xl_conmamba/audit_ab: base_yo's best.pt linked, --train train-audiobooks), as the other sets were by base_long; then training on both GPUs and the usual evaluation.
set -uo pipefail
cd "$(dirname "$0")/.."
R=${R:-runs/yodas_xl_conmamba}; DATA=/home/yehor/data/yodas-xl; A=$R/audit_ab/audit; name=small_ab
PY=${AUDIT_PY:-.venv/bin/python}  # audit_analyze.py needs rapidfuzz
if [ ! -f "$DATA/clean/train-audiobooks.jsonl" ]; then
  mkdir -p "$A"
  for k in 0 1; do
    CUDA_VISIBLE_DEVICES=$k PYTHONPATH=src .venv/bin/python experiments/audit_train.py "$R/audit_ab" "$A" \
      --shard $k --shards 2 --train train-audiobooks > "$A/shard$k.out" 2>&1 &
  done
  wait
  grep -q . "$A/shard0.jsonl" && grep -q . "$A/shard1.jsonl" || { echo "FAILED audit"; exit 1; }
  $PY experiments/audit_analyze.py "$A" > "$A/analyze.out" 2>&1 || { echo "FAILED analyze"; exit 1; }
  .venv/bin/python experiments/audit_clean.py "$A" "$DATA" train-audiobooks --drop-heard ru:uk > "$A/clean.out" 2>&1 || \
    { echo "FAILED clean"; exit 1; }
  echo "audit done $(date +%T): $(cat "$A/clean.json")"
fi
grep -q '"kind": "done"' "$R/$name/log.jsonl" 2>/dev/null || \
  scripts/train_ddp.sh configs/yodas_xl_conmamba_small_ab.yaml "$R/$name" >> "$R/$name.out" 2>&1 || \
  { echo "FAILED train $name"; exit 1; }
[ -f "$R/$name/eval.json" ] || scripts/evaluate.sh "$R/$name" --splits fleurs-test fleurs-dev test test-cs test-cs-pause \
  >> "$R/$name.out" 2>&1 || { echo "FAILED eval $name"; exit 1; }
echo "finished $name $(date +%T)"
# small_ab2: one more epoch with 30% of the audiobooks, which small_ab's short Russian clips tagged <uk> asked for
name=small_ab2
grep -q '"kind": "done"' "$R/$name/log.jsonl" 2>/dev/null || \
  scripts/train_ddp.sh configs/yodas_xl_conmamba_small_ab2.yaml "$R/$name" >> "$R/$name.out" 2>&1 || \
  { echo "FAILED train $name"; exit 1; }
[ -f "$R/$name/eval.json" ] || scripts/evaluate.sh "$R/$name" --splits fleurs-test fleurs-dev test test-cs test-cs-pause \
  >> "$R/$name.out" 2>&1 || { echo "FAILED eval $name"; exit 1; }
echo "finished $name $(date +%T)"
# small_ab3: and one more with 10%, as small_ab2 still tagged short Russian clips <uk>
name=small_ab3
grep -q '"kind": "done"' "$R/$name/log.jsonl" 2>/dev/null || \
  scripts/train_ddp.sh configs/yodas_xl_conmamba_small_ab3.yaml "$R/$name" >> "$R/$name.out" 2>&1 || \
  { echo "FAILED train $name"; exit 1; }
[ -f "$R/$name/eval.json" ] || scripts/evaluate.sh "$R/$name" --splits fleurs-test fleurs-dev test test-cs test-cs-pause \
  >> "$R/$name.out" 2>&1 || { echo "FAILED eval $name"; exit 1; }
echo "finished $name $(date +%T)"
