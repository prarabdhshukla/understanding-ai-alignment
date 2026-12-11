#!/usr/bin/env bash
# Usage: run_linking.sh CORPUS OUT_DIR [GPUS] [PROCS_PER_GPU]
set -euo pipefail
CORPUS=$1
OUT=$2
GPUS=${3:-8}
PER_GPU=${4:-2}
WS=$((GPUS * PER_GPU))
mkdir -p "$OUT"

for r in $(seq 0 $((WS - 1))); do
  name=$(printf %02d "$r")
  CUDA_VISIBLE_DEVICES=$((r / PER_GPU)) python "$(dirname "$0")/detect_mentions.py" \
    --corpus_path "$CORPUS" --output_path "$OUT/rank_$name.jsonl" \
    --rank "$r" --world_size "$WS" > "$OUT/rank_$name.log" 2>&1 &
done

failed=0
for pid in $(jobs -p); do wait "$pid" || failed=$((failed + 1)); done
echo "done, $failed failed"
