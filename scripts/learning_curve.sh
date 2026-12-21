#!/usr/bin/env bash
# Milestone 5: fine-tune on the N most recent training games for several N, then
# evaluate every model (plus generic Maia-2) on the same held-out test games.
# Usage: bash scripts/learning_curve.sh beni0995
set -euo pipefail
USER_NAME=${1:?usage: learning_curve.sh <username>}
PY=${PYTHON:-python}
SPLITS=data/splits
OUT=models/personal
PERSONAL=()
for N in 50 200 500 1000; do
  $PY -m chessclone.finetune --train "$SPLITS/${USER_NAME}_train.csv" --val "$SPLITS/${USER_NAME}_val.csv" \
      --out "$OUT/${USER_NAME}_n${N}.pt" --model-type rapid --elo-offset 400 \
      --max-train-games "$N" --epochs 10 --patience 2 --batch-size 256
  PERSONAL+=("n${N}=$OUT/${USER_NAME}_n${N}.pt")
done
PERSONAL+=("all=$OUT/${USER_NAME}_full.pt")
$PY -m chessclone.evaluate --test "$SPLITS/${USER_NAME}_test.csv" --generic rapid:400 \
    --personal "${PERSONAL[@]}" --out "results/${USER_NAME}_learning_curve.md"
