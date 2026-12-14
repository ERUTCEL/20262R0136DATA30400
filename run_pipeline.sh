#!/usr/bin/env bash
# Reproduces the final Kaggle submission (B + D + E + F bi-encoder ensemble + dated review memory, Recall@10 0.84640).
#
#   ./run_pipeline.sh
#
# Needs data/{catalog,train_gold,test_queries}.json and data/category_taxonomy.txt (see README.md).
# Every stage is skipped when its output already exists, so the script can be re-run after an
# interruption, and it can start from the released checkpoints or embeddings (README.md, "Released
# files"): with checkpoints/emb7_B, emb9_D, emb10_E and emb11_F in place only the last stage runs
# (CPU, about 10 minutes). Stages 2-7 need a GPU (one NVIDIA L4 24 GB: arm B 25 min, arm D 2.4 h,
# arm E 2.8 h, arm F 2.9 h; arm C was not timed).
set -euo pipefail
export PYTHONIOENCODING=utf-8   # review text contains emoji; avoids console encoding errors
cd "$(dirname "$0")"

PY=${PYTHON:-python}
STUDENT_ID=${STUDENT_ID:-2022130213}
OUT=submissions/${STUDENT_ID}_final.csv
TRAIN=data/train_split.json
VAL=data/val_split.json

has_model() { [ -f "$1/modules.json" ]; }
has_emb() { [ -f "$1/catalog.npy" ] && [ -f "$1/test.npy" ] && [ -f "$1/train.npy" ] && [ -f "$1/val.npy" ]; }

echo "[1/8] train/val split (18,000 / 2,000 instances, seed 42)"
if [ ! -f "$TRAIN" ] || [ ! -f "$VAL" ]; then
  (cd src && "$PY" data_utils.py && "$PY" split.py)
fi

if has_emb checkpoints/emb7_B; then
  echo "[2/8] arm B: embeddings found, skipping training"
else
  echo "[2/8] arm B: all-MiniLM-L6-v2, 8 epochs, batch 64"
  has_model checkpoints/bi7_B || "$PY" src/biencoder_v7.py --train "$TRAIN" --val "$VAL" \
    --base-model sentence-transformers/all-MiniLM-L6-v2 --out checkpoints/bi7_B \
    --epochs 8 --batch-size 64 --chunk 0 --review-weight 1.0 --mine-at 0 3 6 --eval-every 2
fi

if has_emb checkpoints/emb9_D; then
  echo "[3/8] arm C and [4/8] arm D: embeddings found, skipping training"
else
  echo "[3/8] arm C: all-mpnet-base-v2, first 2 epochs of an 8-epoch schedule, batch 16"
  # Our run was cut after the epoch-2 checkpoint; 2250 steps = 2 epochs of 18,000 / 16 batches.
  has_model checkpoints/bi7_C || has_model checkpoints/bi9_D || "$PY" src/biencoder_v7.py --train "$TRAIN" --val "$VAL" \
    --base-model sentence-transformers/all-mpnet-base-v2 --out checkpoints/bi7_C \
    --epochs 8 --batch-size 16 --chunk 0 --review-weight 1.0 --mine-at 0 3 6 --eval-every 2 --max-steps 2250

  echo "[4/8] arm D: continue arm C for 6 epochs, batch 64 with gradient cache"
  has_model checkpoints/bi9_D || "$PY" src/biencoder_v7.py --train "$TRAIN" --val "$VAL" \
    --base-model checkpoints/bi7_C --out checkpoints/bi9_D \
    --epochs 6 --batch-size 64 --chunk 32 --review-weight 1.0 --mine-at 0 2 4 --eval-every 2
fi

if has_emb checkpoints/emb11_F; then
  echo "[5/8] arm E and [6/8] arm F: embeddings found, skipping training"
else
  echo "[5/8] arm E: all-roberta-large-v1, 4 epochs, batch 64 with gradient cache"
  has_model checkpoints/bi10_E || has_model checkpoints/bi11_F || "$PY" src/biencoder_v7.py --train "$TRAIN" --val "$VAL" \
    --base-model sentence-transformers/all-roberta-large-v1 --out checkpoints/bi10_E \
    --epochs 4 --batch-size 64 --chunk 12 --review-weight 1.0 --mine-at 0 2 --eval-every 1 --resume

  echo "[6/8] arm F: continue arm E for 4 epochs"
  has_model checkpoints/bi11_F || "$PY" src/biencoder_v7.py --train "$TRAIN" --val "$VAL" \
    --base-model checkpoints/bi10_E --out checkpoints/bi11_F \
    --epochs 4 --batch-size 64 --chunk 12 --review-weight 1.0 --mine-at 0 2 --eval-every 1 --resume
fi

echo "[7/8] export catalog / query / review-memory embeddings"
has_emb checkpoints/emb7_B || "$PY" src/export_embeddings.py --model checkpoints/bi7_B --out checkpoints/emb7_B
has_emb checkpoints/emb9_D || "$PY" src/export_embeddings.py --model checkpoints/bi9_D --out checkpoints/emb9_D
has_emb checkpoints/emb10_E || "$PY" src/export_embeddings.py --model checkpoints/bi10_E --out checkpoints/emb10_E
has_emb checkpoints/emb11_F || "$PY" src/export_embeddings.py --model checkpoints/bi11_F --out checkpoints/emb11_F

echo "[8/8] ensemble + inverted softmax + train-review memory with review-date proximity / overlap"
echo "      + capacity penalty on train products -> $OUT"
WO=0.05 TAU=0.22 VARIANTS="final:20:0.5" OUT="$OUT" "$PY" analysis/make_sub_claim.py .

echo "Done: $OUT"
