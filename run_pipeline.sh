#!/usr/bin/env bash
# Reproduces the final submission end to end. Requires data/{catalog,train_gold,test_queries}.json
# and data/category_taxonomy.txt to already be in place (see README.md for the download link).
set -euo pipefail
cd "$(dirname "$0")/src"

echo "[1/5] Checking data files..."
python data_utils.py

echo "[2/5] Building local train/val split..."
python split.py

echo "[3/5] BM25 baseline (val) ..."
python bm25_baseline.py --queries ../data/val_split.json --out ../checkpoints/val_bm25.json
python evaluate.py --predictions ../checkpoints/val_bm25.json --gold ../data/val_split.json

echo "[4/5] Fine-tuning learning-to-rank reranker..."
python ltr_finetune.py --train ../data/train_split.json

echo "[4/5] Reranking val set and checking Recall@10..."
python predict.py --queries ../data/val_split.json --json-out ../checkpoints/val_rerank.json --csv-out /dev/null
python evaluate.py --predictions ../checkpoints/val_rerank.json --gold ../data/val_split.json

echo "[5/5] Generating final Kaggle submission on test_queries.json..."
python predict.py --queries ../data/test_queries.json --is-test --csv-out ../submissions/${STUDENT_ID:-CHANGE_ME}_final.csv

echo "Done. Submission written to submissions/${STUDENT_ID:-CHANGE_ME}_final.csv"
