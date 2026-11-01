"""Final pipeline: BM25 candidate generation -> fine-tuned cross-encoder rerank -> top 10.

Produces both:
  - a JSON {query_id: [item_id x10]} for local Recall@10 checks via evaluate.py
  - the Kaggle submission CSV

NOTE on the CSV layout: the exact column names expected by Kaggle were not
known when this was written (no sample_submission.csv had been downloaded
yet). `--format wide` writes query_id,item_id_1..item_id_10; `--format long`
writes one (query_id,item_id) row per rank. Check the real sample
submission once you have it and adjust `write_submission` if neither
matches.
"""
import argparse
import csv
import json

from sentence_transformers.cross_encoder import CrossEncoder
from tqdm import tqdm

from candidates import generate_candidates
from config import CKPT_DIR, CROSS_ENCODER_MAX_LENGTH, STUDENT_ID, SUB_DIR, TOP_K, set_seed
from data_utils import load_catalog, load_test_queries, load_train_gold

N_CANDIDATES = 50


def rerank(reranker: CrossEncoder, query_text: str, candidate_ids: list[str], catalog, k: int = TOP_K):
    pairs = [[query_text, catalog[cid].to_text()] for cid in candidate_ids]
    scores = reranker.predict(pairs)
    ranked = sorted(zip(candidate_ids, scores), key=lambda x: x[1], reverse=True)
    return [cid for cid, _ in ranked[:k]]


def run(instances, reranker_path: str, n_candidates: int = N_CANDIDATES, candidate_method: str = "bm25"):
    catalog = load_catalog()
    reranker = CrossEncoder(reranker_path, max_length=CROSS_ENCODER_MAX_LENGTH)

    candidates_by_query = generate_candidates(candidate_method, instances, k=n_candidates)

    predictions = {}
    for inst in tqdm(instances, desc="Rerank predicting"):
        query_text = inst.to_text()
        candidate_ids = candidates_by_query[inst.query_id]
        predictions[inst.query_id] = rerank(reranker, query_text, candidate_ids, catalog)
    return predictions


def write_submission(predictions: dict[str, list[str]], out_path: str, fmt: str = "wide"):
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if fmt == "wide":
            writer.writerow(["query_id"] + [f"item_id_{i+1}" for i in range(TOP_K)])
            for qid, items in predictions.items():
                writer.writerow([qid] + items)
        else:  # long
            writer.writerow(["query_id", "item_id"])
            for qid, items in predictions.items():
                for item_id in items:
                    writer.writerow([qid, item_id])


def main():
    set_seed()
    ap = argparse.ArgumentParser()
    ap.add_argument("--queries", required=True)
    ap.add_argument("--is-test", action="store_true")
    ap.add_argument("--reranker", default=f"{CKPT_DIR}/ltr_cross_encoder")
    ap.add_argument("--n-candidates", type=int, default=N_CANDIDATES)
    ap.add_argument("--candidate-method", choices=["bm25", "dense"], default="bm25")
    ap.add_argument("--json-out", default=None)
    ap.add_argument("--csv-out", default=None)
    ap.add_argument("--format", choices=["wide", "long"], default="wide")
    args = ap.parse_args()

    loader = load_test_queries if args.is_test else load_train_gold
    instances = loader(args.queries)
    predictions = run(instances, args.reranker, n_candidates=args.n_candidates, candidate_method=args.candidate_method)

    if args.json_out:
        with open(args.json_out, "w", encoding="utf-8") as f:
            json.dump(predictions, f)
        print(f"wrote JSON predictions -> {args.json_out}")

    csv_out = args.csv_out or f"{SUB_DIR}/{STUDENT_ID}_final.csv"
    write_submission(predictions, csv_out, fmt=args.format)
    print(f"wrote submission -> {csv_out}")


if __name__ == "__main__":
    main()
