"""BM25 lexical baseline: catalog metadata is the corpus, review text is the query."""
import argparse
import json
import re

from rank_bm25 import BM25Okapi
from tqdm import tqdm

from config import CATALOG_PATH, TOP_K, set_seed
from data_utils import ReviewInstance, load_catalog, load_test_queries, load_train_gold

TOKEN_RE = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> list[str]:
    return TOKEN_RE.findall(text.lower())


def build_index(catalog_path: str = CATALOG_PATH):
    catalog = load_catalog(catalog_path)
    item_ids = list(catalog.keys())
    corpus = [tokenize(catalog[iid].to_text()) for iid in item_ids]
    bm25 = BM25Okapi(corpus)
    return bm25, item_ids


def rank_instances(bm25: BM25Okapi, item_ids: list[str], instances: list[ReviewInstance], k: int = TOP_K):
    predictions = {}
    for inst in tqdm(instances, desc="BM25 scoring"):
        query_tokens = tokenize(inst.to_text())
        scores = bm25.get_scores(query_tokens)
        top_idx = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:k]
        predictions[inst.query_id] = [item_ids[i] for i in top_idx]
    return predictions


def main():
    set_seed()
    ap = argparse.ArgumentParser()
    ap.add_argument("--queries", required=True, help="val_split.json or test_queries.json")
    ap.add_argument("--out", required=True, help="output predictions JSON path")
    ap.add_argument("--is-test", action="store_true", help="queries file has no item_id labels")
    args = ap.parse_args()

    bm25, item_ids = build_index()
    loader = load_test_queries if args.is_test else load_train_gold
    instances = loader(args.queries)
    predictions = rank_instances(bm25, item_ids, instances)

    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(predictions, f)
    print(f"wrote predictions for {len(predictions)} instances -> {args.out}")


if __name__ == "__main__":
    main()
