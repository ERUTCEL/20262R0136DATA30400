"""BM25 lexical baseline: catalog metadata is the corpus, review text is the query.

Uses `bm25s` (sparse-matrix BM25) rather than `rank_bm25`: rank_bm25's
get_scores does an O(unique_query_terms x corpus_size) pure-Python scan per
query, which takes ~10s/query against a 50k-item catalog -- far too slow for
~20k train + ~20k test queries. bm25s vectorizes scoring via scipy sparse
matrices and is orders of magnitude faster at this scale.
"""
import argparse
import json
import re

import bm25s
from tqdm import tqdm

from config import CATALOG_PATH, TOP_K, set_seed
from data_utils import ReviewInstance, load_catalog, load_test_queries, load_train_gold

TOKEN_RE = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> list[str]:
    return TOKEN_RE.findall(text.lower())


def build_index(catalog_path: str = CATALOG_PATH):
    catalog = load_catalog(catalog_path)
    item_ids = list(catalog.keys())
    corpus_tokens = [tokenize(catalog[iid].to_text()) for iid in item_ids]
    retriever = bm25s.BM25()
    retriever.index(corpus_tokens)
    return retriever, item_ids


def rank_instances(bm25: "bm25s.BM25", item_ids: list[str], instances: list[ReviewInstance], k: int = TOP_K):
    predictions = {}
    query_tokens = [tokenize(inst.to_text()) for inst in instances]
    batch_size = 256
    for start in tqdm(range(0, len(instances), batch_size), desc="BM25 scoring"):
        batch_insts = instances[start : start + batch_size]
        batch_tokens = query_tokens[start : start + batch_size]
        results, _ = bm25.retrieve(batch_tokens, corpus=item_ids, k=k)
        for inst, row in zip(batch_insts, results):
            predictions[inst.query_id] = [str(x) for x in row]
    return predictions


def main():
    set_seed()
    ap = argparse.ArgumentParser()
    ap.add_argument("--queries", required=True, help="val_split.json or test_queries.json")
    ap.add_argument("--out", required=True, help="output predictions JSON path")
    ap.add_argument("--is-test", action="store_true", help="queries file has no item_id labels")
    ap.add_argument("--k", type=int, default=TOP_K)
    args = ap.parse_args()

    bm25, item_ids = build_index()
    loader = load_test_queries if args.is_test else load_train_gold
    instances = loader(args.queries)
    predictions = rank_instances(bm25, item_ids, instances, k=args.k)

    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(predictions, f)
    print(f"wrote predictions for {len(predictions)} instances -> {args.out}")


if __name__ == "__main__":
    main()
