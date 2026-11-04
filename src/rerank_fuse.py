"""Score a candidate pool from several channels with the cross-encoder.

Channels: catalog dense retrieval (top --n-dense) plus, optionally, the
train-review memory (top --n-memory per method). The union is scored by the
reranker once; fuse.py then blends the reranker rank with each channel's
rank, so channel weights can be tuned without re-scoring.

Output per query: {"candidates": [...], "ce": [...], "ranks": {channel: [item_id, ...]}}
"""
import argparse
import json

import torch
from sentence_transformers.cross_encoder import CrossEncoder
from tqdm import tqdm

from candidates import generate_candidates
from config import set_seed
from data_utils import load_catalog, load_test_queries, load_train_gold
from dense_retrieval import load_query_format
from memory import memory_rank


def main():
    set_seed()
    ap = argparse.ArgumentParser()
    ap.add_argument("--queries", required=True)
    ap.add_argument("--is-test", action="store_true")
    ap.add_argument("--memory", nargs="*", default=[], help="labelled files used as review memory")
    ap.add_argument("--memory-methods", nargs="*", default=["dense", "bm25"])
    ap.add_argument("--dense-model", required=True)
    ap.add_argument("--reranker", required=True)
    ap.add_argument("--n-dense", type=int, default=100)
    ap.add_argument("--n-memory", type=int, default=20)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    instances = (load_test_queries if args.is_test else load_train_gold)(args.queries)
    channels = {"dense": generate_candidates("dense", instances, k=args.n_dense, dense_model=args.dense_model)}
    if args.memory:
        entries = [e for path in args.memory for e in load_train_gold(path)]
        print(f"memory: {len(entries)} labelled instances from {args.memory}")
        for m in args.memory_methods:
            channels[f"mem_{m}"] = memory_rank(entries, instances, m, args.n_memory, dense_model=args.dense_model)

    catalog = load_catalog()
    fmt = load_query_format(args.reranker)
    wpr = fmt.get("words_per_review") or None
    reranker = CrossEncoder(args.reranker, max_length=fmt.get("max_length", 512))
    if torch.cuda.is_available():
        reranker.model.half()

    out = {}
    for inst in tqdm(instances, desc="Cross-encoder scoring"):
        qid = inst.query_id
        ranks = {name: run[qid] for name, run in channels.items()}
        cands = list(dict.fromkeys(cid for run in ranks.values() for cid in run))
        q = inst.to_text(wpr)
        ce = reranker.predict([[q, catalog[c].to_text()] for c in cands], batch_size=128, show_progress_bar=False)
        out[qid] = {"candidates": cands, "ce": [float(x) for x in ce], "ranks": ranks}

    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out, f)
    print(f"wrote {len(out)} scored pools -> {args.out}")


if __name__ == "__main__":
    main()
