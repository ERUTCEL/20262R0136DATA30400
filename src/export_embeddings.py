"""Export normalised embeddings of a bi-encoder for offline (CPU) fusion analyses.

Writes <out>/<name>.npy (float16) + <name>_ids.json for:
  catalog  -- all 50,000 items (metadata text)
  val      -- val queries, 5 reviews          val_q3 / val_m2 -- 3 / 2 review split (seed 42)
  train    -- memory queries, 5 reviews       train_m2        -- 2 random reviews (seed 42)
  test     -- test queries, 5 reviews
The split-review sets reproduce analysis/encode_queries.py exactly (same seed, same order).
"""
import argparse
import json
import os
import random

import numpy as np
from sentence_transformers import SentenceTransformer

from biencoder_v7 import encode, fmt_reviews, review_texts
from config import DATA_DIR, SEED, set_seed
from data_utils import load_catalog
from dense_retrieval import query_words_per_review


def main():
    set_seed()
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--train", default=os.path.join(DATA_DIR, "train_split.json"))
    ap.add_argument("--val", default=os.path.join(DATA_DIR, "val_split.json"))
    ap.add_argument("--test", default=os.path.join(DATA_DIR, "test_queries.json"))
    ap.add_argument("--limit", type=int, default=0, help="smoke test: first N of every set")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    wpr = query_words_per_review(args.model) or 50
    load = lambda p: json.load(open(p, encoding="utf-8"))
    val, test, train = load(args.val), load(args.test), load(args.train)
    catalog = load_catalog()
    if args.limit:
        val, test, train = val[: args.limit], test[: args.limit], train[: args.limit]
        catalog = dict(list(catalog.items())[: args.limit])

    rng = random.Random(SEED)
    sets = {"val": ([q["query_id"] for q in val], [fmt_reviews(review_texts(q), wpr) for q in val])}
    q3, m2 = [], []
    for q in val:
        idx = list(range(5))
        rng.shuffle(idx)
        t = review_texts(q)
        q3.append(fmt_reviews([t[i] for i in sorted(idx[:3])], wpr))
        m2.append(fmt_reviews([t[i] for i in sorted(idx[3:])], wpr))
    sets["val_q3"] = ([q["query_id"] for q in val], q3)
    sets["val_m2"] = ([q["item_id"] for q in val], m2)
    tm2 = []
    for q in train:
        t = review_texts(q)
        tm2.append(fmt_reviews([t[i] for i in sorted(rng.sample(range(5), 2))], wpr))
    sets["train_m2"] = ([q["item_id"] for q in train], tm2)
    sets["test"] = ([q["query_id"] for q in test], [fmt_reviews(review_texts(q), wpr) for q in test])
    sets["train"] = ([q["item_id"] for q in train], [fmt_reviews(review_texts(q), wpr) for q in train])
    sets["catalog"] = (list(catalog.keys()), [p.to_text() for p in catalog.values()])

    model = SentenceTransformer(args.model)
    for name, (ids, texts) in sets.items():
        emb = encode(model, texts).numpy().astype(np.float16)
        np.save(os.path.join(args.out, f"{name}.npy"), emb)
        with open(os.path.join(args.out, f"{name}_ids.json"), "w", encoding="utf-8") as f:
            json.dump(ids, f)
        print("wrote", name, emb.shape, flush=True)


if __name__ == "__main__":
    main()
