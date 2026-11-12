"""Cache query-side embeddings of the fine-tuned bi-encoder for CPU analyses.

Writes checkpoints/emb_v7/<name>.npy (+ _ids.json) for:
  val          -- val_split, all 5 reviews            (unseen-product track)
  val_q3/val_m2-- val_split, reviews split 3 / 2      (seen-product proxy)
  test         -- test_queries, all 5 reviews
  train        -- train_split, all 5 reviews          (review memory)
  train_m2     -- train_split, 2 random reviews       (memory, proxy parity)

Used by analysis/qbnorm.py and analysis/review_memory.py. No training.
"""
import json
import os
import random
import sys

import numpy as np
from sentence_transformers import SentenceTransformer

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from config import CKPT_DIR, DATA_DIR, SEED, set_seed  # noqa: E402
from dense_retrieval import query_words_per_review  # noqa: E402

MODEL = os.path.join(CKPT_DIR, "biencoder_ft")
OUT = os.path.join(CKPT_DIR, "emb_v7")


def fmt(reviews, wpr):
    return " | ".join(" ".join(r.split()[:wpr]) for r in reviews)


def texts_of(inst):
    return [str(r.get("text", "")) if isinstance(r, dict) else str(r) for r in inst["reviews"]]


def main():
    set_seed()
    os.makedirs(OUT, exist_ok=True)
    wpr = query_words_per_review(MODEL) or 50
    load = lambda n: json.load(open(os.path.join(DATA_DIR, n), encoding="utf-8"))
    val, test, train = load("val_split.json"), load("test_queries.json"), load("train_split.json")

    rng = random.Random(SEED)
    sets = {"val": ([q["query_id"] for q in val], [fmt(texts_of(q), wpr) for q in val])}
    q3, m2 = [], []
    for q in val:
        idx = list(range(5))
        rng.shuffle(idx)
        t = texts_of(q)
        q3.append(fmt([t[i] for i in sorted(idx[:3])], wpr))
        m2.append(fmt([t[i] for i in sorted(idx[3:])], wpr))
    sets["val_q3"] = ([q["query_id"] for q in val], q3)
    sets["val_m2"] = ([q["item_id"] for q in val], m2)
    tm2 = []
    for q in train:
        t = texts_of(q)
        tm2.append(fmt([t[i] for i in sorted(rng.sample(range(5), 2))], wpr))
    sets["train_m2"] = ([q["item_id"] for q in train], tm2)
    sets["test"] = ([q["query_id"] for q in test], [fmt(texts_of(q), wpr) for q in test])
    sets["train"] = ([q["item_id"] for q in train], [fmt(texts_of(q), wpr) for q in train])

    model = SentenceTransformer(MODEL)
    for name, (ids, texts) in sets.items():
        path = os.path.join(OUT, f"{name}.npy")
        if os.path.exists(path):
            print("cached", name, flush=True)
            continue
        emb = model.encode(texts, batch_size=64, normalize_embeddings=True, show_progress_bar=False)
        np.save(path, emb.astype(np.float32))
        with open(path.replace(".npy", "_ids.json"), "w", encoding="utf-8") as f:
            json.dump(ids, f)
        print("wrote", name, emb.shape, flush=True)


if __name__ == "__main__":
    main()
