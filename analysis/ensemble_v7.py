"""Val check: score-level ensemble of two exported bi-encoders (unseen-product track).

  python analysis/ensemble_v7.py checkpoints/emb7_B checkpoints/emb7_C

Each model's query x item cosine matrix is corrected with the inverted softmax
(val+test bank, beta 20, alpha 0.5), z-scored per query, and mixed with weight w.
"""
import json
import sys

import numpy as np

from fusion_v7 import bank_lse, load, rec

BETA, ALPHA = 20.0, 0.5


def scores(emb):
    cat, item_ids = load(emb, "catalog")
    qv, _ = load(emb, "val")
    qt, _ = load(emb, "test")
    lse = bank_lse(np.vstack([qv, qt]), cat, BETA)
    s = qv @ cat.T - (ALPHA / BETA) * lse[None, :]
    return (s - s.mean(1, keepdims=True)) / s.std(1, keepdims=True), item_ids


def main():
    a, ids = scores(sys.argv[1])
    b, ids_b = scores(sys.argv[2])
    assert ids == ids_b
    pos = {iid: i for i, iid in enumerate(ids)}
    gold = np.array([pos[q["item_id"]] for q in json.load(open("data/val_split.json", encoding="utf-8"))])
    for w in (0.0, 0.2, 0.3, 0.4, 0.5, 1.0):
        print(f"w({sys.argv[1]})={w}", rec(w * a + (1 - w) * b, gold), flush=True)


if __name__ == "__main__":
    main()
