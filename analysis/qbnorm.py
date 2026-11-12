"""E1: hubness reduction / one-to-one prior over the query bank (transductive).

Train products are all distinct, so test products are assumed distinct too:
an item that is the nearest neighbour of many queries can be the answer to at
most one of them. This script re-normalises the query x item similarity matrix
with statistics computed over a query bank (val + test queries; using test
reviews is allowed) and reports val Recall@K. No labels of the bank are used.

Methods:
  is    -- inverted softmax: s'_ij = beta*s_ij - log sum_{i' in bank} exp(beta*s_i'j)
  csls  -- s'_ij = 2*s_ij - r_j, r_j = mean top-k bank similarity of item j
Needs checkpoints/emb_v7/{val,test}.npy from analysis/encode_queries.py.
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from config import CKPT_DIR, DATA_DIR  # noqa: E402

EMB = os.path.join(CKPT_DIR, "emb_v7")
CAT = os.path.join(CKPT_DIR, "catalog_emb_checkpoints_biencoder_ft.npy")


def recall(scores, gold_idx, ks=(1, 5, 10, 50, 100)):
    gold_scores = scores[np.arange(len(gold_idx)), gold_idx][:, None]
    rank = (scores > gold_scores).sum(1)
    return {k: float((rank < k).mean()) for k in ks}


def main():
    cat = np.load(CAT).astype(np.float32)
    item_ids = json.load(open(CAT.replace(".npy", "_ids.json"), encoding="utf-8"))
    pos = {iid: i for i, iid in enumerate(item_ids)}
    val = json.load(open(os.path.join(DATA_DIR, "val_split.json"), encoding="utf-8"))
    qv = np.load(os.path.join(EMB, "val.npy"))
    qt = np.load(os.path.join(EMB, "test.npy"))
    gold = np.array([pos[q["item_id"]] for q in val])
    sv = qv @ cat.T
    print("baseline", recall(sv, gold), flush=True)

    for bank_name, bank in [("val", qv), ("val+test", np.vstack([qv, qt]))]:
        # inverted softmax, log-sum-exp accumulated over bank chunks
        for beta in (20, 40, 60, 100):
            lse = np.full(cat.shape[0], -np.inf, dtype=np.float64)
            for s in range(0, len(bank), 2000):
                b = beta * (bank[s : s + 2000] @ cat.T).astype(np.float64)
                m = np.maximum(lse, b.max(0))
                lse = m + np.log(np.exp(lse - m) + np.exp(b - m).sum(0))
            for alpha in (0.25, 0.5, 1.0):
                r = recall(beta * sv - alpha * lse[None, :].astype(np.float32), gold)
                print(f"IS bank={bank_name} beta={beta} alpha={alpha}", r, flush=True)
        # CSLS: mean of each item's top-k similarities to the bank
        for k in (1, 3, 10):
            top = np.full((k, cat.shape[0]), -1.0, dtype=np.float32)
            for s in range(0, len(bank), 2000):
                b = bank[s : s + 2000] @ cat.T
                top = np.sort(np.vstack([top, b]), axis=0)[-k:]
            r_j = top.mean(0)
            for w in (0.25, 0.5, 1.0):
                r = recall(sv - w * r_j[None, :], gold)
                print(f"CSLS bank={bank_name} k={k} w={w}", r, flush=True)


if __name__ == "__main__":
    main()
