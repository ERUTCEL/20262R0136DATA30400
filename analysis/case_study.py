"""Reproduce Section 7 validation ranks from v1.0 embeddings, without printing review text.

Run from the repository root with python analysis/case_study.py.
"""
import json
from pathlib import Path

import numpy as np

from case_overlap import CASES
from fusion_v7 import bank_lse, load

EMBS = ["checkpoints/emb10_E", "checkpoints/emb11_F"]
W = [0.5, 0.5]; BETA, ALPHA = 20.0, 0.5
val = json.loads(Path("data/val_split.json").read_text(encoding="utf-8"))
sc = 0
for w, e in zip(W, EMBS):
    cat, item_ids = load(e, "catalog")
    va, va_ids = load(e, "val")
    qt, _ = load(e, "test")
    if e == EMBS[0]:
        load_ids = item_ids
    assert va_ids == [q["query_id"] for q in val]
    assert item_ids == load_ids and len(va) == len(val)
    raw = va @ cat.T
    gold_cols = {x: j for j, x in enumerate(item_ids)}
    label = np.array([gold_cols[q["item_id"]] for q in val])
    def recall(scores):
        hits = (scores > scores[np.arange(len(label)), label, None]).sum(1) < 10
        return hits.mean()
    calibrated = raw - (ALPHA / BETA) * bank_lse(np.vstack([va, qt]), cat, BETA, chunk=512)[None, :]
    print(e, "cosine", recall(raw), "inverted", recall(calibrated), flush=True)
    if e == EMBS[0]:
        cosine = 0
    cosine = cosine + w * raw
    sc = sc + w * calibrated
    del raw, calibrated, cat
print("E+F cosine", recall(cosine))
del cosine
pos = {i: k for k, i in enumerate(item_ids)}
gold = np.array([pos[q["item_id"]] for q in val])
g = sc[np.arange(len(val)), gold]
rank = (sc > g[:, None]).sum(1)
print("rank buckets 1, 2-10, 11-50, 51-200, 201+", np.histogram(rank, [0, 1, 10, 50, 200, 50001])[0])
top = np.argsort(-sc, 1)[:, :3]
margin = g - np.where(top[:, 0] == gold, sc[np.arange(len(val)), top[:, 1]], sc[np.arange(len(val)), top[:, 0]])
succ = np.where((rank == 0) & (margin > 0.08))[0]
fail_near = np.where((rank >= 10) & (rank < 30))[0]
fail_far = np.where(rank >= 200)[0]
print(f"val R@10 {np.mean(rank < 10):.4f}; confident successes {len(succ)}, near misses (rank 11-30) {len(fail_near)}, "
      f"far misses (rank > 200) {len(fail_far)}")
index = {q["query_id"]: i for i, q in enumerate(val)}
for qid in CASES:
    i = index[qid]
    print(f"{qid} rank={rank[i]+1} margin={margin[i]:.4f}")
