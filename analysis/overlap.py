"""Estimate how many test queries are about a product that also has a train instance.

Null distribution: val queries vs train_split queries (product overlap is 0 by
construction). If test overlaps train, test's nearest-train-query similarity
shows an excess mass above the val null's upper tail.
"""
import sys

import numpy as np
import torch

sys.path.insert(0, "src")
from sentence_transformers import SentenceTransformer

from data_utils import load_test_queries, load_train_gold

torch.set_num_threads(8)
m = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
m.max_seq_length = 384
enc = lambda insts: torch.tensor(m.encode([i.to_text(50) for i in insts], batch_size=128, normalize_embeddings=True, show_progress_bar=True))

train = load_train_gold("data/train_gold.json")
val_ids = {i.query_id for i in load_train_gold("data/val_split.json")}
test = load_test_queries("data/test_queries.json")
E_train = enc(train)
E_test = enc(test)
is_val = torch.tensor([i.query_id in val_ids for i in train])
E_val, E_split = E_train[is_val], E_train[~is_val]


def nn_sim(Q, K):
    out = []
    for s in range(0, len(Q), 1024):
        out.append((Q[s:s + 1024] @ K.T).max(1).values)
    return torch.cat(out).numpy()


v = nn_sim(E_val, E_split)
t = nn_sim(E_test, E_train)
np.save("checkpoints/overlap_nn_val.npy", v)
np.save("checkpoints/overlap_nn_test.npy", t)
print("nearest-train-query cosine percentiles (10,50,90,99):")
print("  val :", np.percentile(v, [10, 50, 90, 99]).round(3))
print("  test:", np.percentile(t, [10, 50, 90, 99]).round(3))
for thr in [np.percentile(v, 95), np.percentile(v, 99), 0.8, 0.85, 0.9]:
    ev, et = (v > thr).mean(), (t > thr).mean()
    print(f"  share above {thr:.3f}: val {ev:.3f}  test {et:.3f}  excess {et - ev:+.3f}")
