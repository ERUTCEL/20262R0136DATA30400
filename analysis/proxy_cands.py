"""Test-like proxy for tuning review memory + Sinkhorn together (CPU, exported embeddings).

Proxy rows: the 2,000 val queries with 3 reviews (val_q3). A random half S ("seen") gets its
product into the memory with the other 2 reviews (val_m2); the other half is unseen (no memory),
like ~half of the real test products. Every memory entry uses 2 reviews (train_m2 for the 18k
train products, val_m2 for S), so seen and distractor memories have the same strength.
Bank rows: proxy rows + the 19,858 real test queries (competitors for Sinkhorn / inverted softmax).

Per row we keep 400 candidates: top-300 by ensemble metadata score (with inverted softmax over
the bank, as in make_sub_ens.py) plus the top-100 memory products by ensemble memory similarity.
Saved: I (catalog idx, -1 pad), META (weighted cos - IS), MEM (weighted cos to memory, nan if none).

  python proxy_cands.py <repo root> <out.npz>
"""
import json, os, sys, time
import numpy as np

ROOT, OUT = sys.argv[1], sys.argv[2]
os.chdir(ROOT)
sys.path.insert(0, "analysis")
from fusion_v7 import bank_lse, load

EMBS = ["checkpoints/emb7_B", "checkpoints/emb9_D", "checkpoints/emb10_E", "checkpoints/emb11_F"]
W = [0.3, 0.3, 0.2, 0.2]
BETA, ALPHA, K1, K2, CH = 20.0, 0.5, 300, 100, 1000

val = json.load(open("data/val_split.json", encoding="utf-8"))
vitems = [q["item_id"] for q in val]
nv = len(val)
rng = np.random.RandomState(42)
seen = np.zeros(nv, bool)
seen[rng.permutation(nv)[: nv // 2]] = True

models = []
for e in EMBS:
    cat, item_ids = load(e, "catalog")
    qt, qids = load(e, "test")
    vq, vq_ids = load(e, "val_q3")
    tm2, tr_ids = load(e, "train_m2")
    vm2, vm2_ids = load(e, "val_m2")
    assert vq_ids == [q["query_id"] for q in val] and vm2_ids == vitems
    Q = np.vstack([vq, qt])
    mem = np.vstack([tm2, vm2[seen]])
    t0 = time.time()
    models.append(dict(cat=cat, Q=Q, mem=mem, lse=bank_lse(Q, cat, BETA), lsem=bank_lse(Q, mem, BETA)))
    print(e, "lse", round(time.time() - t0), "s", flush=True)
pos = {iid: i for i, iid in enumerate(item_ids)}
mem_items = np.array([pos[i] for i in tr_ids] + [pos[vitems[i]] for i in np.where(seen)[0]])
gold = np.array([pos[i] for i in vitems])
N = models[0]["Q"].shape[0]
K = K1 + K2
I = np.full((N, K), -1, np.int32)
META = np.full((N, K), -np.inf, np.float32)
MEM = np.full((N, K), np.nan, np.float32)
MEMIS = np.full((N, K), np.nan, np.float32)
mem_of = np.full(len(item_ids), -1)
mem_of[mem_items] = np.arange(len(mem_items))
t0 = time.time()
for s in range(0, N, CH):
    meta, ms, msi = 0, 0, 0
    for w, m in zip(W, models):
        q = m["Q"][s : s + CH]
        meta = meta + w * (q @ m["cat"].T - (ALPHA / BETA) * m["lse"][None, :])
        sm = q @ m["mem"].T
        ms = ms + w * sm
        msi = msi + w * (sm - (ALPHA / BETA) * m["lsem"][None, :])
    a = np.argpartition(-meta, K1, 1)[:, :K1]
    b = mem_items[np.argpartition(-ms, K2, 1)[:, :K2]]
    for r in range(meta.shape[0]):
        c = np.unique(np.concatenate([a[r], b[r]]))
        n = len(c)
        I[s + r, :n] = c
        META[s + r, :n] = meta[r, c]
        mi = mem_of[c]
        has = mi >= 0
        MEM[s + r, :n][has] = ms[r, mi[has]]
        MEMIS[s + r, :n][has] = msi[r, mi[has]]
    print(f"rows {s + meta.shape[0]}/{N} ({time.time() - t0:.0f}s)", flush=True)
np.savez(OUT, I=I, META=META, MEM=MEM, MEMIS=MEMIS, gold=gold, seen=seen, nv=nv,
         qids=np.array(qids), item_ids=np.array(item_ids), mem_items=mem_items)
print("gold in candidates: seen", np.mean([(I[i] == gold[i]).any() for i in np.where(seen)[0]]),
      "unseen", np.mean([(I[i] == gold[i]).any() for i in np.where(~seen)[0]]), flush=True)
