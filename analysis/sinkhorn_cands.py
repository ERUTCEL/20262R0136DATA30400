import json, sys, time, numpy as np
sys.path.insert(0, "analysis")
from fusion_v7 import load
EMBS = ["checkpoints/emb7_B", "checkpoints/emb9_D", "checkpoints/emb10_E"]; W = [0.2, 0.4, 0.4]
K, LAM, TAU = 400, 0.5, 0.48
val = json.load(open("data/val_split.json", encoding="utf-8")); vitems = [q["item_id"] for q in val]
ms = []
for e in EMBS:
    cat, item_ids = load(e, "catalog"); qt, qids = load(e, "test"); tr, tr_ids = load(e, "train"); va, _ = load(e, "val")
    ms.append((cat, np.vstack([va, qt]), np.vstack([tr, va])))
pos = {i: k for k, i in enumerate(item_ids)}
mem_idx = np.array([pos[i] for i in tr_ids + vitems]); gold = np.array([pos[i] for i in vitems])
nv = len(val); N = nv + len(qids)
I = np.zeros((N, K), np.int32); V = np.zeros((N, K), np.float32); M = np.zeros((N, K), np.float32); t0 = time.time()
for s in range(0, N, 1000):
    sc = 0; meta = 0
    for w, (cat, Q, mem) in zip(W, ms):
        q = Q[s:s+1000]; p = q @ cat.T; meta = meta + w * p
        if s + 1000 > nv:  # memory only for test rows
            m = q @ mem.T - TAU; m[: max(0, nv - s)] = 0; p[:, mem_idx] += LAM * m
        sc = sc + w * p
    t = np.argpartition(-sc, K, 1)[:, :K]; I[s:s+1000] = t; V[s:s+1000] = np.take_along_axis(sc, t, 1); M[s:s+1000] = np.take_along_axis(meta, t, 1)
print("cands", time.time() - t0, "gold in topK", np.mean([(gold[i] == I[i]).any() for i in range(nv)]), flush=True)
np.savez("checkpoints/sink_cands.npz", I=I, V=V, M=M, qids=np.array(qids), item_ids=np.array(item_ids), gold=gold)
