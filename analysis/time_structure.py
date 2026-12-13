"""Is the train/test review split chronological? For each test query take its best memory product by
ensemble review similarity; among the most confident pairs (likely the same product) compare timestamp
relations with random pairs and with less confident pairs.  python time_structure.py <repo root>"""
import json, os, sys
import numpy as np

os.chdir(sys.argv[1])
sys.path.insert(0, "analysis")
from fusion_v7 import load

EMBS = ["checkpoints/emb7_B", "checkpoints/emb9_D", "checkpoints/emb10_E", "checkpoints/emb11_F"]
W = [0.3, 0.3, 0.2, 0.2]
DAY = 86400000.0
val = json.load(open("data/val_split.json", encoding="utf-8"))
ms = []
for e in EMBS:
    qt, qids = load(e, "test"); tr, tr_ids = load(e, "train"); va, _ = load(e, "val")
    ms.append((qt, np.vstack([tr, va])))
mem_ids = tr_ids + [q["item_id"] for q in val]
best, second, arg = np.zeros(len(qids)), np.zeros(len(qids)), np.zeros(len(qids), int)
for s in range(0, len(qids), 1000):
    sc = sum(w * (q[s : s + 1000] @ m.T) for w, (q, m) in zip(W, ms))
    p = np.argpartition(-sc, 2, 1)[:, :2]
    v = np.take_along_axis(sc, p, 1)
    o = np.argsort(-v, 1)
    arg[s : s + 1000] = np.take_along_axis(p, o, 1)[:, 0]
    v = np.take_along_axis(v, o, 1)
    best[s : s + 1000], second[s : s + 1000] = v[:, 0], v[:, 1]
gold = {q["item_id"]: q["reviews"] for q in json.load(open("data/train_gold.json", encoding="utf-8"))}
test = {q["query_id"]: q["reviews"] for q in json.load(open("data/test_queries.json", encoding="utf-8"))}
T = [np.array([r["timestamp"] for r in test[q]]) / DAY for q in qids]
M = [np.array([r["timestamp"] for r in gold[i]]) / DAY for i in mem_ids]
R = [np.array([r["rating"] for r in test[q]]) for q in qids]
MR = [np.array([r["rating"] for r in gold[i]]) for i in mem_ids]


def stats(pairs, name):
    after = np.mean([T[q].min() > M[j].max() for q, j in pairs])
    before = np.mean([T[q].max() < M[j].min() for q, j in pairs])
    inter = 1 - after - before
    gap = np.median([abs(np.median(T[q]) - np.median(M[j])) for q, j in pairs])
    near = np.median([np.abs(T[q][:, None] - M[j][None, :]).min() for q, j in pairs])
    span_t = np.median([T[q].max() - T[q].min() for q, j in pairs])
    span_m = np.median([M[j].max() - M[j].min() for q, j in pairs])
    print(f"{name:34s} n={len(pairs):5d} | test all AFTER train {after:.3f} | all BEFORE {before:.3f} | interleaved {inter:.3f}"
          f" | median gap {gap:7.1f} d | nearest pair {near:6.1f} d | spans test {span_t:6.1f} d train {span_m:6.1f} d", flush=True)


margin = best - second
o = np.argsort(-margin)
rng = np.random.RandomState(0)
n = len(qids)
stats([(q, arg[q]) for q in o[:500]], "top-500 confident pairs (margin)")
stats([(q, arg[q]) for q in o[500:2000]], "next 1500 by margin")
stats([(q, arg[q]) for q in o[n // 2 : n // 2 + 1500]], "middle 1500 by margin")
stats([(q, rng.randint(len(mem_ids))) for q in rng.choice(n, 2000, replace=False)], "random pairs")
first = {i: q["reviews"][0]["timestamp"] for i, q in []}
# how are the 5 reviews of one train product ordered / spread? (structure of the provided lists)
sorted_lists = np.mean([np.all(np.diff([r["timestamp"] for r in gold[i]]) >= 0) for i in mem_ids])
sorted_desc = np.mean([np.all(np.diff([r["timestamp"] for r in gold[i]]) <= 0) for i in mem_ids])
print(f"train review lists sorted by time ascending {sorted_desc*0 + sorted_lists:.3f}, descending {sorted_desc:.3f}", flush=True)
ts_sorted = np.mean([np.all(np.diff(T[q]) >= 0) for q in range(n)])
ts_desc = np.mean([np.all(np.diff(T[q]) <= 0) for q in range(n)])
print(f"test review lists sorted ascending {ts_sorted:.3f}, descending {ts_desc:.3f}", flush=True)
