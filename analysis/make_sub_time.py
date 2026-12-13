"""Final B+D+E+F ensemble + review memory + timestamp proximity of the memory (real test set).

score = meta_IS + [memory product] * (lam * (memsim - tau) + wt * near)
near  = -log1p(min over the 5x5 review pairs |t_test - t_train| in days)
Memory = the 5 reviews of each train_split / val product (as make_sub_ens.py).
Variant 'base' (wt = 0, tau 0.48) must reproduce submissions/2022130213_final.csv.
  python make_sub_time.py <repo root>
"""
import csv, hashlib, json, os, sys, time
import numpy as np

os.chdir(sys.argv[1])
sys.path.insert(0, "analysis")
from fusion_v7 import bank_lse, load

EMBS = ["checkpoints/emb7_B", "checkpoints/emb9_D", "checkpoints/emb10_E", "checkpoints/emb11_F"]
W = [0.3, 0.3, 0.2, 0.2]
BETA, ALPHA, CH, DAY = 20.0, 0.5, 500, 86400000.0
VARIANTS = {  # name: (lam, tau, wt)
    "base": (0.5, 0.48, 0.0),
    "50_time_w025_t28": (0.5, 0.28, 0.025),
    "51_time_w025_t34": (0.5, 0.34, 0.025),
    "52_time_w025_t40": (0.5, 0.40, 0.025),
}

val = json.load(open("data/val_split.json", encoding="utf-8"))
models = []
for e in EMBS:
    cat, item_ids = load(e, "catalog")
    qt, qids = load(e, "test")
    tr, tr_ids = load(e, "train")
    va, _ = load(e, "val")
    models.append(dict(cat=cat, qt=qt, mem=np.vstack([tr, va]), lse=bank_lse(qt, cat, BETA)))
pos = {iid: i for i, iid in enumerate(item_ids)}
mem_ids = tr_ids + [q["item_id"] for q in val]
mem_idx = np.array([pos[i] for i in mem_ids])

gold_reviews = {q["item_id"]: q["reviews"] for q in json.load(open("data/train_gold.json", encoding="utf-8"))}
mem_ts = np.array([[r["timestamp"] / DAY for r in gold_reviews[i]] for i in mem_ids], dtype=np.float64)   # (20000, 5)
test = {q["query_id"]: q for q in json.load(open("data/test_queries.json", encoding="utf-8"))}
q_ts = np.array([[r["timestamp"] / DAY for r in test[q]["reviews"]] for q in qids], dtype=np.float64)    # (19858, 5)
assert mem_ts.shape[1] == 5 and q_ts.shape[1] == 5
N = len(qids)
in_mem = np.zeros(len(item_ids), bool)
in_mem[mem_idx] = True
tops = {k: [] for k in VARIANTS}
t0 = time.time()
for s in range(0, N, CH):
    meta, ms = 0, 0
    for w, m in zip(W, models):
        q = m["qt"][s : s + CH]
        meta = meta + w * (q @ m["cat"].T - (ALPHA / BETA) * m["lse"][None, :])
        ms = ms + w * (q @ m["mem"].T)
    qt5 = q_ts[s : s + CH]
    near = np.full((len(qt5), len(mem_ids)), np.inf)
    for a in range(5):
        for b in range(5):
            np.minimum(near, np.abs(qt5[:, a, None] - mem_ts[None, :, b]), out=near)
    near = -np.log1p(near)
    for k, (lam, tau, wt) in VARIANTS.items():
        sc = meta.copy()
        sc[:, mem_idx] += lam * (ms - tau) + wt * near
        p10 = np.argpartition(-sc, 10, axis=1)[:, :10]
        tops[k].append(np.take_along_axis(p10, np.argsort(-np.take_along_axis(sc, p10, 1), 1), 1))
    if s % 5000 == 0:
        print(f"{s}/{N} ({time.time() - t0:.0f}s)", flush=True)
for k, parts in tops.items():
    top = np.vstack(parts)
    path = "checkpoints/base_check.csv" if k == "base" else f"submissions/kaggle/{k}.csv"
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["query_id"] + [f"item_id_{i}" for i in range(1, 11)])
        for q, row in zip(qids, top):
            w.writerow([q] + [item_ids[j] for j in row])
    print(k, VARIANTS[k], "| top-1 is a train product", round(float(in_mem[top[:, 0]].mean()), 3),
          "| md5", hashlib.md5(open(path, "rb").read()).hexdigest(), "->", path, flush=True)
print("final md5", hashlib.md5(open("submissions/2022130213_final.csv", "rb").read()).hexdigest(), flush=True)
