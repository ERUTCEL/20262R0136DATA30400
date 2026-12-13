"""Gated review memory on the real test set (final B+D+E+F ensemble, make_sub_ens.py scoring).

Pass 1: per test query, gate features without labels:
    m1    = best ensemble similarity to a memory product (train + val reviews, 20k products)
    meta1 = best ensemble metadata score (cos - inverted softmax), d = m1 - meta1
Pass 2: score = meta + lam * gate * (memsim - tau) on memory products, top-10 per variant.
Variant 'base' uses gate = 1 everywhere and must reproduce submissions/2022130213_final.csv.

  python make_sub_gate.py <repo root>
"""
import csv, hashlib, json, os, sys, time
import numpy as np

os.chdir(sys.argv[1])
sys.path.insert(0, "analysis")
from fusion_v7 import bank_lse, load

EMBS = ["checkpoints/emb7_B", "checkpoints/emb9_D", "checkpoints/emb10_E", "checkpoints/emb11_F"]
W = [0.3, 0.3, 0.2, 0.2]
BETA, ALPHA, LAM, TAU, CH = 20.0, 0.5, 0.5, 0.48, 1000

val = json.load(open("data/val_split.json", encoding="utf-8"))
models = []
for e in EMBS:
    cat, item_ids = load(e, "catalog")
    qt, qids = load(e, "test")
    tr, tr_ids = load(e, "train")
    va, _ = load(e, "val")
    models.append(dict(cat=cat, qt=qt, mem=np.vstack([tr, va]), lse=bank_lse(qt, cat, BETA)))
pos = {iid: i for i, iid in enumerate(item_ids)}
mem_idx = np.array([pos[i] for i in tr_ids + [q["item_id"] for q in val]])
N = len(qids)


def chunk_scores(s):
    meta, ms = 0, 0
    for w, m in zip(W, models):
        q = m["qt"][s : s + CH]
        meta = meta + w * (q @ m["cat"].T - (ALPHA / BETA) * m["lse"][None, :])
        ms = ms + w * (q @ m["mem"].T)
    return meta, ms


t0 = time.time()
m1, meta1 = np.zeros(N), np.zeros(N)
if os.path.exists("checkpoints/gate_feats_test.npz"):
    _f = np.load("checkpoints/gate_feats_test.npz")
    m1, meta1 = _f["m1"], _f["meta1"]
for s in ([] if os.path.exists("checkpoints/gate_feats_test.npz") else range(0, N, CH)):
    meta, ms = chunk_scores(s)
    m1[s : s + CH] = ms.max(1)
    meta1[s : s + CH] = meta.max(1)
print(f"pass 1 done ({time.time() - t0:.0f}s)", flush=True)
d = m1 - meta1
np.savez("checkpoints/gate_feats_test.npz", m1=m1, meta1=meta1, qids=np.array(qids))
for name, f in (("m1", m1), ("d", d)):
    h, e = np.histogram(f, bins=24)
    print(f"histogram of {name}:", flush=True)
    for c, a in zip(h, e):
        print(f"  {a:7.3f} {'#' * int(60 * c / h.max())} {c}", flush=True)

# variants: name -> (gate per query, lam, tau)
q50, q40 = np.quantile(d, 0.50), np.quantile(d, 0.40)
VARIANTS = {
    "base": (np.ones(N), LAM, TAU),
    "36_gate_d50_off": ((d > q50).astype(float), LAM, TAU),                 # memory only for the top-50% d
    "37_gate_d40_off": ((d > q40).astype(float), LAM, TAU),                 # top-60% keep memory
    "38_gate_d50_half": (np.where(d > q50, 1.0, 0.5), LAM, TAU),            # bottom half: half-strength memory
}
tops = {k: [] for k in VARIANTS}
in_mem = np.zeros(len(item_ids), bool)
in_mem[mem_idx] = True
t0 = time.time()
for s in range(0, N, CH):
    meta, ms = chunk_scores(s)
    for k, (g, lam, tau) in VARIANTS.items():
        sc = meta.copy()
        sc[:, mem_idx] += lam * g[s : s + CH, None] * (ms - tau)
        p10 = np.argpartition(-sc, 10, axis=1)[:, :10]
        tops[k].append(np.take_along_axis(p10, np.argsort(-np.take_along_axis(sc, p10, 1), 1), 1))
        del sc
print(f"pass 2 done ({time.time() - t0:.0f}s)", flush=True)
for k, parts in tops.items():
    top = np.vstack(parts)
    path = "checkpoints/base_check.csv" if k == "base" else f"submissions/kaggle/{k}.csv"
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["query_id"] + [f"item_id_{i}" for i in range(1, 11)])
        for q, row in zip(qids, top):
            w.writerow([q] + [item_ids[j] for j in row])
    g = VARIANTS[k][0]
    print(k, "gate share", round(float((g == 1).mean()), 3), "| top-1 is a train product", round(float(in_mem[top[:, 0]].mean()), 3),
          "| md5", hashlib.md5(open(path, "rb").read()).hexdigest(), "->", path, flush=True)
print("final md5", hashlib.md5(open("submissions/2022130213_final.csv", "rb").read()).hexdigest(), flush=True)
