"""Catalog prior: is a catalog product a real reviewed product (a possible answer) or a distractor?
PU classifier: train_gold products (20k, all real) vs the other 30k (mixed: ~10k test-only answers + distractors),
logistic regression on the 4 models' catalog embeddings, 5-fold out-of-fold scores for every product.
Submissions: final scoring + w * z(prior) added to the NON-train products only (train products keep memory).
  python make_sub_prior.py <repo root>
"""
import csv, hashlib, json, os, sys, time
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

os.chdir(sys.argv[1])
sys.path.insert(0, "analysis")
from fusion_v7 import bank_lse, load

EMBS = ["checkpoints/emb7_B", "checkpoints/emb9_D", "checkpoints/emb10_E", "checkpoints/emb11_F"]
W = [0.3, 0.3, 0.2, 0.2]
BETA, ALPHA, LAM, TAU, CH = 20.0, 0.5, 0.5, 0.48, 1000
val = json.load(open("data/val_split.json", encoding="utf-8"))
models = []
for e in EMBS:
    cat, item_ids = load(e, "catalog"); qt, qids = load(e, "test"); tr, tr_ids = load(e, "train"); va, _ = load(e, "val")
    models.append(dict(cat=cat, qt=qt, mem=np.vstack([tr, va]), lse=bank_lse(qt, cat, BETA)))
pos = {iid: i for i, iid in enumerate(item_ids)}
mem_idx = np.array([pos[i] for i in tr_ids + [q["item_id"] for q in val]])
y = np.zeros(len(item_ids), int); y[mem_idx] = 1
X = np.hstack([m["cat"] for m in models])
prior = np.zeros(len(item_ids))
for f, (a, b) in enumerate(StratifiedKFold(5, shuffle=True, random_state=42).split(X, y)):
    clf = LogisticRegression(max_iter=3000, C=0.5).fit(X[a], y[a])
    prior[b] = clf.decision_function(X[b])
print("out-of-fold AUC real(train_gold) vs rest:", round(roc_auc_score(y, prior), 4), flush=True)
z = (prior - prior[y == 0].mean()) / prior[y == 0].std()
np.save("checkpoints/catalog_prior_oof.npy", prior)
nonmem = np.ones(len(item_ids), bool); nonmem[mem_idx] = False
VARIANTS = {"base": 0.0, "53_prior_w01": 0.01, "54_prior_w02": 0.02, "55_prior_w04": 0.04}
tops = {k: [] for k in VARIANTS}
t0 = time.time()
for s in range(0, len(qids), CH):
    sc0 = 0
    for w, m in zip(W, models):
        q = m["qt"][s : s + CH]
        part = q @ m["cat"].T - (ALPHA / BETA) * m["lse"][None, :]
        part[:, mem_idx] += LAM * (q @ m["mem"].T - TAU)
        sc0 = sc0 + w * part
    for k, wp in VARIANTS.items():
        sc = sc0 + wp * (z * nonmem)[None, :] if wp else sc0
        p10 = np.argpartition(-sc, 10, axis=1)[:, :10]
        tops[k].append(np.take_along_axis(p10, np.argsort(-np.take_along_axis(sc, p10, 1), 1), 1))
print(f"scored ({time.time() - t0:.0f}s)", flush=True)
for k, parts in tops.items():
    top = np.vstack(parts)
    path = "checkpoints/base_check.csv" if k == "base" else f"submissions/kaggle/{k}.csv"
    with open(path, "w", newline="", encoding="utf-8") as f:
        wr = csv.writer(f); wr.writerow(["query_id"] + [f"item_id_{i}" for i in range(1, 11)])
        for q, row in zip(qids, top):
            wr.writerow([q] + [item_ids[j] for j in row])
    print(k, "| md5", hashlib.md5(open(path, "rb").read()).hexdigest(), "->", path, flush=True)
print("final md5", hashlib.md5(open("submissions/2022130213_final.csv", "rb").read()).hexdigest(), flush=True)
