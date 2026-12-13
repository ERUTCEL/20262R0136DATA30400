"""Does a category prior help the final ensemble on val?  (read-only diagnostic)

score(q, p) = ens_cos(q, p) + w * log P(cat(p) | q)   at taxonomy level L1 / L2 / L3 / L4(leaf)
P(cat | q): kNN over train_split queries (labels known).
cat(p): true label for train_split products, kNN-predicted for every other product
        (val products' labels are hidden and predicted like any unseen product).
"""
import json, os, sys
import numpy as np

sys.stdout.reconfigure(encoding="utf-8")
ROOT = sys.argv[1]
EMBS = ["emb7_B", "emb9_D", "emb10_E", "emb11_F"]
W = [0.3, 0.3, 0.2, 0.2]


def load(e, n):
    d = os.path.join(ROOT, "checkpoints", e)
    return np.load(os.path.join(d, n + ".npy")).astype(np.float32), json.load(open(os.path.join(d, n + "_ids.json"), encoding="utf-8"))


tr = json.load(open(os.path.join(ROOT, "data/train_split.json"), encoding="utf-8"))
va = json.load(open(os.path.join(ROOT, "data/val_split.json"), encoding="utf-8"))
cat = {}
X = {}
for e in EMBS:
    X[e] = {n: load(e, n) for n in ["catalog", "val", "train"]}
cids = X[EMBS[0]]["catalog"][1]
cidx = {c: i for i, c in enumerate(cids)}
for e in EMBS:
    for n in ["val", "train"]:
        assert len(X[e][n][1]) == len(X[EMBS[0]][n][1])
    assert X[e]["catalog"][1] == cids
tr_ids = X[EMBS[0]]["train"][1]
va_ids = X[EMBS[0]]["val"][1]
trq = {x["item_id"]: x for x in tr}
vaq = {x["query_id"]: x for x in va}
print("train ids sample", tr_ids[:2], "val ids sample", va_ids[:2])
tr_rows = [trq[i] for i in tr_ids]
va_rows = [vaq[i] for i in va_ids]


def sim(A_name, B_name, a_sel=None, b_sel=None):
    out = 0
    for e, w in zip(EMBS, W):
        A = X[e][A_name][0] if a_sel is None else X[e][A_name][0][a_sel]
        B = X[e][B_name][0] if b_sel is None else X[e][B_name][0][b_sel]
        out = out + w * (A @ B.T)
    return out


LV = [1, 2, 3, 4]
def lab(path, L):
    return " > ".join(path.split(" > ")[:L])

# ----- product categories
known_p = np.array([cidx[x["item_id"]] for x in tr_rows])
known_path = [x["category_path"] for x in tr_rows]
unk = np.setdiff1d(np.arange(len(cids)), known_p)
prod_path = [None] * len(cids)
for i, p in zip(known_p, known_path):
    prod_path[i] = p
K = 10
for s in range(0, len(unk), 4000):
    sel = unk[s:s + 4000]
    S = sim("catalog", "catalog", sel, known_p)
    nn = np.argpartition(-S, K, 1)[:, :K]
    for r, i in enumerate(sel):
        votes = {}
        for j in nn[r]:
            votes[known_path[j]] = votes.get(known_path[j], 0) + np.exp(20 * S[r, j])
        prod_path[i] = max(votes, key=votes.get)
gold = np.array([cidx[x["item_id"]] for x in va_rows])
for L in LV:
    acc = np.mean([lab(prod_path[g], L) == lab(x["category_path"], L) for g, x in zip(gold, va_rows)])
    print(f"product-category acc on val products (predicted) L{L}: {acc:.3f}")

# ----- query category distribution P(cat | q)
Sq = sim("val", "train")
K = 50
nn = np.argpartition(-Sq, K, 1)[:, :K]
Pq = {}
for L in LV:
    labs = sorted(set(lab(p, L) for p in known_path))
    li = {l: i for i, l in enumerate(labs)}
    trl = np.array([li[lab(p, L)] for p in known_path])
    P = np.full((len(va_rows), len(labs)), 1e-4)
    for r in range(len(va_rows)):
        wts = np.exp(20 * Sq[r, nn[r]])
        np.add.at(P[r], trl[nn[r]], wts)
    P /= P.sum(1, keepdims=True)
    gl = np.array([li.get(lab(x["category_path"], L), -1) for x in va_rows])
    print(f"query-category top-1 acc L{L} ({len(labs)} classes): {(P.argmax(1) == gl).mean():.3f}")
    pl = np.array([li.get(lab(p, L), 0) for p in prod_path])
    Pq[L] = (P, pl)

# ----- retrieval
S = sim("val", "catalog")
def r10(sc):
    g = sc[np.arange(len(gold)), gold][:, None]
    return float(((sc > g).sum(1) < 10).mean())

base = r10(S)
print(f"\nbaseline ens cos val R@10 {base:.4f}")
top10 = np.argpartition(-S, 10, 1)[:, :10]
miss = np.array([g not in t for g, t in zip(gold, top10)])
for L in LV:
    same = np.mean([[lab(prod_path[j], L) == lab(va_rows[r]["category_path"], L) for j in top10[r]] for r in np.where(miss)[0]])
    print(f"misses: share of top-10 with gold's L{L} category {same:.3f}")
for L in LV:
    P, pl = Pq[L]
    logp = np.log(P[:, pl])
    res = []
    for w in [0.002, 0.005, 0.01, 0.02, 0.04]:
        res.append((w, round(r10(S + w * logp), 4)))
    print(f"L{L} prior:", res)
