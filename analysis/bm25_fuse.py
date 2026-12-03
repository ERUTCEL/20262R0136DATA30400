"""Fuse the file-27 ensemble (B 0.2 + D 0.4 + E 0.4, inverted softmax, memory) with BM25 over the
top-400 candidates of checkpoints/sink_cands.npz.

  python analysis/bm25_fuse.py scores          # BM25 + ensemble scores -> checkpoints/bm25_fuse.npz
  python analysis/bm25_fuse.py grid            # val R@10 for  ens + w * z(bm25)
  python analysis/bm25_fuse.py write NAME W    # submissions/kaggle/NAME.csv
"""
import csv, json, os, re, sys, time
import numpy as np
sys.path.insert(0, "analysis"); sys.path.insert(0, "src")
from fusion_v7 import bank_lse, load
EMBS = ["checkpoints/emb7_B", "checkpoints/emb9_D", "checkpoints/emb10_E"]; WTS = [0.2, 0.4, 0.4]
BETA, ALPHA = 20.0, 0.5
d = np.load("checkpoints/sink_cands.npz"); I, V, gold = d["I"], d["V"], d["gold"]; nv = len(gold)
item_ids = list(d["item_ids"]); qids = list(d["qids"])

def r10(S):
    S = S[:nv]; hit = I[:nv] == gold[:, None]; g = np.where(hit, S, -np.inf).max(1)
    return float((((S > g[:, None]).sum(1) < 10) & hit.any(1)).mean())

if sys.argv[1] == "scores":
    import bm25s
    from data_utils import load_catalog
    from biencoder_v7 import review_texts
    tok = lambda t: re.findall(r"[a-z0-9]+", t.lower())
    catalog = load_catalog()
    cid = list(catalog.keys()); cpos = {c: k for k, c in enumerate(cid)}
    ret = bm25s.BM25(); ret.index([tok(catalog[c].to_text()) for c in cid], show_progress=False)
    remap = np.array([cpos[i] for i in item_ids])
    raw = {q["query_id"]: q for n in ("val_split.json", "test_queries.json")
           for q in json.load(open(os.path.join("data", n), encoding="utf-8"))}
    B = np.zeros(I.shape, np.float32); t0 = time.time()
    order = [q["query_id"] for q in json.load(open("data/val_split.json", encoding="utf-8"))] + qids
    for r, q in enumerate(order):
        s = ret.get_scores(tok(" ".join(review_texts(raw[q]))))
        B[r] = s[remap[I[r]]]
        if r % 5000 == 0: print(r, round(time.time() - t0), flush=True)
    # inverted-softmax correction, as in make_sub_ens.py (val: val+test bank, test: test bank)
    lv, lt = 0, 0
    for w, e in zip(WTS, EMBS):
        cat, _ = load(e, "catalog"); qt, _ = load(e, "test"); va, _ = load(e, "val")
        lv = lv + w * bank_lse(np.vstack([va, qt]), cat, BETA); lt = lt + w * bank_lse(qt, cat, BETA)
    E = V.copy(); E[:nv] -= (ALPHA / BETA) * lv[I[:nv]]; E[nv:] -= (ALPHA / BETA) * lt[I[nv:]]
    np.savez("checkpoints/bm25_fuse.npz", B=B, E=E)
    print("ensemble val R@10", r10(E), "bm25 alone", r10(B))
    sys.exit()

f = np.load("checkpoints/bm25_fuse.npz"); B, E = f["B"], f["E"]
zb = (B - B.mean(1, keepdims=True)) / (B.std(1, keepdims=True) + 1e-6)
if sys.argv[1] == "grid":
    h = np.arange(nv) % 2
    for w in (0, 0.002, 0.005, 0.01, 0.015, 0.02, 0.03, 0.05):
        S = E + w * zb; S2 = S[:nv]; hit = I[:nv] == gold[:, None]; g = np.where(hit, S2, -np.inf).max(1)
        r = ((S2 > g[:, None]).sum(1) < 10) & hit.any(1)
        print(w, round(r.mean(), 4), "halves", round(r[h == 0].mean(), 4), round(r[h == 1].mean(), 4), flush=True)
else:
    name, w = sys.argv[2], float(sys.argv[3]); S = E + w * zb
    top = np.take_along_axis(I, np.argsort(-S, 1)[:, :10], 1)[nv:]
    path = f"submissions/kaggle/{name}.csv"
    with open(path, "w", newline="", encoding="utf-8") as fh:
        wr = csv.writer(fh); wr.writerow(["query_id"] + [f"item_id_{i}" for i in range(1, 11)])
        for q, row in zip(qids, top): wr.writerow([q] + [item_ids[j] for j in row])
    print("val", round(r10(S), 4), "wrote", path)
