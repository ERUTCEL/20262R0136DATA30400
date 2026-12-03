"""val R@10 (inverted softmax over the val+test bank, no memory) for weighted ensembles."""
import itertools, json, sys
import numpy as np
sys.path.insert(0, "analysis")
from fusion_v7 import bank_lse, load, rec
names = sys.argv[1:]; BETA, ALPHA = 20.0, 0.5
val = json.load(open("data/val_split.json", encoding="utf-8"))
S = {}
for n in names:
    cat, ids = load(f"checkpoints/{n}", "catalog"); va, _ = load(f"checkpoints/{n}", "val"); qt, _ = load(f"checkpoints/{n}", "test")
    S[n] = va @ cat.T - (ALPHA / BETA) * bank_lse(np.vstack([va, qt]), cat, BETA)[None, :]
    print(n, rec(S[n], np.array([{i: k for k, i in enumerate(ids)}[q["item_id"]] for q in val])), flush=True)
gold = np.array([{i: k for k, i in enumerate(ids)}[q["item_id"]] for q in val]); h = np.arange(len(gold)) % 2
res = []
for w in itertools.product(*[np.arange(0, 1.01, 0.1)] * len(names)):
    if abs(sum(w) - 1) > 1e-6: continue
    sc = sum(wi * S[n] for wi, n in zip(w, names) if wi)
    g = sc[np.arange(len(gold)), gold][:, None]; r = (sc > g).sum(1) < 10
    res.append((round(r.mean(), 4), round(r[h == 0].mean(), 4), round(r[h == 1].mean(), 4), [round(x, 1) for x in w]))
for x in sorted(res, key=lambda x: x[0], reverse=True)[:12]: print(x)
